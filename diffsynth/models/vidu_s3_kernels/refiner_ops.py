"""Fused refiner ops: post-RMS modulation and SwiGLU + FC2 activation quantization."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def refiner_affine_kernel(
    X, INVERSE, MODULATION, SELECTOR, RESIDUAL, OUT,
    H, TILES_PER_ROW: tl.constexpr, HAS_TAIL: tl.constexpr,
    X_BATCH: tl.constexpr, X_ROW: tl.constexpr, X_COL: tl.constexpr,
    INVERSE_BATCH: tl.constexpr, INVERSE_ROW: tl.constexpr,
    MOD_ROW: tl.constexpr, MOD_COL: tl.constexpr, SELECTOR_ROW: tl.constexpr,
    RES_BATCH: tl.constexpr, RES_ROW: tl.constexpr, RES_COL: tl.constexpr,
    OUT_BATCH: tl.constexpr, OUT_ROW: tl.constexpr, OUT_COL: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr, HAS_SELECTOR: tl.constexpr, BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    token = (tile // TILES_PER_ROW).to(tl.int64)
    col = (tile % TILES_PER_ROW).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if HAS_TAIL:
        valid = col < H
    else:
        valid = tl.full((BLOCK,), True, tl.int1)
    value = tl.load(X + batch * X_BATCH + token * X_ROW + col * X_COL, valid, other=0).to(tl.float32)
    inverse = tl.load(INVERSE + batch * INVERSE_BATCH + token * INVERSE_ROW)
    normalized = value * inverse
    modulation = MODULATION
    if HAS_SELECTOR:
        index = tl.load(SELECTOR + token * SELECTOR_ROW).to(tl.int64)
        modulation = modulation + index * MOD_ROW
    scaled = normalized * tl.load(modulation + col * MOD_COL, valid, other=0)
    delta = scaled.to(tl.bfloat16, fp_downcast_rounding="rtne")
    if ADD_RESIDUAL:
        original = tl.load(
            RESIDUAL + batch * RES_BATCH + token * RES_ROW + col * RES_COL, valid, other=0,
        ).to(tl.float32)
        delta = (original + delta.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(OUT + batch * OUT_BATCH + token * OUT_ROW + col * OUT_COL, delta, valid)


def refiner_affine(
    x: Tensor, modulation: Tensor, residual: Tensor | None = None, *, selector: Tensor | None = None,
) -> Tensor:
    """Modulate CUDA BF16 [B,Tlocal,H] rows using FP32 modulation.

    Supply one [H] row, or a [2,H] table with a local integer [Tlocal] selector (0 or 1) shared across batches.
    """
    out = torch.empty_like(x)
    batch, tokens, hidden = x.shape
    if not tokens or not hidden:
        return out

    value = x.float()
    inverse = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
    block = 1024
    tiles_per_row = triton.cdiv(hidden, block)
    original = x if residual is None else residual
    with torch.cuda.device(x.device):
        refiner_affine_kernel[(tokens * tiles_per_row, batch)](
            x, inverse, modulation, modulation if selector is None else selector, original, out,
            hidden, tiles_per_row, hidden % block != 0,
            x.stride(0), x.stride(1), x.stride(2), inverse.stride(0), inverse.stride(1),
            modulation.stride(0) if selector is not None else 0, modulation.stride(-1),
            selector.stride(0) if selector is not None else 0,
            original.stride(0), original.stride(1), original.stride(2), out.stride(0), out.stride(1), out.stride(2),
            residual is not None, selector is not None, block,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from . import int8
from .int8 import maximum_with_nan


@triton.jit
def swiglu_quantize(
    GATE_UP, QUANTIZED, SCALES,
    M: tl.constexpr, K: tl.constexpr, GROUPS: tl.constexpr,
    PACKED_ROW: tl.constexpr, PACKED_COL: tl.constexpr,
    BLOCK_M: tl.constexpr, GROUP_SIZE: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    columns = group * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    packed_offsets = rows[:, None] * PACKED_ROW + columns[None, :] * PACKED_COL
    valid = rows[:, None] < M
    gate = tl.load(GATE_UP + packed_offsets, valid, other=0).to(tl.float32)
    up = tl.load(GATE_UP + packed_offsets + K * PACKED_COL, valid, other=0).to(tl.float32)
    silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    hidden = (silu * up).to(tl.bfloat16, fp_downcast_rounding="rtne")
    values = hidden.to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + offsets, quantized, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


def refiner_swiglu(x: Tensor, mlp) -> Tensor:
    """Fuse BF16 SwiGLU and G64 activation quantization for an INT8 GatedMLP."""
    packed = mlp.linear_fc1(x)
    packed = packed.reshape(-1, packed.shape[-1])
    fc2 = mlp.linear_fc2
    m, packed_width = packed.shape
    k = packed_width // 2
    n, groups = fc2.weight_scale.shape
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        quantized = torch.empty((m, k), device=x.device, dtype=torch.int8)
        scales = torch.empty((m, groups), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            swiglu_quantize[(triton.cdiv(m, 16), groups)](
                packed, quantized, scales, m, k, groups, packed.stride(0), packed.stride(1),
                16, 64, num_warps=4, enable_fp_fusion=False,
            )
            int8.int8_matmul(quantized, scales, fc2.weight, fc2.weight_scale, output)
    output = output.reshape(*x.shape[:-1], n)
    return output if fc2.bias is None else output + fc2.bias
