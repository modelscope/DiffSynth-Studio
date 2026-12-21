from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


# ==== rope ====

"""CUDA RoPE tables and split-half rotations for video, audio and segment IDs."""




class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


@triton.jit
def build_phases(
    COS, SIN, START,
    TOKENS: tl.constexpr, WIDTHS: tl.constexpr, GRIDS: tl.constexpr,
    MODE: tl.constexpr, PINNED: tl.constexpr, INVERSE_TIME: tl.constexpr,
    LOG_BASE: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(MODE == "exp2" or MODE == "pow" or MODE == "exp")
    rotary_width: tl.constexpr = WIDTHS[0] if len(WIDTHS) == 1 else WIDTHS[0] + WIDTHS[1] + WIDTHS[2]
    half_width: tl.constexpr = rotary_width // 2
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token, pair = offsets // half_width, offsets % half_width
    if len(WIDTHS) == 3:
        first = pair < WIDTHS[0] // 2
        second = pair < (WIDTHS[0] + WIDTHS[1]) // 2
        local_pair = tl.where(first, pair, tl.where(second, pair - WIDTHS[0] // 2,
                                                   pair - (WIDTHS[0] + WIDTHS[1]) // 2))
        inverse_width = tl.where(first, 1.0 / WIDTHS[0],
                                 tl.where(second, 1.0 / WIDTHS[1], 1.0 / WIDTHS[2]))
    else:
        local_pair = pair
        inverse_width = 1.0 / WIDTHS[0]

    if len(GRIDS):
        time = tl.full((BLOCK,), 0, tl.int64)
        y = tl.full((BLOCK,), 0, tl.int64)
        x = tl.full((BLOCK,), 0, tl.int64)
        offset = 0
        frame_start = tl.cast(START, tl.int64)
        for i in tl.static_range(len(GRIDS)):
            frames, height, width = GRIDS[i]
            local = token - offset
            inside = (local >= 0) & (local < frames * height * width)
            if not PINNED:
                time = tl.where(inside, local // (height * width) + frame_start, time)
            y = tl.where(inside, (local // width) % height, y)
            x = tl.where(inside, local % width, x)
            offset += frames * height * width
            frame_start += frames
        position = tl.where(first, time, tl.where(second, y, x)).to(tl.float32)
    else:
        position = (token + START).to(tl.float32) * INVERSE_TIME

    # Retain the original family-specific FP32 operation order. In particular,
    # tensor / scalar in PyTorch CUDA multiplies by a rounded reciprocal.
    index = local_pair.to(tl.float32)
    if MODE == "exp2":
        frequency = libdevice.exp2((-16.0 * index) * inverse_width)
    elif MODE == "pow":
        exponent = (2.0 * index) * inverse_width
        frequency = tl.div_rn(1.0, libdevice.pow(256.0, exponent))
    else:
        exponent = (-2.0 * index) * inverse_width
        frequency = libdevice.exp(exponent * LOG_BASE)
    angle = position * frequency
    tl.store(COS + offsets, libdevice.cos(angle), offsets < TOKENS * half_width)
    tl.store(SIN + offsets, libdevice.sin(angle), offsets < TOKENS * half_width)


@triton.jit
def rotate(
    X, COS, SIN, OUTPUT,
    NUMEL: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    X_STRIDES: tl.constexpr, COS_STRIDES: tl.constexpr, SIN_STRIDES: tl.constexpr,
    WIDTHS: tl.constexpr, TOKEN_MAJOR: tl.constexpr, BROADCAST: tl.constexpr,
    FUSED: tl.constexpr, LOW_PRECISION: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel, row = offsets % DIM, offsets // DIM
    if TOKEN_MAJOR:
        token, head = row // HEADS, row % HEADS
        base = token.to(tl.int64) * X_STRIDES[0] + head.to(tl.int64) * X_STRIDES[1]
    else:
        token = row % TOKENS
        head = (row // TOKENS) % HEADS
        batch = row // (TOKENS * HEADS)
        base = (batch.to(tl.int64) * X_STRIDES[0] + head.to(tl.int64) * X_STRIDES[1]
                + token.to(tl.int64) * X_STRIDES[2])

    if len(WIDTHS) == 3:
        first_axis = channel < WIDTHS[0]
        second_axis = channel < WIDTHS[0] + WIDTHS[1]
        axis_start = tl.where(first_axis, 0, tl.where(second_axis, WIDTHS[0], WIDTHS[0] + WIDTHS[1]))
        width = tl.where(first_axis, WIDTHS[0], tl.where(second_axis, WIDTHS[1], WIDTHS[2]))
    else:
        axis_start = 0
        width = WIDTHS[0]
    local = channel - axis_start
    first_half = local < width // 2
    rotary_width: tl.constexpr = WIDTHS[0] if len(WIDTHS) == 1 else WIDTHS[0] + WIDTHS[1] + WIDTHS[2]
    rotating = channel < rotary_width
    partner = tl.where(first_half, channel + width // 2, channel - width // 2)
    partner = tl.where(rotating, partner, channel)
    valid = offsets < NUMEL
    own = tl.load(X + base + channel * X_STRIDES[-1], valid, other=0).to(tl.float32)
    other = tl.load(X + base + partner * X_STRIDES[-1], valid & rotating, other=0).to(tl.float32)
    table_row = tl.full((BLOCK,), 0, tl.int32) if BROADCAST else token
    table_column = axis_start // 2 + local % (width // 2)
    cosine = tl.load(COS + table_row.to(tl.int64) * COS_STRIDES[0] + table_column * COS_STRIDES[1],
                     valid & rotating, other=1).to(tl.float32)
    sine = tl.load(SIN + table_row.to(tl.int64) * SIN_STRIDES[0] + table_column * SIN_STRIDES[1],
                   valid & rotating, other=0).to(tl.float32)
    signed_other = tl.where(first_half, -other, other)
    if LOW_PRECISION:
        cosine_term, sine_term = own * cosine, signed_other * sine
        if X.dtype.element_ty != tl.float32:
            cosine_term = cosine_term.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            sine_term = sine_term.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
        value = cosine_term + sine_term
        if X.dtype.element_ty != tl.float32:
            value = value.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
    elif FUSED:
        value = tl.fma(own, cosine, signed_other * sine)
    else:
        value = own * cosine + signed_other * sine
    tl.store(OUTPUT + offsets, tl.where(rotating, value, own), valid)


def video_rotary(
    grids: Sequence[tuple[int, int, int]], start: int, head_dim: int, device: torch.device,
    *, mode: str, pinned: bool = False,
) -> RotaryPhases:
    """Build all T/H/W tables in one launch, in frame/row/column raster order."""
    if device.type != "cuda":
        raise ValueError("RoPE requires a CUDA device")
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("Video RoPE requires a positive head dimension divisible by 16")
    grids = tuple(tuple(grid) for grid in grids)
    tokens = sum(frames * height * width for frames, height, width in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    cosine = torch.empty((tokens, head_dim // 2), device=device, dtype=torch.float32)
    sine = torch.empty_like(cosine)
    if tokens:
        with torch.cuda.device(device):
            build_phases[(triton.cdiv(cosine.numel(), 256),)](
                cosine, sine, start, tokens, widths, grids, mode, pinned, 1.0, math.log(256), 256,
                num_warps=4, enable_fp_fusion=False,
            )
    return RotaryPhases(cosine, sine, widths)


def temporal_rotary(
    start: int, length: int, dim: int, device: torch.device, *, mode: str,
    interpolation: float = 1.0, dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """Build an audio interval or a one-row full-head segment table."""
    if device.type != "cuda":
        raise ValueError("RoPE requires a CUDA device")
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    cosine = torch.empty((length, dim // 2), device=device, dtype=dtype)
    sine = torch.empty_like(cosine)
    if length:
        with torch.cuda.device(device):
            build_phases[(triton.cdiv(cosine.numel(), 256),)](
                cosine, sine, start, length, (dim,), (), mode, False, 1.0 / interpolation, math.log(256), 256,
                num_warps=4, enable_fp_fusion=False,
            )
    return RotaryPhases(cosine, sine, (dim,))


class _RotaryFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phases, fused, low_precision, output_dtype):
        ctx.save_for_backward(phases.cos, phases.sin)
        ctx.widths, ctx.input_dtype = phases.widths, x.dtype
        return _apply_rotary_triton(x, phases, fused, low_precision, output_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        # For fixed phases, the input gradient is the transpose rotation.
        cos, sin = ctx.saved_tensors
        phases = RotaryPhases(cos, -sin, ctx.widths)
        grad_input = apply_rotary(grad_output, phases, output_dtype=ctx.input_dtype)
        return grad_input, None, None, None, None


def apply_rotary(
    x: Tensor, phases: RotaryPhases, *, fused: bool = False, low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    """Rotate [T,H,D] or [B,H,T,D], retaining arbitrary input strides and tail channels.

    Segment rotations set low_precision=True: both products and their sum round
    to the input dtype. Fused spatial rotations use FP32 fma instead.
    """
    if torch.is_grad_enabled() and x.requires_grad:
        return _RotaryFunction.apply(x, phases, fused, low_precision, output_dtype)
    return _apply_rotary_triton(x, phases, fused, low_precision, output_dtype)


def _apply_rotary_triton(x, phases, fused, low_precision, output_dtype):
    if not x.is_cuda or x.ndim not in (3, 4):
        raise ValueError("RoPE requires a CUDA tensor shaped [T,H,D] or [B,H,T,D]")
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    cosine, sine, widths = phases
    if (cosine.ndim != 2 or cosine.shape != sine.shape or cosine.shape[0] not in (1, tokens)
            or cosine.shape[1] != sum(widths) // 2 or sum(widths) > x.shape[-1]):
        raise ValueError("RoPE table shape does not match the token and head dimensions")
    if cosine.device != x.device or sine.device != x.device:
        raise ValueError("RoPE tables and input must share a device")
    output = torch.empty(x.shape, device=x.device, dtype=output_dtype or x.dtype)
    if x.numel():
        with torch.cuda.device(x.device):
            rotate[(triton.cdiv(x.numel(), 256),)](
                x, cosine, sine, output, x.numel(), tokens, x.shape[1], x.shape[-1],
                x.stride(), cosine.stride(), sine.stride(), widths, x.ndim == 3, cosine.shape[0] == 1,
                fused, low_precision, 256, num_warps=4, enable_fp_fusion=False,
            )
    return output


# ==== int8 ====

"""Groupwise W8A8 linear projection with INT32 dots and FP32 accumulation."""



@triton.jit
def maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def quantize_groups(
    X, QUANTIZED, SCALES,
    M: tl.constexpr, K: tl.constexpr, GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    values = tl.load(X + offsets, valid, other=0).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + offsets, quantized, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit
def _int8_grouped_matmul(
    QUANTIZED, ACT_SCALES, WEIGHT, WEIGHT_SCALES, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for group in range(GROUPS):
        k = group * GROUP_SIZE + lanes
        a = tl.load(QUANTIZED + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE), other=0)
        b = tl.load(WEIGHT + columns[None, :] * K + k[:, None],
                    (columns[None, :] < N) & (lanes[:, None] < GROUP_SIZE), other=0)
        dot = tl.dot(a, b, out_dtype=tl.int32)
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0)
        # Each K group has its own scale. Match addcmul(dot, a_scale * w_scale)
        # in the original group order, rather than scaling one full-K dot.
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(OUTPUT + rows[:, None] * N + columns[None, :], accumulator,
             (rows[:, None] < M) & (columns[None, :] < N))


def _int8_quantize_rows(flat: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    groups = k // group_size
    quantized = torch.empty((m, k), device=flat.device, dtype=torch.int8)
    scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_k = max(32, triton.next_power_of_2(group_size))
        quantize_groups[(triton.cdiv(m, 16), groups)](
            flat, quantized, scales, m, k, groups, group_size, 16, block_k,
            num_warps=4, enable_fp_fusion=False,
        )
    return quantized, scales


def int8_quantize_groups(x: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """Quantize flattened rows and return INT8 activations with FP32 group scales."""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1 or min(group_size, x.shape[-1]) < 1 or x.shape[-1] % group_size:
        raise ValueError("INT8 activation width must divide into whole groups")
    with torch.cuda.device(x.device):
        return _int8_quantize_rows(x.reshape(-1, x.shape[-1]).contiguous(), group_size)


def weight_layout(weight: Tensor, weight_scale: Tensor, width: int, device: torch.device) -> tuple[int, int]:
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    n, k = weight.shape
    groups = weight_scale.shape[1]
    if min(n, k, groups) < 1 or weight_scale.shape[0] != n or k % groups or width != k:
        raise ValueError("INT8 weight/scale shapes must match the input and divide K into whole groups")
    for tensor, dtype in ((weight, torch.int8), (weight_scale, torch.float32)):
        if tensor.device != device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("INT8 weights/scales must have their declared dtype, be contiguous and share x's device")
    return n, groups


def int8_matmul(quantized, scales, weight, weight_scale, output):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    block_k = max(32, triton.next_power_of_2(group_size))
    block_m, block_n, warps = 16, 64, 4
    if min(m, n) >= 128 and block_k <= 128:
        block_m, block_n, warps = (128, 128, 8) if m * n >= (1 << 24) else (64, 128, 4)
    _int8_grouped_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        quantized, scales, weight, weight_scale, output, m, n, k, groups, group_size,
        block_m, block_n, block_k, num_warps=warps, num_stages=2, enable_fp_fusion=False,
    )


def int8_linear_prequantized(
    quantized: Tensor, scales: Tensor, weight: Tensor, weight_scale: Tensor, *, dtype: torch.dtype,
) -> Tensor:
    """Project contiguous INT8 rows with their original FP32 group scales."""
    if (quantized.ndim != 2 or not quantized.is_cuda or quantized.dtype != torch.int8
            or not quantized.is_contiguous() or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("INT8 projection requires contiguous CUDA INT8 rows and a floating-point output dtype")
    m, k = quantized.shape
    n, groups = weight_layout(weight, weight_scale, k, quantized.device)
    if (scales.shape != (m, groups) or scales.dtype != torch.float32 or scales.device != quantized.device
            or not scales.is_contiguous()):
        raise ValueError("INT8 activation scales must be contiguous FP32 [M,K/G] on the rows' device")
    output = torch.empty((m, n), device=quantized.device, dtype=dtype)
    if m:
        with torch.cuda.device(quantized.device):
            int8_matmul(quantized, scales, weight, weight_scale, output)
    return output


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape."""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    k = x.shape[-1]
    n, groups = weight_layout(weight, weight_scale, k, x.device)
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            quantized, scales = _int8_quantize_rows(flat, k // groups)
            int8_matmul(quantized, scales, weight, weight_scale, output)
    return output.reshape(*x.shape[:-1], n)


# ==== w4a8 ====

"""W4A8 inference: rowwise activation quantization and an INT8 tensor-core GEMM.

Weights are sign-magnitude G16 values in planar K128 storage. Each output
channel has one FP32 scale; each input channel has one FP32 inverse smoothing
factor. There is no TP layout or checkpoint conversion in this operator.
"""




@triton.jit
def _w4a8_quantize_rows(
    X, INV_SMOOTH, QUANTIZED, ROW_SCALE,
    K: tl.constexpr, PADDED_K: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row.to(tl.int64) * K + columns, columns < K, other=0).to(tl.float32)
    inverse = tl.load(INV_SMOOTH + columns, columns < K, other=0)
    values = values * inverse
    # Match FP32 scalar division in PyTorch CUDA, followed by round-to-even.
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + row.to(tl.int64) * PADDED_K + columns, quantized, columns < PADDED_K)
    tl.store(ROW_SCALE + row, scale)


@triton.jit
def packed_matmul(
    QUANTIZED, ROW_SCALE, WEIGHT, GROUP_SCALE, CHANNEL_SCALE, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, PADDED_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)

    for start in range(0, PADDED_K, BLOCK_K):
        k = start + lanes
        a = tl.load(
            QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
            rows[:, None] < M, other=0,
        )
        # One byte contains columns j and j+64 of a K128 block.
        byte_offset = (k // 128) * 64 + k % 64
        packed = tl.load(
            WEIGHT + columns[None, :].to(tl.int64) * (PADDED_K // 2) + byte_offset[:, None],
            columns[None, :] < N, other=0,
        ).to(tl.int32)
        nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
        scale = tl.load(
            GROUP_SCALE + columns[None, :].to(tl.int64) * (PADDED_K // 16) + (k // 16)[:, None],
            columns[None, :] < N, other=0,
        ).to(tl.int32)
        magnitude = (nibble & 7) * scale
        b = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)

    row_scale = tl.load(ROW_SCALE + rows, rows < M, other=0)
    channel_scale = tl.load(CHANNEL_SCALE + columns, columns < N, other=0)
    output = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
    tl.store(
        OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], output,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


def w4a8_quantize_rows(flat: Tensor, inv_smooth: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize contiguous [M, K] on the current CUDA device to INT8 [M, Kp] and FP32 [M]."""
    m, k = flat.shape
    padded_k = inv_smooth.shape[0]
    quantized = torch.empty((m, padded_k), device=flat.device, dtype=torch.int8)
    row_scale = torch.empty((m,), device=flat.device, dtype=torch.float32)
    if m:
        block = triton.next_power_of_2(padded_k)
        _w4a8_quantize_rows[(m,)](
            flat, inv_smooth, quantized, row_scale, k, padded_k, block,
            num_warps=8 if block >= 8192 else 4, enable_fp_fusion=False,
        )
    return quantized, row_scale


def packed_matmul_into(
    quantized: Tensor, row_scale: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, output: Tensor,
) -> None:
    m, n = output.shape
    packed_matmul[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
        quantized, row_scale, weight, group_scale, channel_scale, output,
        m, n, quantized.shape[1], 16, 64, 128, num_warps=4, num_stages=3, enable_fp_fusion=False,
    )


def w4a8_linear_prequantized(
    quantized: Tensor, row_scale: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, *, dtype: torch.dtype,
) -> Tensor:
    """Project contiguous W4A8 activation bytes and row scales with the matching weights."""
    m, n = quantized.shape[0], weight.shape[0]
    output = torch.empty((m, n), device=quantized.device, dtype=dtype)
    if m:
        with torch.cuda.device(quantized.device):
            packed_matmul_into(quantized, row_scale, weight, group_scale, channel_scale, output)
    return output


def w4a8_linear(
    x: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, inv_smooth: Tensor,
) -> Tensor:
    """Apply the inverse-smoothed W4A8 projection with rowwise A8 quantization.

    The floating output has x's dtype and leading dimensions. Weight padding
    is part of the stored format; activation padding is zeroed by the kernel.
    """
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("W4A8 requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1 or x.shape[-1] < 1 or weight.ndim != 2 or weight.shape[0] < 1:
        raise ValueError("W4A8 requires a nonempty input dimension and a two-dimensional weight")
    k, n = x.shape[-1], weight.shape[0]
    padded_k = triton.cdiv(k, 128) * 128
    if (weight.shape != (n, padded_k // 2) or group_scale.shape != (n, padded_k // 16)
            or channel_scale.shape != (n,) or inv_smooth.shape != (padded_k,)):
        raise ValueError("W4A8 weight/scale shapes do not match the planar K128/G16 format")
    for tensor, dtype in ((weight, torch.uint8), (group_scale, torch.uint8),
                          (channel_scale, torch.float32), (inv_smooth, torch.float32)):
        if tensor.device != x.device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("W4A8 weights and scales must have their declared dtype, be contiguous and share x's device")

    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            quantized, row_scale = w4a8_quantize_rows(flat, inv_smooth)
            packed_matmul_into(quantized, row_scale, weight, group_scale, channel_scale, output)
    return output.reshape(*x.shape[:-1], n)


# ==== moe ====

"""Device-side expert dispatch, grouped GEMM and weighted combine."""




class ExpertRouting(NamedTuple):
    token_indices: Tensor
    expert_indices: Tensor
    reverse_indices: Tensor  # [tokens, top_k] -> dispatched row.
    row_offsets: Tensor
    tile_offsets: Tensor   # [experts + 1], exclusive prefix of row tiles.


def expert_tile_rows(rows: int, experts: int) -> int:
    if rows >= 48 * experts:
        return 64
    return 32 if rows >= 16 * experts else 16


@triton.jit
def count_routes(INDICES, COUNTS, ROUTES: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(INDICES + route, route < ROUTES, other=0).to(tl.int32)
    valid = (route < ROUTES) & (expert >= 0) & (expert < EXPERTS)
    tl.atomic_add(COUNTS + expert, 1, valid, sem="relaxed")


@triton.jit
def prefix_routes(COUNTS, ROW_OFFSETS, TILE_OFFSETS, CURSORS, EXPERTS: tl.constexpr, BLOCK: tl.constexpr,
                  BLOCK_M: tl.constexpr):
    expert = tl.arange(0, BLOCK)
    counts = tl.load(COUNTS + expert, expert < EXPERTS, other=0)
    rows = tl.cumsum(counts, axis=0)
    tiles = tl.cumsum((counts + BLOCK_M - 1) // BLOCK_M, axis=0)
    tl.store(ROW_OFFSETS, 0)
    tl.store(TILE_OFFSETS, 0)
    tl.store(ROW_OFFSETS + expert + 1, rows, expert < EXPERTS)
    tl.store(TILE_OFFSETS + expert + 1, tiles, expert < EXPERTS)
    tl.store(CURSORS + expert, rows - counts, expert < EXPERTS)


@triton.jit
def scatter_routes(
    INDICES, CURSORS, TOKEN_INDICES, EXPERT_INDICES, REVERSE_INDICES,
    ROUTES: tl.constexpr, TOP_K: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = route < ROUTES
    expert = tl.load(INDICES + route, valid, other=0).to(tl.int32)
    local = valid & (expert >= 0) & (expert < EXPERTS)
    destination = tl.atomic_add(CURSORS + expert, 1, local, sem="relaxed")
    tl.store(TOKEN_INDICES + destination, route // TOP_K, local)
    tl.store(EXPERT_INDICES + destination, expert, local)
    tl.store(REVERSE_INDICES + route, tl.where(local, destination, -1), valid)


def dispatch(indices: Tensor, num_experts: int) -> ExpertRouting:
    """Group top-k routes, skipping expert IDs outside the local expert range."""
    indices = indices.contiguous()
    tokens, top_k = indices.shape
    routes = tokens * top_k
    counts = torch.zeros(num_experts, device=indices.device, dtype=torch.int32)
    cursors = torch.empty_like(counts)
    row_offsets = torch.empty(num_experts + 1, device=indices.device, dtype=torch.int32)
    tile_offsets = torch.empty_like(row_offsets)
    token_indices = torch.empty(routes, device=indices.device, dtype=torch.int32)
    expert_indices = torch.empty_like(token_indices)
    reverse_indices = torch.empty((tokens, top_k), device=indices.device, dtype=torch.int32)
    with torch.cuda.device(indices.device):
        if routes:
            count_routes[(triton.cdiv(routes, 256),)](indices, counts, routes, num_experts, 256)
        prefix_routes[(1,)](counts, row_offsets, tile_offsets, cursors, num_experts,
                            triton.next_power_of_2(num_experts), expert_tile_rows(routes, num_experts))
        if routes:
            scatter_routes[(triton.cdiv(routes, 256),)](
                indices, cursors, token_indices, expert_indices, reverse_indices, routes, top_k, num_experts, 256,
            )
    return ExpertRouting(token_indices, expert_indices, reverse_indices, row_offsets, tile_offsets)


@triton.jit
def quantize_expert_rows(
    X, TOKEN_INDICES, EXPERT_INDICES, INV_SMOOTH, QUANTIZED, ROW_SCALE,
    K: tl.constexpr, PADDED_K: tl.constexpr, GATHER: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(TOKEN_INDICES + row) if GATHER else row
    expert = tl.load(EXPERT_INDICES + row)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + source.to(tl.int64) * K + columns, columns < K, other=0).to(tl.float32)
    inverse = tl.load(INV_SMOOTH + expert.to(tl.int64) * PADDED_K + columns, columns < K, other=0)
    values = values * inverse
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + row.to(tl.int64) * PADDED_K + columns, quantized, columns < PADDED_K)
    tl.store(ROW_SCALE + row, scale)


@triton.jit
def _moe_grouped_matmul(
    QUANTIZED, ROW_SCALE, WEIGHT, GROUP_SCALE, CHANNEL_SCALE, OUTPUT, ROW_OFFSETS, TILE_OFFSETS,
    EXPERTS: tl.constexpr, N: tl.constexpr, PADDED_K: tl.constexpr, SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        # Upper bound handles empty experts whose adjacent offsets are equal.
        lower = 0
        upper = EXPERTS
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            go_right = tl.load(TILE_OFFSETS + middle) <= tile
            lower = tl.where(go_right, middle, lower)
            upper = tl.where(go_right, upper, middle)
        expert = lower.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first_row = tl.load(ROW_OFFSETS + expert)
        last_row = tl.load(ROW_OFFSETS + expert + 1)
        rows = first_row + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        columns = tl.program_id(0 if BLOCK_M == 64 else 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        lanes = tl.arange(0, BLOCK_K)
        accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
        for start in range(0, PADDED_K, BLOCK_K):
            k = start + lanes
            a = tl.load(QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
                        rows[:, None] < last_row, other=0)
            byte = (k // 128) * 64 + k % 64
            packed = tl.load(
                WEIGHT + (expert * N + columns[None, :]) * (PADDED_K // 2) + byte[:, None],
                columns[None, :] < N, other=0,
            ).to(tl.int32)
            nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
            scale = tl.load(
                GROUP_SCALE + (expert * N + columns[None, :]) * (PADDED_K // 16) + (k // 16)[:, None],
                columns[None, :] < N, other=0,
            ).to(tl.int32)
            magnitude = (nibble & 7) * scale
            b = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)
            accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        row_scale = tl.load(ROW_SCALE + rows, rows < last_row, other=0)
        channel_scale = tl.load(CHANNEL_SCALE + expert * N + columns, columns < N, other=0)
        result = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
        tl.store(OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], result,
                 (rows[:, None] < last_row) & (columns[None, :] < N))


def quantize_grouped_rows(
    x: Tensor, inv_smooth: Tensor, routing: ExpertRouting, padded_k: int, gather: bool,
) -> tuple[Tensor, Tensor]:
    rows = routing.token_indices.numel()
    quantized = torch.empty((rows, padded_k), device=x.device, dtype=torch.int8)
    row_scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(padded_k)
    quantize_expert_rows[(rows,)](
        x, routing.token_indices, routing.expert_indices, inv_smooth, quantized, row_scale,
        x.shape[-1], padded_k, gather, block, num_warps=8 if block >= 8192 else 4, enable_fp_fusion=False,
    )
    return quantized, row_scale


def grouped_w4a8_linear(
    x: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, inv_smooth: Tensor,
    routing: ExpertRouting, *, gather: bool = False,
) -> Tensor:
    """Compute all nonempty expert groups; weights have a leading expert axis."""
    x = x.contiguous()
    experts, n, packed_k = weight.shape
    padded_k = 2 * packed_k
    rows = routing.token_indices.numel()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if rows:
        block_m = expert_tile_rows(rows, experts)
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        col_tiles = triton.cdiv(n, 64)
        grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
        with torch.cuda.device(x.device):
            quantized, row_scale = quantize_grouped_rows(x, inv_smooth, routing, padded_k, gather)
            _moe_grouped_matmul[grid](
                quantized, row_scale, weight, group_scale, channel_scale, output,
                routing.row_offsets, routing.tile_offsets, experts, n, padded_k, experts.bit_length(),
                block_m, 64, 128, num_warps=4, num_stages=3, enable_fp_fusion=False,
            )
    return output


@triton.jit
def grouped_bf16_matmul(
    X, WEIGHT, OUTPUT, TOKEN_INDICES, ROW_OFFSETS, TILE_OFFSETS,
    EXPERTS: tl.constexpr, K: tl.constexpr, N: tl.constexpr, SEARCH_STEPS: tl.constexpr, GATHER: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        # Upper bound handles empty experts whose adjacent offsets are equal.
        lower = 0
        upper = EXPERTS
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            go_right = tl.load(TILE_OFFSETS + middle) <= tile
            lower = tl.where(go_right, middle, lower)
            upper = tl.where(go_right, upper, middle)
        expert = lower.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first_row = tl.load(ROW_OFFSETS + expert)
        last_row = tl.load(ROW_OFFSETS + expert + 1)
        rows = first_row + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        valid_rows = rows < last_row
        source = tl.load(TOKEN_INDICES + rows, valid_rows, other=0) if GATHER else rows
        columns = tl.program_id(0 if BLOCK_M == 64 else 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        lanes = tl.arange(0, BLOCK_K)
        accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for start in range(0, K, BLOCK_K):
            k = start + lanes
            a = tl.load(
                X + source[:, None].to(tl.int64) * K + k[None, :],
                valid_rows[:, None] & (k[None, :] < K), other=0,
            )
            b = tl.load(
                WEIGHT + (expert * K + k[:, None]) * N + columns[None, :],
                (k[:, None] < K) & (columns[None, :] < N), other=0,
            )
            accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
        tl.store(OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :], accumulator,
                 valid_rows[:, None] & (columns[None, :] < N))


def grouped_bf16_linear(
    x: Tensor, weight: Tensor, routing: ExpertRouting, *, gather: bool = False,
) -> Tensor:
    """Compute BF16 expert GEMMs in dispatched row order with [expert, input, output] weights."""
    experts, k, n = weight.shape
    if x.shape[-1] != k:
        raise ValueError(f"Expected {k} input channels, got {x.shape[-1]}")
    x = x.contiguous()
    rows = routing.token_indices.numel()
    output = x.new_empty((rows, n), dtype=torch.bfloat16)
    if rows:
        block_m = expert_tile_rows(rows, experts)
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        col_tiles = triton.cdiv(n, 64)
        grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
        with torch.cuda.device(x.device):
            grouped_bf16_matmul[grid](
                x, weight, output, routing.token_indices, routing.row_offsets, routing.tile_offsets,
                experts, k, n, experts.bit_length(), gather, block_m, 64, 64, num_warps=4, num_stages=3,
            )
    return output


@triton.jit
def combine_routes(VALUES, REVERSE_INDICES, WEIGHTS, OUTPUT, TOKENS: tl.constexpr, N: tl.constexpr,
                   TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token, channel = offset // N, offset % N
    valid = token < TOKENS
    result = tl.full((BLOCK,), 0.0, tl.float32)
    for slot in tl.static_range(TOP_K):
        route = tl.load(REVERSE_INDICES + token * TOP_K + slot, valid, other=0)
        value = tl.load(VALUES + route.to(tl.int64) * N + channel, valid & (route >= 0), other=0).to(tl.float32)
        weight = tl.load(WEIGHTS + token * TOP_K + slot, valid, other=0).to(tl.float32)
        result = tl.fma(value, weight, result)
    tl.store(OUTPUT + offset, result, valid)


def combine(values: Tensor, weights: Tensor, routing: ExpertRouting, *, output_dtype=None) -> Tensor:
    """Accumulate in original top-k slot order in FP32, then cast once."""
    weights = weights.contiguous()
    tokens, top_k = weights.shape
    channels = values.shape[-1]
    output = torch.empty((tokens, channels), device=values.device, dtype=output_dtype or values.dtype)
    if tokens:
        with torch.cuda.device(values.device):
            combine_routes[(triton.cdiv(tokens * channels, 256),)](
                values, routing.reverse_indices, weights, output, tokens, channels, top_k, 256,
                enable_fp_fusion=False,
            )
    return output


# ==== refiner_ops ====

"""Fused refiner ops: post-RMS modulation and SwiGLU + FC2 activation quantization."""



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
            int8_matmul(quantized, scales, fc2.weight, fc2.weight_scale, output)
    output = output.reshape(*x.shape[:-1], n)
    return output if fc2.bias is None else output + fc2.bias
