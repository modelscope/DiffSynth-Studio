# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Flash-MH-MoE inference subset (vendored from orig).

Routing/sorting in pure PyTorch; forward GEMM as a fused Triton kernel
(gather -> GEMM(gate,up) -> SwiGLU7 -> GEMM(down) -> scatter) with a
deterministic sequential-scatter mode for bit-exact reproducibility.
"""

from __future__ import annotations

import math
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = [
    "compute_topk_probs_and_indices",
    "flash_mh_moe_global_sort",
    "flash_mh_moe_fwd",
]

TopKScoreFunc: TypeAlias = Literal["softmax", "sigmoid"]


# ═══════════════════════════════════════════════════════════════════════════
#  Routing: top-k probabilities/indices and CSR sort
# ═══════════════════════════════════════════════════════════════════════════


def _compute_topk_probs_and_indices_torch_impl(
    router_logits: torch.Tensor,
    top_k: int,
    score_func: TopKScoreFunc = "softmax",
    expert_bias: torch.Tensor | None = None,
    num_virtual_group: int = 1,
    topk_virtual_group: int = 0,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    use_score_matrix_for_topk_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, S, E = router_logits.shape
    K = top_k

    match score_func:
        case "softmax":
            router_scores = F.softmax(router_logits, dim=-1)
        case "sigmoid":
            router_scores = F.sigmoid(router_logits)
        case _:
            raise ValueError(f"Unknown score_func: {score_func}")

    # Aux-free bias for topk selection (not for actual probs)
    topk_scores = router_scores
    if expert_bias is not None:
        bias = expert_bias.view(H, 1, E)
        topk_scores = topk_scores + bias

    if num_virtual_group > 1:
        assert (
            topk_virtual_group > 0 and topk_virtual_group <= num_virtual_group
        ), f"topk_virtual_group ({topk_virtual_group}) must be in (0, num_virtual_group ({num_virtual_group})]"
        assert (
            E % num_virtual_group == 0
        ), f"num_experts ({E}) must be divisible by num_virtual_group ({num_virtual_group})"
        experts_per_group = E // num_virtual_group

        group_scores = (
            topk_scores.view(H, S, num_virtual_group, experts_per_group)
            .topk(min(2, experts_per_group), dim=-1)[0]
            .sum(dim=-1)
        )
        _, group_idx = torch.topk(
            group_scores,
            k=topk_virtual_group,
            dim=-1,
            sorted=False,
        )
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(-1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(H, S, num_virtual_group, experts_per_group)
            .reshape(H, S, E)
        )
        scores_for_choice = topk_scores.masked_fill(~score_mask.bool(), 0.0)
        _, topk_indices = torch.topk(scores_for_choice, k=K, dim=-1, sorted=False)
    else:
        _, topk_indices = torch.topk(topk_scores, K, dim=-1)

    if use_score_matrix_for_topk_probs:
        # Original variant: normalize the global score matrix before gathering.
        # Mathematically equivalent to the gather-then-normalize branch below,
        # but numerically different (normalization over different value sets);
        # kept to reproduce old results exactly if needed.
        global_routing_matrix = torch.zeros(
            H, S, E, device=topk_indices.device, dtype=torch.int32
        ).scatter_(-1, topk_indices, 1)
        global_score_matrix = global_routing_matrix * router_scores
        if route_norm:
            global_score_matrix = F.normalize(
                global_score_matrix, p=1, dim=-1, eps=norm_eps
            )
        topk_probs = global_score_matrix.gather(-1, topk_indices)
    else:
        # topk_indices come from topk_scores (biased/masked); gather final probs
        # from the unbiased router_scores.
        topk_probs = router_scores.gather(-1, topk_indices)
        if route_norm:
            topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)

    return topk_probs, topk_indices


score_func_name2id_map = {
    "softmax": 0,
    "sigmoid": 1,
}


def compute_topk_probs_and_indices(
    router_logits: torch.Tensor,
    top_k: int,
    score_func: TopKScoreFunc = "softmax",
    expert_bias: torch.Tensor | None = None,
    num_virtual_group: int = 1,
    topk_virtual_group: int = 0,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-k probabilities and indices from router logits [H, S, E].

    expert_bias ([H, E]) biases only the top-k selection, not the gathered
    probabilities. num_virtual_group > 1 enables two-stage group-then-expert
    selection. route_norm L1-normalizes the gathered top-k probs.
    """
    return _compute_topk_probs_and_indices_torch_impl(
        router_logits=router_logits,
        top_k=top_k,
        score_func=score_func,
        expert_bias=expert_bias,
        num_virtual_group=num_virtual_group,
        topk_virtual_group=topk_virtual_group,
        route_norm=route_norm,
        norm_eps=norm_eps,
    )


def flash_mh_moe_global_sort(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map per-head expert ids to global [0, H*E) and argsort into CSR format.

    Returns gather_ids (T,) int32, probs_sorted (T,) fp32, expert_offsets
    (H*E+1,) long.
    """
    H, S, K = topk_indices.shape
    E = num_experts
    device = topk_indices.device

    head_offset = torch.arange(H, device=device).view(H, 1, 1) * E
    global_indices = topk_indices + head_offset

    flat_indices = global_indices.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_token_ids = (
        torch.arange(S, device=device).view(1, S, 1).expand(H, S, K).reshape(-1)
    )

    sorted_order = flat_indices.argsort(stable=True)
    gather_ids = flat_token_ids[sorted_order].to(torch.int32)
    probs_sorted = flat_probs[sorted_order].float()

    expert_counts = torch.zeros(H * E, device=device, dtype=torch.long)
    expert_counts.scatter_add_(
        0,
        flat_indices[sorted_order],
        torch.ones_like(sorted_order, dtype=torch.long),
    )
    expert_offsets = torch.zeros(H * E + 1, device=device, dtype=torch.long)
    expert_offsets[1:] = expert_counts.cumsum(0)

    return gather_ids, probs_sorted, expert_offsets


# ═══════════════════════════════════════════════════════════════════════════
#  Fused Triton forward kernel
# ═══════════════════════════════════════════════════════════════════════════

SWIGLU7_ALPHA = tl.constexpr(1.702)
SWIGLU7_LIMIT = tl.constexpr(7.0)
SWIGLU7_BIAS = tl.constexpr(1.0)


@triton.jit
def _swiglu7_fwd(gate, up, out_dtype: tl.constexpr):
    gate_clamped = tl.minimum(gate, SWIGLU7_LIMIT)
    up_clamped = tl.maximum(tl.minimum(up, SWIGLU7_LIMIT), -SWIGLU7_LIMIT)
    sig = tl.sigmoid(SWIGLU7_ALPHA * gate_clamped)
    swish = gate_clamped * sig
    return (swish * (up_clamped + SWIGLU7_BIAS)).to(out_dtype)


@triton.jit
def _binary_search_expert_id(
    cu_expert_tile_counts_ptr,
    tile_id,
    NUM_EXPERTS: tl.constexpr,
    LOG2_NUM_EXPERTS: tl.constexpr,
):
    lo = 0
    hi = NUM_EXPERTS
    for _ in tl.static_range(0, LOG2_NUM_EXPERTS + 1):
        mid = (lo + hi + 1) // 2
        below = tl.load(cu_expert_tile_counts_ptr + mid) <= tile_id
        lo = tl.where(below, mid, lo)
        hi = tl.where(below, hi, mid - 1)
    return lo


@triton.jit
def _mh_moe_fwd_kernel(
    x_ptr,
    wg_ptr,
    wu_ptr,
    wd_ptr,
    y_ptr,
    gather_ids_ptr,
    probs_ptr,
    expert_offsets_ptr,
    cu_expert_tile_counts_ptr,
    stride_x_s,
    stride_x_h,
    stride_x_dh,
    stride_wg_ne,
    stride_wg_dh,
    stride_wg_de,
    stride_wu_ne,
    stride_wu_dh,
    stride_wu_de,
    stride_wd_ne,
    stride_wd_de,
    stride_wd_dh,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    D_HEAD: tl.constexpr,
    D_EXPERT: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOG2_NUM_EXPERTS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    BLOCK_DE: tl.constexpr,
    ACC_DTYPE: tl.constexpr = tl.float32,
    DETERMINISTIC: tl.constexpr = False,
):
    tile_id = tl.program_id(0)

    total_tiles = tl.load(cu_expert_tile_counts_ptr + NUM_EXPERTS)
    if tile_id >= total_tiles:
        return

    expert_id = _binary_search_expert_id(
        cu_expert_tile_counts_ptr, tile_id, NUM_EXPERTS, LOG2_NUM_EXPERTS
    )
    expert_id_i64 = expert_id.to(tl.int64)
    head_id = expert_id // (NUM_EXPERTS // NUM_HEADS)

    tile_in_expert = tile_id - tl.load(cu_expert_tile_counts_ptr + expert_id)
    token_start = tl.load(expert_offsets_ptr + expert_id) + tile_in_expert * BLOCK_T
    expert_end = tl.load(expert_offsets_ptr + expert_id + 1)
    n = tl.minimum(token_start + BLOCK_T, expert_end) - token_start

    block_dh_offs = tl.arange(0, BLOCK_DH)
    block_de_offs = tl.arange(0, BLOCK_DE)
    block_t_offs = tl.arange(0, BLOCK_T)
    dh_offs = tl.arange(0, D_HEAD)

    block_token_offs = token_start + block_t_offs
    block_token_mask = block_t_offs < n

    gather_ids = tl.load(
        gather_ids_ptr + block_token_offs, mask=block_token_mask, other=0
    )
    probs = tl.load(probs_ptr + block_token_offs, mask=block_token_mask, other=0.0)
    x_offs = gather_ids * stride_x_s + head_id * stride_x_h

    y_acc = tl.zeros([BLOCK_T, D_HEAD], dtype=ACC_DTYPE)
    for dexpert_start in tl.range(0, D_EXPERT, BLOCK_DE):
        dexpert_block_offs = dexpert_start + block_de_offs

        gate_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=ACC_DTYPE)
        up_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=ACC_DTYPE)
        for dhead_start in tl.static_range(0, D_HEAD, BLOCK_DH):
            dhead_block_offs = dhead_start + block_dh_offs

            x_block = tl.load(
                x_ptr + x_offs[:, None] + dhead_block_offs[None, :] * stride_x_dh,
                mask=block_token_mask[:, None],
                other=0.0,
            )
            w_gate = tl.load(
                wg_ptr
                + expert_id_i64 * stride_wg_ne
                + dhead_block_offs[:, None] * stride_wg_dh
                + dexpert_block_offs[None, :] * stride_wg_de
            )
            w_up = tl.load(
                wu_ptr
                + expert_id_i64 * stride_wu_ne
                + dhead_block_offs[:, None] * stride_wu_dh
                + dexpert_block_offs[None, :] * stride_wu_de
            )

            gate_acc += tl.dot(x_block, w_gate)
            up_acc += tl.dot(x_block, w_up)

        hidden = _swiglu7_fwd(gate_acc, up_acc, wd_ptr.dtype.element_ty)

        w_down = tl.load(
            wd_ptr
            + expert_id_i64 * stride_wd_ne
            + dexpert_block_offs[:, None] * stride_wd_de
            + dh_offs[None, :] * stride_wd_dh
        )

        y_acc += tl.dot(hidden, w_down)

    y_acc = y_acc * probs[:, None]

    if DETERMINISTIC:
        # Store to flat (T, D_HEAD) buffer; host scatter_back accumulates deterministically.
        y_ptrs = (
            y_ptr
            + block_token_offs[:, None] * stride_y_s
            + dh_offs[None, :] * stride_y_dh
        )
        tl.store(
            y_ptrs,
            y_acc.to(y_ptr.dtype.element_ty),
            mask=block_token_mask[:, None],
        )
    else:
        # Scatter-reduce by atomic add into (S, H, D_HEAD).
        y_offs = gather_ids * stride_y_s + head_id * stride_y_h
        y_ptrs = y_ptr + y_offs[:, None] + dh_offs[None, :] * stride_y_dh
        tl.atomic_add(
            y_ptrs,
            y_acc.to(y_ptr.dtype.element_ty),
            mask=block_token_mask[:, None],
        )


def _scatter_back(
    y_sorted: torch.Tensor,
    ref_y: torch.Tensor,
    gather_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    num_flatten_experts: int,
    num_heads: int,
) -> torch.Tensor:
    """Scatter prob-weighted expert outputs back to (S, H, D) deterministically."""
    H, D = ref_y.size(1), ref_y.size(2)
    num_experts_per_head = num_flatten_experts // num_heads

    y = torch.zeros_like(ref_y).view(-1, D)  # (S*H, D)

    expert_seqlens = expert_offsets.diff()
    head_id_values = torch.arange(num_flatten_experts, device=gather_ids.device) // num_experts_per_head
    head_ids = torch.repeat_interleave(head_id_values, expert_seqlens)

    if num_heads == 1:
        scatter_idx = gather_ids.long()
    else:
        scatter_idx = gather_ids.long() * num_heads + head_ids.long()

    scatter_idx = scatter_idx.unsqueeze(-1).expand_as(y_sorted)
    y.scatter_add_(0, scatter_idx, y_sorted.to(y.dtype))

    return y.view_as(ref_y)


def _select_block_config() -> tuple[int, int, int, int, int]:
    """(BLOCK_T, BLOCK_DH, BLOCK_DE, NUM_STAGES, NUM_WARPS) for d_head=256."""
    major, _ = torch.cuda.get_device_capability()
    if major >= 10:  # Blackwell
        return (128, 64, 32, 2, 8)
    return (128, 64, 32, 2, 8)  # Hopper


def mh_moe_fwd_func(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    deterministic: bool = False,
) -> torch.Tensor:
    """Triton multi-head MoE forward: gather → gate/up GEMM → SwiGLU7 → down GEMM → scatter.

    When ``deterministic=True``, the kernel writes per-expert outputs to a flat buffer
    and the host performs a sequential scatter_back for bit-exact reproducibility.

    Args:
        x: (S, H, d_head)
        gather_ids: (T,) int32
        probs: (T,) float32
        expert_offsets: (H*E+1,) int32/int64
        W_gate: (H*E, d_head, d_expert)
        W_up: (H*E, d_head, d_expert)
        W_down: (H*E, d_expert, d_head)
        deterministic: use sequential scatter for reproducibility
    """
    T = gather_ids.size(0)
    if T == 0:
        return torch.zeros_like(x)

    num_heads = x.size(1)
    d_head, d_expert = x.size(2), W_down.size(1)

    BLOCK_T, BLOCK_DH, BLOCK_DE, NUM_STAGES, NUM_WARPS = _select_block_config()
    assert d_head % BLOCK_DH == 0, f"d_head={d_head} must be divisible by {BLOCK_DH}"
    assert d_expert % BLOCK_DE == 0, f"d_expert={d_expert} must be divisible by {BLOCK_DE}"

    if deterministic:
        y = torch.empty(T, 1, d_head, device=x.device, dtype=x.dtype)
    else:
        y = torch.zeros_like(x)

    num_flatten_experts = expert_offsets.size(0) - 1
    num_flatten_experts_log2 = max(1, math.ceil(math.log2(max(num_flatten_experts, 1) + 1)))

    expert_token_counts = expert_offsets.diff()
    expert_tile_counts = (expert_token_counts + BLOCK_T - 1) // BLOCK_T
    cu_expert_tile_counts = torch.cat([
        torch.zeros(1, dtype=torch.int32, device=expert_offsets.device),
        torch.cumsum(expert_tile_counts, dim=0, dtype=torch.int32),
    ])

    grid_size = (T + BLOCK_T - 1) // BLOCK_T + num_flatten_experts

    _mh_moe_fwd_kernel[(grid_size,)](
        x_ptr=x,
        wg_ptr=W_gate,
        wu_ptr=W_up,
        wd_ptr=W_down,
        y_ptr=y,
        gather_ids_ptr=gather_ids,
        probs_ptr=probs,
        expert_offsets_ptr=expert_offsets,
        cu_expert_tile_counts_ptr=cu_expert_tile_counts,
        stride_x_s=x.stride(0),
        stride_x_h=x.stride(1),
        stride_x_dh=x.stride(2),
        stride_wg_ne=W_gate.stride(0),
        stride_wg_dh=W_gate.stride(1),
        stride_wg_de=W_gate.stride(2),
        stride_wu_ne=W_up.stride(0),
        stride_wu_dh=W_up.stride(1),
        stride_wu_de=W_up.stride(2),
        stride_wd_ne=W_down.stride(0),
        stride_wd_de=W_down.stride(1),
        stride_wd_dh=W_down.stride(2),
        stride_y_s=y.stride(0),
        stride_y_h=y.stride(1),
        stride_y_dh=y.stride(2),
        D_HEAD=d_head,
        D_EXPERT=d_expert,
        NUM_HEADS=num_heads,
        NUM_EXPERTS=num_flatten_experts,
        LOG2_NUM_EXPERTS=num_flatten_experts_log2,
        BLOCK_T=BLOCK_T,
        BLOCK_DH=BLOCK_DH,
        BLOCK_DE=BLOCK_DE,
        ACC_DTYPE=tl.float32,
        DETERMINISTIC=deterministic,
        num_stages=NUM_STAGES,
        num_warps=NUM_WARPS,
    )

    if deterministic:
        y = _scatter_back(
            y_sorted=y.view(T, d_head),
            ref_y=x,
            gather_ids=gather_ids,
            expert_offsets=expert_offsets,
            num_flatten_experts=num_flatten_experts,
            num_heads=num_heads,
        )

    return y


# ═══════════════════════════════════════════════════════════════════════════
#  Public forward (deterministic-mode / bf16-atomic probe dispatch)
# ═══════════════════════════════════════════════════════════════════════════


_atomic_bf16_ok = None


def _atomic_bf16_supported() -> bool:
    """One-shot probe: some accelerators lack bf16 tl.atomic_add; fall back to
    the deterministic host scatter path there."""
    global _atomic_bf16_ok
    if _atomic_bf16_ok is None:
        try:
            @triton.jit
            def _probe(p):
                tl.atomic_add(p + tl.arange(0, 1), tl.full((1,), 1.0, tl.bfloat16))

            buf = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
            _probe[(1,)](buf)
            torch.cuda.synchronize()
            _atomic_bf16_ok = bool(buf.item() == 1.0)
        except Exception:
            _atomic_bf16_ok = False
    return _atomic_bf16_ok


def flash_mh_moe_fwd(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
) -> torch.Tensor:
    """Flash-MH-MoE forward: gather → gate/up GEMM → SwiGLU7 → down GEMM → scatter.

    When bf16 atomics are unsupported on the device, uses sequential scatter for
    bit-exact reproducibility.
    """
    return mh_moe_fwd_func(
        x=x,
        gather_ids=gather_ids,
        probs=probs,
        expert_offsets=expert_offsets,
        W_gate=W_gate,
        W_up=W_up,
        W_down=W_down,
        deterministic=not _atomic_bf16_supported(),
    )