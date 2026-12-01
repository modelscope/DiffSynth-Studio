"""MAGI-2 kernels: mHC/RMSNorm, multi-head MoE, and refiner block-window attention.

Sections separated by banner comments. mHC/MoE kernels are vendored from orig
(fp32 accumulation matches orig kernel order); block-window has a portable triton
kernel (default) and a flex_attention fallback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch.nn.attention.flex_attention import BlockMask

from ..core.attention.flex_attention import get_flex_attention_func


# ========================================================================
#  mHC + RMSNorm triton kernels (vendored from orig)
# ========================================================================

@triton.jit
def _multi_head_rms_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    weight_bias,
    eps,
    x_stride_t,
    x_stride_h,
    x_stride_d,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    weight_stride_h,
    weight_stride_d,
    T,
    D: tl.constexpr,
    acc_dtype: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    block_idx_t = tl.program_id(0)
    h = tl.program_id(1)
    t_start = block_idx_t * BLOCK_SIZE_T
    d_block_offs = tl.arange(0, BLOCK_SIZE_D)

    for t_off in tl.static_range(0, BLOCK_SIZE_T):
        t = t_start + t_off

        if t < T:
            x_start_ptr = x_ptr + t * x_stride_t + h * x_stride_h
            out_start_ptr = out_ptr + t * out_stride_t + h * out_stride_h
            weight_start_ptr = weight_ptr + h * weight_stride_h

            rms_sum = tl.zeros([], dtype=acc_dtype)
            for d_block_start in tl.static_range(0, D, BLOCK_SIZE_D):
                d_ptrs = d_block_start + d_block_offs
                d_mask = d_ptrs < D
                x = tl.load(
                    x_start_ptr + d_ptrs * x_stride_d, mask=d_mask, other=0.0
                ).to(acc_dtype)
                rms_sum += tl.sum(x * x, axis=0)

            rms_norm_inv = tl.rsqrt(rms_sum / D + eps)

            for d_block_start in tl.static_range(0, D, BLOCK_SIZE_D):
                d_ptrs = d_block_start + d_block_offs
                d_mask = d_ptrs < D
                x = tl.load(
                    x_start_ptr + d_ptrs * x_stride_d, mask=d_mask, other=0.0
                ).to(acc_dtype)
                weight = tl.load(
                    weight_start_ptr + d_ptrs * weight_stride_d, mask=d_mask, other=0.0
                ).to(acc_dtype)
                out = x * rms_norm_inv * (weight + weight_bias)
                tl.store(out_start_ptr + d_ptrs * out_stride_d, out, mask=d_mask)


def _multi_head_rms_norm_fwd_op(
    t: torch.Tensor,
    w: torch.Tensor,
    weight_bias: float,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty(t.shape, dtype=out_dtype, device=t.device)
    T, H, D = t.shape
    block_size_d = min(8192, triton.next_power_of_2(D))
    block_size_t = 1
    grid = (triton.cdiv(T, block_size_t), H)

    wrap_triton(_multi_head_rms_norm_fwd_kernel)[grid](
        t,
        out,
        w,
        weight_bias,
        eps,
        t.stride(0),
        t.stride(1),
        t.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        w.stride(0),
        w.stride(1),
        T,
        D,
        acc_dtype=tl.float32,
        BLOCK_SIZE_T=block_size_t,
        BLOCK_SIZE_D=block_size_d,
    )
    return out


@triton.jit
def _grouped_multi_head_rms_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    cu_group_sizes_ptr,
    weight_bias,
    eps,
    x_stride_t,
    x_stride_b,
    x_stride_h,
    x_stride_d,
    out_stride_t,
    out_stride_b,
    out_stride_h,
    out_stride_d,
    weight_stride_g,
    weight_stride_h,
    weight_stride_d,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    acc_dtype: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    block_idx_t = tl.program_id(0)
    h = tl.program_id(1)

    g = -1
    t_start = -1

    accum_blocks = 0
    for curr_g in range(G):
        g_start = tl.load(cu_group_sizes_ptr + curr_g)
        g_end = tl.load(cu_group_sizes_ptr + curr_g + 1)
        g_size = g_end - g_start
        g_blocks = tl.cdiv(g_size, BLOCK_SIZE_T)

        is_in_group = (block_idx_t >= accum_blocks) & (
            block_idx_t < accum_blocks + g_blocks
        )
        if is_in_group:
            g = curr_g
            rel_block_idx = block_idx_t - accum_blocks
            t_start = g_start + rel_block_idx * BLOCK_SIZE_T

        accum_blocks += g_blocks

    if g == -1:
        return

    t_end = tl.load(cu_group_sizes_ptr + g + 1)
    d_block_offs = tl.arange(0, BLOCK_SIZE_D)

    for t_off in tl.static_range(0, BLOCK_SIZE_T):
        t = t_start + t_off

        if (t < t_end) & (t < T):
            for b in tl.static_range(0, B):
                x_start_ptr = x_ptr + t * x_stride_t + b * x_stride_b + h * x_stride_h
                out_start_ptr = (
                    out_ptr + t * out_stride_t + b * out_stride_b + h * out_stride_h
                )
                weight_start_ptr = (
                    weight_ptr + g * weight_stride_g + h * weight_stride_h
                )

                rms_sum = tl.zeros([], dtype=acc_dtype)
                for d_block_start in tl.static_range(0, D, BLOCK_SIZE_D):
                    d_ptrs = d_block_start + d_block_offs
                    d_mask = d_ptrs < D
                    x = tl.load(
                        x_start_ptr + d_ptrs * x_stride_d, mask=d_mask, other=0.0
                    ).to(acc_dtype)
                    rms_sum += tl.sum(x * x, axis=0)

                rms_norm_inv = tl.rsqrt(rms_sum / D + eps)

                for d_block_start in tl.static_range(0, D, BLOCK_SIZE_D):
                    d_ptrs = d_block_start + d_block_offs
                    d_mask = d_ptrs < D
                    x = tl.load(
                        x_start_ptr + d_ptrs * x_stride_d, mask=d_mask, other=0.0
                    ).to(acc_dtype)
                    weight = tl.load(
                        weight_start_ptr + d_ptrs * weight_stride_d,
                        mask=d_mask,
                        other=0.0,
                    ).to(acc_dtype)
                    out = x * rms_norm_inv * (weight + weight_bias)
                    tl.store(out_start_ptr + d_ptrs * out_stride_d, out, mask=d_mask)


def _grouped_multi_head_rms_norm_fwd_op(
    t: torch.Tensor,
    w: torch.Tensor,
    cu_group_sizes: torch.Tensor,
    weight_bias: float,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty(t.shape, dtype=out_dtype, device=t.device)
    T, B, H, D = t.shape
    G = w.shape[0]
    block_size_d = min(8192, triton.next_power_of_2(D))
    block_size_t = 1
    grid = (triton.cdiv(T, block_size_t), H, 1)

    wrap_triton(_grouped_multi_head_rms_norm_fwd_kernel)[grid](
        t,
        out,
        w,
        cu_group_sizes,
        weight_bias,
        eps,
        t.stride(0),
        t.stride(1),
        t.stride(2),
        t.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        T,
        B,
        H,
        D,
        G,
        acc_dtype=tl.float32,
        BLOCK_SIZE_T=block_size_t,
        BLOCK_SIZE_D=block_size_d,
    )
    return out


def _shape_as_grouped_heads(
    x: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[int, int]:
    seqlen = x.shape[0]
    if x.shape[-1] == num_heads * head_dim:
        hidden = num_heads * head_dim
        return seqlen, x.numel() // (seqlen * hidden)
    if x.dim() >= 3 and x.shape[-2] == num_heads and x.shape[-1] == head_dim:
        hidden = num_heads * head_dim
        return seqlen, x.numel() // (seqlen * hidden)
    raise AssertionError(
        "x must have shape [t, *batch_dims, num_heads * head_dim] "
        "or [t, *batch_dims, num_heads, head_dim]."
    )


def _multi_head_rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float,
    weight_bias: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    t = x.view(-1, num_heads, head_dim)
    w = weight.view(num_heads, head_dim)
    return _multi_head_rms_norm_fwd_op(t, w, weight_bias, eps, out_dtype).view_as(x)


def _grouped_multi_head_rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_groups: int,
    num_heads: int,
    head_dim: int,
    cu_group_sizes: torch.Tensor,
    eps: float,
    weight_bias: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    seqlen, batch = _shape_as_grouped_heads(x, num_heads, head_dim)
    t = x.view(seqlen, batch, num_heads, head_dim)
    w = weight.view(num_groups, num_heads, head_dim)
    return _grouped_multi_head_rms_norm_fwd_op(
        t, w, cu_group_sizes.contiguous(), weight_bias, eps, out_dtype
    ).view_as(x)


@triton.jit
def _sigmoid_affine_fwd_kernel(
    x_ptr,
    alpha_ptr,
    bias_ptr,
    out_ptr,
    n_elements,
    matmul_scale,
    sigmoid_scale,
    n_cols: tl.constexpr,
    block_size: tl.constexpr,
):
    block_start = tl.program_id(0) * block_size
    offsets = block_start + tl.arange(0, block_size)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    alpha = tl.load(alpha_ptr)
    bias = tl.load(bias_ptr + offsets % n_cols, mask=mask)
    out = sigmoid_scale * tl.sigmoid(alpha * matmul_scale * x + bias)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


def _triton_sigmoid_affine_forward(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    sigmoid_scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    x = x.contiguous()
    alpha = alpha.contiguous()
    bias = bias.contiguous()
    out = torch.empty_like(x, dtype=out_dtype)
    block_size = 256
    grid = (triton.cdiv(x.numel(), block_size),)
    wrap_triton(_sigmoid_affine_fwd_kernel)[grid](
        x,
        alpha,
        bias,
        out,
        x.numel(),
        matmul_scale,
        sigmoid_scale,
        x.shape[-1],
        block_size,
    )
    return out

@triton.jit
def _sinkhorn_knopp_affine_fwd_kernel(
    x_ptr,
    alpha_ptr,
    bias_ptr,
    out_ptr,
    scale,
    sk_eps,
    stride_xb,
    stride_xr,
    stride_xc,
    stride_ob,
    stride_or,
    stride_oc,
    n_batch,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    num_iters: tl.constexpr,
    block_batch: tl.constexpr,
    block_r: tl.constexpr,
    block_c: tl.constexpr,
):
    batch_pid = tl.program_id(0)
    batch_offsets = batch_pid * block_batch + tl.arange(0, block_batch)
    batch_mask = batch_offsets < n_batch
    row_offsets = tl.arange(0, block_r)
    col_offsets = tl.arange(0, block_c)
    mask = (
        batch_mask[:, None, None]
        & (row_offsets[None, :, None] < n_rows)
        & (col_offsets[None, None, :] < n_cols)
    )

    x = tl.load(
        x_ptr
        + batch_offsets[:, None, None] * stride_xb
        + row_offsets[None, :, None] * stride_xr
        + col_offsets[None, None, :] * stride_xc,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    alpha = tl.load(alpha_ptr).to(tl.float32)
    bias = tl.load(
        bias_ptr + row_offsets[:, None] * stride_xr + col_offsets[None, :] * stride_xc,
        mask=(row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols),
        other=0.0,
    ).to(tl.float32)

    h = alpha * scale * x + bias
    h_max = tl.max(tl.max(tl.where(mask, h, -float("inf")), axis=2), axis=1)
    h_max = tl.where(h_max == -float("inf"), 0.0, h_max)
    m = tl.exp(h - h_max[:, None, None])
    for _ in range(num_iters):
        col_sum = tl.sum(m, axis=1)
        m = m / (col_sum[:, None, :] + sk_eps)
        row_sum = tl.sum(m, axis=2)
        m = m / (row_sum[:, :, None] + sk_eps)

    tl.store(
        out_ptr
        + batch_offsets[:, None, None] * stride_ob
        + row_offsets[None, :, None] * stride_or
        + col_offsets[None, None, :] * stride_oc,
        m.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _triton_sinkhorn_knopp_affine_forward(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    num_sk_iters: int,
    sk_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    x = x.contiguous()
    alpha = alpha.contiguous()
    bias = bias.contiguous()
    t, n_rows, n_cols = x.shape
    out = torch.empty_like(x, dtype=out_dtype)
    block_r = triton.next_power_of_2(n_rows)
    block_c = triton.next_power_of_2(n_cols)
    block_batch = max(1, 256 // (block_r * block_c))
    grid = (triton.cdiv(t, block_batch),)
    wrap_triton(_sinkhorn_knopp_affine_fwd_kernel)[grid](
        x,
        alpha,
        bias,
        out,
        matmul_scale,
        sk_eps,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        t,
        n_rows,
        n_cols,
        num_sk_iters,
        block_batch,
        block_r,
        block_c,
    )
    return out

@triton.jit
def _apply_hpre_fwd_kernel(
    h_pre_ptr,
    x_ptr,
    out_ptr,
    hpre_stride_t,
    hpre_stride_n,
    x_stride_t,
    x_stride_n,
    x_stride_c,
    out_stride_t,
    out_stride_c,
    n_stream: tl.constexpr,
    hidden_size: tl.constexpr,
    block_size_c: tl.constexpr,
):
    t = tl.program_id(0)
    n_offsets = tl.arange(0, n_stream)
    c_offsets_base = tl.arange(0, block_size_c)
    hpre = tl.load(h_pre_ptr + t * hpre_stride_t + n_offsets * hpre_stride_n).to(
        tl.float32
    )[:, None]

    for c_start in tl.range(0, hidden_size, block_size_c):
        c_offsets = c_start + c_offsets_base
        c_mask = c_offsets < hidden_size
        x = tl.load(
            x_ptr
            + t * x_stride_t
            + n_offsets[:, None] * x_stride_n
            + c_offsets[None, :] * x_stride_c,
            mask=c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(hpre * x, axis=0)
        tl.store(
            out_ptr + t * out_stride_t + c_offsets * out_stride_c, out, mask=c_mask
        )


def _triton_apply_hpre_forward(h_pre: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    _, n_stream, hidden_size = x.shape
    out = torch.empty((x.size(0), hidden_size), device=x.device, dtype=x.dtype)
    block_size_c = min(1024, triton.next_power_of_2(max(1, hidden_size // 2)))
    grid = (x.size(0),)
    wrap_triton(_apply_hpre_fwd_kernel)[grid](
        h_pre,
        x,
        out,
        h_pre.stride(0),
        h_pre.stride(1),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        n_stream,
        hidden_size,
        block_size_c,
        num_warps=4,
    )
    return out


@triton.jit
def _hyper_connect_fwd_kernel(
    res_ptr,
    out_ptr,
    h_post_ptr,
    h_res_ptr,
    output_ptr,
    stride_res_t,
    stride_res_n,
    stride_res_c,
    stride_out_t,
    stride_out_c,
    stride_h_post_t,
    stride_h_post_n,
    stride_h_res_t,
    stride_h_res_n,
    stride_h_res_n2,
    stride_output_t,
    stride_output_n,
    stride_output_c,
    n_stream: tl.constexpr,
    hidden_size: tl.constexpr,
    block_size_c: tl.constexpr,
):
    t = tl.program_id(0)
    i_offsets = tl.arange(0, n_stream)
    j_offsets = tl.arange(0, n_stream)
    c_offsets_base = tl.arange(0, block_size_c)

    h_post = tl.load(h_post_ptr + t * stride_h_post_t + i_offsets * stride_h_post_n).to(
        tl.float32
    )
    h_res = tl.load(
        h_res_ptr
        + t * stride_h_res_t
        + i_offsets[:, None] * stride_h_res_n
        + j_offsets[None, :] * stride_h_res_n2
    ).to(tl.float32)

    for c_start in tl.range(0, hidden_size, block_size_c):
        c_offsets = c_start + c_offsets_base
        c_mask = c_offsets < hidden_size
        out_row = tl.load(
            out_ptr + t * stride_out_t + c_offsets * stride_out_c,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)

        for i in tl.static_range(0, n_stream):
            acc = tl.zeros([block_size_c], dtype=tl.float32)
            for j in tl.static_range(0, n_stream):
                h_res_ij = tl.sum(
                    tl.where(
                        (tl.arange(0, n_stream)[:, None] == i)
                        & (tl.arange(0, n_stream)[None, :] == j),
                        h_res,
                        0.0,
                    )
                )
                res_row = tl.load(
                    res_ptr
                    + t * stride_res_t
                    + j * stride_res_n
                    + c_offsets * stride_res_c,
                    mask=c_mask,
                    other=0.0,
                ).to(tl.float32)
                acc += h_res_ij * res_row

            h_post_i = tl.sum(tl.where(tl.arange(0, n_stream) == i, h_post, 0.0))
            acc += h_post_i * out_row
            tl.store(
                output_ptr
                + t * stride_output_t
                + i * stride_output_n
                + c_offsets * stride_output_c,
                acc.to(output_ptr.dtype.element_ty),
                mask=c_mask,
            )


def _triton_hyper_connect_forward(
    res: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
) -> torch.Tensor:
    _, n_stream, hidden_size = res.shape
    output = torch.empty_like(res)
    block_size_c = 256
    grid = (res.size(0),)
    wrap_triton(_hyper_connect_fwd_kernel)[grid](
        res,
        out,
        h_post,
        h_res,
        output,
        res.stride(0),
        res.stride(1),
        res.stride(2),
        out.stride(0),
        out.stride(1),
        h_post.stride(0),
        h_post.stride(1),
        h_res.stride(0),
        h_res.stride(1),
        h_res.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        n_stream,
        hidden_size,
        block_size_c,
        num_warps=4,
    )
    return output


# ========================================================================
#  Flash-MH-MoE: routing + fused GEMM triton kernel
# ========================================================================

# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Flash-MH-MoE inference subset (vendored from orig).

Routing/sorting in pure PyTorch; forward GEMM as a fused Triton kernel
(gather -> GEMM(gate,up) -> SwiGLU7 -> GEMM(down) -> scatter) with a
deterministic sequential-scatter mode for bit-exact reproducibility.
"""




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


# ========================================================================
#  Block-window attention: triton kernel + flex_attention fallback
# ========================================================================

BLOCK_M = 128


def merge_window_intervals(local_attn_handler, device):
    """Shared merge logic: unique q ranges -> sorted merged k intervals.

    Returns (uniq_q [G,2] int64, merged_starts [G+1,MI], merged_ends [G+1,MI],
    max_intervals, merged_lists). The extra empty row is the fallback group for
    tokens covered by no q range (used by the flex BlockMask path).
    """
    q_ranges = local_attn_handler.q_ranges.to(device=device, dtype=torch.int64)
    k_ranges = local_attn_handler.k_ranges.to(device=device, dtype=torch.int64)
    uniq_q, group_ids = torch.unique(q_ranges, dim=0, return_inverse=True)
    uniq_q_cpu = uniq_q.cpu().tolist()
    k_ranges_cpu = k_ranges.cpu().tolist()
    group_ids_cpu = group_ids.cpu().tolist()
    grouped_k = [[] for _ in range(len(uniq_q_cpu))]
    for g, (ks, ke) in zip(group_ids_cpu, k_ranges_cpu):
        grouped_k[g].append((ks, ke))
    merged = []
    for intervals in grouped_k:
        intervals.sort()
        cur = []
        for ks, ke in intervals:
            if cur and ks <= cur[-1][1]:
                cur[-1][1] = max(cur[-1][1], ke)
            else:
                cur.append([ks, ke])
        merged.append(cur)
    max_intervals = max((len(m) for m in merged), default=0)
    merged_with_fallback = merged + [[]]
    starts = torch.zeros(len(merged_with_fallback), max(max_intervals, 1), dtype=torch.int64, device=device)
    ends = torch.zeros_like(starts)
    for g, intervals in enumerate(merged_with_fallback):
        for j, (ks, ke) in enumerate(intervals):
            starts[g, j] = ks
            ends[g, j] = ke
    return uniq_q, starts, ends, max_intervals, merged


@dataclass
class WindowTables:
    q_starts: torch.Tensor
    q_ends: torch.Tensor
    k_starts: torch.Tensor
    k_ends: torch.Tensor
    k_counts: torch.Tensor
    total_keys: int
    max_intervals: int


def build_block_window_tables(local_attn_handler, seq_len: int, device) -> WindowTables:
    uniq_q, _, _, _, merged = merge_window_intervals(local_attn_handler, device)
    q_starts, q_ends, rows, counts = [], [], [], []
    for (qs, qe), intervals in zip(uniq_q.tolist(), merged):
        for t0 in range(qs, qe, BLOCK_M):
            q_starts.append(t0)
            q_ends.append(min(t0 + BLOCK_M, qe))
            rows.append(intervals)
            counts.append(len(intervals))
    nq = len(q_starts)
    mi = max(max(counts, default=0), 1)
    k_starts = torch.zeros(nq, mi, dtype=torch.int32, device=device)
    k_ends = torch.zeros(nq, mi, dtype=torch.int32, device=device)
    for i, intervals in enumerate(rows):
        for j, (ks, ke) in enumerate(intervals):
            k_starts[i, j] = ks
            k_ends[i, j] = ke
    return WindowTables(
        q_starts=torch.tensor(q_starts, dtype=torch.int32, device=device),
        q_ends=torch.tensor(q_ends, dtype=torch.int32, device=device),
        k_starts=k_starts,
        k_ends=k_ends,
        k_counts=torch.tensor(counts, dtype=torch.int32, device=device),
        total_keys=seq_len,
        max_intervals=mi,
    )


@triton.jit
def _block_window_fwd_kernel(
    Q, K, V, Out,
    QStarts, QEnds, KStarts, KEnds, KCounts,
    stride_qs, stride_qh,
    stride_ks, stride_kh,
    stride_vs, stride_vh,
    stride_os, stride_oh,
    total_keys, softmax_scale,
    NUM_KV_GROUPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_INTERVALS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // NUM_KV_GROUPS
    offs_d = tl.arange(0, D)
    qs = tl.load(QStarts + pid_m)
    qe = tl.load(QEnds + pid_m)
    offs_m = qs + tl.arange(0, BLOCK_M)
    mask_m = offs_m < qe
    q = tl.load(
        Q + offs_m[:, None] * stride_qs + h * stride_qh + offs_d[None, :],
        mask=mask_m[:, None], other=0.0,
    )
    m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    cnt = tl.load(KCounts + pid_m)
    for j in range(MAX_INTERVALS):
        if j < cnt:
            ks = tl.load(KStarts + pid_m * MAX_INTERVALS + j)
            ke = tl.load(KEnds + pid_m * MAX_INTERVALS + j)
            ke = tl.minimum(ke, total_keys)
            for n0 in range(ks, ke, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < ke
                k = tl.load(
                    K + offs_n[:, None] * stride_ks + kv_h * stride_kh + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0,
                )
                s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * softmax_scale
                s = tl.where(mask_n[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(s - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(
                    V + offs_n[:, None] * stride_vs + kv_h * stride_vh + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0,
                )
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
                m_i = m_new
    l_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_safe[:, None]
    tl.store(
        Out + offs_m[:, None] * stride_os + h * stride_oh + offs_d[None, :],
        acc.to(Out.dtype.element_ty), mask=mask_m[:, None],
    )


def _launch_config():
    return 64, 4, 2


def block_window_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tables: WindowTables,
    *,
    softmax_scale: float | None = None,
    num_kv_groups: int = 1,
) -> torch.Tensor:
    """q [S, Hq, D], k/v [S, Hkv, D] bf16 contiguous; returns bf16 [S, Hq, D].

    Rows covered by no q tile (e.g. sequence-parallel padding) stay zero.
    """
    seqlen, num_heads, head_dim = q.shape
    out = torch.zeros_like(q)
    nq = tables.q_starts.numel()
    if nq == 0:
        return out
    scale = softmax_scale if softmax_scale is not None else head_dim ** -0.5
    block_n, warps, stages = _launch_config()
    grid = (nq, num_heads)
    wrap_triton(_block_window_fwd_kernel)[grid](
        q, k, v, out,
        tables.q_starts, tables.q_ends, tables.k_starts, tables.k_ends, tables.k_counts,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        tables.total_keys, scale,
        NUM_KV_GROUPS=num_kv_groups,
        D=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        MAX_INTERVALS=tables.max_intervals,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def build_block_window_mask(local_attn_handler, seq_len: int, device):
    """flex_attention BlockMask over the same merged window intervals."""
    block_size = 128
    q_ranges = local_attn_handler.q_ranges.to(device=device, dtype=torch.int64)
    k_ranges = local_attn_handler.k_ranges.to(device=device, dtype=torch.int64)

    num_blocks = (seq_len + block_size - 1) // block_size
    qb_start = q_ranges[:, 0] // block_size
    qb_end = (q_ranges[:, 1] + block_size - 1) // block_size
    kb_start = k_ranges[:, 0] // block_size
    kb_end = (k_ranges[:, 1] + block_size - 1) // block_size
    q_len = qb_end - qb_start
    k_len = kb_end - kb_start
    pairs = q_len * k_len
    total = int(pairs.sum().item())
    cand = torch.zeros(num_blocks, num_blocks, dtype=torch.bool, device=device)
    if total > 0:
        r_idx = torch.repeat_interleave(torch.arange(q_ranges.shape[0], device=device), pairs)
        offsets = torch.arange(total, device=device) - torch.repeat_interleave(torch.cumsum(pairs, 0) - pairs, pairs)
        qi = qb_start[r_idx] + offsets // k_len[r_idx]
        ki = kb_start[r_idx] + offsets % k_len[r_idx]
        cand[qi, ki] = True
    kv_num_blocks = cand.sum(-1, dtype=torch.int32)
    max_kv = max(int(kv_num_blocks.max().item()), 1)
    kv_indices = torch.argsort(cand.to(torch.int8), dim=-1, descending=True, stable=True)[:, :max_kv].to(torch.int32)

    uniq_q, merged_starts, merged_ends, max_intervals, _merged = merge_window_intervals(local_attn_handler, device)

    token_idx = torch.arange(seq_len, device=device)
    g = torch.searchsorted(uniq_q[:, 0].contiguous(), token_idx, right=True) - 1
    g = g.clamp(min=0)
    covered = (token_idx >= uniq_q[g, 0]) & (token_idx < uniq_q[g, 1])
    q_group = torch.where(covered, g, torch.full_like(g, uniq_q.shape[0]))

    # flex_attention mask_mod must be elementwise: one 1-D table per interval slot.
    tok_starts = merged_starts[q_group]
    tok_ends = merged_ends[q_group]
    slot_starts = [tok_starts[:, j].contiguous() for j in range(max_intervals)]
    slot_ends = [tok_ends[:, j].contiguous() for j in range(max_intervals)]

    def mask_mod(b, h, q_idx, kv_idx):
        allowed = (q_idx < 0) & (kv_idx < 0)
        for s, e in zip(slot_starts, slot_ends):
            allowed = allowed | ((kv_idx >= s[q_idx]) & (kv_idx < e[q_idx]))
        return allowed

    return BlockMask.from_kv_blocks(
        kv_num_blocks[None, None],
        kv_indices[None, None],
        None,
        None,
        mask_mod=mask_mod,
        seq_lengths=(seq_len, seq_len),
    )


def block_window_attn_flex(q, k, v, block_mask, num_kv_groups: int = 1):
    """flex_attention block-window path. q/k/v [1, S, H, D]; returns [1, S, Hq, D]."""
    out = get_flex_attention_func()(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        block_mask=block_mask, enable_gqa=(num_kv_groups > 1),
    )
    return out.transpose(1, 2)
