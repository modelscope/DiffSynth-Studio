"""Self-contained MAGI-2 triton inference kernels (mHC + RMSNorm), vendored for bit-exact parity."""
from __future__ import annotations
import math
import torch
import triton
import triton.language as tl
from torch.library import wrap_triton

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


def _apply_hpre(h_pre: torch.Tensor, x: torch.Tensor, backend: str) -> torch.Tensor:
    if _use_triton_backend(x, backend):
        return _triton_apply_hpre_forward(h_pre, x)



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
