"""Fused block-window attention forward (pure triton, portable).

One program per (q tile, query head). Each tile iterates its merged k intervals
in sorted-start order with a fp32 online softmax; single writer per q row, so no
atomics and run-to-run deterministic. GQA is native (kv head = h // groups).
Mathematically equivalent to orig's per-range partial-out + LSE merge
(magi2_refiner._flash_attn_with_correction); differences are fp32 rounding order.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton

from ..tables import BLOCK_M, WindowTables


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
    override = os.environ.get("MAGI2_BLOCK_WINDOW_CONFIG")
    if override:
        bn, warps, stages = (int(x) for x in override.split(","))
        return bn, warps, stages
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