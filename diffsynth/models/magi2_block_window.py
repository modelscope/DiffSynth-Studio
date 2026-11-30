"""Block-window attention for the MAGI-2 refiner: two implementations.

- triton (default): window interval tables + a single fused kernel. One program
  per (q tile, query head); each tile iterates its merged k intervals in
  sorted-start order with a fp32 online softmax. Single writer per q row, so no
  atomics and run-to-run deterministic. GQA native (kv head = h // groups).
- flex_attention (fallback): a BlockMask + elementwise mask_mod over the same
  merged intervals, via torch's compiled flex kernel.

Both are mathematically equivalent to orig's per-range partial-out + LSE merge;
differences are fp32 rounding order.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch.nn.attention.flex_attention import BlockMask

from ..core.attention.flex_attention import get_flex_attention_func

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
