"""Window interval tables for the fused block-window attention kernel.

The refiner's local attention is a set of (q_range, k_ranges) pairs in block-scan
order. Per unique q range the k intervals merge into a few contiguous runs
(w-neighbours are consecutive block ids), which the triton kernel iterates in
sorted order for a deterministic fp32 online softmax.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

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