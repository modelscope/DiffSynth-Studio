"""Sequence-parallel attention backends.

Backends are registered in `SEQUENCE_PARALLEL_BACKENDS`; the group and its
size/rank are looked up on every call, never cached.
"""

from __future__ import annotations

import torch

from ..attention.common import rearrange_out, rearrange_qkv
from .collectives import all_to_all_4d
from .context import parallel_context
from .sp_state import current_sequence_parallel_state


class UlyssesBackend:
    """Exchange sequence shards for head shards around a local attention call.

    Inside a sharded block stack each rank holds S/P tokens with all H heads. Self-
    attention needs every key, but attention heads are independent of one another,
    so the work can be redistributed by head instead of by token:

        q, k, v  [B, S/P, H, D]
          all-to-all (scatter heads, gather tokens)
                 [B, S, H/P, D]      every token, a subset of heads
          local attention kernel     unchanged; it just sees a full sequence
                 [B, S, H/P, D]
          all-to-all (scatter tokens, gather heads)
        out      [B, S/P, H, D]      back to this rank's tokens, all heads

    The output lines up with the local residual, so the block continues on its
    slice, and the result matches single-device attention mathematically.

    Exchange and local attention both use `"b s n d"`, the layout the SP-enabled
    models call with; callers in another layout are converted on the way in and
    restored on the way out.

    Q, K and V ride in one collective when their shapes match. Concatenating along
    `head_dim` keeps each head's q/k/v adjacent, so the exchange still scatters
    whole heads and the result is bit-identical to three separate exchanges. The
    concatenation costs a few percent while removing two collectives. Tensors whose
    shapes differ are exchanged separately. Both head counts must be divisible by P.
    """

    def _exchange_qkv(self, q, k, v):
        sp_group = parallel_context.get_sequence_group()
        if q.shape == k.shape == v.shape:
            head_size = q.shape[-1]
            merged = torch.cat((q, k, v), dim=-1)
            merged = all_to_all_4d(merged, scatter_dim=2, gather_dim=1, group=sp_group)
            return merged.split(head_size, dim=-1)
        return (
            all_to_all_4d(q, scatter_dim=2, gather_dim=1, group=sp_group),
            all_to_all_4d(k, scatter_dim=2, gather_dim=1, group=sp_group),
            all_to_all_4d(v, scatter_dim=2, gather_dim=1, group=sp_group),
        )

    def _exchange_with_kv_prefix(self, q, k, v, kv_prefix):
        """K/V = [replicated prefix | sharded suffix]; Q = suffix only.

        Exchange only the suffix; the prefix already sits in full on every rank, so
        it is head-sliced locally (by KV heads for GQA) and re-attached in front.
        """
        sp_group = parallel_context.get_sequence_group()
        k_rep, k_suf = k[:, :kv_prefix], k[:, kv_prefix:]
        v_rep, v_suf = v[:, :kv_prefix], v[:, kv_prefix:]
        q = all_to_all_4d(q, scatter_dim=2, gather_dim=1, group=sp_group)
        k_suf = all_to_all_4d(k_suf, scatter_dim=2, gather_dim=1, group=sp_group)
        v_suf = all_to_all_4d(v_suf, scatter_dim=2, gather_dim=1, group=sp_group)
        rank = parallel_context.get_sequence_rank()
        kv_local = k_rep.shape[2] // parallel_context.get_sequence_world_size()
        k_rep = k_rep[:, :, rank * kv_local:(rank + 1) * kv_local]
        v_rep = v_rep[:, :, rank * kv_local:(rank + 1) * kv_local]
        return q, torch.cat([k_rep, k_suf], dim=1), torch.cat([v_rep, v_suf], dim=1)

    def forward(self, q, k, v, *, local_attention, q_pattern="b n s d", k_pattern="b n s d", v_pattern="b n s d", out_pattern="b n s d", dims=None, **attn_kwargs):
        required = "b s n d"
        q, k, v = rearrange_qkv(q, k, v, q_pattern, k_pattern, v_pattern, required, dims)
        kv_prefix = current_sequence_parallel_state().kv_prefix_len
        if kv_prefix:
            if attn_kwargs.get("attn_mask") is not None:
                raise ValueError("replicated-KV-prefix exchange does not support attn_mask")
            q, k, v = self._exchange_with_kv_prefix(q, k, v, kv_prefix)
        else:
            q, k, v = self._exchange_qkv(q, k, v)

        # Cut the tail tokens the mask leaves out, so the padding never reaches attention.
        query_padding, key_padding = self._mask_padding(q, k, attn_kwargs)
        if query_padding:
            q = q[:, :-query_padding]
        if key_padding:
            k, v = k[:, :-key_padding], v[:, :-key_padding]
        # Packed varlen streams: keep the original global segment boundaries and
        # exclude SP padding from the local kernel, then restore padded rows.
        cu_seqlens = attn_kwargs.get("cu_seqlens")
        varlen_padding = 0
        if cu_seqlens is not None:
            real = int(cu_seqlens[-1])
            if q.shape[1] > real:
                varlen_padding = q.shape[1] - real
                q = q[:, :real]
                k, v = k[:, :real], v[:, :real]

        out = local_attention(q, k, v, required, required, required, required, **attn_kwargs)

        if varlen_padding:
            out = torch.cat((out, out.new_zeros(out.shape[0], varlen_padding, *out.shape[2:])), dim=1)
        if query_padding:
            out = torch.cat((out, out.new_zeros(out.shape[0], query_padding, *out.shape[2:])), dim=1)
        out = all_to_all_4d(out, scatter_dim=1, gather_dim=2, group=parallel_context.get_sequence_group())
        return rearrange_out(out, out_pattern, required, dims)

    @staticmethod
    def _mask_padding(q, k, attn_kwargs):
        """Trailing tokens of q and k that the mask leaves out; (0, 0) without a tensor mask."""
        mask = attn_kwargs.get("attn_mask")
        if not torch.is_tensor(mask):
            return 0, 0
        query_padding = q.shape[1] - mask.shape[-2] if mask.dim() >= 3 and mask.shape[-2] > 1 else 0
        key_padding = k.shape[1] - mask.shape[-1]
        return max(query_padding, 0), max(key_padding, 0)


SEQUENCE_PARALLEL_BACKENDS = {"ulysses": UlyssesBackend}
