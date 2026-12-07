"""Vidu-S3 Pro backbone (MoE DiT): per-step denoising primitives, single-GPU (TP merged at load)."""

import math
import re
from collections.abc import Sequence
from typing import NamedTuple, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .vidu_s3_kernels import RotaryPhases, apply_rotary, video_rotary, temporal_rotary, ExpertRouting, dispatch, combine, grouped_bf16_linear, grouped_w4a8_linear
from .vidu_s3_attention import vidu_sage_attention_forward, vidu_flash_attention_forward
from .vidu_s3_dit import AdaLN, TimestepEmbedding, CaptionEmbedding, sequence_counts, split_sequence, gather_sequence, sequence_to_heads, heads_to_sequence
from ..core.quant.backends.vidu import ViduW4A8Linear


def reduce_scatter_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        output = value.new_empty((width, *value.shape[1:]))
        dist.reduce_scatter_tensor(output, value.contiguous(), group=group)
        return output
    padded = value.new_zeros((len(counts), width, *value.shape[1:]))
    start = 0
    for rank, count in enumerate(counts):
        padded[rank, :count] = value[start:start + count]
        start += count
    output = value.new_empty((width, *value.shape[1:]))
    dist.reduce_scatter_tensor(output, padded.flatten(0, 1).contiguous(), group=group)
    return output[:counts[dist.get_rank(group)]]




def gather_heads(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    """Gather head bands while retaining a replicated full token sequence."""
    if group is None:
        return value
    size = dist.get_world_size(group)
    if value.shape[0] == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    output = value.new_empty((size * value.shape[0], *value.shape[1:]))
    dist.all_gather_into_tensor(output, value.contiguous(), group=group)
    output = output.reshape(size, *value.shape).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8))
        self.register_buffer("group_scale", torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8))
        self.register_buffer("channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32))
        self.register_buffer("inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32))
        self.tp_axis = None
        self.out_features = out_features

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from .vidu_s3_kernels import grouped_w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        return grouped_w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth,
                                  routing, gather=gather)


class AvatarPositions(NamedTuple):
    video: RotaryPhases
    audio: RotaryPhases
    history_video: RotaryPhases
    history_audio: RotaryPhases
    references: RotaryPhases | None
    reference_ids: Tensor
    reference_sizes: tuple[int, ...]
    caption_tokens: int


AvatarCaptionKV = tuple[Tensor, Tensor]
AvatarReferenceKV = tuple[Tensor, Tensor]


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window: RotaryPhases
    source_segment: RotaryPhases
    sink_frames: int


class EditingConditions(NamedTuple):
    reference_key: Tensor
    reference_value: Tensor
    caption_key: Tensor
    caption_value: Tensor


EditingKV = tuple[Tensor, Tensor]
EditingHistory = tuple[EditingKV, ...]


class EditingAttentionWorkspace(TypedDict, total=False):
    kv: EditingKV


class EditingAttentionStage(NamedTuple):
    kv: EditingKV
    current: slice

    def refresh(self, history: EditingHistory, cond: EditingConditions, pos: EditingPositions) -> None:
        keys, values = self.history_parts(history, pos)
        key, value = self.kv
        torch.cat(keys, out=key[:self.current.start])
        torch.cat(values, out=value[:self.current.start])
        torch.cat((cond.reference_key, cond.caption_key), out=key[self.current.stop:])
        torch.cat((cond.reference_value, cond.caption_value), out=value[self.current.stop:])

    @staticmethod
    def history_parts(history: EditingHistory, pos: EditingPositions) -> tuple[list[Tensor], list[Tensor]]:
        keys = [key for key, _ in history[:pos.sink_frames]]
        values = [value for _, value in history[:pos.sink_frames]]
        if len(history) > pos.sink_frames:
            hk, hv = (torch.cat(parts) for parts in zip(*history[pos.sink_frames:]))
            keys.append(apply_rotary(hk, pos.window, fused=True))
            values.append(hv)
        return keys, values


class RMSNorm(nn.Module):
    def __init__(self, dim: int, *, affine: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        fp32 = x.float()
        normalized = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        return normalized if self.weight is None else normalized * self.weight.to(x.dtype)


class Router(nn.Module):
    def __init__(self, hidden: int, experts: int, top_k: int, tp_group=None):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.proj = nn.Linear(hidden, hidden // size, bias=False, dtype=torch.bfloat16)
        self.gate = nn.Linear(hidden // size, experts, bias=False, dtype=torch.bfloat16)
        if tp_group is not None:
            self.proj.tp_partition, self.gate.tp_partition = "column", "row"
        self.register_buffer("expert_bias", torch.empty(experts, dtype=torch.float32))
        self.top_k = top_k

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.proj.weight.dim() == 3:
            features = F.gelu(torch.cat([F.linear(x, self.proj.weight[r]) for r in range(4)], dim=-1))
            k = features.shape[-1]
            band = (k + 3) // 4
            logits = None
            for r in range(4):
                start, stop = min(r * band, k), min((r + 1) * band, k)
                partial = F.linear(features[..., start:stop].float(), self.gate.weight[r].float())
                logits = partial if logits is None else logits + partial
        else:
            features = F.gelu(self.proj(x))
            logits = F.linear(features.float(), self.gate.weight.float())
        if self.tp_group is not None:
            dist.all_reduce(logits, group=self.tp_group)
        scores = logits.sigmoid()
        indices = (scores + self.expert_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return weights / weights.sum(dim=-1, keepdim=True), indices


class MoE(nn.Module):
    def __init__(self, hidden: int, experts: int, expert_hidden: int, top_k: int, tp_group=None,
                 *, gemm_backend: str):
        super().__init__()
        self.tp_group = tp_group
        self.router = Router(hidden, experts, top_k, tp_group)
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            if gemm_backend == "bf16":
                if expert_hidden % size:
                    raise ValueError(f"BF16 FFN size {expert_hidden} must be divisible by TP size {size}")
                expert_hidden //= size
            else:
                expert_hidden = (expert_hidden + size * 128 - 1) // (size * 128) * 128
        self.experts = GroupedMLP(experts, hidden, expert_hidden, gemm_backend=gemm_backend)
        if tp_group is not None:
            self.experts.linear_fc1.tp_partition = "column"
            self.experts.linear_fc2.tp_partition = "row"

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        if len(x) == 0:
            return x
        weights, indices = self.router(x)
        routing = dispatch(indices, self.router.gate.out_features)
        partial = combine(self.experts(x, routing), weights, routing)
        if counts is not None:
            return reduce_scatter_sequence(partial, counts, self.tp_group)
        if self.tp_group is not None:
            dist.all_reduce(partial, group=self.tp_group)
        return partial

    def editing_targets(self, x: Tensor, counts: tuple[int, ...]) -> Tensor:
        # Preserve the router layout: each rank's target rows precede its zero-filled source slots.
        ranks, local, hidden = len(counts), len(x), x.shape[1]
        x = gather_sequence(x, counts, self.tp_group)
        paired_counts = tuple(2 * count for count in counts)
        equal_counts = min(counts) == max(counts)
        if equal_counts:
            paired = x.new_zeros((ranks, 2 * local, hidden))
            targets = paired[:, :local]
            targets.copy_(x.view(ranks, local, hidden))
            paired = paired.flatten(0, 1)
        else:
            paired = x.new_zeros((sum(paired_counts), hidden))
            target_slices = []
            start = 0
            for count in counts:
                target_slices.append(slice(start, start + count))
                start += 2 * count
            for span, rows in zip(target_slices, x.split(counts), strict=True):
                paired[span].copy_(rows)
        weights, indices = self.router(paired)
        if equal_counts:
            weights = weights.view(ranks, 2 * local, -1)[:, :local].reshape(len(x), -1)
            indices = indices.view(ranks, 2 * local, -1)[:, :local].reshape(len(x), -1)
        else:
            weights = torch.cat([weights[span] for span in target_slices])
            indices = torch.cat([indices[span] for span in target_slices])
        routing = dispatch(indices, self.router.gate.out_features)
        partial = combine(self.experts(x, routing), weights, routing)
        if equal_counts:
            targets.copy_(partial.view(ranks, local, hidden))
        else:
            for span, rows in zip(target_slices, partial.split(counts), strict=True):
                paired[span].copy_(rows)
        return reduce_scatter_sequence(paired, paired_counts, self.tp_group)[:local]


class GroupedBF16Linear(nn.Module):
    """Expert weights stored as [expert, input, output]."""

    def __init__(self, experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(experts, in_features, out_features) <= 0:
            raise ValueError("Grouped BF16 dimensions must be positive")
        self.weight = nn.Parameter(torch.empty(experts, in_features, out_features, dtype=torch.bfloat16))

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        return grouped_bf16_linear(x, self.weight, routing, gather=gather)


class GroupedMLP(nn.Module):
    def __init__(self, experts: int, hidden: int, ffn: int, *, gemm_backend: str):
        super().__init__()
        linear = GroupedBF16Linear if gemm_backend == "bf16" else GroupedW4A8Linear
        self.linear_fc1 = linear(experts, hidden, ffn)
        self.linear_fc2 = linear(experts, ffn, hidden)

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = self.linear_fc1(x, routing, gather=True)
        return self.linear_fc2(F.gelu(hidden), routing)


class MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, tp_group=None, *, gemm_backend: str):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            if gemm_backend == "bf16":
                if ffn % size:
                    raise ValueError(f"BF16 FFN size {ffn} must be divisible by TP size {size}")
                ffn //= size
            else:
                ffn = (ffn + size * 128 - 1) // (size * 128) * 128
        linear = nn.Linear if gemm_backend == "bf16" else ViduW4A8Linear
        self.linear_fc1 = linear(hidden, ffn, bias=False, dtype=torch.bfloat16)
        self.linear_fc2 = linear(ffn, hidden, bias=False, dtype=torch.bfloat16)
        if tp_group is not None:
            self.linear_fc1.tp_partition, self.linear_fc2.tp_partition = "column", "row"

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        out = self.linear_fc2(F.gelu(self.linear_fc1(x)))
        if self.tp_group is not None:
            if counts is not None:
                return reduce_scatter_sequence(out, counts, self.tp_group)
            if len(out):
                dist.all_reduce(out, group=self.tp_group)
        return out


class MoEAttention(nn.Module):
    def __init__(
        self, hidden: int, heads: int, reference_embeddings: int, *,
        avatar: bool, last: bool, tp_group=None, gemm_backend: str,
    ):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.heads, self.head_dim = heads // size, hidden // heads
        self.head_start = self.heads * (dist.get_rank(tp_group) if tp_group is not None else 0)
        linear = nn.Linear if gemm_backend == "bf16" else ViduW4A8Linear
        self.x_qkv = linear(hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.c_qkv = linear(hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16)
        self.c_proj = None if last else linear(hidden // size if avatar else hidden, hidden, bias=False,
                                               dtype=torch.bfloat16)
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.c_q_layernorm, self.c_k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16)
            self.a_proj = linear(hidden // size, hidden, bias=False, dtype=torch.bfloat16)
            self.a_q_layernorm, self.a_k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
            self.r_embed = nn.Embedding(reference_embeddings, self.head_dim, dtype=torch.bfloat16)
        if tp_group is not None:
            self.x_qkv.tp_partition = self.c_qkv.tp_partition = "column"
            if avatar:
                self.a_qkv.tp_partition, self.a_proj.tp_partition = "column", "row"
                if self.c_proj is not None:
                    self.c_proj.tp_partition = "row"

    def avatar(
        self, video, audio, refs, caption, pos: AvatarPositions, history, *,
        caption_kv: AvatarCaptionKV | None = None, caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None, reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        video_counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        audio_counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        video_dtype = video.dtype
        video, video_scale = self.gather_video_qkv_input(video, video_counts)
        audio = gather_sequence(audio, audio_counts, self.tp_group)
        if caption_kv is None:
            caption_counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = gather_sequence(caption, caption_counts, self.tp_group)
        qkv = (self.x_qkv(video) if video_scale is None else
               self.x_qkv.forward_prequantized(video, video_scale, dtype=video_dtype))
        q, raw_k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        aq, raw_ak, av = (x.contiguous() for x in self.a_qkv(audio).unflatten(-1, shape).unbind(-2))
        if caption_kv is None:
            cq, ck, cv = (x.contiguous() for x in self.c_qkv(caption).unflatten(-1, shape).unbind(-2))
            cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
            if caption_pending is not None:
                caption_pending.append((ck, cv))
        else:
            ck, cv = caption_kv
        identity = self.r_embed.weight[0].to(q.dtype)
        q = apply_rotary(self.q_layernorm(q), pos.video) + identity
        k = apply_rotary(self.k_layernorm(raw_k), pos.video) + identity
        aq = apply_rotary(self.a_q_layernorm(aq), pos.audio)
        ak = apply_rotary(self.a_k_layernorm(raw_ak), pos.audio)
        video_keys, video_values, audio_keys, audio_values = [], [], [], []
        if history:
            hk, hv, hak, hav = (torch.cat(parts) for parts in zip(*history))
            video_keys.append(apply_rotary(self.k_layernorm(hk), pos.history_video) + identity)
            video_values.append(hv)
            hak = apply_rotary(self.a_k_layernorm(hak), pos.history_audio)
            video_keys.append(hak)
            video_values.append(hav)
            audio_keys.append(hak)
            audio_values.append(hav)

        ref_out = None
        if reference_kv is not None:
            rk, rv = reference_kv
            video_keys.append(rk)
            video_values.append(rv)
        elif pos.references is not None:
            ref_counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = gather_sequence(refs, ref_counts, self.tp_group)
            rq, rk, rv = (x.contiguous() for x in self.x_qkv(refs).unflatten(-1, shape).unbind(-2))
            identity = self.r_embed(pos.reference_ids).to(rk.dtype).unsqueeze(1)
            rk = apply_rotary(self.k_layernorm(rk), pos.references) + identity
            if reference_pending is not None:
                reference_pending.append((rk, rv))
            video_keys.append(rk)
            video_values.append(rv)
            if self.c_proj is not None:
                rq = apply_rotary(self.q_layernorm(rq), pos.references) + identity
                # Keep each image's Q quantization boundary, as in RIST2V.
                outputs = [vidu_sage_attention_forward(query[None], rk[None], rv[None])[0]
                           for query in rq.split(pos.reference_sizes)]
                ref_out = self.x_proj(heads_to_sequence(torch.cat(outputs), ref_counts, self.tp_group).flatten(1))
        video_keys.extend((k, ak, ck))
        video_values.extend((v, av, cv))
        audio_keys.extend((ak, ck))
        audio_values.extend((av, cv))
        out = vidu_sage_attention_forward(q[None], torch.cat(video_keys)[None], torch.cat(video_values)[None])
        video_out = self.x_proj(heads_to_sequence(out[0], video_counts, self.tp_group).flatten(1))
        out = vidu_sage_attention_forward(aq[None], torch.cat(audio_keys)[None], torch.cat(audio_values)[None])
        audio_out = reduce_scatter_sequence(self.a_proj(out[0].flatten(1)), audio_counts, self.tp_group)
        caption_out = None
        if self.c_proj is not None and caption_kv is None:
            out = vidu_sage_attention_forward(cq[None], ck[None], cv[None])
            caption_out = reduce_scatter_sequence(self.c_proj(out[0].flatten(1)), caption_counts, self.tp_group)
        return video_out, audio_out, ref_out, caption_out, (raw_k, v, raw_ak, av)

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        cqkv = gather_heads(self.c_qkv(caption).unflatten(-1, shape), self.tp_group)
        cq, ck, cv = (x.contiguous() for x in cqkv.unbind(-2))
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
        ref_queries, ref_keys, ref_values = [], [], []
        offset = 0
        for rope in reference_ropes:
            size = rope.cos.shape[0]
            rqkv = gather_heads(self.x_qkv(refs[offset:offset + size]).unflatten(-1, shape), self.tp_group)
            rq, rk, rv = (x.contiguous() for x in rqkv.unbind(-2))
            rq = apply_rotary(self.q_layernorm(rq), rope, fused=True)
            rk = apply_rotary(self.k_layernorm(rk), rope, fused=True)
            # Segment rotations intentionally happen in BF16 after spatial RoPE.
            ref_queries.append(apply_rotary(rq, reference_segment, low_precision=True))
            ref_keys.append(apply_rotary(rk, reference_segment, low_precision=True))
            ref_values.append(rv)
            offset += size
        ref_out = caption_out = None
        if ref_keys and self.c_proj is not None:
            rq, rk, rv = torch.cat(ref_queries), torch.cat(ref_keys), torch.cat(ref_values)
            out = vidu_flash_attention_forward(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])
            ref_out = self.x_proj(out[0].flatten(1))
        if self.c_proj is not None:
            out = vidu_flash_attention_forward(cq[None], ck[None], cv[None])
            caption_out = self.c_proj(out[0].flatten(1))
        rk = torch.cat(ref_keys) if ref_keys else ck[:0]
        rv = torch.cat(ref_values) if ref_values else cv[:0]
        band = slice(self.head_start, self.head_start + self.heads)
        return ref_out, caption_out, EditingConditions(
            rk[:, band].contiguous(), rv[:, band].contiguous(),
            ck[:, band].contiguous(), cv[:, band].contiguous(),
        )

    def gather_video_qkv_input(self, x: Tensor, counts: tuple[int, ...]) -> tuple[Tensor, Tensor | None]:
        if self.tp_group is None or isinstance(self.x_qkv, nn.Linear):
            return gather_sequence(x, counts, self.tp_group), None

        from ..triton_ops.qkv_gather import gather_quantized_rows

        # Column-TP x_qkv shares inv_smooth across ranks.
        return gather_quantized_rows(x, self.x_qkv.inv_smooth, counts, self.tp_group)

    def editing(
        self, video, source, conditions: EditingConditions | None, pos: EditingPositions,
        history: EditingHistory, cache_sink: bool, *, workspace: EditingAttentionWorkspace | None = None,
        stage: EditingAttentionStage | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video_dtype = video.dtype
        video, video_scale = self.gather_video_qkv_input(video, counts)
        if source is not None:
            source_dtype = source.dtype
            source, source_scale = self.gather_video_qkv_input(source, counts)
        qkv = (self.x_qkv(video) if video_scale is None else
               self.x_qkv.forward_prequantized(video, video_scale, dtype=video_dtype))
        q, k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        normalized_k = self.k_layernorm(k)
        q = apply_rotary(self.q_layernorm(q), pos.video, fused=True)
        k = apply_rotary(normalized_k, pos.video, fused=True)
        if source is not None:
            qkv = (self.x_qkv(source) if source_scale is None else
                   self.x_qkv.forward_prequantized(source, source_scale, dtype=source_dtype))
            sq, sk, sv = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
            del qkv
            sq = apply_rotary(self.q_layernorm(sq), pos.video, fused=True)
            sk = apply_rotary(self.k_layernorm(sk), pos.video, fused=True)
            sq = apply_rotary(sq, pos.source_segment, low_precision=True)
            sk = apply_rotary(sk, pos.source_segment, low_precision=True)
        if source is None:
            # The first evaluation wrote the source slots; only replace target K/V.
            kv = stage.kv if stage is not None else workspace["kv"]
            start = stage.current.start if stage is not None else sum(len(key) for key, _ in history)
            kv[0][start:start + len(k)].copy_(k)
            kv[1][start:start + len(v)].copy_(v)
        elif stage is not None:
            kv = stage.kv
            torch.cat((k, sk), out=kv[0][stage.current])
            torch.cat((v, sv), out=kv[1][stage.current])
        else:
            keys, values = EditingAttentionStage.history_parts(history, pos)
            keys.extend((k, sk, conditions.reference_key, conditions.caption_key))
            values.extend((v, sv, conditions.reference_value, conditions.caption_value))
            kv = torch.cat(keys), torch.cat(values)
            if workspace is not None:
                workspace["kv"] = kv
        out = vidu_flash_attention_forward(q[None], kv[0][None], kv[1][None])
        del kv
        video_out = self.x_proj(heads_to_sequence(out[0], counts, self.tp_group).flatten(1))
        source_out = None
        if source is not None and self.c_proj is not None:
            out = vidu_flash_attention_forward(sq[None], sk[None], sv[None])
            source_out = self.x_proj(heads_to_sequence(out[0], counts, self.tp_group).flatten(1))
        return video_out, source_out, (k if cache_sink else normalized_k, v)


class MoEBlock(nn.Module):
    def __init__(
        self, hidden: int, heads: int, *, ffn: int, condition_ffn: int, num_experts: int,
        expert_hidden_size: int, top_k: int, reference_embeddings: int,
        avatar: bool, first: bool, last: bool, tp_group=None, gemm_backend: str = "w4a8",
    ):
        super().__init__()
        self.last = last
        self.tp_group = tp_group
        self.x_adamod, self.c_adamod = AdaLN(hidden, dtype=torch.bfloat16), AdaLN(hidden, dtype=torch.bfloat16)
        self.norm = RMSNorm(hidden, affine=False)
        self.self_attention = MoEAttention(
            hidden, heads, reference_embeddings, avatar=avatar, last=last, tp_group=tp_group,
            gemm_backend=gemm_backend,
        )
        if first:
            self.x_mlp = MLP(hidden, ffn, tp_group if avatar else None, gemm_backend=gemm_backend)
        else:
            self.x_mlp = MoE(hidden, num_experts, expert_hidden_size, top_k, tp_group, gemm_backend=gemm_backend)
        self.c_mlp = None if last else MLP(hidden, condition_ffn, tp_group, gemm_backend=gemm_backend)
        self.a_adamod = AdaLN(hidden, dtype=torch.bfloat16) if avatar else None
        if avatar:
            self.a_mlp = MLP(hidden, condition_ffn, tp_group, gemm_backend=gemm_backend)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        # Each GEMM keeps its single-timestep row shape; tables are runtime activations.
        self.register_buffer("x_modulation", torch.stack([
            torch.cat(self.x_adamod(time), dim=0) for time in times
        ]), persistent=False)
        self.register_buffer("c_modulation", torch.cat(self.c_adamod(times[0]), dim=0), persistent=False)
        if self.a_adamod is not None:
            self.register_buffer("a_modulation", torch.cat(self.a_adamod(times[0]), dim=0), persistent=False)
        
    def avatar(
        self, video, audio, refs, caption, step: int, pos, history, *,
        caption_kv: AvatarCaptionKV | None = None, caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None, reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        aas, ag, ams, amg = self.a_modulation.unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        ref_input = refs
        if pos.references is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            ref_input = self.norm(refs) * rs
        vx, ax, rx, cx, current = self.self_attention.avatar(
            self.norm(video) * xs, self.norm(audio) * aas, ref_input,
            self.norm(caption) * cs if caption_kv is None else None, pos, history,
            caption_kv=caption_kv, caption_pending=caption_pending,
            reference_kv=reference_kv, reference_pending=reference_pending,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * rg
            counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * rms, counts)) * rmg
        video = video + self.norm(vx) * xg
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = video + self.norm(self.x_mlp(self.norm(video) * xms, counts)) * xmg
        audio = audio + self.norm(ax) * ag
        counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams, counts)) * amg
        if not self.last and caption_kv is None:
            caption = caption + self.norm(cx) * cg
            counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms, counts)) * cmg
        return video, audio, refs, caption, current

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(refs) * ss, self.norm(caption) * cs, reference_ropes, reference_segment,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * sg
            # Editing reference attention keeps every reference row on each TP rank.
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * sms)) * smg
        if not self.last:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return refs, caption, conditions

    def editing(
        self, video, source, step: int, conditions, pos, history, cache_sink,
        *, workspace: EditingAttentionWorkspace | None = None, stage: EditingAttentionStage | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        if source is not None:
            ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        vx, sx, current = self.self_attention.editing(
            self.norm(video) * xs, self.norm(source) * ss if source is not None else None,
            conditions, pos, history, cache_sink,
            workspace=workspace, stage=stage,
        )
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = video + self.norm(vx) * xg
        if self.last:
            video = video + self.norm(self.x_mlp(self.norm(video) * xms, counts)) * xmg
        elif source is None:
            x_in = self.norm(video) * xms
            x_out = self.x_mlp.editing_targets(x_in, counts) if isinstance(self.x_mlp, MoE) else self.x_mlp(x_in)
            video = video + self.norm(x_out) * xmg
        else:
            source = source + self.norm(sx) * sg
            x_in, s_in = self.norm(video) * xms, self.norm(source) * sms
            paired_counts = tuple(2 * count for count in counts)
            x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split((len(video), len(source)))
            video = video + self.norm(x_out) * xmg
            source = source + self.norm(s_out) * smg
        return video, source, current


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.norm = RMSNorm(hidden, affine=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16))
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        self.register_buffer("scale", torch.cat([
            1 + self.adaln_modulation(time) for time in times
        ]), persistent=False)

    def forward(self, x: Tensor, step: int) -> Tensor:
        return self.linear(self.norm(x) * self.scale[step])


class EditingWindow(NamedTuple):
    positions: EditingPositions
    history: tuple[EditingHistory, ...]
    layers: tuple[EditingAttentionWorkspace, ...]


def _tp_partition(name, task):
    if name.endswith("router.proj.weight"):
        return -2, 1
    if name.endswith("router.gate.weight"):
        return -1, 1
    if ".self_attention." in name:
        if name.endswith("_qkv.weight"):
            return -2, 1
        if task == "avatar" and name.endswith(("a_proj.weight", "c_proj.weight")):
            return -1, 1
        return None, 1
    if task == "editing" and name.startswith("vidu_blocks.0.x_mlp."):
        return None, 1
    if name.endswith("linear_fc1.weight"):
        return -2, 128
    if name.endswith("linear_fc2.weight"):
        return -1, 128
    return None, 1


def _unpack_w4(packed):
    n, half = packed.shape
    kp = half * 2
    blocks = packed.reshape(n, kp // 128, 64)
    out = torch.empty(n, kp, dtype=torch.uint8, device=packed.device)
    view = out.reshape(n, kp // 128, 2, 64)
    view[:, :, 0] = blocks & 15
    view[:, :, 1] = (blocks >> 4) & 15
    return out


def _repack_w4(codes):
    n, kp = codes.shape
    blocks = codes.reshape(n, kp // 128, 2, 64)
    return (blocks[:, :, 0] | (blocks[:, :, 1] << 4)).reshape(n, kp // 2).contiguous()


class ViduS3MoEDiT(nn.Module):
    _repeated_blocks = ["MoEBlock"]

    KIND = "pro"
    num_chunks = 0

    def __init__(
        self,
        hidden_size=4096,
        video_channels=48,
        num_attention_heads=32,
        num_layers=29,
        ffn_hidden_size=24576,
        condition_ffn_hidden_size=16320,
        num_experts=256,
        expert_hidden_size=1920,
        top_k=8,
        text_dim=3584,
        caption_length=4096,
        dac_channels=64,
        speech_channels=768,
        reference_embeddings=8,
        rope_interpolate_factor=8.333333333333334,
        task="avatar",
        gemm_backend="w4a8",
        timesteps=None,
        sink_frame_num=None,
        kv_cache_max_frames=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        if gemm_backend not in ("w4a8", "bf16"):
            raise ValueError(f"Pro gemm_backend must be 'w4a8' or 'bf16', got {gemm_backend!r}")
        avatar = task == "avatar"
        self.task, self.gemm_backend, self.dtype = task, gemm_backend, dtype
        self.tp_group = None
        self.num_heads = num_attention_heads
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        self.sink_frames = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        self.cache_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = 3 if avatar else 1
        if (not 1 <= self.sink_frames < self.cache_frames
                or (self.sink_frames - 1) % chunk_frames
                or (self.cache_frames - self.sink_frames) % chunk_frames):
            raise ValueError("KV cache must retain the head and whole chunks, with a nonempty rolling window")
        self.dac_channels = dac_channels if avatar else 0
        self.speech_channels = speech_channels if avatar else 0
        self.rope_interpolate_factor = rope_interpolate_factor if avatar else 1.0
        if not 0 < top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        if avatar and reference_embeddings < 4:
            raise ValueError("Avatar requires an identity embedding and three reference embeddings")
        self.patch_embed = nn.Sequential(nn.Linear(video_channels, hidden_size, dtype=dtype), RMSNorm(hidden_size))
        self.a_embed = (
            nn.Sequential(nn.Linear(self.dac_channels + self.speech_channels, hidden_size, dtype=dtype), RMSNorm(hidden_size))
            if avatar else None
        )
        self.c_embed = CaptionEmbedding(text_dim, hidden_size, caption_length, dtype=dtype, buffer_dtype=torch.float32)
        self.timestep_embed = TimestepEmbedding(hidden_size, dtype=dtype)
        self.vidu_blocks = nn.ModuleList(
            MoEBlock(
                hidden_size, num_attention_heads,
                ffn=ffn_hidden_size, condition_ffn=condition_ffn_hidden_size,
                num_experts=num_experts, expert_hidden_size=expert_hidden_size,
                top_k=top_k, reference_embeddings=reference_embeddings if avatar else 0,
                avatar=avatar, first=i == 0, last=i == num_layers - 1, tp_group=None,
                gemm_backend=gemm_backend,
            ) for i in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels)
        if gemm_backend == "w4a8":
            for name, mod in self.named_modules():
                if isinstance(mod, (ViduW4A8Linear, GroupedW4A8Linear)):
                    mod.tp_axis = _tp_partition(name + ".weight", task)[0]
        self._adaln_precomputed = False
        self.reset()

    @property
    def device(self):
        # RoPE/triton kernels require CUDA; with offload the weights live on CPU until onload
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return self.patch_embed[0].weight.device

    def ensure_precomputed(self):
        if self._adaln_precomputed:
            return
        device = self.device
        mods = [self.timestep_embed, self.final_layer.adaln_modulation]
        for block in self.vidu_blocks:
            mods += [m for m in (block.x_adamod, block.c_adamod, block.a_adamod) if m is not None]
        for m in mods:
            m.to("cpu")
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            times = torch.tensor(self.timesteps, dtype=torch.float32, device="cpu")
            self.timestep_indices = {time: index for index, time in enumerate(times.tolist())}
            embeddings = tuple(self.timestep_embed(time.reshape(1).to(self.dtype)) for time in times)
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        for m in mods:
            m.to(device)
        for block in self.vidu_blocks:
            for name in ("x_modulation", "c_modulation", "a_modulation"):
                buf = block._buffers.get(name)
                if buf is not None:
                    block._buffers[name] = buf.to(device)
        self.final_layer._buffers["scale"] = self.final_layer.scale.to(device)
        self._adaln_precomputed = True

    def build_disk_map(self, path, device, state_dict_converter=None, pin_memory=False):
        from ..core.vram.disk_map import DiskMap
        if self.gemm_backend == "w4a8":
            return DiskMap(path, device, state_dict_converter=state_dict_converter, pin_memory=pin_memory)
        return TPMergeDiskMap(path, device, self, state_dict_converter=state_dict_converter, pin_memory=pin_memory)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self.gemm_backend == "w4a8":
            # W4A8 scales are calibrated per TP band: keep sharded storage, resize buffers to match
            sd = dict(state_dict)
            own = self.state_dict()
            for name, value in sd.items():
                if name in own and own[name].shape != value.shape:
                    mod_path, _, attr = name.rpartition(".")
                    mod = self.get_submodule(mod_path) if mod_path else self
                    if attr in mod._buffers:
                        mod._buffers[attr] = torch.empty(value.shape, dtype=value.dtype)
                    elif attr in mod._parameters:
                        mod._parameters[attr] = nn.Parameter(torch.empty(value.shape, dtype=value.dtype), requires_grad=False)
            return super().load_state_dict(sd, strict=strict, assign=assign)
        expected = self.state_dict()
        merged = {}
        for name in list(state_dict):
            value = state_dict.pop(name) if isinstance(state_dict, dict) else state_dict[name]
            target = expected.get(name)
            if target is not None and value.dim() == target.dim() + 1 and value.shape[0] == 4:
                merged[name] = self._merge_tp4(name, value, target.shape)
            else:
                merged[name] = value
            del value
        return super().load_state_dict(merged, strict=strict, assign=assign)

    def _merge_tp4(self, name, value, target_shape):
        field = "weight"
        base = name
        for suffix in (".group_scale", ".channel_scale", ".inv_smooth"):
            if name.endswith(suffix):
                field = suffix[1:]
                base = name[:-len(suffix)] + ".weight"
                break
        axis, align = _tp_partition(base, self.task)
        if axis is None:
            return value[0] if value.dim() == len(target_shape) + 1 else value
        quantized = self.gemm_backend == "w4a8" and bool(
            re.fullmatch(r"vidu_blocks\.\d+\.[xac]_mlp\.linear_fc[12]\.weight", base)
            or re.fullmatch(r"vidu_blocks\.\d+\.self_attention\.[xac]_(?:qkv|proj)\.weight", base)
            or re.fullmatch(r"vidu_blocks\.\d+\.x_mlp\.experts\.linear_fc[12]\.weight", base))
        is_expert_bf16 = self.gemm_backend == "bf16" and ".x_mlp.experts." in base
        # split-axis position and original width per field tensor
        if field == "channel_scale":
            dim, width = (-1, target_shape[-1]) if axis == -2 else (None, None)
        elif field == "inv_smooth":
            dim, width = (-1, self.get_submodule(base[:-7]).in_features) if axis == -1 else (None, None)
        elif is_expert_bf16:
            dim = -1 if base.endswith("linear_fc1.weight") else -2
            width = target_shape[dim]
        elif quantized and field in ("weight", "group_scale") and axis == -1:
            dim, width = -1, self.get_submodule(base[:-7]).in_features
        else:
            dim = -2 if axis == -2 else -1
            width = target_shape[dim]
        if dim is None:
            return value[0]
        band = math.ceil(width / (4 * align)) * align
        def real_rows(rank):
            if self.gemm_backend == "bf16":
                return width // 4 + (1 if rank < width % 4 else 0)
            return min((rank + 1) * band, width) - min(rank * band, width)
        if quantized and field == "weight" and axis == -1:
            parts = []
            for rank in range(4):
                real = real_rows(rank)
                codes = _unpack_w4(value[rank].reshape(-1, value.shape[-1]))
                parts.append(codes[:, :real].reshape(*value.shape[1:-1], real))
            kp_total = target_shape[-1] * 2
            codes = torch.cat(parts, dim=-1).narrow(-1, 0, kp_total)
            return _repack_w4(codes.reshape(-1, kp_total)).reshape(target_shape)
        parts = []
        for rank in range(4):
            real = real_rows(rank)
            if quantized and field == "group_scale" and axis == -1:
                real //= 16
            parts.append(value[rank].narrow(dim, 0, real))
        merged = torch.cat(parts, dim=dim)
        return merged.narrow(dim, 0, target_shape[dim])

    def reset(self):
        self.history = tuple(() for _ in self.vidu_blocks)
        self.chunk_index = 0
        self.generator = self.grid = self.prompt = None
        self.caption_cache = []
        self.avatar_reference_inputs = None
        self.avatar_reference_cache = []
        self.references = ()
        self.static_conditions = ()

    @torch.no_grad()

    def refresh_modulation_device(self, device):
        for block in self.vidu_blocks:
            for name in ("x_modulation", "a_modulation", "c_modulation"):
                buf = block._buffers.get(name)
                if buf is not None and buf.device != device:
                    block._buffers[name] = buf.to(device)
        buf = self.final_layer._buffers.get("scale")
        if buf is not None and buf.device != device:
            self.final_layer._buffers["scale"] = buf.to(device)

    def forward(self, video, prompt, timestep, *, audio=None, source=None, references=(), commit=False):
        return self.forward_with_context(video, prompt, timestep, audio=audio, source=source, references=references, commit=commit)

    def forward_with_context(self, video, prompt, timestep, *, audio, source, references, commit,
                             editing_window=None, caption_cache=None, reference_cache=None):
        self.ensure_precomputed()
        self.refresh_modulation_device(self.device)
        time_key = torch.as_tensor(timestep, dtype=torch.float32, device="cpu").item()
        try:
            step = self.timestep_indices[time_key]
        except KeyError:
            raise ValueError(f"Timestep {time_key} is not in the precomputed schedule {self.timesteps}") from None
        velocity, pending = self.forward_step(
            video, prompt, step, audio=audio, source=source, references=references,
            save_kv=commit, editing_window=editing_window,
            caption_kv=caption_cache or None, caption_pending=caption_cache if not caption_cache else None,
            reference_kv=reference_cache or None,
            reference_pending=reference_cache if not reference_cache else None,
        )
        if commit:
            if self.task == "editing":
                self.commit_editing(pending)
            else:
                self.history = pending
                self.chunk_index += 1
        return velocity

    def forward_step(self, video, prompt, step, *, audio, source, references, save_kv,
                     editing_window=None, caption_kv=None, caption_pending=None,
                     reference_kv=None, reference_pending=None):
        frames, height, width = video.shape[2:]
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = tuple(tuple(ref.shape[2:]) for ref in references) if reference_kv is None else ()
        with torch.autocast(self.device.type, enabled=False):
            tokens = video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
            x = self.patch_embed(split_sequence(tokens, self.tp_group))
            pending = []
            if self.task == "avatar":
                refs = x[:0]
                if reference_grids:
                    ref_tokens = torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references])
                    refs = self.patch_embed(split_sequence(ref_tokens.to(self.device, self.dtype), self.tp_group))
                caption = (self.c_embed(split_sequence(prompt.to(self.device, self.dtype), self.tp_group))
                           if caption_kv is None else None)
                cached = self.history[0]
                cached_frames = [len(key) // (height * width) for key, _, _, _ in cached]
                past_frames = sum(cached_frames)
                past_audio = sum(len(key) for _, _, key, _ in cached)
                audio_length = audio.shape[-1]
                audio = self.a_embed(split_sequence(audio[0].T.to(self.device, self.dtype), self.tp_group))
                pos = AvatarPositions(
                    video_rotary(((frames, height, width),), past_frames, head_dim, self.device, mode="exp"),
                    temporal_rotary(past_audio, audio_length, head_dim // 4, self.device,
                                    mode="exp", interpolation=self.rope_interpolate_factor),
                    video_rotary(((past_frames, height, width),), 0, head_dim, self.device, mode="exp"),
                    temporal_rotary(0, past_audio, head_dim // 4, self.device,
                                    mode="exp", interpolation=self.rope_interpolate_factor),
                    video_rotary(reference_grids, 0, head_dim, self.device, mode="exp", pinned=True) if reference_grids else None,
                    torch.tensor([i for i, shape in enumerate(reference_grids, 1) for _ in range(math.prod(shape))],
                                 device=self.device, dtype=torch.long),
                    tuple(math.prod(shape) for shape in reference_grids),
                    len(prompt),
                )
                for i, (block, history) in enumerate(zip(self.vidu_blocks, self.history)):
                    x, audio, refs, caption, current = block.avatar(
                        x, audio, refs, caption, step, pos, history,
                        caption_kv=None if caption_kv is None else caption_kv[i], caption_pending=caption_pending,
                        reference_kv=None if reference_kv is None else reference_kv[i],
                        reference_pending=reference_pending,
                    )
                    if save_kv:
                        pending.append((*history, current))
                if save_kv:
                    total, start, keep = past_frames + frames, 0, []
                    for i, count in enumerate((*cached_frames, frames)):
                        if total > self.cache_frames and start >= self.sink_frames:
                            total -= count
                        else:
                            keep.append(i)
                        start += count
                    pending = [tuple(history[i] for i in keep) for history in pending]
            else:
                if not self.static_conditions:
                    refs = x[:0]
                    if references:
                        ref_tokens = torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references])
                        refs = self.patch_embed(ref_tokens.to(self.device, self.dtype))
                    caption = self.c_embed(prompt.to(self.device, self.dtype))
                    reference_ropes = tuple(
                        video_rotary((shape,), 0, head_dim, self.device, mode="pow") for shape in reference_grids
                    )
                    reference_segment = temporal_rotary(2, 1, head_dim, self.device, mode="pow", dtype=self.dtype)
                    conditions = []
                    for block in self.vidu_blocks:
                        refs, caption, condition = block.prefill_editing(refs, caption, reference_ropes, reference_segment)
                        conditions.append(condition)
                    self.static_conditions = tuple(conditions)
                if source is not None:
                    tokens = source[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
                    source = self.patch_embed(split_sequence(tokens, self.tp_group))
                if editing_window is None:
                    histories = self.history
                    pos = self.editing_positions(frames, height, width, len(histories[0]))
                else:
                    histories, pos = editing_window.history, editing_window.positions
                cache_sink = self.chunk_index < self.sink_frames
                for i, block in enumerate(self.vidu_blocks):
                    history, condition = histories[i], self.static_conditions[i]
                    workspace = None if editing_window is None else editing_window.layers[i]
                    x, source, current = block.editing(
                        x, source, step, condition, pos, history, cache_sink, workspace=workspace, stage=None,
                    )
                    if save_kv:
                        if workspace is not None:
                            workspace.clear()
                        pending.append(current)
            counts = sequence_counts(frames * height * width, self.tp_group)
            if self.task == "editing":
                x = gather_sequence(x, counts, self.tp_group)
            result = self.final_layer(x, step)
            if self.task == "avatar":
                result = gather_sequence(result, counts, self.tp_group)
        velocity = result.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return velocity, tuple(pending)

    def commit_editing(self, current):
        pending = []
        for history, kv in zip(self.history, current, strict=True):
            updated = (*history, kv)
            if len(updated) > self.cache_frames:
                updated = updated[:self.sink_frames] + updated[-(self.cache_frames - self.sink_frames):]
            pending.append(updated)
        self.history = tuple(pending)
        self.chunk_index += 1

    def editing_positions(self, frames, height, width, past_frames):
        head_dim = self.patch_embed[0].out_features // self.num_heads
        return EditingPositions(
            video_rotary(((frames, height, width),), past_frames, head_dim, self.device, mode="pow"),
            video_rotary(((max(0, past_frames - self.sink_frames), height, width),), self.sink_frames,
                         head_dim, self.device, mode="pow"),
            temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=self.dtype),
            self.sink_frames,
        )

    def prepare_caption(self, prompt, mask):
        if prompt is None:
            raise ValueError("Prefill requires a prompt")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(f"prompt must have shape [L,{text_dim}] or [1,L,{text_dim}]")
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not len(prompt):
            raise ValueError("prompt must contain unmasked embeddings")
        return prompt.detach().to(self.device, self.dtype, copy=True)

    def prepare_references(self, refs, limit):
        minimum = 1 if self.task == "editing" else 0
        if not minimum <= len(refs) <= limit:
            raise ValueError(f"MoE {self.task} accepts {minimum} to {limit} references")
        channels = self.patch_embed[0].in_features
        for ref in refs:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1) or min(ref.shape[-2:]) < 1:
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
        return tuple(ref.detach().to(self.device, torch.float32, copy=self.task == "editing") for ref in refs)

    def prepare_audio(self, audio_ref, speech_cond, prefill):
        features = []
        for value, channels in ((audio_ref, self.dac_channels), (speech_cond, self.speech_channels)):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(f"Avatar requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
            features.append(value)
        tokens = features[0].shape[-1]
        if tokens != features[1].shape[-1]:
            raise ValueError("DAC and Wav2Vec features must have the same token length")
        count = 8 if prefill else 25
        start = 0
        if tokens != count:
            start = 0 if prefill else 8 + 25 * (self.chunk_index - 1)
            if tokens < 8 or (tokens - 8) % 25 or tokens < start + count:
                raise ValueError(f"Avatar requires {count} audio tokens or a full 8+25N buffer covering this chunk")
        return torch.cat([value[..., start:start + count].to(self.device, torch.float32) for value in features], dim=1)


class TPMergeDiskMap:
    """Disk offload 逐层读取时合并 TP4 分片（bf16 Pro），零额外磁盘。"""

    def __init__(self, path, device, model, state_dict_converter=None, pin_memory=False):
        from ..core.vram.disk_map import DiskMap
        self._map = DiskMap(path, device, state_dict_converter=state_dict_converter, pin_memory=pin_memory)
        self._model = model
        self._shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}

    def __getitem__(self, name):
        value = self._map[name]
        target = self._shapes.get(name)
        if target is not None and value.dim() == len(target) + 1 and value.shape[0] == 4:
            return self._model._merge_tp4(name, value, target)
        return value

    def __iter__(self):
        return iter(self._map)

    def __contains__(self, x):
        return x in self._map
