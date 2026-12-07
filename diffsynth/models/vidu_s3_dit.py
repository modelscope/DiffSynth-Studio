"""Vidu-S3 Mini backbone (Dense DiT): per-step denoising primitives.

Chunk orchestration (Euler loop, KV cache trimming, RNG) lives in the pipeline.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .vidu_s3_kernels import RotaryPhases, apply_rotary, video_rotary, temporal_rotary
from .vidu_s3_attention import vidu_sage_attention_forward, vidu_flash_attention_forward
from ..core.quant.backends.vidu import ViduInt8Linear


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_size: int, *, dtype: torch.dtype | None = None, fp32_silu: bool = False):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = F.silu(hidden.float()).to(hidden.dtype) if self.fp32_silu else F.silu(hidden)
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(self, hidden_size: int, *, dtype: torch.dtype | None = None, fp32_silu: bool = False):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(4, dim=-1)
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self, hidden_size: int, ffn_hidden_size: int, *,
        quantized: bool = False, dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if quantized:
            self.linear_fc1 = ViduInt8Linear(hidden_size, 2 * ffn_hidden_size, group_size=128)
            self.linear_fc2 = ViduInt8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=False, dtype=dtype)
            self.linear_fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2((F.silu(gate.float()) * up.float()).to(x.dtype))


class CaptionEmbedding(nn.Module):
    def __init__(
        self, text_dim: int, hidden_size: int, caption_length: int, *,
        dtype: torch.dtype | None = None, buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype))
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)


def sequence_counts(total: int, group: dist.ProcessGroup | None) -> tuple[int, ...]:
    size = dist.get_world_size(group) if group is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def split_sequence(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    if group is None:
        return value
    counts = sequence_counts(value.shape[0], group)
    rank = dist.get_rank(group)
    return value.narrow(0, sum(counts[:rank]), counts[rank]).contiguous()


def gather_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
        dist.all_gather_into_tensor(gathered, value.contiguous(), group=group)
        return gathered
    padded = value.new_zeros((width, *value.shape[1:]))
    padded[:value.shape[0]] = value
    gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
    dist.all_gather_into_tensor(gathered, padded, group=group)
    return torch.cat([gathered[rank * width:rank * width + count] for rank, count in enumerate(counts)])


def sequence_to_heads(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[local tokens, all heads, ...] -> [all tokens, local heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    local = counts[dist.get_rank(group)]
    heads = value.shape[1] // size
    tail = value.shape[2:]
    if sum(counts) == 0:
        return value.new_empty((0, heads, *tail))
    send = value.reshape(local, size, heads, *tail).movedim(1, 0).contiguous()
    send = send.reshape(size * local, heads, *tail)
    output = value.new_empty((sum(counts), heads, *tail))
    dist.all_to_all_single(output, send, output_split_sizes=list(counts),
                           input_split_sizes=[local] * size, group=group)
    return output


def heads_to_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[all tokens, local heads, ...] -> [local tokens, all heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    local = counts[dist.get_rank(group)]
    output = value.new_empty((size * local, *value.shape[1:]))
    dist.all_to_all_single(output, value.contiguous(), output_split_sizes=[local] * size,
                           input_split_sizes=list(counts), group=group)
    output = output.reshape(size, local, *value.shape[1:]).movedim(0, 1)
    return output.flatten(1, 2).contiguous()




class KV(NamedTuple):
    key: Tensor
    value: Tensor


class ChunkKV(NamedTuple):
    video: list[KV]
    audio: list[KV]


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV


class EditingConditions(NamedTuple):
    reference: KV
    caption: KV


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window_video: RotaryPhases
    source_segment: RotaryPhases
    sink_chunks: int


class EditingAttentionStage(NamedTuple):
    target: KV

    @classmethod
    def allocate(cls, cond: EditingConditions, video_tokens: int):
        caption = cond.caption
        n = video_tokens + len(cond.reference.key) + len(caption.key)
        return cls(KV(caption.key.new_empty((n, *caption.key.shape[1:])),
                      caption.value.new_empty((n, *caption.value.shape[1:]))))

    def refresh(self, history: list[KV], cond: EditingConditions, pos: EditingPositions) -> None:
        keys, values = self.history_parts(history, pos)
        n = 2 * len(pos.video.cos)
        torch.cat((*keys, cond.reference.key, cond.caption.key), out=self.target.key[:-n])
        torch.cat((*values, cond.reference.value, cond.caption.value), out=self.target.value[:-n])

    @staticmethod
    def history_parts(history: list[KV], pos: EditingPositions) -> tuple[list[Tensor], list[Tensor]]:
        keys = [kv.key for kv in history[:pos.sink_chunks]]
        values = [kv.value for kv in history[:pos.sink_chunks]]
        window = history[pos.sink_chunks:]
        if window:
            keys.append(apply_rotary(torch.cat([kv.key for kv in window]), pos.window_video))
            values.append(torch.cat([kv.value for kv in window]))
        return keys, values


class RMSNorm(nn.Module):
    def __init__(self, width: int, *, affine: bool = True, dtype: torch.dtype | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), (x.shape[-1],), weight, eps=1e-6).to(x.dtype)


class DenseAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, *, avatar: bool, last: bool, quantized: bool, dtype: torch.dtype,
                 cp_group=None, reference_embeddings: int = 0):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.cp_group = cp_group
        self.local_heads = heads // (dist.get_world_size(cp_group) if cp_group is not None else 1)
        self.head_start = self.local_heads * (dist.get_rank(cp_group) if cp_group is not None else 0)
        linear = ViduInt8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        if avatar:
            self.a_q_layernorm, self.a_k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        self.c_q_layernorm, self.c_k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.r_embed = nn.Embedding(reference_embeddings, self.head_dim, dtype=dtype) if reference_embeddings else None

    def prepare_conditions(self, caption, audio, reference, history, audio_rope, history_rope,
                           ref_rope, reference_ids, caption_counts):
        shape = (self.heads, 3, self.head_dim)
        cqkv = sequence_to_heads(self.c_qkv(caption).unflatten(-1, shape), caption_counts, self.cp_group)
        cq, ck, cv = cqkv.unbind(-2)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        caption_out = None
        if self.c_proj is not None:
            out = vidu_sage_attention_forward(cq[None], ck[None], cv[None])[0]
            caption_out = self.c_proj(heads_to_sequence(out, caption_counts, self.cp_group).flatten(1))

        audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
        aqkv = sequence_to_heads(self.a_qkv(audio).unflatten(-1, shape), audio_counts, self.cp_group)
        aq, ak, av = aqkv.unbind(-2)
        aq, ak, av = self.a_q_layernorm(aq), self.a_k_layernorm(ak), av.contiguous()
        raw_audio = KV(ak, av)
        aq, ak = apply_rotary(aq, audio_rope), apply_rotary(ak, audio_rope)
        audio_kv = KV(ak, av)
        keys, values = [ak, ck], [av, cv]
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            keys.insert(0, apply_rotary(hk, history_rope))
            values.insert(0, hv)
        out = vidu_sage_attention_forward(aq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        audio_out = self.a_proj(heads_to_sequence(out, audio_counts, self.cp_group).flatten(1))

        reference_out, ref_kv = None, None
        if reference is not None:
            ref_counts = sequence_counts(ref_rope.cos.shape[0], self.cp_group)
            rqkv = sequence_to_heads(self.x_qkv(reference).unflatten(-1, shape), ref_counts, self.cp_group)
            rq, rk, rv = rqkv.unbind(-2)
            rq = apply_rotary(self.q_layernorm(rq), ref_rope)
            rk, rv = apply_rotary(self.k_layernorm(rk), ref_rope), rv.contiguous()
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids).unsqueeze(1)
                rq, rk = rq + identity, rk + identity
            ref_kv = KV(rk, rv)
            out = vidu_sage_attention_forward(rq[None], rk[None], rv[None])[0]
            reference_out = self.x_proj(heads_to_sequence(out, ref_counts, self.cp_group).flatten(1))
        return caption_out, audio_out, reference_out, Conditions(ref_kv, audio_kv, KV(ck, cv)), raw_audio

    def forward(self, video, conditions: Conditions, history: list[KV], video_rope, history_rope):
        counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        qkv = self.x_qkv(video).unflatten(-1, (self.heads, 3, self.head_dim))
        q, k, v = sequence_to_heads(qkv, counts, self.cp_group).unbind(-2)
        q, k, v = self.q_layernorm(q), self.k_layernorm(k), v.contiguous()
        current = KV(k, v)
        q, k = apply_rotary(q, video_rope), apply_rotary(k, video_rope)
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if identity is not None:
            q, k = q + identity, k + identity
        keys, values = [], []
        if conditions.reference is not None:
            keys.append(conditions.reference.key)
            values.append(conditions.reference.value)
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            hk = apply_rotary(hk, history_rope)
            if identity is not None:
                hk = hk + identity
            keys.append(hk)
            values.append(hv)
        keys.extend((k, conditions.audio.key, conditions.caption.key))
        values.extend((v, conditions.audio.value, conditions.caption.value))
        out = vidu_sage_attention_forward(q[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        return self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)), current

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        rq, rk, rv = self.x_qkv(reference).unflatten(-1, shape).unbind(-2)
        rq = apply_rotary(self.q_layernorm(rq), reference_rope)
        rk = apply_rotary(self.k_layernorm(rk), reference_rope)
        rq = apply_rotary(rq, reference_segment, low_precision=True)
        rk = apply_rotary(rk, reference_segment, low_precision=True)
        rv = rv.contiguous()
        cq, ck, cv = self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        out = vidu_flash_attention_forward(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])[0].flatten(1)
        reference_out = self.x_proj(out)
        caption_out = None
        if self.c_proj is not None:
            out = vidu_flash_attention_forward(cq[None], ck[None], cv[None])[0].flatten(1)
            caption_out = self.c_proj(out)
        # Static prefill runs replicated full-head attention; only the cache is sharded.
        band = slice(self.head_start, self.head_start + self.local_heads)
        return reference_out, caption_out, EditingConditions(
            KV(rk[:, band].contiguous(), rv[:, band].contiguous()),
            KV(ck[:, band].contiguous(), cv[:, band].contiguous()),
        )

    def forward_editing(
        self, target, source, conditions: EditingConditions | None,
        history: list[KV], pos: EditingPositions, *, cache_sink: bool,
        stage: EditingAttentionStage | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.cp_group)
        xqkv = sequence_to_heads(self.x_qkv(target).unflatten(-1, shape), counts, self.cp_group)
        xq, xk, xv = xqkv.unbind(-2)
        xq, xk, xv = self.q_layernorm(xq), self.k_layernorm(xk), xv.contiguous()
        raw_video = KV(xk, xv)
        xq, xk = apply_rotary(xq, pos.video), apply_rotary(xk, pos.video)

        nqkv = sequence_to_heads(self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group)
        nq, nk, nv = nqkv.unbind(-2)
        nq = apply_rotary(self.q_layernorm(nq), pos.video)
        nk = apply_rotary(self.k_layernorm(nk), pos.video)
        # R1 uses a full-head segment rotation in the activation dtype.
        nq = apply_rotary(nq, pos.source_segment, low_precision=True)
        nk = apply_rotary(nk, pos.source_segment, low_precision=True)
        nv = nv.contiguous()

        if stage is None:
            keys, values = EditingAttentionStage.history_parts(history, pos)
            keys.extend((conditions.reference.key, conditions.caption.key, xk, nk))
            values.extend((conditions.reference.value, conditions.caption.value, xv, nv))
            out = vidu_flash_attention_forward(xq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        else:
            n = len(xk) + len(nk)
            torch.cat((xk, nk), out=stage.target.key[-n:])
            torch.cat((xv, nv), out=stage.target.value[-n:])
            out = vidu_flash_attention_forward(xq[None], stage.target.key[None], stage.target.value[None])[0]
        target_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
        out = vidu_flash_attention_forward(nq[None], nk[None], nv[None])[0]
        source_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
        # Sink positions stay fixed; rolling keys are re-rotated after eviction.
        current_video = KV(xk, xv) if cache_sink else raw_video
        return target_out, source_out, current_video


class DenseBlock(nn.Module):
    def __init__(
        self, hidden: int, heads: int, ffn: int, *, avatar: bool, last: bool, quantized: bool,
        dtype: torch.dtype, cp_group=None, reference_embeddings: int = 0,
    ):
        super().__init__()
        self.avatar = avatar
        self.self_attention = DenseAttention(
            hidden, heads, avatar=avatar, last=last, quantized=quantized, dtype=dtype,
            cp_group=cp_group, reference_embeddings=reference_embeddings,
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        if avatar:
            self.a_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.x_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype)
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer("x_modulation", torch.stack([
            torch.cat(self.x_adamod(time), dim=0) for time in embeddings
        ]), persistent=False)
        if self.avatar:
            self.register_buffer("a_modulation", torch.cat(self.a_adamod(embeddings[0]), dim=0), persistent=False)
        self.register_buffer("c_modulation", torch.cat(self.c_adamod(embeddings[0]), dim=0), persistent=False)

    def prepare_conditions(self, caption, audio, reference, history, audio_rope, history_rope,
                           ref_rope, reference_ids, caption_counts):
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        aas, ag, ams, amg = self.a_modulation.unbind(0)
        reference_input = None
        if reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            reference_input = self.norm(reference) * rs
        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            self.norm(caption) * cs, self.norm(audio) * aas, reference_input,
            history, audio_rope, history_rope, ref_rope, reference_ids, caption_counts,
        )
        if self.c_mlp is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        if reference is not None:
            reference = reference + self.norm(rx) * rg
            reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        return caption, audio, reference, conditions, raw_audio

    def forward(self, video, step: int, conditions, history, video_rope, history_rope):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        attended, kv = self.self_attention(self.norm(video) * scale, conditions, history, video_rope, history_rope)
        video = video + self.norm(attended) * gate
        video = video + self.norm(self.x_mlp(self.norm(video) * mlp_scale)) * mlp_gate
        return video, kv

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(reference) * rs, self.norm(caption) * cs, reference_rope, reference_segment,
        )
        reference = reference + self.norm(rx) * rg
        reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        if self.c_mlp is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return reference, caption, conditions

    def forward_editing(
        self, target, source, step: int, conditions, history, pos, *, cache_sink: bool,
        stage: EditingAttentionStage | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        vx, nx, video_kv = self.self_attention.forward_editing(
            self.norm(target) * xs, self.norm(source) * ns,
            conditions, history, pos, cache_sink=cache_sink, stage=stage,
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        target_in, source_in = self.norm(target) * xms, self.norm(source) * nms
        target_out, source_out = self.x_mlp(torch.cat((target_in, source_in))).split((len(target), len(source)))
        target = target + self.norm(target_out) * xmg
        source = source + self.norm(source_out) * nmg
        return target, source, video_kv


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int, *, dtype: torch.dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype))
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer("scale", torch.cat([
            1 + self.adaln_modulation(time) for time in embeddings
        ]), persistent=False)

    def forward(self, video: Tensor, step: int) -> Tensor:
        return self.linear(self.norm(video) * self.scale[step])


class ViduS3DiT(nn.Module):
    _repeated_blocks = ["DenseBlock"]
    preserve_checkpoint_dtype = True

    KIND = "mini"
    num_chunks = 0

    def __init__(
        self,
        hidden_size=4096,
        video_channels=48,
        num_attention_heads=32,
        num_layers=24,
        ffn_hidden_size=10880,
        text_dim=3584,
        caption_length=4096,
        dac_channels=64,
        speech_channels=768,
        reference_embeddings=8,
        rope_interpolate_factor=8.333333333333334,
        task="avatar",
        quantized=False,
        timesteps=None,
        sink_frame_num=None,
        kv_cache_max_frames=None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.task = task
        self.dtype = dtype
        self.num_heads = num_attention_heads
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        if (len(self.timesteps) < 2 or self.timesteps[0] != 0 or self.timesteps[-1] != 1
                or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        sink_frame_num = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        kv_cache_max_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = 3 if avatar else 1
        if (not 1 <= sink_frame_num < kv_cache_max_frames
                or (sink_frame_num - 1) % chunk_frames
                or (kv_cache_max_frames - sink_frame_num) % chunk_frames):
            raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames
        self.cp_group = None
        if avatar:
            self.dac_channels = dac_channels
            self.speech_channels = speech_channels
            if reference_embeddings and reference_embeddings < 4:
                raise ValueError("Avatar identity embeddings must cover the main video and three references")
            self.rope_interpolate_factor = rope_interpolate_factor
        self.patch_embed = nn.Sequential(
            nn.Linear(video_channels, hidden_size, dtype=dtype), RMSNorm(hidden_size, dtype=dtype),
        )
        if avatar:
            self.a_embed = nn.Sequential(
                nn.Linear(dac_channels + speech_channels, hidden_size, dtype=dtype),
                RMSNorm(hidden_size, dtype=dtype),
            )
        self.c_embed = CaptionEmbedding(text_dim, hidden_size, caption_length, dtype=dtype, buffer_dtype=dtype)
        self.timestep_embed = TimestepEmbedding(hidden_size, fp32_silu=avatar, dtype=dtype)
        self.vidu_blocks = nn.ModuleList(
            DenseBlock(
                hidden_size, num_attention_heads, ffn_hidden_size, avatar=avatar, last=i == num_layers - 1,
                quantized=quantized, dtype=dtype, reference_embeddings=reference_embeddings if avatar else 0,
            )
            for i in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels, dtype=dtype)
        self._adaln_precomputed = False
        self.reset()

    def ensure_precomputed(self):
        if self._adaln_precomputed:
            return
        # adaLN precomputed on CPU to match the reference rounding path
        device = self.patch_embed[0].weight.device
        mods = [self.timestep_embed, self.final_layer.adaln_modulation]
        for block in self.vidu_blocks:
            mods += [m for m in (block.x_adamod, getattr(block, "a_adamod", None), block.c_adamod) if m is not None]
        for m in mods:
            m.to("cpu")
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=self.dtype)) for time in self.timesteps)
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        for m in mods:
            m.to(device)
        for block in self.vidu_blocks:
            for name in ("x_modulation", "a_modulation", "c_modulation"):
                buf = block._buffers.get(name)
                if buf is not None:
                    block._buffers[name] = buf.to(device)
        self.final_layer._buffers["scale"] = self.final_layer.scale.to(device)
        self._adaln_precomputed = True


    def refresh_modulation_device(self, device):
        for block in self.vidu_blocks:
            for name in ("x_modulation", "a_modulation", "c_modulation"):
                buf = block._buffers.get(name)
                if buf is not None and buf.device != device:
                    block._buffers[name] = buf.to(device)
        buf = self.final_layer._buffers.get("scale")
        if buf is not None and buf.device != device:
            self.final_layer._buffers["scale"] = buf.to(device)

    def forward(self, video, step: int, conditions, cache, video_rope, history_rope, *, write: bool):
        self.ensure_precomputed()
        video = self.patch_embed(video)
        saved = []
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            video, kv = block(video, step, condition, [part.video[i] for part in cache], video_rope, history_rope)
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def editing_step(self, video, source, step, pos, cache, *, cache_sink, write, layers=None):
        self.ensure_precomputed()
        video = self.patch_embed(split_sequence(video, self.cp_group))
        source = self.patch_embed(split_sequence(source, self.cp_group))
        saved = []
        for i, block in enumerate(self.vidu_blocks):
            if layers is None:
                conditions, history, stage = self.static_conditions[i], [part[i] for part in cache], None
            else:
                conditions, history, stage = None, [], layers[i]
            video, source, video_kv = block.forward_editing(
                video, source, step, conditions, history, pos, cache_sink=cache_sink, stage=stage,
            )
            if write:
                saved.append(video_kv)
        video = gather_sequence(video, sequence_counts(pos.video.cos.shape[0], self.cp_group), self.cp_group)
        return self.final_layer(video, step).float(), saved

    def prepare_caption(self, prompt, prompt_mask, prefill: bool):
        if prompt is None:
            if not prefill and prompt_mask is None:
                return self.prompt
            raise ValueError("Mini requires a prompt on prefill and whenever a mask is supplied")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(f"Mini prompt must have shape [1,T,{text_dim}] or [T,{text_dim}]")
        if prompt_mask is not None:
            if prompt_mask.ndim == 2 and prompt_mask.shape[0] == 1:
                prompt_mask = prompt_mask[0]
            prompt = prompt[prompt_mask.to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError("Prompt length is outside the checkpoint's caption capacity")
        return prompt.to(self.patch_embed[0].weight.device, self.dtype, copy=True)

    def prepare_audio(self, audio_ref, speech_cond, chunk: int):
        features = []
        for value, channels in ((audio_ref, self.dac_channels), (speech_cond, self.speech_channels)):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
            features.append(value[0].T)
        dac, speech = features
        if len(dac) != len(speech):
            raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
        count = 8 if chunk == 0 else 25
        if len(dac) != count:
            start = 0 if chunk == 0 else 8 + (chunk - 1) * 25
            if (len(dac) - 8) % 25 or len(dac) < start + count:
                raise ValueError(f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline")
            dac, speech = dac[start:start + count], speech[start:start + count]
        device = self.patch_embed[0].weight.device
        dac = dac.to(device, self.dtype)
        return dac, torch.cat((dac, speech.to(device, self.dtype)), dim=-1)

    def reset(self):
        self.cache = ()
        self.editing_cache = ()
        self.static_conditions = ()
        self.chunk_index = 0
        self.grid = self.prompt = self.generator = None
