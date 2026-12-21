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
from .vidu_s3_quant import ViduInt8Linear
from .vidu_s3_kvcache import pack_kv, unpack_kv
from ..core.vram.dtype_guard import DtypeGuardMixin
from ..core.gradient import gradient_checkpoint_forward
from ..core.attention import attention_forward
from ..core.distributed import sequence_parallel_recipe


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
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(dtype=time.dtype, device=time.device)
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


class CaptionEmbedding(DtypeGuardMixin, nn.Module):
    def __init__(
        self, text_dim: int, hidden_size: int, caption_length: int, *,
        dtype: torch.dtype | None = None, buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer("y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype))
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    @property
    def dtype_guarded_tensor_names(self):
        return ("y_embedding",)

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


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV
    context: KV | None = None


class EditingConditions(NamedTuple):
    reference: KV
    caption: KV


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window_video: RotaryPhases
    source_segment: RotaryPhases
    sink_chunks: int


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


class HeadAttention(nn.Module):
    """Attention on full sequences after Ulysses has distributed the heads."""

    def forward(self, q, k, v):
        return attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")


class ChunkAttention:
    """Run attention on valid tokens and keep this call's KV on the local rank."""

    def __init__(self, length, attend, *args):
        self.length = length
        self.attend = attend
        self.args = args
        self.kv = None

    def __call__(self, q, k, v, *patterns, **kwargs):
        length = self.length
        out, self.kv = self.attend(q[:, :length], k[:, :length], v[:, :length], *self.args)
        padding = q.shape[1] - length
        return F.pad(out, (0, 0, 0, 0, 0, padding)) if padding else out


class DenseAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, *, avatar: bool, last: bool,
                 dtype: torch.dtype | None = None, reference_embeddings: int = 0):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.head_attention = HeadAttention()
        self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        if avatar:
            self.a_q_layernorm, self.a_k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        self.c_q_layernorm, self.c_k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        self.x_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.r_embed = nn.Embedding(reference_embeddings, self.head_dim, dtype=dtype) if reference_embeddings else None

    def prepare_conditions(self, caption, audio, history, audio_rope, history_rope):
        shape = (self.heads, 3, self.head_dim)
        cq, ck, cv = self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        caption_out = None
        if self.c_proj is not None:
            out = attention_forward(cq[None], ck[None], cv[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")[0]
            caption_out = self.c_proj(out.flatten(1))

        aq, ak, av = self.a_qkv(audio).unflatten(-1, shape).unbind(-2)
        aq, ak, av = self.a_q_layernorm(aq), self.a_k_layernorm(ak), av.contiguous()
        raw_audio = KV(ak, av)
        aq, ak = apply_rotary(aq, audio_rope), apply_rotary(ak, audio_rope)
        audio_kv = KV(ak, av)
        keys, values = [ak, ck], [av, cv]
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            keys.insert(0, apply_rotary(hk, history_rope))
            values.insert(0, hv)
        out = attention_forward(aq[None], torch.cat(keys)[None], torch.cat(values)[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")[0]
        audio_out = self.a_proj(out.flatten(1))
        return caption_out, audio_out, KV(ck, cv), audio_kv, raw_audio

    def prepare_reference(self, reference, rope, reference_ids, segment=None):
        q, k, v = self.x_qkv(reference).unflatten(-1, (self.heads, 3, self.head_dim)).unbind(-2)
        q = apply_rotary(self.q_layernorm(q), rope)
        k, v = apply_rotary(self.k_layernorm(k), rope), v.contiguous()
        if segment is not None:
            q, k = apply_rotary(q, segment), apply_rotary(k, segment)
        if self.r_embed is not None:
            identity = self.r_embed(reference_ids).unsqueeze(1)
            q, k = q + identity, k + identity
        out = attention_forward(q[None], k[None], v[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")[0]
        return self.x_proj(out.flatten(1)), KV(k, v)

    def forward(self, video, conditions: Conditions, history: list[KV], video_rope, history_rope):
        q, k, v = self.x_qkv(video).unflatten(-1, (self.heads, 3, self.head_dim)).unbind(-2)
        q, k, v = self.q_layernorm(q), self.k_layernorm(k), v.contiguous()
        attend = ChunkAttention(video_rope.cos.shape[0], self.attend_video, conditions, history, video_rope, history_rope)
        out = attention_forward(
            q[None], k[None], v[None],
            q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
            customized_attention_forward=attend,
        )
        return self.x_proj(out[0].flatten(1)), attend.kv

    def attend_video(self, q, k, v, conditions, history, video_rope, history_rope):
        q, k, v = q[0], k[0].contiguous(), v[0].contiguous()
        current = KV(k, v)
        q, k = apply_rotary(q, video_rope), apply_rotary(k, video_rope)
        identity = None if self.r_embed is None else self.r_embed(torch.zeros(1, dtype=torch.long, device=q.device))[0]
        if identity is not None:
            q, k = q + identity, k + identity
        keys, values = [], []
        for kv in (conditions.reference, conditions.context):
            if kv is not None:
                keys.append(kv.key)
                values.append(kv.value)
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            hk = apply_rotary(hk, history_rope)
            if identity is not None:
                hk = hk + identity
            keys.append(hk)
            values.append(hv)
        keys.extend((k, conditions.audio.key, conditions.caption.key))
        values.extend((v, conditions.audio.value, conditions.caption.value))
        out = self.head_attention(q[None], torch.cat(keys)[None], torch.cat(values)[None])
        return out, current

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
        out = attention_forward(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")[0].flatten(1)
        reference_out = self.x_proj(out)
        caption_out = None
        if self.c_proj is not None:
            out = attention_forward(cq[None], ck[None], cv[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")[0].flatten(1)
            caption_out = self.c_proj(out)
        return reference_out, caption_out, EditingConditions(KV(rk.contiguous(), rv), KV(ck, cv))

    def forward_editing(
        self, target, source, conditions: EditingConditions | None,
        history: list[KV], pos: EditingPositions, *, cache_sink: bool,
    ):
        shape = (self.heads, 3, self.head_dim)
        xq, xk, xv = self.x_qkv(target).unflatten(-1, shape).unbind(-2)
        xq, xk, xv = self.q_layernorm(xq), self.k_layernorm(xk), xv.contiguous()
        nq, nk, nv = self.x_qkv(source).unflatten(-1, shape).unbind(-2)
        attend = ChunkAttention(pos.video.cos.shape[0], self.attend_editing, conditions, history, pos, cache_sink)
        target_out, source_out = attention_forward(
            torch.stack((xq, nq)), torch.stack((xk, nk)), torch.stack((xv, nv)),
            q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
            customized_attention_forward=attend,
        )
        return self.x_proj(target_out.flatten(1)), self.x_proj(source_out.flatten(1)), attend.kv

    def attend_editing(self, q, k, v, conditions, history, pos, cache_sink):
        # Keep the target KV without retaining the stacked source tensors.
        xq, xk, xv = q[0], k[0].clone(), v[0].clone()
        raw_video = KV(xk, xv)
        xq, xk = apply_rotary(xq, pos.video), apply_rotary(xk, pos.video)

        nq, nk, nv = q[1], k[1], v[1]
        nq = apply_rotary(self.q_layernorm(nq), pos.video)
        nk = apply_rotary(self.k_layernorm(nk), pos.video)
        # R1 uses a full-head segment rotation in the activation dtype.
        nq = apply_rotary(nq, pos.source_segment, low_precision=True)
        nk = apply_rotary(nk, pos.source_segment, low_precision=True)
        nv = nv.contiguous()

        keys, values = history_parts(history, pos)
        keys.extend((conditions.reference.key, conditions.caption.key, xk, nk))
        values.extend((conditions.reference.value, conditions.caption.value, xv, nv))
        target_out = self.head_attention(xq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        source_out = self.head_attention(nq[None], nk[None], nv[None])[0]
        # Sink positions stay fixed; rolling keys are re-rotated after eviction.
        current_video = KV(xk, xv) if cache_sink else raw_video
        return torch.stack((target_out, source_out)), current_video


@sequence_parallel_recipe(
    split_dimensions_for_inputs={"video": 0, "conditions": 1},
    gather_dimensions_for_outputs={"video": 0, "video_kv": None},
    no_exchange_modules=("self_attention.head_attention",),
)
class DenseBlock(nn.Module):
    def __init__(
        self, hidden: int, heads: int, ffn: int, *, avatar: bool, last: bool,
        dtype: torch.dtype | None = None, reference_embeddings: int = 0,
    ):
        super().__init__()
        self.avatar = avatar
        self.self_attention = DenseAttention(
            hidden, heads, avatar=avatar, last=last, dtype=dtype, reference_embeddings=reference_embeddings,
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        if avatar:
            self.a_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.x_mlp = GatedMLP(hidden, ffn, dtype=dtype)
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn, dtype=dtype)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer("x_modulation", torch.stack([
            torch.cat(self.x_adamod(time), dim=0) for time in embeddings
        ]), persistent=False)
        if self.avatar:
            self.register_buffer("a_modulation", torch.cat(self.a_adamod(embeddings[0]), dim=0), persistent=False)
        self.register_buffer("c_modulation", torch.cat(self.c_adamod(embeddings[0]), dim=0), persistent=False)

    def prepare_conditions(self, caption, audio, history, audio_rope, history_rope):
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        aas, ag, ams, amg = self.a_modulation.unbind(0)
        cx, ax, caption_kv, audio_kv, raw_audio = self.self_attention.prepare_conditions(
            self.norm(caption) * cs, self.norm(audio) * aas, history, audio_rope, history_rope,
        )
        if self.c_mlp is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        return caption, audio, caption_kv, audio_kv, raw_audio

    def prepare_reference(self, reference, rope, reference_ids, segment=None):
        rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
        rx, kv = self.self_attention.prepare_reference(self.norm(reference) * rs, rope, reference_ids, segment)
        reference = reference + self.norm(rx) * rg
        reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        return reference, kv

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

    def forward_editing(self, target, source, step: int | Tensor, conditions, history, pos, *, cache_sink: bool):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(-2)
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        vx, nx, video_kv = self.self_attention.forward_editing(
            self.norm(target) * xs, self.norm(source) * ns,
            conditions, history, pos, cache_sink=cache_sink,
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        target_in, source_in = self.norm(target) * xms, self.norm(source) * nms
        target_out, source_out = self.x_mlp(torch.cat((target_in, source_in))).split((len(target), len(source)))
        target = target + self.norm(target_out) * xmg
        source = source + self.norm(source_out) * nmg
        return target, source, video_kv


@sequence_parallel_recipe(
    split_dimensions_for_inputs={"target": 0, "source": 0, "conditions": 1},
    gather_dimensions_for_outputs={"target": 0, "source": 0, "video_kv": None},
    no_exchange_modules=("self_attention.head_attention",),
)
class EditingBlock(DenseBlock):
    forward = DenseBlock.forward_editing


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype))
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer("scale", torch.cat([
            1 + self.adaln_modulation(time) for time in embeddings
        ]), persistent=False)

    def forward(self, video: Tensor, step: int | Tensor) -> Tensor:
        return self.linear(self.norm(video) * self.scale[step])


class ViduS3AvatarDiT(nn.Module):
    _repeated_blocks = ["DenseBlock"]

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
        sink_frame_num=4,
        kv_cache_max_frames=19,
    ):
        super().__init__()
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        if (not 1 <= sink_frame_num < kv_cache_max_frames or (sink_frame_num - 1) % 3
                or (kv_cache_max_frames - sink_frame_num) % 3):
            raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
        if reference_embeddings and reference_embeddings < 4:
            raise ValueError("Avatar identity embeddings must cover the main video and three references")
        self.num_heads = num_attention_heads
        self.rope_interpolate_factor = rope_interpolate_factor
        self.sink_frames = sink_frame_num
        self.sink_chunks = 1 + (sink_frame_num - 1) // 3
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // 3
        self.patch_embed = nn.Sequential(nn.Linear(video_channels, hidden_size), RMSNorm(hidden_size))
        self.a_embed = nn.Sequential(
            nn.Linear(dac_channels + speech_channels, hidden_size), RMSNorm(hidden_size),
        )
        self.c_embed = CaptionEmbedding(text_dim, hidden_size, caption_length)
        self.timestep_embed = TimestepEmbedding(hidden_size, fp32_silu=True)
        self.vidu_blocks = nn.ModuleList(
            DenseBlock(
                hidden_size, num_attention_heads, ffn_hidden_size, avatar=True, last=i == num_layers - 1,
                reference_embeddings=reference_embeddings,
            )
            for i in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels)
        self._adaln_precomputed = False
        self.kv_compressor = None
        self.reset()

    def reset(self):
        self.history = ()
        self.raw_audio = ()

    def precompute(self, timesteps, device, dtype):
        if self._adaln_precomputed:
            return
        self.adaln_timesteps = timesteps * 1000
        embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=dtype, device=device)) for time in timesteps)
        for block in self.vidu_blocks:
            block.precompute_adaln(embeddings)
        self.final_layer.precompute_adaln(embeddings)
        self._adaln_precomputed = True

    def prepare_conditions(self, caption, audio, reference, audio_rope, history_rope,
                           ref_rope, reference_ids, context=None, video_rope=None, *,
                           use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        caption, audio = self.c_embed(caption), self.a_embed(audio)
        reference = self.patch_embed(reference) if reference is not None else None
        if context is not None:
            context = self.patch_embed(context)
            context_ids = torch.zeros(1, dtype=torch.long, device=context.device)
            context_segment = temporal_rotary(1, 1, context.shape[-1] // self.num_heads, context.device, mode="exp2")
        conditions, raw_audio = [], []
        for i, block in enumerate(self.vidu_blocks):
            layer = unpack_kv([part[i] for part in self.history], self.kv_compressor)
            caption, audio, caption_kv, audio_kv, raw_kv = gradient_checkpoint_forward(
                block.prepare_conditions, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                caption, audio, [KV(t[2], t[3]) for t in layer], audio_rope, history_rope)
            ref_kv, context_kv = None, None
            if reference is not None:
                reference, ref_kv = gradient_checkpoint_forward(
                    block.prepare_reference, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                    reference, ref_rope, reference_ids)
            if context is not None:
                context, context_kv = gradient_checkpoint_forward(
                    block.prepare_reference, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                    context, video_rope, context_ids, context_segment)
            conditions.append(Conditions(ref_kv, audio_kv, caption_kv, context_kv))
            raw_audio.append(raw_kv)
        self.raw_audio = raw_audio
        return conditions

    def forward(self, video, step: int, conditions, video_rope, history_rope, *, write: bool,
                use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        frames, height, width = video.shape[2:]
        tokens = self.patch_embed(video[0].permute(1, 2, 3, 0).flatten(0, 2))
        saved = []
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            layer = unpack_kv([part[i] for part in self.history], self.kv_compressor)
            tokens, kv = gradient_checkpoint_forward(
                block, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                tokens, step, condition, [KV(t[0], t[1]) for t in layer], video_rope, history_rope,
            )
            if write:
                audio_kv = self.raw_audio[i]
                saved.append((kv.key, kv.value, audio_kv.key, audio_kv.value))
        if write:
            self.history = (*self.history, pack_kv(saved, self.kv_compressor))
            if len(self.history) > self.sink_chunks + self.window_chunks:
                self.history = self.history[:self.sink_chunks] + self.history[-self.window_chunks:]
        return self.final_layer(tokens, step).reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0)


class ViduS3EditingDiT(nn.Module):
    _repeated_blocks = ["EditingBlock"]

    def __init__(
        self,
        hidden_size=4096,
        video_channels=48,
        num_attention_heads=32,
        num_layers=24,
        ffn_hidden_size=10880,
        text_dim=3584,
        caption_length=4096,
        sink_frame_num=1,
        kv_cache_max_frames=7,
    ):
        super().__init__()
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        if not 1 <= sink_frame_num < kv_cache_max_frames or (kv_cache_max_frames - sink_frame_num) % 1:
            raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
        self.num_heads = num_attention_heads
        self.sink_chunks = sink_frame_num
        self.window_chunks = kv_cache_max_frames - sink_frame_num
        self.patch_embed = nn.Sequential(nn.Linear(video_channels, hidden_size), RMSNorm(hidden_size))
        self.c_embed = CaptionEmbedding(text_dim, hidden_size, caption_length)
        self.timestep_embed = TimestepEmbedding(hidden_size)
        self.vidu_blocks = nn.ModuleList(
            EditingBlock(
                hidden_size, num_attention_heads, ffn_hidden_size, avatar=False, last=i == num_layers - 1,
                reference_embeddings=0,
            )
            for i in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels)
        self._adaln_precomputed = False
        self.kv_compressor = None
        self.reset()

    def reset(self):
        self.history = ()
        self.conditions = None

    def precompute(self, timesteps, device, dtype):
        if self._adaln_precomputed:
            return
        self.adaln_timesteps = timesteps.to(device) * 1000
        embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=dtype, device=device)) for time in timesteps)
        for block in self.vidu_blocks:
            block.precompute_adaln(embeddings)
        self.final_layer.precompute_adaln(embeddings)
        self._adaln_precomputed = True

    def prefill(self, references, prompt, device, dtype):
        head_dim = self.patch_embed[0].out_features // self.num_heads
        grids = [tuple(ref.shape[2:]) for ref in references]
        reference = self.patch_embed(torch.cat([ref[0, :, 0].flatten(1).T.to(device, dtype) for ref in references]))
        caption = self.c_embed(prompt)
        reference_rope = video_rotary(grids, 0, head_dim, device, mode="pow", pinned=len(references) > 1)
        reference_segment = temporal_rotary(2, 1, head_dim, device, mode="pow", dtype=dtype)
        conditions = []
        for block in self.vidu_blocks:
            reference, caption, condition = block.prefill_editing(reference, caption, reference_rope, reference_segment)
            conditions.append(condition)
        self.conditions = conditions

    def editing_positions(self, frames, height, width, past_frames, device, dtype):
        head_dim = self.patch_embed[0].out_features // self.num_heads
        sink = min(self.sink_chunks, past_frames)
        return EditingPositions(
            video_rotary([(frames, height, width)], past_frames, head_dim, device, mode="pow"),
            video_rotary([(past_frames - sink, height, width)], sink, head_dim, device, mode="pow"),
            temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=dtype),
            sink,
        )

    def forward(self, video, source, step: int | Tensor, *, commit: bool,
                use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        device, dtype = video.device, video.dtype
        frames, height, width = video.shape[2:]
        video = self.patch_embed(video[0].permute(1, 2, 3, 0).flatten(0, 2))
        source = self.patch_embed(source[0].permute(1, 2, 3, 0).flatten(0, 2))
        pos = self.editing_positions(frames, height, width, len(self.history), device, dtype)
        cache_sink = len(self.history) < self.sink_chunks
        saved = []
        for i, block in enumerate(self.vidu_blocks):
            history = unpack_kv([part[i] for part in self.history], self.kv_compressor)
            video, source, video_kv = gradient_checkpoint_forward(
                block, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                video, source, step, self.conditions[i], history, pos, cache_sink=cache_sink,
            )
            if commit:
                saved.append(pack_kv(video_kv, self.kv_compressor))
        if commit:
            self.history = (*self.history, saved)
            if len(self.history) > self.sink_chunks + self.window_chunks:
                self.history = self.history[:self.sink_chunks] + self.history[-self.window_chunks:]
        return self.final_layer(video, step).float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0)


class ViduS3AvatarDiTPruned(ViduS3AvatarDiT):
    """ViduS3AvatarDiT with precomputed timestep modulation.

    The AdaLN projections and timestep embedder are replaced by modulation tables
    fixed to the 3-step sampling schedule, removing ~25% of the weights with identical outputs.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        hidden, layers = self.patch_embed[0].out_features, len(self.vidu_blocks)
        for block in self.vidu_blocks:
            del block.x_adamod, block.a_adamod, block.c_adamod
        del self.final_layer.adaln_modulation
        del self.timestep_embed
        self.x_modulation_table = nn.Parameter(torch.empty(layers, 4, 4, hidden, dtype=torch.bfloat16), requires_grad=False)
        self.a_modulation_table = nn.Parameter(torch.empty(layers, 4, hidden, dtype=torch.bfloat16), requires_grad=False)
        self.c_modulation_table = nn.Parameter(torch.empty(layers, 4, hidden, dtype=torch.bfloat16), requires_grad=False)
        self.final_scale_table = nn.Parameter(torch.empty(4, hidden, dtype=torch.bfloat16), requires_grad=False)

    def precompute(self, timesteps, device, dtype):
        if self._adaln_precomputed:
            return
        self.adaln_timesteps = timesteps * 1000
        for i, block in enumerate(self.vidu_blocks):
            block.register_buffer("x_modulation", self.x_modulation_table[i].to(device), persistent=False)
            block.register_buffer("a_modulation", self.a_modulation_table[i].to(device), persistent=False)
            block.register_buffer("c_modulation", self.c_modulation_table[i].to(device), persistent=False)
        self.final_layer.register_buffer("scale", self.final_scale_table.to(device), persistent=False)
        self._adaln_precomputed = True


class ViduS3EditingDiTPruned(ViduS3EditingDiT):
    """ViduS3EditingDiT with precomputed timestep modulation for the 2-step schedule."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        hidden, layers = self.patch_embed[0].out_features, len(self.vidu_blocks)
        for block in self.vidu_blocks:
            del block.x_adamod, block.c_adamod
        del self.final_layer.adaln_modulation
        del self.timestep_embed
        self.x_modulation_table = nn.Parameter(torch.empty(layers, 3, 4, hidden, dtype=torch.bfloat16), requires_grad=False)
        self.c_modulation_table = nn.Parameter(torch.empty(layers, 4, hidden, dtype=torch.bfloat16), requires_grad=False)
        self.final_scale_table = nn.Parameter(torch.empty(3, hidden, dtype=torch.bfloat16), requires_grad=False)

    def precompute(self, timesteps, device, dtype):
        if self._adaln_precomputed:
            return
        self.adaln_timesteps = timesteps.to(device) * 1000
        for i, block in enumerate(self.vidu_blocks):
            block.register_buffer("x_modulation", self.x_modulation_table[i].to(device), persistent=False)
            block.register_buffer("c_modulation", self.c_modulation_table[i].to(device), persistent=False)
        self.final_layer.register_buffer("scale", self.final_scale_table.to(device), persistent=False)
        self._adaln_precomputed = True
