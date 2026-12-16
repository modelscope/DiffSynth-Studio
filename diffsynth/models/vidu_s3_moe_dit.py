"""Vidu-S3 Pro backbone (MoE DiT): per-step denoising primitives, single-GPU native weights."""

import math
from typing import NamedTuple, TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .vidu_s3_kernels import RotaryPhases, apply_rotary, video_rotary, temporal_rotary, ExpertRouting, dispatch, combine, grouped_bf16_linear
from ..core.attention import attention_forward
from ..core.vram.dtype_guard import DtypeGuardMixin
from .vidu_s3_dit import AdaLN, TimestepEmbedding, CaptionEmbedding
from .vidu_s3_kvcache import pack_kv, unpack_kv, kv_tokens


class AvatarPositions(NamedTuple):
    video: RotaryPhases
    audio: RotaryPhases
    history_video: RotaryPhases
    history_audio: RotaryPhases
    references: RotaryPhases | None
    reference_ids: Tensor
    reference_sizes: tuple[int, ...]


AvatarCaptionKV = tuple[Tensor, Tensor]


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
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        fp32 = x.float()
        normalized = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        return normalized if self.weight is None else normalized * self.weight.to(x.dtype)


class Router(DtypeGuardMixin, nn.Module):
    def __init__(self, hidden: int, experts: int, top_k: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.gate = nn.Linear(hidden, experts, bias=False)
        self.expert_bias = nn.Parameter(torch.empty(experts, dtype=torch.float32), requires_grad=False)
        self.top_k = top_k

    @property
    def dtype_guarded_tensor_names(self):
        return ("expert_bias",)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = F.gelu(self.proj(x))
        logits = F.linear(features.float(), self.gate.weight.float())
        scores = logits.sigmoid()
        indices = (scores + self.expert_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return weights / weights.sum(dim=-1, keepdim=True), indices


class MoE(nn.Module):
    def __init__(self, hidden: int, experts: int, expert_hidden: int, top_k: int):
        super().__init__()
        self.router = Router(hidden, experts, top_k)
        self.experts = GroupedMLP(experts, hidden, expert_hidden)

    def forward(self, x: Tensor) -> Tensor:
        if len(x) == 0:
            return x
        weights, indices = self.router(x)
        routing = dispatch(indices, self.router.gate.out_features)
        return combine(self.experts(x, routing), weights, routing)


class GroupedBF16Linear(nn.Linear):
    """Expert weights stored as [expert, input, output].

    nn.Linear subclass so the quant framework can match/replace it; forward is
    overridden to the grouped routing signature.
    """

    def __init__(self, experts: int, in_features: int, out_features: int):
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=False)
        if min(experts, in_features, out_features) <= 0:
            raise ValueError("Grouped BF16 dimensions must be positive")
        del self.weight
        self.num_experts = experts
        self.weight = nn.Parameter(torch.empty(experts, in_features, out_features, device="meta"))

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        return grouped_bf16_linear(x, self.weight, routing, gather=gather)


class GroupedMLP(nn.Module):
    def __init__(self, experts: int, hidden: int, ffn: int):
        super().__init__()
        self.linear_fc1 = GroupedBF16Linear(experts, hidden, ffn)
        self.linear_fc2 = GroupedBF16Linear(experts, ffn, hidden)

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = self.linear_fc1(x, routing, gather=True)
        return self.linear_fc2(F.gelu(hidden), routing)


class MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden, ffn, bias=False)
        self.linear_fc2 = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class MoEAttention(nn.Module):
    def __init__(
        self, hidden: int, heads: int, reference_embeddings: int, *,
        avatar: bool, last: bool,
    ):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.x_proj = nn.Linear(hidden, hidden, bias=False)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False)
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.c_q_layernorm, self.c_k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        if avatar:
            self.a_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
            self.a_proj = nn.Linear(hidden, hidden, bias=False)
            self.a_q_layernorm, self.a_k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
            self.r_embed = nn.Embedding(reference_embeddings, self.head_dim)

    def avatar(
        self, video, audio, refs, caption, pos: AvatarPositions, history, *,
        caption_kv: AvatarCaptionKV | None = None, caption_pending: list[AvatarCaptionKV] | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        qkv = self.x_qkv(video)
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
        identity = self.r_embed(torch.zeros(1, dtype=torch.long, device=q.device))[0].to(q.dtype)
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
        if pos.references is not None:
            rq, rk, rv = (x.contiguous() for x in self.x_qkv(refs).unflatten(-1, shape).unbind(-2))
            identity = self.r_embed(pos.reference_ids).to(rk.dtype).unsqueeze(1)
            rk = apply_rotary(self.k_layernorm(rk), pos.references) + identity
            video_keys.append(rk)
            video_values.append(rv)
            if self.c_proj is not None:
                rq = apply_rotary(self.q_layernorm(rq), pos.references) + identity
                # Keep each image's Q quantization boundary, as in RIST2V.
                outputs = [attention_forward(query[None], rk[None], rv[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")[0]
                           for query in rq.split(pos.reference_sizes)]
                ref_out = self.x_proj(torch.cat(outputs).flatten(1))
        video_keys.extend((k, ak, ck))
        video_values.extend((v, av, cv))
        audio_keys.extend((ak, ck))
        audio_values.extend((av, cv))
        out = attention_forward(q[None], torch.cat(video_keys)[None], torch.cat(video_values)[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
        video_out = self.x_proj(out[0].flatten(1))
        out = attention_forward(aq[None], torch.cat(audio_keys)[None], torch.cat(audio_values)[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
        audio_out = self.a_proj(out[0].flatten(1))
        caption_out = None
        if self.c_proj is not None and caption_kv is None:
            out = attention_forward(cq[None], ck[None], cv[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
            caption_out = self.c_proj(out[0].flatten(1))
        return video_out, audio_out, ref_out, caption_out, (raw_k, v, raw_ak, av)

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        cqkv = self.c_qkv(caption).unflatten(-1, shape)
        cq, ck, cv = (x.contiguous() for x in cqkv.unbind(-2))
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
        ref_queries, ref_keys, ref_values = [], [], []
        offset = 0
        for rope in reference_ropes:
            size = rope.cos.shape[0]
            rqkv = self.x_qkv(refs[offset:offset + size]).unflatten(-1, shape)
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
            out = attention_forward(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
            ref_out = self.x_proj(out[0].flatten(1))
        if self.c_proj is not None:
            out = attention_forward(cq[None], ck[None], cv[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
            caption_out = self.c_proj(out[0].flatten(1))
        rk = torch.cat(ref_keys) if ref_keys else ck[:0]
        rv = torch.cat(ref_values) if ref_values else cv[:0]
        return ref_out, caption_out, EditingConditions(
            rk.contiguous(), rv.contiguous(), ck.contiguous(), cv.contiguous(),
        )

    def editing(
        self, video, source, conditions: EditingConditions | None, pos: EditingPositions,
        history: EditingHistory, cache_sink: bool, *, workspace: EditingAttentionWorkspace | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        qkv = self.x_qkv(video)
        q, k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        normalized_k = self.k_layernorm(k)
        q = apply_rotary(self.q_layernorm(q), pos.video, fused=True)
        k = apply_rotary(normalized_k, pos.video, fused=True)
        if source is not None:
            qkv = self.x_qkv(source)
            sq, sk, sv = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
            del qkv
            sq = apply_rotary(self.q_layernorm(sq), pos.video, fused=True)
            sk = apply_rotary(self.k_layernorm(sk), pos.video, fused=True)
            sq = apply_rotary(sq, pos.source_segment, low_precision=True)
            sk = apply_rotary(sk, pos.source_segment, low_precision=True)
        if source is None:
            # The first evaluation wrote the source slots; only replace target K/V.
            kv = workspace["kv"]
            start = sum(len(key) for key, _ in history)
            kv[0][start:start + len(k)].copy_(k)
            kv[1][start:start + len(v)].copy_(v)
        else:
            keys, values = history_parts(history, pos)
            keys.extend((k, sk, conditions.reference_key, conditions.caption_key))
            values.extend((v, sv, conditions.reference_value, conditions.caption_value))
            kv = torch.cat(keys), torch.cat(values)
            if workspace is not None:
                workspace["kv"] = kv
        out = attention_forward(q[None], kv[0][None], kv[1][None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
        del kv
        video_out = self.x_proj(out[0].flatten(1))
        source_out = None
        if source is not None and self.c_proj is not None:
            out = attention_forward(sq[None], sk[None], sv[None], q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d")
            source_out = self.x_proj(out[0].flatten(1))
        return video_out, source_out, (k if cache_sink else normalized_k, v)


class MoEBlock(nn.Module):
    def __init__(
        self, hidden: int, heads: int, *, ffn: int, condition_ffn: int, num_experts: int,
        expert_hidden_size: int, top_k: int, reference_embeddings: int,
        avatar: bool, first: bool, last: bool,
    ):
        super().__init__()
        self.last = last
        self.x_adamod, self.c_adamod = AdaLN(hidden), AdaLN(hidden)
        self.norm = RMSNorm(hidden, affine=False)
        self.self_attention = MoEAttention(
            hidden, heads, reference_embeddings, avatar=avatar, last=last,
        )
        if first:
            self.x_mlp = MLP(hidden, ffn)
        else:
            self.x_mlp = MoE(hidden, num_experts, expert_hidden_size, top_k)
        self.c_mlp = None if last else MLP(hidden, condition_ffn)
        self.a_adamod = AdaLN(hidden) if avatar else None
        if avatar:
            self.a_mlp = MLP(hidden, condition_ffn)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        # Each GEMM keeps its single-timestep row shape; tables are runtime activations.
        self.register_buffer("x_modulation", torch.stack([
            torch.cat(self.x_adamod(time), dim=0) for time in times
        ]), persistent=False)
        self.register_buffer("c_modulation", torch.cat(self.c_adamod(times[0]), dim=0), persistent=False)
        if self.a_adamod is not None:
            self.register_buffer("a_modulation", torch.cat(self.a_adamod(times[0]), dim=0), persistent=False)
        self.x_adamod = self.c_adamod = self.a_adamod = None

    def avatar(
        self, video, audio, refs, caption, step: int, pos, history, *,
        caption_kv: AvatarCaptionKV | None = None, caption_pending: list[AvatarCaptionKV] | None = None,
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
        )
        if rx is not None:
            refs = refs + self.norm(rx) * rg
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * rms)) * rmg
        video = video + self.norm(vx) * xg
        video = video + self.norm(self.x_mlp(self.norm(video) * xms)) * xmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        if not self.last and caption_kv is None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return video, audio, refs, caption, current

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(refs) * ss, self.norm(caption) * cs, reference_ropes, reference_segment,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * sg
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * sms)) * smg
        if not self.last:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return refs, caption, conditions

    def editing(
        self, video, source, step: int | Tensor, conditions, pos, history, cache_sink,
        *, workspace: EditingAttentionWorkspace | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(-2)
        if source is not None:
            ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        vx, sx, current = self.self_attention.editing(
            self.norm(video) * xs, self.norm(source) * ss if source is not None else None,
            conditions, pos, history, cache_sink,
            workspace=workspace,
        )
        video = video + self.norm(vx) * xg
        if self.last:
            video = video + self.norm(self.x_mlp(self.norm(video) * xms)) * xmg
        elif source is None:
            x_in = self.norm(video) * xms
            x_out = self.x_mlp(x_in)
            video = video + self.norm(x_out) * xmg
        else:
            source = source + self.norm(sx) * sg
            x_in, s_in = self.norm(video) * xms, self.norm(source) * sms
            x_out, s_out = self.x_mlp(torch.cat((x_in, s_in))).split((len(video), len(source)))
            video = video + self.norm(x_out) * xmg
            source = source + self.norm(s_out) * smg
        return video, source, current


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.norm = RMSNorm(hidden, affine=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden))
        self.linear = nn.Linear(hidden, video_channels)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        self.register_buffer("scale", torch.cat([
            1 + self.adaln_modulation(time) for time in times
        ]), persistent=False)
        self.adaln_modulation = None

    def forward(self, x: Tensor, step: int | Tensor) -> Tensor:
        return self.linear(self.norm(x) * self.scale[step])


class ViduS3AvatarMoEDiT(nn.Module):
    _repeated_blocks = ["MoEBlock"]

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
        sink_frame_num=4,
        kv_cache_max_frames=19,
    ):
        super().__init__()
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        if (not 1 <= sink_frame_num < kv_cache_max_frames or (sink_frame_num - 1) % 3
                or (kv_cache_max_frames - sink_frame_num) % 3):
            raise ValueError("KV cache must retain the head and whole chunks, with a nonempty rolling window")
        if not 0 < top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        if reference_embeddings < 4:
            raise ValueError("Avatar requires an identity embedding and three reference embeddings")
        self.num_heads = num_attention_heads
        self.rope_interpolate_factor = rope_interpolate_factor
        self.sink_frames, self.cache_frames = sink_frame_num, kv_cache_max_frames
        self.patch_embed = nn.Sequential(nn.Linear(video_channels, hidden_size), RMSNorm(hidden_size))
        self.a_embed = nn.Sequential(nn.Linear(dac_channels + speech_channels, hidden_size), RMSNorm(hidden_size))
        self.c_embed = CaptionEmbedding(text_dim, hidden_size, caption_length, buffer_dtype=torch.float32)
        self.timestep_embed = TimestepEmbedding(hidden_size)
        self.vidu_blocks = nn.ModuleList(
            MoEBlock(
                hidden_size, num_attention_heads,
                ffn=ffn_hidden_size, condition_ffn=condition_ffn_hidden_size,
                num_experts=num_experts, expert_hidden_size=expert_hidden_size,
                top_k=top_k, reference_embeddings=reference_embeddings,
                avatar=True, first=i == 0, last=i == num_layers - 1,
            ) for i in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels)
        self._adaln_precomputed = False
        self.kv_compressor = None
        self.reset()

    def reset(self):
        self.history = tuple(() for _ in self.vidu_blocks)
        self.caption_cache = []
        self.prompt = None

    def precompute(self, timesteps, device, dtype):
        if self._adaln_precomputed:
            return
        self.adaln_timesteps = timesteps * 1000
        times = timesteps.to(device=device, dtype=torch.float32)
        embeddings = tuple(self.timestep_embed(time.reshape(1).to(dtype)) for time in times)
        for block in self.vidu_blocks:
            block.precompute_adaln(embeddings)
        self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self._adaln_precomputed = True

    def forward(self, video, prompt, step: int, audio, references, *, commit: bool):
        device = video.device
        frames, height, width = video.shape[2:]
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = tuple(tuple(ref.shape[2:]) for ref in references)
        if prompt is not self.prompt:
            self.caption_cache, self.prompt = [], prompt
        with torch.autocast(device.type, enabled=False):
            x = self.patch_embed(video[0].permute(1, 2, 3, 0).flatten(0, 2))
            refs = x[:0]
            if reference_grids:
                refs = self.patch_embed(torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references]))
            caption = self.c_embed(prompt) if not self.caption_cache else None
            cached = self.history[0]
            cached_frames = [kv_tokens(entry) // (height * width) for entry in cached]
            past_frames = sum(cached_frames)
            past_audio = sum(kv_tokens(entry, 2) for entry in cached)
            audio_length = audio.shape[-1]
            audio = self.a_embed(audio[0].T)
            pos = AvatarPositions(
                video_rotary(((frames, height, width),), past_frames, head_dim, device, mode="exp"),
                temporal_rotary(past_audio, audio_length, head_dim // 4, device,
                                mode="exp", interpolation=self.rope_interpolate_factor),
                video_rotary(((past_frames, height, width),), 0, head_dim, device, mode="exp"),
                temporal_rotary(0, past_audio, head_dim // 4, device, mode="exp",
                                interpolation=self.rope_interpolate_factor),
                video_rotary(reference_grids, 0, head_dim, device, mode="pow", pinned=True) if reference_grids else None,
                torch.tensor([i for i, shape in enumerate(reference_grids, 1) for _ in range(math.prod(shape))],
                             device=device, dtype=torch.long),
                tuple(math.prod(shape) for shape in reference_grids),
            )
            pending = []
            caption_kv = self.caption_cache or None
            caption_pending = self.caption_cache if not self.caption_cache else None
            for i, (block, history) in enumerate(zip(self.vidu_blocks, self.history)):
                x, audio, refs, caption, current = block.avatar(
                    x, audio, refs, caption, step, pos, unpack_kv(history, self.kv_compressor),
                    caption_kv=None if caption_kv is None else caption_kv[i],
                    caption_pending=caption_pending,
                )
                if commit:
                    pending.append((*history, pack_kv(current, self.kv_compressor)))
            if commit:
                total, start, keep = past_frames + frames, 0, []
                for i, count in enumerate((*cached_frames, frames)):
                    if total > self.cache_frames and start >= self.sink_frames:
                        total -= count
                    else:
                        keep.append(i)
                    start += count
                self.history = tuple(tuple(history[i] for i in keep) for history in pending)
            result = self.final_layer(x, step)
        return result.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


class ViduS3EditingMoEDiT(nn.Module):
    _repeated_blocks = ["MoEBlock"]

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
        sink_frame_num=1,
        kv_cache_max_frames=7,
    ):
        super().__init__()
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        if not 1 <= sink_frame_num < kv_cache_max_frames:
            raise ValueError("KV cache must retain the head and whole chunks, with a nonempty rolling window")
        if not 0 < top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.num_heads = num_attention_heads
        self.sink_frames, self.cache_frames = sink_frame_num, kv_cache_max_frames
        self.patch_embed = nn.Sequential(nn.Linear(video_channels, hidden_size), RMSNorm(hidden_size))
        self.c_embed = CaptionEmbedding(text_dim, hidden_size, caption_length, buffer_dtype=torch.float32)
        self.timestep_embed = TimestepEmbedding(hidden_size)
        self.vidu_blocks = nn.ModuleList(
            MoEBlock(
                hidden_size, num_attention_heads,
                ffn=ffn_hidden_size, condition_ffn=condition_ffn_hidden_size,
                num_experts=num_experts, expert_hidden_size=expert_hidden_size,
                top_k=top_k, reference_embeddings=0,
                avatar=False, first=i == 0, last=i == num_layers - 1,
            ) for i in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels)
        self._adaln_precomputed = False
        self.kv_compressor = None
        self.reset()

    def reset(self):
        self.history = tuple(() for _ in self.vidu_blocks)
        self.conditions = None
        self.workspace = tuple({} for _ in self.vidu_blocks)

    def precompute(self, timesteps, device, dtype):
        if self._adaln_precomputed:
            return
        times = timesteps.to(device=device, dtype=torch.float32)
        self.adaln_timesteps = times * 1000
        embeddings = tuple(self.timestep_embed(time.reshape(1).to(dtype)) for time in times)
        for block in self.vidu_blocks:
            block.precompute_adaln(embeddings)
        self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self._adaln_precomputed = True

    def prefill(self, references, prompt, device, dtype):
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = tuple(tuple(ref.shape[2:]) for ref in references)
        refs = self.patch_embed(torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references]))
        caption = self.c_embed(prompt)
        reference_ropes = tuple(video_rotary((shape,), 0, head_dim, device, mode="pow") for shape in reference_grids)
        reference_segment = temporal_rotary(2, 1, head_dim, device, mode="pow", dtype=dtype)
        conditions = []
        for block in self.vidu_blocks:
            refs, caption, condition = block.prefill_editing(refs, caption, reference_ropes, reference_segment)
            conditions.append(condition)
        self.conditions = conditions

    def editing_positions(self, frames, height, width, past_frames, device, dtype):
        head_dim = self.patch_embed[0].out_features // self.num_heads
        return EditingPositions(
            video_rotary(((frames, height, width),), past_frames, head_dim, device, mode="pow"),
            video_rotary(((max(0, past_frames - self.sink_frames), height, width),), self.sink_frames,
                         head_dim, device, mode="pow"),
            temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=dtype),
            self.sink_frames,
        )

    def forward(self, video, source, step: int | Tensor, *, commit: bool):
        device, dtype = video.device, video.dtype
        frames, height, width = video.shape[2:]
        with torch.autocast(device.type, enabled=False):
            x = self.patch_embed(video[0].permute(1, 2, 3, 0).flatten(0, 2))
            source = None if self.workspace[0] else self.patch_embed(source[0].permute(1, 2, 3, 0).flatten(0, 2))
            pos = self.editing_positions(frames, height, width, len(self.history[0]), device, dtype)
            cache_sink = len(self.history[0]) < self.sink_frames
            pending = []
            for i, block in enumerate(self.vidu_blocks):
                history = unpack_kv(self.history[i], self.kv_compressor)
                x, source, current = block.editing(
                    x, source, step, self.conditions[i], pos, history, cache_sink, workspace=self.workspace[i],
                )
                if commit:
                    self.workspace[i].clear()
                    pending.append(current)
            result = self.final_layer(x, step)
        if commit:
            self.commit_editing(pending)
        return result.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()

    def commit_editing(self, current):
        pending = []
        for history, kv in zip(self.history, current, strict=True):
            updated = (*history, pack_kv(kv, self.kv_compressor))
            if len(updated) > self.cache_frames:
                updated = updated[:self.sink_frames] + updated[-(self.cache_frames - self.sink_frames):]
            pending.append(updated)
        self.history = tuple(pending)
