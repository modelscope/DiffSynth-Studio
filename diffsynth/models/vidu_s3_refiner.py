"""Vidu-S3 Refiner: INT8 transformer blocks + fp32 learned latent upscaler."""

from functools import partial

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .vidu_s3_kernels import apply_rotary, refiner_affine, refiner_swiglu, video_rotary, temporal_rotary
from .vidu_s3_dit import GatedMLP, HeadAttention, TimestepEmbedding, sequence_counts, gather_sequence, sequence_to_heads, heads_to_sequence
from ..core.attention import attention_forward
from ..core.distributed import sequence_parallel_recipe
from ..core.vram.dtype_guard import DtypeGuardMixin
from .vidu_s3_quant import ViduInt8Linear


class RMSNorm(nn.Module):
    def __init__(self, size: int, *, affine: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.bfloat16)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
        if self.weight is not None:
            value = value * self.weight.float()
        return value.to(x.dtype)


class RefinerAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, *, avatar: bool, quantized: bool, cp_group=None,
                 quantized_cp_rank: int | None = None):
        super().__init__()
        self.cp_group = cp_group
        self.head_attention = HeadAttention()
        self.heads, self.head_dim = heads, hidden // heads
        self.quantized_cp_rank = quantized_cp_rank
        linear = ViduInt8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
            self.a_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.a_q_layernorm, self.a_k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

    def project_qkv(self, value: Tensor, projection: ViduInt8Linear | nn.Linear, counts: tuple[int, ...]) -> Tensor:
        rank = self.quantized_cp_rank
        if rank is not None:
            from ..triton_ops.int8 import int8_linear_prequantized, int8_quantize_groups

            batch = value.shape[0]
            row_counts = tuple(count * batch for count in counts)
            rows, scales = int8_quantize_groups(value.transpose(0, 1), 64)
            rows = gather_sequence(rows, row_counts, self.cp_group)
            scales = gather_sequence(scales, row_counts, self.cp_group)
            heads = self.heads // len(counts)
            width = heads * 3 * self.head_dim
            start = rank * width
            projected = int8_linear_prequantized(
                rows, scales, projection.weight.narrow(0, start, width),
                projection.weight_scale.narrow(0, start, width), dtype=value.dtype,
            )
            # Match contiguous sequence_to_heads output: [tokens, local heads, batch, QKV, head dim].
            return projected.reshape(sum(counts), batch, heads, 3, self.head_dim).permute(0, 2, 1, 3, 4).contiguous()
        qkv = projection(value).unflatten(-1, (self.heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)
        return sequence_to_heads(qkv, counts, self.cp_group)

    def project_output(self, value: Tensor, projection: ViduInt8Linear | nn.Linear, counts: tuple[int, ...]) -> Tensor:
        rank, size = self.quantized_cp_rank, len(counts)
        band = self.heads // size * self.head_dim
        if rank is None or band % 64:
            # A G64 group that crosses head bands must be quantized after reassembly.
            return projection(heads_to_sequence(value, counts, self.cp_group).permute(2, 0, 1, 3).flatten(2))

        from ..triton_ops.int8 import int8_linear_prequantized, int8_quantize_groups

        batch = value.shape[2]
        row_counts = [count * batch for count in counts]
        rows, scales = int8_quantize_groups(value.permute(0, 2, 1, 3).flatten(2), 64)
        local_rows, groups = row_counts[rank], band // 64
        wire = torch.cat((rows.view(torch.uint8), scales.view(torch.uint8)), dim=1)
        received = wire.new_empty((size * local_rows, wire.shape[1]))
        dist.all_to_all_single(received, wire, output_split_sizes=[local_rows] * size,
                               input_split_sizes=row_counts, group=self.cp_group)
        # For each (token, batch) row, concatenate bands in source-rank order for the full-K projection.
        rows = (received[:, :band].view(torch.int8).reshape(size, local_rows, band)
                .transpose(0, 1).contiguous().flatten(1))
        scales = (received[:, band:].view(torch.float32).reshape(size, local_rows, groups)
                  .transpose(0, 1).contiguous().flatten(1))
        projected = int8_linear_prequantized(
            rows, scales, projection.weight, projection.weight_scale, dtype=value.dtype,
        )
        return projected.unflatten(0, (counts[rank], batch)).transpose(0, 1)

    def forward(self, video: Tensor, audio: Tensor | None, video_rope, audio_rope, lengths=None):
        video_counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        qkv = self.project_qkv(video, self.x_qkv, video_counts)
        q, k, v = qkv.permute(2, 1, 0, 3, 4).unbind(-2)
        # Refiner keeps Q/K normalization and rotation in FP32 until this cast.
        q = apply_rotary(self.q_layernorm(q.float()), video_rope, output_dtype=q.dtype)
        k = apply_rotary(self.k_layernorm(k.float()), video_rope, output_dtype=k.dtype)
        local_lengths = [q.shape[2]]
        if audio is not None:
            audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
            aqkv = self.project_qkv(audio, self.a_qkv, audio_counts)
            aq, ak, av = aqkv.permute(2, 1, 0, 3, 4).unbind(-2)
            aq = apply_rotary(self.a_q_layernorm(aq.float()), audio_rope, output_dtype=aq.dtype)
            ak = apply_rotary(self.a_k_layernorm(ak.float()), audio_rope, output_dtype=ak.dtype)
            local_lengths.append(aq.shape[2])
            q, k, v = torch.cat((q, aq), dim=2), torch.cat((k, ak), dim=2), torch.cat((v, av), dim=2)
        out = attention_forward(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
            customized_attention_forward=partial(self.attend, local_lengths, lengths),
        ).permute(1, 2, 0, 3)
        if audio is None:
            return self.project_output(out, self.x_proj, video_counts), None
        x_out, a_out = out.split(local_lengths)
        return self.project_output(x_out, self.x_proj, video_counts), self.project_output(a_out, self.a_proj, audio_counts)

    def attend(self, local_lengths, lengths, q, k, v, *patterns, **kwargs):
        if q.shape[1] == sum(local_lengths):
            return self.head_attention(q, k, v)
        # Ulysses concatenates each rank's video and audio. Restore the global order without padding.
        indices = torch.arange(q.shape[1], device=q.device).view(-1, sum(local_lengths))
        valid = torch.cat([part.flatten()[:length] for part, length in zip(indices.split(local_lengths, dim=1), lengths)])
        out = self.head_attention(q[:, valid], k[:, valid], v[:, valid])
        return q.new_zeros(q.shape).index_copy_(1, valid, out)


class AdaLN(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden, 4 * hidden, dtype=torch.bfloat16)

    def forward(self, time: Tensor):
        scale, gate, mlp_scale, mlp_gate = self.modulate_proj(F.silu(time)).chunk(4, dim=-1)
        return scale, gate.tanh(), mlp_scale, mlp_gate.tanh()


@sequence_parallel_recipe(
    split_dimensions_for_inputs={"video": 1, "audio": 1, "selector": 0, "video_rope": 0, "audio_rope": 0},
    gather_dimensions_for_outputs={"video": 1, "audio": 1},
    no_exchange_modules=("self_attention.head_attention",),
)
class RefinerBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ffn: int, *, avatar: bool, quantized: bool, cp_group=None,
                 quantized_cp_rank: int | None = None):
        super().__init__()
        self.self_attention = RefinerAttention(
            hidden, heads, avatar=avatar, quantized=quantized, cp_group=cp_group,
            quantized_cp_rank=quantized_cp_rank,
        )
        self.x_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=torch.bfloat16)
        self.x_adamod = AdaLN(hidden)
        self.a_adamod = AdaLN(hidden) if avatar else None
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=torch.bfloat16)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        # Keep tanh in BF16, then add one to the two scales in FP32, as in forward.
        values = torch.stack([torch.cat(self.x_adamod(time), dim=0).float() for time in embeddings])
        values[:, 0].add_(1)
        values[:, 2].add_(1)
        self.register_buffer("x_modulation", values, persistent=False)
        if self.a_adamod is not None:
            values = torch.cat(self.a_adamod(embeddings[0]), dim=0).float()
            values[0].add_(1)
            values[2].add_(1)
            self.register_buffer("a_modulation", values, persistent=False)

    def forward(self, video, audio, selector: Tensor | int, video_rope, audio_rope, lengths=None):
        xs, xg, xms, xmg = self.x_modulation.unbind(1)
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            selector = None
        video_input = refiner_affine(video, xs, selector=selector)
        audio_input = None
        if audio is not None:
            aas, ag, ams, amg = self.a_modulation.unbind(0)
            audio_input = refiner_affine(audio, aas)
        vx, ax = self.self_attention(video_input, audio_input, video_rope, audio_rope, lengths)
        quantized = isinstance(self.x_mlp.linear_fc2, ViduInt8Linear)
        video = refiner_affine(vx, xg, video, selector=selector)
        video_input = refiner_affine(video, xms, selector=selector)
        video_update = refiner_swiglu(video_input, self.x_mlp) if quantized else self.x_mlp(video_input)
        video = refiner_affine(video_update, xmg, video, selector=selector)
        if audio is not None:
            audio = refiner_affine(ax, ag, audio)
            audio_input = refiner_affine(audio, ams)
            audio_update = refiner_swiglu(audio_input, self.a_mlp) if quantized else self.a_mlp(audio_input)
            audio = refiner_affine(audio_update, amg, audio)
        return video, audio


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16))
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer("scale", torch.cat([
            1 + self.adaln_modulation(time).float() for time in embeddings
        ]), persistent=False)

    def forward(self, video: Tensor, selector: Tensor | int) -> Tensor:
        return self.linear((self.norm(video.float()) * self.scale[selector]).to(video.dtype))


class UpscaleBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.norm1(self.conv1(x)))
        return F.silu(x + self.norm2(self.conv2(hidden)))


class SpatialUpsampler(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_shuffle(self.conv(x), 2)


class LatentUpscaler(DtypeGuardMixin, nn.Module):
    def __init__(self, in_channels: int, channels: int, blocks: int):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    @property
    def dtype_guarded_tensor_names(self):
        return tuple(name for name, _ in self.named_parameters()) + tuple(name for name, _ in self.named_buffers())

    def forward(self, x: Tensor) -> Tensor:
        # Compute in fp32 (the weights' native dtype); restore the caller's dtype on exit.
        dtype = x.dtype
        x = x.to(torch.float32)
        batch, _, frames, _, _ = x.shape
        hidden = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.upsampler(hidden.transpose(1, 2).flatten(0, 1))
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(x.transpose(1, 2).flatten(0, 1), size=hidden.shape[-2:], mode="bilinear", align_corners=False)
        out = self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)
        return out.to(dtype)


class ViduS3Refiner(nn.Module):
    _repeated_blocks = ["RefinerBlock"]

    KIND = "refiner"
    num_chunks = 0

    def __init__(
        self,
        hidden_size=4096,
        num_attention_heads=32,
        num_layers=24,
        ffn_hidden_size=10880,
        video_channels=48,
        upscaler_channels=256,
        upscaler_blocks=4,
        dac_channels=64,
        rope_interpolate_factor=8.333333333333334,
        task="avatar",
        quantized=False,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.task = task
        self.dtype = dtype
        self.num_heads = num_attention_heads
        self.cp_group = None
        if num_attention_heads <= 0 or hidden_size <= 0 or hidden_size % (16 * num_attention_heads) or num_layers <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.rope_interpolate_factor = rope_interpolate_factor if avatar else 1.0
        self.patch_embed = nn.Sequential(nn.Linear(video_channels, hidden_size, dtype=dtype), RMSNorm(hidden_size))
        self.a_embed = nn.Sequential(nn.Linear(dac_channels, hidden_size, dtype=dtype), RMSNorm(hidden_size)) if avatar else None
        self.timestep_embed = TimestepEmbedding(hidden_size, dtype=dtype)
        self.vidu_blocks = nn.ModuleList(
            RefinerBlock(hidden_size, num_attention_heads, ffn_hidden_size, avatar=avatar, quantized=quantized)
            for _ in range(num_layers)
        )
        self.final_layer = FinalLayer(hidden_size, video_channels)
        self.upscaler = LatentUpscaler(video_channels, upscaler_channels, upscaler_blocks)
        self._adaln_precomputed = False
        self.reset()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        out = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.upscaler.to(self.dtype)
        return out

    def ensure_precomputed(self, device):
        if self._adaln_precomputed:
            return
        embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=self.dtype, device=device))
                           for time in (0.0, 0.5))
        for block in self.vidu_blocks:
            block.precompute_adaln(embeddings)
        self.final_layer.precompute_adaln(embeddings)
        self._adaln_precomputed = True

    def prepare_positions(self, state, audio_ref):
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(((frames, height, width),), 0, head_dim, state.device, mode="exp")
        selector = (torch.arange(frames, device=state.device) >= (1 if avatar else frames - 1))
        selector = selector.repeat_interleave(height * width).long()
        audio_rope = None
        if avatar:
            audio_rope = temporal_rotary(
                0, audio_ref.shape[-1], head_dim // 4, state.device,
                mode="exp", interpolation=self.rope_interpolate_factor,
            )
        return selector, video_rope, audio_rope

    def forward_with_positions(self, state, audio_ref, positions):
        self.ensure_precomputed(state.device)
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(video.transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(audio.transpose(0, 1))
        lengths = [x.shape[1] for x in (video, audio) if x is not None]
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope, lengths)
        velocity = self.final_layer(video, selector).transpose(0, 1)
        return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()

    def reset(self):
        self.previous_lr = self.dac_tail = None
        self.next_start = 0


class ViduS3RefinerPruned(DtypeGuardMixin, ViduS3Refiner):
    """ViduS3Refiner with precomputed timestep modulation.

    Tables stay fp32 to match the refiner's fp32 modulation path.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        hidden, layers = self.patch_embed[0].out_features, len(self.vidu_blocks)
        for block in self.vidu_blocks:
            del block.x_adamod
            if block.a_adamod is not None:
                del block.a_adamod
        del self.final_layer.adaln_modulation
        del self.timestep_embed
        self.x_modulation_table = nn.Parameter(torch.empty(layers, 2, 4, hidden, dtype=torch.float32), requires_grad=False)
        if self.task == "avatar":
            self.a_modulation_table = nn.Parameter(torch.empty(layers, 4, hidden, dtype=torch.float32), requires_grad=False)
        self.final_scale_table = nn.Parameter(torch.empty(2, hidden, dtype=torch.float32), requires_grad=False)

    @property
    def dtype_guarded_tensor_names(self):
        names = ["x_modulation_table", "final_scale_table"]
        if self.task == "avatar":
            names.append("a_modulation_table")
        return tuple(names)

    def ensure_precomputed(self, device):
        if self._adaln_precomputed:
            return
        for i, block in enumerate(self.vidu_blocks):
            block.register_buffer("x_modulation", self.x_modulation_table[i].to(device), persistent=False)
            if self.task == "avatar":
                block.register_buffer("a_modulation", self.a_modulation_table[i].to(device), persistent=False)
        self.final_layer.register_buffer("scale", self.final_scale_table.to(device), persistent=False)
        self._adaln_precomputed = True
