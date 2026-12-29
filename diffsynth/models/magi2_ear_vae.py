# Copyright (c) 2020 Phil Wang
# Copyright (c) 2023 Stability AI
# Copyright (c) 2023-present, Descript
# Copyright (c) 2024 NVIDIA CORPORATION.
# Copyright (c) The εar-VAE Authors (Eps-Acoustic-Revolution-Lab).
# Modifications Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# From εar-VAE (https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE, model/ear_vae.py, model/autoencoders.py and
# model/transformer.py, Apache License 2.0), which builds on stable-audio-tools
# (https://github.com/Stability-AI/stable-audio-tools, stable_audio_tools/models/autoencoders.py and transformer.py,
# MIT License), itself partly from x-transformers (https://github.com/lucidrains/x-transformers, MIT License);
# SnakeBeta is adapted from BigVGAN (https://github.com/NVIDIA/BigVGAN, activations.py, MIT License) and the
# weight-normalized convolutions from descript-audio-codec (https://github.com/descriptinc/descript-audio-codec,
# dac/nn/layers.py, MIT License). The MIT license texts are in THIRD_PARTY_LICENSES.md.
# Modified by SandAI: inference only, in the one configuration of the 44.1 kHz εar-VAE (snake activations,
# transposed-convolution upsampling, a rotary self-attention transformer before the decoder), the attention in
# FlashAttention; the encoder returns the posterior mean; the latents are normalized for MAGI-2.
# Modified for DiffSynth-Studio: PyTorch SDPA and separate VAE weight and latent stats loading.

"""The εar-VAE audio VAE: 44.1 kHz stereo waveforms <-> 64-channel latents at 1/1024 of the sample rate."""

import math
from functools import reduce

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

# The published weights were saved through the deprecated ``torch.nn.utils.weight_norm`` (``weight_g`` / ``weight_v``);
# ``torch.nn.utils.parametrizations.weight_norm`` names its parameters differently and cannot load them.
from torch.nn.utils import weight_norm

# ---------------------------------------------------------------------------
# Convolutional encoder / decoder (Oobleck)
# ---------------------------------------------------------------------------


def WNConv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class SnakeBeta(nn.Module):
    """x + 1 / beta * sin^2(alpha * x), per channel, alpha and beta on a log scale."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        alpha = torch.exp(self.alpha.unsqueeze(0).unsqueeze(-1))  # line up with x to [B, C, T]
        beta = torch.exp(self.beta.unsqueeze(0).unsqueeze(-1))
        return x + (1.0 / (beta + 0.000000001)) * torch.pow(torch.sin(x * alpha), 2)


class ResidualUnit(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        act = SnakeBeta(channels)
        padding = (dilation * (7 - 1)) // 2
        self.layers = nn.Sequential(
            act,
            WNConv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            act,
            WNConv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            ResidualUnit(in_channels, dilation=1),
            ResidualUnit(in_channels, dilation=3),
            ResidualUnit(in_channels, dilation=9),
            SnakeBeta(in_channels),
            WNConv1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, x):
        return self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            WNConvTranspose1d(
                in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)
            ),
            ResidualUnit(out_channels, dilation=1),
            ResidualUnit(out_channels, dilation=3),
            ResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x):
        return self.layers(x)


class OobleckEncoder(nn.Module):
    """[B, in_channels, S] -> [B, latent_dim, S / prod(strides)]."""

    def __init__(self, in_channels, channels, latent_dim, c_mults, strides):
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers = [WNConv1d(in_channels, widths[0], kernel_size=7, padding=3)]
        layers += [EncoderBlock(widths[i], widths[i + 1], strides[i]) for i in range(len(strides))]
        layers += [SnakeBeta(widths[-1]), WNConv1d(widths[-1], latent_dim, kernel_size=3, padding=1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class OobleckDecoder(nn.Module):
    """[B, latent_dim, A] -> [B, out_channels, A * prod(strides)]."""

    def __init__(self, out_channels, channels, latent_dim, c_mults, strides):
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers = [WNConv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        layers += [DecoderBlock(widths[i], widths[i - 1], strides[i - 1]) for i in range(len(strides), 0, -1)]
        layers += [SnakeBeta(widths[0]), WNConv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------------------------
# Latent transformer
# ---------------------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    @torch.amp.autocast("cuda", enabled=False)
    def forward_from_seq_len(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).to(torch.float32)
        freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def rotate_half(x):
    x = rearrange(x, "... (j d) -> ... j d", j=2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def apply_rotary_pos_emb(t, freqs):
    out_dtype = t.dtype

    # cast to float32 if necessary for numerical stability
    dtype = reduce(torch.promote_types, (t.dtype, freqs.dtype, torch.float32))
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs, t = freqs.to(dtype), t.to(dtype)
    freqs = freqs[-seq_len:, :]

    # partial rotary embeddings, Wang et al. GPT-J
    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    t = (t * freqs.cos()) + (rotate_half(t) * freqs.sin())

    t, t_unrotated = t.to(out_dtype), t_unrotated.to(out_dtype)

    return torch.cat((t, t_unrotated), dim=-1)


class LayerNorm(nn.Module):
    """Bias-less layer norm (the bias is a fixed zero buffer)."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class GLU(nn.Module):
    def __init__(self, dim_in, dim_out, activation):
        super().__init__()
        self.act = activation
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * self.act(gate)


class FeedForward(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, dim, mult=4):
        super().__init__()
        inner_dim = int(dim * mult)
        # The identities keep the parameter names of the checkpoint (ff.0 / ff.2).
        self.ff = nn.Sequential(GLU(dim, inner_dim, nn.SiLU()), nn.Identity(), nn.Linear(inner_dim, dim), nn.Identity())

    def forward(self, x):
        return self.ff(x)


class Attention(nn.Module):
    def __init__(self, dim, dim_heads):
        super().__init__()
        self.num_heads = dim // dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, rotary_pos_emb):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))

        dtype = q.dtype
        freqs = rotary_pos_emb.to(torch.float32)
        q = apply_rotary_pos_emb(q.to(torch.float32), freqs).to(dtype)
        k = apply_rotary_pos_emb(k.to(torch.float32), freqs).to(dtype)

        # Keep the upstream fp16 attention inputs and output rounding.
        q, k, v = (t.to(torch.float16) for t in (q, k, v))
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(rearrange(out.to(dtype=x.dtype), "b h n d -> b n (h d)"))


class TransformerBlock(nn.Module):
    def __init__(self, dim, dim_heads):
        super().__init__()
        self.pre_norm = LayerNorm(dim)
        self.self_attn = Attention(dim, dim_heads)
        self.ff_norm = LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x, rotary_pos_emb):
        x = x + self.self_attn(self.pre_norm(x), rotary_pos_emb)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    """[B, N, dim] -> [B, N, dim]."""

    def __init__(self, dim, depth, dim_heads):
        super().__init__()
        self.rotary_pos_emb = RotaryEmbedding(max(dim_heads // 2, 32))
        self.layers = nn.ModuleList([TransformerBlock(dim, dim_heads) for _ in range(depth)])

    def forward(self, x):
        rotary_pos_emb = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, rotary_pos_emb)
        return x


# ---------------------------------------------------------------------------
# The VAE
# ---------------------------------------------------------------------------


class EAR_VAE(nn.Module):
    """The 44.1 kHz εar-VAE (``config/model_config.json`` of the release)."""

    sample_rate = 44100

    def __init__(self, channels=128, latent_dim=64, c_mults=(1, 2, 4, 8, 16), strides=(2, 4, 4, 4, 8)):
        super().__init__()
        c_mults, strides = list(c_mults), list(strides)
        self.latent_dim = latent_dim
        self.downsampling_ratio = math.prod(strides)
        # The encoder outputs the posterior mean and log-variance.
        self.encoder = OobleckEncoder(2, channels, 2 * latent_dim, c_mults, strides)
        self.transformers = ContinuousTransformer(latent_dim, depth=2, dim_heads=32)
        self.decoder = OobleckDecoder(2, channels, latent_dim, c_mults, strides)

    def encode(self, audio):
        """[B, 2, S] waveform -> [B, latent_dim, S / 1024], the mean of the posterior."""
        mean, _ = self.encoder(audio).chunk(2, dim=1)
        return mean

    def decode(self, z):
        """[B, latent_dim, A] -> [B, 2, A * 1024] waveform."""
        z = self.transformers(z.permute(0, 2, 1)).permute(0, 2, 1)
        return self.decoder(z)


class AudioVAE:
    """Normalize MAGI-2 audio latents using stats separate from the loaded VAE.

    ``stats_path`` is ``audio_latent_stats.safetensors`` (per-channel ``mean`` and ``std``).
    Inputs must be on the device and in the computation dtype expected by ``vae``.
    """

    sample_rate = EAR_VAE.sample_rate

    def __init__(self, vae: EAR_VAE, stats_path: str):
        self.vae = vae
        stats = load_file(stats_path)
        self.mean = stats["mean"].float().view(1, -1, 1)
        self.std = stats["std"].float().view(1, -1, 1)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """[2, S] waveform -> [S / 1024, 64] normalized latents in float32."""
        latents = self.vae.encode(waveform[None]).float()
        return ((latents - self.mean.to(latents.device)) / self.std.to(latents.device))[0].T

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[A, 64] normalized latents -> [2, A * 1024] waveform."""
        z = latents.T[None].float() * self.std.to(latents.device) + self.mean.to(latents.device)
        return self.vae.decode(z.to(latents.dtype))[0]
