# Copyright (c) 2026 SandAI. All Rights Reserved.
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

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F


def _snake_beta(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class SnakeBeta(nn.Module):
    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = True):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
        self.beta = nn.Parameter(torch.zeros(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha, beta = torch.exp(alpha), torch.exp(beta)
        return _snake_beta(x, alpha, beta)


def _get_activation(activation: Literal["elu", "snake", "none"], channels: int | None = None) -> nn.Module:
    if activation == "elu":
        return nn.ELU()
    if activation == "snake":
        return SnakeBeta(channels)
    if activation == "none":
        return nn.Identity()
    raise ValueError(f"Unknown activation {activation}")


class _WeightNormConv1d(nn.Conv1d):
    # weight computed in forward (not stored) so disk-offload deepcopy sees only leaf params
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        w = self.weight.detach().clone()
        del self.weight
        self.weight_v = nn.Parameter(w)
        self.weight_g = nn.Parameter(torch.norm_except_dim(w, 2, 0))

    def forward(self, x):
        w = torch._weight_norm(self.weight_v, self.weight_g, 0)
        return self._conv_forward(x, w, self.bias)


class _WeightNormConvTranspose1d(nn.ConvTranspose1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        w = self.weight.detach().clone()
        del self.weight
        self.weight_v = nn.Parameter(w)
        self.weight_g = nn.Parameter(torch.norm_except_dim(w, 2, 0))

    def forward(self, x, output_size=None):
        w = torch._weight_norm(self.weight_v, self.weight_g, 0)
        output_padding = self._output_padding(x, output_size, self.stride, self.padding, self.kernel_size, self.dilation)
        return F.conv_transpose1d(x, w, self.bias, self.stride, self.padding, output_padding, self.groups, self.dilation)


def wn_conv1d(*args, **kwargs) -> nn.Module:
    return _WeightNormConv1d(*args, **kwargs)


def wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return _WeightNormConvTranspose1d(*args, **kwargs)


class VAEBottleneck(nn.Module):
    def encode(self, x: torch.Tensor, return_info: bool = False, **kwargs):
        mean, scale = x.chunk(2, dim=1)
        stdev = F.softplus(scale) + 1e-4
        var = stdev * stdev
        logvar = torch.log(var)
        latents = torch.randn_like(mean) * stdev + mean
        kl = (mean * mean + var - logvar - 1).sum(1).mean()
        if return_info:
            return latents, {"kl": kl}
        return latents

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ResidualUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, use_snake: bool = False):
        super().__init__()
        padding = (dilation * (7 - 1)) // 2
        act = "snake" if use_snake else "elu"
        self.layers = nn.Sequential(
            _get_activation(act, channels=out_channels),
            wn_conv1d(in_channels, out_channels, kernel_size=7, dilation=dilation, padding=padding),
            _get_activation(act, channels=out_channels),
            wn_conv1d(out_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x) + x


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, use_snake: bool = False):
        super().__init__()
        act = "snake" if use_snake else "elu"
        self.layers = nn.Sequential(
            ResidualUnit(in_channels, in_channels, 1, use_snake=use_snake),
            ResidualUnit(in_channels, in_channels, 3, use_snake=use_snake),
            ResidualUnit(in_channels, in_channels, 9, use_snake=use_snake),
            _get_activation(act, channels=in_channels),
            wn_conv1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, use_snake: bool = False, use_nearest_upsample: bool = False):
        super().__init__()
        act = "snake" if use_snake else "elu"
        if use_nearest_upsample:
            upsample = nn.Sequential(
                nn.Upsample(scale_factor=stride, mode="nearest"),
                wn_conv1d(in_channels, out_channels, kernel_size=2 * stride, stride=1, bias=False, padding="same"),
            )
        else:
            upsample = wn_conv_transpose1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2))
        self.layers = nn.Sequential(
            _get_activation(act, channels=in_channels),
            upsample,
            ResidualUnit(out_channels, out_channels, 1, use_snake=use_snake),
            ResidualUnit(out_channels, out_channels, 3, use_snake=use_snake),
            ResidualUnit(out_channels, out_channels, 9, use_snake=use_snake),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckEncoder(nn.Module):
    def __init__(self, in_channels: int = 2, channels: int = 128, latent_dim: int = 32,
                 c_mults: list[int] = [1, 2, 4, 8], strides: list[int] = [2, 4, 8, 8],
                 use_snake: bool = False, **_kwargs):
        super().__init__()
        c_mults = [1] + list(c_mults)
        layers: list[nn.Module] = [wn_conv1d(in_channels, c_mults[0] * channels, kernel_size=7, padding=3)]
        for i in range(len(c_mults) - 1):
            layers.append(EncoderBlock(c_mults[i] * channels, c_mults[i + 1] * channels, strides[i], use_snake=use_snake))
        act = "snake" if use_snake else "elu"
        layers.extend([
            _get_activation(act, channels=c_mults[-1] * channels),
            wn_conv1d(c_mults[-1] * channels, latent_dim, kernel_size=3, padding=1),
        ])
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckDecoder(nn.Module):
    def __init__(self, out_channels: int = 2, channels: int = 128, latent_dim: int = 32,
                 c_mults: list[int] = [1, 2, 4, 8], strides: list[int] = [2, 4, 8, 8],
                 use_snake: bool = False, use_nearest_upsample: bool = False,
                 final_tanh: bool = True, **_kwargs):
        super().__init__()
        c_mults = [1] + list(c_mults)
        layers: list[nn.Module] = [wn_conv1d(latent_dim, c_mults[-1] * channels, kernel_size=7, padding=3)]
        for i in range(len(c_mults) - 1, 0, -1):
            layers.append(DecoderBlock(c_mults[i] * channels, c_mults[i - 1] * channels, strides[i - 1],
                                       use_snake=use_snake, use_nearest_upsample=use_nearest_upsample))
        act = "snake" if use_snake else "elu"
        layers.extend([
            _get_activation(act, channels=c_mults[0] * channels),
            wn_conv1d(c_mults[0] * channels, out_channels, kernel_size=7, padding=3, bias=False),
            nn.Tanh() if final_tanh else nn.Identity(),
        ])
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Magi2AudioVAE(nn.Module):
    def __init__(self, channels: int = 128, latent_dim: int = 64, encoder_latent_dim: int = 128,
                 c_mults: list[int] = [1, 2, 4, 8, 16], strides: list[int] = [2, 4, 4, 8, 8],
                 use_snake: bool = True, final_tanh: bool = False,
                 downsampling_ratio: int = 2048, sample_rate: int = 44100,
                 io_channels: int = 2, soft_clip: bool = False):
        super().__init__()
        self.downsampling_ratio = downsampling_ratio
        self.sample_rate = sample_rate
        self.latent_dim = latent_dim
        self.io_channels = io_channels
        self.in_channels = io_channels
        self.out_channels = io_channels
        self.soft_clip = soft_clip
        self.bottleneck = VAEBottleneck()
        self.encoder = OobleckEncoder(in_channels=io_channels, channels=channels, latent_dim=encoder_latent_dim,
                                      c_mults=c_mults, strides=strides, use_snake=use_snake)
        self.decoder = OobleckDecoder(out_channels=io_channels, channels=channels, latent_dim=latent_dim,
                                      c_mults=c_mults, strides=strides, use_snake=use_snake, final_tanh=final_tanh)

    def encode(self, audio: torch.Tensor, skip_bottleneck: bool = False, return_info: bool = False, **kwargs) -> torch.Tensor:
        info: dict[str, Any] = {}
        latents = self.encoder(audio)
        info["pre_bottleneck_latents"] = latents
        if self.bottleneck is not None and not skip_bottleneck:
            latents, bottleneck_info = self.bottleneck.encode(latents, return_info=True, **kwargs)
            info.update(bottleneck_info)
        if return_info:
            return latents, info
        return latents

    def decode(self, latents: torch.Tensor, skip_bottleneck: bool = False, **kwargs) -> torch.Tensor:
        if self.bottleneck is not None and not skip_bottleneck:
            latents = self.bottleneck.decode(latents)
        decoded = self.decoder(latents, **kwargs)
        if self.soft_clip:
            decoded = torch.tanh(decoded)
        return decoded