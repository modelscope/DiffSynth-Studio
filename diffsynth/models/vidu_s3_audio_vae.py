# Portions adapted from Descript Audio Codec (DAC), Copyright (c) 2023-present Descript, MIT license.

import math

import torch
import torch.nn as nn


def _snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return _snake(x, self.alpha)


def _conv(*args, **kwargs):
    # checkpoint stores weight_g/weight_v: legacy weight_norm required
    return nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation=1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            _conv(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            _conv(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim, stride):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            _conv(dim // 2, dim, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model, strides, d_latent):
        super().__init__()
        block = [_conv(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride))
        block += [Snake1d(d_model), _conv(d_model, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*block)
        self.enc_dim = d_model

    def forward(self, x):
        return self.block(x)


class DACEncoderWrapper(nn.Module):
    def __init__(self, in_channels=2, latent_dim=128, d_model=128, strides=(4, 5, 6, 8)):
        super().__init__()
        encoder_out_dim = d_model * 2 ** len(strides)
        self.encoder = Encoder(d_model=d_model, strides=list(strides), d_latent=encoder_out_dim)
        if in_channels != 1:
            # first conv exported with parametrized weight_norm
            self.encoder.block[0] = nn.utils.parametrizations.weight_norm(
                nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)
            )
        self.proj_out = nn.Conv1d(self.encoder.enc_dim, latent_dim, kernel_size=1)

    def forward(self, x):
        return self.proj_out(self.encoder(x))


class ViduS3AudioVAE(nn.Module):
    def __init__(self, in_channels=2, latent_dim=128, d_model=128, strides=(4, 5, 6, 8), out_latent_dim=64):
        super().__init__()
        self.io_channels = in_channels
        self.downsampling_ratio = math.prod(strides)
        self.encoder = DACEncoderWrapper(in_channels=in_channels, latent_dim=latent_dim, d_model=d_model, strides=list(strides))
        self.register_buffer("latents_mean", torch.tensor([-0.1961, 0.2751, 0.0189, 0.2923, -0.3236, -0.0272, -0.1296, 0.4313, -0.2886, 0.5231, 0.4465, -0.0813, 0.2086, -0.1283, -0.0211, 0.0017, -0.0566, 0.1159, 0.0091, -0.1048, -0.052, 0.0835, 0.434, 0.1743, 0.3087, 0.0541, 0.9065, -0.5884, -0.1799, -0.3186, 0.4385, 0.0213, 0.2578, 0.7204, -0.3814, -0.1017, -0.2176, 0.0614, -0.6047, 0.2908, -0.1152, 0.3646, 0.0294, -1.1741, 0.4901, 0.1737, 0.1913, -0.1915, -0.1581, 0.1682, -0.3743, 0.2634, -0.2776, 0.4319, -0.1213, -0.2772, -0.1042, -0.3167, -0.4177, 0.0998, -0.0656, -0.1122, 0.1927, 0.7442], dtype=torch.float32), persistent=False)
        self.register_buffer("latents_std", torch.tensor([3.2034, 7.4605, 3.1397, 2.3667, 2.688, 3.2924, 2.8555, 3.0628, 3.1276, 4.2131, 3.8147, 2.6604, 2.565, 3.5137, 3.5638, 2.66, 3.3266, 5.5724, 2.6346, 2.365, 2.2552, 3.9891, 3.2819, 2.2812, 4.3712, 6.7808, 3.8843, 4.1135, 2.9577, 2.4677, 3.3533, 2.9443, 3.6669, 6.6369, 17.9852, 8.1713, 3.8652, 3.0163, 5.6197, 5.4066, 2.2426, 3.4678, 3.6658, 8.3749, 3.2715, 2.925, 2.4466, 16.9879, 2.476, 2.3279, 3.3374, 4.452, 3.0116, 2.5371, 2.4958, 3.346, 2.5434, 6.2361, 2.432, 3.5987, 3.9119, 3.3373, 3.2265, 7.1812], dtype=torch.float32).sqrt(), persistent=False)

    @torch.inference_mode()
    def encode(self, audio):
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        if audio.ndim != 3:
            raise ValueError(f"audio must be [C, L] or [B, C, L], got {tuple(audio.shape)}")
        if audio.shape[1] != self.io_channels:
            raise ValueError(f"audio must have {self.io_channels} channels, got {audio.shape[1]}")
        param = next(self.encoder.parameters())
        latents = self.encoder(audio.to(device=param.device, dtype=param.dtype)).chunk(2, dim=1)[0]
        return (latents - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)
