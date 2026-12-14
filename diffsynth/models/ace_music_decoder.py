"""ACE Music audio decoder: 128-channel latent to 48 kHz stereo through the spectral head."""

import torch
import torch.nn.functional as F
from torch import nn


class BundleConv2d(nn.Conv2d):
    """The bundle stores the folded convolution as ``[out, kH, kW, in]``, pointwise as ``[out, in]``."""

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        weight = state_dict[prefix + "weight"]
        store = weight.reshape(self.weight.shape) if weight.ndim == 2 else weight.permute(0, 3, 1, 2)
        state_dict[prefix + "weight"] = store.contiguous()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class BundleConvTranspose2d(nn.ConvTranspose2d):
    """The bundle stores the folded transposed convolution as ``[in, kH, kW, out]``."""

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict[prefix + "weight"] = state_dict[prefix + "weight"].permute(3, 0, 1, 2).contiguous()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class BundleConv1d(nn.Conv1d):
    """The bundle stores the pointwise convolution as ``[out, in]``."""

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict[prefix + "weight"] = state_dict[prefix + "weight"].reshape(self.weight.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def istft_center_true(X, n_fft, hop_length, window, original_length):
    """Reconstruct audio from the centered complex spectrogram."""
    wav = torch.istft(
        X, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
        window=window, center=True, length=original_length + hop_length // 2, onesided=True,
    )
    return wav[:, :original_length]


class SnakeBeta(nn.Module):
    """SnakeBeta activation with the released ``alpha`` / ``inverse_beta`` factors."""

    def __init__(self, num_features, view_shape):
        super().__init__()
        self.view_shape = view_shape
        self.register_buffer("alpha", torch.ones(num_features))
        self.register_buffer("inverse_beta", torch.ones(num_features))

    def forward(self, x):
        y = x * self.alpha.view(self.view_shape)
        torch.sin(y, out=y)
        return y * y * self.inverse_beta.view(self.view_shape) + x


class DecoderBlock(nn.Module):
    """Non-causal residual block with a symmetric-padded trainable upsampling."""

    def __init__(self, in_channels, out_channels, stride=(1, 1), num_freq_bins=None):
        super().__init__()
        self.act = SnakeBeta(num_freq_bins, (1, 1, 1, -1))
        self.conv1 = BundleConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        kernel = tuple(max(3, 2 * value) for value in stride)
        padding = tuple((k - s) // 2 for k, s in zip(kernel, stride))
        self.transposed_conv = BundleConvTranspose2d(out_channels, out_channels, kernel, stride, padding)
        self.stride = stride
        shortcut = stride != (1, 1) or in_channels != out_channels
        self.projection = BundleConv2d(in_channels, out_channels, kernel_size=1) if shortcut else None

    def forward(self, x):
        shortcut = x if self.projection is None else self.projection(x)
        if self.stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")
        x = self.transposed_conv(self.act(self.conv1(self.act(x))))
        # Guard against the off-by-one size drift of the transposed convolution.
        if x.shape[2] != shortcut.shape[2] or x.shape[3] != shortcut.shape[3]:
            start = ((x.shape[2] - shortcut.shape[2]) // 2, (x.shape[3] - shortcut.shape[3]) // 2)
            x = x[:, :, start[0] : start[0] + shortcut.shape[2], start[1] : start[1] + shortcut.shape[3]]
        return x + shortcut


class Bottleneck1D(nn.Module):
    """1-D residual bottleneck: two pointwise convolutions with SnakeBeta activations."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        intermediate_channels = max(in_channels, out_channels)
        self.act = SnakeBeta(in_channels, (1, -1, 1))
        self.conv1 = BundleConv1d(in_channels, intermediate_channels, kernel_size=1)
        self.act2 = SnakeBeta(intermediate_channels, (1, -1, 1))
        self.conv2 = BundleConv1d(intermediate_channels, out_channels, kernel_size=1)
        self.shortcut = None if in_channels == out_channels else BundleConv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        shortcut = x if self.shortcut is None else self.shortcut(x)
        return self.conv2(self.act2(self.conv1(self.act(x)))) + shortcut


class AceMusicFlashAudioDecoder(nn.Module):
    """Predict the left and right complex spectra from the shared audio latent."""

    def __init__(self, C0=128, n_fft=4096, hop_length=480, samples_per_latent=1920, chunk_frames=128, chunk_overlap=32):
        super().__init__()
        self.C0 = C0
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.samples_per_latent = samples_per_latent
        self.chunk = chunk_frames
        self.overlap = chunk_overlap
        self.num_freq_bins = n_fft // 2
        self.bottleneck_block = Bottleneck1D(C0, 64 * C0)
        self.pre_split_block = DecoderBlock(8 * C0, 16 * C0, num_freq_bins=self.num_freq_bins // 256)
        # The seven stages mirror the encoder: input/output channel multipliers, stride and
        # the divisor of the input frequency bins.
        stages = [
            (8, 8, (2, 2), 256),
            (8, 4, (2, 2), 128),
            (4, 4, (1, 2), 64),
            (4, 4, (1, 2), 32),
            (4, 2, (1, 4), 16),
            (2, 2, (1, 2), 4),
            (2, 1, (1, 2), 2),
        ]
        self.decoder_stream = nn.ModuleList(
            DecoderBlock(input * C0, output * C0, stride=stride, num_freq_bins=self.num_freq_bins // divisor)
            for input, output, stride, divisor in stages
        )
        self.output_conv = BundleConv2d(C0, 2, kernel_size=(7, 7), padding=3)

    def forward(self, embedding):
        z = self.bottleneck_block(embedding)  # (B, 64*C0, T)
        z = self.pre_split_block(z.reshape(z.shape[0], 8 * self.C0, 8, z.shape[2]).permute(0, 1, 3, 2))
        # The two channels are independent, so one branch runs at a time: running them
        # together would hold both at full resolution, the peak of the whole model.
        left, right = torch.chunk(z, 2, dim=1)
        return self._branch(left), self._branch(right)

    def _branch(self, z):
        for block in self.decoder_stream:
            z = block(z)
        return self.output_conv(z)

    def _decode_chunk(self, latent):
        features = latent.T.unsqueeze(0).to(self.output_conv.weight.dtype)
        window = torch.hann_window(self.n_fft, device=features.device).float()
        waveforms = []
        for channel in self(features):
            channel = channel.float()
            spectrum = torch.complex(channel[:, 0], channel[:, 1]).transpose(1, 2)
            spectrum = F.pad(spectrum, (0, 0, 0, 1))  # the head omits the Nyquist bin
            samples = istft_center_true(spectrum, self.n_fft, self.hop_length, window, len(latent) * self.samples_per_latent)
            waveforms.append(samples[0])
        return torch.stack(waveforms, dim=1)

    @torch.no_grad()
    def decode(self, latent):
        """Render ``[frames, 128]`` latents as one contiguous ``[samples, 2]`` waveform."""
        latent = torch.as_tensor(latent, device=self.output_conv.weight.device, dtype=torch.float32)
        total, samples_per_latent = len(latent), self.samples_per_latent
        last = max(0, total - self.chunk)
        pieces, position = [], 0
        for start in list(range(0, last, self.chunk - self.overlap)) + [last]:
            end = min(total, start + self.chunk)
            # A chunk publishes only the samples no other chunk owns: half an overlap of its
            # head belongs to the previous chunk, half an overlap of its tail to the next one.
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * samples_per_latent > position:
                audio = self._decode_chunk(latent[start:end])
                pieces.append(audio[position - start * samples_per_latent : (stable_end - start) * samples_per_latent])
                position = stable_end * samples_per_latent
        return torch.cat(pieces) if pieces else self.output_conv.weight.new_empty((0, 2))
