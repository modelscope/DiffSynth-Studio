import torch
import torch.nn as nn

from .wan_video_vae import Decoder3d_38, CausalConv3d, unpatchify, count_conv3d


class ViduS3LightVAE(nn.Module):
    def __init__(self, z_dim=48, dec_dim=64, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                 temperal_upsample=[True, True, False]):
        super().__init__()
        self.z_dim = z_dim
        self.temperal_upsample = temperal_upsample
        self.decoder = Decoder3d_38(dec_dim, z_dim, dim_mult, num_res_blocks, [], temperal_upsample, 0.0)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        mean = [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
            -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
            -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
            -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
            0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667
        ]
        std = [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744
        ]
        self.mean = torch.tensor(mean)
        self.std = torch.tensor(std)
        self.scale = [self.mean, 1.0 / self.std]
        self._stream_first_frame = True
        self.clear_cache()

    def clear_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num

    def _denormalize(self, z):
        # mean/std cast to compute dtype before reciprocal; autocast would promote 1.0/x to fp32
        with torch.autocast(device_type=z.device.type, enabled=False):
            mean = self.mean.to(dtype=z.dtype, device=z.device)
            inv_std = 1.0 / self.std.to(dtype=z.dtype, device=z.device)
        return z / inv_std.view(1, self.z_dim, 1, 1, 1) + mean.view(1, self.z_dim, 1, 1, 1)

    def decode(self, z):
        self.clear_cache()
        z = self._denormalize(z)
        x = self.conv2(z)
        out = None
        for i in range(x.shape[2]):
            self._conv_idx = [0]
            out_i, self._feat_map, self._conv_idx = self.decoder(
                x[:, :, i:i + 1], feat_cache=self._feat_map, feat_idx=self._conv_idx,
                first_chunk=(i == 0))
            out = out_i if out is None else torch.cat([out, out_i], 2)
        out = unpatchify(out, patch_size=2)
        self.clear_cache()
        return out

    def decode_streaming_chunk(self, z_chunk, repeat_first_frame=False):
        z_chunk = self._denormalize(z_chunk)
        x = self.conv2(z_chunk)
        chunk_outs = []
        for i in range(x.shape[2]):
            self._conv_idx = [0]
            first = self._stream_first_frame and i == 0
            out_i, self._feat_map, self._conv_idx = self.decoder(
                x[:, :, i:i + 1], feat_cache=self._feat_map, feat_idx=self._conv_idx,
                first_chunk=first)
            if first:
                self._stream_first_frame = False
                if repeat_first_frame:
                    t_factor = 2 ** sum(1 for u in self.temperal_upsample if u)
                    out_i = out_i.repeat(1, 1, t_factor, 1, 1)
            chunk_outs.append(out_i)
        return unpatchify(torch.cat(chunk_outs, dim=2), patch_size=2)

    def decode_streaming_finish(self):
        self.clear_cache()
        self._stream_first_frame = True
