from dataclasses import dataclass

import torch
from torch import nn

from ..base import BackendConfig, QuantBackend, register_quant_backend
from ..config import register_quant_method
from ....models.vidu_s3_kernels import int8_linear, w4a8_linear


class ViduInt8Linear(nn.Linear):
    """Groupwise W8A8: INT8 weights + FP32 [N,K/G] scales, dynamic G64 activation quant."""

    def __init__(self, in_features, out_features, *, group_size=64, bias=False, dtype=None):
        if in_features % group_size:
            raise ValueError("INT8 in_features must divide into whole groups")
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        del self.weight
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device="meta"))
        self.register_buffer("weight_scale", torch.empty(out_features, in_features // group_size, dtype=torch.float32, device="meta"))
        self.group_size = group_size
        self._weight_scale_master = None

    def load_state_dict(self, state_dict, strict=True, assign=False):
        out = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._weight_scale_master = self.weight_scale.detach().clone()
        return out

    def _apply(self, fn, recurse=True):
        if self._weight_scale_master is None and self.weight_scale.dtype == torch.float32:
            self._weight_scale_master = self.weight_scale.detach().clone()
        super()._apply(fn, recurse)
        # Module.to downcasts fp32 scales; restore from master (int8 weight unaffected)
        if self._weight_scale_master is not None:
            self._buffers["weight_scale"] = self._weight_scale_master.to(device=self.weight.device)
        return self

    def forward(self, x):
        out = int8_linear(x, self.weight, self.weight_scale)
        return out if self.bias is None else out + self.bias


class ViduW4A8Linear(nn.Linear):
    """Sign-magnitude W4 (K128 planar nibbles) + G16 uint8 scales + channel scale + inv_smooth, rowwise A8."""

    def __init__(self, in_features, out_features, *, bias=False, dtype=None):
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        del self.weight
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(out_features, padded // 2, dtype=torch.uint8, device="meta"))
        self.register_buffer("group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8, device="meta"))
        self.register_buffer("channel_scale", torch.empty(out_features, dtype=torch.float32, device="meta"))
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32, device="meta"))
        self._fp32_masters = None
        self.tp_axis = None

    def load_state_dict(self, state_dict, strict=True, assign=False):
        out = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._fp32_masters = (self.channel_scale.detach().clone(), self.inv_smooth.detach().clone())
        return out

    def _apply(self, fn, recurse=True):
        if self._fp32_masters is None and self.channel_scale.dtype == torch.float32:
            self._fp32_masters = (self.channel_scale.detach().clone(), self.inv_smooth.detach().clone())
        super()._apply(fn, recurse)
        if self._fp32_masters is not None:
            dev = self.weight.device
            self._buffers["channel_scale"] = self._fp32_masters[0].to(device=dev)
            self._buffers["inv_smooth"] = self._fp32_masters[1].to(device=dev)
        return self

    def forward(self, x):
        if self.weight.dim() == 3:
            return self._forward_tp4(x)
        out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
        return out if self.bias is None else out + self.bias

    def _forward_tp4(self, x):
        # scales calibrated per TP band: reproduce TP4 math band-by-band on one GPU
        k = x.shape[-1]
        if self.tp_axis == -2:
            parts = [w4a8_linear(x, self.weight[r], self.group_scale[r], self.channel_scale[r], self.inv_smooth)
                     for r in range(4)]
            out = torch.cat(parts, dim=-1)[..., :self.out_features]
        else:
            align = 128
            band = (k + 4 * align - 1) // (4 * align) * align
            out = None
            for r in range(4):
                start, stop = min(r * band, k), min((r + 1) * band, k)
                if stop <= start:
                    continue
                partial = w4a8_linear(x[..., start:stop], self.weight[r], self.group_scale[r],
                                      self.channel_scale[r], self.inv_smooth[r])
                out = partial if out is None else out + partial
        return out if self.bias is None else out + self.bias

    def forward_prequantized(self, quantized, row_scale, *, dtype):
        from ....models.vidu_s3_kernels import w4a8_linear_prequantized
        out = w4a8_linear_prequantized(quantized, row_scale, self.weight, self.group_scale, self.channel_scale, dtype=dtype)
        return out if self.bias is None else out + self.bias


@dataclass
class ViduW8A8Config(BackendConfig):
    group_size: int = 64


@register_quant_backend("vidu")
class ViduQuantBackend(QuantBackend):
    """Vidu-S3 pre-quantized checkpoints (W8A8 INT8 / W4A8), exact target triton kernels."""

    project_url = "https://github.com/shengshu-ai/Vidu-S3"

    def capabilities(self):
        return {
            "is_serializable": True,
            "is_differentiable": False,
            "is_compileable": False,
            "requires_calibration": False,
        }

    def quantized_linear_classes(self):
        return (ViduInt8Linear, ViduW4A8Linear)

    def create_quantized_linear_shell(self, linear, compute_dtype):
        return ViduInt8Linear(
            linear.in_features, linear.out_features,
            group_size=self.config.group_size, bias=linear.bias is not None, dtype=compute_dtype,
        )

    def dequantize_to_linear(self, module, compute_dtype, compute_device=None, model_device=None):
        weight = module.weight.float() * module.weight_scale.repeat_interleave(module.group_size, dim=1)
        weight = weight.to(compute_dtype)
        linear = nn.Linear(module.in_features, module.out_features, bias=module.bias is not None, device="meta")
        linear.weight = nn.Parameter(weight, requires_grad=False)
        if module.bias is not None:
            linear.bias = nn.Parameter(module.bias.data.to(compute_dtype), requires_grad=False)
        return linear if model_device is None else linear.to(device=model_device)


def _w8a8_config(kwargs):
    return ViduW8A8Config.from_kwargs(kwargs)


register_quant_method("vidu_w8a8_int8", "vidu", _w8a8_config, label="W8A8, int8, groupwise, prequantized")


@dataclass
class ViduW4A8Config(BackendConfig):
    pass


def _w4a8_config(kwargs):
    return ViduW4A8Config.from_kwargs(kwargs)


register_quant_method("vidu_w4a8", "vidu", _w4a8_config, label="W4A8, sign-magnitude 4bit, calibrated, prequantized")