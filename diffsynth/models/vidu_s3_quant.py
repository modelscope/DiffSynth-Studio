"""Vidu-S3 quantization: packed Linear classes + backend registration (self-contained)."""

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from ..core.quant.base import BackendConfig, QuantBackend, register_quant_backend
from ..core.quant.config import register_quant_method
from ..core.vram.dtype_guard import DtypeGuardMixin
from .vidu_s3_kernels import int8_linear, w4a8_linear, w4a8_linear_prequantized, grouped_w4a8_linear


class ViduInt8Linear(DtypeGuardMixin, nn.Linear):
    """Groupwise W8A8: INT8 weights + FP32 [N,K/G] scales, dynamic G64 activation quant."""

    # Packed tensors whose dtype must survive `to(dtype)` / `half()` / etc.
    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "weight_scale")

    def __init__(self, in_features, out_features, *, group_size=64, bias=False, dtype=None):
        if in_features % group_size:
            raise ValueError("INT8 in_features must divide into whole groups")
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        del self.weight
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device="meta"))
        self.register_buffer("weight_scale", torch.empty(out_features, in_features // group_size, dtype=torch.float32, device="meta"))
        self.group_size = group_size

    def forward(self, x):
        out = int8_linear(x, self.weight, self.weight_scale)
        return out if self.bias is None else out + self.bias


class ViduW4A8Linear(DtypeGuardMixin, nn.Linear):
    """Sign-magnitude W4 (K128 planar nibbles) + G16 uint8 scales + channel scale + inv_smooth, rowwise A8."""

    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "group_scale", "channel_scale", "inv_smooth")

    def __init__(self, in_features, out_features, *, bias=False, dtype=None):
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        del self.weight
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(out_features, padded // 2, dtype=torch.uint8, device="meta"))
        self.register_buffer("group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8, device="meta"))
        self.register_buffer("channel_scale", torch.empty(out_features, dtype=torch.float32, device="meta"))
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32, device="meta"))

    def forward(self, x):
        out = w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth)
        return out if self.bias is None else out + self.bias

    def forward_prequantized(self, quantized, row_scale, *, dtype):
        out = w4a8_linear_prequantized(quantized, row_scale, self.weight, self.group_scale, self.channel_scale, dtype=dtype)
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(DtypeGuardMixin, nn.Linear):
    """Complete expert matrices with a leading expert axis in the final state dict.

    nn.Linear subclass so the quant framework can match/replace it; forward is
    overridden to the grouped routing signature.
    """

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=False)
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        del self.weight
        self.num_experts = num_experts
        padded = (in_features + 127) // 128 * 128
        self.register_buffer("weight", torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8, device="meta"))
        self.register_buffer("group_scale", torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8, device="meta"))
        self.register_buffer("channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32, device="meta"))
        self.register_buffer("inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32, device="meta"))

    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "group_scale", "channel_scale", "inv_smooth")

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input channels, got {x.shape[-1]}")
        return grouped_w4a8_linear(x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth,
                                  routing, gather=gather)


@dataclass
class ViduW8A8Config(BackendConfig):
    group_size: int = 64
    scheme: str = field(init=False, default="int8")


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
        return (ViduInt8Linear, ViduW4A8Linear, GroupedW4A8Linear)

    def create_quantized_linear_shell(self, linear, compute_dtype):
        # Grouped expert Linears (bf16 or w4a8) carry num_experts; duck-typed to keep
        # this module independent of the model files.
        if getattr(linear, "num_experts", None) is not None:
            return GroupedW4A8Linear(linear.num_experts, linear.in_features, linear.out_features)
        if getattr(self.config, "scheme", "int8") == "w4a8":
            return ViduW4A8Linear(linear.in_features, linear.out_features, bias=linear.bias is not None, dtype=compute_dtype)
        return ViduInt8Linear(
            linear.in_features, linear.out_features,
            group_size=self.config.group_size, bias=linear.bias is not None, dtype=compute_dtype,
        )

    def dequantize_to_linear(self, module, compute_dtype, compute_device=None, model_device=None):
        if isinstance(module, ViduW4A8Linear):
            codes = _unpack_w4_codes(module.weight)
            magnitude = (codes & 7).float() * module.group_scale.float().repeat_interleave(16, dim=-1)
            weight = torch.where((codes & 8) != 0, -magnitude, magnitude) * module.channel_scale.float().unsqueeze(-1)
            weight = weight[..., :module.in_features].to(compute_dtype)
        else:
            weight = module.weight.float() * module.weight_scale.repeat_interleave(module.group_size, dim=1)
            weight = weight.to(compute_dtype)
        linear = nn.Linear(module.in_features, module.out_features, bias=module.bias is not None, device="meta")
        linear.weight = nn.Parameter(weight, requires_grad=False)
        if module.bias is not None:
            linear.bias = nn.Parameter(module.bias.data.to(compute_dtype), requires_grad=False)
        return linear if model_device is None else linear.to(device=model_device)


def _unpack_w4_codes(packed):
    """Expand K128 planar nibbles [..., K/2] uint8 to sign-magnitude codes [..., K] uint8."""
    shape = packed.shape
    kp = shape[-1] * 2
    blocks = packed.reshape(-1, kp // 128, 64)
    out = torch.empty(blocks.shape[0], kp, dtype=torch.uint8, device=packed.device)
    view = out.reshape(blocks.shape[0], kp // 128, 2, 64)
    view[:, :, 0] = blocks & 15
    view[:, :, 1] = (blocks >> 4) & 15
    return out.reshape(*shape[:-1], kp)


def _w8a8_config(kwargs):
    return ViduW8A8Config.from_kwargs(kwargs)


register_quant_method("vidu_w8a8_int8", "vidu", _w8a8_config, label="W8A8, int8, groupwise, prequantized")


@dataclass
class ViduW4A8Config(BackendConfig):
    scheme: str = field(init=False, default="w4a8")


def _w4a8_config(kwargs):
    return ViduW4A8Config.from_kwargs(kwargs)


register_quant_method("vidu_w4a8", "vidu", _w4a8_config, label="W4A8, sign-magnitude 4bit, calibrated, prequantized")
