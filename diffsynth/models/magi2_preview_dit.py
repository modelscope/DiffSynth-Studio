from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from functools import partial, wraps
from typing import Callable, List, Literal, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from ..core.attention import attention_forward
from ..core.attention.flex_attention import FLEX_ATTN_AVAILABLE
from ..core.distributed.ep import HeadShardedMoEMixin, expert_parallel_recipe, iter_head_chunks
from ..core.distributed.sp_hooks import SequenceParallelScope
from ..core.distributed.sp_state import current_sequence_parallel_state
from ..core.distributed.context import parallel_context
from ..core.gradient import gradient_checkpoint_forward

try:
    from flash_attn_interface import flash_attn_3_cuda as _fa3_cuda
    from magi_attn_extensions.fa3_interface_with_sink import FA3VarlenFuncWithSink as _FA3VarlenSink
    FA3_SINK_AVAILABLE = True
except Exception:
    _fa3_cuda = None
    _FA3VarlenSink = None
    FA3_SINK_AVAILABLE = False

from . import magi2_triton_kernels as _tk
from . import magi2_flash_mh_moe as _fmoe


def _use_orig(x: torch.Tensor) -> bool:
    return x.is_cuda and not torch.is_grad_enabled()


class MLPActivationType(Enum):
    SWIGLU7 = "swiglu7"


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    TIME = 3


def swiglu7(x, alpha: float = 1.702, limit: float = 7.0, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    x_glu, x_linear = x[..., ::2], x[..., 1::2]
    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return (out_glu * (x_linear + 1)).to(out_dtype)


def create_activation_func(activation_type: MLPActivationType) -> Callable:
    if activation_type is MLPActivationType.SWIGLU7:
        return swiglu7
    raise ValueError(f"Unknown activation type: {activation_type}")


def _maybe_gather(input: torch.Tensor, gather_ids: Optional[torch.Tensor]) -> torch.Tensor:
    if gather_ids is None:
        return input
    gather_ids = gather_ids.to(input.device)
    if gather_ids.dim() == 1:
        return input.index_select(0, gather_ids)
    return torch.gather(input, 0, gather_ids)


def _m_splits_from(cu_seqlens: Optional[torch.Tensor], m_splits: Optional[list[int] | torch.Tensor]) -> list[int]:
    if isinstance(m_splits, torch.Tensor):
        return [int(v) for v in m_splits.detach().cpu().tolist()]
    if m_splits is not None:
        return [int(v) for v in m_splits]
    if cu_seqlens is None:
        raise ValueError("m_splits or cu_seqlens is required for grouped linear")
    return [int(v) for v in torch.diff(cu_seqlens).detach().cpu().tolist()]


def _torch_grouped_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    m_splits: list[int],
    gather_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ordered_input = _maybe_gather(input, gather_ids)
    chunks = list(torch.split(ordered_input, m_splits, dim=0))
    outputs = [F.linear(chunk, weight[i], None if bias is None else bias[i]) for i, chunk in enumerate(chunks)]
    return torch.cat(outputs, dim=0) if outputs else ordered_input.new_empty((0, weight.size(1)))


class GroupedLinearBase(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 1,
        num_patterns: int = 1,
        bias: bool = False,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.num_patterns = num_patterns
        self.weight = nn.Parameter(torch.empty(num_experts * out_features, in_features, device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts * out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        input: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        m_splits: Optional[list[int]] = None,
        gather_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        weight = self.weight.view(self.num_experts, self.out_features, self.in_features)
        bias = self.bias.view(self.num_experts, self.out_features) if self.bias is not None else None
        if self.num_experts == 1:
            return F.linear(input, weight[0], None if bias is None else bias[0])
        m_splits = _m_splits_from(cu_seqlens, m_splits)
        return _torch_grouped_linear(input, weight, bias, m_splits, gather_ids)


class MultiModalityRMSNorm(nn.Module):
    __constants__ = ["dim", "eps", "num_modality"]
    dim: int
    eps: float
    num_modality: int

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        device: torch.device | None = None,
        num_modality: int = 1,
        num_patterns: int = 1,
        out_dtype: torch.dtype | None = None,
        backend: Literal["torch", "triton"] = "torch",
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.num_patterns = num_patterns
        self.out_dtype = out_dtype
        self.backend = "torch"

        self.compute_dtype = torch.float32
        self.weight_bias = 1.0
        self.weight = torch.nn.Parameter(torch.zeros(num_patterns * dim * num_modality, device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor, modality_dispatcher: Optional[ModalityDispatcher] = None) -> torch.Tensor:
        target_dtype = self.out_dtype
        if self.num_modality > 1:
            assert modality_dispatcher is not None, "modality_dispatcher is required for multi-modality RMSNorm"
            return self.forward_multi_experts(x, modality_dispatcher, target_dtype)
        else:
            return self.forward_single_expert(x, target_dtype)

    def forward_multi_experts(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher, target_dtype: torch.dtype | None = None) -> torch.Tensor:
        if _use_orig(x):
            out_dtype = target_dtype if target_dtype is not None else x.dtype
            return _tk._grouped_multi_head_rms_norm_triton(
                x=x, weight=self.weight, num_groups=self.num_modality, num_heads=self.num_patterns,
                head_dim=self.dim, cu_group_sizes=modality_dispatcher.cu_group_sizes.to(device=x.device, dtype=torch.int32),
                eps=self.eps, weight_bias=self.weight_bias, out_dtype=out_dtype)
        return self._forward_multi_experts_torch_impl(x, modality_dispatcher, target_dtype)

    def _forward_multi_experts_torch_impl(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher, target_dtype: torch.dtype | None) -> torch.Tensor:
        t, original_dtype = x.float(), x.dtype
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)
        weight_chunked = self.weight.chunk(self.num_modality, dim=-1)
        t_list = modality_dispatcher.dispatch(t)
        for i in range(self.num_modality):
            t_list[i] = t_list[i] * (weight_chunked[i].view(self.num_patterns, self.dim) + 1)
        t = modality_dispatcher.undispatch(*t_list)
        out_dtype = target_dtype if target_dtype is not None else original_dtype
        return t.to(out_dtype)

    def forward_single_expert(self, x: torch.Tensor, target_dtype: torch.dtype | None = None) -> torch.Tensor:
        if _use_orig(x) and self.num_patterns > 1:
            out_dtype = target_dtype if target_dtype is not None else x.dtype
            return _tk._multi_head_rms_norm_triton(
                x=x, weight=self.weight, num_heads=self.num_patterns, head_dim=self.dim,
                eps=self.eps, weight_bias=self.weight_bias, out_dtype=out_dtype)
        return self._forward_single_expert_torch_impl(x, target_dtype)

    @torch.compile(dynamic=True, fullgraph=False)
    def _forward_single_expert_torch_impl(self, x: torch.Tensor, target_dtype: torch.dtype | None = None) -> torch.Tensor:
        t, original_dtype = x.float(), x.dtype
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)
        out_dtype = target_dtype if target_dtype is not None else original_dtype
        return (t * (self.weight.view(self.num_patterns, self.dim) + 1)).to(out_dtype)


class CustomGroupedLinear(GroupedLinearBase):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int,
        num_patterns: int,
        num_layers_for_initialization: int,
        bias: bool = False,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            num_experts=num_experts,
            num_patterns=num_patterns,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        input: torch.Tensor,
        modality_dispatcher: Optional[Union[ModalityDispatcher, list[int]]] = None,
        gather_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(modality_dispatcher, ModalityDispatcher):
            m_splits = modality_dispatcher.group_size_cpu
            cu_seqlens = modality_dispatcher.cu_group_sizes
        elif isinstance(modality_dispatcher, torch.Tensor):
            m_splits = modality_dispatcher.tolist()
            cu_seqlens = None
        elif isinstance(modality_dispatcher, list):
            m_splits = modality_dispatcher
            cu_seqlens = None
        else:
            m_splits = None
            cu_seqlens = None
        return super().forward(input=input, cu_seqlens=cu_seqlens, m_splits=m_splits, gather_ids=gather_ids)


def create_linear(
    in_features: int,
    out_features: int,
    num_layers: int = 1,
    num_experts: int = 1,
    num_patterns: int = 1,
    bias: bool = True,
    device=None,
    dtype: torch.dtype | None = None,
) -> CustomGroupedLinear:
    return CustomGroupedLinear(
        in_features=in_features,
        out_features=out_features,
        num_experts=num_experts,
        num_patterns=num_patterns,
        num_layers_for_initialization=num_layers,
        bias=bias,
        device=device,
        dtype=dtype,
    )


def freq_bands(
    num_bands: int,
    temperature: float = 10000.0,
    step: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    exp = torch.arange(0, num_bands, step, dtype=torch.int64, device=device).to(torch.float32) / num_bands
    bands = 1.0 / (temperature**exp)
    return bands


class ElementWiseFourierEmbed(nn.Module):
    def __init__(
        self,
        dim: int,
        max_res: int = 224,
        temperature: float = 10000.0,
        in_pixels: bool = True,
        linear_bands: bool = False,
        learnable: bool = False,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.dim = dim
        self.in_pixels = in_pixels
        self.learnable = learnable
        self.temperature = temperature
        self.max_res = max_res
        self.linear_bands = linear_bands
        self.device = device
        self.dtype = dtype
        bands = self.get_default_bands()
        if self.learnable:
            self.bands = nn.Parameter(bands)
        else:
            self.register_buffer("bands", bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords_xyz = coords[:, :3]
        sizes = coords[:, 3:6]
        refs = coords[:, 6:9]

        scales = (refs - 1) / (sizes - 1)

        scales[(refs == 1) & (sizes == 1)] = 1
        assert not scales.isnan().any(), "scales has nan"
        assert not scales.isinf().any(), "scales has inf"

        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        coords_xyz = coords_xyz - centers

        # Recompute fp32 bands per forward (MiniMaxH3Rope style): the stored buffer
        # may be meta/bf16/CPU under VRAM offload, but rope angles must stay exact.
        bands = (self.bands if self.learnable else self.get_default_bands()).to(device=coords.device, dtype=torch.float32)
        proj = coords_xyz.unsqueeze(-1) * scales.unsqueeze(-1) * bands

        sin_proj = proj.sin()
        cos_proj = proj.cos()

        return torch.cat((sin_proj, cos_proj), dim=1).flatten(1)

    def reset_parameters(self):
        bands = self.get_default_bands()
        self.bands.copy_(bands)

    def get_default_bands(self):
        if self.in_pixels:
            raise NotImplementedError("in_pixels are not implemented yet")
        else:
            bands = freq_bands(self.dim // 8, temperature=self.temperature, step=1, device=self.device).to(self.dtype)
        return bands


def rotate_half(x, interleaved=False):
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    else:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return rearrange(torch.stack((-x2, x1), dim=-1), "... d two -> ... (d two)", two=2)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
    """
    x: (batch_size, seqlen, nheads, headdim)
    cos, sin: (seqlen, rotary_dim / 2) or (batch_size, seqlen, rotary_dim / 2)
    """
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    cos = repeat(cos, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)")
    sin = repeat(sin, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)")
    return torch.cat([x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim], interleaved) * sin, x[..., ro_dim:]], dim=-1)


def seqlens2cu_seqlens(seqlens: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.pad(torch.cumsum(seqlens, dim=0), (1, 0))


class ModalityDispatcher:
    num_modalities: int

    permuted_modality_mapping: torch.Tensor
    modality_mapping: torch.Tensor
    permute_mapping: torch.Tensor
    inv_permute_mapping: torch.Tensor

    group_size: torch.Tensor
    cu_group_sizes: torch.Tensor
    expert_ranges: torch.Tensor

    @torch._dynamo.disable
    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int):
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities

        self.permute_mapping = torch.argsort(modality_mapping)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        self.permuted_modality_mapping = modality_mapping.index_select(0, self.permute_mapping)
        self.group_size = torch.bincount(self.permuted_modality_mapping, minlength=num_modalities).to(torch.int32)
        group_size_cpu = [int(x) for x in self.group_size.to("cpu").tolist()]

        self._size_carrier = torch.empty(group_size_cpu, device="meta")
        if not torch.compiler.is_compiling():
            for i in range(num_modalities):
                torch._dynamo.decorators.mark_unbacked(self._size_carrier, i)

        self.cu_group_sizes = seqlens2cu_seqlens(self.group_size)
        end_indices = torch.cumsum(self.group_size, dim=0)
        start_indices = torch.cat([torch.zeros(1, dtype=end_indices.dtype, device=end_indices.device), end_indices[:-1]], dim=0)
        self.expert_ranges = torch.stack([start_indices, end_indices], dim=1).to(torch.int32).cpu()

    @property
    def group_size_cpu(self) -> list[int]:
        return [self._size_carrier.shape[i] for i in range(self.num_modalities)]

    def dispatch(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(x, self.group_size_cpu, dim=0))

    def undispatch(self, *processed_groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(processed_groups, dim=0)

    def _permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.permute_mapping)

    def _inv_permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.inv_permute_mapping)


MHCTensorTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _sigmoid_affine(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    sigmoid_scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if _use_orig(x):
        return _tk._triton_sigmoid_affine_forward(x, alpha, bias, matmul_scale, sigmoid_scale, out_dtype)
    return (sigmoid_scale * torch.sigmoid(alpha * matmul_scale * x + bias.unsqueeze(0))).to(out_dtype)


def _sinkhorn_knopp(h: torch.Tensor, num_iters: int, eps: float) -> torch.Tensor:
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


def _sinkhorn_knopp_affine(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    num_sk_iters: int,
    sk_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if _use_orig(x):
        return _tk._triton_sinkhorn_knopp_affine_forward(x, alpha, bias, matmul_scale, num_sk_iters, sk_eps, out_dtype)
    h = alpha * matmul_scale * x.to(torch.float32) + bias.unsqueeze(0).to(torch.float32)
    return _sinkhorn_knopp(h, num_sk_iters, sk_eps).to(out_dtype)


def _apply_hpre(h_pre: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if _use_orig(x):
        return _tk._triton_apply_hpre_forward(h_pre, x)
    return torch.einsum("tn,tnc->tc", h_pre, x)


def _hyper_connect(
    res: torch.Tensor,
    out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    if _use_orig(res):
        return _tk._triton_hyper_connect_forward(res, out, h_post, h_res)
    out_mstream = torch.einsum("tn,tc->tnc", h_post, out)
    mixed_res = torch.einsum("tij,tjc->tic", h_res, res)
    return mixed_res + out_mstream


class MHCHandler:
    def __init__(
        self,
        n_stream: int,
        hidden_size: int,
        num_sk_iters: int = 20,
        sk_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
        backend: str | None = None,
    ) -> None:
        self.n = n_stream
        self.hidden_size = hidden_size
        self.num_sk_iters = num_sk_iters
        self.sk_eps = sk_eps
        self.dtype = dtype
        self.backend = "torch"
        self.matmul_scale = 1.0 / math.sqrt(float(n_stream * hidden_size))

    def flatten_mstream(self, x: torch.Tensor) -> torch.Tensor:
        self._check_mstream_shape(x)
        return x.view(x.size(0), -1)

    def apply_norm_and_compute_h_(
        self,
        x: torch.Tensor,
        norm_fn: Callable[[torch.Tensor], torch.Tensor],
        phi_fused: torch.Tensor,
    ) -> MHCTensorTuple:
        self._check_flatten_mstream_shape(x)
        h_fused = torch.matmul(norm_fn(x).to(self.dtype), phi_fused.to(self.dtype))
        h_pre, h_post, h_res = torch.split(h_fused, [self.n, self.n, self.n * self.n], dim=-1)
        return h_pre, h_post, h_res.view(-1, self.n, self.n)

    def compute_and_apply_hpre(
        self,
        x: torch.Tensor,
        abh_pre: MHCTensorTuple,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        self._check_mstream_shape(x)
        alpha, bias, h_pre_ = abh_pre
        dtype = out_dtype or x.dtype
        h_pre = _sigmoid_affine(h_pre_, alpha, bias, self.matmul_scale, sigmoid_scale=1.0, out_dtype=dtype)
        return _apply_hpre(h_pre, x)

    def compute_hpost_and_hres(
        self,
        abh_post: MHCTensorTuple,
        abh_res: MHCTensorTuple,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha_post, bias_post, h_post_ = abh_post
        alpha_res, bias_res, h_res_ = abh_res
        dtype = out_dtype or h_post_.dtype
        h_post = _sigmoid_affine(h_post_, alpha_post, bias_post, self.matmul_scale, sigmoid_scale=2.0, out_dtype=dtype)
        h_res = _sinkhorn_knopp_affine(h_res_, alpha_res, bias_res, self.matmul_scale, self.num_sk_iters, self.sk_eps, dtype)
        return h_post, h_res

    def apply_hpost_and_hres(
        self,
        res: torch.Tensor,
        out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        self._check_mstream_shape(res)
        self._check_sstream_shape(out)
        return _hyper_connect(res, out, h_post, h_res)

    def _check_sstream_shape(self, x: torch.Tensor) -> None:
        if x.dim() != 2 or x.size(-1) != self.hidden_size:
            raise ValueError(f"Expected single-stream shape (T, {self.hidden_size}), got {tuple(x.shape)}")

    def _check_mstream_shape(self, x: torch.Tensor) -> None:
        if x.dim() != 3 or x.size(1) != self.n or x.size(-1) != self.hidden_size:
            raise ValueError(f"Expected multi-stream shape (T, {self.n}, {self.hidden_size}), got {tuple(x.shape)}")

    def _check_flatten_mstream_shape(self, x: torch.Tensor) -> None:
        expected = self.n * self.hidden_size
        if x.dim() != 2 or x.size(-1) != expected:
            raise ValueError(f"Expected flattened multi-stream shape (T, {expected}), got {tuple(x.shape)}")


@dataclass
class VarlenHandler:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


def _varlen_cu_seqlens(varlen_handler, seqlen: int, device) -> torch.Tensor:
    if varlen_handler is None:
        return torch.tensor([0, seqlen], dtype=torch.int32, device=device)
    if isinstance(varlen_handler, torch.Tensor):
        return varlen_handler
    return varlen_handler.cu_seqlens_q


def _attention_with_sink_flex(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    sinks: Optional[torch.Tensor],
    softcap: float,
) -> torch.Tensor:
    # One extra K/V token (k=0, v=0) per segment whose score is forced to the
    # per-head sink value: softmax denominator gains exp(sink_h) while the
    # numerator is unchanged, i.e. out * sigmoid(lse - sink).
    seqlen, num_heads, head_dim = q.shape
    bounds = cu_seqlens.tolist()
    outs = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        length = stop - start
        if length == 0:
            continue
        q_seg = q[start:stop].unsqueeze(0)
        k_seg = k[start:stop]
        v_seg = v[start:stop]
        if sinks is not None:
            sink_k = torch.zeros(1, num_heads, head_dim, dtype=k.dtype, device=k.device)
            sink_v = torch.zeros(1, num_heads, head_dim, dtype=v.dtype, device=v.device)
            k_seg = torch.cat([k_seg, sink_k], dim=0)
            v_seg = torch.cat([v_seg, sink_v], dim=0)
        k_seg = k_seg.unsqueeze(0)
        v_seg = v_seg.unsqueeze(0)

        if sinks is not None:
            sink_scores = sinks[0]

            def score_mod(score, b, h, q_idx, kv_idx):
                if softcap > 0:
                    score = softcap * torch.tanh(score / softcap)
                return torch.where(kv_idx == length, sink_scores[h].to(score.dtype), score)
        else:
            score_mod = None
            if softcap > 0:
                def score_mod(score, b, h, q_idx, kv_idx):
                    return softcap * torch.tanh(score / softcap)

        out_seg = attention_forward(
            q_seg, k_seg, v_seg,
            q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d",
            out_pattern="b s n d",
            use_flex=True, score_mod=score_mod,
        )
        outs.append(out_seg.squeeze(0))
    return torch.cat(outs, dim=0)


def _attention_with_sink_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    sinks: Optional[torch.Tensor],
    softcap: float,
    q_chunk: int = 256,
) -> torch.Tensor:
    seqlen, num_heads, head_dim = q.shape
    scale = head_dim**-0.5
    bounds = cu_seqlens.tolist()
    out = torch.empty(seqlen, num_heads, head_dim, dtype=q.dtype, device=q.device)
    for start, stop in zip(bounds[:-1], bounds[1:]):
        length = stop - start
        if length == 0:
            continue
        qf = q[start:stop].float().permute(1, 0, 2)
        kf = k[start:stop].float().permute(1, 0, 2)
        vf = v[start:stop].float().permute(1, 0, 2)
        sink_col = sinks[0].float().view(num_heads, 1, 1) if sinks is not None else None
        for c0 in range(0, length, q_chunk):
            c1 = min(c0 + q_chunk, length)
            scores = torch.matmul(qf[:, c0:c1], kf.transpose(-1, -2)) * scale
            if softcap > 0:
                scores = softcap * torch.tanh(scores / softcap)
            if sink_col is not None:
                scores = torch.cat([scores, sink_col.expand(num_heads, c1 - c0, 1)], dim=-1)
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs[..., :length], vf)
            out[start + c0 : start + c1] = o.permute(1, 0, 2).to(q.dtype)
    return out


def _attention_with_sink_fa3(q, k, v, cu_seqlens, sinks, softcap):
    max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    softmax_scale = q.shape[-1] ** -0.5
    cu = cu_seqlens.contiguous()
    out, softmax_lse, *_ = _fa3_cuda.fwd(
        q, k, v, None, None, None, None,
        cu, cu, None, None, None, max_seqlen, max_seqlen,
        None, None, None, None, None, None, None, None, None,
        softmax_scale, False, -1, -1, 0, softcap, True, None, 1, None, 0,
    )
    if sinks is not None:
        out, _ = _FA3VarlenSink.correct_out_lse_with_sink(out=out, lse=softmax_lse, sink=sinks.float(), sink_layout="sh")
    return out


def flash_attn_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen_handler,
    attn_softcap: float,
    attn_sinks: Optional[torch.Tensor],
) -> torch.Tensor:
    q, k, v = q.squeeze(0).bfloat16(), k.squeeze(0).bfloat16(), v.squeeze(0).bfloat16()
    if attn_sinks is not None and attn_sinks.numel() == 0:
        attn_sinks = None
    cu_seqlens = _varlen_cu_seqlens(varlen_handler, q.shape[0], q.device)
    # Portable by default: FA3 is an opt-in exact mode for bit-exact regression.
    mode = os.environ.get("MAGI2_SINK_ATTENTION", "auto").strip().lower()
    if mode == "fa3" or (mode == "auto" and FA3_SINK_AVAILABLE):
        if not FA3_SINK_AVAILABLE:
            raise RuntimeError("MAGI2_SINK_ATTENTION=fa3 requires flash_attn_interface and magi_attn_extensions")
        return _attention_with_sink_fa3(q, k, v, cu_seqlens, attn_sinks, attn_softcap)
    if mode in ("auto", "flex") and FLEX_ATTN_AVAILABLE and (mode == "flex" or _flex_sink_probe()):
        return _attention_with_sink_flex(q, k, v, cu_seqlens, attn_sinks, attn_softcap)
    if mode == "flex":
        raise RuntimeError("MAGI2_SINK_ATTENTION=flex requires a working flex_attention")
    return _attention_with_sink_torch(q, k, v, cu_seqlens, attn_sinks, attn_softcap)


_flex_sink_probe_result = None


def _flex_sink_probe() -> bool:
    """One-shot compile probe so `auto` degrades to the torch path on platforms
    where flex_attention cannot compile (e.g. some non-NVIDIA accelerators)."""
    global _flex_sink_probe_result
    if _flex_sink_probe_result is None:
        try:
            dev = torch.device("cuda")
            q = torch.randn(8, 4, 64, device=dev, dtype=torch.bfloat16)
            cu = torch.tensor([0, 4, 8], device=dev, dtype=torch.int32)
            _attention_with_sink_flex(q, q, q, cu, torch.zeros(1, 4, device=dev), -1.0)
            _flex_sink_probe_result = True
        except Exception:
            _flex_sink_probe_result = False
    return _flex_sink_probe_result


@dataclass
class AttentionConfig:
    hidden_size: int
    num_heads_q: int
    num_heads_kv: int
    head_dim: int
    params_dtype: torch.dtype
    num_modality: int
    num_layers: int
    attn_softcap: float = -1.0
    sink_token_num: int = 1


class Attention(nn.Module):
    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, eps=1e-6, num_modality=config.num_modality)
        self.head_dim = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim

        self.gating_total_size = self.num_heads_q

        out_dim = self.q_size + self.kv_size * 2
        self.linear_g = create_linear(
            config.hidden_size,
            self.gating_total_size,
            num_experts=config.num_modality,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )

        self.linear_qkv = create_linear(
            config.hidden_size,
            out_dim,
            num_experts=config.num_modality,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )
        self.linear_proj = create_linear(
            self.q_size,
            config.hidden_size,
            bias=False,
            num_experts=config.num_modality,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )

        self.sinks = nn.Parameter(torch.empty(max(1, config.sink_token_num), config.num_heads_q, dtype=torch.float32))
        self.q_norm = MultiModalityRMSNorm(config.head_dim, num_modality=config.num_modality, out_dtype=torch.float32)
        self.k_norm = MultiModalityRMSNorm(config.head_dim, num_modality=config.num_modality, out_dtype=torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        g = self.linear_g(x, modality_dispatcher=modality_dispatcher)
        qkv = self.linear_qkv(x, modality_dispatcher=modality_dispatcher)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)

        q = q.view(hidden_states.size(0), self.num_heads_q, self.head_dim).clone()
        k = k.view(hidden_states.size(0), self.num_heads_kv, self.head_dim).clone()
        v = v.view(hidden_states.size(0), self.num_heads_kv, self.head_dim)
        g = g.view(hidden_states.size(0), self.num_heads_q, 1).clone()

        q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher=modality_dispatcher)

        q = modality_dispatcher._inv_permute(q).unsqueeze(0)
        k = modality_dispatcher._inv_permute(k).unsqueeze(0)
        v = modality_dispatcher._inv_permute(v).unsqueeze(0)

        sin_emb, cos_emb = rope.tensor_split(2, -1)
        q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
        k = apply_rotary_emb_torch(k, cos_emb, sin_emb)
        out = self._sink_attention(q, k, v, varlen_handler)
        out = modality_dispatcher._permute(out)
        out = out * torch.sigmoid(g)
        out = out.reshape(-1, self.q_size).to(torch.bfloat16)
        return self.linear_proj(out, modality_dispatcher=modality_dispatcher)

    def _sink_attention(self, q, k, v, varlen_handler):
        state = current_sequence_parallel_state()
        if state is None or not state.attention_parallel:
            return flash_attn_with_sink(q, k, v, varlen_handler, self.config.attn_softcap, self.sinks)
        rank = parallel_context.get_sequence_rank()
        sp_size = parallel_context.get_sequence_world_size()
        h_local = self.sinks.shape[1] // sp_size
        sinks_local = self.sinks[:, rank * h_local:(rank + 1) * h_local]

        def local_attn(q, k, v, *patterns, **kw):
            return flash_attn_with_sink(
                q, k, v, varlen_handler, self.config.attn_softcap, sinks_local,
            ).unsqueeze(0)

        return state.backend.forward(
            q, k, v, local_attention=local_attn,
            q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
            cu_seqlens=getattr(varlen_handler, "cu_seqlens_q", None),
        ).squeeze(0)


@dataclass
class MLPConfig:
    hidden_size: int
    intermediate_size: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    num_modality: int = 1
    num_layers: int = 1
    gated_act: bool = False


class MLP(nn.Module):
    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=config.num_modality)
        intermediate_size_up = config.intermediate_size * 2 if config.gated_act else config.intermediate_size
        self.up_gate_proj = create_linear(
            config.hidden_size,
            intermediate_size_up,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=config.num_modality,
        )
        self.down_proj = create_linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=config.num_modality,
        )
        self.activation_func = create_activation_func(config.activation_type)

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        x = self.pre_norm(x, modality_dispatcher=modality_dispatcher)
        x = self.up_gate_proj(x, modality_dispatcher=modality_dispatcher)
        x = self.activation_func(x)
        x = self.down_proj(x, modality_dispatcher=modality_dispatcher)
        return x


def compute_topk_probs_and_indices(
    router_logits: torch.Tensor,
    top_k: int,
    score_func: Literal["softmax", "sigmoid"] = "softmax",
    expert_bias: torch.Tensor | None = None,
    num_virtual_group: int = 1,
    topk_virtual_group: int = 0,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, S, E = router_logits.shape
    K = top_k

    match score_func:
        case "softmax":
            router_scores = F.softmax(router_logits, dim=-1)
        case "sigmoid":
            router_scores = F.sigmoid(router_logits)
        case _:
            raise ValueError(f"Unknown score_func: {score_func}")

    # expert_bias only affects top-k selection, not the gathered probabilities
    topk_scores = router_scores
    if expert_bias is not None:
        bias = expert_bias.view(H, 1, E)
        topk_scores = topk_scores + bias

    if num_virtual_group > 1:
        assert topk_virtual_group > 0 and topk_virtual_group <= num_virtual_group
        assert E % num_virtual_group == 0
        experts_per_group = E // num_virtual_group
        group_scores = topk_scores.view(H, S, num_virtual_group, experts_per_group).topk(min(2, experts_per_group), dim=-1)[0].sum(dim=-1)
        _, group_idx = torch.topk(group_scores, k=topk_virtual_group, dim=-1, sorted=False)
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(-1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(H, S, num_virtual_group, experts_per_group).reshape(H, S, E)
        scores_for_choice = topk_scores.masked_fill(~score_mask.bool(), 0.0)
        _, topk_indices = torch.topk(scores_for_choice, k=K, dim=-1, sorted=False)
    else:
        _, topk_indices = torch.topk(topk_scores, K, dim=-1)

    topk_probs = router_scores.gather(-1, topk_indices)
    if route_norm:
        topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)

    return topk_probs, topk_indices


def flash_mh_moe_global_sort(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H, S, K = topk_indices.shape
    E = num_experts
    device = topk_indices.device

    head_offset = torch.arange(H, device=device).view(H, 1, 1) * E
    global_indices = topk_indices + head_offset

    flat_indices = global_indices.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_token_ids = torch.arange(S, device=device).view(1, S, 1).expand(H, S, K).reshape(-1)
    sorted_order = flat_indices.argsort(stable=True)
    gather_ids = flat_token_ids[sorted_order].to(torch.int32)
    probs_sorted = flat_probs[sorted_order].float()
    expert_counts = torch.zeros(H * E, device=device, dtype=torch.long)
    expert_counts.scatter_add_(0, flat_indices[sorted_order], torch.ones_like(sorted_order, dtype=torch.long))
    expert_offsets = torch.zeros(H * E + 1, device=device, dtype=torch.long)
    expert_offsets[1:] = expert_counts.cumsum(0)

    return gather_ids, probs_sorted, expert_offsets


def mh_moe_fwd_torch(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
) -> torch.Tensor:
    """gather -> gate/up GEMM -> SwiGLU7 -> down GEMM -> scatter, fp32 accumulation."""
    T = gather_ids.size(0)
    if T == 0:
        return torch.zeros_like(x)

    S, H, D = x.shape
    num_flatten_experts = W_gate.size(0)
    E = num_flatten_experts // H
    offsets = expert_offsets.tolist()
    gather_long = gather_ids.long()

    y_sorted = torch.empty(T, D, device=x.device, dtype=x.dtype)
    for expert_id in range(num_flatten_experts):
        start, stop = offsets[expert_id], offsets[expert_id + 1]
        if stop == start:
            continue
        head_id = expert_id // E
        xe = x[gather_long[start:stop], head_id].float()
        gate = torch.matmul(xe, W_gate[expert_id].float())
        up = torch.matmul(xe, W_up[expert_id].float())
        gate = gate.clamp(max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        hidden = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).to(x.dtype)
        ye = torch.matmul(hidden.float(), W_down[expert_id].float())
        y_sorted[start:stop] = (ye * probs[start:stop, None]).to(x.dtype)

    expert_seqlens = expert_offsets.diff()
    head_id_values = torch.arange(num_flatten_experts, device=x.device) // E
    head_ids = torch.repeat_interleave(head_id_values, expert_seqlens)
    scatter_idx = gather_long * H + head_ids.long()

    y = torch.zeros_like(x).view(S * H, D)
    scatter_idx = scatter_idx.unsqueeze(-1).expand_as(y_sorted)
    y.scatter_add_(0, scatter_idx, y_sorted)
    return y.view_as(x)


@dataclass
class CoreMultiHeadMoEConfig:
    hidden_size: int
    num_heads: int
    num_experts: int
    top_k: int
    expert_intermediate_size: int
    num_layers: int
    params_dtype: torch.dtype
    score_func: str = "sigmoid"
    route_norm: bool = True
    route_scale: float = 1.0
    recompute_once_in_bwd: bool = True
    max_flatten_experts: int = 0


@expert_parallel_recipe({
    "gate": 0, "W_gate": 0, "W_up": 0, "W_down": 0,
    "router.expert_bias": 0, "router.expert_bias_ema": 0,
})
class CoreMultiHeadMoE(HeadShardedMoEMixin, nn.Module):
    def __init__(self, config: CoreMultiHeadMoEConfig) -> None:
        super().__init__()
        if config.hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.config = config
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.topk = config.top_k
        self.d_head = config.hidden_size // config.num_heads
        self.d_expert = config.expert_intermediate_size
        self.flatten_num_experts = self.num_heads * self.num_experts

        self.gate = nn.Parameter(torch.empty(self.flatten_num_experts, self.d_head, dtype=torch.float32))
        self.W_gate = nn.Parameter(torch.empty(self.flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype))
        self.W_up = nn.Parameter(torch.empty(self.flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype))
        self.W_down = nn.Parameter(torch.empty(self.flatten_num_experts, self.d_expert, self.d_head, dtype=config.params_dtype))
        self.router = nn.Module()
        # Parameters (not buffers) so VRAM wrappers track them like any other weight;
        # they are EMA statistics, never trained by gradient.
        self.router.expert_bias = nn.Parameter(torch.zeros(self.flatten_num_experts, dtype=torch.float32), requires_grad=False)
        self.router.expert_bias_ema = nn.Parameter(torch.zeros(self.flatten_num_experts, dtype=torch.float32), requires_grad=False)

    def _route(self, x_heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_heads = x_heads.size(1)
        gate = self.gate.view(num_heads, self.num_experts, self.d_head).float()
        router_logits = torch.einsum("shd,hed->hse", x_heads.float(), gate)
        expert_bias = self.router.expert_bias.view(num_heads, self.num_experts)
        _topk_fn = _fmoe.compute_topk_probs_and_indices if _use_orig(x_heads) else compute_topk_probs_and_indices
        topk_probs, topk_indices = _topk_fn(
            router_logits=router_logits,
            top_k=self.topk,
            score_func=self.config.score_func,
            expert_bias=expert_bias,
            route_norm=self.config.route_norm,
        )
        topk_probs = topk_probs * self.config.route_scale
        return topk_probs, topk_indices

    def _flash_forward(
        self,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        limit = getattr(self.config, "max_flatten_experts", 0)
        num_heads = x_heads.size(1)
        if limit and num_heads * self.num_experts > limit:
            outs = []
            for hs, he in iter_head_chunks(num_heads, self.num_experts, limit):
                sl = slice(hs * self.num_experts, he * self.num_experts)
                outs.append(self._flash_forward_single(
                    x_heads[:, hs:he].contiguous(),
                    topk_probs[hs:he].contiguous(),
                    topk_indices[hs:he].contiguous(),
                    self.W_gate[sl], self.W_up[sl], self.W_down[sl],
                ))
            return torch.cat(outs, dim=1)
        return self._flash_forward_single(
            x_heads, topk_probs, topk_indices, self.W_gate, self.W_up, self.W_down,
        )

    def _flash_forward_single(
        self,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
        W_gate: torch.Tensor,
        W_up: torch.Tensor,
        W_down: torch.Tensor,
    ) -> torch.Tensor:
        if _use_orig(x_heads):
            gather_ids, probs, expert_offsets = _fmoe.flash_mh_moe_global_sort(topk_probs=topk_probs, topk_indices=topk_indices, num_experts=self.num_experts)
            return _fmoe.flash_mh_moe_fwd(
                x=x_heads, gather_ids=gather_ids, probs=probs, expert_offsets=expert_offsets,
                W_gate=W_gate, W_up=W_up, W_down=W_down,
            )
        gather_ids, probs, expert_offsets = flash_mh_moe_global_sort(topk_probs=topk_probs, topk_indices=topk_indices, num_experts=self.num_experts)
        return mh_moe_fwd_torch(
            x=x_heads,
            gather_ids=gather_ids,
            probs=probs,
            expert_offsets=expert_offsets,
            W_gate=W_gate,
            W_up=W_up,
            W_down=W_down,
        )

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        x_heads = x.view(-1, self.num_heads, self.d_head)
        if self.ep_state is not None:
            x_heads = self.ep_dispatch(x_heads)
        topk_probs, topk_indices = self._route(x_heads)
        out = self._flash_forward(x_heads, topk_probs, topk_indices)
        if self.ep_state is not None:
            out = self.ep_combine(out)
        return out.reshape(-1, self.num_heads * self.d_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Orig applies expert_bias_ema -> expert_bias once at load finalize
        # (magi2_checkpointing._apply_router_bias_ema); every load path must match,
        # including disk-offload onloads that bypass the DiT-level override.
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if any(k == "router.expert_bias_ema" or k.endswith(".router.expert_bias_ema") for k in state_dict):
            self.router.expert_bias.copy_(self.router.expert_bias_ema)
        return result


@dataclass
class MoEConfig:
    num_experts: int = 256
    top_k: int = 6
    score_func: str = "sigmoid"
    route_norm: bool = True
    route_scale: float = 4.9
    moe_layers: List[int] = field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 1280
    shared_expert_intermediate_size: int = 1280
    modality_specific_expert_intermediate_size: int = 1280
    num_heads: int = 12
    split_merge_intermediate_size: Optional[int] = None


@dataclass
class MultiHeadMoELayerConfig:
    hidden_size: int
    num_modality: int
    num_layers: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    shared_expert_intermediate_sizes: int
    modality_specific_expert_intermediate_sizes: int
    shared_expert_params_dtype: torch.dtype
    split_merge_intermediate_size: Optional[int]
    moe_config: MoEConfig


class MultiHeadMoELayer(nn.Module):
    def __init__(self, config: MultiHeadMoELayerConfig) -> None:
        super().__init__()
        self.config = config
        moe_hidden_size = config.split_merge_intermediate_size or config.hidden_size
        self.moe_mlp = CoreMultiHeadMoE(
            CoreMultiHeadMoEConfig(
                hidden_size=moe_hidden_size,
                num_heads=config.moe_config.num_heads,
                num_experts=config.moe_config.num_experts,
                top_k=config.moe_config.top_k,
                expert_intermediate_size=config.moe_config.expert_intermediate_size,
                num_layers=config.num_layers,
                params_dtype=config.params_dtype,
                score_func=config.moe_config.score_func,
                route_norm=config.moe_config.route_norm,
                route_scale=config.moe_config.route_scale,
            )
        )
        self.is_swiglu = config.activation_type in [MLPActivationType.SWIGLU7]
        self.activation_func = create_activation_func(config.activation_type)
        self.shared_expert_fc1, self.shared_expert_fc2 = self._create_shared_expert_pair(config, config.shared_expert_intermediate_sizes, num_modality=1)
        self.modality_specific_shared_expert_fc1, self.modality_specific_shared_expert_fc2 = self._create_shared_expert_pair(
            config, config.modality_specific_expert_intermediate_sizes, num_modality=config.num_modality,
        )
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=config.num_modality)
        mid = config.split_merge_intermediate_size or config.hidden_size
        self.split_linear = create_linear(
            config.hidden_size,
            mid,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            bias=False,
        )
        self.merge_linear = create_linear(
            mid,
            config.hidden_size,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            bias=False,
        )

    @staticmethod
    def _create_shared_expert_pair(config: MultiHeadMoELayerConfig, intermediate_size: int, num_modality: int = 1) -> tuple[nn.Module, nn.Module]:
        factor = 2 if config.activation_type in [MLPActivationType.SWIGLU7] else 1
        fc1 = create_linear(
            config.hidden_size,
            intermediate_size * factor,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            num_experts=num_modality,
            bias=False,
        )
        fc2 = create_linear(
            intermediate_size,
            config.hidden_size,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            num_experts=num_modality,
            bias=False,
        )
        return fc1, fc2

    def _shared_expert_forward(self, norm_output: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        x1 = self.shared_expert_fc1(norm_output)
        x2 = self.modality_specific_shared_expert_fc1(norm_output, modality_dispatcher=modality_dispatcher)
        x = torch.concat([x1, x2], dim=-1)
        x = self.activation_func(x)
        x1, x2 = x.split([self.config.shared_expert_intermediate_sizes, self.config.modality_specific_expert_intermediate_sizes], dim=-1)
        x1 = self.shared_expert_fc2(x1)
        x2 = self.modality_specific_shared_expert_fc2(x2.contiguous(), modality_dispatcher=modality_dispatcher)
        return x1 + x2

    def forward(self, hidden_states: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        norm_output = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        moe_input = self.split_linear(norm_output)
        moe_out = self.moe_mlp(moe_input)
        moe_out = self.merge_linear(moe_out)
        return moe_out + self._shared_expert_forward(norm_output, modality_dispatcher)


@dataclass
class AdapterConfig:
    hidden_size: int
    num_attention_heads: int
    text_in_channels: int
    video_in_channels: int
    audio_in_channels: int
    virtual_width_factor: int = 1


class PreAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.hidden_size * config.virtual_width_factor
        self.video_embedder = nn.Linear(config.video_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.rope = ElementWiseFourierEmbed(config.hidden_size // config.num_attention_heads, in_pixels=False, learnable=False)

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        video_idx: torch.Tensor,
        audio_idx: torch.Tensor,
        text_idx: torch.Tensor,
        time_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rope = self.rope(coords_mapping)
        output_x = torch.zeros(x.shape[0], self.adapter_dim, device=x.device, dtype=torch.float32)
        if text_idx.numel() > 0:
            output_x.index_copy_(
                0,
                text_idx,
                self.text_embedder(
                    x.index_select(0, text_idx)[:, : self.config.text_in_channels]
                ).to(torch.float32),
            )
        if audio_idx.numel() > 0:
            output_x.index_copy_(
                0,
                audio_idx,
                self.audio_embedder(
                    x.index_select(0, audio_idx)[:, : self.config.audio_in_channels]
                ).to(torch.float32),
            )
        if video_idx.numel() > 0:
            output_x.index_copy_(
                0,
                video_idx,
                self.video_embedder(
                    x.index_select(0, video_idx)[:, : self.config.video_in_channels]
                ).to(torch.float32),
            )
        return output_x, rope


class PostAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.hidden_size * config.virtual_width_factor
        self.final_norm_video = MultiModalityRMSNorm(self.adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(self.adapter_dim)
        self.final_linear_video = nn.Linear(self.adapter_dim, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(self.adapter_dim, config.audio_in_channels, bias=False, dtype=torch.float32)
        self.final_out_dim = max(config.video_in_channels, config.audio_in_channels)

    def forward(self, x: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor) -> torch.Tensor:
        x_out = torch.zeros(x.shape[0], self.final_out_dim, device=x.device, dtype=torch.float32)
        if video_idx.numel() > 0:
            x_video = self.final_norm_video(x.index_select(0, video_idx))
            x_video = self.final_linear_video(x_video).to(torch.float32)
            x_out[:, : self.config.video_in_channels].index_copy_(0, video_idx, x_video)
        if audio_idx.numel() > 0:
            x_audio = self.final_norm_audio(x.index_select(0, audio_idx))
            x_audio = self.final_linear_audio(x_audio).to(torch.float32)
            x_out[:, : self.config.audio_in_channels].index_copy_(0, audio_idx, x_audio)
        return x_out


@dataclass
class MHCConfig:
    enable: bool = True
    num_stream: int = 4
    alpha_init: float = 0.01


@dataclass
class AttentionSinksConfig:
    enable: bool = True
    sink_token_num: int = 1


@dataclass
class ModelConfig:
    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_query_groups: int = 24
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    params_dtype: torch.dtype = torch.bfloat16
    intermediate_factor: int = 4
    mm_layers: List[int] = field(default_factory=lambda: [0, 1, 38, 39])
    layer_activation_types: dict = field(default_factory=dict)
    activation_type: str = "swiglu7"
    attn_softcap: float = -1.0
    attn_sinks: AttentionSinksConfig = field(default_factory=AttentionSinksConfig)
    mhc_config: MHCConfig = field(default_factory=MHCConfig)
    moe_config: MoEConfig = field(default_factory=MoEConfig)
    num_heads_q: int = 0
    num_heads_kv: int = 0

    def __post_init__(self):
        self.num_heads_q = self.hidden_size // self.head_dim
        self.num_heads_kv = self.num_query_groups


class TransformerLayer(nn.Module):
    def __init__(self, model_config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = 3 if layer_idx in model_config.mm_layers else 1
        self.config_mhc = model_config.mhc_config
        self.attention = Attention(
            AttentionConfig(
                hidden_size=model_config.hidden_size,
                num_heads_q=model_config.num_heads_q,
                num_heads_kv=model_config.num_heads_kv,
                head_dim=model_config.head_dim,
                params_dtype=model_config.params_dtype,
                num_modality=num_modality,
                num_layers=model_config.num_layers,
                attn_softcap=model_config.attn_softcap,
                sink_token_num=model_config.attn_sinks.sink_token_num,
            )
        )
        activation_type = MLPActivationType(model_config.layer_activation_types.get(layer_idx, model_config.activation_type))
        gated_act = activation_type in [MLPActivationType.SWIGLU7]
        if layer_idx in model_config.moe_config.moe_layers:
            moe_cfg = model_config.moe_config
            self.mlp = MultiHeadMoELayer(
                MultiHeadMoELayerConfig(
                    hidden_size=model_config.hidden_size,
                    num_modality=3,
                    num_layers=model_config.num_layers,
                    activation_type=activation_type,
                    params_dtype=model_config.params_dtype,
                    shared_expert_intermediate_sizes=moe_cfg.shared_expert_intermediate_size,
                    modality_specific_expert_intermediate_sizes=moe_cfg.modality_specific_expert_intermediate_size,
                    shared_expert_params_dtype=torch.bfloat16,
                    split_merge_intermediate_size=moe_cfg.split_merge_intermediate_size,
                    moe_config=moe_cfg,
                )
            )
        else:
            intermediate_size = (
                int(model_config.hidden_size * model_config.intermediate_factor * 2 / 3)
                // 128
                * 128
                if gated_act
                else int(model_config.hidden_size * model_config.intermediate_factor)
            )
            self.mlp = MLP(
                MLPConfig(
                    hidden_size=model_config.hidden_size,
                    intermediate_size=intermediate_size,
                    activation_type=activation_type,
                    params_dtype=model_config.params_dtype,
                    num_modality=num_modality,
                    num_layers=model_config.num_layers,
                    gated_act=gated_act,
                )
            )
        self._init_mhc(model_config, num_modality)

    def _init_mhc(self, model_config: ModelConfig, num_modality: int) -> None:
        n = self.config_mhc.num_stream
        c = model_config.hidden_size
        dtype = torch.float32
        self.mhc_alpha_pre_attn = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_post_attn = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_res_attn = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_pre_mlp = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_post_mlp = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_res_mlp = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_bias_pre_attn = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_post_attn = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_pre_mlp = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_post_mlp = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_res_attn = nn.Parameter(torch.empty(n, n, dtype=dtype))
        self.mhc_bias_res_mlp = nn.Parameter(torch.empty(n, n, dtype=dtype))
        self.mhc_phi_fused_attn = nn.Parameter(torch.empty(n * c, n + n + (n * n), dtype=dtype))
        self.mhc_phi_fused_mlp = nn.Parameter(torch.empty(n * c, n + n + (n * n), dtype=dtype))
        self.mhc_norm = MultiModalityRMSNorm(c * n, num_modality=num_modality, out_dtype=dtype)
        self.mhc_handler = MHCHandler(n_stream=n, hidden_size=c, num_sk_iters=20, sk_eps=1e-12, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        n = self.config_mhc.num_stream
        s = hidden_states.reshape(hidden_states.shape[0], n, -1)
        assert s.is_contiguous()
        h_post_attn_, h_res_attn_, attn_in = self._forward_mhc_pre_attn(s, modality_dispatcher)
        attn_out = self.attention(attn_in, rope, varlen_handler, modality_dispatcher)
        s_, h_post_mlp_, h_res_mlp_, mlp_in = self._forward_mhc_attn_to_mlp(s, attn_out, h_post_attn_, h_res_attn_, modality_dispatcher)
        mlp_out = self.mlp(mlp_in, modality_dispatcher)
        s = self._forward_mhc_post_mlp(s_, mlp_out, h_post_mlp_, h_res_mlp_)
        return s.reshape(s.shape[0], -1)

    def _forward_mhc_pre_attn(self, s: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_flat = self.mhc_handler.flatten_mstream(s)
        h_pre_attn_, h_post_attn_, h_res_attn_ = self.mhc_handler.apply_norm_and_compute_h_(
            x=s_flat,
            norm_fn=partial(self.mhc_norm, modality_dispatcher=modality_dispatcher),
            phi_fused=self.mhc_phi_fused_attn,
        )
        attn_in = self.mhc_handler.compute_and_apply_hpre(
            x=s,
            abh_pre=(self.mhc_alpha_pre_attn, self.mhc_bias_pre_attn, h_pre_attn_),
            out_dtype=s.dtype,
        )
        return h_post_attn_, h_res_attn_, attn_in

    def _forward_mhc_attn_to_mlp(
        self,
        s: torch.Tensor,
        attn_out: torch.Tensor,
        h_post_attn_: torch.Tensor,
        h_res_attn_: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_post_attn, h_res_attn = self.mhc_handler.compute_hpost_and_hres(
            abh_post=(self.mhc_alpha_post_attn, self.mhc_bias_post_attn, h_post_attn_),
            abh_res=(self.mhc_alpha_res_attn, self.mhc_bias_res_attn, h_res_attn_),
            out_dtype=s.dtype,
        )

        s_ = self.mhc_handler.apply_hpost_and_hres(res=s, out=attn_out, h_post=h_post_attn, h_res=h_res_attn)
        s_flat = self.mhc_handler.flatten_mstream(s_)
        h_pre_mlp_, h_post_mlp_, h_res_mlp_ = self.mhc_handler.apply_norm_and_compute_h_(
            x=s_flat,
            norm_fn=partial(self.mhc_norm, modality_dispatcher=modality_dispatcher),
            phi_fused=self.mhc_phi_fused_mlp,
        )
        mlp_in = self.mhc_handler.compute_and_apply_hpre(
            x=s_,
            abh_pre=(self.mhc_alpha_pre_mlp, self.mhc_bias_pre_mlp, h_pre_mlp_),
            out_dtype=s.dtype,
        )
        return s_, h_post_mlp_, h_res_mlp_, mlp_in

    def _forward_mhc_post_mlp(
        self,
        s_: torch.Tensor,
        mlp_out: torch.Tensor,
        h_post_mlp_: torch.Tensor,
        h_res_mlp_: torch.Tensor,
    ) -> torch.Tensor:
        h_post_mlp, h_res_mlp = self.mhc_handler.compute_hpost_and_hres(
            abh_post=(self.mhc_alpha_post_mlp, self.mhc_bias_post_mlp, h_post_mlp_),
            abh_res=(self.mhc_alpha_res_mlp, self.mhc_bias_res_mlp, h_res_mlp_),
            out_dtype=s_.dtype,
        )
        return self.mhc_handler.apply_hpost_and_hres(res=s_, out=mlp_out, h_post=h_post_mlp, h_res=h_res_mlp)


class TransformerBlock(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(model_config, i) for i in range(model_config.num_layers)])

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> torch.Tensor:
        x = x.to(torch.bfloat16)
        x = modality_dispatcher._permute(x)
        for layer in self.layers:
            x = gradient_checkpoint_forward(
                layer,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                hidden_states=x,
                rope=rope,
                varlen_handler=varlen_handler,
                modality_dispatcher=modality_dispatcher,
            )
        x = modality_dispatcher._inv_permute(x)
        return x


def _initialize_magi2_skip_load_weights(module: nn.Module) -> None:
    with torch.no_grad():
        for name, submodule in module.named_modules():
            if isinstance(submodule, CustomGroupedLinear):
                if name.endswith(".split_linear"):
                    submodule.weight.fill_(1e-3)
                else:
                    submodule.weight.zero_()
                if submodule.bias is not None:
                    submodule.bias.zero_()
            elif isinstance(submodule, MultiModalityRMSNorm):
                submodule.weight.zero_()
            elif isinstance(submodule, Attention):
                submodule.sinks.zero_()
            elif isinstance(submodule, CoreMultiHeadMoE):
                nn.init.normal_(submodule.gate, mean=0.0, std=0.02)
                submodule.W_gate.zero_()
                submodule.W_up.zero_()
                submodule.W_down.zero_()
                submodule.router.expert_bias.zero_()
                submodule.router.expert_bias_ema.zero_()
            elif isinstance(submodule, TransformerLayer):
                for param_name, parameter in submodule.named_parameters(recurse=False):
                    if param_name.startswith(("mhc_bias_", "mhc_phi_fused_")):
                        parameter.zero_()


def _validate_inference_model_config(model_config: ModelConfig) -> None:
    if not model_config.mhc_config.enable:
        raise ValueError("MAGI-2 inference expects mhc_config.enable=true.")
    if not model_config.attn_sinks.enable:
        raise ValueError("MAGI-2 inference expects sh-layout attention sinks.")


class Magi2PreviewDiT(nn.Module):
    _repeated_blocks = ["TransformerLayer"]

    def __init__(
        self,
        num_layers: int = 40,
        hidden_size: int = 3072,
        head_dim: int = 128,
        num_query_groups: int = 24,
        video_in_channels: int = 48,
        audio_in_channels: int = 64,
        text_in_channels: int = 5120,
        params_dtype: torch.dtype = torch.bfloat16,
        intermediate_factor: int = 4,
        mm_layers: List[int] = (0, 1, 38, 39),
        activation_type: str = "swiglu7",
        attn_softcap: float = -1.0,
        sink_token_num: int = 1,
        num_stream: int = 4,
        alpha_init: float = 0.01,
        num_experts: int = 256,
        top_k: int = 6,
        score_func: str = "sigmoid",
        route_norm: bool = True,
        route_scale: float = 4.9,
        moe_layers: List[int] = tuple(range(2, 38)),
        expert_intermediate_size: int = 1280,
        shared_expert_intermediate_size: int = 1280,
        modality_specific_expert_intermediate_size: int = 1280,
        moe_num_heads: int = 12,
        split_merge_intermediate_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        model_config = ModelConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_query_groups=num_query_groups,
            video_in_channels=video_in_channels,
            audio_in_channels=audio_in_channels,
            text_in_channels=text_in_channels,
            params_dtype=params_dtype,
            intermediate_factor=intermediate_factor,
            mm_layers=list(mm_layers),
            activation_type=activation_type,
            attn_softcap=attn_softcap,
            attn_sinks=AttentionSinksConfig(enable=True, sink_token_num=sink_token_num),
            mhc_config=MHCConfig(enable=True, num_stream=num_stream, alpha_init=alpha_init),
            moe_config=MoEConfig(
                num_experts=num_experts,
                top_k=top_k,
                score_func=score_func,
                route_norm=route_norm,
                route_scale=route_scale,
                moe_layers=list(moe_layers),
                expert_intermediate_size=expert_intermediate_size,
                shared_expert_intermediate_size=shared_expert_intermediate_size,
                modality_specific_expert_intermediate_size=modality_specific_expert_intermediate_size,
                num_heads=moe_num_heads,
                split_merge_intermediate_size=split_merge_intermediate_size,
            ),
        )
        _validate_inference_model_config(model_config)
        self.config = model_config
        adapter_config = AdapterConfig(
            hidden_size=model_config.hidden_size,
            num_attention_heads=model_config.num_heads_q,
            text_in_channels=model_config.text_in_channels,
            video_in_channels=model_config.video_in_channels,
            audio_in_channels=model_config.audio_in_channels,
            virtual_width_factor=model_config.mhc_config.num_stream,
        )
        self.pre_adapter = PreAdapter(adapter_config)
        self.post_adapter = PostAdapter(adapter_config)
        self.block = TransformerBlock(model_config)

    def initialize_for_skip_load(self) -> None:
        _initialize_magi2_skip_load_weights(self)

    def apply_router_bias_ema(self) -> None:
        """Copy router.expert_bias_ema into router.expert_bias (inference routing bias)."""
        for module in self.modules():
            if isinstance(module, CoreMultiHeadMoE):
                module.router.expert_bias.copy_(module.router.expert_bias_ema)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.apply_router_bias_ema()
        return result

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> torch.Tensor:
        time_mask = modality_mapping == Modality.TIME
        modality_mapping = modality_mapping.clone()
        modality_mapping[time_mask] = Modality.TEXT
        modality_dispatcher = ModalityDispatcher(modality_mapping, 3)
        video_idx = (modality_mapping == Modality.VIDEO).nonzero().flatten()
        audio_idx = (modality_mapping == Modality.AUDIO).nonzero().flatten()
        text_idx = (modality_mapping == Modality.TEXT).nonzero().flatten()
        time_idx = time_mask.nonzero().flatten()

        x, rope = self.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx, time_idx)
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            x[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(x.dtype)

        x = self.block(
            x,
            rope,
            varlen_handler=varlen_handler,
            modality_dispatcher=modality_dispatcher,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        x_out = self.post_adapter(x, video_idx, audio_idx)
        return x_out


def _install_magi2_preview_sp(model, parallel_config):
    """Model-forward SP scope: shard token-aligned inputs, rebuild the modality
    dispatcher locally inside forward, gather the output."""
    if parallel_config is None or not parallel_config.sequence_enabled or parallel_context.get_sequence_group() is None:
        return
    orig_forward = model.forward

    @wraps(orig_forward)
    def forward(x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence=None,
                use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        scope = SequenceParallelScope(parallel_config.sequence.backend)
        if not scope.open({"x": x.shape[0]}):
            return orig_forward(x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence,
                                use_gradient_checkpointing, use_gradient_checkpointing_offload)
        try:
            x = scope.shard("x", x, 0)
            coords_mapping = scope.shard("x", coords_mapping, 0)
            modality_mapping = scope.shard("x", modality_mapping, 0)
            if time_token_sequence is not None:
                time_token_sequence = scope.shard("x", time_token_sequence, 0)
            out = orig_forward(x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence,
                               use_gradient_checkpointing, use_gradient_checkpointing_offload)
            return scope.gather("x", out, 0)
        finally:
            scope.close()

    model.forward = forward


Magi2PreviewDiT._install_sequence_parallel = staticmethod(_install_magi2_preview_sp)