import os
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from functools import wraps
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch import Tensor
from torch.nn import Parameter
from torch.nn.attention.flex_attention import BlockMask

from ..core.attention import attention_forward
from ..core.attention.attention import local_attention_forward
from ..core.distributed.sp_hooks import SequenceParallelScope
from ..core.distributed.sp_state import current_sequence_parallel_state
from ..core.gradient import gradient_checkpoint_forward
from .magi2_block_window import block_window_attn_fwd, build_block_window_tables, merge_window_intervals

try:
    from magi_attention.api import flex_flash_attn_func as _magi_ffa
except Exception:
    _magi_ffa = None
try:
    from flash_attn.layers.rotary import apply_rotary_emb as _fa_rotary
except Exception:
    _fa_rotary = None
try:
    from flash_attn_interface import flash_attn_func as _fa3_func
except Exception:
    _fa3_func = None
_REFINER_ORIG_KERNELS = _magi_ffa is not None and _fa_rotary is not None and _fa3_func is not None
_TRITON_WINDOW_FAILED = False


class MLPActivationType(Enum):
    SWIGLU7 = "swiglu7"


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2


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


@dataclass
class FFAHandler:
    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    attn_type_map: torch.Tensor
    softmax_scale: Optional[float] = None
    auto_range_merge: bool = False
    sparse_load: bool = False


@dataclass
class VarlenHandler(object):
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


@dataclass
class Magi2RefinerModelConfig:
    num_layers: int = 30
    hidden_size: int = 4096
    head_dim: int = 128
    num_query_groups: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    checkpoint_qk_layernorm_rope: bool = False
    params_dtype: torch.dtype = torch.bfloat16
    mm_layers: List[int] = field(default_factory=lambda: [0, 1, 28, 29])
    local_attn_layers: List[int] = field(default_factory=lambda: list(range(30)))
    enable_attn_gating: bool = True
    activation_type: str = "swiglu7"
    layer_activation_types: dict = field(default_factory=dict)
    post_norm_layers: List[int] = field(default_factory=list)
    num_heads_q: int = 0
    num_heads_kv: int = 0

    def __post_init__(self):
        self.num_heads_q = self.hidden_size // self.head_dim
        self.num_heads_kv = self.num_query_groups


class ModalityDispatcher:
    permuted_modality_mapping: torch.Tensor
    group_size: torch.Tensor
    num_modalities: int

    @torch._dynamo.disable
    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int):
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities

        self.permuted_modality_mapping = self._precompute_permute_mapping(modality_mapping)
        self.group_size = torch.bincount(self.permuted_modality_mapping, minlength=num_modalities).to(torch.int32)
        group_size_cpu = [int(x) for x in self.group_size.to("cpu").tolist()]

        self._size_carrier = torch.empty(group_size_cpu, device="meta")
        if not torch.compiler.is_compiling():
            for i in range(num_modalities):
                torch._dynamo.decorators.mark_unbacked(self._size_carrier, i)

    @property
    def group_size_cpu(self) -> list[int]:
        return [self._size_carrier.shape[i] for i in range(self.num_modalities)]

    def _precompute_permute_mapping(self, modality_mapping):
        self.permute_mapping = torch.argsort(modality_mapping)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        permuted_modality_mapping = modality_mapping[self.permute_mapping]
        return permuted_modality_mapping

    def dispatch(self, x: torch.Tensor) -> list[torch.Tensor]:
        grouped_tensors = torch.split(x, self.group_size_cpu, dim=0)
        return list(grouped_tensors)

    def undispatch(self, *processed_groups: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(processed_groups, dim=0)

    @staticmethod
    def permute(x: torch.Tensor, permute_mapping: torch.Tensor) -> torch.Tensor:
        return x[permute_mapping]

    @staticmethod
    def inv_permute(x: torch.Tensor, inv_permute_mapping: torch.Tensor) -> torch.Tensor:
        return x[inv_permute_mapping]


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
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.weight = torch.nn.Parameter(torch.zeros(dim * num_modality, device=device, dtype=torch.float32))
        if num_modality > 1:
            self.forward = self.forward_multi_experts
        else:
            self.forward = self.forward_single_expert

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.weight)

    def rms(self, x: torch.Tensor) -> torch.Tensor:
        t = x.float()
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)
        return t

    def forward_multi_experts(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        original_dtype = x.dtype
        t = self.rms(x)
        weight_chunked = self.weight.chunk(self.num_modality, dim=0)
        t_list = modality_dispatcher.dispatch(t)
        for i in range(self.num_modality):
            t_list[i] = t_list[i] * (weight_chunked[i] + 1)
        t = modality_dispatcher.undispatch(*t_list)
        return t.to(original_dtype)

    def forward_single_expert(self, x: torch.Tensor, modality_dispatcher: Optional[ModalityDispatcher] = None) -> torch.Tensor:
        t, original_dtype = x.float(), x.dtype
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)
        return (t * (self.weight + 1)).to(original_dtype)


def _bf16_compute_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    output_dtype: Optional[torch.dtype],
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    input_cast = input.to(compute_dtype)
    weight_cast = weight.to(compute_dtype)
    output = torch.matmul(input_cast, weight_cast.t())
    if bias is not None:
        output = output + bias.to(compute_dtype)
    return output.to(output_dtype)


class BaseLinear(nn.Module):
    __constants__ = ["in_features", "out_features", "num_layers", "num_experts"]
    in_features: int
    out_features: int
    num_layers_for_initialization: int
    num_experts: int
    weight: Tensor

    def __init__(
        self,
        in_features,
        out_features,
        num_layers_for_initialization,
        num_experts,
        bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": torch.bfloat16}
        self.in_features = in_features
        self.out_features = out_features
        self.num_layers_for_initialization = num_layers_for_initialization
        self.num_experts = num_experts
        self.use_bias = bias
        self.weight = Parameter(torch.empty((out_features * num_experts, in_features), **factory_kwargs))
        if bias:
            self.bias = Parameter(torch.empty(out_features * num_experts, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        input: torch.Tensor,
        output_dtype: Optional[torch.dtype] = None,
        modality_dispatcher: Optional[ModalityDispatcher] = None,
    ) -> torch.Tensor:
        output_dtype = input.dtype if output_dtype is None else output_dtype
        return _bf16_compute_linear(input, self.weight, self.bias, output_dtype, torch.bfloat16)


class NativeMoELinear(BaseLinear):
    def forward(
        self,
        input: torch.Tensor,
        output_dtype: Optional[torch.dtype] = None,
        modality_dispatcher: Optional[ModalityDispatcher] = None,
    ) -> torch.Tensor:
        output_dtype = input.dtype if output_dtype is None else output_dtype
        input_list = modality_dispatcher.dispatch(input)
        weight_chunked = self.weight.chunk(self.num_experts, dim=0)
        if self.bias is not None:
            bias_chunked = self.bias.chunk(self.num_experts, dim=0)
        for i in range(self.num_experts):
            input_list[i] = _bf16_compute_linear(
                input_list[i],
                weight_chunked[i],
                bias_chunked[i] if self.bias is not None else None,
                output_dtype,
                torch.bfloat16,
            )
        return modality_dispatcher.undispatch(*input_list)


def create_linear(
    in_features,
    out_features,
    num_layers=1,
    num_experts=1,
    bias=True,
    device=None,
    dtype=None,
) -> BaseLinear | NativeMoELinear:
    if num_experts == 1:
        return BaseLinear(in_features, out_features, num_layers, num_experts, bias, device, dtype)
    return NativeMoELinear(in_features, out_features, num_layers, num_experts, bias, device, dtype)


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
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    cos = repeat(cos, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)")
    sin = repeat(sin, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)")
    return torch.cat([x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim], interleaved) * sin, x[..., ro_dim:]], dim=-1)


def _build_local_attn_block_mask(local_attn_handler, seq_len: int, device: torch.device):
    block_size = 128
    q_ranges = local_attn_handler.q_ranges.to(device=device, dtype=torch.int64)
    k_ranges = local_attn_handler.k_ranges.to(device=device, dtype=torch.int64)

    num_blocks = (seq_len + block_size - 1) // block_size
    qb_start = q_ranges[:, 0] // block_size
    qb_end = (q_ranges[:, 1] + block_size - 1) // block_size
    kb_start = k_ranges[:, 0] // block_size
    kb_end = (k_ranges[:, 1] + block_size - 1) // block_size
    q_len = qb_end - qb_start
    k_len = kb_end - kb_start
    pairs = q_len * k_len
    total = int(pairs.sum().item())
    cand = torch.zeros(num_blocks, num_blocks, dtype=torch.bool, device=device)
    if total > 0:
        r_idx = torch.repeat_interleave(torch.arange(q_ranges.shape[0], device=device), pairs)
        offsets = torch.arange(total, device=device) - torch.repeat_interleave(torch.cumsum(pairs, 0) - pairs, pairs)
        qi = qb_start[r_idx] + offsets // k_len[r_idx]
        ki = kb_start[r_idx] + offsets % k_len[r_idx]
        cand[qi, ki] = True
    kv_num_blocks = cand.sum(-1, dtype=torch.int32)
    max_kv = max(int(kv_num_blocks.max().item()), 1)
    kv_indices = torch.argsort(cand.to(torch.int8), dim=-1, descending=True, stable=True)[:, :max_kv].to(torch.int32)

    uniq_q, merged_starts, merged_ends, max_intervals, _merged = merge_window_intervals(local_attn_handler, device)

    token_idx = torch.arange(seq_len, device=device)
    g = torch.searchsorted(uniq_q[:, 0].contiguous(), token_idx, right=True) - 1
    g = g.clamp(min=0)
    covered = (token_idx >= uniq_q[g, 0]) & (token_idx < uniq_q[g, 1])
    q_group = torch.where(covered, g, torch.full_like(g, uniq_q.shape[0]))

    # flex_attention mask_mod must be elementwise: one 1-D table per interval slot.
    tok_starts = merged_starts[q_group]
    tok_ends = merged_ends[q_group]
    slot_starts = [tok_starts[:, j].contiguous() for j in range(max_intervals)]
    slot_ends = [tok_ends[:, j].contiguous() for j in range(max_intervals)]

    def mask_mod(b, h, q_idx, kv_idx):
        allowed = (q_idx < 0) & (kv_idx < 0)
        for s, e in zip(slot_starts, slot_ends):
            allowed = allowed | ((kv_idx >= s[q_idx]) & (kv_idx < e[q_idx]))
        return allowed

    return BlockMask.from_kv_blocks(
        kv_num_blocks[None, None],
        kv_indices[None, None],
        None,
        None,
        mask_mod=mask_mod,
        seq_lengths=(seq_len, seq_len),
    )


def build_dataclass_from_config(dataclass_cls, config, overrides=None):
    fields = (
        {f.name for f in dataclass_cls.__dataclass_fields__.values()}
        if hasattr(dataclass_cls, "__dataclass_fields__")
        else set()
    )
    kwargs = {}
    for field_name in fields:
        if overrides and field_name in overrides:
            kwargs[field_name] = overrides[field_name]
        elif hasattr(config, field_name):
            kwargs[field_name] = getattr(config, field_name)
    return dataclass_cls(**kwargs)


@dataclass
class AttentionConfig:
    hidden_size: int
    num_heads_q: int
    num_heads_kv: int
    head_dim: int
    params_dtype: torch.dtype
    checkpoint_qk_layernorm_rope: bool
    num_modality: int
    num_layers: int
    use_local_attn: bool = False
    enable_attn_gating: bool = False


class Attention(torch.nn.Module):
    config: AttentionConfig

    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, eps=1e-6, num_modality=config.num_modality)
        self.linear_qkv = create_linear(
            config.hidden_size,
            config.num_heads_q * config.head_dim
            + config.num_heads_kv * config.head_dim * 2,
            num_experts=config.num_modality,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )
        if config.enable_attn_gating:
            self.linear_g = create_linear(
                config.hidden_size,
                config.num_heads_q,
                num_experts=config.num_modality,
                bias=False,
                dtype=config.params_dtype,
                num_layers=config.num_layers,
            )

        self.linear_proj = create_linear(
            config.num_heads_q * config.head_dim,
            config.hidden_size,
            bias=False,
            num_experts=config.num_modality,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )

        self.q_norm = MultiModalityRMSNorm(config.head_dim, num_modality=config.num_modality)
        self.k_norm = MultiModalityRMSNorm(config.head_dim, num_modality=config.num_modality)
        self.q_size = config.num_heads_q * config.head_dim
        self.kv_size = config.num_heads_kv * config.head_dim

    def reset_parameters(self):
        if hasattr(self.linear_proj, "reset_parameters_output_layer"):
            self.linear_proj.reset_parameters_output_layer()

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        permute_mapping: torch.Tensor,
        inv_permute_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        local_attn_handler: FFAHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        global _TRITON_WINDOW_FAILED
        hidden_states = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher).to(torch.bfloat16)
        qkv: torch.Tensor = self.linear_qkv(hidden_states, modality_dispatcher=modality_dispatcher).to(torch.float32)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)
        q = q.view(-1, self.config.num_heads_q, self.config.head_dim)
        k = k.view(-1, self.config.num_heads_kv, self.config.head_dim)
        v = v.view(-1, self.config.num_heads_kv, self.config.head_dim)
        if self.config.enable_attn_gating:
            g = self.linear_g(hidden_states, modality_dispatcher=modality_dispatcher).to(torch.float32)
            g = g.unsqueeze(-1)

        q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher=modality_dispatcher)

        q = ModalityDispatcher.inv_permute(q, inv_permute_mapping).unsqueeze(0)
        k = ModalityDispatcher.inv_permute(k, inv_permute_mapping).unsqueeze(0)
        v = ModalityDispatcher.inv_permute(v, inv_permute_mapping).unsqueeze(0)

        sin_emb, cos_emb = rope.tensor_split(2, -1)
        mode = os.environ.get("MAGI2_REFINER_ATTENTION", "auto").strip().lower()
        if mode in ("ffa", "fa3") and not _REFINER_ORIG_KERNELS:
            raise RuntimeError(f"MAGI2_REFINER_ATTENTION={mode} requires magi_attention, flash_attn and flash_attn_interface")
        if mode in ("ffa", "fa3"):
            q = _fa_rotary(q, cos_emb, sin_emb)
            k = _fa_rotary(k, cos_emb, sin_emb)
        else:
            q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
            k = apply_rotary_emb_torch(k, cos_emb, sin_emb)

        q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
        num_groups = self.config.num_heads_q // self.config.num_heads_kv
        if mode in ("ffa", "fa3"):
            if self.config.use_local_attn:
                ffa_out = _magi_ffa(
                    q.squeeze(0), k.squeeze(0), v.squeeze(0),
                    local_attn_handler.q_ranges, local_attn_handler.k_ranges,
                    local_attn_handler.attn_type_map,
                    max_seqlen_q=local_attn_handler.max_seqlen_q,
                    auto_range_merge=local_attn_handler.auto_range_merge,
                    sparse_load=local_attn_handler.sparse_load,
                    deterministic=True,
                )
                self_attn_out = (ffa_out[0] if isinstance(ffa_out, tuple) else ffa_out).unsqueeze(0)
            else:
                fa_out = _fa3_func(q, k, v)
                self_attn_out = fa_out[0] if isinstance(fa_out, tuple) else fa_out
        elif self.config.use_local_attn:
            def _flex_local(qq, kk, vv):
                cache_key = (qq.shape[1], qq.device)
                if getattr(local_attn_handler, "_block_mask_cache_key", None) != cache_key:
                    local_attn_handler._block_mask = _build_local_attn_block_mask(local_attn_handler, qq.shape[1], qq.device)
                    local_attn_handler._block_mask_cache_key = cache_key
                kkk, vvv = kk, vv
                if num_groups > 1:
                    kkk = kk.repeat_interleave(num_groups, dim=2)
                    vvv = vv.repeat_interleave(num_groups, dim=2)
                return local_attention_forward(
                    qq, kkk, vvv,
                    q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
                    attn_mask=local_attn_handler._block_mask,
                    use_flex=True,
                )

            def _local_window(qq, kk, vv, *patterns, **kw):
                global _TRITON_WINDOW_FAILED
                if mode in ("auto", "triton") and not _TRITON_WINDOW_FAILED:
                    try:
                        cache_key = (qq.shape[1], qq.device)
                        if getattr(local_attn_handler, "_window_tables_cache_key", None) != cache_key:
                            local_attn_handler._window_tables = build_block_window_tables(local_attn_handler, qq.shape[1], qq.device)
                            local_attn_handler._window_tables_cache_key = cache_key
                        return block_window_attn_fwd(
                            qq.squeeze(0), kk.squeeze(0), vv.squeeze(0),
                            local_attn_handler._window_tables, num_kv_groups=num_groups,
                        ).unsqueeze(0)
                    except Exception:
                        if mode == "triton":
                            raise
                        _TRITON_WINDOW_FAILED = True
                return _flex_local(qq, kk, vv)

            state = current_sequence_parallel_state()
            if state is not None and state.attention_parallel:
                self_attn_out = state.backend.forward(
                    q, k, v, local_attention=_local_window,
                    q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
                    cu_seqlens=getattr(varlen_handler, "cu_seqlens_q", None),
                )
            else:
                self_attn_out = _local_window(q, k, v)
        else:
            self_attn_out = attention_forward(
                q, k, v,
                q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
            )
        self_attn_out = self_attn_out.squeeze(0)
        self_attn_out = ModalityDispatcher.permute(self_attn_out, permute_mapping)
        if self.config.enable_attn_gating:
            self_attn_out = self_attn_out * torch.sigmoid(g)
        self_attn_out = self_attn_out.view(-1, self.config.num_heads_q * self.config.head_dim).to(torch.bfloat16)
        out = self.linear_proj(self_attn_out, modality_dispatcher=modality_dispatcher)
        return out


@dataclass
class MLPConfig:
    hidden_size: int
    intermediate_size: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    num_modality: int = 1
    num_layers: int = 1
    gated_act: bool = False


class MLP(torch.nn.Module):
    config: MLPConfig

    def __init__(self, config: MLPConfig):
        super().__init__()
        num_experts = config.num_modality
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=config.num_modality)
        if config.gated_act:
            intermediate_size_up = config.intermediate_size * 2
        else:
            intermediate_size_up = config.intermediate_size
        self.up_gate_proj = create_linear(
            config.hidden_size,
            intermediate_size_up,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=num_experts,
        )
        self.down_proj = create_linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=num_experts,
        )
        self.activation_func = create_activation_func(config.activation_type)

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        x = self.pre_norm(x, modality_dispatcher=modality_dispatcher).to(torch.bfloat16)
        x = self.up_gate_proj(x, modality_dispatcher=modality_dispatcher).to(torch.float32)
        x = self.activation_func(x).to(torch.bfloat16)
        x = self.down_proj(x, modality_dispatcher=modality_dispatcher).to(torch.float32)
        return x

    def extra_repr(self) -> str:
        return f"{self.up_gate_proj.weight.shape=}, {self.down_proj.weight.shape=}"


@dataclass
class AdapterConfig:
    hidden_size: int
    num_attention_heads: int
    text_in_channels: int
    video_in_channels: int
    audio_in_channels: int
    params_dtype: torch.dtype


class Adapter(torch.nn.Module):
    config: AdapterConfig

    def __init__(self, config: AdapterConfig):
        super().__init__()
        self.config = config
        self.video_embedder = nn.Linear(config.video_in_channels, config.hidden_size, bias=True, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, config.hidden_size, bias=True, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, config.hidden_size, bias=True, dtype=torch.float32)
        self.rope = ElementWiseFourierEmbed(config.hidden_size // config.num_attention_heads, in_pixels=False, learnable=False)

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        video_mask: torch.Tensor,
        audio_mask: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        rope = self.rope(coords_mapping)
        output_x = torch.zeros(x.shape[0], self.config.hidden_size, device=x.device, dtype=x.dtype)
        output_x[text_mask] = self.text_embedder(
            x[text_mask, : self.config.text_in_channels],
        ).to(output_x.dtype)
        output_x[audio_mask] = self.audio_embedder(
            x[audio_mask, : self.config.audio_in_channels],
        ).to(output_x.dtype)
        output_x[video_mask] = self.video_embedder(
            x[video_mask, : self.config.video_in_channels],
        ).to(output_x.dtype)
        return output_x, rope


class TransformerLayer(torch.nn.Module):
    def __init__(self, config: Magi2RefinerModelConfig, layer_idx: int):
        super().__init__()
        num_modality = 3 if layer_idx in config.mm_layers else 1
        use_local_attn = layer_idx in config.local_attn_layers
        self.post_norm = layer_idx in config.post_norm_layers
        attention_config = build_dataclass_from_config(
            AttentionConfig,
            config,
            {"num_modality": num_modality, "use_local_attn": use_local_attn},
        )
        self.attention: Attention = Attention(attention_config)

        if layer_idx in config.layer_activation_types:
            activation_type = MLPActivationType(config.layer_activation_types[layer_idx])
        else:
            activation_type = MLPActivationType(config.activation_type)
        if activation_type in [MLPActivationType.SWIGLU7]:
            gated_act = True
            intermediate_size = int(config.hidden_size * 4 * 2 / 3) // 4 * 4
        else:
            gated_act = False
            intermediate_size = config.hidden_size * 4
        mlp_config = build_dataclass_from_config(
            MLPConfig,
            config,
            {
                "num_modality": num_modality,
                "activation_type": activation_type,
                "intermediate_size": intermediate_size,
                "gated_act": gated_act,
            },
        )
        self.mlp: MLP = MLP(mlp_config)
        if self.post_norm:
            self.attn_post_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=num_modality)
            self.mlp_post_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=num_modality)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        permute_mapping: torch.Tensor,
        inv_permute_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        local_attn_handler: FFAHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        attn_out = self.attention(hidden_states, rope, permute_mapping, inv_permute_mapping, varlen_handler, local_attn_handler, modality_dispatcher)
        if self.post_norm:
            attn_out = self.attn_post_norm(attn_out, modality_dispatcher=modality_dispatcher)
        hidden_states = hidden_states + attn_out
        mlp_out = self.mlp(hidden_states, modality_dispatcher)
        if self.post_norm:
            mlp_out = self.mlp_post_norm(mlp_out, modality_dispatcher=modality_dispatcher)
        hidden_states = hidden_states + mlp_out
        return hidden_states


class TransformerBlock(torch.nn.Module):
    def __init__(self, model_config: Magi2RefinerModelConfig):
        super().__init__()
        self.layers: list[TransformerLayer] = nn.ModuleList()
        for layer_idx in range(model_config.num_layers):
            self.layers.append(TransformerLayer(model_config, layer_idx))

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        permute_mapping: torch.Tensor,
        inv_permute_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        local_attn_handler: FFAHandler,
        modality_dispatcher: ModalityDispatcher,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = gradient_checkpoint_forward(
                layer,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                hidden_states=x,
                rope=rope,
                permute_mapping=permute_mapping,
                inv_permute_mapping=inv_permute_mapping,
                varlen_handler=varlen_handler,
                local_attn_handler=local_attn_handler,
                modality_dispatcher=modality_dispatcher,
            )
        return x


@dataclass
class TransformerConfig:
    hidden_size: int
    video_in_channels: int
    audio_in_channels: int
    text_in_channels: int
    params_dtype: torch.dtype
    post_process_dtype: torch.dtype


class PostAdapter(torch.nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.final_norm_video = MultiModalityRMSNorm(config.hidden_size)
        self.final_norm_audio = MultiModalityRMSNorm(config.hidden_size)
        self.final_linear_video = nn.Linear(config.hidden_size, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(config.hidden_size, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, video_mask: torch.Tensor, audio_mask: torch.Tensor) -> torch.Tensor:
        x_video = x[video_mask]
        x_video = self.final_norm_video(x_video)
        x_video = self.final_linear_video(x_video)
        x_audio = x[audio_mask]
        x_audio = self.final_norm_audio(x_audio)
        x_audio = self.final_linear_audio(x_audio)
        x_out = torch.zeros(x.shape[0], max(self.config.video_in_channels, self.config.audio_in_channels), device=x.device, dtype=x.dtype)
        x_out[video_mask, : self.config.video_in_channels] = x_video.to(x_out.dtype)
        x_out[audio_mask, : self.config.audio_in_channels] = x_audio.to(x_out.dtype)
        return x_out


class Magi2RefinerDiT(torch.nn.Module):
    _repeated_blocks = ["TransformerLayer"]

    def __init__(
        self,
        num_layers: int = 30,
        hidden_size: int = 4096,
        head_dim: int = 128,
        num_query_groups: int = 8,
        video_in_channels: int = 48,
        audio_in_channels: int = 64,
        text_in_channels: int = 5120,
        mm_layers: Tuple[int, ...] = (0, 1, 28, 29),
        local_attn_layers: Optional[Tuple[int, ...]] = None,
        enable_attn_gating: bool = True,
        post_norm_layers: Tuple[int, ...] = (),
        activation_type: str = "swiglu7",
        params_dtype: torch.dtype = torch.bfloat16,
        checkpoint_qk_layernorm_rope: bool = False,
        layer_activation_types: Optional[dict] = None,
    ):
        super().__init__()
        if local_attn_layers is None:
            local_attn_layers = tuple(range(num_layers))
        model_config = Magi2RefinerModelConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_query_groups=num_query_groups,
            video_in_channels=video_in_channels,
            audio_in_channels=audio_in_channels,
            text_in_channels=text_in_channels,
            checkpoint_qk_layernorm_rope=checkpoint_qk_layernorm_rope,
            params_dtype=params_dtype,
            mm_layers=list(mm_layers),
            local_attn_layers=list(local_attn_layers),
            enable_attn_gating=enable_attn_gating,
            activation_type=activation_type,
            layer_activation_types=layer_activation_types or {},
            post_norm_layers=list(post_norm_layers),
        )

        self.config = build_dataclass_from_config(TransformerConfig, model_config, {"post_process_dtype": torch.float32})
        adapter_config = build_dataclass_from_config(
            AdapterConfig,
            model_config,
            {"num_attention_heads": model_config.num_heads_q, "params_dtype": torch.float32},
        )
        self.pre_adapter: Adapter = Adapter(adapter_config)
        self.block: TransformerBlock = TransformerBlock(model_config=model_config)
        self.post_adapter: PostAdapter = PostAdapter(self.config)

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        local_attn_handler: FFAHandler,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ):
        modality_dispatcher = ModalityDispatcher(modality_mapping, 3)
        permute_mapping, inv_permute_mapping = modality_dispatcher.permute_mapping, modality_dispatcher.inv_permute_mapping
        video_mask = modality_mapping == Modality.VIDEO
        audio_mask = modality_mapping == Modality.AUDIO
        text_mask = modality_mapping == Modality.TEXT
        x, rope = self.pre_adapter(x, coords_mapping, video_mask, audio_mask, text_mask)
        x = x.to(self.config.params_dtype)
        x = ModalityDispatcher.permute(x, permute_mapping)
        x = self.block(
            x,
            rope,
            permute_mapping=permute_mapping,
            inv_permute_mapping=inv_permute_mapping,
            varlen_handler=varlen_handler,
            local_attn_handler=local_attn_handler,
            modality_dispatcher=modality_dispatcher,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        x = ModalityDispatcher.inv_permute(x, inv_permute_mapping)
        x_out = self.post_adapter(x, video_mask, audio_mask)
        return x_out


def _install_magi2_refiner_sp(model, parallel_config):
    """Model-forward SP scope over the block-scan ordered token stream; window
    tables stay global and the kernel sees the full sequence after exchange."""
    from ..core.distributed.context import parallel_context
    if parallel_config is None or not parallel_config.sequence_enabled or parallel_context.get_sequence_group() is None:
        return
    orig_forward = model.forward

    @wraps(orig_forward)
    def forward(x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler,
                use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        scope = SequenceParallelScope(parallel_config.sequence.backend)
        if not scope.open({"x": x.shape[0]}):
            return orig_forward(x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler,
                                use_gradient_checkpointing, use_gradient_checkpointing_offload)
        try:
            x = scope.shard("x", x, 0)
            coords_mapping = scope.shard("x", coords_mapping, 0)
            modality_mapping = scope.shard("x", modality_mapping, 0)
            out = orig_forward(x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler,
                               use_gradient_checkpointing, use_gradient_checkpointing_offload)
            return scope.gather("x", out, 0)
        finally:
            scope.close()

    model.forward = forward


Magi2RefinerDiT._install_sequence_parallel = staticmethod(_install_magi2_refiner_sp)