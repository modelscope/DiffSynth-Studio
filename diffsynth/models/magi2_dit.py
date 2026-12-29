# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Adapted from MAGI-2 under the MAGI Model Community License Agreement.

"""The MAGI-2 diffusion transformer.

One sequence of tokens (video, audio, text, references) runs through ``num_layers`` layers. Every layer keeps
``num_stream`` residual streams (manifold-constrained hyper-connections, mHC) and has

* attention: dense grouped-query attention over every valid token, with a sigmoid output gate and attention sinks;
* an MLP: a dense SwiGLU MLP in the first and last layers, a multi-head MoE in the others.

Layers listed in ``mm_layers`` keep one weight per modality (video, audio, text) for their norms and projections.

Parallelism (see :mod:`inference.infra.parallel`): every rank holds an even share of the rows; attention gathers
every row of its share of the heads (Ulysses), the MoE gathers every row of its share of the MoE heads (expert
parallel). Parameter names follow the released checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..core.attention import attention_forward
from ..core.distributed.context import parallel_context
from ..core.distributed.ep import HeadShardedMoEMixin
from ..core.distributed.sp_hooks import sequence_parallel_recipe
from ..core.distributed.sp_state import current_sequence_parallel_state
from ..core.gradient import gradient_checkpoint_forward
from ..core.vram import DtypeGuardMixin

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


@dataclass
class MHCConfig:
    num_stream: int = 4


@dataclass
class MoEConfig:
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: Optional[int] = 8192


@dataclass
class ModelConfig:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    use_multimodal_rope: bool = True
    mhc_config: MHCConfig = field(default_factory=MHCConfig)
    moe_config: MoEConfig = field(default_factory=MoEConfig)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """This rank's rows of one forward. Inside the layers the rows are sorted by modality (video, audio, text), so a
    per-modality weight applies to a contiguous slice; ``sizes`` are the slice lengths. The first ``valid`` rows of
    the whole sequence are tokens, the rest padding."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid


def rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """RMSNorm over the last dim, unscaled if ``weight`` is None; a weight of several modalities [E * dim] applies to
    the modality-sorted rows of ``x`` by ``sizes``."""
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] == 1:
        return (t * w).to(out_dtype)
    # Apply each modality's weight to its row group in place: no [rows, dim] weight expansion.
    start = 0
    for wi, n in zip(w, sizes):
        t[start : start + n] = t[start : start + n] * wi.view(*([1] * (x.dim() - 2)), x.shape[-1])
        start += n
    return t.to(out_dtype)


class RMSNorm(DtypeGuardMixin, nn.Module):
    @property
    def dtype_guarded_tensor_names(self):
        return ("weight",)

    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.dim, self.num_modality, self.out_dtype, self.eps = dim, num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(DtypeGuardMixin, nn.Module):
    """A bias-free linear with one weight per modality ([E * out, in]) over modality-sorted rows."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.num_modality = in_features, out_features, num_modality
        self.fp32 = dtype == torch.float32
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    @property
    def dtype_guarded_tensor_names(self):
        return ("weight",) if self.fp32 else ()

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                out_rows.copy_(F.linear(rows, weight[i]))
        return out


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU, in fp32."""
    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7_pair` of [gate | linear] features, token-chunked to bound the fp32 working set."""
    f = x.shape[-1] // 2
    out = torch.empty(x.shape[:-1] + (f,), dtype=torch.float32, device=x.device)
    for i in range(0, x.shape[0], 8192):
        xc = x[i : i + 8192]
        gate = xc[..., :f].float().clamp(max=7.0)
        linear = xc[..., f:].float().clamp(-7.0, 7.0)
        out[i : i + 8192] = gate * torch.sigmoid(1.702 * gate) * (linear + 1)
    return out


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` [rows, heads, head_dim] by each row's [sin | cos]."""
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def attention_with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int) -> torch.Tensor:
    # torch SDPA flash backend (online softmax, O(n) memory) + LSE sink correction,
    # the same path magi2_preview uses; no full score matrix and no query chunking.
    rows, heads, dim = q.shape
    if valid == 0:
        return torch.zeros_like(q)
    num_kv = k.shape[1]
    qq = q[:valid].transpose(0, 1).unsqueeze(0).bfloat16()
    kk = k[:valid].transpose(0, 1).unsqueeze(0).bfloat16()
    vv = v[:valid].transpose(0, 1).unsqueeze(0).bfloat16()
    if num_kv != heads:
        g = heads // num_kv
        kk = kk.repeat_interleave(g, dim=1)
        vv = vv.repeat_interleave(g, dim=1)
    seg, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(qq, kk, vv, 0.0, False)
    # sink joins the softmax denominator with no value: mass = sigmoid(lse - sink).
    corr = torch.sigmoid(lse - sinks.float().view(1, heads, 1))
    seg = (seg.float() * corr.unsqueeze(-1)).to(q.dtype)
    out = torch.zeros_like(q)
    out[:valid] = seg.squeeze(0).transpose(0, 1)
    return out


class Attention(DtypeGuardMixin, nn.Module):
    @property
    def dtype_guarded_tensor_names(self):
        return ("sinks", "linear_g.weight", "pre_norm.weight", "q_norm.weight", "k_norm.weight")

    def __init__(self, config: ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        g = self.linear_g(x.float(), ctx.sizes)
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        # Norms run in the modality order, RoPE and attention in the sequence order.
        q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]

        out = self._sink_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), ctx.valid).squeeze(0)

        gate = torch.sigmoid(g).view(rows, H)
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)

    def _sink_attention(self, q, k, v, valid):
        # attention_forward performs the Ulysses exchange when SP is active; local_attn
        # runs flash + LSE-sink on the head-sharded full sequence (preview's pattern).
        state = current_sequence_parallel_state()
        if state is not None and state.attention_parallel:
            rank = parallel_context.get_sequence_rank()
            h_local = self.num_heads_q // parallel_context.get_sequence_world_size()
            sinks = self.sinks[rank * h_local : (rank + 1) * h_local]
        else:
            sinks = self.sinks

        def local_attn(q, k, v, *patterns, **kw):
            return attention_with_sinks(q.squeeze(0), k.squeeze(0), v.squeeze(0), sinks, valid).unsqueeze(0)

        return attention_forward(
            q, k, v, q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d",
            out_pattern="b s n d", customized_attention_forward=local_attn,
        )


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        return self.down_proj(swiglu7(self.gate_up_proj(x, ctx.sizes)).to(x.dtype), ctx.sizes)


class Router(DtypeGuardMixin, nn.Module):
    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "expert_bias")

    def __init__(self, rows: int, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(rows, dim, dtype=torch.float32))
        self.expert_bias = nn.Parameter(torch.zeros(rows, dtype=torch.float32), requires_grad=False)


class MultiHeadMoE(HeadShardedMoEMixin, DtypeGuardMixin, nn.Module):
    """Routed experts: the input [rows, hidden] is split into ``num_heads`` heads of ``d_head`` features; each head
    picks ``top_k`` of its own ``num_experts`` experts by a sigmoid router (an expert bias steers the choice, not the
    weights) and sums their SwiGLU outputs.

    Expert parallel: the heads, padded with zero heads to a multiple of the world size, are split over the ranks; the
    router holds every head, the expert weights only this rank's heads."""

    def __init__(self, hidden: int, config: MoEConfig, ep_size: int = 1) -> None:
        super().__init__()
        if hidden % config.num_heads or config.num_heads % ep_size:
            raise ValueError("MAGI-2 MoE needs equal expert-head shards")
        self.hidden, self.config = hidden, config
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        self.local_heads = self.num_heads // ep_size
        self.head_start = parallel_context.get_expert_rank() * self.local_heads if ep_size > 1 else 0

        E, lE, d, f = self.num_experts, self.local_heads * self.num_experts, self.d_head, self.d_expert
        self.router = Router(self.num_heads * E, d)
        # Per expert: gate rows, then up rows.
        self.W_gate_up = nn.Parameter(torch.empty(lE, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(lE, d, f, dtype=torch.bfloat16))

    @property
    def dtype_guarded_tensor_names(self):
        return ("router.weight", "router.expert_bias")

    @property
    def ep_num_heads(self) -> int:
        return self.num_heads

    @property
    def ep_num_experts(self) -> int:
        return self.num_experts

    def from_pure(self, ep_size: int) -> MultiHeadMoE:
        return type(self)(self.hidden, self.config, ep_size=ep_size)

    def _expert_weights(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(gate [d, f], up [d, f], down [f, d]) of local expert ``i``."""
        f = self.d_expert
        return self.W_gate_up[i, :f].t(), self.W_gate_up[i, f:].t(), self.W_down[i].t()

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, lH, d] -> per local head the top-k (probs, expert ids), each [lH, S, top_k]."""
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, self.d_head).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Weighted sum of every token's routed experts. One GEMM per expert (stable pure-torch path)."""
        S, lH, d = x.shape
        out = torch.zeros(S, lH, d, dtype=torch.float32, device=x.device)
        for h in range(lH):
            flat = ids[h].flatten()
            order = torch.argsort(flat, stable=True)
            tokens = order // self.top_k
            weights = probs[h].flatten()[order]
            inputs = x[:, h].index_select(0, tokens)
            outputs = torch.empty_like(inputs)
            start = 0
            for e, n in enumerate(torch.bincount(flat, minlength=self.num_experts).tolist()):
                if n:
                    w_gate, w_up, w_down = self._expert_weights(h * self.num_experts + e)
                    rows = inputs[start : start + n]
                    hidden = swiglu7_pair(rows @ w_gate, rows @ w_up).to(x.dtype)
                    outputs[start : start + n] = hidden @ w_down
                    start += n
            out[:, h].index_add_(0, tokens, outputs.float() * weights[:, None])
        return out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        heads = x.reshape(rows, self.num_heads, self.d_head)
        if self.ep_sharded:
            heads = self.ep_dispatch(heads.unsqueeze(0)).squeeze(0)
        out = self._experts(heads, *self._route(heads))
        if self.ep_sharded:
            out = self.ep_combine(out.unsqueeze(0)).squeeze(0)
        return out.reshape(rows, self.hidden)


class MoELayer(nn.Module):
    """Routed experts (between ``split_linear`` and ``merge_linear``) plus a shared expert and a per-modality shared
    expert."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x)).to(x.dtype))
        specific = swiglu7(self.modality_gate_up_proj(x, ctx.sizes)).to(x.dtype)
        return routed + (shared + self.modality_down_proj(specific, ctx.sizes))


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


class HyperConnection(DtypeGuardMixin, nn.Module):
    """mHC around one branch: the ``n`` residual streams are mixed into the branch input (pre), and the branch output
    is spread back over them while the streams mix (post, res). One fp32 linear of the RMS-normalized streams gives
    the pre [n], post [n] and res [n * n] logits; res becomes a doubly stochastic mixing matrix by Sinkhorn."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    @property
    def dtype_guarded_tensor_names(self):
        return ("bias", "proj.weight")

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def forward(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams s [T, n, c] -> (h_post [T, n], h_res [T, n, n], branch input [T, c]), all in s's dtype."""
        T, n = s.shape[0], self.n
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(T, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


class TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`HyperConnection`."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if layer_idx in config.moe_config.moe_layers:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)
        h_post, h_res, inp = self.mhc_attn(s, ctx)
        s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res)
        h_post, h_res, inp = self.mhc_mlp(s, ctx)
        s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int, device: torch.device) -> torch.Tensor:
    # Match the reference's CPU rounding before BF16 rotary attention.
    exponent = torch.arange(num_bands, dtype=torch.int64, device="cpu").float() / num_bands
    return (1.0 / (10000.0**exponent)).to(device)


class FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates.

    3-axis coords [L, 9]: (t, h, w, T, H, W, ref_T, ref_H, ref_W); 4-axis (multimodal) coords [L, 10] put a text-order
    position first. h and w are centred on the grid and every axis is rescaled from the grid size (T, H, W) to the
    reference size; the text position is used raw."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim, self.multimodal = head_dim, multimodal

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw, sizes, refs = coords[:, first : first + 3], coords[:, first + 3 : first + 6], coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * _freq_bands(self.head_dim // 8, coords.device)
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class FP32Linear(DtypeGuardMixin, nn.Linear):
    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "bias")


class PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_stream * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = FP32Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = FP32Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = FP32Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        """x [L, C] latent rows, text [n, text_in_channels] the features of the n TEXT rows in row order."""
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        out[modality == TEXT] = self.text_embedder(text.float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            out[rows] = linear(x[rows, : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = FP32Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = FP32Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            y = linear(rms_norm(x[rows], None, [], 1e-6, torch.float32))
            out[rows, : linear.out_features] = y
        return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@sequence_parallel_recipe(
    split_dimensions_for_inputs={"x": 0, "rope": 0, "modality": 0},
    gather_dimensions_for_outputs={"x": 0},
)
class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])

    def forward(self, x, rope, modality, valid, use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        # x/rope/modality arrive sharded by the framework when SP is active; ctx is local.
        ctx = ForwardContext(modality, valid)
        x = x[ctx.perm]
        for layer in self.layers:
            x = gradient_checkpoint_forward(
                layer, use_gradient_checkpointing, use_gradient_checkpointing_offload, x, rope, ctx,
            )
        return x[ctx.inv_perm]


class Magi2Transformer(nn.Module):
    _repeated_blocks = ["TransformerLayer"]

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        config = ModelConfig() if config is None else config
        if config.num_heads_q % config.num_heads_kv:
            raise ValueError("MAGI-2 GQA needs an integral number of query heads per KV head")
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> torch.Tensor:
        """Predict video/audio velocity for packed latent, text and padding rows."""
        if self.config.num_heads_kv % parallel_context.get_sequence_world_size():
            raise ValueError("MAGI-2 sequence group size must divide its KV head count")
        # Adapters run on the full sequence; the block stack is sharded by the framework
        # via its sequence_parallel_recipe (no-op on single card).
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)
        hidden = self.block(
            hidden, rope, modality, valid, use_gradient_checkpointing, use_gradient_checkpointing_offload,
        )
        return self.post_adapter(hidden, modality)

    def ep_disk_ranges(self) -> dict[str, tuple[int, int]]:
        ranges = {}
        for name, module in self.named_modules():
            if isinstance(module, MultiHeadMoE) and module.ep_sharded:
                start = module.head_start * module.num_experts
                end = start + module.local_heads * module.num_experts
                for key in ("W_gate_up", "W_down"):
                    ranges[f"{name}.{key}"] = (start, end)
        return ranges
