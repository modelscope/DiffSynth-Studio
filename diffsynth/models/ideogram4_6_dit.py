from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.attention import attention_forward
from ..core.gradient import gradient_checkpoint_forward
from .ideogram4_dit import (
    INPUT_IMAGE_LATENT_INDICATOR, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR,
    Ideogram4Attention, Ideogram4Config, Ideogram4DiT, Ideogram4RMSNorm, _apply_rotary_pos_emb,
)


@dataclass
class Ideogram4_6Config(Ideogram4Config):
    ref_in_channels: int = 512


class Ideogram4_6Attention(nn.Module):
    """The released checkpoint stores q/k/v and the output projection separately."""

    def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.to_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False)])
        self.norm_q = Ideogram4RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Ideogram4RMSNorm(self.head_dim, eps=eps)

    def forward(self, x: torch.Tensor, segment_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        if batch_size != 1:
            raise ValueError("Ideogram4.6 attention derives segment boundaries from one sample and requires batch size 1")

        q = self.norm_q(self.to_q(x).view(batch_size, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.norm_k(self.to_k(x).view(batch_size, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.to_v(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        ids = segment_ids[0]
        changes = torch.nonzero(ids[1:] != ids[:-1]).flatten() + 1
        cu_seqlens = torch.cat((ids.new_zeros(1), changes, ids.new_tensor([ids.shape[0]]))).to(torch.int32)
        out = attention_forward(q, k, v, q_pattern="b n s d", k_pattern="b n s d", v_pattern="b n s d", out_pattern="b n s d", cu_seqlens=cu_seqlens)
        return self.to_out[0](out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size))


class Ideogram4_6DiT(Ideogram4DiT):
    """Ideogram 4.6 flow-matching transformer, which also consumes reference image latents."""

    def __init__(self, config: Ideogram4_6Config | dict = None, fused_attention: bool = False, **kwargs) -> None:
        if config is None:
            config = Ideogram4_6Config()
        elif isinstance(config, dict):
            config = Ideogram4_6Config(**config)
        # The bf16 checkpoint splits q/k/v and the output projection, while the fp8 and nf4 checkpoints
        # keep the fused layout of Ideogram 4.0.
        attention_cls = Ideogram4Attention if fused_attention else Ideogram4_6Attention
        super().__init__(config, attention_cls=attention_cls, **kwargs)
        # Reference image latents are packed with a 4x4 latent patch, hence `ref_in_channels` = 4 * in_channels.
        self.ref_latent_proj = nn.Linear(config.ref_in_channels, config.emb_dim, bias=True)
        self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)

    def forward(
        self,
        *,
        llm_features: torch.Tensor,
        x: torch.Tensor,
        ref_latents: torch.Tensor,
        t: torch.Tensor,
        position_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        indicator: torch.Tensor,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> torch.Tensor:
        batch_size, seq_len, in_channels = x.shape
        assert in_channels == self.config.in_channels
        assert ref_latents.shape[-1] == self.config.ref_in_channels

        param_dtype = (
            getattr(self.input_proj, "compute_dtype", None) or getattr(self.input_proj, "computation_dtype", None) or self.input_proj.weight.dtype
        )
        x = x.to(param_dtype)
        t = t.to(param_dtype)
        llm_features = llm_features.to(param_dtype)
        ref_latents = ref_latents.to(param_dtype)

        indicator = indicator.to(torch.long)
        llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
        output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
        ref_latent_mask = (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(x.dtype).unsqueeze(-1)

        llm_features = llm_features * llm_token_mask
        x = x * output_image_mask
        ref_latents = ref_latents * ref_latent_mask

        x = self.input_proj(x) * output_image_mask
        ref_latents = self.ref_latent_proj(ref_latents) * ref_latent_mask

        t_cond = self.t_embedding(t)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))

        llm_features = self.llm_cond_norm(llm_features)
        llm_features = self.llm_cond_proj(llm_features) * llm_token_mask

        h = x + llm_features + ref_latents
        h = h + self.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long))
        h = h + self.reference_latent_indicator((indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))

        cos, sin = self.rotary_emb(position_ids)
        cos = cos.to(h.dtype)
        sin = sin.to(h.dtype)

        for layer in self.layers:
            h = gradient_checkpoint_forward(
                layer,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                x=h,
                segment_ids=segment_ids,
                cos=cos,
                sin=sin,
                adaln_input=adaln_input,
            )

        out = self.final_layer(h, c=adaln_input)
        return out.to(torch.float32)
