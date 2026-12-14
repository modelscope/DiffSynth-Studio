"""Qwen3.5 decoder stack shared by the ACE Music text encoders and the DiT."""

from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


# Non-default entries of the released Qwen3.5-2B text config.
QWEN3_5_CONFIG = {
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "linear_num_value_heads": 16,
    "max_position_embeddings": 262144,
    "attn_output_gate": True,
    "full_attention_interval": 4,
    "mlp_only_layers": [],
    "mamba_ssm_dtype": "float32",
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "eos_token_id": 248044,
    "dtype": "bfloat16",
    "tie_word_embeddings": True,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
}

TEXT_CONFIG = {**QWEN3_5_CONFIG, "hidden_size": 1024, "intermediate_size": 3584}
LM_CONFIG = {**QWEN3_5_CONFIG, "hidden_size": 2048, "intermediate_size": 6144, "vocab_size": 280845}

# The DiT backbone uses single-axis rotary positions and no attention output gate.
DIT_CONFIG = {
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "linear_num_value_heads": 16,
    "max_position_embeddings": 262144,
    "rope_parameters": {"type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
}

REFINER_BLOCKS = 6
REFINER_HEADS = 16
REFINER_WIDTH = 2048


def _gdn_with_query(mixer, hidden):
    """Native GDN output and the post-convolution query the refiner reads."""
    output = mixer(hidden)
    width, conv = mixer.key_dim, mixer.conv1d
    # Through the layer, then sliced: a quantized projection keeps its weight compressed, so it
    # only accepts this module-level matmul. `in_proj_qkv` has no bias, so the rows match.
    projected = mixer.in_proj_qkv(hidden)[..., :width].transpose(1, 2)
    query = qwen.causal_conv1d_fn(
        projected, conv.weight[:width, 0], None if conv.bias is None else conv.bias[:width], activation=mixer.activation
    )
    return output, query.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_with_query(mixer, hidden, positions):
    """Native attention output and the rotated query the refiner reads."""
    output, _ = mixer(hidden, position_embeddings=positions, attention_mask=None)
    query = mixer.q_norm(mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)[..., : mixer.head_dim])
    query, _ = qwen.apply_rotary_pos_emb(query.transpose(1, 2), query.transpose(1, 2), *positions)
    return output, query.transpose(1, 2)


def _refiner_layer(layer, hidden, positions, reverse, audio_start):
    """Read the refiner banks on the audio rows after the mixer, before the first residual."""
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention_with_query(layer.self_attn, normalized, positions)
    else:
        scan = normalized if reverse is None else normalized[:, reverse]
        mixed, query = _gdn_with_query(layer.linear_attn, scan)
        if reverse is not None:
            mixed, query = mixed[:, reverse], query[:, reverse]
    heads, width = query.shape[-2:]
    keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
    values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
    update = F.scaled_dot_product_attention(query[:, audio_start:].transpose(1, 2), keys.unsqueeze(0), values.unsqueeze(0))
    update = (layer.refiner_scale * update.transpose(1, 2).flatten(2)).to(mixed.dtype)
    residual = hidden + torch.cat((mixed[:, :audio_start], mixed[:, audio_start:] + update), dim=1)
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


class AceMusicTower(nn.Module):
    """A stack of Qwen3.5 decoder layers, optionally bidirectional and with the audio read."""

    def __init__(self, spec, bidirectional=False, refiner=False):
        super().__init__()
        attention = "flash_attention_2" if find_spec("flash_attn") else "sdpa"
        self.config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        self.bidirectional, self.refiner = bidirectional, refiner
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(self.config, index) for index in range(self.config.num_hidden_layers)
            )
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    # The trained layer applies the unfused gate norm after the recurrence.
                    gdn = layer.linear_attn
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=self.config.rms_norm_eps)
        if refiner:
            for layer in self.layers[-REFINER_BLOCKS:]:
                layer.register_buffer("refiner_key", torch.zeros(REFINER_HEADS, REFINER_WIDTH, dtype=torch.bfloat16))
                layer.register_buffer("refiner_value", torch.zeros(REFINER_HEADS, REFINER_WIDTH, dtype=torch.bfloat16))
                layer.register_buffer("refiner_scale", torch.zeros((), dtype=torch.float32))
        self.rotary = qwen.Qwen3_5TextRotaryEmbedding(self.config)

    def positions(self, length, dtype):
        """One position on all rotary axes: a single song has no image or video axis."""
        device = self.rotary.inv_freq.device
        return self.rotary(torch.empty(0, device=device, dtype=dtype), torch.arange(length, device=device)[None, :])

    def _apply(self, fn, recurse=True):
        # The refiner scale is precision-sensitive and stays in its released dtype.
        scales = [(layer, layer.refiner_scale.data.clone()) for layer in self.layers if hasattr(layer, "refiner_scale")]
        super()._apply(fn, recurse)
        # The rotary frequencies are computed where the tower now lives.
        device = self.rotary.inv_freq.device if hasattr(self.rotary, "inv_freq") else torch.device("cpu")
        with torch.device(device):
            self.rotary = type(self.rotary)(self.config)
        for layer, value in scales:
            layer.refiner_scale.data = value.to(layer.refiner_scale.device).float()
        return self

    def forward(self, hidden, positions, reverse=None, audio_start=None):
        for index, layer in enumerate(self.layers):
            if self.refiner and index >= len(self.layers) - REFINER_BLOCKS:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = _refiner_layer(layer, hidden, positions, direction, audio_start)
            elif hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions)
            elif self.bidirectional and index % 2:
                # Only GDN mixes positions; running the whole layer in scan order is equivalent.
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return hidden
