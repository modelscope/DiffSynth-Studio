"""ACE Music text encoders: one causal Qwen3.5 tower per conditioning text."""

import torch
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from .ace_music_tower import TEXT_CONFIG, AceMusicTower


class AceMusicTextEncoder(nn.Module):
    """Encode one conditioning document (the caption/metadata prompt or the lyrics)."""

    def __init__(self, vocab_size=248320, hidden_size=1024):
        super().__init__()
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.transformer = AceMusicTower({**TEXT_CONFIG, "vocab_size": vocab_size, "hidden_size": hidden_size})
        self.norm = qwen.Qwen3_5RMSNorm(hidden_size, self.transformer.config.rms_norm_eps)

    def forward(self, input_ids):
        """``input_ids`` ``[1, T]`` to hidden states ``[1, T, hidden_size]``."""
        hidden = self.embed_tokens(input_ids)
        hidden = self.transformer(hidden, self.transformer.positions(input_ids.shape[1], hidden.dtype))
        return self.norm(hidden)
