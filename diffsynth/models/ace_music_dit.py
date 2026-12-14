"""ACE Music v1 Flash DiT: music tokens and two text embeddings to audio latents."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from .ace_music_tower import DIT_CONFIG, AceMusicTower


def _activation_dtype(linear):
    """The dtype a linear layer runs in: a quantized weight carries codes, not the compute dtype."""
    for parameter in linear.parameters():
        if parameter.dtype.is_floating_point:
            return parameter.dtype
    return torch.get_default_dtype()


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding.to(_activation_dtype(self.mlp[0])))


class AceMusicFlashDiT(nn.Module):
    """The Flash in-context DiT: one audio frame per music token, patch size one."""

    _repeated_blocks = ["Qwen3_5DecoderLayer"]

    def __init__(
        self,
        hidden_size=2048,
        text_width=1024,
        latent_channels=128,
        time_embed_size=4096,
        music_embed_size=32768,
        music_width=512,
        silence_frames=10000,
    ):
        super().__init__()
        self.target_proj = nn.Linear(latent_channels, hidden_size)
        self.src_proj = nn.Linear(latent_channels, hidden_size)
        self.proj_in = nn.Conv1d(4 * hidden_size, hidden_size, 1)
        self.proj_out = nn.ConvTranspose1d(hidden_size, hidden_size, 1)
        self.prompt_proj = nn.Linear(text_width, hidden_size)
        self.lyric_proj = nn.Linear(text_width, hidden_size)
        self.flow_head = nn.Linear(hidden_size, latent_channels)
        self.prompt_null_emb = nn.Parameter(torch.zeros(1, text_width))
        self.lyrics_null_emb = nn.Parameter(torch.zeros(1, text_width))
        self.t_embed = TimestepEmbedding(hidden_size)
        self.embeddings = nn.Module()
        self.embeddings.mask_embed = nn.Embedding(2, hidden_size)
        self.embeddings.time_embed = nn.Embedding(time_embed_size, hidden_size)
        self.embeddings.hk_music_token_embed = nn.Embedding(music_embed_size, music_width)
        self.embeddings.hk_music_token_pair_proj = nn.Linear(music_width, hidden_size, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.final_norm = qwen.Qwen3_5RMSNorm(hidden_size)
        self.transformer = AceMusicTower(DIT_CONFIG, bidirectional=True, refiner=True)
        self.register_buffer("silence_latents", torch.zeros(1, silence_frames, latent_channels))

    @property
    def silence(self):
        """The learnt silence prefix that fills the padded tail, ``[frames, 128]``."""
        return self.silence_latents[0]

    def _apply(self, fn, recurse=True):
        # The released silence prefix stays in float32 across a dtype cast.
        silence = self.silence_latents.data.clone()
        super()._apply(fn, recurse)
        self.silence_latents.data = silence.to(self.silence_latents.device).float()
        return self

    def forward(self, latents, timestep, music_tokens, prompt_embeds, lyrics_embeds, source_latents, chunk_mask):
        """Predict the flow velocity for every frame of ``latents``, ``[frames, 128]``."""
        length, device, dtype = len(latents), latents.device, self.proj_in.weight.dtype
        position = torch.arange(length, device=device)
        # Time ids mark every fifth frame; each frame carries its own music token.
        limit = self.embeddings.time_embed.num_embeddings - 1
        marks = torch.where(position % 5 == 0, (position // 5 + 1).clamp_max(limit), 0)
        audio = torch.cat(
            [
                self.target_proj(latents.to(dtype)),
                self.src_proj(source_latents.to(dtype)),
                self.embeddings.mask_embed(chunk_mask),
                self.embeddings.time_embed(marks),
            ],
            dim=-1,
        )
        # Patch size one: the patchifier and depatchifier are the pointwise projections alone.
        audio = F.linear(audio, self.proj_in.weight[:, :, 0], self.proj_in.bias)
        audio = audio + self.embeddings.hk_music_token_pair_proj(self.embeddings.hk_music_token_embed(music_tokens))
        prompt = self.prompt_proj(prompt_embeds)
        packed = torch.cat(
            (
                prompt,
                self.lyric_proj(lyrics_embeds),
                self.vocal_ref_encoder.null_token.to(prompt.dtype),
                self.t_embed(timestep).unsqueeze(1),
                audio.unsqueeze(0),
            ),
            dim=1,
        )
        hidden = self.transformer(
            packed,
            self.transformer.positions(packed.shape[1], packed.dtype),
            reverse=torch.arange(packed.shape[1] - 1, -1, -1, device=device),
            audio_start=packed.shape[1] - length,
        )
        audio_hidden = self.final_norm(hidden)[0, -length:]
        return self.flow_head(F.linear(audio_hidden, self.proj_out.weight[:, :, 0].T, self.proj_out.bias))
