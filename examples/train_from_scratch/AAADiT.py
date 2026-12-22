import torch, math
from einops import rearrange, repeat
from diffsynth.core import attention_forward, gradient_checkpoint_forward


class PositionalEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def get_rope(self, position_ids: torch.Tensor, axes_dim, base: float = 10000.0):
        cs, sn = [], []
        for i, d in enumerate(axes_dim):
            inv_freq = base ** (-torch.arange(0, d, 2, device=position_ids.device).float() / d)
            ang = position_ids[..., i].float().unsqueeze(-1) * inv_freq
            cs.append(ang.cos())
            sn.append(ang.sin())
        return torch.cat(cs, dim=-1).unsqueeze(2), torch.cat(sn, dim=-1).unsqueeze(2)

    def forward(self, image, text, timestep):
        batch_size, height, width, length = image.shape[0], image.shape[2] // 1, image.shape[3] // 1, text.shape[1]
        pos = torch.zeros((batch_size, height * width + length, 4), dtype=torch.float32, device=image.device)
        pos[:, :height * width, 0] = repeat(torch.arange(height), "h -> b (h w)", b=batch_size, h=height, w=width)
        pos[:, :height * width, 1] = repeat(torch.arange(width), "w -> b (h w)", b=batch_size, h=height, w=width)
        pos[:, :height * width, 2] = 1
        pos[:, :height * width, 3] = repeat(timestep, "b -> b (h w)", b=batch_size, h=height, w=width)
        cos, sin = self.get_rope(pos, (32, 32, 32, 32))
        return cos.to(dtype=image.dtype, device=image.device), sin.to(dtype=image.dtype, device=image.device)


class ParallelBlock(torch.nn.Module):
    def __init__(self, dim=2048, num_heads=16, mlp_factor=3):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.proj_in = torch.nn.Linear(dim, dim * (3 + mlp_factor * 2))
        self.proj_out = torch.nn.Linear(dim * (1 + mlp_factor), dim)
        self.norm_q = torch.nn.RMSNorm(dim // num_heads)
        self.norm_k = torch.nn.RMSNorm(dim // num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_factor = mlp_factor
        self.attn_patterns = dict(q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s (n d)", out_pattern="b s (n d)", dims={"n": num_heads})

    def apply_rope(self, x, rope):
        cos, sin = rope
        x1, x2 = x.chunk(2, dim=-1)
        out = torch.concat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out
    
    def forward(self, x, rope):
        x = self.proj_in(self.norm(x))
        q, k, v, gate, scale = torch.split(x, [self.dim, self.dim, self.dim, self.dim * self.mlp_factor, self.dim * self.mlp_factor], dim=-1)
        q = self.apply_rope(self.norm_q(rearrange(q, "b s (n d) -> b s n d", n=self.num_heads)), rope)
        k = self.apply_rope(self.norm_k(rearrange(k, "b s (n d) -> b s n d", n=self.num_heads)), rope)
        attn = attention_forward(q, k, v, **self.attn_patterns)
        mlp = torch.nn.functional.silu(gate) * scale
        x = self.proj_out(torch.concat([attn, mlp], dim=-1))
        return x


class AAADiT(torch.nn.Module):
    _repeated_blocks = ["ParallelBlock"]

    def __init__(self, num_blocks=20, dim=2048):
        super().__init__()
        self.blocks = torch.nn.ModuleList([ParallelBlock(dim=dim) for _ in range(num_blocks)])
        self.pos_embedder = PositionalEmbedding()
        self.proj_in_image = torch.nn.Sequential(torch.nn.Linear(128, dim), torch.nn.LayerNorm(dim))
        self.proj_in_text = torch.nn.Sequential(torch.nn.Linear(2560, dim), torch.nn.LayerNorm(dim))
        self.proj_out = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, 128))
    
    def forward(
        self,
        image_emb,
        text_emb,
        timestep,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        **kwargs
    ):
        height, width = image_emb.shape[-2:]
        if len(text_emb.shape) == 2:
            text_emb = repeat(text_emb[0], "l c -> b l c", b=image_emb.shape[0])
        rope = self.pos_embedder(image_emb, text_emb, timestep)
        image_emb = rearrange(image_emb, "b c (h p) (w q) -> b (h w) (c p q)", p=1, q=1)
        x = torch.concat([self.proj_in_image(image_emb), self.proj_in_text(text_emb)], dim=1)
        for block_id, block in enumerate(self.blocks):
            x = x + gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                x=x, rope=rope,
            )
        x = x[:, :-text_emb.shape[1]]
        x = self.proj_out(x)
        x = rearrange(x, "b (h w) (c p q) -> b c (h p) (w q)", p=1, q=1, h=height, w=width)
        return x
