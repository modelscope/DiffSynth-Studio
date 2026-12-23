from .z_image_dit import ZImageDiT
import torch


class CompressedLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, rank: int = 256):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.empty((out_features,))) if bias else None
        self.encoder = torch.nn.Linear(in_features, rank, bias=False)
        self.decoder = torch.nn.Linear(rank, out_features, bias=False)

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        if self.bias is not None:
            x = x + self.bias
        return x


class NanotyZImageDiT(ZImageDiT):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.replace_linear()

    def replace_linear(self):
        for block in self.layers:
            block.adaLN_modulation[0] = CompressedLinear(256, 15360, bias=True, rank=4)
            block.attention.to_q = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_k = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_v = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_out[0] = CompressedLinear(3840, 3840, rank=256)
            block.feed_forward.w1 = CompressedLinear(3840, 10240, rank=256)
            block.feed_forward.w2 = CompressedLinear(10240, 3840, rank=256)
            block.feed_forward.w3 = CompressedLinear(3840, 10240, rank=256)
        for block in self.noise_refiner:
            block.adaLN_modulation[0] = CompressedLinear(256, 15360, bias=True, rank=4)
            block.attention.to_q = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_k = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_v = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_out[0] = CompressedLinear(3840, 3840, rank=256)
            block.feed_forward.w1 = CompressedLinear(3840, 10240, rank=256)
            block.feed_forward.w2 = CompressedLinear(10240, 3840, rank=256)
            block.feed_forward.w3 = CompressedLinear(3840, 10240, rank=256)
        for block in self.context_refiner:
            block.attention.to_q = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_k = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_v = CompressedLinear(3840, 3840, rank=256)
            block.attention.to_out[0] = CompressedLinear(3840, 3840, rank=256)
            block.feed_forward.w1 = CompressedLinear(3840, 10240, rank=256)
            block.feed_forward.w2 = CompressedLinear(10240, 3840, rank=256)
            block.feed_forward.w3 = CompressedLinear(3840, 10240, rank=256)
