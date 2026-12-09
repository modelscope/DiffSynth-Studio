"""Optional KV-cache compression for the Vidu-S3 DiTs.

Vidu KV entries are 3-D ``[tokens, heads, head_dim]`` tensors while ``KVCompressor`` expects
``[batch, seq, heads, head_dim]``, so tensors are unsqueezed on the way in and squeezed on the way out.
"""

import torch

from ..core.context_compress import CompressedTensor, KVCompressor


def map_kv(entry, fn):
    if isinstance(entry, (torch.Tensor, CompressedTensor)):
        return fn(entry)
    if isinstance(entry, tuple):
        items = [map_kv(item, fn) for item in entry]
        return type(entry)(*items) if hasattr(entry, "_fields") else tuple(items)
    if isinstance(entry, list):
        return [map_kv(item, fn) for item in entry]
    return entry


def pack_kv(entry, compressor):
    return entry if compressor is None else map_kv(entry, lambda t: compressor.compress(t.unsqueeze(0)))


def unpack_kv(entry, compressor):
    return entry if compressor is None else map_kv(entry, lambda t: compressor.decompress(t).squeeze(0))


def kv_tokens(tensor):
    return tensor.meta["kv_shape"][1] if isinstance(tensor, CompressedTensor) else tensor.shape[0]


def build_kv_compressor(config):
    if config is None or isinstance(config, KVCompressor):
        return config
    return KVCompressor(config)
