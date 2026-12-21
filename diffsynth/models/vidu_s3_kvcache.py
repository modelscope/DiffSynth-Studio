"""Optional KV-cache compression for the Vidu-S3 DiTs.

A list is a sequence of layers; a tuple is one layer, whose tensors are concatenated and
compressed in a single call. Rows are kept wide (S, H*D): EntroPack quantizes per row, so
(S*H, D) would be ~2x slower.
"""

from typing import NamedTuple

import torch

from ..core.context_compress import CompressedTensor, KVCompressor
from ..core.distributed import parallel_context


class PackedGroup(NamedTuple):
    store: CompressedTensor
    sizes: tuple[int, ...]
    template: object


def _compress(tensor, compressor):
    store = compressor.compress(tensor.reshape(tensor.shape[0], -1).unsqueeze(0))
    store.meta["shape"] = tuple(tensor.shape)
    return store


def _rebuild(kind, items):
    return kind(*items) if hasattr(kind, "_fields") else kind(items)


def _flatten(entry, tensors):
    if isinstance(entry, torch.Tensor):
        tensors.append(entry)
        return len(tensors) - 1
    if isinstance(entry, (tuple, list)):
        return _rebuild(type(entry), [_flatten(x, tensors) for x in entry])
    return entry


def _restore(template, parts):
    if isinstance(template, int):
        return parts[template]
    if isinstance(template, (tuple, list)):
        return _rebuild(type(template), [_restore(x, parts) for x in template])
    return template


def pack_kv(entry, compressor):
    if compressor is None or not isinstance(entry, (tuple, list)):
        return entry
    if isinstance(entry, list):
        return [pack_kv(x, compressor) for x in entry]
    tensors = []
    template = _flatten(entry, tensors)
    return PackedGroup(_compress(torch.cat(tensors), compressor), tuple(t.shape[0] for t in tensors), template)


def unpack_kv(entry, compressor):
    if compressor is None:
        return entry
    if isinstance(entry, PackedGroup):
        parts = compressor.decompress(entry.store).reshape(entry.store.meta["shape"]).split(entry.sizes)
        return _restore(entry.template, parts)
    if isinstance(entry, (tuple, list)):
        return _rebuild(type(entry), [unpack_kv(x, compressor) for x in entry])
    return entry


def kv_tokens(entry, index: int = 0):
    if isinstance(entry, PackedGroup):
        return entry.sizes[index]
    return entry[index].shape[0]


def build_kv_compressor(config, parallel_config=None):
    if parallel_config is not None and parallel_config.sequence_enabled and parallel_context.get_sequence_group() is not None:
        return None
    if config is None or isinstance(config, KVCompressor):
        return config
    return KVCompressor(config)
