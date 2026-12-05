"""Fast VRAM-management wrappers, built on two design goals over the base layers:

1. Avoid the redundant deep-copy of tensor data: tensors are mapped to device
   copies (via memo / empty_like), so only the module structure is deep-copied and
   the data is copied once, straight from the (pinned) source.
2. Support a copy_stream so those data copies can run asynchronously and overlap
   with compute (prefetch); copy_stream=None keeps the synchronous path.
"""

import copy
import itertools

import torch

from .layers import AutoTorchModule, AutoWrappedLinear, AutoWrappedModule, AutoWrappedNonRecurseModule
from .prefetch import PrefetchMixin


def _load_pairs(wrapper, dtype, device):
    state_dict, pairs = {}, []
    for name in wrapper.required_params:
        src = wrapper.disk_map[wrapper.param_name(name)]
        dst = torch.empty_like(src, dtype=dtype, device=device)
        state_dict[name] = dst
        pairs.append((dst, src))
    return state_dict, pairs


def _copy_pairs(pairs, device, copy_stream):
    if copy_stream is None:
        for dst, src in pairs:
            dst.copy_(src)
        return
    # Tensors are allocated on the current stream but copied on copy_stream:
    # wait_stream orders the copy after prior compute that may still read
    # reused blocks; record_stream defers block reuse until the copy completes.
    backend = getattr(torch, torch.device(device).type)
    copy_stream.wait_stream(backend.current_stream())
    with backend.stream(copy_stream):
        for dst, src in pairs:
            dst.copy_(src, non_blocking=True)
            dst.record_stream(copy_stream)


def _fast_cast(module: torch.nn.Module, dtype, device, copy_stream=None, memo=None):
    """Cast a module to dtype/device, equivalent to copy.deepcopy(module).to(dtype, device).

    Avoids the redundant deep-copy of tensor data: each tensor is mapped to a device
    copy in memo, so deepcopy clones only the module structure and the data is copied
    once, straight from the (pinned) source.

    Args:
        module: Source module to cast.
        dtype: Target dtype of the replica's tensors.
        device: Target device of the replica's tensors.
        copy_stream: Stream for the data copies. None copies synchronously on the
            current stream; a stream copies asynchronously (caller synchronizes via
            the recorded event).
        memo: Optional pre-populated deepcopy memo. Entries are kept as-is (e.g.
            shared child wrappers and their tensors); tensors absent from memo are
            cast and added.

    Returns:
        A replica of module with cloned structure and tensors on dtype/device.
    """
    memo = dict(memo) if memo else {}
    pairs = []
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if tensor is None or id(tensor) in memo:
            continue
        dst = torch.empty_like(tensor, dtype=dtype, device=device)
        memo[id(tensor)] = torch.nn.Parameter(dst, requires_grad=tensor.requires_grad) if isinstance(tensor, torch.nn.Parameter) else dst
        pairs.append((dst, tensor))
    replica = copy.deepcopy(module, memo)
    _copy_pairs(pairs, device, copy_stream)
    return replica


class FastAutoWrappedModule(PrefetchMixin, AutoWrappedModule):
    def cast_to(self, module, dtype, device, copy_stream=None):
        return _fast_cast(module, dtype, device, copy_stream)

    def load_from_disk(self, torch_dtype, device, copy_module=False, copy_stream=None):
        module = copy.deepcopy(self.module) if copy_module else self.module
        state_dict, pairs = _load_pairs(self, torch_dtype, device)
        module.load_state_dict(state_dict, assign=True)
        module.to(dtype=torch_dtype, device=device)
        _copy_pairs(pairs, device, copy_stream)
        return module


class FastAutoWrappedNonRecurseModule(PrefetchMixin, AutoWrappedNonRecurseModule):
    def cast_to(self, module, dtype, device, copy_stream=None):
        shared = [s for s in module.modules() if isinstance(s, AutoTorchModule) and s is not module]
        memo = {id(o): o for s in shared for o in [s, *s.parameters(), *s.buffers()]}
        return _fast_cast(module, dtype, device, copy_stream, memo=memo)

    def load_from_disk(self, torch_dtype, device, copy_module=False, copy_stream=None):
        module, shared_ids = self._copy_with_shared_children(self.module) if copy_module else (self.module, None)
        state_dict, pairs = _load_pairs(self, torch_dtype, device)
        detached = self._detach_shared_children(module, shared_ids) if copy_module else []
        try:
            module.load_state_dict(state_dict, assign=True, strict=False)
        finally:
            self._restore_shared_children(detached)
        _copy_pairs(pairs, device, copy_stream)
        return module

    def _prefetch_nbytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in itertools.chain(self.module.parameters(recurse=False), self.module.buffers(recurse=False))
            if t is not None
        )


class FastAutoWrappedLinear(AutoWrappedLinear):
    pass
