import copy
import itertools

import torch

from .layers import AutoTorchModule, AutoWrappedLinear, AutoWrappedModule, AutoWrappedNonRecurseModule
from .prefetch import PrefetchMixin


def _fast_cast(module: torch.nn.Module, dtype, device, share_children: bool, copy_stream=None):
    shared = [s for s in module.modules() if isinstance(s, AutoTorchModule) and s is not module] if share_children else []
    shared_ids = {id(t) for child in shared for t in itertools.chain(child.parameters(), child.buffers())}
    memo = {id(child): child for child in shared}
    pairs = []
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if tensor is None or id(tensor) in shared_ids:
            continue
        dst = torch.empty_like(tensor, dtype=dtype, device=device)
        memo[id(tensor)] = torch.nn.Parameter(dst, requires_grad=tensor.requires_grad) if isinstance(tensor, torch.nn.Parameter) else dst
        pairs.append((dst, tensor))
    replica = copy.deepcopy(module, memo)
    if copy_stream is None:
        for dst, src in pairs:
            dst.copy_(src)
    else:
        # Tensors are allocated on the current stream but copied on copy_stream:
        # wait_stream orders the copy after prior compute that may still read
        # reused blocks; record_stream defers block reuse until the copy completes.
        backend = getattr(torch, torch.device(device).type)
        copy_stream.wait_stream(backend.current_stream())
        with backend.stream(copy_stream):
            for dst, src in pairs:
                dst.copy_(src, non_blocking=True)
                dst.record_stream(copy_stream)
    return replica


class FastAutoWrappedModule(PrefetchMixin, AutoWrappedModule):
    def cast_to(self, module, dtype, device, copy_stream=None):
        return _fast_cast(module, dtype, device, share_children=False, copy_stream=copy_stream)


class FastAutoWrappedNonRecurseModule(PrefetchMixin, AutoWrappedNonRecurseModule):
    def cast_to(self, module, dtype, device, copy_stream=None):
        return _fast_cast(module, dtype, device, share_children=True, copy_stream=copy_stream)

    def _prefetch_nbytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in itertools.chain(self.module.parameters(recurse=False), self.module.buffers(recurse=False))
            if t is not None
        )


class FastAutoWrappedLinear(AutoWrappedLinear):
    pass