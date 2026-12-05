import copy
import itertools

import torch

from .layers import AutoTorchModule, AutoWrappedLinear, AutoWrappedModule, AutoWrappedNonRecurseModule
from .prefetch import PrefetchMixin


def _fast_cast(module: torch.nn.Module, dtype, device, share_children: bool, non_blocking: bool = False):
    shared = [s for s in module.modules() if isinstance(s, AutoTorchModule) and s is not module] if share_children else []
    shared_ids = set()
    for child in shared:
        shared_ids.update(id(t) for t in itertools.chain(child.parameters(), child.buffers()))
    memo = {id(child): child for child in shared}
    for param in module.parameters():
        if param is None or id(param) in shared_ids:
            continue
        memo[id(param)] = torch.nn.Parameter(param.to(dtype=dtype, device=device, non_blocking=non_blocking), requires_grad=param.requires_grad)
    for buffer in module.buffers():
        if buffer is None or id(buffer) in shared_ids:
            continue
        memo[id(buffer)] = buffer.to(dtype=dtype, device=device, non_blocking=non_blocking)
    return copy.deepcopy(module, memo)


class FastAutoWrappedModule(PrefetchMixin, AutoWrappedModule):
    def cast_to(self, module, dtype, device, non_blocking=False):
        return _fast_cast(module, dtype, device, share_children=False, non_blocking=non_blocking)


class FastAutoWrappedNonRecurseModule(PrefetchMixin, AutoWrappedNonRecurseModule):
    def cast_to(self, module, dtype, device, non_blocking=False):
        return _fast_cast(module, dtype, device, share_children=True, non_blocking=non_blocking)

    def _prefetch_nbytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in itertools.chain(self.module.parameters(recurse=False), self.module.buffers(recurse=False))
            if t is not None
        )


class FastAutoWrappedLinear(AutoWrappedLinear):
    pass