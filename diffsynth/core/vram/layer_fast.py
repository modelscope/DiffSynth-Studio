import copy
import itertools

import torch

from .layers import AutoTorchModule, AutoWrappedLinear, AutoWrappedModule, AutoWrappedNonRecurseModule


def _fast_cast(module: torch.nn.Module, dtype, device, share_children: bool):
    shared = [s for s in module.modules() if isinstance(s, AutoTorchModule) and s is not module] if share_children else []
    shared_ids = set()
    for child in shared:
        shared_ids.update(id(t) for t in itertools.chain(child.parameters(), child.buffers()))
    memo = {id(child): child for child in shared}
    for param in module.parameters():
        if param is None or id(param) in shared_ids:
            continue
        memo[id(param)] = torch.nn.Parameter(param.to(dtype=dtype, device=device), requires_grad=param.requires_grad)
    for buffer in module.buffers():
        if buffer is None or id(buffer) in shared_ids:
            continue
        memo[id(buffer)] = buffer.to(dtype=dtype, device=device)
    return copy.deepcopy(module, memo)


class FastAutoWrappedModule(AutoWrappedModule):
    def cast_to(self, module, dtype, device):
        return _fast_cast(module, dtype, device, share_children=False)


class FastAutoWrappedNonRecurseModule(AutoWrappedNonRecurseModule):
    def cast_to(self, module, dtype, device):
        return _fast_cast(module, dtype, device, share_children=True)


class FastAutoWrappedLinear(AutoWrappedLinear):
    def cast_to(self, weight, dtype, device):
        return super().cast_to(weight, dtype, device)
