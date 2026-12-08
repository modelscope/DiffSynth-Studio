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

from .layers import AutoTorchModule, AutoWrappedLinear, AutoWrappedModule, AutoWrappedNonRecurseModule, AutoWrappedQuantizedModule
from .dtype_guard import DtypeGuardMixin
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

    Tensors named in the module's `dtype_guarded_tensor_names` keep their own dtype
    (same contract as the model-side _apply guard), so the single-copy fast path
    never downcasts guarded native-dtype tensors or packed quantized tensors.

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
    guarded = getattr(module, "dtype_guarded_tensor_names", None)
    protected = {id(t) for n, t in itertools.chain(module.named_parameters(), module.named_buffers())
                 if n in guarded} if guarded else set()
    pairs = []
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if tensor is None or id(tensor) in memo:
            continue
        target_dtype = tensor.dtype if id(tensor) in protected else dtype
        dst = torch.empty_like(tensor, dtype=target_dtype, device=device)
        memo[id(tensor)] = torch.nn.Parameter(dst, requires_grad=tensor.requires_grad) if isinstance(tensor, torch.nn.Parameter) else dst
        pairs.append((dst, tensor))
    replica = copy.deepcopy(module, memo)
    _copy_pairs(pairs, device, copy_stream)
    return replica


class FastAutoWrappedModule(PrefetchMixin, AutoWrappedModule):
    def cast_to(self, module, dtype, device, copy_stream=None):
        return _fast_cast(module, dtype, device, copy_stream)

    def load_from_disk(self, torch_dtype, device, copy_module=False, copy_stream=None):
        if getattr(self.module, "dtype_guarded_tensor_names", None):
            # guarded modules keep their checkpoint dtype; _load_pairs must not downcast
            torch_dtype = None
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


class FastAutoWrappedLinear(PrefetchMixin, DtypeGuardMixin, AutoWrappedLinear):
    """Tensor-level cast already single-copy; the mixin adds prefetch eligibility.

    weight/bias named in the source Linear's `dtype_guarded_tensor_names` keep their
    dtype across cast_to / disk load / module-level .to(), so non-quantized Linears
    can hold native-dtype tensors as well.
    """

    def __init__(self, module, *args, **kwargs):
        super().__init__(module, *args, **kwargs)
        self._guarded_names = tuple(getattr(module, "dtype_guarded_tensor_names", ()))

    @property
    def dtype_guarded_tensor_names(self):
        return self._guarded_names

    def _cast_dtype(self, tensor, dtype):
        name = "weight" if tensor is self.weight else "bias"
        return tensor.dtype if name in self.dtype_guarded_tensor_names else dtype

    def cast_to(self, weight, dtype, device, copy_stream=None):
        dst = torch.empty_like(weight, dtype=self._cast_dtype(weight, dtype), device=device)
        _copy_pairs([(dst, weight)], device, copy_stream)
        return dst

    def _prefetch_replica(self, device, copy_stream):
        # Linear-style computation consumes (weight, bias), not a module.
        if self.disk_offload and self.onload_device == "disk":
            return self.load_from_disk(self.computation_dtype, device, assign=False, copy_stream=copy_stream)
        weight = self.cast_to(self.weight, self.computation_dtype, device, copy_stream=copy_stream)
        bias = None if self.bias is None else self.cast_to(self.bias, self.computation_dtype, device, copy_stream=copy_stream)
        return weight, bias

    @torch._dynamo.disable
    def load_from_disk(self, torch_dtype, device, assign=True, copy_stream=None):
        state_dict, pairs = {}, []
        for name in ("weight", "bias"):
            if getattr(self, name) is None:
                continue
            value = self.disk_map[f"{self.name}.{name}"]
            dtype = value.dtype if name in self.dtype_guarded_tensor_names else torch_dtype
            dst = torch.empty_like(value, dtype=dtype, device=device)
            state_dict[name] = dst
            pairs.append((dst, value))
        if assign:
            self.load_state_dict(state_dict, assign=True)
        _copy_pairs(pairs, device, copy_stream)
        return state_dict["weight"], state_dict.get("bias")


class FastAutoWrappedQuantizedModule(PrefetchMixin, AutoWrappedQuantizedModule):
    """Prefetch for framework-quantized Linears; dtype contract kept by device-only moves.

    Prefetch chaining comes from PrefetchMixin.computation -> base computation().
    """

    def cast_to(self, module, dtype, device, copy_stream=None):
        return _fast_cast(module, None, device, copy_stream)

    @torch._dynamo.disable
    def load_from_disk(self, torch_dtype, device, copy_module=False, copy_stream=None):
        module = self.quantize.build_quantized_shell(self.module, self.computation_dtype, layer_name=self.name)
        prefix = self.name + "."
        subdict = {key: self.disk_map[key] for key in self._disk_required_keys()}
        rebuilt = self.quantize.unflatten_state_dict(subdict, self.metadata or {})
        state = {key[len(prefix):]: value for key, value in rebuilt.items()}
        state_dict, pairs = {}, []
        for key, value in state.items():
            dst = torch.empty_like(value, device=device)
            state_dict[key] = dst
            pairs.append((dst, value))
        module.load_state_dict(state_dict, assign=True)
        module.to(device=device)
        _copy_pairs(pairs, device, copy_stream)
        return module
