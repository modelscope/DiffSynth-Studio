"""Mixin keeping declared tensors' dtype through module-level conversions."""


class DtypeGuardMixin:
    """Keep `dtype_guarded_tensor_names` tensors' dtype through .to()/.half()/.float()/...

    Subclasses MUST implement `dtype_guarded_tensor_names` as a property returning the
    guarded attribute names (dotted paths such as "res_blocks.0.conv1.weight" are
    resolved by traversal); the base prototype raises NotImplementedError. Any
    conversion that would change a guarded tensor's dtype is redone as a device-only
    move; everything else converts as usual. Mix in before the nn.Module base so this
    `_apply` wraps it.
    """

    @property
    def dtype_guarded_tensor_names(self):
        raise NotImplementedError(
            f"{type(self).__name__} has not explicitly declared the tensors to protect "
            "(override `dtype_guarded_tensor_names`)"
        )

    def _resolve_guarded(self, name):
        obj = self
        for part in name.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    def _apply(self, fn, recurse=True):
        # All dtype/device conversions (`to` / `half` / `float` / ...) funnel through
        # `_apply`; wrap `fn` so that a conversion which would change the dtype of a
        # tensor listed in `dtype_guarded_tensor_names` is redone as a device-only move.
        # Everything else converts as usual.
        protected = {id(tensor) for name in self.dtype_guarded_tensor_names
                     if (tensor := self._resolve_guarded(name)) is not None}

        def guard(tensor):
            converted = fn(tensor)
            if id(tensor) in protected and converted.dtype != tensor.dtype:
                return tensor.to(device=converted.device)
            return converted

        return super()._apply(guard, recurse)
