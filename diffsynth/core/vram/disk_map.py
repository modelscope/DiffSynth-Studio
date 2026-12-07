"""On-demand tensor access for CPU offload and disk offload.

Tensors are read with ``pread`` by :mod:`.safetensors_io`, which keeps no cache,
so ``flush_files`` has nothing to release and reads need no defensive copies.
"""

import weakref

import torch

from ..device import resolve_device
from .safetensors_io import SafetensorsFile, UnsupportedSafetensorsDtype


def _pin_exact(tensor):
    """Pin ``tensor``'s own buffer in place, falling back to a copy when that fails."""
    if tensor.is_pinned() or not torch.cuda.is_available():
        return tensor
    nbytes = tensor.numel() * tensor.element_size()
    try:
        if nbytes > 0 and int(torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0)) == 0:
            weakref.finalize(tensor.untyped_storage(), torch.cuda.cudart().cudaHostUnregister, tensor.data_ptr())
            return tensor
    except Exception:
        pass
    return tensor.pin_memory()


class SafetensorsCompatibleTensor:
    def __init__(self, tensor):
        self.tensor = tensor

    def get_shape(self):
        return list(self.tensor.shape)


class SafetensorsCompatibleBinaryLoader:
    def __init__(self, path, device):
        print("Detected non-safetensors files, which may cause slower loading. It's recommended to convert it to a safetensors file.")
        self.state_dict = torch.load(path, weights_only=True, map_location=device)

    def keys(self):
        return self.state_dict.keys()

    def get_tensor(self, name, dtype=None, device=None):
        param = self.state_dict[name]
        if not isinstance(param, torch.Tensor):
            return param
        dtype = param.dtype if dtype is None else dtype
        device = param.device if device is None else device
        if dtype == param.dtype and device == param.device:
            return param.clone()
        return param.to(dtype=dtype, device=device)

    def get_slice(self, name):
        return SafetensorsCompatibleTensor(self.state_dict[name])

    def close(self):
        self.state_dict = None


class SafetensorsLibraryLoader:
    """Fallback for dtypes unknown to our reader, e.g. packed ``F4``/``F6``."""

    def __init__(self, path, device):
        from safetensors import safe_open
        self.file = safe_open(path, framework="pt", device=str(device))

    def keys(self):
        return self.file.keys()

    def get_tensor(self, name, dtype=None, device=None):
        param = self.file.get_tensor(name)
        if dtype is not None:
            param = param.to(dtype)
        if device is not None:
            param = param.to(device)
        return param.clone() if param.device.type == "cpu" else param

    def get_slice(self, name):
        return self.file.get_slice(name)

    def close(self):
        self.file.__exit__(None, None, None)


class DiskMap:

    def __init__(self, path, device, torch_dtype=None, state_dict_converter=None, buffer_size=10**9, *, pin_memory: bool = False):
        self.path = path if isinstance(path, list) else [path]
        self.device = resolve_device(device)
        self.torch_dtype = torch_dtype
        self.pin_memory = pin_memory
        self.files = [self._open_file(path) for path in self.path]
        self.name_map = {}
        for file_id, file in enumerate(self.files):
            for name in file.keys():
                self.name_map[name] = file_id
        self.rename_dict = self.fetch_rename_dict(state_dict_converter)

    def _open_file(self, path):
        device = "cpu" if self.pin_memory else self.device
        if not path.endswith(".safetensors"):
            return SafetensorsCompatibleBinaryLoader(path, device=device)
        file = SafetensorsFile(path, device=device)
        try:
            for info in file.entries.values():
                info.torch_dtype
        except UnsupportedSafetensorsDtype:
            file.close()
            return SafetensorsLibraryLoader(path, device=device)
        return file

    def flush_files(self):
        """No-op kept for API compatibility: tensors are not cached."""
        pass

    def __getitem__(self, name):
        if self.rename_dict is not None: name = self.rename_dict[name]
        param = self.files[self.name_map[name]].get_tensor(name, dtype=self.torch_dtype)
        if self.pin_memory and isinstance(param, torch.Tensor) and param.device.type == "cpu":
            param = _pin_exact(param)
        return param

    def fetch_rename_dict(self, state_dict_converter):
        if state_dict_converter is None:
            return None
        state_dict = {}
        for file in self.files:
            for name in file.keys():
                state_dict[name] = name
        state_dict = state_dict_converter(state_dict)
        return state_dict

    def close(self):
        for file in self.files:
            file.close()
        self.files = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __len__(self):
        return len(self.rename_dict) if self.rename_dict is not None else len(self.name_map)

    def __iter__(self):
        if self.rename_dict is not None:
            return self.rename_dict.__iter__()
        else:
            return self.name_map.__iter__()

    def __contains__(self, x):
        if self.rename_dict is not None:
            return x in self.rename_dict
        else:
            return x in self.name_map


class SliceDiskMap(DiskMap):
    """DiskMap that reads only a requested row slice of selected keys.

    For keys in ``slices`` (key -> (start, stop) on dim 0) it reads just that row
    range; other keys read full like DiskMap.
    """

    def __init__(self, path, device, slices, torch_dtype=None, state_dict_converter=None, buffer_size=10**9, *, pin_memory: bool = False):
        super().__init__(path, device, torch_dtype=torch_dtype, state_dict_converter=state_dict_converter, buffer_size=buffer_size, pin_memory=pin_memory)
        self.slices = slices

    def __getitem__(self, name):
        if name not in self.slices:
            return super().__getitem__(name)
        renamed = self.rename_dict[name] if self.rename_dict is not None else name
        file = self.files[self.name_map[renamed]]
        start, stop = self.slices[name]
        sl_view = file.get_slice(renamed)
        if hasattr(sl_view, "__getitem__"):
            param = sl_view[start:stop]
        else:  # non-safetensors loader: fall back to full read + slice
            param = file.get_tensor(renamed)[start:stop]
        if self.torch_dtype is not None:
            param = param.to(self.torch_dtype)
        if self.pin_memory and param.device.type == "cpu":
            return _pin_exact(param)
        return param.clone() if param.device.type == "cpu" else param
