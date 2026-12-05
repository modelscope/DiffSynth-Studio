from safetensors import safe_open
import torch, os, weakref, threading

from ..device import resolve_device


def _pin_exact(tensor):
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0 or not torch.cuda.is_available():
        return tensor.pin_memory()
    out = tensor.clone()
    if int(torch.cuda.cudart().cudaHostRegister(out.data_ptr(), nbytes, 0)) == 0:
        weakref.finalize(out.untyped_storage(), torch.cuda.cudart().cudaHostUnregister, out.data_ptr())
        return out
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
    
    def get_tensor(self, name):
        return self.state_dict[name]
    
    def get_slice(self, name):
        return SafetensorsCompatibleTensor(self.state_dict[name])


class DiskMap:

    def __init__(self, path, device, torch_dtype=None, state_dict_converter=None, buffer_size=10**9, *, pin_memory: bool = False):
        self.path = path if isinstance(path, list) else [path]
        self.device = resolve_device(device)
        self.torch_dtype = torch_dtype
        self.pin_memory = pin_memory
        # Guards num_params/flush_files: a background prefetch worker may read
        # concurrently with a main-thread synchronous fallback read.
        self._lock = threading.Lock()
        if os.environ.get('DIFFSYNTH_DISK_MAP_BUFFER_SIZE') is not None:
            self.buffer_size = int(os.environ.get('DIFFSYNTH_DISK_MAP_BUFFER_SIZE'))
        else:
            self.buffer_size = buffer_size
        self.files = []
        self.flush_files()
        self.name_map = {}
        for file_id, file in enumerate(self.files):
            for name in file.keys():
                self.name_map[name] = file_id
        self.rename_dict = self.fetch_rename_dict(state_dict_converter)

    def flush_files(self):
        # pin_memory requires CPU tensors; read via CPU handles so the pin path
        # engages even when the map's target device is GPU (disk offload).
        device = "cpu" if self.pin_memory else str(self.device)
        if len(self.files) == 0:
            for path in self.path:
                if path.endswith(".safetensors"):
                    self.files.append(safe_open(path, framework="pt", device=device))
                else:
                    self.files.append(SafetensorsCompatibleBinaryLoader(path, device=self.device))
        else:
            for i, path in enumerate(self.path):
                if path.endswith(".safetensors"):
                    self.files[i] = safe_open(path, framework="pt", device=device)
        self.num_params = 0

    def __getitem__(self, name):
        if self.rename_dict is not None: name = self.rename_dict[name]
        file_id = self.name_map[name]
        param = self.files[file_id].get_tensor(name)
        if self.pin_memory and isinstance(param, torch.Tensor) and param.device.type == "cpu":
            if self.torch_dtype is not None and param.dtype != self.torch_dtype:
                param = param.to(self.torch_dtype)
            param = _pin_exact(param)
        else:
            if self.torch_dtype is not None and isinstance(param, torch.Tensor):
                param = param.to(self.torch_dtype)
            if isinstance(param, torch.Tensor) and param.device.type == "cpu":
                param = param.clone()
        with self._lock:
            if isinstance(param, torch.Tensor):
                self.num_params += param.numel()
            if self.num_params > self.buffer_size:
                self.flush_files()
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

    Generic partial-read tool: for keys in ``slices`` (key -> (start, stop) on dim 0)
    it reads just that row range via safetensors get_slice (less I/O); other keys
    read full like DiskMap. The slice map is caller-supplied — EP head-row sharding
    is one consumer, but any partial-read use fits.
    """

    def __init__(self, path, device, slices, torch_dtype=None, state_dict_converter=None, buffer_size=10**9, *, pin_memory: bool = False):
        super().__init__(path, device, torch_dtype=torch_dtype, state_dict_converter=state_dict_converter, buffer_size=buffer_size, pin_memory=pin_memory)
        self.slices = slices

    def __getitem__(self, name):
        if name not in self.slices:
            return super().__getitem__(name)
        renamed = self.rename_dict[name] if self.rename_dict is not None else name
        file_id = self.name_map[renamed]
        start, stop = self.slices[name]
        sl_view = self.files[file_id].get_slice(renamed)
        if hasattr(sl_view, "__getitem__"):
            param = sl_view[start:stop]
        else:  # non-safetensors loader: fall back to full read + slice
            param = self.files[file_id].get_tensor(renamed)[start:stop]
        if self.pin_memory and isinstance(param, torch.Tensor) and param.device.type == "cpu":
            if self.torch_dtype is not None and param.dtype != self.torch_dtype:
                param = param.to(self.torch_dtype)
            param = _pin_exact(param)
        else:
            if self.torch_dtype is not None and isinstance(param, torch.Tensor):
                param = param.to(self.torch_dtype)
            if isinstance(param, torch.Tensor) and param.device.type == "cpu":
                param = param.clone()
        with self._lock:
            if isinstance(param, torch.Tensor):
                self.num_params += param.numel()
            if self.num_params > self.buffer_size:
                self.flush_files()
        return param
