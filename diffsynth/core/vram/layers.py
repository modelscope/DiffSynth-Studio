import torch, copy
from typing import Union
from .initialization import skip_model_initialization
from .disk_map import DiskMap
from ..device import parse_device_type, get_device_name, IS_NPU_AVAILABLE


class AutoTorchModule(torch.nn.Module):

    def __init__(
        self,
        offload_dtype: torch.dtype = None,
        offload_device: Union[str, torch.device] = None,
        onload_dtype: torch.dtype = None,
        onload_device: Union[str, torch.device] = None,
        preparing_dtype: torch.dtype = None,
        preparing_device: Union[str, torch.device] = None,
        computation_dtype: torch.dtype = None,
        computation_device: Union[str, torch.device] = None,
        vram_limit: float = None,
    ):
        super().__init__()
        self.set_dtype_and_device(
            offload_dtype,
            offload_device,
            onload_dtype,
            onload_device,
            preparing_dtype,
            preparing_device,
            computation_dtype,
            computation_device,
            vram_limit,
        )
        self.state = 0
        self.name = ""
        self.computation_device_type = parse_device_type(self.computation_device)

    def set_dtype_and_device(
        self,
        offload_dtype: torch.dtype = None,
        offload_device: Union[str, torch.device] = None,
        onload_dtype: torch.dtype = None,
        onload_device: Union[str, torch.device] = None,
        preparing_dtype: torch.dtype = None,
        preparing_device: Union[str, torch.device] = None,
        computation_dtype: torch.dtype = None,
        computation_device: Union[str, torch.device] = None,
        vram_limit: float = None,
    ):
        self.offload_dtype = offload_dtype or computation_dtype
        self.offload_device = offload_device or ("disk" if self.offload_dtype == "disk" else computation_device)
        self.onload_dtype = onload_dtype or computation_dtype
        self.onload_device = onload_device or ("disk" if self.onload_dtype == "disk" else computation_device)
        self.preparing_dtype = preparing_dtype or computation_dtype
        self.preparing_device = preparing_device or ("disk" if self.preparing_dtype == "disk" else computation_device)
        self.computation_dtype = computation_dtype
        self.computation_device = computation_device
        self.vram_limit = vram_limit

    def cast_to(self, weight, dtype, device):
        r = torch.empty_like(weight, dtype=dtype, device=device)
        r.copy_(weight)
        return r

    def check_free_vram(self):
        if self.computation_device_type == "mps":
            allocated = torch.mps.current_allocated_memory()
            recommended_max = torch.mps.recommended_max_memory()
            gpu_mem_state = (recommended_max - allocated, recommended_max)
        else:
            device = self.computation_device if not IS_NPU_AVAILABLE else get_device_name()
            gpu_mem_state = getattr(torch, self.computation_device_type).mem_get_info(device)
        used_memory = (gpu_mem_state[1] - gpu_mem_state[0]) / (1024**3)
        return used_memory < self.vram_limit

    def offload(self):
        if self.state != 0:
            self.to(dtype=self.offload_dtype, device=self.offload_device)
            self.state = 0

    def onload(self):
        if self.state != 1:
            self.to(dtype=self.onload_dtype, device=self.onload_device)
            self.state = 1
            
    def param_name(self, name):
        if self.name == "":
            return name
        else:
            return self.name + "." + name


class AutoWrappedModule(AutoTorchModule):

    def __init__(
        self,
        module: torch.nn.Module,
        offload_dtype: torch.dtype = None,
        offload_device: Union[str, torch.device] = None,
        onload_dtype: torch.dtype = None,
        onload_device: Union[str, torch.device] = None,
        preparing_dtype: torch.dtype = None,
        preparing_device: Union[str, torch.device] = None,
        computation_dtype: torch.dtype = None,
        computation_device: Union[str, torch.device] = None,
        vram_limit: float = None,
        name: str = "",
        disk_map: DiskMap = None,
        **kwargs
    ):
        super().__init__(
            offload_dtype,
            offload_device,
            onload_dtype,
            onload_device,
            preparing_dtype,
            preparing_device,
            computation_dtype,
            computation_device,
            vram_limit,
        )
        self.module = module
        if offload_dtype == "disk":
            self.name = name
            self.disk_map = disk_map
            self.required_params = [name for name, _ in self.module.named_parameters()]
            self.disk_offload = True
        else:
            self.disk_offload = False
            
    @torch._dynamo.disable
    def load_from_disk(self, torch_dtype, device, copy_module=False):
        if copy_module:
            module = copy.deepcopy(self.module)
        else:
            module = self.module
        state_dict = {}
        for name in self.required_params:
            param = self.disk_map[self.param_name(name)]
            param = param.to(dtype=torch_dtype, device=device)
            state_dict[name] = param
        module.load_state_dict(state_dict, assign=True)
        module.to(dtype=torch_dtype, device=device)
        return module
    
    def offload_to_disk(self, model: torch.nn.Module):
        for buf in model.buffers():
            # If there are some parameters are registed in buffers (not in state dict),
            # We cannot offload the model.
            for children in model.children():
                self.offload_to_disk(children)
            break
        else:
            model.to("meta")

    def offload(self):
        # offload / onload / preparing -> offload
        if self.state != 0:
            if self.disk_offload:
                self.offload_to_disk(self.module)
            else:
                self.to(dtype=self.offload_dtype, device=self.offload_device)
            self.state = 0

    def onload(self):
        # offload / onload / preparing -> onload
        if self.state < 1:
            if self.disk_offload and self.onload_device != "disk" and self.offload_device == "disk":
                self.load_from_disk(self.onload_dtype, self.onload_device)
            elif self.onload_device != "disk":
                self.to(dtype=self.onload_dtype, device=self.onload_device)
            self.state = 1
            
    def preparing(self):
        # onload / preparing -> preparing
        if self.state != 2:
            if self.disk_offload and self.preparing_device != "disk" and self.onload_device == "disk":
                self.load_from_disk(self.preparing_dtype, self.preparing_device)
            elif self.preparing_device != "disk":
                self.to(dtype=self.preparing_dtype, device=self.preparing_device)
            self.state = 2

    def cast_to(self, module, dtype, device):
        return copy.deepcopy(module).to(dtype=dtype, device=device)
            
    def computation(self):
        # onload / preparing -> computation (temporary)
        if self.state == 2:
            torch_dtype, device = self.preparing_dtype, self.preparing_device
        else:
            torch_dtype, device = self.onload_dtype, self.onload_device
        if torch_dtype == self.computation_dtype and device == self.computation_device:
            module = self.module
        elif self.disk_offload and device == "disk":
            module = self.load_from_disk(self.computation_dtype, self.computation_device, copy_module=True)
        else:
            module = self.cast_to(self.module, dtype=self.computation_dtype, device=self.computation_device)
        return module

    def forward(self, *args, **kwargs):
        if self.state == 1 and (self.vram_limit is None or self.check_free_vram()):
            self.preparing()
        module = self.computation()
        return module(*args, **kwargs)
    
    def __getattr__(self, name):
        if name in self.__dict__ or name == "module":
            return super().__getattr__(name)
        else:
            return getattr(self.module, name)


class AutoWrappedNonRecurseModule(AutoWrappedModule):

    def __init__(
        self,
        module: torch.nn.Module,
        offload_dtype: torch.dtype = None,
        offload_device: Union[str, torch.device] = None,
        onload_dtype: torch.dtype = None,
        onload_device: Union[str, torch.device] = None,
        preparing_dtype: torch.dtype = None,
        preparing_device: Union[str, torch.device] = None,
        computation_dtype: torch.dtype = None,
        computation_device: Union[str, torch.device] = None,
        vram_limit: float = None,
        name: str = "",
        disk_map: DiskMap = None,
        **kwargs
    ):
        super().__init__(
            module,
            offload_dtype,
            offload_device,
            onload_dtype,
            onload_device,
            preparing_dtype,
            preparing_device,
            computation_dtype,
            computation_device,
            vram_limit,
            name,
            disk_map,
            **kwargs
        )
        if self.disk_offload:
            self.required_params = [name for name, _ in self.module.named_parameters(recurse=False)]
            
    def _copy_with_shared_children(self, module):
        # Child wrappers own their DiskMap and devices; share them instead of copying.
        shared = {id(child): child for child in module.modules() if isinstance(child, AutoTorchModule)}
        return copy.deepcopy(module, shared), set(shared)

    def _detach_shared_children(self, module, shared_ids):
        detached = []
        for parent in list(module.modules()):
            if isinstance(parent, AutoTorchModule):
                continue
            original = parent._modules
            filtered = type(original)(
                (name, child) for name, child in original.items() if id(child) not in shared_ids
            )
            if len(filtered) != len(original):
                parent._modules = filtered
                detached.append((parent, original))
        return detached

    def _restore_shared_children(self, detached):
        for parent, original in detached:
            parent._modules = original

    @torch._dynamo.disable
    def load_from_disk(self, torch_dtype, device, copy_module=False):
        if copy_module:
            module, shared_ids = self._copy_with_shared_children(self.module)
        else:
            module = self.module
        state_dict = {}
        for name in self.required_params:
            param = self.disk_map[self.param_name(name)]
            param = param.to(dtype=torch_dtype, device=device)
            state_dict[name] = param
        if copy_module:
            detached = self._detach_shared_children(module, shared_ids)
            try:
                module.load_state_dict(state_dict, assign=True, strict=False)
            finally:
                self._restore_shared_children(detached)
        else:
            module.load_state_dict(state_dict, assign=True, strict=False)
        return module
    
    def offload_to_disk(self, model: torch.nn.Module):
        for name in self.required_params:
            getattr(self, name).to("meta")
    
    def cast_to(self, module, dtype, device):
        result, shared_ids = self._copy_with_shared_children(module)
        detached = self._detach_shared_children(result, shared_ids)
        try:
            result = result.to(dtype=dtype, device=device)
        finally:
            self._restore_shared_children(detached)
        return result
    
    def __getattr__(self, name):
        if name in self.__dict__ or name == "module":
            return super().__getattr__(name)
        else:
            return getattr(self.module, name)


class LoRAHotLoadMixin:
    def init_lora_hotload(self):
        self.lora_A_weights = []
        self.lora_B_weights = []
        self.lora_merger = None

    def lora_forward(self, x, out):
        if self.lora_merger is None:
            for lora_A, lora_B in zip(self.lora_A_weights, self.lora_B_weights):
                out = out + x @ lora_A.T.to(device=x.device, dtype=x.dtype) @ lora_B.T.to(device=x.device, dtype=x.dtype)
        else:
            lora_output = []
            for lora_A, lora_B in zip(self.lora_A_weights, self.lora_B_weights):
                lora_output.append(x @ lora_A.T @ lora_B.T)
            lora_output = torch.stack(lora_output)
            out = self.lora_merger(out, lora_output)
        return out


class AutoWrappedLinear(torch.nn.Linear, AutoTorchModule, LoRAHotLoadMixin):
    def __init__(
        self,
        module: torch.nn.Linear,
        offload_dtype: torch.dtype = None,
        offload_device: Union[str, torch.device] = None,
        onload_dtype: torch.dtype = None,
        onload_device: Union[str, torch.device] = None,
        preparing_dtype: torch.dtype = None,
        preparing_device: Union[str, torch.device] = None,
        computation_dtype: torch.dtype = None,
        computation_device: Union[str, torch.device] = None,
        vram_limit: float = None,
        name: str = "",
        disk_map: DiskMap = None,
        **kwargs
    ):
        with skip_model_initialization():
            super().__init__(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
            )
        self.set_dtype_and_device(
            offload_dtype,
            offload_device,
            onload_dtype,
            onload_device,
            preparing_dtype,
            preparing_device,
            computation_dtype,
            computation_device,
            vram_limit,
        )
        self.weight = module.weight
        self.bias = module.bias
        self.state = 0
        self.name = name
        self.init_lora_hotload()
        self.enable_fp8 = computation_dtype in [torch.float8_e4m3fn, torch.float8_e4m3fnuz]
        self.computation_device_type = parse_device_type(self.computation_device)
        
        if offload_dtype == "disk":
            self.disk_map = disk_map
            self.disk_offload = True
        else:
            self.disk_offload = False
    
    _rowwise_fp8_supported: dict = {}
    _fp8_unit_scales: dict = {}

    def fp8_linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor = None,
    ) -> torch.Tensor:
        device = input.device
        origin_dtype = input.dtype
        origin_shape = input.shape
        input_2d = input.reshape(-1, origin_shape[-1])
        m, k = input_2d.shape
        n = weight.shape[0]

        # torch._scaled_mm requires CUDA tensors with M, K, N divisible by 16.
        if not input_2d.is_cuda or (m % 16 != 0) or (k % 16 != 0) or (n % 16 != 0):
            return torch.nn.functional.linear(
                input,
                weight.to(dtype=origin_dtype),
                None if bias is None else bias.to(dtype=origin_dtype),
            )

        # Use the maximum finite value defined by the selected FP8 dtype.
        fp8_max = torch.finfo(self.computation_dtype).max
        weight_fp8 = weight if weight.dtype == self.computation_dtype else weight.to(self.computation_dtype)
        if bias is not None:
            bias_arg = bias.to(torch.bfloat16)
            out_dtype = torch.bfloat16
        else:
            bias_arg = None
            out_dtype = origin_dtype if origin_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        rowwise_ok = AutoWrappedLinear._rowwise_fp8_supported.get(device, True)
        if rowwise_ok:
            x_max = torch.max(torch.abs(input_2d), dim=-1, keepdim=True).values
            scale_a = torch.clamp(x_max / fp8_max, min=1e-6).float()
            scale_b = torch.ones((n, 1), dtype=torch.float32, device=device)
            input_fp8 = (input_2d / scale_a).to(self.computation_dtype)
            try:
                result = torch._scaled_mm(
                    input_fp8,
                    weight_fp8.T,
                    scale_a=scale_a,
                    scale_b=scale_b.T,
                    bias=bias_arg,
                    out_dtype=out_dtype,
                )
            except RuntimeError as e:
                if "rowwise" in str(e).lower() or "scaling" in str(e).lower():
                    AutoWrappedLinear._rowwise_fp8_supported[device] = False
                    rowwise_ok = False
                else:
                    raise

        if not rowwise_ok:
            scale_a = (input_2d.abs().amax().float() / fp8_max).clamp(min=1e-6)
            scale_b = AutoWrappedLinear._fp8_unit_scales.get(device)
            if scale_b is None:
                scale_b = torch.ones((), dtype=torch.float32, device=device)
                AutoWrappedLinear._fp8_unit_scales[device] = scale_b
            input_fp8 = (input_2d * (1.0 / scale_a).to(origin_dtype)).to(self.computation_dtype)
            result = torch._scaled_mm(
                input_fp8,
                weight_fp8.T,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=bias_arg,
                out_dtype=out_dtype,
            )

        if result.dtype != origin_dtype:
            result = result.to(origin_dtype)
        new_shape = origin_shape[:-1] + result.shape[-1:]
        return result.reshape(new_shape)
            
    @torch._dynamo.disable
    def load_from_disk(self, torch_dtype, device, assign=True):
        weight = self.disk_map[self.name + ".weight"].to(dtype=torch_dtype, device=device)
        bias = None if self.bias is None else self.disk_map[self.name + ".bias"].to(dtype=torch_dtype, device=device)
        if assign:
            state_dict = {"weight": weight}
            if bias is not None: state_dict["bias"] = bias
            self.load_state_dict(state_dict, assign=True)
        return weight, bias
    
    def offload(self):
        # offload / onload / preparing -> offload
        if self.state != 0:
            if self.disk_offload:
                self.to("meta")
            else:
                self.to(dtype=self.offload_dtype, device=self.offload_device)
            self.state = 0

    def onload(self):
        # offload / onload / preparing -> onload
        if self.state < 1:
            if self.disk_offload and self.onload_device != "disk" and self.offload_device == "disk":
                self.load_from_disk(self.onload_dtype, self.onload_device)
            elif self.onload_device != "disk":
                self.to(dtype=self.onload_dtype, device=self.onload_device)
            self.state = 1
            
    def preparing(self):
        # onload / preparing -> preparing
        if self.state != 2:
            if self.disk_offload and self.preparing_device != "disk" and self.onload_device == "disk":
                self.load_from_disk(self.preparing_dtype, self.preparing_device)
            elif self.preparing_device != "disk":
                self.to(dtype=self.preparing_dtype, device=self.preparing_device)
            self.state = 2
            
    def computation(self):
        # onload / preparing -> computation (temporary)
        if self.state == 2:
            torch_dtype, device = self.preparing_dtype, self.preparing_device
        else:
            torch_dtype, device = self.onload_dtype, self.onload_device
        if torch_dtype == self.computation_dtype and device == self.computation_device:
            weight, bias = self.weight, self.bias
        elif self.disk_offload and device == "disk":
            weight, bias = self.load_from_disk(self.computation_dtype, self.computation_device, assign=False)
        else:
            weight = self.cast_to(self.weight, self.computation_dtype, self.computation_device)
            bias = None if self.bias is None else self.cast_to(self.bias, self.computation_dtype, self.computation_device)
        return weight, bias

    def linear_forward(self, x, weight, bias):
        if self.enable_fp8:
            out = self.fp8_linear(x, weight, bias)
        else:
            out = torch.nn.functional.linear(x, weight, bias)
        return out

    def forward(self, x, *args, **kwargs):
        if self.state == 1 and (self.vram_limit is None or self.check_free_vram()):
            self.preparing()
        weight, bias = self.computation()
        out = self.linear_forward(x, weight, bias)
        if len(self.lora_A_weights) > 0:
            out = self.lora_forward(x, out)
        return out


class AutoWrappedQuantizedModule(torch.nn.Linear, AutoTorchModule, LoRAHotLoadMixin):
    def __init__(
        self,
        module: torch.nn.Module,
        offload_dtype: torch.dtype = None,
        offload_device: Union[str, torch.device] = None,
        onload_dtype: torch.dtype = None,
        onload_device: Union[str, torch.device] = None,
        preparing_dtype: torch.dtype = None,
        preparing_device: Union[str, torch.device] = None,
        computation_dtype: torch.dtype = None,
        computation_device: Union[str, torch.device] = None,
        vram_limit: float = None,
        name: str = "",
        disk_map: DiskMap = None,
        quantize=None,
        metadata: dict = None,
        **kwargs
    ):
        disk_offload = "disk" in (offload_dtype, offload_device, onload_dtype, onload_device)
        if disk_offload and (disk_map is None or quantize is None):
            raise ValueError(
                "Disk offload for quantized layers requires both `disk_map` and `quantize`, "
                "so each layer can rebuild its packed weight and quant state lazily."
            )
        AutoTorchModule.__init__(
            self,
            offload_dtype,
            offload_device,
            onload_dtype,
            onload_device,
            preparing_dtype,
            preparing_device,
            computation_dtype,
            computation_device,
            vram_limit,
        )
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.module = module
        self.name = name
        self.disk_offload = disk_offload
        self.disk_map = disk_map
        self.quantize = quantize
        self.metadata = metadata
        self._required_keys = None
        self.init_lora_hotload()

    def _disk_required_keys(self):
        if self._required_keys is None:
            self._required_keys = [key for key in self.disk_map if key.startswith(self.name + ".")]
        return self._required_keys

    @torch._dynamo.disable
    def _load_from_disk(self, device, target=None):
        module = self.module if target is None else target
        prefix = self.name + "."
        subdict = {key: self.disk_map[key] for key in self._disk_required_keys()}
        rebuilt = self.quantize.unflatten_state_dict(subdict, self.metadata or {})
        state = {key[len(prefix):]: value for key, value in rebuilt.items()}
        module.load_state_dict(state, assign=True)
        module.to(device=device)
        return module

    def _module_device(self):
        tensor = next(self.module.parameters(), None)
        if tensor is None:
            tensor = next(self.module.buffers(), None)
        return tensor.device

    def offload(self):
        if self.state != 0:
            if self.disk_offload:
                self.module = self.quantize.build_quantized_shell(self.module, self.computation_dtype, layer_name=self.name)
            else:
                self.module.to(device=self.offload_device)
            self.state = 0

    def onload(self):
        if self.state < 1:
            if self.disk_offload and self.onload_device != "disk" and self.offload_device == "disk":
                self._load_from_disk(self.onload_device)
            elif self.onload_device != "disk":
                self.module.to(device=self.onload_device)
            self.state = 1

    @torch._dynamo.disable
    def preparing(self):
        if self.state != 2:
            if self.disk_offload and self.preparing_device != "disk" and self.onload_device == "disk":
                self._load_from_disk(self.preparing_device)
            elif self.preparing_device != "disk":
                self.module.to(device=self.preparing_device)
            self.state = 2

    @torch._dynamo.disable
    def computation(self):
        device = self.preparing_device if self.state == 2 else self.onload_device
        if device == self.computation_device:
            return self.module
        if self.disk_offload and device == "disk":
            transient = self.quantize.build_quantized_shell(self.module, self.computation_dtype, layer_name=self.name)
            return self._load_from_disk(self.computation_device, target=transient)
        return copy.deepcopy(self.module).to(device=self.computation_device)

    def forward(self, x, *args, **kwargs):
        if self.state == 1 and (self.vram_limit is None or self.check_free_vram()):
            self.preparing()
        module = self.computation()
        out = module(x, *args, **kwargs)
        if len(self.lora_A_weights) > 0:
            out = self.lora_forward(x, out)
        return out

    def __getattr__(self, name):
        if name in self.__dict__ or name == "module":
            return super().__getattr__(name)
        else:
            return getattr(self.module, name)


def _materialize_root_params_from_disk(model: torch.nn.Module, disk_map: DiskMap):
    for name, param in list(model.named_parameters(recurse=False)):
        if param is None or not param.is_meta or name not in disk_map:
            continue
        model.register_parameter(name, torch.nn.Parameter(disk_map[name], requires_grad=param.requires_grad))
    for name, buffer in list(model.named_buffers(recurse=False)):
        if buffer is None or name not in disk_map:
            continue
        model.register_buffer(name, disk_map[name], persistent=True)


def enable_vram_management_recursively(model: torch.nn.Module, module_map: dict, vram_config: dict, vram_limit=None, name_prefix="", disk_map=None, quantize=None, **kwargs):
    if isinstance(model, AutoWrappedNonRecurseModule):
        model = model.module
    for name, module in model.named_children():
        layer_name = name if name_prefix == "" else name_prefix + "." + name
        if quantize is not None and quantize.is_quantized_linear(module):
            from .layer_fast import FastAutoWrappedQuantizedModule
            module_ = FastAutoWrappedQuantizedModule(module, **vram_config, vram_limit=vram_limit, name=layer_name, disk_map=disk_map, quantize=quantize, **kwargs)
            setattr(model, name, module_)
            continue
        for source_module, target_module in module_map.items():
            if isinstance(module, source_module):
                module_ = target_module(module, **vram_config, vram_limit=vram_limit, name=layer_name, disk_map=disk_map, **kwargs)
                if isinstance(module_, AutoWrappedNonRecurseModule):
                    enable_vram_management_recursively(module_, module_map, vram_config, vram_limit=vram_limit, name_prefix=layer_name, disk_map=disk_map, quantize=quantize, **kwargs)
                setattr(model, name, module_)
                break
        else:
            enable_vram_management_recursively(module, module_map, vram_config, vram_limit=vram_limit, name_prefix=layer_name, disk_map=disk_map, quantize=quantize, **kwargs)


def fill_vram_config(model, vram_config):
    vram_config_ = vram_config.copy()
    vram_config_["onload_dtype"] = vram_config["computation_dtype"]
    vram_config_["onload_device"] = vram_config["computation_device"]
    vram_config_["preparing_dtype"] = vram_config["computation_dtype"]
    vram_config_["preparing_device"] = vram_config["computation_device"]
    for k in vram_config:
        if vram_config[k] != vram_config_[k]:
            print(f"No fine-grained VRAM configuration is provided for {model.__class__.__name__}. [`onload`, `preparing`, `computation`] will be the same state. `vram_config` is set to {vram_config_}")
            break
    return vram_config_


def enable_vram_management(model: torch.nn.Module, module_map: dict, vram_config: dict, vram_limit=None, disk_map=None, quantize=None, **kwargs):
    for source_module, target_module in module_map.items():
        # If no fine-grained VRAM configuration is provided, the entire model will be managed uniformly.
        if isinstance(model, source_module):
            vram_config = fill_vram_config(model, vram_config)
            model = target_module(model, **vram_config, vram_limit=vram_limit, disk_map=disk_map, **kwargs)
            break
    else:
        enable_vram_management_recursively(model, module_map, vram_config, vram_limit=vram_limit, disk_map=disk_map, quantize=quantize, **kwargs)
        if disk_map is not None:
            _materialize_root_params_from_disk(model, disk_map)
    # `vram_management_enabled` is a flag that allows the pipeline to determine whether VRAM management is enabled.
    model.vram_management_enabled = True
    return model
