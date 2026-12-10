from ..core.loader import load_model, hash_model_file
from ..core.loader.file import load_metadata_from_safetensors
from ..core.vram import AutoWrappedModule
from ..core.quant import QuantizeConfig, MixedQuantizeConfig
from ..core.distributed import install_sequence_parallel, parallel_context
from ..core.distributed.fsdp2 import resolve_block_types
from ..configs import MODEL_CONFIGS, VRAM_MANAGEMENT_MODULE_MAPS, VERSION_CHECKER_MAPS
import importlib, json, torch


class ModelPool:
    def __init__(self):
        self.model = []
        self.model_name = []
        self.model_path = []
        
    def import_model_class(self, model_class):
        split = model_class.rfind(".")
        model_resource, model_class = model_class[:split], model_class[split+1:]
        model_class = importlib.import_module(model_resource).__getattribute__(model_class)
        return model_class
    
    def need_to_enable_vram_management(self, vram_config):
        return vram_config["offload_dtype"] is not None and vram_config["offload_device"] is not None
    
    def fetch_module_map(self, model_class, vram_config):
        if self.need_to_enable_vram_management(vram_config):
            if model_class in VRAM_MANAGEMENT_MODULE_MAPS:
                vram_module_map = VRAM_MANAGEMENT_MODULE_MAPS[model_class] if model_class not in VERSION_CHECKER_MAPS else VERSION_CHECKER_MAPS[model_class]()
                module_map = {self.import_model_class(source): self.import_model_class(target) for source, target in vram_module_map.items()}
            else:
                module_map = {self.import_model_class(model_class): AutoWrappedModule}
        else:
            module_map = None
        return module_map
    
    def should_shard_fsdp(self, model_name, model_class, parallel_config):
        if parallel_config is None or not parallel_config.fsdp_enabled:
            return False
        components = parallel_config.fsdp.components
        if components and model_name not in components:
            return False
        if not resolve_block_types(model_class):
            return False
        return parallel_context.get_fsdp_mesh() is not None

    def load_model_file(self, config, path, vram_config, vram_limit=None, state_dict=None, quantize=None, parallel_config=None, pin_memory=False):
        model_class = self.import_model_class(config["model_class"])
        # Resolve the quant config only after the model class import: a model file may
        # register its own method/backend at import time (e.g. `ideogram4_fp8`), and
        # `QuantizeConfig` looks the method up at construction.
        quantize = self.resolve_quant_config(config, quantize)
        model_config = config.get("extra_kwargs", {})
        if "state_dict_converter" in config:
            state_dict_converter = self.import_model_class(config["state_dict_converter"])
        else:
            state_dict_converter = None
        shard = self.should_shard_fsdp(config["model_name"], model_class, parallel_config)
        if shard and self.need_to_enable_vram_management(vram_config):
            raise ValueError(f"{config['model_name']}: FSDP2 cannot be combined with VRAM management")
        if shard and quantize is not None:
            raise ValueError(f"{config['model_name']}: FSDP2 cannot be combined with quantization")
        module_map = self.fetch_module_map(config["model_class"], vram_config)
        # load_checkpoint_dtype: load every tensor in its checkpoint dtype (no downcast),
        # for models whose guarded tensors must keep their native dtype.
        torch_dtype = None if config.get("load_checkpoint_dtype") else vram_config["computation_dtype"]
        model = load_model(
            model_class, path, model_config,
            torch_dtype,
            vram_config["computation_device"],
            state_dict_converter,
            use_disk_map=True,
            vram_config=vram_config, module_map=module_map, vram_limit=vram_limit,
            state_dict=state_dict,
            quantize=quantize,
            fsdp=shard,
            parallel_config=parallel_config,
            pin_memory=pin_memory,
        )
        install_sequence_parallel(model, parallel_config)
        return model

    def default_vram_config(self):
        vram_config = {
            "offload_dtype": None,
            "offload_device": None,
            "onload_dtype": torch.bfloat16,
            "onload_device": "cpu",
            "preparing_dtype": torch.bfloat16,
            "preparing_device": "cpu",
            "computation_dtype": torch.bfloat16,
            "computation_device": "cpu",
        }
        return vram_config
    
    def resolve_quant_config(self, config, quantize):
        registered = config.get("quant_config")
        if registered is not None:
            if quantize is not None:
                print(f"Warning: `{config.get('model_name')}` is already a pre-quantized checkpoint; ignoring the passed quantize option.")
            registered = dict(registered)
            child_configs = registered.pop("configs", None)
            if child_configs is not None:
                return MixedQuantizeConfig(configs=[QuantizeConfig(**child) for child in child_configs], **registered)
            return QuantizeConfig(**registered)
        return quantize

    def register_metadata_config(self, path):
        if not all(str(p).endswith(".safetensors") for p in (path if isinstance(path, list) else [path])):
            return
        raw = load_metadata_from_safetensors(path).get("diffsynth_model_config")
        if raw is None:
            return
        config = json.loads(raw)
        if any(not config[k].startswith("diffsynth.") for k in ("model_class", "state_dict_converter") if k in config):
            raise ValueError("diffsynth_model_config: model_class/state_dict_converter must be in the diffsynth namespace")
        if all(c["model_hash"] != config["model_hash"] for c in MODEL_CONFIGS):
            MODEL_CONFIGS.append(config)

    def auto_load_model(self, path, vram_config=None, vram_limit=None, clear_parameters=False, state_dict=None, quantize=None, parallel_config=None, pin_memory=False):
        print(f"Loading models from: {json.dumps(path, indent=4)}")
        if vram_config is None:
            vram_config = self.default_vram_config()
        self.register_metadata_config(path)
        model_hash = hash_model_file(path)
        loaded = False
        for config in MODEL_CONFIGS:
            if config["model_hash"] == model_hash:
                model = self.load_model_file(config, path, vram_config, vram_limit=vram_limit, state_dict=state_dict, quantize=quantize, parallel_config=parallel_config, pin_memory=pin_memory)
                if clear_parameters: self.clear_parameters(model)
                self.model.append(model)
                model_name = config["model_name"]
                self.model_name.append(model_name)
                self.model_path.append(path)
                model_info = {"model_name": model_name, "model_class": config["model_class"], "extra_kwargs": config.get("extra_kwargs")}
                print(f"Loaded model: {json.dumps(model_info, indent=4)}")
                loaded = True
        if not loaded:
            raise ValueError(f"Cannot detect the model type. File: {path}. Model hash: {model_hash}")
    
    def fetch_model(self, model_name, index=None):
        fetched_models = []
        fetched_model_paths = []
        for model, model_path, model_name_ in zip(self.model, self.model_path, self.model_name):
            if model_name == model_name_:
                fetched_models.append(model)
                fetched_model_paths.append(model_path)
        if len(fetched_models) == 0:
            print(f"No {model_name} models available. This is not an error.")
            model = None
        elif len(fetched_models) == 1:
            print(f"Using {model_name} from {json.dumps(fetched_model_paths[0], indent=4)}.")
            model = fetched_models[0]
        else:
            if index is None:
                model = fetched_models[0]
                print(f"More than one {model_name} models are loaded: {fetched_model_paths}. Using {model_name} from {json.dumps(fetched_model_paths[0], indent=4)}.")
            elif isinstance(index, int):
                model = fetched_models[:index]
                print(f"More than one {model_name} models are loaded: {fetched_model_paths}. Using {model_name} from {json.dumps(fetched_model_paths[:index], indent=4)}.")
            else:
                model = fetched_models
                print(f"More than one {model_name} models are loaded: {fetched_model_paths}. Using {model_name} from {json.dumps(fetched_model_paths, indent=4)}.")
        return model

    def clear_parameters(self, model: torch.nn.Module):
        for name, module in model.named_children():
            self.clear_parameters(module)
        for name, param in model.named_parameters(recurse=False):
            setattr(model, name, None)
