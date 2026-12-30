# `diffsynth.core.vram`: VRAM Management

This document introduces the underlying VRAM management functionalities in `diffsynth.core.vram`. If you wish to use these functionalities in other codebases, you can refer to this document.

## Skipping Model Parameter Initialization

When loading models in `PyTorch`, model parameters default to occupying VRAM or memory and initializing parameters, but these parameters will be overwritten when loading pretrained weights, leading to redundant computations. `PyTorch` does not provide an interface to skip these redundant computations. We provide `skip_model_initialization` in `diffsynth.core.vram` to skip model parameter initialization.

Default model loading approach:

```python
from diffsynth.core import load_state_dict
from diffsynth.models.qwen_image_controlnet import QwenImageBlockWiseControlNet

model = QwenImageBlockWiseControlNet() # Slow
path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = load_state_dict(path, device="cpu")
model.load_state_dict(state_dict, assign=True)
```

Model loading approach that skips parameter initialization:

```python
from diffsynth.core import load_state_dict, skip_model_initialization
from diffsynth.models.qwen_image_controlnet import QwenImageBlockWiseControlNet

with skip_model_initialization():
    model = QwenImageBlockWiseControlNet() # Fast
path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = load_state_dict(path, device="cpu")
model.load_state_dict(state_dict, assign=True)
```

In `DiffSynth-Studio`, all pretrained models follow this loading logic. After [integrating a model](../../Developer_Guide/Integrating_Your_Model.md), developers can directly load models this way for fast loading.

## State Dict Disk Mapping

When only a subset of parameters from a pretrained weight file is needed rather than all of them, state dict disk mapping speeds up the process. We provide `DiskMap` in `diffsynth.core.vram` for on-demand parameter loading.

Default weight loading approach:

```python
from diffsynth.core import load_state_dict

path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = load_state_dict(path, device="cpu") # Slow
print(state_dict["img_in.weight"])
```

Loading only specific parameters with `DiskMap`:

```python
from diffsynth.core import DiskMap

path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = DiskMap(path, device="cpu") # Fast
print(state_dict["img_in.weight"])
```

`DiskMap` is the fundamental component of Disk Offload in `DiffSynth-Studio`. Developers can enable Disk Offload directly after [configuring a fine-grained VRAM management scheme](../../Developer_Guide/Enabling_VRAM_management.md).

`DiskMap` leverages the properties of `.safetensors` files. With binary formats such as `.bin`, `.pth`, `.ckpt`, parameters are loaded in full, so Disk Offload does not support these formats. **We recommend against continuing to use these formats.**

Tensors are read by `diffsynth.core.vram.safetensors_io`: it parses the header JSON with `pread` and copies the requested tensors into buffers owned by the returned values. Compared with memory-mapped reading:

* Opening a weight file costs only one file descriptor and a few KB of header information, without reserving virtual address space equal to the file size;
* Memory is returned immediately when the caller releases a tensor, so there is no library-internal cache; `DiskMap.flush_files` is kept only for backward compatibility and no longer needs to be called;
* No memory mapping needs to be torn down between layers, so Disk Offload no longer requires extra tensor copies or clones.

Large tensors are read by multiple threads in parallel, with throughput comparable to the memory-mapped approach. If a file contains dtypes unsupported by the reader (e.g. packed `F4`/`F6`), `DiskMap` automatically falls back to the `safetensors` library.

## VRAM-Managed Replaceable Modules

After enabling VRAM management in `DiffSynth-Studio`, modules inside the model are replaced with replaceable modules from `diffsynth.core.vram.layers`. See [fine-grained VRAM management schemes](../../Developer_Guide/Enabling_VRAM_management.md#编写细粒度显存管理方案) for usage.

## DtypeGuardMixin

In PyTorch, module-level dtype/device conversions such as `.to()` / `.half()` / `.float()` are all implemented through `nn.Module._apply` — it applies the conversion function to every parameter and buffer of the module (recursively including submodules). `diffsynth.core.vram.dtype_guard.DtypeGuardMixin` wraps this conversion function: for tensors declared in `dtype_guarded_tensor_names`, a conversion that would change their dtype is redone as a device-only move; everything else converts as usual.

Subclasses **must** implement `dtype_guarded_tensor_names` as a property (the base prototype raises `NotImplementedError`), returning the guarded attribute names; dotted paths such as `"res_blocks.0.conv1.weight"` are resolved by attribute traversal. Mix in before the `nn.Module` base:

```python
import torch.nn as nn

from diffsynth.core.vram import DtypeGuardMixin

class Router(DtypeGuardMixin, nn.Module):
    @property
    def dtype_guarded_tensor_names(self):
        return ("expert_bias",)
```

The protected set is computed on each `_apply` call, so it stays correct after `load_state_dict(assign=True)` replaces tensor objects. For modules whose tensors are all native-dtype (e.g. an fp32 convolutional upsampler), the property can return all parameter/buffer names.

## Native dtype Preservation

Some tensors must keep their checkpoint native dtype end-to-end, unchanged by a uniform `torch_dtype` (e.g. bf16) — for example, modules designed in fp32 inside a bf16 model (upsamplers, routing biases), or packed weights and scales of quantized layers. DiffSynth achieves this with three cooperating layers:

1. **Loading keeps the original dtype**
   * Quantized checkpoints (`quant_config` with `load_prequantized=True`) load in the checkpoint dtype by default; DiskMap / unflatten / assign perform no dtype conversion.
   * For non-quantized checkpoints, declare `"load_checkpoint_dtype": True` in the model entry of `configs/model_configs.py`; `ModelPool.load_model_file` then passes `torch_dtype=None`, so materialize and `model.to()` perform device-only moves.
2. **VRAM transfers keep the original dtype**: when Fast wrappers allocate/copy tensors, guarded tensors declared in `dtype_guarded_tensor_names` are allocated in their own dtype (`_fast_cast`, `FastAutoWrappedModule.load_from_disk`, and the cast/disk paths of `FastAutoWrappedLinear`); quantized wrappers perform device-only moves across the whole chain (`compute_dtype` in `build_quantized_shell` only determines the dequant output dtype at forward time, never the packed storage).
3. **Module-level conversions are handled by `DtypeGuardMixin`**: conversions funneling through `nn.Module._apply` (`.to()` / `.half()` / `.float()`) are redone as device-only moves for guarded tensors, while everything else converts as usual.

Conventions:

* Input boundaries of native-dtype modules perform **lossless upcasts**: save the caller's dtype, then explicitly convert to the module's native computation dtype (e.g. `x = x.to(torch.float32)` before bf16 activations enter an fp32 module), and restore outputs to the caller's dtype. See `LatentUpscaler.forward` in `models/vidu_s3_refiner.py`.
* The checkpoint dtype is the authoritative dtype; the three layers guarantee it is never rewritten during loading, transfer, or conversion.

Reference implementations: `models/vidu_s3_quant.py` (`ViduInt8Linear` / `ViduW4A8Linear` / `GroupedW4A8Linear`), `models/vidu_s3_dit.py` (`CaptionEmbedding`), `models/vidu_s3_moe_dit.py` (`Router`), `models/vidu_s3_refiner.py` (`LatentUpscaler`).
