# `diffsynth.core.vram`: 显存管理

本文档介绍 `diffsynth.core.vram` 中的显存管理底层功能，如果你希望将这些功能用于其他的代码库中，可参考本文档。

## 跳过模型参数初始化

在 `PyTorch` 中加载模型时，模型的参数默认会占用显存或内存并进行参数初始化，而这些参数会在加载预训练权重后被覆盖掉，这导致了冗余的计算。`PyTorch` 中没有提供接口来跳过这些冗余的计算，我们在 `diffsynth.core.vram` 中提供了 `skip_model_initialization` 用于跳过模型参数初始化。

默认的模型加载方式：

```python
from diffsynth.core import load_state_dict
from diffsynth.models.qwen_image_controlnet import QwenImageBlockWiseControlNet

model = QwenImageBlockWiseControlNet() # Slow
path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = load_state_dict(path, device="cpu")
model.load_state_dict(state_dict, assign=True)
```

跳过参数初始化的模型加载方式：

```python
from diffsynth.core import load_state_dict, skip_model_initialization
from diffsynth.models.qwen_image_controlnet import QwenImageBlockWiseControlNet

with skip_model_initialization():
    model = QwenImageBlockWiseControlNet() # Fast
path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = load_state_dict(path, device="cpu")
model.load_state_dict(state_dict, assign=True)
```

在 `DiffSynth-Studio` 中，所有预训练模型都遵循这一加载逻辑。开发者在[接入模型](../../Developer_Guide/Integrating_Your_Model.md)完毕后即可直接以这种方式快速加载模型。

## State Dict 硬盘映射

对于某个模型的预训练权重文件，如果我们只需要读取其中的一组参数，而非全部参数，State Dict 硬盘映射可以加速这一过程。我们在 `diffsynth.core.vram` 中提供了 `DiskMap` 用于按需加载模型参数。

默认的权重加载方式：

```python
from diffsynth.core import load_state_dict

path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = load_state_dict(path, device="cpu") # Slow
print(state_dict["img_in.weight"])
```

使用 `DiskMap` 只加载特定参数：

```python
from diffsynth.core import DiskMap

path = "models/DiffSynth-Studio/Qwen-Image-Blockwise-ControlNet-Canny/model.safetensors"
state_dict = DiskMap(path, device="cpu") # Fast
print(state_dict["img_in.weight"])
```

`DiskMap` 是 `DiffSynth-Studio` 中 Disk Offload 的基本组件，开发者在[配置细粒度显存管理方案](../../Developer_Guide/Enabling_VRAM_management.md)后即可直接启用 Disk Offload。

`DiskMap` 是利用 `.safetensors` 文件的特性实现的功能，因此在使用 `.bin`、`.pth`、`.ckpt` 等二进制文件时，模型的参数是全量加载的，这也导致 Disk Offload 不支持这些格式的文件。**我们不建议开发者继续使用这些格式的文件。**

Tensor 由 `diffsynth.core.vram.safetensors_io` 读取：它用 `pread` 解析文件头部的 JSON，并把需要的 Tensor 复制到归属于返回值的 Buffer 中。与内存映射的读取方式相比：

* 打开权重文件只占用一个文件描述符和几 KB 的头部信息，不会预留与文件等大的虚拟地址空间；
* 调用方释放 Tensor 时内存立即归还，因此不存在库内部缓存，`DiskMap.flush_files` 仅为兼容旧代码而保留，实际不再需要刷新；
* 不同 Layer 之间无需销毁内存映射，因此 Disk Offload 不再需要额外复制、clone Tensor。

较大的 Tensor 会由多个线程并行读取，读取吞吐与内存映射方案相当。如果文件中包含读取器不支持的 dtype（例如打包的 `F4`/`F6`），`DiskMap` 会自动回退到 `safetensors` 库。

## 显存管理可替换模块

在启用 `DiffSynth-Studio` 的显存管理后，模型内部的模块会被替换为 `diffsynth.core.vram.layers` 中的可替换模块，其使用方式详见[细粒度显存管理方案](../../Developer_Guide/Enabling_VRAM_management.md#编写细粒度显存管理方案)。

## DtypeGuardMixin

在 PyTorch 中，`.to()` / `.half()` / `.float()` 等模块级 dtype/device 转换都经由 `nn.Module._apply` 实现——它把转换函数逐一应用到模块（含子模块）的每个 parameter 和 buffer 上。`diffsynth.core.vram.dtype_guard.DtypeGuardMixin` 包装这个转换函数：对声明在 `dtype_guarded_tensor_names` 中的张量，把会改变其 dtype 的转换改写为仅 device 搬运；其余张量照常转换。

子类**必须**以 property 实现 `dtype_guarded_tensor_names`（基类原型直接抛 `NotImplementedError`），返回受保护的属性名；支持点路径（如 `"res_blocks.0.conv1.weight"`，按属性链解析）。mixin 须放在 `nn.Module` 基类之前：

```python
import torch.nn as nn

from diffsynth.core.vram import DtypeGuardMixin

class Router(DtypeGuardMixin, nn.Module):
    @property
    def dtype_guarded_tensor_names(self):
        return ("expert_bias",)
```

受保护集合在每次 `_apply` 调用时计算，因此 `load_state_dict(assign=True)` 替换张量对象后依然正确。整模块均为原生 dtype 的（例如 fp32 的卷积上采样器），可用 property 返回全部 parameter/buffer 名。

## 原生 dtype 保持

有些张量需要全程保持 checkpoint 中的原生 dtype，不被统一的 `torch_dtype`（如 bf16）改变——例如 bf16 模型中按 fp32 设计的模块（上采样器、路由偏置等），或量化层的打包权重与 scale。DiffSynth 通过三层机制实现这一点：

1. **加载保持原 dtype**
   * 量化 checkpoint（`quant_config` 且 `load_prequantized=True`）默认按 checkpoint 原 dtype 加载，DiskMap / unflatten / assign 全程不做 dtype 转换。
   * 非量化 checkpoint 在 `configs/model_configs.py` 的模型条目中声明 `"load_checkpoint_dtype": True`，`ModelPool.load_model_file` 随之传 `torch_dtype=None`，materialize 与 `model.to()` 只做 device 搬运。
2. **VRAM 搬运保持原 dtype**：Fast wrapper 分配/拷贝张量时，`dtype_guarded_tensor_names` 声明的受保护张量按自身 dtype 分配目标副本（`_fast_cast`、`FastAutoWrappedModule.load_from_disk`、`FastAutoWrappedLinear` 的 cast/disk 路径）；量化 wrapper 的搬运全链只做 device 移动（`build_quantized_shell` 的 `compute_dtype` 仅决定 forward 时 dequant 的输出 dtype，不影响打包存储）。
3. **模块级转换由 `DtypeGuardMixin` 接管**：`.to()` / `.half()` / `.float()` 等经 `nn.Module._apply` 的转换，对受保护张量改写为仅 device 搬运，其余张量照常转换。

约定：

* 原生 dtype 模块的输入边界做**无损 upcast**：先保存调用方 dtype，再显式转换到模块的原生计算精度（如 bf16 激活进入 fp32 模块前 `x = x.to(torch.float32)`），输出还原调用方 dtype。参考 `models/vidu_s3_refiner.py` 的 `LatentUpscaler.forward`。
* checkpoint dtype 即权威 dtype，三层机制保证它在加载、搬运、转换中不被改写。

参考实现：`models/vidu_s3_quant.py`（`ViduInt8Linear` / `ViduW4A8Linear` / `GroupedW4A8Linear`）、`models/vidu_s3_dit.py`（`CaptionEmbedding`）、`models/vidu_s3_moe_dit.py`（`Router`）、`models/vidu_s3_refiner.py`（`LatentUpscaler`）。
