# 量化概览

量化用更少的比特表示模型权重，减少权重占用的显存。DiffSynth-Studio 支持按组件选择量化方法。例如，可以只量化去噪模型（DiT），让文本编码器和 VAE 保持原精度。

- 如果从 **BF16 或 FP16 权重**开始，可以在加载时量化模型，也可以保存量化权重供下次推理使用。
- 如果已有**预量化权重**，请按文件的量化格式安装对应后端，直接加载预量化权重。

> 量化配置、混合量化、自定义后端、显存管理等详细用法请参考[模型量化使用指南](../Pipeline_Usage/Quantization.md)。

## 选择量化方法

第一次尝试量化时，**推荐从 [EntroPack] 开始**。它允许你在保留浮点计算的同时调整权重的压缩程度，方便在显存占用和生成质量之间取舍。如果还要量化激活（线性层输入），请先查看对应后端的硬件要求。

点击下表中的后端名称，即可查阅对应的使用文档，了解各量化方法的可选配置和示例。

[EntroPack]: ./entropack.md
[bitsandbytes]: ./bitsandbytes.md
[torchao]: ./torchao.md
[comfy-kitchen]: ./comfy_kitchen.md
[DeepGEMM]: ./deep_gemm.md
| 量化后端 | 简介 | <abbr title="is_serializable">可序列化</abbr> | <abbr title="is_differentiable">可微</abbr> | <abbr title="is_compileable">支持 torch.compile</abbr> | <abbr title="requires_calibration">需要校准</abbr> |
| --- | --- | :---: | :---: | :---: | :---: |
| [EntroPack] | 支持无损压缩，也可按目标码率压缩权重并保留浮点计算 | ✅ | ✅ | ✅ | ❌ |
| [bitsandbytes] | 用 NF4 或 FP4 分块存储 4 位权重，保留浮点激活 | ✅ | ✅ | ✅ | ❌ |
| [torchao] | PyTorch 原生量化库，支持 INT4、FP8、MXFP4 和 NVFP4 等格式 | ✅ | ✅ | ✅ | ❌ |
| [comfy-kitchen] | 读写带有 ComfyUI 量化标记的 INT8 和 FP8 权重 | ✅ | ✅ | ✅ | ❌ |
| [DeepGEMM] | 在 NVIDIA SM90 上执行 FP8 矩阵乘法，在 SM100 上还可使用 FP4 | ✅ | ✅ | ✅ | ❌ |

在量化底模上训练 LoRA 时，梯度需要穿过冻结的量化层。各后端页面的「可选配置」表列出了每种方法是否支持 LoRA 训练。

DeepGEMM 和 0.1.10 之前的 [EntroPack](./entropack.md) 通过**断图**支持 `torch.compile`。从 0.1.10 起，EntroPack 的压缩线性层支持整图编译。

## 在加载时量化模型

下面只量化 [Z-Image-Turbo](../Model_Details/Z-Image.md) 的 DiT。请在支持 BF16 的 CUDA 设备上安装 [DiffSynth-Studio](../Pipeline_Usage/Setup.md) 和所选后端。本例使用 [EntroPack](./entropack.md)。

从后端页面的「可选配置」表中选取一个 `method`，用它创建 `QuantizeConfig`，再将配置传给 DiT 的 `ModelConfig`。加载器会先将浮点权重读入内存，再量化 DiT。文本编码器和 VAE 保持 BF16 精度，原始文件保持不变。

```python
import torch
from diffsynth.core import ModelConfig, QuantizeConfig
from diffsynth.pipelines.z_image import ZImagePipeline

model_id = "Tongyi-MAI/Z-Image-Turbo"
quantize = QuantizeConfig(method="entropack_lossy_quant")
dit_config = ModelConfig(
    model_id=model_id,
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)

pipe = ZImagePipeline.from_pretrained(
    device="cuda",
    torch_dtype=torch.bfloat16,
    model_configs=[
        dit_config,
        ModelConfig(model_id=model_id, origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id=model_id, origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id=model_id, origin_file_pattern="tokenizer/"),
)

image = pipe(prompt="晨光下的青花瓷茶壶，静物摄影", seed=42, height=512, width=512)
image.save("z-image-online.png")
```

要调整压缩程度，参见 [EntroPack 的配置示例](./entropack.md)。要给文本编码器选择另一种方法，或让部分线性层保留原精度，参见[模型量化使用指南](../Pipeline_Usage/Quantization.md)中的「QuantizeConfig 详解」。

## 加载预量化权重

使用预量化文件可以省去加载和量化原始浮点权重的步骤。以下示例需要支持 BF16 的 CUDA 设备、[DiffSynth-Studio](../Pipeline_Usage/Setup.md) 和 [EntroPack](./entropack.md)。

这里从 `DiffSynth-Studio/EntroPackPreQuants` 加载 Z-Image-Turbo 的 DiT，目标码率为每个参数 4 比特（4 bpp）。用 `origin_config_file` 指定配套的 JSON 文件，加载器会从中读取量化方法，无需再传入 `quantize`。

```python
import torch
from diffsynth.core import ModelConfig
from diffsynth.pipelines.z_image import ZImagePipeline

model_id = "Tongyi-MAI/Z-Image-Turbo"
dit_config = ModelConfig(
    model_id="DiffSynth-Studio/EntroPackPreQuants",
    origin_file_pattern="models/Z-Image-Turbo/dit_4bpp.safetensors",
    origin_config_file="models/Z-Image-Turbo/dit_4bpp.json",
)

pipe = ZImagePipeline.from_pretrained(
    device="cuda",
    torch_dtype=torch.bfloat16,
    model_configs=[
        dit_config,
        ModelConfig(model_id=model_id, origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id=model_id, origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id=model_id, origin_file_pattern="tokenizer/"),
)

image = pipe(prompt="晨光下的青花瓷茶壶，静物摄影", seed=42, height=512, width=512)
image.save("z-image-prequantized.png")
```

如果文件已下载到本地，用 `ModelConfig` 的 `path` 和 `config_file` 分别指定权重文件和 JSON 配置文件。

## 保存并复用自己的量化权重

如果经常使用同一份量化配置，可以在单独的脚本中把 DiT 的 `ModelConfig` 传给 [`save_quantized_model`](../Pipeline_Usage/Quantization.md)。它会从原始权重加载并量化 DiT，无需创建完整的 Pipeline。请选用未占用的输出路径。

```python
from diffsynth.core import ModelConfig, QuantizeConfig
from diffsynth.utils.quant.serialization import save_quantized_model

quantize = QuantizeConfig(method="entropack_lossy_quant")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-entropack/dit.safetensors")
```

文件已包含量化配置。在 Z-Image-Turbo 推理脚本中，只需用文件路径创建 `dit_config`。

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-entropack/dit.safetensors")
```
