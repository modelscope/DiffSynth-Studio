# comfy-kitchen

[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen#comfy-kitchen) 是 ComfyUI 团队为扩散模型推理开发的算子库。它用 `QuantizedTensor` 表示量化张量，根据张量格式和运行环境选择[可用的量化、反量化和矩阵乘法算子](https://github.com/Comfy-Org/comfy-kitchen#backend-capabilities-matrix)。

DiffSynth-Studio 支持读写 ComfyUI 的 INT8 和 FP8 E4M3 量化权重。加载时，框架根据每层的 `comfy_quant` 标记和缩放因子重建量化张量。

## 安装与环境要求

```bash
python -m pip install comfy-kitchen
```

DiffSynth-Studio 仅在 PyTorch 使用 CUDA 13.0 及以上版本时启用 comfy-kitchen 的 CUDA 后端。其他后端支持的格式见[算子支持表](https://github.com/Comfy-Org/comfy-kitchen#backend-capabilities-matrix)。

## 可选配置

已有 ComfyUI 权重时，加载器会从每层的 `comfy_quant` 标记中读取格式。从浮点权重开始时，按目标工作流需要的格式选择 `method`。

- **INT8** 对应 `int8_tensorwise`。从浮点权重量化时默认开启 ConvRot，对权重和输入做分组旋转，减小极端值对量化范围的影响。
- **FP8** 对应 `float8_e4m3fn`。如果文件中包含输入缩放因子 `input_scale`，推理时会沿用该值。

| `method` | 模型位宽（bit） | 权重 | 激活 | LoRA 训练 |
| --- | :---: | --- | --- | :---: |
| `comfy_kitchen_int8_w8a8` | 8 | INT8 | 动态 INT8 | ✅ |
| `comfy_kitchen_fp8_w8a8` | 8 | FP8 E4M3 | FP8 E4M3 | ✅ |

### 后端参数

使用 INT8 时，DiffSynth-Studio 通过 `QuantizedTensor.from_float` 将 `backend_config_kwargs` 中的缩放和旋转设置传给 `TensorWiseINT8Layout.quantize`。FP8 使用默认的张量级缩放。

| 参数 | 默认值 | 适用方法（`method`） | 含义 |
| --- | --- | --- | --- |
| `per_channel` | `True` | `comfy_kitchen_int8_w8a8` | 是否为每个输出通道单独计算缩放因子 |
| `convrot` | `True` | `comfy_kitchen_int8_w8a8` | 是否启用分组旋转。开启时要求 `per_channel=True` |

用 [`describe_quant_method("comfy_kitchen_int8_w8a8")`](../API_Reference/core/quant.md) 查看完整参数和默认值。量化张量的用法见 [comfy-kitchen 官方指南](https://github.com/Comfy-Org/comfy-kitchen#quantized-tensors)。

## 配置示例

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="comfy_kitchen_int8_w8a8")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
```

[完整推理示例（Z-Image-Turbo）](./overview.md)

## 保存与加载

调用 [`save_quantized_model`](../Pipeline_Usage/Quantization.md) 量化并保存 Z-Image-Turbo 的 DiT。

```python
from diffsynth.core import ModelConfig, QuantizeConfig
from diffsynth.utils.quant.serialization import save_quantized_model

quantize = QuantizeConfig(method="comfy_kitchen_int8_w8a8")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-comfy-int8/dit.safetensors")
```

文件已包含量化配置。在 [Z-Image-Turbo 推理脚本](./overview.md)中，只需用文件路径创建 `dit_config`。

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-comfy-int8/dit.safetensors")
```

如果已有 ComfyUI 权重，先确认 DiffSynth-Studio 支持对应的模型结构和权重命名。对于已注册的模型，直接指定权重文件即可，见 [MiniMax-H3 INT8 推理脚本](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/minimax_h3/model_inference/MiniMax-H3-Int8-ConvRot-FL2VA.py)。若发布者另附模型配置 JSON，请[同时指定权重和配置文件](./overview.md)。

## LoRA 训练

在 [Z-Image-Turbo LoRA 训练脚本](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh)的 `--model_id_with_origin_paths` 行后添加以下参数。

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:comfy_kitchen_int8_w8a8" \
```

## 相关资源

- [comfy-kitchen 量化张量指南](https://github.com/Comfy-Org/comfy-kitchen#quantized-tensors)
- [LTX-2.5 INT8 ConvRot 推理示例](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ltx2/model_inference/LTX-2.5-T2AV-INT8-ConvRot.py)
