# bitsandbytes

[bitsandbytes](https://huggingface.co/docs/bitsandbytes/en/index) 为 PyTorch 提供低比特线性层和优化器。它的 `Linear4bit` 将权重分成小块，为每块单独计算缩放因子，再用 NF4 或 FP4 编码。bitsandbytes 还支持对缩放因子做二次量化，进一步减少存储开销。

DiffSynth-Studio 使用 bitsandbytes 的 4 位线性层压缩权重，激活保留浮点精度。

## 安装与环境要求

本文的 Z-Image-Turbo 示例需要支持 BF16 的 CUDA 设备。

```bash
python -m pip install bitsandbytes
```

## 可选配置

从浮点权重开始时，建议先试 NF4（NormalFloat 4）。它的 16 个取值按正态分布设计，适合分布接近正态分布的权重。如果下游工具要求 bitsandbytes 的 4 位浮点格式，选择 FP4。

| `method` | 模型位宽（bit） | 权重 | 激活 | LoRA 训练 |
| --- | :---: | --- | --- | :---: |
| `bitsandbytes_nf4` | 4 | NF4 | 原精度 | ✅ |
| `bitsandbytes_fp4` | 4 | FP4 | 原精度 | ✅ |

### 后端参数

NF4 和 FP4 都可以通过 `backend_config_kwargs` 调整分块和二次量化。DiffSynth-Studio 将 `blocksize` 传给 [`Params4bit`](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit#bitsandbytes.nn.Params4bit)，将 `compress_statistics` 同时传给 `Params4bit` 和 [`Linear4bit`](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit#bitsandbytes.nn.Linear4bit)。

| 参数 | 默认值 | 适用方法（`method`） | 含义 |
| --- | --- | --- | --- |
| `blocksize` | `None` | `bitsandbytes_nf4`<br>`bitsandbytes_fp4` | 每块的权重数。默认由 bitsandbytes 选择。块越小，需要保存的缩放因子越多 |
| `compress_statistics` | `True` | `bitsandbytes_nf4`<br>`bitsandbytes_fp4` | 是否对每块的缩放因子做二次量化。关闭后，缩放因子会占用更多空间 |

用 [`describe_quant_method("bitsandbytes_nf4")`](../API_Reference/core/quant.md) 查看完整参数和默认值。参数含义见 [bitsandbytes 的 4 位量化文档](https://huggingface.co/docs/bitsandbytes/en/reference/functional#bitsandbytes.functional.quantize_4bit)。

## 配置示例

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="bitsandbytes_nf4")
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

quantize = QuantizeConfig(method="bitsandbytes_nf4")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-nf4/dit.safetensors")
```

文件已包含量化配置。在 [Z-Image-Turbo 推理脚本](./overview.md)中，只需用文件路径创建 `dit_config`。

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-nf4/dit.safetensors")
```

## LoRA 训练

在 [Z-Image-Turbo LoRA 训练脚本](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh)的 `--model_id_with_origin_paths` 行后添加以下参数。

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:bitsandbytes_nf4" \
```

## 相关资源

- [bitsandbytes 4 位量化 API](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit)
- [使用 NF4 训练 Z-Image-Turbo LoRA 的示例](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/special/quant_training/Z-Image-Turbo-bitsandbytes_nf4.sh)
