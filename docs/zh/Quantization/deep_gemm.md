# DeepGEMM

[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM#deepgemm) 是 DeepSeek 开源的 GPU 矩阵乘法库，为 NVIDIA Hopper 和 Blackwell 架构提供低精度矩阵乘法内核。它将矩阵分块，每块使用独立的缩放因子，以适应不同数据块之间的数值范围差异。

DiffSynth-Studio 在加载时按块量化线性层的权重，在每次前向计算时按 token 量化输入。DeepGEMM 用 FP8 或 FP4 执行矩阵乘法，输出 BF16 结果。

## 安装与环境要求

DiffSynth-Studio 的 DeepGEMM 后端支持 NVIDIA SM90 和 SM100。从源码安装 DeepGEMM 需要 CUDA Toolkit 12.9 及以上、`nvcc` 和支持 C++20 `<format>` 的编译器。

```bash
git clone --recursive https://github.com/deepseek-ai/DeepGEMM
cd DeepGEMM
./install.sh
```

使用 `torch.compile` 时，DiffSynth-Studio 会在 DeepGEMM 的 FP8 和 FP4 线性层处断图，在图外调用矩阵乘法内核。调用 `pipe.compile_pipeline()` 时请保留默认的 `fullgraph=False`。

## 可选配置

方法名中的 W 和 A 分别表示权重和激活的位宽。在 SM100 上，W4A8 和 W4A4 都用 FP4 存储权重。想保留更高的激活精度时，选 W4A8。

| `method` | 模型位宽（bit） | 权重 | 激活 | 支持的 GPU | LoRA 训练 |
| --- | :---: | --- | --- | --- | :---: |
| `deep_gemm_fp8_w8a8` | 8 | FP8 E4M3 | FP8 | SM90、SM100 | ✅ |
| `deep_gemm_fp4_w4a8` | 4 | FP4 E2M1 | FP8 | SM100 | ✅ |
| `deep_gemm_fp4_w4a4` | 4 | FP4 E2M1 | FP4 | SM100 | ✅ |

### 后端参数

DeepGEMM 的[分块大小](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md#11-quantization-recipe)和激活格式由 `method` 决定，无需设置 `backend_config_kwargs`。

## 配置示例

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="deep_gemm_fp8_w8a8")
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

quantize = QuantizeConfig(method="deep_gemm_fp8_w8a8")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-deepgemm-w8a8/dit.safetensors")
```

文件已包含量化配置。在 [Z-Image-Turbo 推理脚本](./overview.md)中，只需用文件路径创建 `dit_config`。

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-deepgemm-w8a8/dit.safetensors")
```

## LoRA 训练

在 [Z-Image-Turbo LoRA 训练脚本](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh)的 `--model_id_with_origin_paths` 行后添加以下参数。

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:deep_gemm_fp8_w8a8" \
```

## 相关资源

- [DeepGEMM 快速上手](https://github.com/deepseek-ai/DeepGEMM#quick-start)
- [DeepGEMM 矩阵乘法接口](https://github.com/deepseek-ai/DeepGEMM#interfaces)
