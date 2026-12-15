# torchao

[torchao](https://docs.pytorch.org/ao/0.18/) 是 PyTorch 原生的模型优化库，为训练和推理提供低精度数据类型、量化和稀疏化工具。它通过 `torch.Tensor` 的子类将低精度权重和缩放因子封装在一起。量化后的线性层可以沿用 PyTorch 的计算接口，也可以配合 `torch.compile` 使用。

DiffSynth-Studio 通过 torchao 的 `quantize_` 接口转换选中的线性层。除了 INT8、INT4 和 FP8，还支持 MXFP8、MXFP4 和 NVFP4 等分块缩放格式。这些格式将相邻元素分成小组，每组使用独立的缩放因子，便于表示数值范围差异较大的权重和激活。

## 安装与环境要求

安装与 PyTorch 版本兼容的 torchao。

```bash
python -m pip install "torchao>=0.16"
```

以 torchao 0.18 和 NVIDIA 显卡为例。

- `torchao_fp8_w8a8` 需要计算能力 8.9 及以上。MXFP8、MXFP4 和 `torchao_nvfp4_w4a4` 需要 10.0（SM100）及以上。
- 两种 INT4 方法的默认打包格式都需要 `mslk>=1.0.0`。如果未安装 mslk，在计算能力 8.0 及以上的显卡上可以使用 W4A16 的 TinyGEMM 配置。

## 可选配置

方法名中的 W 和 A 分别表示权重和激活的位宽。相同位宽可以对应不同的数值格式，例如 `torchao_int4_w4a8` 使用 INT4 权重和 FP8 激活。

- 以 `a16` 结尾的方法**只量化权重**，保留输入的浮点精度。第一次使用可以从 `torchao_int8_w8a16` 开始。
- 以 `a8` 或 `a4` 结尾的方法**同时量化权重和激活**。每次前向计算时，torchao 会根据当前输入的数值范围动态量化激活。

| `method` | 模型位宽（bit） | 权重 | 激活 | LoRA 训练 |
| --- | :---: | --- | --- | :---: |
| `torchao_int8_w8a16` | 8 | INT8 | 原精度 | ✅ |
| `torchao_fp8_w8a16` | 8 | FP8 | 原精度 | ✅ |
| `torchao_int4_w4a16` | 4 | INT4 | 原精度 | ❌ |
| `torchao_nvfp4_w4a16` | 4 | NVFP4 | 原精度 | ✅ |
| `torchao_int8_w8a8` | 8 | INT8 | INT8 | ❌ |
| `torchao_fp8_w8a8` | 8 | FP8 | FP8 | ❌ |
| `torchao_int4_w4a8` | 4 | INT4 | FP8 | ❌ |
| `torchao_mxfp8_w8a8` | 8 | MXFP8 | MXFP8 | ❌ |
| `torchao_mxfp4_w4a4` | 4 | MXFP4 | MXFP4 | ❌ |
| `torchao_nvfp4_w4a4` | 4 | NVFP4 | NVFP4 | ❌ |

### 后端参数

DiffSynth-Studio 将 `backend_config_kwargs` 传给 `method` 对应的配置类，再调用 [`torchao.quantization.quantize_`](https://docs.pytorch.org/ao/0.18/api_reference/generated/torchao.quantization.quantize_.html) 量化线性层。例如，`torchao_int4_w4a16` 的参数会传给 [`Int4WeightOnlyConfig`](https://docs.pytorch.org/ao/0.18/api_reference/generated/torchao.quantization.Int4WeightOnlyConfig.html)。

| 参数 | 默认值 | 适用方法（`method`） | 含义 |
| --- | --- | --- | --- |
| `group_size` | `128` | `torchao_int4_w4a16` | 每组的权重数，可选 `32`、`64`、`128`、`256`。输入维度不能被组大小整除的层会保留原精度 |
| `int4_packing_format` | `"plain"` | `torchao_int4_w4a16` | 权重的打包格式。使用 TinyGEMM 时设为 `"tile_packed_to_4d"` |
| `int4_packing_format` | `"preshuffled"` | `torchao_int4_w4a8` | 权重的打包格式，可选 `"preshuffled"` 或 `"plain"` |

用 [`describe_quant_method("torchao_fp8_w8a16")`](../API_Reference/core/quant.md) 查看完整参数和默认值。参数含义见 [torchao 量化配置参考](https://docs.pytorch.org/ao/0.18/api_reference/api_ref_quantization.html)和 [MX 格式配置](https://docs.pytorch.org/ao/0.18/api_reference/generated/torchao.prototype.mx_formats.MXDynamicActivationMXWeightConfig.html)。

## 配置示例

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="torchao_fp8_w8a16")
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

quantize = QuantizeConfig(method="torchao_fp8_w8a16")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-torchao-fp8/dit.safetensors")
```

文件已包含量化配置。在 [Z-Image-Turbo 推理脚本](./overview.md)中，只需用文件路径创建 `dit_config`。

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-torchao-fp8/dit.safetensors")
```

分发权重时，请保留原始 `.safetensors` 文件。只复制张量会丢失 torchao 用于恢复打包格式的元数据。

## LoRA 训练

在 [Z-Image-Turbo LoRA 训练脚本](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh)的 `--model_id_with_origin_paths` 行后添加以下参数。

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:torchao_fp8_w8a16" \
```

## 相关资源

- [TorchAO 量化 API](https://docs.pytorch.org/ao/stable/index.html)
