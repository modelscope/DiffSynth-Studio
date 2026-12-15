# EntroPack

[EntroPack](https://entropackdoc.readthedocs.io/zh-cn/latest/) 是面向 PyTorch 的张量压缩库，支持无损压缩和有损压缩。无损压缩可以逐位还原原始张量。有损压缩结合格量化与熵编码，允许用小数指定每个参数的目标平均比特数（bits per parameter，bpp）。

DiffSynth-Studio 使用 EntroPack 的压缩线性层，将权重的存储码率和计算精度分开设置。例如，可以把权重的目标码率设为 5.5 bpp，在计算时解码为 BF16，再与 BF16 输入做矩阵乘法。

## 安装与环境要求

[DiffSynth-Studio](../Pipeline_Usage/Setup.md) 已包含 `entropack>=0.1.7`。使用 GPU 加速需要 CUDA 版 PyTorch 2.10 及以上。按 PyTorch 对应的 CUDA 版本安装 CuPy 依赖。

```bash
# CUDA 12
python -m pip install "entropack[cuda12]"
```

```bash
# CUDA 13
python -m pip install "entropack[cuda13]"
```

INT8 计算要求 CUDA 计算能力 8.0 及以上，FP8 计算要求 8.9 及以上。

EntroPack 从 0.1.10 起原生支持压缩线性层的整图编译。使用 0.1.7 至 0.1.9 时，DiffSynth-Studio 会在压缩线性层处断图，请保留 `torch.compile` 的默认设置 `fullgraph=False`。

## 可选配置

第一次使用时，建议将 `QuantizeConfig` 的 `method` 设为 `entropack_lossy_quant`。它默认以 4 bpp 为目标压缩权重，激活保持原精度。

- 需要**无损压缩**时，BF16 权重可以用 DFloat11，Tile-ANS 还支持 FP16 和 FP32 等类型。压缩后的大小取决于权重分布。
- 要**同时量化权重和激活**，可以选择 INT8 或 FP8。带 `_raw` 后缀的方法直接存储 8 位量化值，省去额外的编码和解码。其余 INT8 和 FP8 方法可以进一步压缩权重。

| `method` | 模型位宽（bit） | 权重 | 激活 | LoRA 训练 |
| --- | :---: | --- | --- | :---: |
| `entropack_lossy_quant` | [0.001, 11] | 浮点权重，按目标码率压缩 | 原精度 | ✅ |
| `entropack_lossless_df11` | 不固定 | BF16，DFloat11 无损压缩 | 原精度 | ✅ |
| `entropack_lossless_tile_ans` | 不固定 | 多种类型，Tile-ANS 无损压缩 | 原精度 | ✅ |
| `entropack_lossy_quant_int8` | [0.001, 8) | INT8，按目标码率压缩 | INT8 | ✅ |
| `entropack_lossy_quant_int8_raw` | 8 | INT8，直接存储 | INT8 | ✅ |
| `entropack_lossy_quant_fp8` | [0.001, 8) | FP8，按目标码率压缩 | FP8 E4M3 | ✅ |
| `entropack_lossy_quant_fp8_raw` | 8 | FP8，直接存储 | FP8 E4M3 | ✅ |

### 后端参数

DiffSynth-Studio 将 `backend_config_kwargs` 中的目标码率和逐行率失真优化（RDO）参数传给 [`EntroPackLossyConfig`](https://entropackdoc.readthedocs.io/zh-cn/latest/Usage/Configuration.html#entropacklossyconfig)。使用 INT8 时，`use_convrot` 会直接传给 [`CompressedINT8Linear.from_linear`](https://entropackdoc.readthedocs.io/zh-cn/latest/Usage/Linear-layers.html#int8-convrot)。

| 参数 | 默认值 | 适用方法（`method`） | 含义 |
| --- | --- | --- | --- |
| `target_bpp` | `4.0` | `entropack_lossy_quant`<br>`entropack_lossy_quant_int8`<br>`entropack_lossy_quant_fp8` | 每个参数的目标平均比特数。调低能节省空间，调高通常能保留更多细节 |
| `row_rdo_iterations` | `0` | `entropack_lossy_quant`<br>`entropack_lossy_quant_int8`<br>`entropack_lossy_quant_fp8` | RDO 迭代轮数。`0` 关闭，`1` 至 `8` 开启。在相同目标码率下，开启 RDO 会增加编码耗时，可小幅提高量化精度 |
| `row_rdo_candidates` | `5` | `entropack_lossy_quant`<br>`entropack_lossy_quant_int8`<br>`entropack_lossy_quant_fp8` | 开启 RDO 后，每行比较的候选量化尺度数量。取值为正整数，候选越多，编码越耗时 |
| `use_convrot` | `True` | `entropack_lossy_quant_int8`<br>`entropack_lossy_quant_int8_raw` | 是否对权重和输入做分组旋转，减小极端值的影响 |

`entropack_lossy_quant` 支持 `0.001 <= target_bpp <= 11`。压缩 INT8 或 FP8 权重时，`target_bpp` 必须小于 `8`，下限仍为 `0.001`。

用 [`describe_quant_method("entropack_lossy_quant")`](../API_Reference/core/quant.md) 查看完整参数和默认值。压缩参数的含义见 [EntroPack 配置指南](https://entropackdoc.readthedocs.io/zh-cn/latest/Usage/Configuration.html)。

## 配置示例

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(
    method="entropack_lossy_quant",
    backend_config_kwargs={"target_bpp": 5.5},
)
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

quantize = QuantizeConfig(
    method="entropack_lossy_quant",
    backend_config_kwargs={"target_bpp": 5.5},
)
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-entropack-5.5bpp/dit.safetensors")
```

文件已包含量化配置。在 [Z-Image-Turbo 推理脚本](./overview.md)中，只需用文件路径创建 `dit_config`。

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-entropack-5.5bpp/dit.safetensors")
```

如果使用[已发布的预量化权重](./overview.md)，请选择配套的权重和 JSON 文件。例如，6 bpp 的 DiT 对应 `dit_6bpp.safetensors` 和 `dit_6bpp.json`。其他码率见 [Z-Image-Turbo 预量化示例](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_inference/Z-Image-Turbo-EntroPack.py)。

## LoRA 训练

在 [Z-Image-Turbo LoRA 训练脚本](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh)的 `--model_id_with_origin_paths` 行后添加以下参数。

```bash
  --quant_options '{
    "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors": {
      "method": "entropack_lossy_quant",
      "backend_config_kwargs": {"target_bpp": 5.5}
    }
  }' \
```

## 相关资源

- [EntroPack 快速上手](https://entropackdoc.readthedocs.io/zh-cn/latest/Usage/Quick-start.html)
- [EntroPack 量化模型合集](https://www.modelscope.cn/collections/DiffSynth-Studio/EntroPack-Quantized-Models)
- [使用 EntroPack 训练 Z-Image-Turbo LoRA 的示例](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/special/quant_training/Z-Image-Turbo-entropack_lossy_quant.sh)
