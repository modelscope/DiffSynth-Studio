# DeepGEMM

[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM#deepgemm) is DeepSeek's open-source library for low-precision matrix multiplication on NVIDIA Hopper and Blackwell GPUs. It divides matrices into blocks and uses a separate scale for each block to account for differences in their value ranges.

DiffSynth-Studio quantizes linear layer weights by block at load time and inputs by token on each forward pass. DeepGEMM performs the matrix multiplication in FP8 or FP4 and returns BF16 results.

## Installation and Requirements

The DeepGEMM backend in DiffSynth-Studio supports NVIDIA SM90 and SM100 GPUs. Building DeepGEMM from source requires CUDA Toolkit 12.9 or later, `nvcc`, and a compiler that supports the C++20 `<format>` header.

```bash
git clone --recursive https://github.com/deepseek-ai/DeepGEMM
cd DeepGEMM
./install.sh
```

When you use `torch.compile`, DiffSynth-Studio introduces graph breaks at DeepGEMM's FP8 and FP4 linear layers to run the matrix multiplication kernels outside the compiled graph. Keep the default `fullgraph=False` when calling `pipe.compile_pipeline()`.

## Available Configurations

In method names, the numbers after W and A give the bit widths of the weights and activations, respectively. On SM100, both W4A8 and W4A4 store weights in FP4. Choose W4A8 for higher activation precision.

| `method` | Model bit width (bits) | Weights | Activations | Supported GPUs | LoRA training |
| --- | :---: | --- | --- | --- | :---: |
| `deep_gemm_fp8_w8a8` | 8 | FP8 E4M3 | FP8 | SM90, SM100 | ✅ |
| `deep_gemm_fp4_w4a8` | 4 | FP4 E2M1 | FP8 | SM100 | ✅ |
| `deep_gemm_fp4_w4a4` | 4 | FP4 E2M1 | FP4 | SM100 | ✅ |

### Backend Parameters

The `method` determines DeepGEMM's [block sizes](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md#11-quantization-recipe) and activation format. Omit `backend_config_kwargs`.

## Configuration Example

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="deep_gemm_fp8_w8a8")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
```

[Full Z-Image-Turbo inference example](./overview.md)

## Save and Load Quantized Weights

Use [`save_quantized_model`](../Pipeline_Usage/Quantization.md) to quantize and save the Z-Image-Turbo DiT.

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

The saved file includes the quantization configuration. In the [Z-Image-Turbo inference script](./overview.md), you only need the file path to create `dit_config`.

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-deepgemm-w8a8/dit.safetensors")
```

## LoRA Training

In the [Z-Image-Turbo LoRA training script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh), add the following argument after the `--model_id_with_origin_paths` line.

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:deep_gemm_fp8_w8a8" \
```

## Resources

- [DeepGEMM quick start](https://github.com/deepseek-ai/DeepGEMM#quick-start)
- [DeepGEMM matrix multiplication API](https://github.com/deepseek-ai/DeepGEMM#interfaces)
