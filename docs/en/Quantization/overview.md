# Quantization Overview

Quantization reduces VRAM usage by storing model weights in fewer bits. DiffSynth-Studio lets you choose a quantization method for each component. For example, you can quantize only the diffusion transformer (DiT) and keep the text encoder and VAE at their original precision.

- If you have **BF16 or FP16 weights**, you can quantize the model at load time and optionally save the quantized weights for future runs.
- If you have **pre-quantized weights**, install the backend that supports the checkpoint's format and load the weights directly.

> See the [model quantization guide](../Pipeline_Usage/Quantization.md) for details on quantization settings, mixed quantization, custom backends, and VRAM management.

## Choose a Quantization Method

If you're new to quantization, **start with [EntroPack]**. You can adjust weight compression to balance VRAM usage and generation quality while keeping computation in floating point. If you also want to quantize activations (the inputs to linear layers), check the backend's hardware requirements first.

Select a backend name in the table below to open its usage guide and see the available configurations and examples.

[EntroPack]: ./entropack.md
[bitsandbytes]: ./bitsandbytes.md
[torchao]: ./torchao.md
[comfy-kitchen]: ./comfy_kitchen.md
[DeepGEMM]: ./deep_gemm.md
| Backend | Description | <abbr title="is_serializable">Serializable</abbr> | <abbr title="is_differentiable">Differentiable</abbr> | <abbr title="is_compileable">Supports torch.compile</abbr> | <abbr title="requires_calibration">Requires calibration</abbr> |
| --- | --- | :---: | :---: | :---: | :---: |
| [EntroPack] | Compresses weights losslessly or to a target bit rate while retaining floating-point computation | ✅ | ✅ | ✅ | ❌ |
| [bitsandbytes] | Stores 4-bit weights in NF4 or FP4 blocks and keeps activations in floating point | ✅ | ✅ | ✅ | ❌ |
| [torchao] | Provides native PyTorch support for INT4, FP8, MXFP4, NVFP4, and other formats | ✅ | ✅ | ✅ | ❌ |
| [comfy-kitchen] | Reads and writes INT8 and FP8 weights with ComfyUI quantization metadata | ✅ | ✅ | ✅ | ❌ |
| [DeepGEMM] | Runs FP8 matrix multiplication on NVIDIA SM90 and supports both FP8 and FP4 on SM100 | ✅ | ✅ | ✅ | ❌ |

Training a LoRA adapter on a quantized base model requires gradients to flow through the frozen quantized layers. To see which methods support training, check the **LoRA training** column under **Available Configurations** on each backend page.

With `torch.compile`, DeepGEMM uses **graph breaks**, as do versions of [EntroPack](./entropack.md) before 0.1.10. Starting with version 0.1.10, EntroPack supports full-graph compilation of compressed linear layers.

## Quantize a Model at Load Time

This example uses [EntroPack](./entropack.md) to quantize only the DiT in [Z-Image-Turbo](../Model_Details/Z-Image.md). You'll need a CUDA GPU with BF16 support. Install [DiffSynth-Studio](../Pipeline_Usage/Setup.md) and your chosen backend before running the script.

Choose a `method` from the **Available Configurations** table on the backend page. Use it to create a `QuantizeConfig` and pass it to the DiT's `ModelConfig`. The loader reads the floating-point weights into memory and quantizes the DiT. The text encoder and VAE stay in BF16, and the original files remain unchanged.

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

image = pipe(prompt="A blue-and-white porcelain teapot in the morning light, still life photography", seed=42, height=512, width=512)
image.save("z-image-online.png")
```

See the [EntroPack configuration example](./entropack.md) to adjust the compression level. To use a different method for the text encoder or keep specific linear layers at their original precision, see **QuantizeConfig in Detail** in the [model quantization guide](../Pipeline_Usage/Quantization.md).

## Load Pre-quantized Weights

A pre-quantized checkpoint lets you skip loading and quantizing the original floating-point weights. This example requires a CUDA GPU with BF16 support, [DiffSynth-Studio](../Pipeline_Usage/Setup.md), and [EntroPack](./entropack.md).

The example loads the Z-Image-Turbo DiT from `DiffSynth-Studio/EntroPackPreQuants` at a target bit rate of 4 bits per parameter (bpp). Set `origin_config_file` to the matching JSON file. The loader reads the quantization method from that file, so you can omit `quantize`.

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

image = pipe(prompt="A blue-and-white porcelain teapot in the morning light, still life photography", seed=42, height=512, width=512)
image.save("z-image-prequantized.png")
```

For local files, set `path` in `ModelConfig` to the weights file and `config_file` to the matching JSON file.

## Save and Reuse Quantized Weights

If you use the same quantization settings across runs, pass the DiT's `ModelConfig` to [`save_quantized_model`](../Pipeline_Usage/Quantization.md) in a separate script. It loads and quantizes the DiT from the original weights without creating the full pipeline. Choose an output path that doesn't already exist.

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

The saved file includes the quantization configuration. In your Z-Image-Turbo inference script, you only need the file path to create `dit_config`.

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-entropack/dit.safetensors")
```
