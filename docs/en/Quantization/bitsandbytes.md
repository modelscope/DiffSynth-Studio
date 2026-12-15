# bitsandbytes

[bitsandbytes](https://huggingface.co/docs/bitsandbytes/en/index) provides low-bit linear layers and optimizers for PyTorch. Its `Linear4bit` layer splits the weights into blocks, computes a separate scale for each block, and encodes the weights in NF4 or FP4. With double quantization, bitsandbytes also quantizes the scales to save more space.

DiffSynth-Studio uses these 4-bit linear layers to compress weights while keeping activations in floating point.

## Installation and Requirements

The Z-Image-Turbo example requires a CUDA GPU with BF16 support.

```bash
python -m pip install bitsandbytes
```

## Available Configurations

If you're starting from floating-point weights, try NF4 (NormalFloat 4) first. Its 16 values are designed for weights that follow an approximately normal distribution. Choose FP4 if your downstream tools require the bitsandbytes 4-bit floating-point format.

| `method` | Model bit width (bits) | Weights | Activations | LoRA training |
| --- | :---: | --- | --- | :---: |
| `bitsandbytes_nf4` | 4 | NF4 | Original precision | ✅ |
| `bitsandbytes_fp4` | 4 | FP4 | Original precision | ✅ |

### Backend Parameters

For both NF4 and FP4, use `backend_config_kwargs` to set the block size and control double quantization. DiffSynth-Studio passes `blocksize` to [`Params4bit`](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit#bitsandbytes.nn.Params4bit) and `compress_statistics` to both `Params4bit` and [`Linear4bit`](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit#bitsandbytes.nn.Linear4bit).

| Parameter | Default | Applies to (`method`) | Description |
| --- | --- | --- | --- |
| `blocksize` | `None` | `bitsandbytes_nf4`<br>`bitsandbytes_fp4` | Number of weights per block. By default, bitsandbytes chooses the block size. Smaller blocks require more scales. |
| `compress_statistics` | `True` | `bitsandbytes_nf4`<br>`bitsandbytes_fp4` | Quantizes the per-block scales. Disabling this option increases the space needed to store the scales. |

Use [`describe_quant_method("bitsandbytes_nf4")`](../API_Reference/core/quant.md) to list all parameters and their defaults. See the [bitsandbytes 4-bit quantization reference](https://huggingface.co/docs/bitsandbytes/en/reference/functional#bitsandbytes.functional.quantize_4bit) for details.

## Configuration Example

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="bitsandbytes_nf4")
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

quantize = QuantizeConfig(method="bitsandbytes_nf4")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-nf4/dit.safetensors")
```

The saved file includes the quantization configuration. In the [Z-Image-Turbo inference script](./overview.md), you only need the file path to create `dit_config`.

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-nf4/dit.safetensors")
```

## LoRA Training

In the [Z-Image-Turbo LoRA training script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh), add the following argument after the `--model_id_with_origin_paths` line.

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:bitsandbytes_nf4" \
```

## Resources

- [bitsandbytes 4-bit quantization API](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit)
- [Z-Image-Turbo LoRA training with NF4](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/special/quant_training/Z-Image-Turbo-bitsandbytes_nf4.sh)
