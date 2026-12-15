# comfy-kitchen

[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen#comfy-kitchen) is a library of diffusion inference kernels from the ComfyUI team. It represents quantized tensors with `QuantizedTensor` and selects [quantization, dequantization, and matrix multiplication kernels](https://github.com/Comfy-Org/comfy-kitchen#backend-capabilities-matrix) based on the tensor format and runtime environment.

DiffSynth-Studio can read and write ComfyUI weights in INT8 and FP8 E4M3. At load time, it reconstructs each layer's quantized tensors from the `comfy_quant` metadata and scales.

## Installation and Requirements

```bash
python -m pip install comfy-kitchen
```

DiffSynth-Studio enables the comfy-kitchen CUDA backend only with PyTorch builds for CUDA 13.0 or later. See the [backend capabilities matrix](https://github.com/Comfy-Org/comfy-kitchen#backend-capabilities-matrix) for the formats other backends support.

## Available Configurations

For existing ComfyUI weights, the loader reads the format from each layer's `comfy_quant` metadata. When starting from floating-point weights, choose the `method` that matches the format your workflow requires.

- **INT8** uses `int8_tensorwise`. When quantizing floating-point weights, DiffSynth-Studio enables ConvRot by default. It rotates groups of weights and inputs to reduce the effect of outliers on the quantization range.
- **FP8** uses `float8_e4m3fn`. If the checkpoint includes an `input_scale`, DiffSynth-Studio reuses it during inference.

| `method` | Model bit width (bits) | Weights | Activations | LoRA training |
| --- | :---: | --- | --- | :---: |
| `comfy_kitchen_int8_w8a8` | 8 | INT8 | Dynamic INT8 | ✅ |
| `comfy_kitchen_fp8_w8a8` | 8 | FP8 E4M3 | FP8 E4M3 | ✅ |

### Backend Parameters

For INT8, DiffSynth-Studio passes the scaling and rotation settings in `backend_config_kwargs` to `TensorWiseINT8Layout.quantize` through `QuantizedTensor.from_float`. FP8 uses the default per-tensor scaling.

| Parameter | Default | Applies to (`method`) | Description |
| --- | --- | --- | --- |
| `per_channel` | `True` | `comfy_kitchen_int8_w8a8` | Computes a separate scale for each output channel. |
| `convrot` | `True` | `comfy_kitchen_int8_w8a8` | Enables group rotations. Requires `per_channel=True`. |

Use [`describe_quant_method("comfy_kitchen_int8_w8a8")`](../API_Reference/core/quant.md) to list all parameters and their defaults. See the [comfy-kitchen guide to quantized tensors](https://github.com/Comfy-Org/comfy-kitchen#quantized-tensors) for details.

## Configuration Example

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="comfy_kitchen_int8_w8a8")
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

quantize = QuantizeConfig(method="comfy_kitchen_int8_w8a8")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-comfy-int8/dit.safetensors")
```

The saved file includes the quantization configuration. In the [Z-Image-Turbo inference script](./overview.md), you only need the file path to create `dit_config`.

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-comfy-int8/dit.safetensors")
```

For existing ComfyUI weights, check that DiffSynth-Studio supports the model architecture and weight names. For registered models, you only need the weights file, as shown in the [MiniMax-H3 INT8 inference script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/minimax_h3/model_inference/MiniMax-H3-Int8-ConvRot-FL2VA.py). If the publisher provides a separate JSON configuration, [specify both files](./overview.md).

## LoRA Training

In the [Z-Image-Turbo LoRA training script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh), add the following argument after the `--model_id_with_origin_paths` line.

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:comfy_kitchen_int8_w8a8" \
```

## Resources

- [comfy-kitchen guide to quantized tensors](https://github.com/Comfy-Org/comfy-kitchen#quantized-tensors)
- [LTX-2.5 INT8 ConvRot inference example](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ltx2/model_inference/LTX-2.5-T2AV-INT8-ConvRot.py)
