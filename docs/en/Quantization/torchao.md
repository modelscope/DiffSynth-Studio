# torchao

[torchao](https://docs.pytorch.org/ao/0.18/) is PyTorch's native model optimization library. It provides low-precision data types, quantization, and sparsity tools for training and inference. It uses `torch.Tensor` subclasses to store low-precision weights together with their scales. Quantized linear layers work with standard PyTorch operations and `torch.compile`.

DiffSynth-Studio uses torchao's `quantize_` API to convert selected linear layers. In addition to INT8, INT4, and FP8, it supports block-scaled formats such as MXFP8, MXFP4, and NVFP4. These formats group adjacent values and assign each group its own scale to accommodate differences in the ranges of weights and activations.

## Installation and Requirements

Install a version of torchao compatible with your PyTorch version.

```bash
python -m pip install "torchao>=0.16"
```

For torchao 0.18 on NVIDIA GPUs, the following requirements apply.

- `torchao_fp8_w8a8` requires compute capability 8.9 or higher. MXFP8, MXFP4, and `torchao_nvfp4_w4a4` require 10.0 (SM100) or higher.
- The default packing formats for both INT4 methods require `mslk>=1.0.0`. Without mslk, you can use the W4A16 TinyGEMM configuration on GPUs with compute capability 8.0 or higher.

## Available Configurations

In method names, the numbers after W and A give the bit widths of the weights and activations, respectively. The bit width alone doesn't specify the numeric format. For example, `torchao_int4_w4a8` uses INT4 weights and FP8 activations.

- Methods ending in `a16` **quantize only the weights** and keep inputs at their original floating-point precision. For a first run, try `torchao_int8_w8a16`.
- Methods ending in `a8` or `a4` **quantize both weights and activations**. On each forward pass, torchao dynamically quantizes activations based on the range of the current inputs.

| `method` | Model bit width (bits) | Weights | Activations | LoRA training |
| --- | :---: | --- | --- | :---: |
| `torchao_int8_w8a16` | 8 | INT8 | Original precision | ✅ |
| `torchao_fp8_w8a16` | 8 | FP8 | Original precision | ✅ |
| `torchao_int4_w4a16` | 4 | INT4 | Original precision | ❌ |
| `torchao_nvfp4_w4a16` | 4 | NVFP4 | Original precision | ✅ |
| `torchao_int8_w8a8` | 8 | INT8 | INT8 | ❌ |
| `torchao_fp8_w8a8` | 8 | FP8 | FP8 | ❌ |
| `torchao_int4_w4a8` | 4 | INT4 | FP8 | ❌ |
| `torchao_mxfp8_w8a8` | 8 | MXFP8 | MXFP8 | ❌ |
| `torchao_mxfp4_w4a4` | 4 | MXFP4 | MXFP4 | ❌ |
| `torchao_nvfp4_w4a4` | 4 | NVFP4 | NVFP4 | ❌ |

### Backend Parameters

DiffSynth-Studio passes `backend_config_kwargs` to the configuration class for the selected `method`, then calls [`torchao.quantization.quantize_`](https://docs.pytorch.org/ao/0.18/api_reference/generated/torchao.quantization.quantize_.html) to quantize the linear layers. For example, `torchao_int4_w4a16` passes its parameters to [`Int4WeightOnlyConfig`](https://docs.pytorch.org/ao/0.18/api_reference/generated/torchao.quantization.Int4WeightOnlyConfig.html).

| Parameter | Default | Applies to (`method`) | Description |
| --- | --- | --- | --- |
| `group_size` | `128` | `torchao_int4_w4a16` | Number of weights per group. Choose `32`, `64`, `128`, or `256`. Layers whose input dimension isn't divisible by the group size retain their original precision. |
| `int4_packing_format` | `"plain"` | `torchao_int4_w4a16` | Weight packing format. Set to `"tile_packed_to_4d"` for TinyGEMM. |
| `int4_packing_format` | `"preshuffled"` | `torchao_int4_w4a8` | Weight packing format. Choose `"preshuffled"` or `"plain"`. |

Use [`describe_quant_method("torchao_fp8_w8a16")`](../API_Reference/core/quant.md) to list all parameters and their defaults. See the [torchao quantization reference](https://docs.pytorch.org/ao/0.18/api_reference/api_ref_quantization.html) and [MX format configuration](https://docs.pytorch.org/ao/0.18/api_reference/generated/torchao.prototype.mx_formats.MXDynamicActivationMXWeightConfig.html) for details.

## Configuration Example

```python
from diffsynth.core import ModelConfig, QuantizeConfig

quantize = QuantizeConfig(method="torchao_fp8_w8a16")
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

quantize = QuantizeConfig(method="torchao_fp8_w8a16")
dit_config = ModelConfig(
    model_id="Tongyi-MAI/Z-Image-Turbo",
    origin_file_pattern="transformer/*.safetensors",
    quantize=quantize,
)
save_quantized_model(dit_config, "models/z-image-turbo-torchao-fp8/dit.safetensors")
```

The saved file includes the quantization configuration. In the [Z-Image-Turbo inference script](./overview.md), you only need the file path to create `dit_config`.

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-torchao-fp8/dit.safetensors")
```

When sharing weights, keep the original `.safetensors` file intact. Copying only the tensors discards the metadata torchao needs to restore the packing format.

## LoRA Training

In the [Z-Image-Turbo LoRA training script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh), add the following argument after the `--model_id_with_origin_paths` line.

```bash
  --quant_options "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors:torchao_fp8_w8a16" \
```

## Resources

- [TorchAO Quantization API](https://docs.pytorch.org/ao/stable/index.html)
