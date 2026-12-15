# EntroPack

[EntroPack](https://entropackdoc.readthedocs.io/en/latest/) is a PyTorch library for lossless and lossy tensor compression. Lossless compression preserves the original tensor bit for bit. Lossy compression combines lattice quantization with entropy coding so you can specify a fractional target for the average number of bits per parameter (bpp).

EntroPack's compressed linear layers let you set the storage bit rate independently of the compute precision in DiffSynth-Studio. For example, you can compress weights to a target of 5.5 bpp and decode them to BF16 for matrix multiplication with BF16 inputs.

## Installation and Requirements

[DiffSynth-Studio](../Pipeline_Usage/Setup.md) includes `entropack>=0.1.7`. GPU acceleration requires a CUDA build of PyTorch 2.10 or later. Install the CuPy dependencies that match the CUDA version of your PyTorch build.

```bash
# CUDA 12
python -m pip install "entropack[cuda12]"
```

```bash
# CUDA 13
python -m pip install "entropack[cuda13]"
```

INT8 computation requires CUDA compute capability 8.0 or higher. FP8 requires 8.9 or higher.

EntroPack 0.1.10 and later support full-graph compilation of compressed linear layers. With versions 0.1.7 through 0.1.9, DiffSynth-Studio introduces graph breaks at these layers. Keep the default `torch.compile` setting of `fullgraph=False` for those versions.

## Available Configurations

For a first run, set `method` in `QuantizeConfig` to `entropack_lossy_quant`. It targets 4 bpp by default and keeps activations at their original precision.

- For **lossless compression**, use DFloat11 for BF16 weights or Tile-ANS for a wider range of types, including FP16 and FP32. The compressed size depends on the distribution of the weights.
- To **quantize both weights and activations**, choose INT8 or FP8. Methods ending in `_raw` store the 8-bit values directly, skipping the extra encoding and decoding steps. The other INT8 and FP8 methods compress the weights further.

| `method` | Model bit width (bits) | Weights | Activations | LoRA training |
| --- | :---: | --- | --- | :---: |
| `entropack_lossy_quant` | [0.001, 11] | Floating point, compressed to a target bit rate | Original precision | ✅ |
| `entropack_lossless_df11` | Variable | BF16, lossless DFloat11 compression | Original precision | ✅ |
| `entropack_lossless_tile_ans` | Variable | Multiple dtypes, lossless Tile-ANS compression | Original precision | ✅ |
| `entropack_lossy_quant_int8` | [0.001, 8) | INT8, compressed to a target bit rate | INT8 | ✅ |
| `entropack_lossy_quant_int8_raw` | 8 | INT8, stored directly | INT8 | ✅ |
| `entropack_lossy_quant_fp8` | [0.001, 8) | FP8, compressed to a target bit rate | FP8 E4M3 | ✅ |
| `entropack_lossy_quant_fp8_raw` | 8 | FP8, stored directly | FP8 E4M3 | ✅ |

### Backend Parameters

DiffSynth-Studio passes the target bit rate and per-row rate-distortion optimization (RDO) settings in `backend_config_kwargs` to [`EntroPackLossyConfig`](https://entropackdoc.readthedocs.io/en/latest/Usage/Configuration.html#entropacklossyconfig). For INT8, it passes `use_convrot` directly to [`CompressedINT8Linear.from_linear`](https://entropackdoc.readthedocs.io/en/latest/Usage/Linear-layers.html#int8-convrot).

| Parameter | Default | Applies to (`method`) | Description |
| --- | --- | --- | --- |
| `target_bpp` | `4.0` | `entropack_lossy_quant`<br>`entropack_lossy_quant_int8`<br>`entropack_lossy_quant_fp8` | Target average bits per parameter. Lower values save space. Higher values usually preserve more detail. |
| `row_rdo_iterations` | `0` | `entropack_lossy_quant`<br>`entropack_lossy_quant_int8`<br>`entropack_lossy_quant_fp8` | Number of RDO iterations. Set to `0` to disable RDO or `1` through `8` to enable it. At the same target bit rate, RDO takes longer to encode the weights and can slightly improve quantization accuracy. |
| `row_rdo_candidates` | `5` | `entropack_lossy_quant`<br>`entropack_lossy_quant_int8`<br>`entropack_lossy_quant_fp8` | Number of candidate quantization scales to compare per row when RDO is enabled. Use a positive integer. More candidates increase encoding time. |
| `use_convrot` | `True` | `entropack_lossy_quant_int8`<br>`entropack_lossy_quant_int8_raw` | Applies rotations to groups of weights and inputs to reduce the effect of outliers. |

For `entropack_lossy_quant`, the valid range is `0.001 <= target_bpp <= 11`. For compressed INT8 or FP8 weights, the range is `0.001 <= target_bpp < 8`.

Use [`describe_quant_method("entropack_lossy_quant")`](../API_Reference/core/quant.md) to list all parameters and their defaults. See the [EntroPack configuration guide](https://entropackdoc.readthedocs.io/en/latest/Usage/Configuration.html) for details.

## Configuration Example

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

[Full Z-Image-Turbo inference example](./overview.md)

## Save and Load Quantized Weights

Use [`save_quantized_model`](../Pipeline_Usage/Quantization.md) to quantize and save the Z-Image-Turbo DiT.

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

The saved file includes the quantization configuration. In the [Z-Image-Turbo inference script](./overview.md), you only need the file path to create `dit_config`.

```python
from diffsynth.core import ModelConfig

dit_config = ModelConfig(path="models/z-image-turbo-entropack-5.5bpp/dit.safetensors")
```

For [published pre-quantized weights](./overview.md), pair the weights with the JSON file for the same bit rate. For example, the 6 bpp DiT uses `dit_6bpp.safetensors` and `dit_6bpp.json`. See the [Z-Image-Turbo example](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_inference/Z-Image-Turbo-EntroPack.py) for other bit rates.

## LoRA Training

In the [Z-Image-Turbo LoRA training script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/lora/Z-Image-Turbo.sh), add the following argument after the `--model_id_with_origin_paths` line.

```bash
  --quant_options '{
    "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors": {
      "method": "entropack_lossy_quant",
      "backend_config_kwargs": {"target_bpp": 5.5}
    }
  }' \
```

## Resources

- [EntroPack quick start](https://entropackdoc.readthedocs.io/en/latest/Usage/Quick-start.html)
- [EntroPack quantized model collection](https://www.modelscope.cn/collections/DiffSynth-Studio/EntroPack-Quantized-Models)
- [Z-Image-Turbo LoRA training with EntroPack](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/z_image/model_training/special/quant_training/Z-Image-Turbo-entropack_lossy_quant.sh)
