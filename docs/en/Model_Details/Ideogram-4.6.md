# Ideogram 4.6

Ideogram 4.6 dev is an image generation and editing model open-sourced by Ideogram. Different from Ideogram 4, it accepts one or more reference images, so the same model can edit an existing image ("change the coat to deep green, keep everything else the same") or combine several references, in addition to text-to-image. DiffSynth-Studio supports inference, low VRAM inference, full training and LoRA training for the BF16, FP8 and NF4 checkpoints.

## Installation

Before performing model inference and training, please install DiffSynth-Studio first.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

For more information about installation, please refer to [Install Dependencies](../Pipeline_Usage/Setup.md).

## Quick Start

Running the following code will load the [ideogram-ai/Ideogram-4.6-dev](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev) model for text-to-image inference.

```python
from diffsynth.pipelines.ideogram4_6 import Ideogram4_6Pipeline
from diffsynth.core import ModelConfig
import torch


pipe = Ideogram4_6Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="text_encoder/model.safetensors"),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="tokenizer/"),
)
prompt = r"""
{
  "high_level_description": "A ginger cat wearing a tiny purple wizard hat, sitting on a stack of old books and reading a spellbook in a candle-lit attic.",
  "style_description": {
    "aesthetics": "warm, cozy, whimsical, storybook illustration",
    "lighting": "candle light, soft orange glow, deep shadows",
    "medium": "digital painting"
  },
  "compositional_deconstruction": {
    "background": "A dusty attic at night, wooden beams and shelves of spellbooks, floating dust in the candle light.",
    "elements": [
      {"type": "obj", "bbox": [300, 300, 724, 900], "desc": "A fluffy ginger cat with bright green eyes, wearing a small purple wizard hat with golden stars, looking down at an open spellbook."},
      {"type": "obj", "bbox": [420, 700, 604, 860], "desc": "An open leather spellbook with glowing runes on its pages."}
    ]
  }
}
"""
image = pipe(prompt=prompt, height=1024, width=1024, seed=42)
image.save("image_Ideogram-4.6-dev.jpg")
```

To edit an existing image, pass it as `edit_image`. The output size follows the edit image, so `height` and `width` can be omitted. Several images can be passed as a list and referred to by position ("the character from image 1").

```python
from PIL import Image

image = pipe(prompt="change the wizard hat to deep red, keep everything else the same", edit_image=[image], seed=42)
image.save("image_Ideogram-4.6-dev-edit.jpg")
```

## Model Overview

|Model ID|Inference|Low VRAM Inference|Parallel Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|-|
|[ideogram-ai/Ideogram-4.6-dev](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference/Ideogram-4.6-dev.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference_low_vram/Ideogram-4.6-dev.py)|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/full/Ideogram-4.6-dev.sh)|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/lora/Ideogram-4.6-dev.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/validate_lora/Ideogram-4.6-dev.py)|
|[ideogram-ai/Ideogram-4.6-dev-fp8](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev-fp8)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference/Ideogram-4.6-dev-fp8.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference_low_vram/Ideogram-4.6-dev-fp8.py)|-|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/lora/Ideogram-4.6-dev-fp8.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/validate_lora/Ideogram-4.6-dev-fp8.py)|
|[ideogram-ai/Ideogram-4.6-dev-nf4](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev-nf4)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference/Ideogram-4.6-dev-nf4.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference_low_vram/Ideogram-4.6-dev-nf4.py)|-|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/lora/Ideogram-4.6-dev-nf4.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/validate_lora/Ideogram-4.6-dev-nf4.py)|

The NF4 checkpoint is loaded with bitsandbytes, which must be installed in the environment (`pip install bitsandbytes`).

## Model Inference

The model is loaded via `Ideogram4_6Pipeline.from_pretrained`, see [Loading Models](../Pipeline_Usage/Model_Inference.md) for details.

The input parameters for `Ideogram4_6Pipeline` inference include:

* `prompt`: Prompt describing the content appearing in the image, or the edit to apply to `edit_image`. Ideogram 4.6 supports structured JSON format prompts, including high-level description, style description, and compositional deconstruction.
* `negative_prompt`: Negative prompt describing content that should not appear in the image, default value is `""`. It is only used when `cfg_scale` is not 1.
* `cfg_scale`: Classifier-free guidance scale, default value is 1.0, i.e. the official CFG-free sampling with one transformer pass per step. Setting it above 1 enables classifier-free guidance: the prompt and `negative_prompt` are both encoded and two transformer passes are performed per step, trading speed for stronger prompt following.
* `edit_image`: Reference image or a list of reference images for editing. The image is resized to a multiple of 32 pixels and encoded into latent tokens; the generated image has the same content as the reference except for the requested change.
* `input_image`: Input image for image-to-image generation, used in conjunction with `denoising_strength`. Unlike `edit_image`, it is used as the initial noisy latent instead of a conditioning signal, mainly for training.
* `denoising_strength`: Denoising strength, range is 0~1, default value is 1. When `input_image` is not provided, do not set this to a non-1 value.
* `height`: Image height, must be a multiple of 16. Default is `None`: without `edit_image` it falls back to 1024, with `edit_image` it follows the first reference image.
* `width`: Image width, must be a multiple of 16. Same default behavior as `height`.
* `seed`: Random seed. Default is `None`, meaning completely random.
* `rand_device`: Computing device for generating random Gaussian noise matrix, default is `"cpu"`.
* `num_inference_steps`: Number of inference steps, default value is 12 (the official preset).

The text prompt is limited to 2048 tokens.

## Low VRAM Inference

Pass the offload configuration to every `ModelConfig` and set `vram_limit` to enable CPU offload. Model weights stay in CPU memory and only the layers used by the current computation are moved to the GPU, so the BF16 checkpoint can run on a much smaller GPU. See [ideogram4_6/model_inference_low_vram](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/ideogram4_6/model_inference_low_vram) for the complete scripts.

```python
vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}
pipe = Ideogram4_6Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors", **vram_config),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="text_encoder/model.safetensors", **vram_config),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="vae/diffusion_pytorch_model.safetensors", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="tokenizer/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)
```

With a 16 GB VRAM budget the BF16 checkpoint (≈35 GB of weights) runs this way; measured peak allocation is 15.8 GB.

## Model Training

Models in the ideogram4_6 series are trained via `examples/ideogram4_6/model_training/train.py`. The script parameters include:

* General Training Parameters
    * Dataset Configuration
        * `--dataset_base_path`: Root directory of the dataset.
        * `--dataset_metadata_path`: Path to the dataset metadata file.
        * `--dataset_repeat`: Number of dataset repeats per epoch.
        * `--dataset_num_workers`: Number of processes per DataLoader.
        * `--data_file_keys`: Field names to load from metadata, typically paths to image or video files, separated by `,`.
    * Model Loading Configuration
        * `--model_paths`: Paths to load models from, in JSON format.
        * `--model_id_with_origin_paths`: Model IDs with original paths, separated by commas.
        * `--extra_inputs`: Additional input parameters required by the model Pipeline, separated by `,`.
        * `--fp8_models`: Models to load in FP8 format, currently only supported for models whose parameters are not updated by gradients.
        * `--quant_options`: Dynamically quantize loaded models. Semicolon-separated entries, each `<model_string>:<method>[/<exclude_modules>]`, where `<model_string>` matches an entry in `--model_paths`/`--model_id_with_origin_paths`, `method` is a registered method (e.g. `bitsandbytes_nf4`), and `exclude_modules` optionally lists layers kept in full precision.
    * Basic Training Configuration
        * `--learning_rate`: Learning rate.
        * `--num_epochs`: Number of epochs.
        * `--trainable_models`: Trainable models, e.g., `dit`, `vae`, `text_encoder`.
        * `--find_unused_parameters`: Whether unused parameters exist in DDP training.
        * `--weight_decay`: Weight decay magnitude.
        * `--task`: Training task, defaults to `sft`.
    * Output Configuration
        * `--output_path`: Path to save the model.
        * `--remove_prefix_in_ckpt`: Remove prefix in the model's state dict.
        * `--save_steps`: Interval in training steps to save the model.
    * LoRA Configuration
        * `--lora_base_model`: Which model to add LoRA to.
        * `--lora_target_modules`: Which layers to add LoRA to.
        * `--lora_rank`: Rank of LoRA.
        * `--lora_checkpoint`: Path to LoRA checkpoint.
        * `--preset_lora_path`: Path to preset LoRA checkpoint for LoRA differential training.
        * `--preset_lora_model`: Which model to integrate preset LoRA into, e.g., `dit`.
    * Gradient Configuration
        * `--use_gradient_checkpointing`: Whether to enable gradient checkpointing.
        * `--use_gradient_checkpointing_offload`: Whether to offload gradient checkpointing to CPU memory.
        * `--gradient_accumulation_steps`: Number of gradient accumulation steps.
    * Resolution Configuration
        * `--height`: Height of the image/video. Leave empty to enable dynamic resolution.
        * `--width`: Width of the image/video. Leave empty to enable dynamic resolution.
        * `--max_pixels`: Maximum pixel area, images larger than this will be scaled down during dynamic resolution.
* Ideogram-4.6 Specific Parameters
    * `--tokenizer_path`: Path to tokenizer. Defaults to downloading from `ideogram-ai/Ideogram-4.6-dev`.
    * `--edit_image` (in dataset metadata): Optional field with a reference image path, for editing samples. Add it to `--data_file_keys` to load it, e.g. `--data_file_keys "image,edit_image"`.

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

We provide recommended training scripts for each model, please refer to the table in "Model Overview" above. For guidance on writing model training scripts, see [Model Training](../Pipeline_Usage/Model_Training.md); for more advanced training algorithms, see [Training Framework Overview](https://github.com/modelscope/DiffSynth-Studio/tree/main/docs/en/Training/).

## Notes

* Ideogram 4.6 runs 12 sampling steps without classifier-free guidance by default (`cfg_scale=1.0`), matching the official release. `cfg_scale > 1` enables CFG at the cost of a second transformer pass per step; the model was not trained with CFG, so start from a small value (e.g. 1.5~2.0) and keep the negative prompt short.
* A sample is a single packed sequence (`[text][edit image][output image]`), so the batch size is always 1; use multiple GPUs or gradient accumulation for a larger effective batch.
* The reference implementation's `snapback` post-processing and the magic-prompt caption upsampler are not part of this pipeline; write structured JSON captions directly for the best results.
