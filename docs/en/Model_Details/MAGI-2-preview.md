# MAGI-2-preview

MAGI-2-preview is a unified audio-video generation model open-sourced by Sand.ai, with 114B total / 6B activated MoE parameters and a two-stage preview + refiner architecture. It generates 10-second videos with synchronized audio from text or images.

<!-- TODO: one-sentence description pending user confirmation -->

## Installation

Before performing model inference and training, please install DiffSynth-Studio first.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

Audio decoding additionally requires `scipy`, and the example scripts use `soundfile` to write WAV files; install them with `pip install scipy soundfile`. For more information on installation, please refer to [Setup Dependencies](../Pipeline_Usage/Setup.md).

## Quick Start

Running the following code will load the [sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview) model for inference. VRAM management is enabled, the framework automatically controls parameter loading based on available VRAM, requiring a minimum of 9GB VRAM (measured peak 5.99–8.71GB at reduced 272p resolution; full-size 540p/1080p peaks grow with activations and have not been measured yet).

```python
import torch, imageio
import numpy as np
import soundfile as sf
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig

vram_config = {
    "offload_dtype": "disk", "offload_device": "disk",
    "onload_dtype": "disk", "onload_device": "disk",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
}
# The audio VAE decodes fp32 audio latents; keep it in fp32 to match the pipeline.
vram_config_fp32 = {**vram_config, "preparing_dtype": torch.float32, "computation_dtype": torch.float32}
pipe = Magi2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="preview/model-*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="turbo_vae/turbo_vae.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors", **vram_config_fp32),
    ],
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 16,
)
prompt = open("../MAGI-2-preview/assets/sample_000.txt").read().strip()
video, audio, fps = pipe(prompt=prompt, height=512, width=896, seed=42, num_inference_steps=100)
imageio.mimwrite("video_MAGI-2-preview-T2AV.mp4", [np.array(frame) for frame in video], fps=fps, quality=8)
sf.write("audio_MAGI-2-preview-T2AV.wav", audio.T.numpy(), 44100)
```

## Model Overview

|Model ID|Inference|Low VRAM Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|
|[sand-ai/MAGI-2-preview: T2AV](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview-T2AV.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview-T2AV.py)|-|-|-|-|
|[sand-ai/MAGI-2-preview: I2AV](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview-I2AV.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview-I2AV.py)|-|-|-|-|
|[sand-ai/MAGI-2-preview: T2AV-TwoStage](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview-T2AV-TwoStage.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview-T2AV-TwoStage.py)|-|-|-|-|

## Model Inference

The model is loaded via `Magi2Pipeline.from_pretrained`, see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models) for details.

The input parameters for `Magi2Pipeline` inference include:

* `prompt`: Prompt describing the video content and audio. JSON-structured prompts are supported (automatically rendered into compact Markdown before encoding).
* `negative_prompt`: Negative prompt, defaults to `None`, which uses the built-in default negative prompt (covering visuals, audio and speech).
* `video_cfg_scale`: Classifier-free guidance (CFG) scale for video, defaults to 5.0.
* `audio_cfg_scale`: Classifier-free guidance (CFG) scale for audio, defaults to 7.0.
* `height`: Video height of the preview stage, defaults to 512. Values not divisible by 16 are rounded up to a multiple of 16.
* `width`: Video width of the preview stage, defaults to 896. Values not divisible by 16 are rounded up to a multiple of 16.
* `seconds`: Clip duration in seconds, defaults to 10.0. Only 10s is supported by the model; other values do not produce valid results.
* `seed`: Random seed, defaults to `None`, i.e., fully random.
* `rand_device`: Device for generating random noise, defaults to `"cpu"`.
* `num_inference_steps`: Number of denoising steps in the preview stage, defaults to 100.
* `shift`: Sigma shift parameter of the preview-stage scheduler, defaults to 7.0.
* `use_gradient_checkpointing`: Whether to enable gradient checkpointing, defaults to `False`.
* `use_gradient_checkpointing_offload`: Whether to offload gradient checkpointing to CPU memory, defaults to `False`.
* `progress_bar_cmd`: Progress bar, defaults to `tqdm.tqdm`. Set to `lambda x: x` to disable the progress bar.
* `reference_images`: Ordered list of reference images (`list[PIL.Image]`) for image-to-audio-video generation. The i-th image (0-based) binds to `<Figure i+1>`; the first is the first-frame reference. Images are encoded as reference tokens and do not replace the first-frame latent; defaults to `None`, i.e., text-to-audio-video.
* `use_ref_for_uncond`: Whether to keep the reference image in the negative CFG branch, defaults to `False`.
* `use_refiner`: Whether to enable the two-stage refiner that refines the preview result to high resolution, defaults to `False`. The refiner weights must be loaded additionally when enabled.
* `refiner_height`: Video height of the refiner stage, defaults to 1088.
* `refiner_width`: Video width of the refiner stage, defaults to 1920.
* `refiner_num_inference_steps`: Number of denoising steps in the refiner stage, defaults to 5.
* `refiner_shift`: Sigma shift parameter of the refiner-stage scheduler, defaults to 5.0.
* `refiner_cfg_scale`: Classifier-free guidance (CFG) scale of the refiner stage, defaults to 2.0.
* `noise_value`: Noise-injection index between the two stages (into the ZeroSNR DDPM sigma table), defaults to 220. Set to 0 to skip noise injection.

Inference returns `(video, audio, fps)`: a list of video frames, a 44.1kHz stereo audio tensor, and the frame rate. The video duration is fixed at 10 seconds: the preview stage outputs 125 frames @12.5fps (512×896); with the refiner enabled, the output is 249 frames @25fps (1088×1920). Audio is always generated by the preview stage; the refiner only refines the video.

The image-to-audio-video (I2AV) example uses the official reference image `../MAGI-2-preview/assets/sample_000.jpeg` shipped in the model repository (matching the upstream demo); T2AV/I2AV prompts are read from the official `assets/sample_000.txt`.

If you run out of VRAM, please enable [VRAM Management](../Pipeline_Usage/VRAM_management.md). We provide recommended low-VRAM configurations for each feature in the example code, see the table in "Model Overview" above. The preview DiT of MAGI-2-preview weighs about 220GB (bf16); the low-VRAM scripts stream weights from disk via disk offload, which is the recommended way to run this model on a single GPU. About 300GB of free disk space is required, and inference is significantly slower than keeping weights resident in VRAM.

Hardware note: the original MAGI-2-preview library requires 8×Hopper GPUs for inference; the DiffSynth-Studio integration does not depend on FlashAttention-3 / MagiAttention (attention goes through the framework's unified backend) and can run on a single GPU with disk offload.

## Model Training

Training is not yet supported for MAGI-2-preview.