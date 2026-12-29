# MAGI-2

MAGI-2 is a unified audio-video generation model series open-sourced by Sand.ai that generates video and synchronized audio in a single pass. It includes two variants:

* **MAGI-2 (formal)**: a 482B total / ~27B activated MoE model with a single-stage distilled architecture — 16 denoising steps, no CFG, no refiner, directly outputting 540p/720p. It supports text-to-audio-video (T2AV), first-frame image-to-audio-video (I2AV), and reference-to-audio-video (R2AV, reference images/videos/audio).
* **MAGI-2-preview**: a 114B total / 6B activated MoE model with a two-stage preview + refiner architecture — 100 denoising steps + CFG, generating 10-second videos with synchronized audio from text or images, refinable to 1080p.

Both variants share the `examples/magi2/` example directory and are loaded by `Magi2Pipeline` and `Magi2PreviewPipeline` respectively.

## Installation

Before performing model inference and training, please install DiffSynth-Studio first.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

For more information on installation, please refer to [Setup Dependencies](../Pipeline_Usage/Setup.md).

## Quick Start

Running the following code will load the [sand-ai/MAGI-2](https://www.modelscope.cn/models/sand-ai/MAGI-2) formal model for text-to-audio-video inference. VRAM management is enabled: the DiT weights are streamed from disk via disk offload, and the framework automatically controls parameter loading based on available VRAM. The formal DiT weighs about 899GB (bf16), so ample free disk space is required; single-GPU inference is significantly slower than keeping weights resident in VRAM, and the VRAM peak grows with resolution and duration.

```python
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("DIFFSYNTH_PREFETCH_DEPTH", "2")

import torch
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio

disk_config = {
    "offload_dtype": "disk", "offload_device": "disk",
    "onload_dtype": "disk", "onload_device": "disk",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = Magi2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2", origin_file_pattern="model-*.safetensors", **disk_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors", **disk_config),
        ModelConfig(model_id="sand-ai/MAGI-2-TurboVAED", origin_file_pattern="model.safetensors", download_source="huggingface", pin_memory=True),
        ModelConfig(model_id="earlab/EAR_VAE", origin_file_pattern="pretrained_weight/ear_vae_44k.pyt", download_source="huggingface", computation_dtype=torch.float32, pin_memory=True),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="vae/Wan2.2_VAE.pth", computation_dtype=torch.float32, pin_memory=True),
    ],
    vram_limit=max(0, torch.cuda.mem_get_info("cuda")[1] / 2**30 - 32),
)
prompt = open("data/diffsynth_example_dataset/magi2/MAGI-2/sample_enhanced_t2v.txt").read().strip()
video, audio = pipe(prompt=prompt, height=512, width=896, fps=25, seconds=5, seed=42, num_inference_steps=16)
write_video_audio(video, audio, "video_MAGI-2-T2AV.mp4", fps=25, audio_sample_rate=44100, video_quality=8)
```

Example dataset download command:

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

## Model Overview

|Model ID|Inference|Low VRAM Inference|Parallel Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|-|
|[sand-ai/MAGI-2](https://www.modelscope.cn/models/sand-ai/MAGI-2)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_parallel/MAGI-2.py)|-|-|-|-|
|[sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_parallel/MAGI-2-preview.py)|-|-|-|-|

## Model Inference

Models are loaded via `from_pretrained`, see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models) for details.

### MAGI-2 (formal)

The formal variant is loaded by `Magi2Pipeline.from_pretrained` — single-stage, no CFG, no refiner, 16 denoising steps by default. The inference input parameters include:

* `prompt`: Prompt describing the video content and audio.
* `height`: Video height, defaults to 720; must be a positive multiple of 16.
* `width`: Video width, defaults to 1280; must be a positive multiple of 16.
* `fps`: Output frame rate, defaults to 25.0; only 25.0 or 12.5 is supported. At 25 fps one extra copy of the last frame is appended to reach `seconds`; at 12.5 fps no tail frame is added.
* `seconds`: Clip duration in seconds, defaults to 10.0. The video latent count is snapped to 1+4k and the audio latent count to ceil(clip_seconds×44100/1024), so the output may be slightly longer than requested.
* `seed`: Random seed, defaults to 42.
* `num_inference_steps`: Number of denoising steps, defaults to 16.
* `first_frame`: Reference image (`PIL.Image`) for first-frame image-to-audio-video (I2AV), defaults to `None`. When provided, it is center-cropped to the canvas aspect ratio, lanczos-resized, VAE-encoded, and held as the clean first frame at diffusion time 0 for every denoising step.
* `reference_groups`: Ordered reference list (`list[dict]`) for reference-to-audio-video (R2AV), defaults to `None`. The prompt refers to them as `ref_1`, `ref_2`, ...; each entry is one of:
    * `{"type": "image", "image": PIL.Image}`
    * `{"type": "video", "video": list[PIL.Image]}` (silent video)
    * `{"type": "audio", "audio": Tensor[C, T], "sample_rate": int}`
    * `{"type": "video_audio", "video": list[PIL.Image], "audio": Tensor[C, T], "sample_rate": int}`

    The `video` frame list must ALREADY be sampled at 12.5 fps (the pipeline does not resample the frame rate, only re-sampling for the Qwen vision tower); `audio` is a `[C, T]` floating-point tensor (C is 1 or 2) and `sample_rate` is in Hz, resampled internally to the audio VAE rate; a `video_audio` entry shares one reference number between its frames and soundtrack. All media must be loaded into memory by the caller; the pipeline does not accept file paths.
* `progress_bar_cmd`: Progress bar, defaults to `tqdm.tqdm`; set to `lambda x: x` to disable.

Inference returns `(video, audio)`: video is a list of PIL images, audio is a `[2, samples]` 44.1kHz stereo float32 tensor. The example script `MAGI-2.py` combines the T2AV, I2AV, and R2AV calls in a single file.

### MAGI-2-preview

The preview variant is loaded by `Magi2PreviewPipeline.from_pretrained` — two-stage preview + refiner, 100 steps + CFG by default. The inference input parameters include:

* `prompt`: Prompt; JSON-structured prompts are supported (automatically rendered into compact Markdown before encoding).
* `negative_prompt`: Negative prompt, defaults to `""`, using the built-in default negative prompt.
* `video_cfg_scale`: Video CFG scale, defaults to 5.0.
* `audio_cfg_scale`: Audio CFG scale, defaults to 7.0.
* `height`: Preview-stage video height, defaults to 512; non-multiples of 16 are rounded up.
* `width`: Preview-stage video width, defaults to 896; non-multiples of 16 are rounded up.
* `seconds`: Clip duration in seconds, defaults to 10.0; only 10s is supported.
* `seed`: Random seed, defaults to `None`.
* `rand_device`: Device for generating noise, defaults to `"cpu"`.
* `num_inference_steps`: Preview-stage denoising steps, defaults to 100.
* `shift`: Preview-stage scheduler sigma shift, defaults to 7.0.
* `progress_bar_cmd`: Progress bar, defaults to `tqdm.tqdm`.
* `reference_images`: Ordered reference image list (`list[PIL.Image]`) for image-to-audio-video; the i-th image binds to `<Figure i+1>`, the first is the first-frame reference; defaults to `None`.
* `use_ref_for_uncond`: Whether to keep the reference image in the negative CFG branch, defaults to `False`.
* `use_refiner`: Whether to enable the two-stage refiner to refine to high resolution, defaults to `False`; refiner weights must be loaded additionally when enabled.
* `refiner_height`: Refiner-stage video height, defaults to 1088.
* `refiner_width`: Refiner-stage video width, defaults to 1920.
* `refiner_num_inference_steps`: Refiner-stage denoising steps, defaults to 5.
* `refiner_shift`: Refiner-stage scheduler sigma shift, defaults to 5.0.
* `refiner_cfg_scale`: Refiner-stage CFG scale, defaults to 2.0.
* `refiner_noise_value`: Noise-injection index between the two stages (ZeroSNR DDPM sigma table), defaults to 220; set to 0 to skip.
* `cfg_merge`: Whether to merge the positive and negative CFG branches into a single varlen-batched DiT call, defaults to `False`; automatically disabled when CFG parallelism is enabled.

Preview inference returns `(video, audio, fps)`. The video duration is fixed at 10 seconds: the preview stage outputs 125 frames @12.5fps (512×896); with the refiner enabled, 249 frames @25fps (1088×1920). Audio is always generated by the preview stage.

### VRAM and Hardware

If you run out of VRAM, please enable [VRAM Management](../Pipeline_Usage/VRAM_management.md). We provide recommended low-VRAM configurations for each feature in the example code, see the table in "Model Overview" above. The formal DiT weighs about 899GB (bf16) and the preview DiT about 220GB (bf16); the low-VRAM scripts stream weights from disk via disk offload, which is the recommended way to run on a single GPU. Ample free disk space is required, and inference is significantly slower than keeping weights resident in VRAM.

## Model Training

Training is not yet supported for the MAGI-2 series.