# MAGI-2-preview

MAGI-2-preview is a unified audio-video generation model open-sourced by Sand.ai, with 114B total / 6B activated MoE parameters and a two-stage preview + refiner architecture. It generates 10-second videos with synchronized audio from text or images.

## Installation

Before performing model inference and training, please install DiffSynth-Studio first.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

Audio decoding additionally requires `scipy`, and the example scripts use `write_video_audio` to write MP4 files with an audio track; install them with `pip install scipy soundfile`. For more information on installation, please refer to [Setup Dependencies](../Pipeline_Usage/Setup.md).

## Quick Start

Running the following code will load the [sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview) model for inference. VRAM management is enabled, the framework automatically controls parameter loading based on available VRAM, requiring a minimum of 9GB VRAM (measured peak 5.99–8.71GB at reduced 272p resolution; full-size 540p/1080p peaks grow with activations and have not been measured yet).

```python
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from diffsynth.pipelines.magi2_preview import Magi2PreviewPipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download

vram_config = {
    "offload_dtype": "disk", "offload_device": "disk",
    "onload_dtype": "disk", "onload_device": "disk",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = Magi2PreviewPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="preview/model-*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="refiner/model-*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors", **vram_config),
        ModelConfig(model_id="DiffSynth-Studio/MAGI-2-preview-VAE-Repackage", origin_file_pattern="turbo_vae/turbo_vae.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="vae/Wan2.2_VAE.pth", **vram_config),
    ],
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 16,
)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="magi2/MAGI-2-preview/*",
)
prompt = open("data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.txt").read().strip()
video, audio, fps = pipe(
    prompt=prompt, negative_prompt=pipe.default_negative_prompt, height=512, width=896, seed=42, num_inference_steps=100, cfg_merge=True,
    use_refiner=True, refiner_height=1088, refiner_width=1920,
)
write_video_audio(video, audio, "video_MAGI-2-preview-T2AV.mp4", fps=fps, audio_sample_rate=44100, video_quality=8)
```

## Model Overview

|Model ID|Inference|Low VRAM Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|
|[sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview.py)|-|-|-|-|

## Model Inference

The model is loaded via `Magi2PreviewPipeline.from_pretrained`, see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models) for details.

The input parameters for `Magi2PreviewPipeline` inference include:

* `prompt`: Prompt describing the video content and audio. JSON-structured prompts are supported (automatically rendered into compact Markdown before encoding).
* `negative_prompt`: Negative prompt, defaults to `""`, which uses the built-in default negative prompt (covering visuals, audio and speech).
* `video_cfg_scale`: Classifier-free guidance (CFG) scale for video, defaults to 5.0.
* `audio_cfg_scale`: Classifier-free guidance (CFG) scale for audio, defaults to 7.0.
* `height`: Video height of the preview stage, defaults to 512. Values not divisible by 16 are rounded up to a multiple of 16.
* `width`: Video width of the preview stage, defaults to 896. Values not divisible by 16 are rounded up to a multiple of 16.
* `seconds`: Clip duration in seconds, defaults to 10.0. Only 10s is supported by the model; other values do not produce valid results.
* `seed`: Random seed, defaults to `None`, i.e., fully random.
* `rand_device`: Device for generating random noise, defaults to `"cpu"`.
* `num_inference_steps`: Number of denoising steps in the preview stage, defaults to 100.
* `shift`: Sigma shift parameter of the preview-stage scheduler, defaults to 7.0.
* `progress_bar_cmd`: Progress bar, defaults to `tqdm.tqdm`. Set to `lambda x: x` to disable the progress bar.
* `reference_images`: Ordered list of reference images (`list[PIL.Image]`) for image-to-audio-video generation. The i-th image (0-based) binds to `<Figure i+1>`; the first is the first-frame reference. Images are encoded as reference tokens and do not replace the first-frame latent; defaults to `None`, i.e., text-to-audio-video.
* `use_ref_for_uncond`: Whether to keep the reference image in the negative CFG branch, defaults to `False`.
* `use_refiner`: Whether to enable the two-stage refiner that refines the preview result to high resolution, defaults to `False`. The refiner weights must be loaded additionally when enabled.
* `refiner_height`: Video height of the refiner stage, defaults to 1088.
* `refiner_width`: Video width of the refiner stage, defaults to 1920.
* `refiner_num_inference_steps`: Number of denoising steps in the refiner stage, defaults to 5.
* `refiner_shift`: Sigma shift parameter of the refiner-stage scheduler, defaults to 5.0.
* `refiner_cfg_scale`: Classifier-free guidance (CFG) scale of the refiner stage, defaults to 2.0.
* `refiner_noise_value`: Noise-injection index between the two stages (into the ZeroSNR DDPM sigma table), defaults to 220. Set to 0 to skip noise injection.
* `cfg_merge`: Whether to merge the positive and negative CFG branches into a single varlen-batched DiT call so weights are streamed only once, defaults to `False`. Automatically disabled when CFG parallelism is enabled.

Inference returns `(video, audio, fps)`: a list of video frames, a 44.1kHz stereo audio tensor, and the frame rate. The video duration is fixed at 10 seconds: the preview stage outputs 125 frames @12.5fps (512×896); with the refiner enabled, the output is 249 frames @25fps (1088×1920). Audio is always generated by the preview stage; the refiner only refines the video.

The image-to-audio-video (I2AV) example uses the reference image `data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.jpeg`; T2AV/I2AV prompts are read from `data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.txt`. The example script combines the T2AV and I2AV two-stage calls in a single `MAGI-2-preview.py`.

If you run out of VRAM, please enable [VRAM Management](../Pipeline_Usage/VRAM_management.md). We provide recommended low-VRAM configurations for each feature in the example code, see the table in "Model Overview" above. The preview DiT of MAGI-2-preview weighs about 220GB (bf16); the low-VRAM scripts stream weights from disk via disk offload, which is the recommended way to run this model on a single GPU. About 300GB of free disk space is required, and inference is significantly slower than keeping weights resident in VRAM.

Hardware note: the original MAGI-2-preview library requires 8×Hopper GPUs for inference; the DiffSynth-Studio integration does not depend on FlashAttention-3 / MagiAttention (attention goes through the framework's unified backend) and can run on a single GPU with disk offload. An 8-GPU parallel script is also provided (CFG parallel × Ulysses sequence parallel × expert parallel EP4), see `examples/magi2/model_inference_parallel/MAGI-2-preview.py` (launch with `torchrun --standalone --nproc_per_node=8`).

## Model Training

Training is not yet supported for MAGI-2-preview.