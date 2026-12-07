# Vidu-S3

Vidu-S3 is an open-source real-time video generation model from Shengshu Technology. It provides two tasks — Avatar (audio-driven portrait animation) and Editing (reference-image-guided video editing) — each in Mini (Dense) and Pro (MoE) variants, sharing a task-specific Refiner. This integration supports the Mini variants in bf16 and INT8, using a two-stage backbone + refiner architecture with LightVAE streaming decoding.

## Installation

Before inference, install DiffSynth-Studio.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

The Avatar task additionally requires `torchcodec` / `torchaudio` (driving audio I/O and resampling via `diffsynth.utils.data.audio`) and the `sageattention` / `flash-attn` attention backends. See [Setup](../Pipeline_Usage/Setup.md) for more installation details.

## Quick Start

The following code loads the [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar-Mini model and runs inference.

```python
import json
import torch
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from diffsynth.utils.data.audio_video import write_video_audio

def load_timeline(path):
    data = json.load(open(path))
    return [seg["prompt"] for seg in data], [seg["time_range"] for seg in data]

pipe = ViduS3AvatarPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="avatar-mini/backbone/bf16/model-*.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/avatar/quantized/model-*.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors"),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
)
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_prompt.json")
first_frame = Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_image.png")
audio, sample_rate = read_audio("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_audio.wav", resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
frames = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, audio=audio, duration=60.0, seed=42)
images = [Image.fromarray(((f.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).to(torch.uint8).numpy()) for f in frames]
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :frames.shape[0] * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-IA2V.mp4", fps=24, audio_sample_rate=48000)
```

## Model Overview

|Model ID|Inference|Low-VRAM Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-INT8-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-INT8-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-V2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-INT8-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-INT8-V2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Pro W4A8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-W4A8-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-W4A8-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Pro W4A8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-W4A8-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-W4A8-V2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Pro bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Pro bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-V2V.py)|-|-|-|-|

## Model Inference

Vidu-S3 exposes two separate pipelines with distinct input signatures:

* `ViduS3AvatarPipeline` (`diffsynth.pipelines.vidu_s3`) — audio-driven portrait animation (IA2V).
* `ViduS3EditingPipeline` (`diffsynth.pipelines.vidu_s3_editing`) — reference-image-guided video editing (V2V).

Models are loaded via `from_pretrained`; see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models).

### Avatar (`ViduS3AvatarPipeline`)

```python
import json
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig

def load_timeline(path):
    data = json.load(open(path))
    return [seg["prompt"] for seg in data], [seg["time_range"] for seg in data]

pipe = ViduS3AvatarPipeline.from_pretrained(torch_dtype=torch.bfloat16, model_configs=[...], tokenizer_config=...)
prompts, time_ranges = load_timeline("avatar_example_prompt.json")
frames = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, audio=audio, duration=60.0, seed=42)
```

Parameters:

* `prompts`: list of prompt strings, one per time segment (each a structured caption).
* `time_ranges`: list of `[start, end]` second pairs, aligned with `prompts`; segments must not overlap (gaps reuse the previous segment), and the last segment is extended to `duration`. A `load_timeline` helper (see Quick Start) converts the default timeline JSON (`[{"time_range": [start, end], "prompt": ...}]`) into these two lists.
* `first_frame`: first-frame portrait (PIL Image); the output video's first frame is anchored to it.
* `audio`: driving audio, `[1, C, T]` tensor at 48kHz (scripts resample automatically).
* `reference_images`: up to 3 optional reference images.
* `duration`: clip length in seconds, 0.5s steps, ≥1s.
* `height` / `width`: output resolution in pixels (default `512×512`), rounded to multiples of 16. Their product is the target area; reference images are fitted to this same area keeping their own aspect ratio. Recommended area presets: `512×512` (≈512²), `720p` (≈960²), `1080p` (≈1440²) — pick `height`/`width` by your aspect ratio so that `height*width` ≈ the preset area.
* `seed`: random seed, default 42.

### Editing (`ViduS3EditingPipeline`)

```python
import torch, imageio.v2 as imageio
from PIL import Image
from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingPipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio

pipe = ViduS3EditingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="editing-mini/backbone/bf16/model-*.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/editing/quantized/model-*.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors"),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
)
prompt = open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_prompt.txt").read()
reader = imageio.get_reader("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_source.mp4")
video = torch.stack([torch.from_numpy(f).permute(2, 0, 1).float() / 127.5 - 1 for f in reader][:25])
reference_images = [
    Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_subject.webp"),
    Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_background.png"),
]
frames = pipe(prompt=prompt, video=video, reference_images=reference_images, seed=42)
images = [Image.fromarray(((f.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).to(torch.uint8).numpy()) for f in frames]
write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Mini-V2V.mp4", fps=24)
```

Parameters:

* `prompt`: a single static prompt.
* `video`: source video, `[T, 3, H, W]` tensor in `[-1, 1]`.
* `reference_images`: 1–2 images, ordered to match `<Image1>/<Image2>` in the prompt.
* `height` / `width`: output resolution in pixels (default `512×512`), rounded to multiples of 16. Reference images are fitted to the `height*width` area keeping their own aspect ratio. Recommended area presets: `512²`, `960²` (720p), `1440²` (1080p).
* `seed`: random seed, default 42.

Avatar returns frames (with driving audio muxed); Editing returns edited video frames. The backbone generates low-resolution chunks causally, the refiner performs 2x latent upsampling and a single refinement step, and LightVAE decodes streaming. The shared refiner/decode stage (`refine_and_decode`) lives on `ViduS3AvatarPipeline` and is reused by `ViduS3EditingPipeline`.

### Quantization and VRAM Notes

* Mini INT8 and Refiner INT8 load through the custom `vidu_w8a8_int8` backend (`preserve_checkpoint_dtype` keeps int8 weights and fp32 scales).
* Pro W4A8 weights are calibrated per TP4 band; single-GPU inference reproduces TP4 math band-by-band (virtual TP) with sharded loading.
* Pro bf16 weights are TP4 pre-sharded and merged at load; use cpu/disk offload when VRAM is insufficient (disk offload merges per layer via `TPMergeDiskMap`).
* Audio encoding (DAC fp32 + wav2vec bf16) runs on CPU to match the offline reference numerics.

## Model Training

Training is not supported for this model (the upstream repository is inference-only and publishes no training configuration).