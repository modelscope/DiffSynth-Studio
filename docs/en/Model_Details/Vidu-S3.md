# Vidu-S3

Vidu-S3 is an open-source real-time video generation model from Shengshu Technology. It provides two tasks — Avatar (audio-driven portrait animation) and Editing (reference-image-guided video editing) — each in Mini (Dense) and Pro (MoE) variants, sharing a task-specific Refiner. This integration supports the Mini variants in bf16 and INT8, using a two-stage backbone + refiner architecture with LightVAE streaming decoding.

## Installation

Before inference, install DiffSynth-Studio.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

The Avatar task additionally requires `soundfile` (driving audio) and the `sageattention` / `flash-attn` attention backends. See [Setup](../Pipeline_Usage/Setup.md) for more installation details.

## Quick Start

The following code loads the [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar-Mini model and runs inference.

```python
import torch
import soundfile as sf
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio

pipe = ViduS3Pipeline.from_pretrained(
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
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="tokenizer.json"),
)
prompt = open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_prompt.json").read()
image = Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_image.png")
audio, sample_rate = sf.read("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_audio.wav", always_2d=True, dtype="float32")
audio = torch.from_numpy(audio).transpose(0, 1).unsqueeze(0)
if audio.shape[1] == 1:
    audio = audio.repeat(1, 2, 1)
if sample_rate != 48000:
    audio = torch.nn.functional.interpolate(audio, size=int(round(audio.shape[-1] * 48000 / sample_rate)), mode="linear", align_corners=False)
frames = pipe(task="avatar", prompt=prompt, image=image, audio=audio, duration=60.0, resolution="512", seed=42)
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

Models are loaded via `ViduS3Pipeline.from_pretrained`; see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models).

`ViduS3Pipeline` inference parameters:

* `task`: `"avatar"` (audio-driven portrait) or `"editing"` (reference-image video editing).
* `prompt`: Avatar supports a JSON timeline (`[{"time_range": [start, end], "prompt": ...}]`); Editing uses a single static prompt.
* `image`: Avatar first-frame portrait (PIL Image).
* `audio`: Avatar driving audio, `[1, C, T]` tensor at 48kHz (scripts resample automatically).
* `video`: Editing source video, `[T, 3, H, W]` tensor in `[-1, 1]`.
* `reference_images`: Editing requires 1–2 images (ordered to match `<Image1>/<Image2>` in the prompt); Avatar accepts up to 3 optional images.
* `duration`: Avatar clip length in seconds, 0.5s steps, ≥1s.
* `resolution`: resolution preset (`"512"` is an area preset, scaled to multiples of 16 by aspect ratio).
* `seed`: random seed, default 42.

Avatar returns frames (with driving audio muxed); Editing returns edited video frames. The backbone generates low-resolution chunks causally, the refiner performs 2x latent upsampling and a single refinement step, and LightVAE decodes streaming.

### Quantization and VRAM Notes

* Mini INT8 and Refiner INT8 load through the custom `vidu_w8a8_int8` backend (`preserve_checkpoint_dtype` keeps int8 weights and fp32 scales).
* Pro W4A8 weights are calibrated per TP4 band; single-GPU inference reproduces TP4 math band-by-band (virtual TP) with sharded loading.
* Pro bf16 weights are TP4 pre-sharded and merged at load; use cpu/disk offload when VRAM is insufficient (disk offload merges per layer via `TPMergeDiskMap`).
* Audio encoding (DAC fp32 + wav2vec bf16) runs on CPU to match the offline reference numerics.

## Model Training

Training is not supported for this model (the upstream repository is inference-only and publishes no training configuration).