# Vidu-S3

Vidu-S3 ([GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)) is an open-source real-time video generation model from Shengshu Technology. It provides two tasks — Avatar (audio-driven portrait animation) and Editing (reference-image-guided video editing) — sharing a task-specific Refiner. The Mini (Dense) variants are available in bf16 and INT8; the Pro (MoE) weights are repackaged from the original tensor-parallel (TP4) sharded release into single-GPU-native bf16 and W4A8 weights ([DiffSynth-Studio/Vidu-S3-Repackage](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)) to support single-GPU offload inference. Both use a two-stage backbone + refiner architecture with LightVAE streaming decoding.

## Installation

Before performing model inference and training, please install DiffSynth-Studio first.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

For more information on installation, please refer to [Setup Dependencies](../Pipeline_Usage/Setup.md).

The Avatar task additionally requires `torchcodec` / `torchaudio` for driving-audio I/O and resampling. The examples use the `sage_attention_8bit` attention backend, which requires `sageattention`; when it is unavailable the operator falls back to PyTorch SDPA.

## Quick Start

Running the following code will load the [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar-Mini model for inference. VRAM management is enabled, the framework automatically controls parameter loading based on available VRAM, requiring a minimum of 24GB VRAM.

```python
import os
# Attention backend. Replace with any available implementation, e.g.
# "flash_attention_3", "flash_attention_2", "sage_attention", "xformers", "torch".
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import json
import torch
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio
from diffsynth.core.quant import QuantizeConfig, MixedQuantizeConfig
from modelscope import dataset_snapshot_download

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
}
quantize = MixedQuantizeConfig(configs=[
    QuantizeConfig(method="entropack_lossy_quant", exclude_modules=["c_mlp.linear_fc1", "c_mlp.linear_fc2"], backend_config_kwargs={"target_bpp": 4}),
    QuantizeConfig(method="entropack_lossy_quant", target_modules=["c_mlp.linear_fc1", "c_mlp.linear_fc2"], backend_config_kwargs={"target_bpp": 6}),
])
def load_timeline(path):
    data = json.load(open(path))
    return [seg["prompt"] for seg in data], [seg["time_range"] for seg in data]


register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
pipe = ViduS3AvatarPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="avatar-mini/backbone/bf16/model-*.safetensors", **vram_config, quantize=quantize),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/avatar/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config, quantize=quantize),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./", **vram_config),
)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Mini-Avatar/*",
)
# Speech-driven avatar.
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_prompt.json")
first_frame = Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_image.png")
audio, sample_rate = read_audio("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_audio.wav", resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, height=688, width=384, audio=audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar.mp4", fps=24, audio_sample_rate=48000)

# Silent audio: motion driven by prompt only.
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_prompt_silent.json")
silent_audio = torch.zeros_like(audio)
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, height=688, width=384, audio=silent_audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), silent_audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-Silent.mp4", fps=24, audio_sample_rate=48000)

# Speech-driven avatar with a reference image.
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_prompt_reference.json")
reference_images = [Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/plush_bear.png")]
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame,
              references=[[], reference_images], reference_time_ranges=[[0.0, 5.0], [5.0, 10.0]],
              height=688, width=384, audio=audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-Reference.mp4", fps=24, audio_sample_rate=48000)

# Enable KV-Cache compression to reduce memory.
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame,
              references=[[], reference_images], reference_time_ranges=[[0.0, 5.0], [5.0, 10.0]],
              height=688, width=384, audio=audio, duration=10, seed=42,
              kv_compress_config=[{"method": "entropack", "target_bpp": 4.0}])
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-Reference-EntroPack.mp4", fps=24, audio_sample_rate=48000)
```

## Model Overview

|Model ID|Inference|Low VRAM Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Avatar.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-INT8-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-INT8-Avatar.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Editing.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-INT8-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-INT8-Editing.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Avatar-Pro bf16](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-Avatar.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Avatar-Pro W4A8](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-W4A8-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-W4A8-Avatar.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Editing-Pro bf16](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-Editing.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Editing-Pro W4A8](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-W4A8-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-W4A8-Editing.py)|-|-|-|-|

## Model Inference

Vidu-S3 exposes two separate pipelines with distinct input signatures:

* `ViduS3AvatarPipeline` (`diffsynth.pipelines.vidu_s3`) — audio-driven portrait animation (IA2V).
* `ViduS3EditingPipeline` (`diffsynth.pipelines.vidu_s3_editing`) — reference-image-guided video editing (V2V).

Models are loaded via `from_pretrained`; see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models). Both pipelines return a list of PIL images, using a backbone that generates low-resolution chunks causally, a refiner that performs 2x latent upsampling with a single refinement step, and LightVAE streaming decoding.

### Attention Backend

The examples select the `sage_attention_8bit` operator (`diffsynth.utils.custom_ops`), an INT8/FP8 SageAttention kernel registered into the framework's attention dispatch. Set the environment variable **before** importing the pipeline, and register the operator before inference:

```python
import os
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
```

You can replace `"sage_attention_8bit"` with any available implementation (`flash_attention_3`, `flash_attention_2`, `sage_attention`, `xformers`, `torch`). On non-CUDA devices, or when `sageattention` is not installed, `sage_attention_8bit` falls back to PyTorch SDPA.

### Avatar (`ViduS3AvatarPipeline`)

```python
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, audio=audio, height=688, width=384, duration=10, seed=42)
```

Parameters:

* `prompts`: list of prompt strings, one per time segment (each a structured caption).
* `time_ranges`: list of `[start, end]` second pairs, aligned with `prompts`; segments must not overlap (gaps reuse the previous segment), and the last segment is extended to `duration`. A `load_timeline` helper (see Quick Start) converts the default timeline JSON (`[{"time_range": [start, end], "prompt": ...}]`) into these two lists.
* `first_frame`: first-frame portrait (PIL Image); the output video's first frame is anchored to it.
* `audio`: driving audio, `[1, C, T]` tensor at 48kHz (scripts resample automatically). If no audio is available, pass an all-zero tensor of the same shape (silent driving), with `T = duration * 48000`.
* `references`: optional reference images grouped by time segment; `references[i]` is the active set for segment i (up to 3 images per segment, `[]` means no reference image in that segment).
* `reference_time_ranges`: `[start, end]` second pairs aligned with `references`, applied at 0.5s chunk granularity (`start <= t < end`). Time not covered by any range uses no reference image, and the last segment is not extended. May be omitted for a single set (defaults to `[0, duration]`).
* `duration`: clip length in seconds, 0.5s steps, ≥1s.
* `height` / `width`: output resolution in pixels (default `512×512`), rounded to multiples of 16. Their product is the target area; reference images are fitted to this same area keeping their own aspect ratio. Recommended area presets: `512×512` (≈512²), `720p` (≈960²), `1080p` (≈1440²) — pick `height`/`width` by your aspect ratio so that `height*width` ≈ the preset area.
* `seed`: random seed, default 42.
* `kv_compress_config`: optional list of compression stages for the backbone KV-Cache; `None` (default) disables compression. For example `[{"method": "entropack", "target_bpp": 8.0}]`, where `target_bpp` is the number of bits per value after compression (bf16 stores 16), giving a compression ratio of about `16 / target_bpp`. See [Context Compression](../Pipeline_Usage/KV_Cache_Compression.md) for the available stages and values.

### Editing (`ViduS3EditingPipeline`)

```python
import os
# Attention backend. Replace with any available implementation, e.g.
# "flash_attention_3", "flash_attention_2", "sage_attention", "xformers", "torch".
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import torch
from diffsynth.utils.data import VideoData
from PIL import Image
from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingPipeline, ModelConfig
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio
from diffsynth.core.quant import QuantizeConfig, MixedQuantizeConfig
from modelscope import dataset_snapshot_download

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
}
quantize = MixedQuantizeConfig(configs=[
    QuantizeConfig(method="entropack_lossy_quant", exclude_modules=["c_mlp.linear_fc1", "c_mlp.linear_fc2"], backend_config_kwargs={"target_bpp": 4}),
    QuantizeConfig(method="entropack_lossy_quant", target_modules=["c_mlp.linear_fc1", "c_mlp.linear_fc2"], backend_config_kwargs={"target_bpp": 6}),
])
register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
pipe = ViduS3EditingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="editing-mini/backbone/bf16/model-*.safetensors", **vram_config, quantize=quantize),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/editing/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config, quantize=quantize),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./", **vram_config),
)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Mini-Editing/*",
)
prompt = open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_prompt.txt").read()
video_data = VideoData("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_source.mp4")
video = [video_data[i] for i in range(241)]  # ~10s at 24fps (4k+1 frames)
reference_images = [
    Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_subject.webp"),
    Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_background.png"),
]
images = pipe(prompt=prompt, video=video, reference_images=reference_images, height=624, width=416, seed=42)
write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Mini-Editing.mp4", fps=24)

# Enable KV-Cache compression to reduce memory.
images = pipe(prompt=prompt, video=video, reference_images=reference_images, height=624, width=416, seed=42,
              kv_compress_config=[{"method": "entropack", "target_bpp": 4.0}])
write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Mini-Editing-EntroPack.mp4", fps=24)
```

Parameters:

* `prompt`: a single static prompt.
* `video`: source video as a list of PIL images. The frame count is truncated down to `4k+1` to match the causal chunk structure; the output duration mirrors the input. `VideoData` reads a video file into indexable PIL frames.
* `reference_images`: 0–2 images, ordered to match `<Image1>/<Image2>` in the prompt. With no reference image the edit is text-guided.
* `height` / `width`: output resolution in pixels (default `512×512`), rounded to multiples of 16. Reference images are fitted to the `height*width` area keeping their own aspect ratio. Recommended area presets: `512²`, `960²` (720p), `1440²` (1080p).
* `seed`: random seed, default 42.
* `kv_compress_config`: optional list of compression stages for the backbone KV-Cache; `None` (default) disables compression. For example `[{"method": "entropack", "target_bpp": 8.0}]`, where `target_bpp` is the number of bits per value after compression (bf16 stores 16), giving a compression ratio of about `16 / target_bpp`. See [Context Compression](../Pipeline_Usage/KV_Cache_Compression.md) for the available stages and values.

Editing has no audio branch; its output is silent video — mux the source audio separately if needed.

### Video Refinement (`refine_video`)

Both pipelines expose `refine_video`: skip the backbone and use only the refiner to refine/upsample an input video 2x. Suitable for video enhancement and perceptual super-resolution.

```python
# Editing: purely visual conditioning, no extra inputs; recommended for generic video super-resolution
images = pipe.refine_video(video, height=1168, width=784, seed=42)  # input 784x1168 -> output 1568x2336

# Avatar: audio-conditioned, for refining audio-aligned digital-human videos
images = pipe.refine_video(video, height=688, width=384, audio=audio, seed=42)
```

Parameters:

* `video`: list of PIL images. Frame count is truncated down: Editing to `4k+1`, Avatar to `12k+1` (1 head latent frame + 3 latent frames per body chunk).
* `height` / `width`: **input (LR) resolution**, rounded to multiples of 16; **the output is always 2x**. For native-resolution super-resolution of a source video, pass the source resolution (rounded to multiples of 16).
* `first_frame` (Avatar only): clean HR anchor for the first refined window; **default `None` means no anchor — every frame, including the first, is refined and upsampled**; when provided, the first window is anchored by its 2x encoding.
* `audio` (Avatar only): driving audio `[1, C, T]` at 48kHz; `None` fills zero audio (silent refinement). The Avatar refiner uses audio to refine the mouth region; prefer the Editing pipeline for generic video super-resolution.
* `seed` / `rand_device` / `progress_bar_cmd`: same as `__call__`.

Notes:

* Only the refiner + LightVAE + Wan VAE need to be loaded (Avatar additionally audio_vae + wav2vec); no backbone or text encoder.

### Quantization and VRAM Notes

* Mini INT8 and Refiner INT8 load through the custom `vidu_w8a8_int8` backend, with mixed group sizes (fc1=128, fc2=64).
* Pro (MoE) W4A8 ships single-GPU-native pre-quantized weights loaded through the `vidu_w4a8` method (4-bit sign-magnitude packing + G16 uint8 group scales + fp32 channel scales); Pro bf16 ships single-GPU-native full-precision weights without TP sharding.
* Native-dtype tensors such as fp32 quantization scales are preserved end-to-end by `DtypeGuardMixin` and device-only transfer paths; see [VRAM Management](../API_Reference/core/vram.md).
* Use cpu/disk offload when VRAM is insufficient; see the `model_inference_low_vram` scripts for a disk-offload configuration. Fast wrappers provide pin_memory and asynchronous weight prefetch acceleration.

### Example Dataset

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

## Model Training

Vidu-S3 is inference-only; training is not supported.