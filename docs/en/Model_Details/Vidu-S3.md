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

|Model ID|Inference|Low VRAM Inference|Parallel Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/full/Vidu-S3-Mini-Avatar.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_full/Vidu-S3-Mini-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-Mini-Avatar.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-Mini-Avatar.py)|
|[DiffSynth-Studio/Vidu-S3-EntroPack: Avatar-Mini Pruned](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-EntroPack)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Avatar-Pruned.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Avatar-Pruned.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-Avatar-Pruned.py)|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-Mini-Avatar-Pruned.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-Mini-Avatar-Pruned.py)|
|[DiffSynth-Studio/Vidu-S3-EntroPack: Avatar-Mini EntroPack](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-EntroPack)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Avatar-EntroPack.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Avatar-EntroPack.py)|-|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-Mini-Avatar-EntroPack.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-Mini-Avatar-EntroPack.py)|
|[GensPI/Vidu-S3: Avatar-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-INT8-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-INT8-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-INT8-Avatar.py)|-|-|-|-|
| Vidu-S3 | [DiffSynth-Studio/Vidu-S3-VTuber](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-VTuber) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-VTuber.py) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-VTuber.py) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-VTuber.py) | - | - | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-VTuber.sh) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-VTuber.py) |
| Vidu-S3 | [DiffSynth-Studio/Vidu-S3-VTuber: Highres](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-VTuber) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-VTuber-Highres.py) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-VTuber-Highres.py) | [code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-VTuber-Highres.py) | - | - | - | - |
|[GensPI/Vidu-S3: Editing-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/full/Vidu-S3-Mini-Editing.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_full/Vidu-S3-Mini-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-Mini-Editing.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-Mini-Editing.py)|
|[DiffSynth-Studio/Vidu-S3-EntroPack: Editing-Mini Pruned](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-EntroPack)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Editing-Pruned.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Editing-Pruned.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-Editing-Pruned.py)|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-Mini-Editing-Pruned.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-Mini-Editing-Pruned.py)|
|[DiffSynth-Studio/Vidu-S3-EntroPack: Editing-Mini EntroPack](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-EntroPack)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Editing-EntroPack.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-Editing-EntroPack.py)|-|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/lora/Vidu-S3-Mini-Editing-EntroPack.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/validate_lora/Vidu-S3-Mini-Editing-EntroPack.py)|
|[GensPI/Vidu-S3: Editing-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-INT8-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Mini-INT8-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-INT8-Editing.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Avatar-Pro bf16](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Pro-Avatar.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Avatar-Pro W4A8](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-W4A8-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-W4A8-Avatar.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Pro-W4A8-Avatar.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Editing-Pro bf16](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Pro-Editing.py)|-|-|-|-|
|[DiffSynth-Studio/Vidu-S3-Repackage: Editing-Pro W4A8](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-W4A8-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_low_vram/Vidu-S3-Pro-W4A8-Editing.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference_parallel/Vidu-S3-Pro-W4A8-Editing.py)|-|-|-|-|

## Model Inference

Vidu-S3 exposes the following pipelines:

* `ViduS3AvatarPipeline` (`diffsynth.pipelines.vidu_s3`) — audio-driven portrait animation (IA2V).
* `ViduS3EditingPipeline` (`diffsynth.pipelines.vidu_s3_editing`) — reference-image-guided video editing (V2V).
* `ViduS3AvatarStreamingPipeline` (`diffsynth.pipelines.vidu_s3_streaming`) — strictly causal streaming variant of Avatar, consuming and emitting one 0.5s chunk at a time.

Models are loaded via `from_pretrained`; see [Loading Models](../Pipeline_Usage/Model_Inference.md#loading-models). These pipelines return a list of PIL images, using a backbone that generates low-resolution chunks causally, a refiner that performs 2x latent upsampling with a single refinement step, and LightVAE streaming decoding.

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
* `audio` accepts a `[C, T]` or `[1, C, T]` waveform tensor. For silent driving, pass a zero tensor.
* `audio_sample_rate` specifies the input audio sample rate and defaults to 48000 Hz. Audio is automatically resampled based on this value.
* `references`: optional reference images grouped by time segment; `references[i]` is the active set for segment i (up to 3 images per segment, `[]` means no reference image in that segment).
* `reference_time_ranges`: `[start, end]` second pairs aligned with `references`, applied at 0.5s chunk granularity (`start <= t < end`). Time not covered by any range uses no reference image, and the last segment is not extended. May be omitted for a single set (defaults to `[0, duration]`).
* `context_video`: optional list of context video frames (PIL Images) aligned frame-by-frame with the generated video at 24 fps; `1 + duration*24` frames are used, padded with black frames if shorter and truncated if longer. Avatar-Mini only.
* `duration`: clip length in seconds, 0.5s steps, ≥1s.
* `height` / `width`: resolution in pixels (default `512×512`), rounded to multiples of 16; with `use_refiner=True` **the output video is 2× these values** (default output `1024×1024`), with `False` it matches them. Reference images are fitted to the `height*width` area keeping their own aspect ratio.
* `seed`: random seed, default 42.
* `kv_compress_config`: optional list of compression stages for the backbone KV-Cache; `None` (default) disables compression. For example `[{"method": "entropack", "target_bpp": 8.0}]`, where `target_bpp` is the number of bits per value after compression (bf16 stores 16), giving a compression ratio of about `16 / target_bpp`. See [Context Compression](../Pipeline_Usage/KV_Cache_Compression.md) for the available stages and values.
* `use_refiner`: `True` (default) runs the refiner and outputs 2× resolution; `False` skips the refiner and decodes the backbone latents directly with the VAE, giving 1× resolution at roughly half the runtime, without loading refiner weights.

### Streaming Avatar (`ViduS3AvatarStreamingPipeline`)

`ViduS3AvatarStreamingPipeline` subclasses `ViduS3AvatarPipeline` and loads weights the same way, but replaces whole-clip generation with **strictly causal streaming**: each call receives only the current 0.5s of input — no total duration and no future audio are required — and returns the frames for that chunk.

```python
from diffsynth.pipelines.vidu_s3_streaming import ViduS3AvatarStreamingPipeline

pipe = ViduS3AvatarStreamingPipeline.from_pretrained(...)  # same arguments as ViduS3AvatarPipeline
pipe.init(first_frame, height=688, width=384, seed=42)
images = []
for chunk_id in range(20):  # 10 seconds = 20 chunks of 0.5s
    chunk = audio[..., chunk_id * 24000:(chunk_id + 1) * 24000]
    images += pipe(prompt=prompt, audio=chunk, audio_sample_rate=48000)
pipe.clear()
```

`init(first_frame, height=512, width=512, seed=42, rand_device="cpu", use_refiner=True, kv_compress_config=None)` starts a new stream:

* `first_frame` / `height` / `width` / `seed` / `rand_device` / `kv_compress_config`: same meaning as in the offline Avatar pipeline.
* `use_refiner`: `True` (default) runs the refiner and outputs 2× resolution; `False` skips the refiner and decodes backbone latents directly with LightVAE, outputting 1× resolution without loading refiner weights.

`__call__(prompt, audio, audio_sample_rate=48000, references=None, context_video=None)` generates one chunk; every input applies to that chunk only:

* `prompt`: prompt string for this chunk. Prompts already encoded hit the cache, so the text encoder is not run again.
* `audio` / `audio_sample_rate`: the 0.5s of audio for this chunk (24000 samples at 48 kHz), shaped `[C, T]` or `[1, C, T]`, zero-padded if shorter; a zero tensor means silent driving.
* `references`: reference images active in this chunk (up to 3).
* `context_video`: the 12 context frames for this chunk (Avatar-Mini only).

`clear()` resets the backbone KV-Cache and the refiner / LightVAE streaming state to start a new sequence; the prompt embedding cache is kept, and `init()` calls it internally.

Output and state:

* The first call returns 13 frames (the anchor frame from `first_frame` plus 12), later calls return 12 each, matching the offline `1 + 12N` layout.
* Cross-chunk state (backbone sliding-window KV, refiner window, LightVAE causal cache, noise generators) is maintained inside the pipeline, so memory does not grow with stream length.

See the streaming block at the end of [Vidu-S3-Mini-Avatar.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Avatar.py) for a complete call.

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
* `height` / `width`: resolution in pixels (default `512×512`), rounded to multiples of 16; with `use_refiner=True` **the output video is 2× these values** (default output `1024×1024`), with `False` it matches them. Reference images are fitted to the `height*width` area keeping their own aspect ratio.
* `seed`: random seed, default 42.
* `kv_compress_config`: optional list of compression stages for the backbone KV-Cache; `None` (default) disables compression. For example `[{"method": "entropack", "target_bpp": 8.0}]`, where `target_bpp` is the number of bits per value after compression (bf16 stores 16), giving a compression ratio of about `16 / target_bpp`. See [Context Compression](../Pipeline_Usage/KV_Cache_Compression.md) for the available stages and values.
* `use_refiner`: `True` (default) runs the refiner and outputs 2× resolution; `False` skips the refiner and decodes the backbone latents directly with the VAE, giving 1× resolution at roughly half the runtime, without loading refiner weights.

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
* `height` / `width`: input video resolution in pixels, rounded to multiples of 16; **the output is always 2×**. For native-resolution super-resolution of a source video, pass the source resolution (rounded to multiples of 16).
* `first_frame` (Avatar only): clean HR anchor for the first refined window; **default `None` means no anchor — every frame, including the first, is refined and upsampled**; when provided, the first window is anchored by its 2x encoding.
* `audio` and `audio_sample_rate` (Avatar only) follow the same conventions as Avatar generation. The default sample rate is 48000 Hz. Pass `audio=None` for silent refinement. The Avatar refiner uses audio to refine the mouth region. Use the Editing pipeline for generic video super-resolution.
* `seed` / `rand_device` / `progress_bar_cmd`: same as `__call__`.

Notes:

* Only the refiner + LightVAE + Wan VAE need to be loaded (Avatar additionally audio_vae + wav2vec); no backbone or text encoder.

### Quantization and VRAM Notes

* Native Mini INT8 and Refiner INT8 load through the custom `vidu_w8a8_int8` backend, with mixed group sizes (fc1=128, fc2=64).
* Pro (MoE) W4A8 ships single-GPU-native pre-quantized weights loaded through the `vidu_w4a8` method (4-bit sign-magnitude packing + G16 uint8 group scales + fp32 channel scales); Pro bf16 ships single-GPU-native full-precision weights without TP sharding.
* Native-dtype tensors such as fp32 quantization scales are preserved end-to-end by `DtypeGuardMixin` and device-only transfer paths; see [VRAM Management](../API_Reference/core/vram.md).
* Use cpu/disk offload when VRAM is insufficient; see the `model_inference_low_vram` scripts for a disk-offload configuration. Fast wrappers provide pin_memory and asynchronous weight prefetch acceleration.

## Model Training

The original BF16 backbones support full and LoRA training. The Pruned and EntroPack backbones support LoRA training. Training is currently unavailable for the native INT8 backbones, Pro models and refiners.

Use [`train.py`](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/train.py) for Vidu-S3 Avatar-Mini and [`train_editing.py`](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/train_editing.py) for Editing-Mini. Both scripts accept the following parameters.

* General Training Parameters
    * Dataset Configuration
        * `--dataset_base_path` — Root directory of the dataset.
        * `--dataset_metadata_path` — Path to the dataset metadata file.
        * `--dataset_repeat` — Number of dataset repeats per epoch.
        * `--dataset_num_workers` — Number of worker processes per DataLoader.
        * `--data_file_keys` — Comma-separated list of media fields to load.
    * Model Loading Configuration
        * `--model_paths` — Paths to load models from, in JSON format.
        * `--model_id_with_origin_paths` — Model IDs with original paths, separated by commas.
        * `--extra_inputs` — Comma-separated list of additional fields to pass to the pipeline.
        * `--fp8_models` — Models to load in FP8 format, currently only supported for models whose parameters are not updated by gradients.
        * `--quant_options` — Dynamic quantization settings in the form `<model_string>:<method>[/<exclude_modules>]`. Separate entries with semicolons.
    * Basic Training Configuration
        * `--learning_rate` — Learning rate.
        * `--num_epochs` — Number of training epochs.
        * `--trainable_models` — Models to train in full. The Vidu-S3 scripts specify `dit`.
        * `--find_unused_parameters` — Detect unused parameters during DDP training.
        * `--weight_decay` — Weight decay coefficient.
        * `--task` — Training task, defaults to `sft`.
    * Output Configuration
        * `--output_path` — Output directory for cached inputs or model checkpoints.
        * `--remove_prefix_in_ckpt` — Prefix to remove from parameter names when saving checkpoints.
        * `--save_steps` — Number of steps between checkpoints. If omitted, save after each epoch.
    * LoRA Configuration
        * `--lora_base_model` — Model to which LoRA is applied. The examples use `dit`.
        * `--lora_target_modules` — Comma-separated list of target modules for LoRA.
        * `--lora_rank` — LoRA rank. Defaults to 32.
        * `--lora_checkpoint` — Path to LoRA checkpoint.
        * `--preset_lora_path` — Path to preset LoRA checkpoint for LoRA differential training.
        * `--preset_lora_model` — Which model to integrate preset LoRA into, e.g., `dit`.
    * Gradient Configuration
        * `--use_gradient_checkpointing` — Whether to enable gradient checkpointing.
        * `--use_gradient_checkpointing_offload` — Offload gradient checkpoints to CPU memory.
        * `--enable_grad_on_past_chunks` — Enabled by default. Gradients from the target loss flow through the KV cache to all preceding chunks. GPU memory usage increases with history length. Use `--no-enable_grad_on_past_chunks` to limit backpropagation to the target chunk. For two-stage training, you can change this setting during `sft:train` and reuse the existing cache.
        * `--gradient_accumulation_steps` — Number of gradient accumulation steps.
    * Resolution Configuration
        * `--height` — Video frame height. Omit both `--height` and `--width` for dynamic resolution.
        * `--width` — Video frame width.
        * `--max_pixels` — Maximum pixels per frame at dynamic resolution. The examples use `262144`.
        * `--num_frames` — Maximum number of frames to read from the start of a video. The examples use `121`.
* Vidu-S3 Specific Parameters
    * `--tokenizer_path` — Path to the T5Gemma tokenizer. Defaults to `google/t5gemma-9b-9b-prefixlm-it`.
    * `--initialize_model_on_cpu` — Initialize models on the CPU.

### Dataset Configuration

Download the example dataset with the following command.

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

Set `--dataset_base_path` to the dataset root and `--dataset_metadata_path` to the `metadata.json` file in that directory. The file contains a JSON array with one object per sample. Specify media paths relative to the dataset root.

| Task | `--data_file_keys` | `--extra_inputs` |
| --- | --- | --- |
| Avatar-Mini | `video,input_audio` | `input_audio` |
| Editing-Mini | `video,source_video,reference_images` | `reference_images` |

**Avatar-Mini** uses the example metadata at `data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/metadata.json`.

```json
[
  {
    "video": "video.mp4",
    "prompts": ["A girl is very happy, she is speaking in english: “I enjoy working with Diffsynth-Studio, it's a perfect framework.”"],
    "time_ranges": [[0.0, 5.0]],
    "input_audio": "video.mp4"
  }
]
```

* Set `video` and `input_audio` to the same video file with its full audio track. The script uses the first frame as the conditioning image and skips the corresponding audio.
* `--silent_on_missing_audio` is enabled by default. If you omit `input_audio` or the video has no readable audio track, the script creates a 48 kHz stereo zero waveform matching the sampled duration. When present, `input_audio` must be a video path. An explicit `null` is unsupported. To disable this fallback, pass `--no-silent_on_missing_audio` during `sft` or `sft:data_process`.
* Each entry in `prompts` has a matching interval in `time_ranges`, given as `[start, end]` in seconds.
* `references` (optional) groups reference images by time interval, with up to three images per group. Add `references` to both `--data_file_keys` and `--extra_inputs`. Use `"references": [["ref.png"]]` for one image throughout the video. For multiple groups, provide matching `reference_time_ranges` and add that field to `--extra_inputs`.

> **Avatar duration**
>
> At 24 fps, the loader rounds the frame count down to `12k+1`. Include **at least 25 frames**, counting the first frame. A 121-frame clip covers 5 seconds. The duration `(frame count - 1) / 24` must be at least 1 second and a multiple of 0.5 seconds. Otherwise, the pipeline raises `ValueError: avatar duration must be >=1s in 0.5s steps`.

**Editing-Mini** uses the example metadata at `data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/metadata.json`.

```json
[
  {
    "video": "editing_example_target.mp4",
    "source_video": "editing_example_source_24fps.mp4",
    "prompt": "Replace the subject with <Image1> and the background with <Image2>. Preserve the original movement.",
    "reference_images": ["editing_example_subject.webp", "editing_example_background.png"]
  }
]
```

* `source_video` is the original video and `video` is the edited target. Align them frame by frame. The loader samples both at 24 fps and rounds the frame count down to `4k+1`.
* `prompt` contains a single editing instruction.
* `reference_images` lists up to two images in the order of `<Image1>` and `<Image2>` in the instruction. Use `[]` to take the first frame of the source video as the reference.

For guidance on writing training scripts, see [Model Training](../Pipeline_Usage/Model_Training.md). For advanced training algorithms, see [Training Framework Overview](https://github.com/modelscope/DiffSynth-Studio/tree/main/docs/en/Training/).
