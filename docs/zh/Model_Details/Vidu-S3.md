# Vidu-S3

Vidu-S3 是生数科技开源的实时视频生成模型，包含 Avatar（音频驱动人像动画）与 Editing（参考图引导视频编辑）两个任务，各有 Mini（Dense）与 Pro（MoE）两种规格，并共享任务专属 Refiner。本接入支持 Mini 规格的 bf16 与 INT8 权重，采用 backbone + refiner 两级架构与 LightVAE 流式解码。

## 安装

在使用本项目进行模型推理前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

Avatar 任务额外依赖 `torchcodec` / `torchaudio`（通过 `diffsynth.utils.data.audio` 进行驱动音频读取与重采样）与 `sageattention`、`flash-attn`（注意力后端）。更多关于安装的信息，请参考[安装依赖](../Pipeline_Usage/Setup.md)。

## 快速开始

运行以下代码可以快速加载 [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar-Mini 模型并进行推理。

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

## 模型总览

|模型 ID|推理|低显存推理|全量训练|全量训练后验证|LoRA 训练|LoRA 训练后验证|
|-|-|-|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-INT8-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-INT8-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Mini bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-V2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Mini INT8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Mini-INT8-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Mini-INT8-V2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Pro W4A8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-W4A8-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-W4A8-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Pro W4A8](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-W4A8-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-W4A8-V2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Avatar-Pro bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-IA2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-IA2V.py)|-|-|-|-|
|[GensPI/Vidu-S3: Editing-Pro bf16](https://huggingface.co/GensPI/Vidu-S3)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference/Vidu-S3-Pro-V2V.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidus3/model_inference_low_vram/Vidu-S3-Pro-V2V.py)|-|-|-|-|

## 模型推理

Vidu-S3 提供两个输入规范不同的独立 pipeline：

* `ViduS3AvatarPipeline`（`diffsynth.pipelines.vidu_s3`）——音频驱动人像动画（IA2V）。
* `ViduS3EditingPipeline`（`diffsynth.pipelines.vidu_s3_editing`）——参考图引导视频编辑（V2V）。

模型通过 `from_pretrained` 加载，详见[加载模型](../Pipeline_Usage/Model_Inference.md#加载模型)。

### Avatar（`ViduS3AvatarPipeline`）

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

输入参数：

* `prompts`: 提示词字符串列表，每个时间段一条（结构化 caption）。
* `time_ranges`: `[start, end]` 秒数对列表，与 `prompts` 一一对应；段不可重叠（间隙沿用前一段），末段自动延展到 `duration`。可用 `load_timeline` 辅助函数（见快速开始）把默认时间线 JSON（`[{"time_range": [start, end], "prompt": ...}]`）转成这两个列表。
* `first_frame`: 首帧人像（PIL Image）；输出视频首帧锚定到该图。
* `audio`: 驱动音频，`[1, C, T]` 张量，48kHz（脚本自动重采样）。
* `reference_images`: 可选 ≤3 张参考图。
* `duration`: 生成时长（秒），0.5 秒步进，≥1 秒。
* `height` / `width`: 输出分辨率（像素，默认 `512×512`），取整到 16 的倍数。两者乘积即目标面积；参考图按同一面积保各自宽高比缩放。推荐面积档位：`512×512`（≈512²）、`720p`（≈960²）、`1080p`（≈1440²）——按宽高比选取 `height`/`width` 使 `height*width` ≈ 档位面积。
* `seed`: 随机种子，默认 42。

### Editing（`ViduS3EditingPipeline`）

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

输入参数：

* `prompt`: 单段静态提示词。
* `video`: 源视频，`[T, 3, H, W]` 张量，取值 `[-1, 1]`。
* `reference_images`: 1–2 张参考图，顺序对应提示词中的 `<Image1>/<Image2>`。
* `height` / `width`: 输出分辨率（像素，默认 `512×512`），取整到 16 的倍数。参考图按 `height*width` 面积保各自宽高比缩放。推荐面积档位：`512²`、`960²`（720p）、`1440²`（1080p）。
* `seed`: 随机种子，默认 42。

Avatar 输出帧序列（含驱动音频混流），Editing 输出编辑后视频帧。backbone 在低分辨率分块因果生成，refiner 做 2x latent 上采样与单步精修，LightVAE 流式解码。共用的 refiner/解码阶段（`refine_and_decode`）挂在 `ViduS3AvatarPipeline` 上，由 `ViduS3EditingPipeline` 复用。

### 量化与显存说明

* Mini INT8 与 Refiner INT8 通过自定义量化后端 `vidu_w8a8_int8` 加载（`preserve_checkpoint_dtype` 保留 int8 权重与 fp32 scale）。
* Pro W4A8 权重按 TP4 band 校准，单卡通过虚拟 TP（逐 band 计算）复现，分片直载。
* Pro bf16 权重为 TP4 预切分，加载时合并；显存不足时使用 cpu/disk offload（disk offload 通过 `TPMergeDiskMap` 逐层合并）。
* 音频编码（DAC fp32 + wav2vec bf16）在 CPU 执行以匹配离线基准数值。

## 模型训练

本模型暂不支持训练（目标库为纯推理引擎，未发布训练配置）。