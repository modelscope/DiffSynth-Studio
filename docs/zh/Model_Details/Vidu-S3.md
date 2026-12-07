# Vidu-S3

Vidu-S3 是生数科技开源的实时视频生成模型，包含 Avatar（音频驱动人像动画）与 Editing（参考图引导视频编辑）两个任务，各有 Mini（Dense）与 Pro（MoE）两种规格，并共享任务专属 Refiner。本接入支持 Mini 规格的 bf16 与 INT8 权重，采用 backbone + refiner 两级架构与 LightVAE 流式解码。

## 安装

在使用本项目进行模型推理前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

Avatar 任务额外依赖 `soundfile`（读取驱动音频）与 `sageattention`、`flash-attn`（注意力后端）。更多关于安装的信息，请参考[安装依赖](../Pipeline_Usage/Setup.md)。

## 快速开始

运行以下代码可以快速加载 [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar-Mini 模型并进行推理。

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

模型通过 `ViduS3Pipeline.from_pretrained` 加载，详见[加载模型](../Pipeline_Usage/Model_Inference.md#加载模型)。

`ViduS3Pipeline` 推理的输入参数包括：

* `task`: 任务类型，`"avatar"`（音频驱动人像）或 `"editing"`（参考图视频编辑）。
* `prompt`: 提示词。Avatar 支持 JSON 时间线（`[{"time_range": [start, end], "prompt": ...}]`），Editing 使用单段静态提示词。
* `image`: Avatar 首帧人像（PIL Image）。
* `audio`: Avatar 驱动音频，`[1, C, T]` 张量，48kHz（脚本自动重采样）。
* `video`: Editing 源视频，`[T, 3, H, W]` 张量，取值 `[-1, 1]`。
* `reference_images`: 参考图列表。Editing 需 1–2 张（顺序对应提示词中的 `<Image1>/<Image2>`），Avatar 可选 ≤3 张。
* `duration`: Avatar 生成时长（秒），0.5 秒步进，≥1 秒。
* `resolution`: 分辨率预设（`"512"` 为面积预设，按宽高比缩放至 16 的倍数）。
* `seed`: 随机种子，默认 42。

Avatar 输出帧序列（含驱动音频混流），Editing 输出编辑后视频帧。backbone 在低分辨率分块因果生成，refiner 做 2x  latent 上采样与单步精修，LightVAE 流式解码。

### 量化与显存说明

* Mini INT8 与 Refiner INT8 通过自定义量化后端 `vidu_w8a8_int8` 加载（`preserve_checkpoint_dtype` 保留 int8 权重与 fp32 scale）。
* Pro W4A8 权重按 TP4 band 校准，单卡通过虚拟 TP（逐 band 计算）复现，分片直载。
* Pro bf16 权重为 TP4 预切分，加载时合并；显存不足时使用 cpu/disk offload（disk offload 通过 `TPMergeDiskMap` 逐层合并）。
* 音频编码（DAC fp32 + wav2vec bf16）在 CPU 执行以匹配离线基准数值。

## 模型训练

本模型暂不支持训练（目标库为纯推理引擎，未发布训练配置）。