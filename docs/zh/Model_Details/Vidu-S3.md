# Vidu-S3

Vidu-S3（[GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)）是生数科技开源的实时视频生成模型，包含 Avatar（音频驱动人像动画）与 Editing（参考图引导视频编辑）两个任务，并共享任务专属 Refiner。Mini（Dense）规格提供 bf16 与 INT8 权重；Pro（MoE）规格将原始 TP4 分片权重 repackage 为单卡原生 bf16 与 W4A8 权重（[DiffSynth-Studio/Vidu-S3-Repackage](https://modelscope.cn/models/DiffSynth-Studio/Vidu-S3-Repackage)），以支持单卡 offload 推理。两者均采用 backbone + refiner 两级架构与 LightVAE 流式解码。

## 安装

在使用本项目进行模型推理和训练前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

更多关于安装的信息，请参考[安装依赖](../Pipeline_Usage/Setup.md)。

Avatar 任务额外依赖 `torchcodec` / `torchaudio`（驱动音频读取与重采样）。示例使用 `sage_attention_8bit` 注意力后端，需要 `sageattention`；若不可用，该算子自动回退到 PyTorch SDPA。

## 快速开始

运行以下代码可以快速加载 [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar-Mini 模型并进行推理。显存管理已启动，框架会自动根据剩余显存控制模型参数的加载，最低 24G 显存即可运行。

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

## 模型总览

|模型 ID|推理|低显存推理|并行推理|全量训练|全量训练后验证|LoRA 训练|LoRA 训练后验证|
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

## 模型推理

Vidu-S3 提供以下 pipeline：

* `ViduS3AvatarPipeline`（`diffsynth.pipelines.vidu_s3`）——音频驱动人像动画（IA2V）。
* `ViduS3EditingPipeline`（`diffsynth.pipelines.vidu_s3_editing`）——参考图引导视频编辑（V2V）。
* `ViduS3AvatarStreamingPipeline`（`diffsynth.pipelines.vidu_s3_streaming`）——Avatar 的严格因果流式版本，逐 0.5 秒 chunk 输入输出。

模型通过 `from_pretrained` 加载，详见[加载模型](../Pipeline_Usage/Model_Inference.md#加载模型)。这些 pipeline 均返回 PIL 图像列表，采用 backbone 低分辨率分块因果生成、refiner 2x latent 上采样单步精修、LightVAE 流式解码。

### 注意力后端

示例选用 `sage_attention_8bit` 算子（`diffsynth.utils.custom_ops`），它是一个注册进框架注意力分发的 INT8/FP8 SageAttention 内核。需在 **import pipeline 之前**设置环境变量，并在推理前注册算子：

```python
import os
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
```

可将 `"sage_attention_8bit"` 替换为任意可用实现（`flash_attention_3`、`flash_attention_2`、`sage_attention`、`xformers`、`torch`）。在非 CUDA 设备或未安装 `sageattention` 时，`sage_attention_8bit` 自动回退到 PyTorch SDPA。

### Avatar（`ViduS3AvatarPipeline`）

```python
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, audio=audio, height=688, width=384, duration=10, seed=42)
```

输入参数：

* `prompts`: 提示词字符串列表，每个时间段一条（结构化 caption）。
* `time_ranges`: `[start, end]` 秒数对列表，与 `prompts` 一一对应；段不可重叠（间隙沿用前一段），末段自动延展到 `duration`。可用 `load_timeline` 辅助函数（见快速开始）把默认时间线 JSON（`[{"time_range": [start, end], "prompt": ...}]`）转成这两个列表。
* `first_frame`: 首帧人像（PIL Image）；输出视频首帧锚定到该图。
* `audio` 接受形状为 `[C, T]` 或 `[1, C, T]` 的波形张量。静音驱动可传入全零张量。
* `audio_sample_rate` 指定输入音频的采样率，默认为 48000 Hz。系统会根据该值自动重采样。
* `references`: 可选，按时间段分组的参考图；`references[i]` 是第 i 段活跃的参考图列表（每段 ≤3 张，`[]` 表示该段不使用参考图）。
* `reference_time_ranges`: 与 `references` 一一对应的 `[start, end]` 秒区间，按 0.5 秒 chunk 粒度生效（`start <= t < end`）；未被任何区间覆盖的时间不使用参考图，末段不自动延展。只有一组参考图时可省略（默认 `[0, duration]`）。
* `context_video`: 可选，上下文视频帧列表（PIL Image），按 24 fps 与生成视频逐帧对齐；取 `1 + duration*24` 帧，不足补黑帧、超出截断。仅 Avatar-Mini 支持。
* `duration`: 生成时长（秒），0.5 秒步进，≥1 秒。
* `height` / `width`: 分辨率（像素，默认 `512×512`），取整到 16 的倍数；`use_refiner=True` 时**输出视频分辨率为其 2×**（默认输出 `1024×1024`），`False` 时与其相同。参考图按 `height*width` 面积保各自宽高比缩放。
* `seed`: 随机种子，默认 42。
* `kv_compress_config`: 可选，backbone KV-Cache 的压缩方案列表，默认 `None`（不压缩）。例如 `[{"method": "entropack", "target_bpp": 8.0}]`，其中 `target_bpp` 为压缩后每个数值占用的比特数（bf16 原始为 16 比特），压缩率约为 `16 / target_bpp`。可用方案与取值详见[上下文压缩](../Pipeline_Usage/KV_Cache_Compression.md)。
* `use_refiner`: 默认 `True`，经 refiner 精修后输出 2× 分辨率；`False` 时跳过 refiner，直接用 VAE 解码 backbone latent，输出 1× 分辨率，耗时约减半，且无需加载 refiner 权重。

### 流式 Avatar（`ViduS3AvatarStreamingPipeline`）

`ViduS3AvatarStreamingPipeline` 继承自 `ViduS3AvatarPipeline`，权重加载方式完全相同，把整段生成换成**严格因果的流式**：每次只提供当前 0.5 秒的输入，无需预知总时长或未来音频，每次调用返回该 chunk 的视频帧。

```python
from diffsynth.pipelines.vidu_s3_streaming import ViduS3AvatarStreamingPipeline

pipe = ViduS3AvatarStreamingPipeline.from_pretrained(...)  # 参数与 ViduS3AvatarPipeline 一致
pipe.init(first_frame, height=688, width=384, seed=42)
images = []
for chunk_id in range(20):  # 10 秒 = 20 个 0.5 秒 chunk
    chunk = audio[..., chunk_id * 24000:(chunk_id + 1) * 24000]
    images += pipe(prompt=prompt, audio=chunk, audio_sample_rate=48000)
pipe.clear()
```

`init(first_frame, height=512, width=512, seed=42, rand_device="cpu", use_refiner=True, kv_compress_config=None)` 开启一条新流：

* `first_frame` / `height` / `width` / `seed` / `rand_device` / `kv_compress_config`: 含义与离线 Avatar 相同。
* `use_refiner`: 默认 `True`，经 refiner 精修，输出 2× 分辨率；`False` 时跳过 refiner，直接用 LightVAE 流式解码 backbone latent，输出 1× 分辨率，且无需加载 refiner 权重。

`__call__(prompt, audio, audio_sample_rate=48000, references=None, context_video=None)` 生成一个 chunk，输入均只作用于该 chunk：

* `prompt`: 该 chunk 的提示词字符串。已编码过的 prompt 命中缓存，不重复跑 text encoder。
* `audio` / `audio_sample_rate`: 该 chunk 的 0.5 秒音频（48 kHz 下为 24000 样本），形状 `[C, T]` 或 `[1, C, T]`，不足补零；全零张量即静音驱动。
* `references`: 该 chunk 生效的参考图列表（≤3 张）。
* `context_video`: 该 chunk 对应的 12 帧上下文视频（仅 Avatar-Mini 支持）。

`clear()` 清空 backbone KV-Cache、refiner 与 LightVAE 的流式状态，用于开始新序列；prompt embedding 缓存保留，`init()` 内部也会先调用它。

输出与状态：

* 首次调用返回 13 帧（锚定 `first_frame` 的首帧 + 12 帧），之后每次 12 帧，累计与离线 `1 + 12N` 帧一致。
* 跨 chunk 状态（backbone 滑窗 KV、refiner 窗口、LightVAE 因果缓存、噪声发生器）由 pipeline 内部维护，显存占用不随流长度增长。

完整调用见 [Vidu-S3-Mini-Avatar.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Mini-Avatar.py) 末尾的流式示例。

### Editing（`ViduS3EditingPipeline`）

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

输入参数：

* `prompt`: 单段静态提示词。
* `video`: 源视频，PIL 图像列表。帧数向下截断到 `4k+1` 以匹配因果分块结构；输出时长与输入一致。`VideoData` 可将视频文件读成可按索引取帧的 PIL 序列。
* `reference_images`: 0–2 张参考图，顺序对应提示词中的 `<Image1>/<Image2>`。不给参考图时为纯文本引导编辑。
* `height` / `width`: 分辨率（像素，默认 `512×512`），取整到 16 的倍数；`use_refiner=True` 时**输出视频分辨率为其 2×**（默认输出 `1024×1024`），`False` 时与其相同。参考图按 `height*width` 面积保各自宽高比缩放。
* `seed`: 随机种子，默认 42。
* `kv_compress_config`: 可选，backbone KV-Cache 的压缩方案列表，默认 `None`（不压缩）。例如 `[{"method": "entropack", "target_bpp": 8.0}]`，其中 `target_bpp` 为压缩后每个数值占用的比特数（bf16 原始为 16 比特），压缩率约为 `16 / target_bpp`。可用方案与取值详见[上下文压缩](../Pipeline_Usage/KV_Cache_Compression.md)。
* `use_refiner`: 默认 `True`，经 refiner 精修后输出 2× 分辨率；`False` 时跳过 refiner，直接用 VAE 解码 backbone latent，输出 1× 分辨率，耗时约减半，且无需加载 refiner 权重。

Editing 无音频分支，输出为无声视频——如需声音请自行混入源音频。

### 视频精修（`refine_video`）

两个 pipeline 均提供 `refine_video`：跳过 backbone，仅用 refiner 对输入视频做 2× 生成式精修/超分。适合视频增强与超分观感提升。

```python
# Editing：纯视觉条件、无额外输入，通用视频超分推荐
images = pipe.refine_video(video, height=1168, width=784, seed=42)  # 输入 784×1168 → 输出 1568×2336

# Avatar：带音频条件，适合音画对齐的数字人视频精修
images = pipe.refine_video(video, height=688, width=384, audio=audio, seed=42)
```

输入参数：

* `video`: PIL 图像列表。帧数向下截断：Editing 为 `4k+1`，Avatar 为 `12k+1`（head 1 latent 帧 + 每 body chunk 3 latent 帧）。
* `height` / `width`: 输入视频分辨率（像素），取整到 16 的倍数；**输出恒为其 2×**。对源视频做原生分辨率超分时直接传源分辨率（取 16 倍数）。
* `first_frame`（仅 Avatar）: 首精修窗的干净 HR 锚帧；**默认 `None` 表示不设锚，整段视频（含首帧）全部精修上采样**；传入时首窗以该帧 2× 编码锚定。
* `audio` 和 `audio_sample_rate`（仅 Avatar）与 Avatar 生成接口一致，默认采样率为 48000 Hz。传入 `audio=None` 时使用静音。Avatar refiner 用音频精修口型区域，通用视频超分建议改用 Editing pipeline。
* `seed` / `rand_device` / `progress_bar_cmd`: 同 `__call__`。

说明：

* 只需加载 refiner + LightVAE + Wan VAE（Avatar 另加 audio_vae + wav2vec），不需要 backbone 与 text encoder。

### 量化与显存说明

* 原生 Mini INT8 与 Refiner INT8 通过自定义量化后端 `vidu_w8a8_int8` 加载，采用混合 group size（fc1=128、fc2=64）。
* Pro（MoE）W4A8 为单卡原生预量化权重，通过 `vidu_w4a8` 方法加载（4bit 符号-幅值打包 + G16 uint8 组 scale + fp32 通道 scale）；Pro bf16 为单卡原生全精度权重，无需 TP 切分。
* 量化层的 fp32 scale 等原生 dtype 张量由 `DtypeGuardMixin` 与 device-only 搬运路径全程保持，见 [VRAM 管理](../API_Reference/core/vram.md)。
* 显存不足时使用 cpu/disk offload，disk offload 配置见 `model_inference_low_vram` 脚本；Fast wrapper 提供 pin_memory 与异步权重预取加速。

## 模型训练

原版 BF16 主干支持全量训练和 LoRA 训练，Pruned 和 EntroPack 主干支持 LoRA 训练。原生 INT8 主干、Pro 和 Refiner 暂不支持训练。

Vidu-S3 的 Avatar-Mini 通过 [`train.py`](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/train.py) 训练，Editing-Mini 通过 [`train_editing.py`](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_training/train_editing.py) 训练。两个脚本共用以下参数。

* 通用训练参数
    * 数据集基础配置
        * `--dataset_base_path` — 数据集的根目录。
        * `--dataset_metadata_path` — 数据集的元数据文件路径。
        * `--dataset_repeat` — 每个 epoch 中数据集重复的次数。
        * `--dataset_num_workers` — 每个 DataLoader 的数据加载进程数。
        * `--data_file_keys` — 需要加载的媒体字段名，以逗号分隔。
    * 模型加载配置
        * `--model_paths` — 要加载的模型路径。JSON 格式。
        * `--model_id_with_origin_paths` — 带原始路径的模型 ID。用逗号分隔。
        * `--extra_inputs` — 传给 Pipeline 的额外输入字段名，以逗号分隔。
        * `--fp8_models` — 以 FP8 格式加载的模型，目前仅支持参数不被梯度更新的模型。
        * `--quant_options` — 动态量化配置，格式为 `<模型字符串>:<method>[/<exclude_modules>]`，多个配置用分号分隔。
    * 训练基础配置
        * `--learning_rate` — 学习率。
        * `--num_epochs` — 训练轮数。
        * `--trainable_models` — 需要全量训练的模型。Vidu-S3 的全量训练脚本指定 `dit`。
        * `--find_unused_parameters` — 是否在 DDP 训练中检测未使用的参数。
        * `--weight_decay` — 权重衰减系数。
        * `--task` — 训练任务，默认为 `sft`。
    * 输出配置
        * `--output_path` — 预处理缓存或训练权重的保存目录。
        * `--remove_prefix_in_ckpt` — 保存权重时从参数名中移除的前缀。
        * `--save_steps` — 每隔多少步保存一次权重。留空时每个 epoch 保存一次。
    * LoRA 配置
        * `--lora_base_model` — 添加 LoRA 的模型，示例使用 `dit`。
        * `--lora_target_modules` — 添加 LoRA 的目标层，以逗号分隔。
        * `--lora_rank` — LoRA 的秩，默认为 32。
        * `--lora_checkpoint` — LoRA 检查点的路径。
        * `--preset_lora_path` — 预置 LoRA 检查点路径，用于 LoRA 差分训练。
        * `--preset_lora_model` — 预置 LoRA 融入的模型，例如 `dit`。
    * 梯度配置
        * `--use_gradient_checkpointing` — 是否启用 gradient checkpointing。
        * `--use_gradient_checkpointing_offload` — 是否将梯度检查点卸载到 CPU 内存。
        * `--enable_grad_on_past_chunks` — 默认开启。目标块的损失通过 KV 缓存回传到所有历史块，显存占用随历史长度增加。使用 `--no-enable_grad_on_past_chunks` 可仅对目标块反向传播。双阶段训练时可在 `sft:train` 阶段切换，无需重新生成缓存。
        * `--gradient_accumulation_steps` — 梯度累积步数。
    * 分辨率配置
        * `--height` — 视频帧高度。与 `--width` 同时留空时使用动态分辨率。
        * `--width` — 视频帧宽度。
        * `--max_pixels` — 动态分辨率下每帧的最大像素数，示例设为 `262144`。
        * `--num_frames` — 从视频开头读取的最大帧数，示例设为 `121`。
* Vidu-S3 专有参数
    * `--tokenizer_path` — T5Gemma 分词器路径，默认使用 `google/t5gemma-9b-9b-prefixlm-it`。
    * `--initialize_model_on_cpu` — 是否在 CPU 上初始化模型。

### 数据集配置

可以通过以下命令下载样例数据集。

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

将 `--dataset_base_path` 设为数据集根目录，`--dataset_metadata_path` 指向该目录下的 `metadata.json`。标注文件是一个 JSON 数组，每个对象对应一条样本，媒体路径相对于数据集根目录填写。

| 任务 | `--data_file_keys` | `--extra_inputs` |
| --- | --- | --- |
| Avatar-Mini | `video,input_audio` | `input_audio` |
| Editing-Mini | `video,source_video,reference_images` | `reference_images` |

**Avatar-Mini** 的示例标注位于 `data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/metadata.json`。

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

* `video` 和 `input_audio` 填写同一个带音轨的视频路径。保留完整音轨，脚本会自动取视频首帧作为条件，并跳过首帧对应的音频。
* `--silent_on_missing_audio` 默认开启。省略 `input_audio`、视频无音轨或音轨读取失败时，脚本会按实际采样时长生成 48 kHz 双声道全零波形。填写 `input_audio` 时须提供视频路径，不支持 `null`。可在 `sft` 或 `sft:data_process` 阶段使用 `--no-silent_on_missing_audio` 关闭此功能。
* `prompts` 和 `time_ranges` 一一对应。每个时间区间用 `[开始时间, 结束时间]` 表示，单位为秒。
* `references`（可选）按时间段对参考图分组，每组最多 3 张。使用时将 `references` 同时加入 `--data_file_keys` 和 `--extra_inputs`。整段视频共用一张图时填写 `"references": [["ref.png"]]`。多组参考图还需填写对应的 `reference_time_ranges`，并将该字段加入 `--extra_inputs`。

> **Avatar 时长要求**
>
> 按 24 fps 采样后，帧数向下取到 `12k+1`，含首帧至少需要 **25 帧**。121 帧对应 5 秒。时长 `(帧数 - 1) / 24` 须至少为 1 秒，且为 0.5 秒的整数倍，否则会触发 `ValueError: avatar duration must be >=1s in 0.5s steps`。

**Editing-Mini** 的示例标注位于 `data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/metadata.json`。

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

* `source_video` 是编辑前的源视频，`video` 是编辑后的目标视频。两路视频应逐帧对齐，均按 24 fps 采样，帧数向下取到 `4k+1`。
* `prompt` 是一条编辑指令。
* `reference_images` 按指令中 `<Image1>`、`<Image2>` 的顺序列出最多两张参考图。填 `[]` 时使用源视频首帧作为参考。

关于如何编写模型训练脚本，请参考[模型训练](../Pipeline_Usage/Model_Training.md)。更多高阶训练算法请参考[训练框架详解](https://github.com/modelscope/DiffSynth-Studio/tree/main/docs/zh/Training/)。
