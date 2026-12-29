# MAGI-2

MAGI-2 是 Sand.ai 开源的统一音视频生成模型系列，一次前向同时生成视频与同步音频，包含两个变体：

* **MAGI-2（正式版）**：482B 总参数 / 约 27B 激活参数的 MoE 模型，单阶段蒸馏架构，16 步去噪、无 CFG、无 refiner，直接输出 540p/720p。支持文生音视频（T2AV）、首帧图生音视频（I2AV）和参考素材生音视频（R2AV，参考图/视频/音频）。
* **MAGI-2-preview**：114B 总参数 / 6B 激活参数的 MoE 模型，两阶段 preview + refiner 架构，100 步去噪 + CFG，支持从文本或图像生成 10 秒视频与同步音频，并可精修到 1080p。

两个变体共用 `examples/magi2/` 示例目录，分别由 `Magi2Pipeline` 和 `Magi2PreviewPipeline` 加载。

## 安装

在使用本项目进行模型推理和训练前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

更多关于安装的信息，请参考[安装依赖](../Pipeline_Usage/Setup.md)。

## 快速开始

运行以下代码可以快速加载 [sand-ai/MAGI-2](https://www.modelscope.cn/models/sand-ai/MAGI-2) 正式版模型并进行文生音视频推理。显存管理已启动，DiT 权重通过 disk offload 从磁盘流式加载，框架自动根据剩余显存控制参数加载。正式版 DiT 权重约 899GB（bf16），需预留充足的可用磁盘空间，单卡推理速度显著慢于权重常驻显存的方式；显存峰值随分辨率与时长增大。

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

样例数据集下载命令：

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

## 模型总览

|模型 ID|推理|低显存推理|并行推理|全量训练|全量训练后验证|LoRA 训练|LoRA 训练后验证|
|-|-|-|-|-|-|-|-|
|[sand-ai/MAGI-2](https://www.modelscope.cn/models/sand-ai/MAGI-2)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_parallel/MAGI-2.py)|-|-|-|-|
|[sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_parallel/MAGI-2-preview.py)|-|-|-|-|

## 模型推理

模型通过 `from_pretrained` 加载，详见[加载模型](../Pipeline_Usage/Model_Inference.md#加载模型)。

### MAGI-2（正式版）

正式版由 `Magi2Pipeline.from_pretrained` 加载，单阶段、无 CFG、无 refiner，默认 16 步去噪。推理的输入参数包括：

* `prompt`: 提示词，描述视频画面与音频内容。
* `height`: 视频高度，默认值为 720，必须为 16 的正整数倍。
* `width`: 视频宽度，默认值为 1280，必须为 16 的正整数倍。
* `fps`: 输出帧率，默认值为 25.0，仅支持 25.0 或 12.5。25fps 时在结尾补一帧使时长达到 `seconds`，12.5fps 不补帧。
* `seconds`: 视频时长（秒），默认值为 10.0。视频 latent 数取整到 1+4k、音频 latent 数取整到 ceil(clip_seconds×44100/1024)，实际输出可能略长于请求值。
* `seed`: 随机种子，默认值为 42。
* `num_inference_steps`: 去噪步数，默认值为 16。
* `first_frame`: 首帧图生音视频（I2AV）的参考图（`PIL.Image`），默认为 `None`。传入后按画布宽高比中心裁剪、lanczos 缩放、VAE 编码，并在每一步去噪中保持为时间 0 的干净首帧。
* `reference_groups`: 参考素材生音视频（R2AV）的有序参考列表（`list[dict]`），默认为 `None`。提示词中以 `ref_1`、`ref_2`… 引用，每项为下列之一：
    * `{"type": "image", "image": PIL.Image}`
    * `{"type": "video", "video": list[PIL.Image]}`（无声视频）
    * `{"type": "audio", "audio": Tensor[C, T], "sample_rate": int}`
    * `{"type": "video_audio", "video": list[PIL.Image], "audio": Tensor[C, T], "sample_rate": int}`

    其中 `video` 帧列表须已按 12.5fps 采样（管线不重采样帧率，仅为 Qwen 视觉塔再次采样）；`audio` 为 `[C, T]` 浮点张量（C 为 1 或 2），`sample_rate` 单位 Hz，内部重采样到音频 VAE 采样率；`video_audio` 的画面与音轨共用一个参考编号。所有素材须由调用方读入内存，管线不接收文件路径。
* `progress_bar_cmd`: 进度条，默认为 `tqdm.tqdm`，可设为 `lambda x: x` 屏蔽。

推理返回 `(video, audio)`：视频为 PIL 图片列表，音频为 `[2, samples]` 的 44.1kHz 立体声 float32 张量。示例脚本 `MAGI-2.py` 将 T2AV、I2AV、R2AV 三种调用合并在同一文件中。

### MAGI-2-preview

preview 由 `Magi2PreviewPipeline.from_pretrained` 加载，两阶段 preview + refiner，默认 100 步 + CFG。推理的输入参数包括：

* `prompt`: 提示词，支持 JSON 结构化提示词（自动渲染为紧凑 Markdown 后编码）。
* `negative_prompt`: 负向提示词，默认为 `""`，使用内置默认负向提示词。
* `video_cfg_scale`: 视频 CFG 比例，默认值为 5.0。
* `audio_cfg_scale`: 音频 CFG 比例，默认值为 7.0。
* `height`: preview 阶段视频高度，默认值为 512，非 16 倍数自动向上取整。
* `width`: preview 阶段视频宽度，默认值为 896，非 16 倍数自动向上取整。
* `seconds`: 视频时长（秒），默认值为 10.0，模型仅支持 10s。
* `seed`: 随机种子，默认为 `None`。
* `rand_device`: 生成噪声的设备，默认为 `"cpu"`。
* `num_inference_steps`: preview 阶段去噪步数，默认值为 100。
* `shift`: preview 阶段调度器 sigma shift，默认值为 7.0。
* `progress_bar_cmd`: 进度条，默认为 `tqdm.tqdm`。
* `reference_images`: 图生音视频参考图有序列表（`list[PIL.Image]`），第 i 张绑定 `<Figure i+1>`，第一张为首帧参考；默认为 `None`。
* `use_ref_for_uncond`: CFG 负向分支是否保留参考图，默认为 `False`。
* `use_refiner`: 是否启用两阶段 refiner 精修到高分辨率，默认为 `False`，启用时需额外加载 refiner 权重。
* `refiner_height`: refiner 阶段视频高度，默认值为 1088。
* `refiner_width`: refiner 阶段视频宽度，默认值为 1920。
* `refiner_num_inference_steps`: refiner 阶段去噪步数，默认值为 5。
* `refiner_shift`: refiner 阶段调度器 sigma shift，默认值为 5.0。
* `refiner_cfg_scale`: refiner 阶段 CFG 比例，默认值为 2.0。
* `refiner_noise_value`: 两阶段间加噪索引（ZeroSNR DDPM sigma 表），默认值为 220，设 0 跳过加噪。
* `cfg_merge`: 是否把正负 CFG 分支合并为一次 varlen 批量 DiT 调用，默认为 `False`，启用 CFG 并行时自动失效。

preview 推理返回 `(video, audio, fps)`。视频时长固定 10 秒：preview 阶段输出 125 帧 @12.5fps（512×896），启用 refiner 后输出 249 帧 @25fps（1088×1920）；音频始终由 preview 阶段生成。

### 显存与硬件

如果显存不足，请开启[显存管理](../Pipeline_Usage/VRAM_management.md)，我们在示例代码中提供了每个功能推荐的低显存配置，详见前文"模型总览"中的表格。正式版 DiT 权重约 899GB（bf16）、preview DiT 约 220GB（bf16），低显存脚本通过 disk offload 从磁盘流式加载权重，是单卡运行的推荐方式，需预留大量可用磁盘空间，推理速度显著慢于权重常驻显存。

## 模型训练

MAGI-2 系列暂不支持训练。