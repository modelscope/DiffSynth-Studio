# MAGI-2-preview

MAGI-2-preview 是 Sand.ai 开源的 114B 总参数 / 6B 激活参数的 MoE 统一音视频生成模型，采用两阶段 preview + refiner 架构，支持从文本或图像生成 10 秒视频与同步音频。

## 安装

在使用本项目进行模型推理和训练前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

音频解码额外依赖 `scipy`，示例脚本使用 `write_video_audio` 写出含音轨的 MP4 文件，可通过 `pip install scipy soundfile` 安装。更多关于安装的信息，请参考[安装依赖](../Pipeline_Usage/Setup.md)。

## 快速开始

运行以下代码可以快速加载 [sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview) 模型并进行推理。显存管理已启动，框架会自动根据剩余显存控制模型参数的加载，最低 9GB 显存即可运行（272p 缩小分辨率下实测峰值 5.99–8.71GB；540p/1080p 全尺寸峰值随激活增大，尚未实测）。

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

## 模型总览

|模型 ID|推理|低显存推理|全量训练|全量训练后验证|LoRA 训练|LoRA 训练后验证|
|-|-|-|-|-|-|-|
|[sand-ai/MAGI-2-preview](https://www.modelscope.cn/models/sand-ai/MAGI-2-preview)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference/MAGI-2-preview.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/magi2/model_inference_low_vram/MAGI-2-preview.py)|-|-|-|-|

## 模型推理

模型通过 `Magi2PreviewPipeline.from_pretrained` 加载，详见[加载模型](../Pipeline_Usage/Model_Inference.md#加载模型)。

`Magi2PreviewPipeline` 推理的输入参数包括：

* `prompt`: 提示词，描述视频画面与音频内容，支持 JSON 结构化提示词（自动渲染为紧凑 Markdown 后编码）。
* `negative_prompt`: 负向提示词，默认为 `""`，使用内置的默认负向提示词（覆盖画面、音频与语音）。
* `video_cfg_scale`: 视频的分类器自由引导（CFG）比例，默认值为 5.0。
* `audio_cfg_scale`: 音频的分类器自由引导（CFG）比例，默认值为 7.0。
* `height`: preview 阶段的视频高度，默认值为 512，非 16 的倍数时自动向上取整到 16 的倍数。
* `width`: preview 阶段的视频宽度，默认值为 896，非 16 的倍数时自动向上取整到 16 的倍数。
* `seconds`: 视频时长（秒），默认值为 10.0。模型仅支持 10s，其他取值无法得到正常结果。
* `seed`: 随机种子，默认为 `None`，即完全随机。
* `rand_device`: 生成随机噪声的计算设备，默认为 `"cpu"`。
* `num_inference_steps`: preview 阶段的去噪步数，默认值为 100。
* `shift`: preview 阶段调度器的 sigma shift 参数，默认值为 7.0。
* `progress_bar_cmd`: 进度条，默认为 `tqdm.tqdm`，可通过设置为 `lambda x: x` 来屏蔽进度条。
* `reference_images`: 图生音视频的参考图像有序列表（`list[PIL.Image]`）。第 i 张（0-based）绑定 `<Figure i+1>`，第一张为首帧参考。参考图被编码为参考 token，不替换首帧 latent；默认为 `None`，即文生音视频。
* `use_ref_for_uncond`: CFG 负向分支是否保留参考图，默认为 `False`。
* `use_refiner`: 是否启用两阶段 refiner，将 preview 结果精修到高分辨率，默认为 `False`。启用时需额外加载 refiner 权重。
* `refiner_height`: refiner 阶段的视频高度，默认值为 1088。
* `refiner_width`: refiner 阶段的视频宽度，默认值为 1920。
* `refiner_num_inference_steps`: refiner 阶段的去噪步数，默认值为 5。
* `refiner_shift`: refiner 阶段调度器的 sigma shift 参数，默认值为 5.0。
* `refiner_cfg_scale`: refiner 阶段的分类器自由引导（CFG）比例，默认值为 2.0。
* `refiner_noise_value`: 两阶段之间的加噪索引（ZeroSNR DDPM sigma 表），默认值为 220，设置为 0 时跳过加噪。
* `cfg_merge`: 是否把正负 CFG 分支合并为一次 varlen 批量 DiT 调用，使权重只需流式加载一遍，默认为 `False`。启用 CFG 并行时此选项自动失效。

推理返回 `(video, audio, fps)`：视频帧列表、44.1kHz 立体声音频张量与帧率。视频时长固定为 10 秒：preview 阶段输出 125 帧 @12.5fps（512×896）；启用 refiner 后输出 249 帧 @25fps（1088×1920）。音频始终由 preview 阶段生成，refiner 只精修视频画面。

图生音视频（I2AV）示例使用参考图 `data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.jpeg`；T2AV/I2AV 提示词均读取 `data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.txt`。示例脚本将 T2AV 与 I2AV 两个两阶段调用合并在同一个 `MAGI-2-preview.py` 中。

如果显存不足，请开启[显存管理](../Pipeline_Usage/VRAM_management.md)，我们在示例代码中提供了每个功能推荐的低显存配置，详见前文"模型总览"中的表格。MAGI-2-preview 的 preview DiT 权重约 220GB（bf16），低显存脚本通过 disk offload 从磁盘流式加载权重，是本模型在单卡上运行的推荐方式，需预留约 300GB 可用磁盘空间，推理速度显著慢于权重常驻显存的方式。

硬件说明：原 MAGI-2-preview 库的推理需要 8×Hopper GPU；DiffSynth-Studio 接入版不依赖 FlashAttention-3 / MagiAttention（attention 走框架统一后端），配合 disk offload 可在单卡上运行。也提供 8 卡并行脚本（CFG 并行 × Ulysses 序列并行 × 专家并行 EP4），见 `examples/magi2/model_inference_parallel/MAGI-2-preview.py`（`torchrun --standalone --nproc_per_node=8` 启动）。

## 模型训练

MAGI-2-preview 暂不支持训练。