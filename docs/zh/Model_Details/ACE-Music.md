# ACE-Music

ACE Music v1 Flash（`ACE-Music/ACE-Music-V1-Flash`）是一个本地生成整首歌曲的模型：一个循环语言模型（Qwen3.5-2B 改造，1.95 B）先写"计划"（bpm / 调性 / 时长 / 语言），可选再写 ABC 乐谱，然后每秒产出 25 个音乐 token；DiT（2.95 B）把这些 token 变成 128 通道音频隐变量；音频解码器（0.18 B）用 4096 点 iSTFT 还原 48 kHz 立体声。

DiffSynth-Studio 接入的是官方 PyTorch + Transformers 路径（不含 vLLM / MLX 后端），支持整曲渲染，不含训练。

## 安装

在使用本项目进行模型推理前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e ".[audio]"
```

`audio` extra 会安装 `save_audio` 所需的音频处理工具。安装相关的更多信息请参考[安装依赖](../Pipeline_Usage/Setup.md)。

该模型的语言模型基于 Qwen3.5 结构，需要较新的 `transformers`（官方要求 `>=5.20`，本项目在 5.27.0 上验证）。当计划中没有给出语言时，Pipeline 会用 `py3langid` 识别歌词语种，官方锁定的版本为 `>=0.3,<0.4`；该依赖只在这条路径上按需导入，如需自动识别语种请安装：

```shell
pip install "py3langid>=0.3,<0.4"
```

权重托管在 HuggingFace，ModelScope 上没有对应仓库：

```shell
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/diffsynth_model_base
hf download ACE-Music/ACE-Music-V1-Flash \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/ACE-Music/ACE-Music-V1-Flash" \
  --include config.json "lm/*" "dit/*" "decoder/*"
```

## 快速开始

运行以下代码可以加载 [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) 并生成一首 30 秒的中文歌曲。同样的代码见 [examples/ace_music/model_inference/ACE-Music-V1-Flash.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference/ACE-Music-V1-Flash.py)，低显存版本见 [examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py)。

```python
import torch
from diffsynth.pipelines.ace_music import AceMusicPipeline, ModelConfig
from diffsynth.utils.data.audio import save_audio


MODEL_ID = "ACE-Music/ACE-Music-V1-Flash"

pipe = AceMusicPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="dit/weights.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="decoder/weights.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/model.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/loop/weights.safetensors"),
    ],
)

prompt = (
    "Mandarin pop ballad, warm female vocal, piano and strings, 4/4, sincere and tender, "
    "slow build from a single piano to a full string arrangement"
)
lyrics = """[Verse 1]
夜风轻轻吹过窗台
把旧时光慢慢翻开
你说过的那句话
还在耳边轻轻摇摆

[Chorus]
让我再听一遍
那年夏天的和弦
就算世界都改变
还有你留在我心里面
"""

audio = pipe(prompt=prompt, lyrics=lyrics, duration=30, seed=42)
save_audio(audio, pipe.sample_rate, "ace_music_v1_flash.wav")
```

## 模型总览

|模型 ID|推理|低显存推理|并行推理|全量训练|全量训练后验证|LoRA 训练|LoRA 训练后验证|
|-|-|-|-|-|-|-|-|
|[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference/ACE-Music-V1-Flash.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py)|-|-|-|-|-|

## 模型推理

模型通过 `AceMusicPipeline.from_pretrained` 加载，详见[加载模型](../Pipeline_Usage/Model_Inference.md#加载模型)。

`ModelConfig` 需要四个权重文件：`dit/weights.safetensors`（同时提供 DiT 与两个文本编码器）、`decoder/weights.safetensors`、`lm/model.safetensors`、`lm/loop/weights.safetensors`。两个 tokenizer 需要从 checkpoint 目录读取，`from_pretrained` 已内置默认配置，无需额外传入。

`AceMusicPipeline` 推理的输入参数包括：

* `prompt`: 音乐文本描述（风格、编制、情绪、人声特征等）。
* `lyrics`: 歌词文本，支持 `[Verse]` / `[Chorus]` 等段落标记；留空或 `[Instrumental]` 生成纯器乐。
* `negative_prompt`: 无条件分支的文本，默认为 `None`，即使用 checkpoint 自带的空文本嵌入；仅在 `cfg_scale > 1` 时生效。
* `abc`: 是否让语言模型在音乐 token 之前先写 ABC 乐谱，默认为 `False`。乐谱会被截断到最后一个完整小节，若没有任何可演奏的小节则丢弃乐谱。
* `duration`: 目标时长（秒），最大 600 秒；留空则由模型自行决定（30–600 秒）。音乐 token 的预算为 `duration × 25`，语言模型可能提前结束。
* `bpm`: 直接指定每分钟节拍数并写入计划，而不是由语言模型决定。
* `keyscale`: 直接指定调性并写入计划，例如 `"F major"`。
* `timesignature`: 直接指定拍号并写入计划，例如 `"4"`。
* `cfg_scale`: classifier-free guidance 强度，默认 1.0（官方 Flash 配方的取值，每步只做一次 DiT 前向）；大于 1 时会额外计算无条件分支。
* `seed`: 随机种子，默认 42。
* `noise`: 可选，形状 `[N, 128]` 的初始隐变量噪声，用于复现某一次生成。`N` 必须等于该次生成中语言模型实际产出的音乐 token 数（通常为 `duration × 25`，提前结束时更少）；DiT 每个音乐 token 对应一帧隐变量，行数不一致时无法对齐。
* `num_inference_steps`: DiT 求解器步数，默认 15（共 15 次模型前向，`cfg_scale > 1` 时为 30 次）。
* `shift`: 求解器时间偏移，默认 1.0。
* `progress_bar_cmd`: 进度条。

返回值是 `[2, samples]` 的 48 kHz 立体声音频，可直接传给 `diffsynth.utils.data.audio.save_audio`。

生成分为三个阶段：语言模型写出计划（按需再写 ABC 乐谱），随后每 1/25 秒产出一个音乐 token；DiT 对每个音乐 token 对应的一帧隐变量做去噪；音频解码器把隐变量还原成 48 kHz 立体声。DiT 以两帧为单位处理，因此 token 数为奇数时会用一帧学习到的静音前缀补齐，之后再裁掉。

### 低显存推理

在 `ModelConfig` 中传入显存管理与量化配置，并给 `from_pretrained` 传入 `vram_limit`。[examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py) 以这种方式加载四个权重文件，并运行同样的 30 秒示例：

```python
from diffsynth.core.quant import QuantizeConfig

vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
    "quantize": QuantizeConfig(
        method="entropack_lossy_quant_int8_raw",
        exclude_modules=["tokenizer.quantizer.project_out"],
    ),
}

pipe = AceMusicPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="dit/weights.safetensors", **vram_config),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="decoder/weights.safetensors", **vram_config),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/model.safetensors", **vram_config),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/loop/weights.safetensors", **vram_config),
    ],
    text_tokenizer_config=ModelConfig(model_id=MODEL_ID, origin_file_pattern="dit/tokenizer/"),
    lm_tokenizer_config=ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)
```

* `entropack_lossy_quant_int8_raw` 把线性层量化为 INT8 权重，并按行对激活做动态量化；`tokenizer.quantizer.project_out` 保持 BF16，因为文本 tokenizer 路径会直接读取它的原始权重。
* 同一时刻只有一个模型驻留显存，其余模型在阶段之间 offload 到主机内存。
* 生成 30 秒歌曲时，低显存脚本的显存峰值约为 2.6 GB（PyTorch allocator，96 GB 显卡），BF16 脚本约为 12.8 GB，代价是耗时约为后者的 2.5 倍。
* 加载相关选项详见[显存管理](../Pipeline_Usage/VRAM_management.md)与[模型量化](../Pipeline_Usage/Quantization.md)。

## 模型训练

ACE-Music 暂不支持训练：官方没有发布训练代码，本接入只覆盖推理。

## 说明

* 官方不含训练代码，因此没有全量训练、LoRA 训练与并行推理脚本。
* 当前只接入整曲渲染（对应官方 `acemusic generate --whole-song`）；官方的流式窗口渲染（30.72 秒窗口、回看与重叠混合）暂未接入。
* DiT 的时间步由 `FlowMatchScheduler("ACE-Music")` 提供，denoise 循环沿这些时间步用 Euler 对隐变量积分，每步一次模型前向。官方 DiT 默认使用 AB3 采样器（多一次前向），本接入没有暴露采样器开关。
* 官方 Flash 配方以 guidance scale 1 评估（即默认值）；`cfg_scale > 1` 时使用 checkpoint 中的空文本嵌入引导。
* 初始噪声由框架的 `generate_noise`（`torch.randn`）采样，而官方使用 MLX 的 counter-based 生成器，因此同一 `seed` 会得到不同的歌曲；需要对齐某次生成时，可通过 `noise` 传入官方噪声矩阵。
* 官方写盘时会做 -16 LUFS 门控增益与过采样软限幅；本 Pipeline 与框架其它音频模型一致，只把峰值归一到 -1 dBFS。
* 官方发布的 `lm-fp8` / `lm-int8` / `lm-int4` / `lm-mxfp8` 权重只能被 vLLM 或 MLX 读取，本接入仅支持 BF16 `lm/` 与 Transformers 后端；DSpark 投机解码未接入。
