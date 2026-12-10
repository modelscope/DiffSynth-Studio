# Ideogram 4.6

Ideogram 4.6 dev 是由 Ideogram 开源的图像生成与编辑模型。与 Ideogram 4 不同，它支持输入一张或多张参考图，因此同一个模型既能根据文本生成图像，也能在保留原图其余内容的前提下做精确编辑（"把外套改成深绿色，其余保持不变"），还能把多张参考图里的主体、产品或风格组合到一张图里。DiffSynth-Studio 支持 BF16、FP8、NF4 三种权重的推理、低显存推理，以及全量训练和 LoRA 训练。

## 安装

在使用本项目进行模型推理和训练前，请先安装 DiffSynth-Studio。

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .
```

更多关于安装的信息，请参考[安装依赖](../Pipeline_Usage/Setup.md)。

## 快速开始

运行以下代码可以快速加载 [ideogram-ai/Ideogram-4.6-dev](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev) 模型并进行文生图推理。

```python
from diffsynth.pipelines.ideogram4_6 import Ideogram4_6Pipeline
from diffsynth.core import ModelConfig
import torch


pipe = Ideogram4_6Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="text_encoder/model.safetensors"),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="tokenizer/"),
)
prompt = r"""
{
  "high_level_description": "A ginger cat wearing a tiny purple wizard hat, sitting on a stack of old books and reading a spellbook in a candle-lit attic.",
  "style_description": {
    "aesthetics": "warm, cozy, whimsical, storybook illustration",
    "lighting": "candle light, soft orange glow, deep shadows",
    "medium": "digital painting"
  },
  "compositional_deconstruction": {
    "background": "A dusty attic at night, wooden beams and shelves of spellbooks, floating dust in the candle light.",
    "elements": [
      {"type": "obj", "bbox": [300, 300, 724, 900], "desc": "A fluffy ginger cat with bright green eyes, wearing a small purple wizard hat with golden stars, looking down at an open spellbook."},
      {"type": "obj", "bbox": [420, 700, 604, 860], "desc": "An open leather spellbook with glowing runes on its pages."}
    ]
  }
}
"""
image = pipe(prompt=prompt, height=1024, width=1024, seed=42)
image.save("image_Ideogram-4.6-dev.jpg")
```

编辑图像时，把原图作为 `edit_image` 传入即可。输出尺寸默认跟随编辑图，因此可以省略 `height` 和 `width`；传入图片列表可以组合多张参考图，并在 prompt 中按位置引用（"image 1 里的角色"）。

```python
from PIL import Image

image = pipe(prompt="change the wizard hat to deep red, keep everything else the same", edit_image=[image], seed=42)
image.save("image_Ideogram-4.6-dev-edit.jpg")
```

## 模型总览

|模型 ID|推理|低显存推理|并行推理|全量训练|全量训练验证|LoRA 训练|LoRA 训练验证|
|-|-|-|-|-|-|-|-|
|[ideogram-ai/Ideogram-4.6-dev](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference/Ideogram-4.6-dev.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference_low_vram/Ideogram-4.6-dev.py)|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/full/Ideogram-4.6-dev.sh)|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/lora/Ideogram-4.6-dev.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/validate_lora/Ideogram-4.6-dev.py)|
|[ideogram-ai/Ideogram-4.6-dev-fp8](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev-fp8)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference/Ideogram-4.6-dev-fp8.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference_low_vram/Ideogram-4.6-dev-fp8.py)|-|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/lora/Ideogram-4.6-dev-fp8.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/validate_lora/Ideogram-4.6-dev-fp8.py)|
|[ideogram-ai/Ideogram-4.6-dev-nf4](https://www.modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev-nf4)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference/Ideogram-4.6-dev-nf4.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_inference_low_vram/Ideogram-4.6-dev-nf4.py)|-|-|-|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/lora/Ideogram-4.6-dev-nf4.sh)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ideogram4_6/model_training/validate_lora/Ideogram-4.6-dev-nf4.py)|

NF4 权重依赖 bitsandbytes，需要先在环境中安装（`pip install bitsandbytes`）。

## 模型推理

模型通过 `Ideogram4_6Pipeline.from_pretrained` 加载，详情请参考[加载模型](../Pipeline_Usage/Model_Inference.md)。

`Ideogram4_6Pipeline` 推理的输入参数包括：

* `prompt`：描述图像内容的提示词，或对 `edit_image` 的编辑指令。Ideogram 4.6 支持结构化 JSON 格式提示词，包括整体描述、风格描述与构图拆解。
* `negative_prompt`：描述不希望出现在图像中的内容的负面提示词，默认值为 `""`。仅在 `cfg_scale` 不为 1 时生效。
* `cfg_scale`：CFG（无分类器引导）系数，默认值为 1.0，即官方的不使用 CFG、每步只做一次 transformer 前向的采样方式。设为大于 1 时启用 CFG：提示词与 `negative_prompt` 都会被编码，每步执行两次 transformer 前向，以速度为代价换取更强的提示词遵循。
* `edit_image`：用于编辑的参考图或参考图列表。图像会被缩放到 32 像素的倍数并编码成 latent token，生成结果除指定改动外与参考图保持一致。
* `input_image`：图生图（img2img）的输入图像，与 `denoising_strength` 配合使用。与 `edit_image` 不同，它作为初始的含噪 latent 而不是条件信号，主要用于训练。
* `denoising_strength`：去噪强度，范围 0~1，默认值为 1。未传入 `input_image` 时请不要将其设为非 1 值。
* `height`：图像高度，必须是 16 的倍数。默认值为 `None`：无 `edit_image` 时取 1024，有 `edit_image` 时跟随第一张参考图。
* `width`：图像宽度，必须是 16 的倍数，默认行为与 `height` 相同。
* `seed`：随机种子，默认值为 `None`，表示完全随机。
* `rand_device`：生成随机高斯噪声矩阵的计算设备，默认值为 `"cpu"`。
* `num_inference_steps`：推理步数，默认值为 12（官方预设）。

文本提示词上限为 2048 个 token。

## 低显存推理

为每个 `ModelConfig` 传入 offload 配置并设置 `vram_limit` 即可开启 CPU Offload：模型权重常驻内存，只有当前计算用到的层会搬到 GPU，因此 BF16 权重也可以在小显存显卡上运行。完整脚本见 [ideogram4_6/model_inference_low_vram](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/ideogram4_6/model_inference_low_vram)。

```python
vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}
pipe = Ideogram4_6Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors", **vram_config),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="text_encoder/model.safetensors", **vram_config),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="vae/diffusion_pytorch_model.safetensors", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev", origin_file_pattern="tokenizer/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)
```

在 16 GB 显存预算下，BF16 权重（约 35 GB）即可用这种方式运行；实测峰值显存占用为 15.8 GB。

## 模型训练

ideogram4_6 系列的模型统一通过 `examples/ideogram4_6/model_training/train.py` 训练。训练脚本参数包括：

* 通用训练参数
    * 数据集配置
        * `--dataset_base_path`：数据集根目录。
        * `--dataset_metadata_path`：数据集元数据文件路径。
        * `--dataset_repeat`：每个 epoch 的数据集重复次数。
        * `--dataset_num_workers`：每个 DataLoader 的进程数。
        * `--data_file_keys`：从元数据中加载的字段名，通常是图像或视频文件路径，以 `,` 分隔。
    * 模型加载配置
        * `--model_paths`：模型加载路径，JSON 格式。
        * `--model_id_with_origin_paths`：带原始路径的模型 ID，以逗号分隔。
        * `--extra_inputs`：模型 Pipeline 需要的额外输入参数，以 `,` 分隔。
        * `--fp8_models`：以 FP8 格式加载的模型，目前仅支持不参与梯度更新的模型。
        * `--quant_options`：对加载的模型做动态量化，以分号分隔，每项为 `<model_string>:<method>[/<exclude_modules>]`。
    * 基础训练配置
        * `--learning_rate`：学习率。
        * `--num_epochs`：训练 epoch 数。
        * `--trainable_models`：可训练的模型，如 `dit`、`vae`、`text_encoder`。
        * `--find_unused_parameters`：DDP 训练中是否存在未使用参数。
        * `--weight_decay`：权重衰减幅度。
        * `--task`：训练任务，默认为 `sft`。
    * 输出配置
        * `--output_path`：模型保存路径。
        * `--remove_prefix_in_ckpt`：移除模型 state dict 中的前缀。
        * `--save_steps`：保存模型的训练步数间隔。
    * LoRA 配置
        * `--lora_base_model`：LoRA 加到哪个模型上。
        * `--lora_target_modules`：LoRA 加到哪些层上。
        * `--lora_rank`：LoRA 的秩。
        * `--lora_checkpoint`：LoRA 检查点路径。
        * `--preset_lora_path`：预设 LoRA 检查点路径，用于 LoRA 差分训练。
        * `--preset_lora_model`：预设 LoRA 集成到哪个模型，如 `dit`。
    * 梯度配置
        * `--use_gradient_checkpointing`：是否启用梯度检查点。
        * `--use_gradient_checkpointing_offload`：是否将梯度检查点卸载到 CPU 内存。
        * `--gradient_accumulation_steps`：梯度累积步数。
    * 分辨率配置
        * `--height`：图像/视频高度。留空则启用动态分辨率。
        * `--width`：图像/视频宽度。留空则启用动态分辨率。
        * `--max_pixels`：最大像素面积，超过该值的图像会在动态分辨率中被缩小。
* Ideogram-4.6 特有参数
    * `--tokenizer_path`：tokenizer 路径，默认从 `ideogram-ai/Ideogram-4.6-dev` 下载。
    * 数据集中的 `edit_image` 字段：可选的参考图路径，用于编辑样本；需要同时加入 `--data_file_keys` 才会被加载，例如 `--data_file_keys "image,edit_image"`。

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --local_dir ./data/diffsynth_example_dataset
```

我们为每个模型提供了推荐的训练脚本，请参考上文"模型总览"中的表格。关于如何编写模型训练脚本，请参考[模型训练](../Pipeline_Usage/Model_Training.md)；关于更高级的训练算法，请参考[训练框架总览](https://github.com/modelscope/DiffSynth-Studio/tree/main/docs/zh/Training/)。

## 说明

* Ideogram 4.6 默认采用 12 步、无 CFG 的采样（`cfg_scale=1.0`），与官方发布一致；`cfg_scale > 1` 可启用 CFG，代价是每步多一次 transformer 前向。模型本身并非以 CFG 训练，建议从小值（如 1.5~2.0）开始，并保持负面提示词较短。
* 单个样本是一条 packed 序列（`[文本][编辑图][输出图]`），因此 batch size 恒为 1；需要更大等效 batch 时请使用多卡或梯度累积。
* 官方实现中的 `snapback` 后处理与 magic-prompt 提示词改写未接入本 Pipeline；直接书写结构化 JSON 提示词即可获得最佳效果。
