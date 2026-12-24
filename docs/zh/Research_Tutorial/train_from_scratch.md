# 从零开始训练一个文生图模型

2022 年，Stable Diffusion 开源，这个模型在 256 个 Nvidia A100 GPU 训练了 15 万 GPU-小时，总计花费约 60 万美元 [[数据来源]](https://x.com/EMostaque/status/1563870674111832066)，证明了用 Diffusion 模型进行图像生成的潜力。

本文编写于 2026 年 12 月 22 日，以今天的技术，如果我们希望从零开始训练这样一个模型，需要多少计算资源呢？

> 一台机器，5 天

## 构建数据集

考虑到大部分公开的图像数据集都会面临版权等潜在问题，我们使用现有的图像生成模型来生成训练数据集（当然，你可以替换成任意其他已获得授权的数据集）。数据集的构造流程如下，其中图像描述扩写和重生成使用 [Qwen3.8-27B](https://modelscope.cn/models/Qwen/Qwen3.8-27B)，图像生成使用 [Z-Image-Turbo](https://modelscope.cn/models/Tongyi-MAI/Z-Image-Turbo)。

```mermaid
flowchart TD
  在DiffusionDB中随机抽取文本-->扩写为图像描述-->生成图像-->重新生成图像描述
```

这个数据集包含 100 万张图像。尽管我们没有直接开源这部分训练数据，你仍可以轻易地复现这个数据集。

<details>
<summary>样例代码</summary>

你可以运行以下代码，下载一组样例数据集，查看数据集格式：

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "z_image/Z-Image-Turbo/*" --local_dir ./data/diffsynth_example_dataset
```

</details>

## 搭建模型结构

与大多数图像生成模型的结构相似，模型分为 Text Encoder、VAE、DiT 三部分，其中 Text Encoder 和 VAE 均采用与 [FLUX.2-klein-4B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B) 相同的模型，对于 DiT 部分，我们设计了一个参数量极小的紧凑型架构，主 Block 架构为：

```python
class ParallelBlock(torch.nn.Module):
    def __init__(self, dim=2048, num_heads=16, mlp_factor=3):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.proj_in = torch.nn.Linear(dim, dim * (3 + mlp_factor * 2))
        self.proj_out = torch.nn.Linear(dim * (1 + mlp_factor), dim)
        self.norm_q = torch.nn.RMSNorm(dim // num_heads)
        self.norm_k = torch.nn.RMSNorm(dim // num_heads)
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_factor = mlp_factor
        self.attn_patterns = dict(q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s (n d)", out_pattern="b s (n d)", dims={"n": num_heads})

    def apply_rope(self, x, rope):
        cos, sin = rope
        x1, x2 = x.chunk(2, dim=-1)
        out = torch.concat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out
    
    def forward(self, x, rope):
        x = self.proj_in(self.norm(x))
        q, k, v, gate, scale = torch.split(x, [self.dim, self.dim, self.dim, self.dim * self.mlp_factor, self.dim * self.mlp_factor], dim=-1)
        q = self.apply_rope(self.norm_q(rearrange(q, "b s (n d) -> b s n d", n=self.num_heads)), rope)
        k = self.apply_rope(self.norm_k(rearrange(k, "b s (n d) -> b s n d", n=self.num_heads)), rope)
        attn = attention_forward(q, k, v, **self.attn_patterns)
        mlp = torch.nn.functional.silu(gate) * scale
        x = self.proj_out(torch.concat([attn, mlp], dim=-1))
        return x
```

主 Block 采用经典的 Attention + MLP 结构，将其中的线性层合并起来从而提高并行度，使用 RMSNorm 防止数值爆炸，使用 RoPE 编码位置信息。

整个 DiT 的结构为：

```python
class AAADiT(torch.nn.Module):
    _repeated_blocks = ["ParallelBlock"]

    def __init__(self, num_blocks=20, dim=2048):
        super().__init__()
        self.blocks = torch.nn.ModuleList([ParallelBlock(dim=dim) for _ in range(num_blocks)])
        self.pos_embedder = PositionalEmbedding()
        self.proj_in_image = torch.nn.Sequential(torch.nn.Linear(128, dim), torch.nn.LayerNorm(dim))
        self.proj_in_text = torch.nn.Sequential(torch.nn.Linear(2560, dim), torch.nn.LayerNorm(dim))
        self.proj_out = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, 128))
    
    def forward(
        self,
        image_emb,
        text_emb,
        timestep,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        **kwargs
    ):
        height, width = image_emb.shape[-2:]
        if len(text_emb.shape) == 2:
            text_emb = repeat(text_emb[0], "l c -> b l c", b=image_emb.shape[0])
        rope = self.pos_embedder(image_emb, text_emb, timestep)
        image_emb = rearrange(image_emb, "b c (h p) (w q) -> b (h w) (c p q)", p=1, q=1)
        x = torch.concat([self.proj_in_image(image_emb), self.proj_in_text(text_emb)], dim=1)
        for block_id, block in enumerate(self.blocks):
            x = x + gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                x=x, rope=rope,
            )
        x = x[:, :-text_emb.shape[1]]
        x = self.proj_out(x)
        x = rearrange(x, "b (h w) (c p q) -> b c (h p) (w q)", p=1, q=1, h=height, w=width)
        return x
```

DiT 包含 20 个主 Block，输入的文本和图像 Embedding 映射到一个一维序列中统一进行处理，timestep（用于描述当前噪声含量的参数）则通过 RoPE 编码与位置信息合并，整个模型结构非常简单，模型参数量为 1B（是的，我专门凑了个整）。

## 编写训练方案

我们采用渐进式的训练方案，先后在 128、256、512 分辨率下训练，文本编码的长度从 64 增加到 256。

在一个训练步中，会发生如下计算：

1. 从数据集中获取<文本-图像>对
2. 使用 Text Encoder 将文本编码成 Embedding
3. 使用 VAE 将图像编码成 Embedding
4. 向图像 Embedding 中添加噪声，与文本 Embedding 一起输入给 DiT，预测噪声和图像 Embedding 的差值
5. 根据模型输入计算 MSE 损失函数值
6. 回传梯度并更新模型参数

在低分辨率下，模型的训练速度非常快，以至于数据集加载成为了性能瓶颈，因此我们采用两阶段拆分训练，利用高速硬盘来加速训练：第一阶段执行 1、2、3，将中间结果保存到硬盘中；第二阶段执行 4、5、6，对模型参数进行更新。

<details>
<summary>样例代码</summary>

我们的训练代码放在了 DiffSynth-Studio 的 Github 仓库 [`examples/train_from_scratch`](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/train_from_scratch) 中，在启动前，请使用 `accelerate config` 配置好 GPU 相关的设置（在混合精度选项中选 `no`），运行以下命令启动第一阶段的数据处理：

```shell
accelerate launch examples/train_from_scratch/data_process.py \
  --dataset_base_path data/diffsynth_example_dataset/z_image/Z-Image-Turbo \
  --dataset_metadata_path data/diffsynth_example_dataset/z_image/Z-Image-Turbo/metadata.csv \
  --height 128 \
  --width 128 \
  --batch_size 32 \
  --data_cache_path models/train_from_scratch_128/cache
```

在开始训练前，再次使用 `accelerate config` 配置好 GPU 相关的设置（在混合精度选项中选 `bf16`），运行以下命令启动第二阶段的模型训练：

```shell
accelerate launch examples/train_from_scratch/train.py \
  --data_cache_path models/train_from_scratch_128/cache \
  --batch_size 32 \
  --save_steps 1000 \
  --output_path models/train_from_scratch_128 \
  --learning_rate 1e-4
```

如需增加分辨率并继续训练，在第一阶段中修改 `--height` 和 `--width`，在第二阶段中添加 `--last_ckpt models/train_from_scratch_128/step-xxxx.safetensors`。

</details>

## 训练成本与速度

我们使用的硬件资源是一台等效 8*A100 的机器。在各个训练阶段的配置如下表所示：

|分辨率|文本编码长度|Batch size|学习率|训练时间（天）|
|-|-|-|-|-|
|128|64|256|1e-3|1|
|256|64|128|1e-4|1|
|256|256|64|1e-4|1|
|512|256|32|1e-4|1|
|512|256|32|1e-5|1|

在训练开始阶段，单卡 batch size 为 256，8 卡的全局 batch size 达到 2048，每 10~20 分钟就可以扫描完 100 万张图片，让模型能够快速学习文本语义和图像内容之间的关系。前期积累的模型能力随着分辨率增加而继承下来，让模型高效地完成训练。

## 模型效果

训练完成后，测试模型的生成效果，如下所示：

|||||||||
|-|-|-|-|-|-|-|-|
|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/000.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/001.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/002.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/003.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/004.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/005.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/006.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/007.jpg)|
|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/008.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/009.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/010.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/011.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/012.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/013.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/014.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/015.jpg)|

<details>
<summary>样例代码</summary>

我们开源了预先训练好的模型：https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel

你可以运行以下代码，使用这个模型生成一张图像：

```shell
python examples/train_from_scratch/test.py
```

</details>

## 结论

通过这个模型的训练，我们证明了训练 Stable Diffusion 级别模型的硬件成本能够降低到原本的 1% 以内，高校与企业完全有能力参与基础模型的训练。

近年来的技术发展已经让文生图基模训练不再困难，真正困难的是模型生成效果的精益求精，这需要更高质量的训练数据集、更大的模型参数量、更多的硬件计算资源。

我们提供的代码非常精简，你可以轻易地读懂其中的详细原理，我们希望通过这项工作启发更多有价值的研究，一起探索更强大的模型能力。
