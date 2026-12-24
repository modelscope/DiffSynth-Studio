# Training a Text-to-Image Model from Scratch

In 2022, Stable Diffusion was open-sourced. This model was trained on 256 Nvidia A100 GPUs for 150,000 GPU-hours, at a total cost of approximately 600,000 USD [[source]](https://x.com/EMostaque/status/1563870674111832066), demonstrating the potential of Diffusion models for image generation.

This article was written on December 22, 2026. With today's technology, how much compute would it take to train such a model from scratch?

> One machine, 5 days

## Building the Dataset

Considering that most public image datasets come with potential issues such as copyright, we use existing image generation models to generate a training dataset (of course, you can replace it with any other authorized dataset). The pipeline for constructing the dataset is as follows, where caption expansion and regeneration use [Qwen3.8-27B](https://modelscope.cn/models/Qwen/Qwen3.8-27B), and image generation uses [Z-Image-Turbo](https://modelscope.cn/models/Tongyi-MAI/Z-Image-Turbo).

```mermaid
flowchart TD
  A["Sample text from DiffusionDB"] --> B["Expand into image caption"] --> C["Generate image"] --> D["Regenerate image caption"]
```

This dataset contains 1 million images. Although we have not directly open-sourced this training data, you can easily reproduce this dataset.

<details>
<summary>Example Code</summary>

You can run the following code to download a sample dataset and inspect the dataset format:

```shell
modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "z_image/Z-Image-Turbo/*" --local_dir ./data/diffsynth_example_dataset
```

</details>

## Building the Model Architecture

Similar to the architecture of most image generation models, the model consists of three parts: Text Encoder, VAE, and DiT. The Text Encoder and VAE both use the same models as [FLUX.2-klein-4B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B). For the DiT part, we designed a compact architecture with very few parameters. The main block architecture is:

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

The main block adopts the classic Attention + MLP structure, merging the linear layers to improve parallelism, using RMSNorm to prevent numerical explosion, and using RoPE to encode positional information.

The overall DiT structure is:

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

The DiT contains 20 main blocks. The input text and image Embeddings are mapped into a unified 1D sequence for processing, while the timestep (the parameter describing the current noise level) is merged with positional information through RoPE encoding. The overall model architecture is very simple, with 1B parameters (yes, I deliberately rounded it to a nice number).

## Designing the Training Scheme

We adopt a progressive training scheme, training at resolutions of 128, 256, and 512 successively, with the text encoding length increasing from 64 to 256.

In one training step, the following computations take place:

1. Sample a <text-image> pair from the dataset
2. Encode the text into Embeddings using the Text Encoder
3. Encode the image into Embeddings using the VAE
4. Add noise to the image Embedding, feed it together with the text Embedding into the DiT, and predict the difference between the noise and the image Embedding
5. Compute the MSE loss value based on the model input
6. Backpropagate gradients and update the model parameters

At low resolutions, model training is so fast that dataset loading becomes the performance bottleneck. Therefore, we adopt a two-stage split training approach, using high-speed hard drives to accelerate training: the first stage executes steps 1, 2, and 3 and saves the intermediate results to disk; the second stage executes steps 4, 5, and 6 to update the model parameters.

<details>
<summary>Example Code</summary>

Our training code is located in the GitHub repository of DiffSynth-Studio at [`examples/train_from_scratch`](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/train_from_scratch). Before launching, please use `accelerate config` to configure GPU-related settings (select `no` for the mixed precision option), and run the following command to start the first stage of data processing:

```shell
accelerate launch examples/train_from_scratch/data_process.py \
  --dataset_base_path data/diffsynth_example_dataset/z_image/Z-Image-Turbo \
  --dataset_metadata_path data/diffsynth_example_dataset/z_image/Z-Image-Turbo/metadata.csv \
  --height 128 \
  --width 128 \
  --batch_size 32 \
  --data_cache_path models/train_from_scratch_128/cache
```

Before starting training, use `accelerate config` again to configure GPU-related settings (select `bf16` for the mixed precision option), and run the following command to start the second stage of model training:

```shell
accelerate launch examples/train_from_scratch/train.py \
  --data_cache_path models/train_from_scratch_128/cache \
  --batch_size 32 \
  --save_steps 1000 \
  --output_path models/train_from_scratch_128 \
  --learning_rate 1e-4
```

To increase the resolution and continue training, modify `--height` and `--width` in the first stage, and add `--last_ckpt models/train_from_scratch_128/step-xxxx.safetensors` in the second stage.

</details>

## Training Cost and Speed

The hardware resource we use is a machine equivalent to 8*A100. The configuration for each training stage is shown in the table below:

|Resolution|Text Encoding Length|Batch size|Learning Rate|Training Time (days)|
|-|-|-|-|-|
|128|64|256|1e-3|1|
|256|64|128|1e-4|1|
|256|256|64|1e-4|1|
|512|256|32|1e-4|1|
|512|256|32|1e-5|1|

At the beginning of training, the per-GPU batch size is 256, and the global batch size with 8 GPUs reaches 2048. It can scan through 1 million images every 10~20 minutes, allowing the model to quickly learn the relationship between text semantics and image content. The model capabilities accumulated in earlier stages are inherited as the resolution increases, enabling the model to complete training efficiently.

## Model Results

After training is complete, we test the generation results of the model as shown below:

|||||||||
|-|-|-|-|-|-|-|-|
|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/000.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/001.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/002.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/003.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/004.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/005.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/006.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/007.jpg)|
|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/008.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/009.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/010.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/011.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/012.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/013.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/014.jpg)|![](https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel/resolve/master/assets/015.jpg)|

<details>
<summary>Example Code</summary>

We have open-sourced the pre-trained model: https://modelscope.cn/models/DiffSynth-Studio/AAAImageModel

You can run the following code to generate an image using this model:

```shell
python examples/train_from_scratch/test.py
```

</details>

## Conclusion

Through the training of this model, we have demonstrated that the hardware cost of training a Stable Diffusion-level model can be reduced to within 1% of the original, and that universities and enterprises are fully capable of participating in the training of foundation models.

Recent technological advances have made training text-to-image foundation models no longer difficult; what is truly difficult is refining the model's generation quality, which requires higher-quality training datasets, larger model parameter counts, and more hardware compute resources.

The code we provide is very concise, and you can easily understand its detailed principles. We hope this work can inspire more valuable research and explore stronger model capabilities together.
