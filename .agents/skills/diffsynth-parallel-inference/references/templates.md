# 并行推理接入模板

供 diffsynth-parallel-inference 的模型侧适配（SKILL.md Step 4）与并行示例脚本生成（Step 6）使用。完整案例代码见接入指南 `docs/en/Developer_Guide/Enabling_Parallel_Inference.md` §3.3/§3.4。

## 并行推理脚本模板

`examples/{series}/model_inference_parallel/{feature}.py`，从同名标准脚本改造，差别仅三处（首行 torchrun 注释、parallel_config、rank0 保存）：

```python
# torchrun --standalone --nproc_per_node=8 examples/{series}/model_inference_parallel/{feature}.py
from diffsynth.pipelines.{series} import {SeriesName}Pipeline, ModelConfig
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, CFGParallelConfig
import torch
import torch.distributed as dist

pipe = {SeriesName}Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="{model_id}", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="{model_id}", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="{model_id}", origin_file_pattern="vae/*.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="{model_id}", origin_file_pattern="tokenizer/"),
    # 按 SKILL.md Step 3 轴规划：默认 CFG2 × SP4（8 卡）
    parallel_config=ParallelConfig(
        sequence=SequenceParallelConfig(backend="ulysses"),
        cfg=CFGParallelConfig(),
        # MoE 且 EP 可行时加：expert=ExpertParallelConfig(ep_size={N}),
        # 不切权重超 96G 时加：fsdp=FSDPConfig(components=("dit",)),
    ),
)
prompt = "{与标准脚本一致的 prompt}"
image = pipe(prompt=prompt, seed=42, rand_device="cuda")
if dist.get_rank() == 0:
    image.save("image_{feature}.jpg")
```

- 蒸馏/无 guidance（`cfg_scale=1`）：去掉 `cfg=CFGParallelConfig()`，只留 sequence（SP8）
- 与显存管理同用：各 `ModelConfig(..., **vram_config)` 且四个 device 全 `cuda`，`from_pretrained` 加 `vram_limit`
- 视频/音频输出保存同样包在 `if dist.get_rank() == 0:` 内

## DiT block 接入模板

block 类声明 recipe + 注意力走 `attention_forward` 的最小骨架（按 SKILL.md Step 3 判定的 case 增删声明项）：

```python
import torch
from torch import nn
from ..core.attention import attention_forward
from ..core.distributed import sequence_parallel_recipe

@sequence_parallel_recipe(
    split_dimensions_for_inputs={"x": 1, "freqs": 1},   # 逐 token 伴随张量（RoPE/mask）一起声明
    gather_dimensions_for_outputs={"x": 1},             # 按返回值顺序；多流逐项；留本卡项填 None
    # no_exchange_modules=("cross_attn",),              # 复制 cross-attention 时启用
    # kv_prefix_inputs={"kv_prefix": 1},                # 复制 KV 前缀时启用（键不得出现在 split 中）
)
class {SeriesName}TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        # self.cross_attn = ...                          # 复制上下文 cross-attention（列入 no_exchange_modules）

    def forward(self, x: torch.Tensor, freqs: torch.Tensor):
        b, s, _ = x.shape
        # 自注意力：unflatten 到 b s n d，走统一入口（交换在其内部完成）
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
        q, k = apply_rotary_emb(q, k, freqs)             # RoPE 在 attention_forward 之前
        out = attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d",
                                v_pattern="b s n d", out_pattern="b s n d")
        x = x + self.proj(out.flatten(2))
        # 逐 token 独立的计算（norm/ffn/调制/残差）在分片上照常运行
        x = x + self.ffn(self.norm2(x))
        return x
```

要点：
- recipe 输入键与 `forward` 命名参数一致；per-sample 调制参数（如 `[B, 6, D]`）不声明、原样透传
- 多流 block：各流与各自 RoPE 都声明，gather 按返回顺序写（参考 `models/flux_dit.py`）
- 流式 KV：block 返回 `(x, video_kv)`，gather 声明 `{"x": 1, "video_kv": None}`，注意力回调中去补位保存本卡 K/V
- 不支持的结构（attn_mask/kv_cache）在 forward 内按 SKILL.md Step 4.5 显式报错；写缓存遍用 `sequence_parallel_disabled()`
- 单卡路径（未装并行）下该 block 行为与改造前一致——这是 Step 4.8 守卫的目标

## DiT 模型类（FSDP 模块定义）

FSDP 靠模型类上的 `_repeated_blocks` 识别重复 block 做 `fully_shard`（`core/distributed/fsdp2.py` 按类名跨 MRO 匹配、去掉嵌套），torch.compile 的区域编译也用它。DiT 模型类须声明：

```python
class {SeriesName}DiT(nn.Module):
    _repeated_blocks = ["{SeriesName}TransformerBlock"]   # 类名字符串，多种重复 block 全部列出（如 FLUX 的 Joint/Single）

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, num_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            {SeriesName}TransformerBlock(dim, num_heads, num_kv_heads) for _ in range(num_layers)
        ])
        # ... 入口嵌入、最终 norm/投影等（栈外，整份运行）...

    def forward(self, x, freqs, ...):
        for block in self.blocks:
            x = block(x, freqs, ...)
        return x
```

- `_repeated_blocks` 值须与实际 block 类名**逐字一致**：写错不报错但不分片任何模块（FSDP 会因找不到 block 抛 ValueError）
- `FSDPConfig(components=())` 留空时分片所有声明了 `_repeated_blocks` 的组件；指定组件名则只分片列出的
- 被 FSDP 分片的组件不能同时 `vram_limit`/量化，与 EP 同模型互斥