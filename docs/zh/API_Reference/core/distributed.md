# `diffsynth.core.distributed`: 分布式并行

`diffsynth.core.distributed` 提供分布式并行能力：进程组与并行轴的管理、集合通信原语，以及各轴的配置与安装入口。

并行按**轴**组织，一个轴对应一种并行能力，各轴在自己的进程组上通信。当前有两个轴：

* **序列并行**（Sequence Parallel，SP）把一条长序列的 token 切分到多张卡上计算，在注意力处通过 all-to-all 交换还原出完整序列。切分与还原由挂在 block 上的 forward hook 完成，模型侧只需在 block 类上声明 token 维；注意力通过 `attention_forward` 读取线程局部状态判断是否交换，签名不变。
* **CFG 并行**把 classifier-free guidance 的正负两次前向分到两组卡上，各卡只算一支，再交换结果。它作用在 pipeline 的去噪循环上，模型侧不需要改动。

启用方式与可并行的模型清单见[并行推理](../../Pipeline_Usage/Parallel_Inference.md)。

## 模块构成

| 模块 | 内容 | 归属 |
| --- | --- | --- |
| `config` | `ParallelConfig`、`SequenceParallelConfig`、`CFGParallelConfig` | 通用入口 / 各轴配置 |
| `context` | `ParallelContext`、`parallel_context`、`init_parallel`、`destroy_parallel` | 通用 |
| `collectives` | `all_to_all_4d`、`all_gather_sequence` | 通用 |
| `sp_hooks` | `sequence_parallel_recipe`、`install_sequence_parallel`、`SequenceParallelStack` | 序列并行 |
| `sp_state` | `SequenceParallelState`、`current_sequence_parallel_state`、`sequence_parallel_disabled` | 序列并行 |
| `sp_backend` | `UlyssesBackend`、`SEQUENCE_PARALLEL_BACKENDS` | 序列并行 |

以上名称均可从 `diffsynth.core.distributed` 直接导入（`SEQUENCE_PARALLEL_BACKENDS` 除外，它在 `sp_backend` 中）。

## 并行配置：`ParallelConfig`

```python
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, CFGParallelConfig

parallel_config = ParallelConfig()                                    # 不启用任何并行
parallel_config = ParallelConfig(sequence=SequenceParallelConfig())     # 只启用序列并行
parallel_config = ParallelConfig(cfg=CFGParallelConfig())               # 只启用 CFG 并行
parallel_config = ParallelConfig(sequence=SequenceParallelConfig(), cfg=CFGParallelConfig())   # 两个轴都启用
```

`ParallelConfig` 是并行的统一配置对象，pipeline 的 `from_pretrained(..., parallel_config=...)` 接收它。各轴平级，**传入对应的轴配置才启用该轴**：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `sequence` | `None` | 序列并行轴；传入 `SequenceParallelConfig(...)` 启用 |
| `cfg` | `None` | CFG 并行轴；传入 `CFGParallelConfig(...)` 启用 |
| `timeout_seconds` | `1800` | 进程组 rendezvous 超时，小于 1 时抛 `ValueError` |

`ParallelConfig.sequence_enabled` 与 `ParallelConfig.cfg_enabled` 分别是两个轴是否启用的便捷属性。

`SequenceParallelConfig`：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `backend` | `"ulysses"` | 交换后端名，取自 `SEQUENCE_PARALLEL_BACKENDS`。非法名在构造时抛 `ValueError` |
| `gather_between_blocks` | `False` | `False`：整个 block 栈只在入口切分、出口还原，块间传递局部分片。`True`：每个 block 各自成一个栈，块间序列是完整的 |

`CFGParallelConfig` 目前没有字段，传入即启用，该轴占 2 份，对应 guidance 的正负两支。

两个轴配置都是 `frozen=True` 的 dataclass，修改请用 `dataclasses.replace`。

## 进程组与并行轴：`ParallelContext`、`init_parallel`、`destroy_parallel`

```python
from diffsynth.core.distributed import init_parallel, destroy_parallel, parallel_context

init_parallel(parallel_config=parallel_config)   # 初始化或复用进程组，并按配置划分各轴
sp = parallel_context.get_sequence_group()       # 序列并行轴；该轴未启用时为 None
cfg = parallel_context.get_cfg_group()           # CFG 轴；该轴未启用时为 None
world = parallel_context.get_world_group()       # 全部 rank
destroy_parallel()                               # 释放本模块创建的通信组
```

`parallel_context` 是模块级的唯一 `ParallelContext` 实例，导入即存在。它持有各轴的进程组，取组是它的方法：

| 方法 | 返回 |
| --- | --- |
| `get_world_group()` | 全部 rank 的组；`init_parallel` 之前为 `None` |
| `get_sequence_group()` | 序列并行轴的组；该轴未启用时为 `None` |
| `get_cfg_group()` | CFG 轴的组；该轴未启用时为 `None` |
| `get_sequence_rank()` / `get_sequence_world_size()` | 本进程在序列轴内的序号 / 该轴的 rank 数；轴未启用时为 `0` / `1` |
| `get_cfg_rank()` / `get_cfg_world_size()` | 同上，针对 CFG 轴 |
| `get_expert_group()` / `get_expert_rank()` / `get_expert_world_size()` | EP 轴（SP 组的子块）；EP 未启用时为 `None` / `0` / `1` |
| `get_fsdp_mesh()` / `get_fsdp_rank()` | FSDP 用的 sequence 子 mesh 及本进程在其中序号；无多 rank 子 mesh 时为 `None` / `0` |

**轴未启用时组为 `None`**，而不是一个只有本进程的组。判断某个轴是否可用，直接判组是否为 `None`。

* `init_parallel(timeout_seconds=1800, parallel_config=None)` 通过 `env://` rendezvous 建立进程组，因此需要 `RANK`、`WORLD_SIZE`、`MASTER_ADDR`、`MASTER_PORT` 环境变量，通常由 `torchrun` 提供。
* 它会按 `LOCAL_RANK`（缺省用 `RANK`）调用 `set_device`，绑定本进程使用的卡。
* 若 `torch.distributed` 已初始化，则复用现有组，不重复创建。
* 通信后端按设备类型选择：`cuda → nccl`、`npu → hccl`。
* `destroy_parallel()` 只在本模块创建了组时才真正销毁通信子；进程退出时不调用也可以。

`init_parallel` 由 pipeline 的 `from_pretrained(..., parallel_config=...)` 内部调用。

### 轴的划分与组合规则

四个轴按是否独立分为两类：

* **独立轴**：`CFG` 与 `SP`。它们是 `DeviceMesh` 的两个维度，**相乘决定 world size**：`world_size = cfg_size × sp_size`。
* **派生轴**：`EP` 与 `FSDP`。它们**复用 SP 轴的 rank，不增加 world size**，都派生在 SP 组内部。

```
world = CFG × SP                      ← 只有这两个独立轴相乘
├─ CFG 组（外层，mesh["cfg"]）          切正负支，size = cfg_size
└─ SP 组（内层，mesh["sequence"]）      切 token，size = sp_size
     ├─ EP 组   SP 组的连续子块         切 expert，sp_size % ep_size == 0
     └─ FSDP    = SP 组本身             切参数，复用 sequence 子 mesh
```

两个独立轴用命名维度的 `DeviceMesh` 划分，维度顺序为 `("cfg", "sequence")`：

* **序列轴在最内层**，拿到相邻的 rank。它每个 block 都要做 all-to-all，通信最频繁。
* **CFG 轴在外层**，rank 跨步。它每步只交换一次预测结果。

以 8 卡、`cfg_size=2` 为例：序列轴是 `[0,1,2,3]` 与 `[4,5,6,7]`，CFG 轴是 `[0,4]`、`[1,5]`、`[2,6]`、`[3,7]`。只有一个轴的 size 大于 1 时，那个轴覆盖全部 rank，直接用 world 组，不额外建子组。

组的划分在 `init_parallel` 时一次完成，之后取组只是查表。各 rank 拿到的是**自己所属**的那个子组——`DeviceMesh` 按本进程的全局 rank 选定，调用方不需要判断。

| 轴 | 取组方法 | 与 SP 的关系 | 切分对象 |
| --- | --- | --- | --- |
| EP | `get_expert_group()` / `get_expert_rank()` / `get_expert_world_size()` | **真子集**：SP rank 均分成 `sp_size / ep_size` 个块，每块 `ep_size` 卡 | MoE expert（按 head 分片）|
| FSDP | `get_fsdp_mesh()` / `get_fsdp_rank()` | **同组**：直接用 `mesh["sequence"]` 子 mesh，与 SP 同一批 rank | 模型参数（`fully_shard` 每个重复 block）|

EP 组的建立在 `init_parallel` 内完成：取 SP 组的 rank 列表，按 `ep_size` 切连续块，对每块调 `new_group`（每个 rank 都进入每一次 `new_group` 调用，这是 collective 语义）。要求 `sp_size % ep_size == 0`，否则报错。

#### 为什么派生轴必须挂在 SP 内

不同轴的集合通信会互相干扰，途径有二：

1. **Collective 死锁**：all-to-all / `new_group` 是 collective，组成员必须以一致顺序进入。EP 组若是 SP 组的干净子集，各 rank 的 SP 通信与 EP 通信层次一致，不会交错死锁。
2. **Token 归属不一致**：SP attention 后每 rank 持 `S / sp_size` 个 token（切分态）。MoE 要在 EP 组内把这些 token 路由到 expert 持有者，EP 组必须均分 SP rank、每组持一套完整 expert 分片、合起来覆盖全部 token——这正是 `sp_size % ep_size == 0` 的作用。

因此独立轴（CFG、SP）之间正交相乘，派生轴（EP、FSDP）与 SP 之间用嵌套/同组约束固定关系。**约束存在于自由轴之间**：SP 是独立轴，EP 相对 SP 的关系必须显式约束。

#### 组合兼容矩阵

| 组合 | 兼容 | 原因 |
| --- | --- | --- |
| SP + EP | ✅ | EP ⊂ SP，切 token vs 切 expert，对象正交 |
| SP + FSDP | ✅ | 同组，切 token vs 切参数，时机不同（FSDP 在 forward 前 all-gather 参数）|
| CFG + SP / EP / FSDP | ✅ | CFG 是外层独立轴，切 batch 的正负支，与内层各轴正交 |
| EP + FSDP | ❌ | 两者都复用 SP rank 且**都切参数**（EP 切 expert、FSDP 切全部），expert 参数上冲突；loader 显式报错 |
| EP + quantize | ❌ | expert 分片与量化布局冲突；loader 显式报错 |

#### 整除约束汇总

* `sp_size % ep_size == 0`：EP 组均分 SP rank。
* attention head 数 `% sp_size == 0`：Ulysses 按头切分（GQA 下 Q/KV 头数都要满足）。
* MoE head 数 `% ep_size == 0`：EP 按 MoE head 分片 expert。

## 集合通信原语：`all_to_all_4d`、`all_gather_sequence`

```python
from diffsynth.core.distributed import all_to_all_4d, all_gather_sequence

y = all_to_all_4d(x, scatter_dim=2, gather_dim=1, group=group)   # [B,S/P,H,D] -> [B,S,H/P,D]
y = all_to_all_4d(x, scatter_dim=1, gather_dim=2, group=group)   # 反向
full = all_gather_sequence(local, dim=1, group=group)            # 按 rank 顺序拼接
```

| 函数 | 约束 | 反向 |
| --- | --- | --- |
| `all_to_all_4d` | 必须是 4 维；只支持 `(scatter_dim, gather_dim)` 为 `(2, 1)` 或 `(1, 2)`；`scatter_dim` 长度必须被卡数整除，否则 `ValueError` | 交换两个维度后做同一次交换 |
| `all_gather_sequence` | 任意维；负数维按 `dim + tensor.dim()` 归一 | `reduce_scatter` 求和后取本 rank 分片 |

两者都封装成 `autograd.Function`，可用于训练；卡数为 1 时直接返回原张量，不产生通信。

`group` 必须显式传入，传 `None` 抛 `ValueError`。

## 序列并行

### 声明块栈的切分：`sequence_parallel_recipe`

`sequence_parallel_recipe` 是模型侧唯一需要写的并行代码，它是一个类装饰器：

```python
import torch

from diffsynth.core.distributed import sequence_parallel_recipe

@sequence_parallel_recipe(
    split_dimensions_for_inputs={"x": 1, "freqs": 0},
    gather_dimensions_for_outputs={"x": 1},
)
class Block(torch.nn.Module):
    def forward(self, x, freqs):
        ...
        return x
```

四个参数：

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `split_dimensions_for_inputs` | `dict[str, int]` | 输入名 → token 维。每个带张量的输入**独立**按自己的长度补齐并切分 |
| `gather_dimensions_for_outputs` | `dict[str, int] \| None` | 输入名 → 输出 gather 维。**插入顺序即返回值顺序**，不是输入顺序 |
| `no_exchange_modules` | `tuple[str, ...]` | 子模块名，其内部注意力不做交换（K/V 是复制的上下文） |
| `kv_prefix_inputs` | `dict[str, int] \| None` | 复制前缀输入名 → 序列维。这些输入**不切分**，长度求和后作为 K/V 前缀 |

#### 输入声明的语义：`split_dimensions_for_inputs`

* 未声明的参数原样透传，hook 不碰。
* `None` 与其它非张量不产生长度条目，且必须在整个栈内保持非张量。
* tuple/list（含 namedtuple）会递归遍历，同一参数下所有张量叶子必须共享声明的 token 维与长度，容器类型与非张量元素保持不变。
* 长度不能被卡数整除时，在**尾部补零**；补齐量按输入各自记录，出口按关联输入名裁掉。
* 首块收到完整输入；后续块可能收到上一块的局部分片，也可能收到调用方每次重新传入的完整伴随张量（如 RoPE 表），hook 按长度区分两者。

#### 输出声明的语义：`gather_dimensions_for_outputs`

`gather_dimensions_for_outputs` 的每个键标识「用哪个输入的补齐量来裁剪这个输出」，值给出 gather 维（可以与该输入的切分维不同）。每个键必须出现在输入声明里，且在栈入口对应一个带张量的参数。

* 返回单张量：声明一项。
* 返回扁平 tuple/list（含 namedtuple）：按返回顺序逐项声明，类型保持不变。
* 不支持 dict 返回、嵌套容器、以及多个输出关联同一输入名。
* 某条流整体缺席（对应输入为 `None`）时，该输出不 gather、原样返回。

两条流、返回顺序与输入顺序相反的例子：

```python
@sequence_parallel_recipe(
    split_dimensions_for_inputs={"image": 1, "text": 1},
    gather_dimensions_for_outputs={"text": 1, "image": 1},
)
class Block(torch.nn.Module):
    def forward(self, image, text):
        ...
        return text, image
```

两卡、image/text 长度 7/10 时，局部长度为 4/5，补齐量为 1/0：第一个输出 gather text 且不裁剪，第二个 gather image 并去掉 1 个尾部 token。

#### 复制的 cross-attention：`no_exchange_modules`

文本只作为 cross-attention 的上下文、且各卡持有完整副本时，把该子模块列入 `no_exchange_modules`：

```python
@sequence_parallel_recipe(
    split_dimensions_for_inputs={"x": 1, "freqs": 0},
    gather_dimensions_for_outputs={"x": 1},
    no_exchange_modules=("cross_attn",),
)
```

其内部的 `attention_forward` 会用本地 query 直接对完整 K/V 做注意力，不交换。

#### 复制的 KV 前缀：`kv_prefix_inputs`

K/V 形如「复制前缀 | 分片后缀」而 Q 只有后缀时（KV cache、模板前缀），声明前缀输入：

```python
@sequence_parallel_recipe(
    split_dimensions_for_inputs={"hidden_states": 1, "rotary_emb": 0},
    gather_dimensions_for_outputs={"hidden_states": 1},
    kv_prefix_inputs={"kv_prefix": 1},
)
```

`kv_prefix` 不切分，各卡持有完整前缀；其长度被求和记入状态，注意力只交换后缀，前缀按 **KV 头数**本地切片后拼回，全程一次 softmax。前缀长度来自显式声明，不由 `k` 与 `q` 的长度差推断。

写缓存的那一遍前向需要完整输出，用 `sequence_parallel_disabled()` 包住（见下文）。

### 安装与运行：`install_sequence_parallel`

```python
from diffsynth.core.distributed import install_sequence_parallel

install_sequence_parallel(model, parallel_config)
```

`model_loader` 对每个加载的模型调用它。行为：

* `parallel_config` 为 `None`、`sequence_enabled` 为假、进程组缺失或卡数为 1 时，**为空操作**。
* 栈是从结构里发现的，不由模型声明：一个模块的类（或 residency 包装内层的类）带有 recipe 声明，它就是一个 block；**同一容器下、索引连续、类相同**的最长一段构成一个栈。
* 声明只认类自己的 `__dict__`，**不被继承**。因此继承已声明 block 的子类（例如某些 ControlNet block）不会自动成为 SP 栈。
* `AutoWrappedNonRecurseModule` 这类包装会被拆一层：匹配取内层类，hook 挂在包装上，参数顺序取被声明类的 `forward` 签名。
* `gather_between_blocks=True` 时每个 block 各自成栈。

`SequenceParallelStack` 是承载 hook 的对象，`install` 为栈内**每个** block 挂 hook，而不只是首尾——因为驱动栈的循环常常每次重新传入同一个完整伴随张量。

### 运行时状态：`SequenceParallelState`

```python
from diffsynth.core.distributed import current_sequence_parallel_state, sequence_parallel_disabled

state = current_sequence_parallel_state()   # 栈外为 None
if state is not None:
    ...                                     # 当前处于某个分片栈内部

with sequence_parallel_disabled():
    cache = model.encode_prefix(...)        # 这一遍不切分，输出完整
```

`SequenceParallelState` 是线程局部的，每线程至多一个活跃实例：栈在首块激活、末块 gather 后注销。

| 成员 | 说明 |
| --- | --- |
| `backend` | 本次栈使用的交换后端 |
| `local_lengths` / `paddings` | 按声明输入名记录的局部 token 数与尾部补齐量 |
| `kv_prefix_len` | 复制前缀长度之和，无声明时为 0 |
| `attention_parallel` | 是否应该交换；处于 `no_exchange_modules` 子模块内时为 `False` |
| `no_exchange_depth` | 复制子模块的嵌套深度 |

`set_state` 不支持嵌套，重复激活抛 `RuntimeError`。

`sequence_parallel_disabled()` 既是上下文管理器也是装饰器（`@sequence_parallel_disabled()`）。它让已安装的栈**这一遍不切分**，用于必须产出完整张量的前向，例如写入之后要充当复制前缀的 KV cache。

### 与注意力入口的对接：`attention_forward`

`diffsynth.core.attention.attention_forward` 是统一的注意力入口，也是序列并行的唯一介入点：

```python
from diffsynth.core.attention import attention_forward

out = attention_forward(q, k, v, q_pattern="b n s d", k_pattern="b n s d",
                        v_pattern="b n s d", out_pattern="b n s d")
```

它读取 `current_sequence_parallel_state()`：

* 状态为 `None`，或 `attention_parallel` 为假 → 走 `local_attention_forward`，与单卡完全一致；
* 否则 → 交给 `state.backend.forward(...)`，在交换前后调用同一个本地内核。

布局不是 `"b s n d"` 的调用会在入口转换、出口还原；`cu_seqlens`（packed varlen）在交换后仍按全局段边界生效。

### 交换后端：`UlyssesBackend`

```python
from diffsynth.core.distributed import UlyssesBackend
from diffsynth.core.distributed.sp_backend import SEQUENCE_PARALLEL_BACKENDS   # {"ulysses": UlyssesBackend}
```

`UlyssesBackend` 在本地注意力前后各做一次 all-to-all，把序列分片换成头分片，算完再换回来。

* Q/K/V 形状相同时合并成**一次**集合通信（沿 `head_dim` 拼接，保证按整头切分），与三次独立交换逐位一致；形状不同则分别交换。
* 复制 KV 前缀走另一条路径：只交换后缀，前缀按 KV 头本地切片后拼回；该路径**不支持 `attn_mask`**，传入会抛 `ValueError`。
* 组与 rank/卡数每次调用现查，不缓存。

注册新后端：向 `SEQUENCE_PARALLEL_BACKENDS` 加入名称到类的映射，类需提供与 `UlyssesBackend.forward` 相同签名的 `forward(q, k, v, *, local_attention, q_pattern, k_pattern, v_pattern, out_pattern, dims, **attn_kwargs)`，然后在 `SequenceParallelConfig(backend=...)` 里选用。

### 约束与报错

| 项 | 说明 |
| --- | --- |
| 头数整除 | 参与交换的 Q 头数与 KV 头数都必须被卡数整除，否则 `all_to_all_4d` 抛错。GQA 模型的上限由 KV 头数决定 |
| 序列长度 | 不整除时在尾部补零，出口按声明裁掉；补齐 token 会参与注意力计算 |
| 复制 KV 前缀 | 不支持 `attn_mask`，传入抛 `ValueError` |
| 声明一致性 | gather 输出的键必须在输入声明中；`kv_prefix_inputs` 的键不得出现在输入声明中；违反时装饰器抛 `ValueError` |

## CFG 并行

classifier-free guidance（CFG）每步要跑两次前向：一次带正 prompt，一次带负 prompt，再按 `nega + cfg_scale * (posi - nega)` 组合。CFG 并行把这两次前向分到 CFG 轴的两组卡上，每张卡只算一支。

配置与取组见上文；实际调度在 `diffsynth.diffusion.BasePipeline.cfg_guided_model_fn`，它是 pipeline 去噪循环里 CFG 的统一入口。

### 入口：`cfg_guided_model_fn`

```python
noise_pred = self.cfg_guided_model_fn(
    model_fn, cfg_scale, inputs_shared, inputs_posi, inputs_nega,
    **models, timestep=timestep,
)
```

| 参数 | 说明 |
| --- | --- |
| `model_fn` | 单次前向的可调用对象 |
| `cfg_scale` | guidance 强度 |
| `inputs_shared` | 两支共用的输入 |
| `inputs_posi` / `inputs_nega` | 各支独有的输入 |
| `**inputs_others` | 其余传给 `model_fn` 的关键字参数，两支共用 |

每支的调用形态是 `model_fn(**inputs_branch, **inputs_shared, **inputs_others)`。**两支之间的任何差异都通过分支字典表达。**

CFG 轴未启用时，两支在本进程顺序执行。启用时：

1. `parallel_context.get_cfg_rank() == 0` 的卡算正支，其余算负支
2. 沿 batch 维 `all_gather`，各卡都得到两支的预测
3. 各卡本地按原式组合

组合结果在所有卡上一致，因此 `scheduler.step` 也各自本地执行，不需要广播。

### 约束与报错

| 项 | 说明 |
| --- | --- |
| `cfg_scale` | CFG 轴启用时必须不等于 1，否则抛 `ValueError`——没有负分支可分给另一组卡 |
| 头数整除 | 只约束序列轴的 size，与 CFG 轴和总卡数无关 |
| 输出形状 | 两支的输出形状必须相同（输入长度可以不同），否则 `all_gather` 报错 |
| 跨支共享的可变状态 | 两支在不同进程上执行，共享的缓存计数器会各自独立。此类状态需按分支分开保存 |
