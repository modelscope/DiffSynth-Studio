---
name: diffsynth-parallel-inference
description: >
  Enable parallel inference for an integrated model in DiffSynth-Studio and generate
  `model_inference_parallel/` example scripts. Covers four parallel axes — sequence parallel (SP),
  CFG parallel, expert parallel (EP), and FSDP — with per-model feasibility gating (CFG and EP may
  not be applicable). Use this skill after `diffsynth-pipeline` has integrated and verified the
  model's single-card inference, or standalone for an already-integrated model. This is an OPTIONAL
  step: the full integration flow skips it by default; invoke it explicitly when parallel inference
  is wanted, ideally after the model's preceding features are integrated and verified, because it
  may modify the DiT core implementation.
  SCOPE: Only for integrating parallel inference capability into a model in DiffSynth-Studio. Do NOT
  invoke for general performance tuning, bug fixes, or using/training already-supported models.
  Hard constraint: single-card behavior must remain unchanged.
---

# DiffSynth-Studio: 并行推理接入

为已接入的模型启用多卡并行推理，并生成 `examples/{series}/model_inference_parallel/` 示例脚本。

**定位（可选步骤）**：
- 整套接入流程（diffsynth-integrator 编排）**默认不做**这一步（可选 step 3c），但在两个时点**默认询问用户抉择**是否启用并行推理：① **analysis 蓝图完成后**；② **training 完成后**。用户确认要做才执行
- 也可**独立执行**：对已完成接入的模型单独启用并行，不依赖整套流程上下文
- 原因：本 skill 很可能改动 DiT 核心实现（注意力统一、recipe 声明、varlen 改写等），对单卡推理可能有影响，适合在模型前面的功能完成接入并验证后再做
- **硬约束：单卡行为不变**——不传 `parallel_config` 就是单卡路径，改造前后单卡输出须一致（见 Step 7）

## 配置

从 `diffsynth-integrator/config.yaml` 读取配置。

**路径确定**：
- 所有路径基于 `packages/{model-name}/` 结构
- `diffsynth_root`: `packages/{model-name}/DiffSynth-Studio/`
- `.sisyphus` 目录: `packages/{model-name}/.sisyphus/`

**Conda 环境名称**从蓝图报告「基本信息」表格获取。本 skill 执行的所有 Python 命令都必须使用该环境（`conda run -n {conda_env_name} python ...`）；多卡脚本用 `torchrun` 启动（见 Step 6）。

## 前置条件

1. `diffsynth-pipeline` 已完成，标准推理脚本存在于 `examples/{series}/model_inference/`，**单卡推理一致性已验证**（其输出可作 Step 7 比对基线）
2. Pipeline 的 `from_pretrained` 结构完整（本 skill 会为其补 `parallel_config` 透传）
3. 若模型有训练，接入阶段训练验证已通过即可——**本 skill 不重跑训练、不做训练回归**
4. 多卡环境可用（单机多卡，`torchrun` 可启动）；无多卡环境时只能完成代码适配与脚本生成，验证步骤标注为受阻

## 并行框架速览

参考文档：
- 接入指南：`docs/en/Developer_Guide/Enabling_Parallel_Inference.md`
- 使用与卡数：`docs/en/Pipeline_Usage/Parallel_Inference.md`
- 接口参考：`docs/en/API_Reference/core/distributed.md`

并行能力集中在 `diffsynth.core.distributed`，按**轴**组织，各轴独立通信、可组合，总卡数 = 各轴 size 之积：

| 轴 | 切分对象 | 作用位置 | 模型侧改动 | 配置 |
|---|---|---|---|---|
| 序列并行 SP | 一条样本的 token 序列 | DiT block 栈 | block 类声明 recipe + 注意力走 `attention_forward` | `ParallelConfig(sequence=SequenceParallelConfig())` |
| CFG 并行 | guidance 正负两次前向 | pipeline 去噪循环 | 无需改模型，两次前向交给 `cfg_guided_model_fn` | `ParallelConfig(cfg=CFGParallelConfig())` |
| 专家并行 EP | MoE 头/专家（权重） | MoE 层 | MoE mixin + `ep_disk_ranges` | `ParallelConfig(expert=ExpertParallelConfig(ep_size=N))` |
| FSDP | 重复 block 权重 | 组件级 | 仅需已声明 `_repeated_blocks` | `ParallelConfig(fsdp=FSDPConfig(components=(...)))` |

- 统一入口 `ParallelConfig`，由 `from_pretrained(parallel_config=...)` 接收；**传入哪个轴的配置才启用哪个轴**，`ParallelConfig()` 不启用任何并行
- 轴份数不在配置里，由 `--nproc_per_node` 总卡数推出：只开 SP 时 SP=总卡数；开 CFG 时 CFG 固定占 2，SP=总卡数的一半
- **未传配置或单卡时，安装与分派为空操作**——这是单卡向后兼容的框架保证
- 加载链路：`from_pretrained` → `download_and_load_models(..., parallel_config)` → `init_parallel`（env://，torchrun 提供环境变量）；`ModelPool` 加载时 `install_sequence_parallel`，`load_model` 内 `install_expert_parallel` / `apply_fsdp2`

## 轴适用性门槛（先判定，不能默认全开）

**各轴能否接入取决于模型结构**，Step 3 必须逐轴判定：

| 轴 | 能接的条件 | 接不了的场景 |
|---|---|---|
| SP | DiT 为重复 block 栈、注意力可走 `attention_forward`、Q/KV 头数可整除序列轴份数 | 无并行入口的结构（SD/SDXL/yue2 类）；attn_mask/KV cache 等不支持结构须显式报错或 `sequence_parallel_disabled` 绕行；头数不整除（GQA 由 KV 头数定上限）；短序列场景 SP 可能比单卡更慢（收益判定，非硬禁） |
| CFG | 带 guidance（`cfg_scale != 1`）、正负两支独立前向、输出同形状 | 蒸馏模型 `cfg_scale=1`（无负分支，启用直接 ValueError）；正负拼 batch 一次前向的形态（与 CFG 轴互斥，显式报错）；只支持 SP 的模型（如 minimax_music3、qwen_video_edit）；跨支共享可变状态须可按分支分开 |
| EP | MoE 模型，头数（HeadSharded）或专家数（ExpertSharded）可整除 `ep_size`，`ep_size` 整除序列组大小 | 非 MoE 模型（无专家可切）；分片单元数不整除；与 FSDP 同模型互斥 |
| FSDP | 组件声明了 `_repeated_blocks`；接入只需 FSDPConfig，无模型改动 | 被分片组件不能同时 `vram_limit`/量化；与 EP 同模型互斥 |

## 轴选择优先级与默认规划

Step 3 按以下优先顺序推导轴规划（依据使用文档「怎么分配这两个轴」）：

1. **默认 8 卡**生成脚本（`--nproc_per_node=8`）；受头数整除约束时取可行约数并在规划表写明原因（各 series 序列轴上限见使用文档「选几张卡」）
2. **优先 CFG + SP**：带 guidance 的模型默认 `CFG2 × SP4`（实测 8 卡上明显快于 SP8）；蒸馏/无 guidance（`cfg_scale=1`）退化为 `SP8`
3. **特殊结构必接**：MoE 模型需要接 EP（在 SP 局部分片上叠加，`ep_size` 整除序列组大小与分片单元数）；其他特殊结构按 recipe 案例选型（KV 前缀、流式 KV、逐块切分等）
4. **FSDP 默认要接，但脚本按显存门槛取舍**：skill 默认完成 FSDP 接入准备；**生成脚本时，若模型不切权重也能在单卡 96G 显存内运行，则该脚本的 `parallel_config` 不加 FSDP 轴**，超过 96G 才加 `fsdp=FSDPConfig(...)`
   - 显存评估以不切权重的实测峰值显存为准（单卡或 SP-only 运行测得），96G 为单卡门槛
   - FSDP 与 EP 同模型互斥：MoE 模型已接 EP 时不再叠 FSDP
5. 头数/结构约束优先于默认 8 卡

## 工作流程

### ⚠️ 通用执行规则（适用于下方所有 Step）

**每条 Step 开始前**：重读本步骤描述，确认核心约束与报告路径。
**每条 Step 结束后**：先读取现有报告再追加，更新渐进式报告 `packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md`，并用 `sed -i` 更新步骤对照表状态。即使某 Step 跳过或失败也必须记录。格式见 [step-report.md](../diffsynth-integrator/references/step-report.md)。

### 0. 读取蓝图信息 / 确认前置

> 📖 开始前：重读本步骤描述，确认流程与报告路径

从蓝图报告读取：Conda 环境名称、Pipeline 类名、模型组件清单、功能列表、**并行可行性分析章节**（diffsynth-analyze-target 已产出；独立执行无蓝图时本 skill 在 Step 3 自行分析）。

确认前置条件（见「前置条件」节）。确认单卡一致性基线输出可复用（接入阶段保存的输出）；无可用基线时 Step 7 补跑一次改造前单卡。

> 📝 完成后：更新渐进式报告

### 1. 初始化执行日志目录

> 📖 开始前：重读本步骤描述，确认流程与报告路径

创建执行日志目录结构：

```bash
EXEC_LOG_DIR="packages/{model-name}/.sisyphus/execution-logs/$(date +%Y%m%d_%H%M%S)_parallel-inference"
mkdir -p ${EXEC_LOG_DIR}/{outputs,scripts,checkpoints}
```

> 📝 完成后：更新渐进式报告

### 2. 制定执行计划

> 📖 开始前：重读本步骤描述，确认流程与报告路径

基于蓝图（含 §2.4 并行可行性初步分析）制定执行计划，输出到 `packages/{model-name}/.sisyphus/plans/parallel-inference-plan.md`，包含：

- 基本信息（模型名称、Skill、执行时间）
- 待接入功能列表：每个功能对应的标准脚本与并行脚本路径
- 初步轴方向：据蓝图 §2.4 对 SP/CFG/EP/FSDP 可行性的初判
- 执行步骤规划：Step 3–9 各步的目标与产出物

**向用户展示计划并等待确认**后再开始。详细轴规划在 Step 3 完成并再次确认。

> 📝 完成后：更新渐进式报告

### 3. 并行可行性分析与轴规划（核心）

> 📖 开始前：重读本步骤描述，确认流程与报告路径

**逐组件分析结构**，输出可行性判定：

| 分析项 | 内容 | 决定的轴 |
|---|---|---|
| block 栈 | 重复 block 的类与容器（`ModuleList` 索引连续同类段）、`_repeated_blocks` 声明 | SP / FSDP |
| 注意力布局 | Q/KV 头数、GQA、pattern（`b n s d`/`b s n d`）、是否已走 `attention_forward` | SP（头数整除上限） |
| cross-attention | 文本 K/V 是否复制上下文、子模块名 | SP `no_exchange_modules` |
| KV 前缀 / 流式 KV | 是否有缓存前缀、chunk 间留本卡的 KV | SP `kv_prefix_inputs` / None 输出 |
| guidance | 有无负分支、`cfg_scale` 默认值、是否正负拼 batch | CFG |
| MoE | 是否 MoE、头数/专家数、路由方式 | EP |
| 显存 | 不切权重的峰值显存（实测或估算） | FSDP 脚本取舍（96G 门槛） |

**特殊 case 逐项判定**：对照「recipe 案例选型表」节（即接入指南 §3.3 的每个案例），**逐项**判定目标模型是否符合、依据何在（复核蓝图 §2.4 的初步判定并补全代码位置）。每个适用的 case 都要在 Step 4 落实对应处理，不适用的注明原因，输出 case 判定表。

**按「轴适用性门槛」逐轴判定能接/不能接及原因**，再按「轴选择优先级与默认规划」输出轴规划表：

```markdown
| 轴 | 可行性 | 份数 | 依据 |
|---|---|---|---|
| SP | 可接 | 4 | KV 头数 8 可整除；block 栈 N 层 |
| CFG | 可接 | 2 | cfg_scale 默认 7.5，正负独立前向 |
| EP | 不可接 | — | 非 MoE |
| FSDP | 脚本不加 | — | 不切权重峰值 XX G ≤ 96G |
总卡数 8 = CFG2 × SP4
```

**向用户展示轴规划并等待确认**后再进入 Step 4。

> 📝 完成后：更新渐进式报告

### 4. 模型侧适配

> 📖 开始前：重读本步骤描述，确认流程与报告路径

模型侧是并行接入改动最重的部分。遵循 diffsynth-model-code 的约定（attention 替换见 [attention-replacement.md](../diffsynth-model-code/references/attention-replacement.md)；向后兼容原则：任何修改不能改变已有单卡 `forward` 逻辑和输出）。按 Step 3 的 case 判定逐项落实，block 与 DiT 模型类骨架见 [templates.md](references/templates.md)，完整案例代码见接入指南 §3.3。

**4.1 block 栈梳理与 forward 签名适配**

- 识别栈：框架把**同一容器下索引连续、类相同**的一段 block 识别为一个栈，只在栈入口切分、出口还原。带 recipe 声明的类即 block；未声明的类整份复制运行，会把前后的 block 切成两个栈。若目标模型的 block 不在干净的同类 `ModuleList` 中，先梳理结构使其可被识别为栈
- forward 签名对齐：recipe 的输入键必须与 block `forward` 的**命名参数**一致；把带 token 维的输入（含逐 token 伴随张量如 RoPE、mask）作为命名参数暴露。调用方逐块重传的伴随张量由前 hook 自动切分
- 多流返回顺序：block 返回 tuple/list 时，gather 声明按**返回值顺序**写（可与输入顺序相反），各流长度不同各自补齐裁剪
- 块间需完整序列的旁路计算：标记为 `gather_between_blocks` 场景（Step 5 在 pipeline 置位）

**4.2 注意力统一与 varlen 改写**

- block 内**所有**注意力改为 `attention_forward`，保留原布局参数；裸 `F.scaled_dot_product_attention`、`flash_attn_func` 等替换掉。交换只发生在 `attention_forward` 内部

```python
from ..core.attention import attention_forward
out = attention_forward(q, k, v, q_pattern="b n s d", k_pattern="b n s d",
                        v_pattern="b n s d", out_pattern="b n s d")
```

- 按段循环 → 一次 varlen：把全局段边界 `bounds` 转成 `cu_seqlens`，一次调用替代逐段注意力（分片边界与段边界不重合时逐段会只拿到一部分）
- 段编号/稠密 mask → `cu_seqlens`：由 `segment_ids` 的变化点现场算出 `cu_seqlens`，取代 `[B,S,S]` 稠密 mask；packed batch 用各样本长度累加得段边界
- 混合注意力范围（如 AR token 因果 + 生成 token 双向）：两遍 varlen 分别算（`is_causal=True/False`，`cu_seqlens` 用**全局** `token_types` 计算），再按**本地** `token_types` 合并：

```python
out_ar = attention_forward(q, k, v, ..., is_causal=True, cu_seqlens=cu_ar)
out_full = attention_forward(q, k, v, ..., is_causal=False, cu_seqlens=cu_full)
local_ar = ~token_types[0].bool()   # 已按声明切分，是本 rank 的那段
out = torch.where(local_ar[None, None, :, None], out_ar, out_full)
```

- padding 精确一致：`cu_seqlens` 只覆盖真实长度时尾部补齐自然被排除；或保留长度为真实序列长 S 的 mask 截掉 k/v 尾部补齐；有效 token 中间有空洞时按 `mask[0].nonzero()` 重排成连续序列 + 全 True mask。**中段补齐无法裁除**（如双流拼接后各流分别补齐）时接受微小偏差并归因

**4.3 recipe 声明**

在 block 类上加 `@sequence_parallel_recipe`，按 Step 3 判定的适用 case 对照「recipe 案例选型表」逐个落实。四个参数（后两个按结构选用，多数模型只需前两个）：

```python
from ..core.distributed import sequence_parallel_recipe

@sequence_parallel_recipe(
    split_dimensions_for_inputs={"x": 1, "freqs": 0},
    gather_dimensions_for_outputs={"x": 1},
    no_exchange_modules=("cross_attn",),
    kv_prefix_inputs={"kv_prefix": 1},
)
class Block(torch.nn.Module):
    def forward(self, x, freqs, kv_prefix=None):
        ...
        return x
```

输入声明规则：
- 只声明带 token 维的输入；per-sample 量（如 `[B, 6, D]` 调制参数）不声明
- 未声明参数原样透传；`None` 与非张量不产生长度条目，且须在整个栈内保持非张量
- tuple/list（含 namedtuple）递归遍历，同一参数下的张量叶子须共享声明的 token 维与长度
- 序列长度不整除时尾部补零，出口按关联输入名裁掉；补齐 token 参与注意力，需精确一致时用 `cu_seqlens` 或 mask 排除（见 4.2）

输出声明规则（`gather_dimensions_for_outputs` **按返回值顺序**逐项）：
- 返回单张量声明一项；返回 tuple/list 按顶层元素顺序逐项声明，只有被 gather 的项须是张量
- 值为整数：键必须是已声明输入名，沿指定维收集、按该输入补齐量裁剪（gather 维可与切分维不同）；对应输入为 `None` 时该输出原样返回
- 值为 `None`：键只标识返回项，无需同名输入，跳过收集与裁剪（即使同名输入参与了切分）——流式 KV 留本卡场景
- `kv_prefix_inputs` 的键不得出现在 `split_dimensions_for_inputs` 中

声明只认类自己的 `__dict__`，**子类不继承**；开启显存管理后 block 被换成包装模块，框架拆一层识别内层类。

**4.4 特殊结构处理**

- 复制的 cross-attention（文本只作上下文、不被该层更新、每卡完整副本）：把子模块名列入 `no_exchange_modules`（可多个、可嵌套），其内部注意力走本地内核，同 block 的自注意力仍照常交换
- 复制的 KV 前缀（缓存文本/参考条件，每卡完整一份）：前缀作为独立输入传进 block，用 `kv_prefix_inputs` 声明不切分（序列维按自身布局）；框架只交换后缀、前缀按 KV 头本地切片拼回，一次 softmax。该路径不支持 `attn_mask`
- 写 KV cache 的前缀编码需要完整序列：用 `sequence_parallel_disabled()` 关掉这一遍（见 4.5），产出的缓存随后作为复制前缀供分片前向使用
- 流式 KV 留本卡：block 返回的 KV 输出在 gather 声明中标 `None`；注意力回调中去掉补位、保存本卡 K/V，下一 chunk 仍由本卡处理这些头，无需再切分或跨卡收集

**4.5 不支持场景显式报错 / 关掉并行**

不支持的结构显式抛错，不静默降级：

```python
from ..core.distributed import current_sequence_parallel_state
if current_sequence_parallel_state() is not None and (attn_mask is not None or kv_cache is not None):
    raise NotImplementedError("... sequence parallelism does not support attention masks or KV caches")
```

无法并行、需整份运行的函数（写 KV cache 前缀编码等）用 `sequence_parallel_disabled()`（装饰器/上下文管理器，只影响包住的那一遍，栈仍安装着）：

```python
from ..core.distributed import sequence_parallel_disabled

@sequence_parallel_disabled()
def encode_prefix(self, ...):
    ...
```

**4.6 EP 适配（仅 MoE 且 EP 可行时）**

按路由方式选 mixin：
- `HeadShardedMoEMixin`（按头切，rank 本地路由，all-to-all dispatch/combine，参考 `models/magi2_preview_dit.py` 的 `CoreMultiHeadMoE`）
- `ExpertShardedMoEMixin`（按专家切，每卡完整 router、全局 top-k、只跑本地专家，复制输入走 all-reduce，参考 Vidu-S3 Pro）
- 实现 `ep_disk_ranges` 暴露本 rank 权重行范围，loader 用 SliceDiskMap 只读本 rank 行（初始加载与 VRAM disk onload 均适用）
- `ep_size` 整除序列组大小与分片单元数（头数或专家数）

**4.7 FSDP 模块定义（FSDP 可行时）**

FSDP 靠 DiT **模型类**上的 `_repeated_blocks` 识别重复 block 做 `fully_shard`（`core/distributed/fsdp2.py` 按类名跨 MRO 匹配、去嵌套）。若模型类尚未声明，在 DiT 类体补上（torch.compile 区域编译也用它）：

```python
class {SeriesName}DiT(nn.Module):
    _repeated_blocks = ["{SeriesName}TransformerBlock"]   # 类名字符串，多种重复 block 全部列出
```

- 值须与实际 block 类名**逐字一致**：写错不报错但不分片任何模块（FSDP 因找不到 block 抛 ValueError）
- `FSDPConfig.components` 留空分片所有声明了 `_repeated_blocks` 的组件，指定则只分片列出的（配置在 Step 5）
- 被分片组件不能同时 `vram_limit`/量化，与 EP 同模型互斥
- 完整模型类骨架见 [templates.md](references/templates.md) 的「DiT 模型类（FSDP 模块定义）」

**4.8 单卡兼容守卫**

recipe 是类级声明不改 forward 逻辑；注意力统一/varlen 改写可能引入内核级数值差异。模型侧改完后先做单卡 forward 一致性核对（与改造前/目标库逐 block 比对），确认单卡行为不变后再进 Step 5；差异须在 Step 7 比对 1 中暴露并归因修正。

> 📝 完成后：更新渐进式报告

### 5. pipeline 侧适配

> 📖 开始前：重读本步骤描述，确认流程与报告路径

**5.1 `from_pretrained` 透传 `parallel_config`**（若尚无）：

```python
@staticmethod
def from_pretrained(..., vram_limit: float = None, parallel_config=None):
    pipe = {SeriesName}Pipeline(device=device, torch_dtype=torch_dtype)
    model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)
    ...
```

进程组建立与 hook 安装由框架完成，pipeline 不需手动 `init_parallel`/`install_sequence_parallel`。

**5.2 CFG 统一入口**：去噪循环里正负两次前向交给 `cfg_guided_model_fn`（`diffsynth/diffusion/base_pipeline.py`），两支差异全部通过分支字典表达：

```python
noise_pred = self.cfg_guided_model_fn(
    self.model_fn, cfg_scale, inputs_shared, inputs_posi, inputs_nega,
    **models, timestep=timestep,
)
```

- 负支单独权重：`inputs_nega["dit"] = self.dit_uncond`（模型对象也是关键字参数）
- 正负拼 batch 一次前向的形态与 CFG 轴互斥，启用时显式报错
- 跨支共享可变状态（缓存计数器/跳步决策）按分支分开保存

**5.3 逐块切分场景**：块间存在对完整序列运行的旁路计算（如 MOVA 双塔交替 + 桥）时，启用 SP 自动置位 `gather_between_blocks=True`（frozen dataclass 双层 `replace`，参考 `pipelines/mova_audio_video.py`）：

```python
from dataclasses import replace
parallel_config = replace(parallel_config, sequence=replace(parallel_config.sequence, gather_between_blocks=True))
```

**5.4 FSDP 配置**：按 Step 3 规划，需要时加 `fsdp=FSDPConfig(components=("dit",))`（留空则分片所有声明了重复 block 的组件）；无模型改动。注意被分片组件不能同时 `vram_limit`/量化、与 EP 互斥。

> 📝 完成后：更新渐进式报告

### 6. 生成并行示例脚本

> 📖 开始前：重读本步骤描述，确认流程与报告路径

对每个功能，从 `model_inference/{feature}.py` 生成 `model_inference_parallel/{feature}.py`，**同名一一对应**（脚本骨架见 [templates.md](references/templates.md) 的「并行推理脚本模板」）。与标准脚本差别仅三处：

1. **首行注释即启动命令**，默认 8 卡：
   `# torchrun --standalone --nproc_per_node=8 examples/{series}/model_inference_parallel/{feature}.py`
2. **传入 `parallel_config`**（按 Step 3 规划的轴组合；FSDP 轴按 96G 门槛取舍）：

```python
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, CFGParallelConfig
import torch.distributed as dist

pipe = {SeriesName}Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[...],
    tokenizer_config=...,
    parallel_config=ParallelConfig(sequence=SequenceParallelConfig(backend="ulysses"), cfg=CFGParallelConfig()),
)
```

3. **只在 rank0 保存**：`if dist.get_rank() == 0: image.save(...)`（每张卡都算出完整结果，避免多进程写同一文件）

推理参数与标准脚本保持一致。覆盖范围：基础生成必做；编辑/参考图/量化变体按需（量化权重 + SP 组合参考 `examples/vidu_s3/model_inference_parallel/` 的 INT8/W4A8 脚本）。

**与显存管理同用**：启用 `vram_limit` 时 vram_config 四个 device 全设 `cuda`（权重常驻）；cpu offload 每步重传权重会稀释加速比。

> 📝 完成后：更新渐进式报告

### 7. 验证

> 📖 开始前：重读本步骤描述，确认流程与报告路径

**共 2 次运行，不分轴单跑**（同权重、同 seed、同参数）：

1. **改造后单卡 1 次**：守卫单卡向后兼容——与接入阶段已验证的单卡基线比对，期望一致（注意力内核变化时允许内核级差异）。无可用基线时先补跑一次改造前单卡
2. **默认并行脚本 1 次 torchrun**：直接跑 Step 6 生成的脚本（CFG+SP+EP+FSDP 实际组合一起跑、一起验证）；与单卡输出比对；**各 rank 输出互比在该次运行内完成**（保存各 rank 输出对比；注意 `None` 留本卡的输出各 rank 本就不同，属正常）

**比对标准**：
- 单卡向后兼容：改造前后单卡期望一致（DiT 改动风险的验收门槛）
- **并行 vs 单卡：允许偏差，不强求逐位一致，但必须定位并解释偏差原因**。常见来源：
  - 尾部/中段 padding 参与注意力（中段补齐无法裁除，如 Boogu/ACE-Step）
  - 注意力内核差异（varlen 改写、cu_seqlens 路径）
  - 集合通信归约顺序（all-gather/all-reduce 浮点累加次序）
  - CFG 两支独立进程间的微小数值差异
- 偏差归因写入验证报告；无法归因的异常偏差（NaN/Inf、形状错误、量级异常）仍须排查修复

**耗时**：在上述运行中顺带记录 DiT 累计耗时与端到端耗时。图像比逐像素 max/mean，视频比解码帧，音频比波形。

**不做训练回归**（单卡行为不变由比对 1 守卫，训练路径不受影响）。

运行命令（环境允许时）：

```bash
cd {diffsynth_root}
export DIFFSYNTH_SKIP_DOWNLOAD=true
# 单卡
conda run -n {conda_env_name} python examples/{series}/model_inference/{feature}.py
# 并行（按脚本首行注释）
conda run -n {conda_env_name} torchrun --standalone --nproc_per_node=8 examples/{series}/model_inference_parallel/{feature}.py
```

> 📝 完成后：更新渐进式报告（含偏差归因与耗时）

### 8. 文档登记

> 📖 开始前：重读本步骤描述，确认流程与报告路径

按 diffsynth-docs 的列约定登记并行推理：
- 模型文档页「模型总览」表的 **Parallel Inference 列**：链接 `model_inference_parallel/` 脚本（完整 GitHub URL），无并行脚本填 `-`
- README 全局表对应行的并行推理列（根相对路径 `/examples/...`）
- 中英文档同步

> 📝 完成后：更新渐进式报告

### 9. 最终验证

> 📖 开始前：重读本步骤描述，确认流程与报告路径

检查：并行脚本与标准脚本同名对应、首行 torchrun 注释正确、轴配置与 Step 3 规划一致、rank0 保存；报告与执行日志完整；文档列已登记。如有缺失立即补充。

> 📝 完成后：更新渐进式报告，追加执行摘要，状态置为已完成

## recipe 案例选型表

按结构特征选择写法（完整案例代码见接入指南 §3.3，此处给最小声明与参考文件）：

| 结构特征 | 声明要点 | 参考 |
|---|---|---|
| 单流，token 共用一套权重 | 声明 token 维 + 逐 token 伴随张量（RoPE/mask）；token 维不一定是 1 | Z-Image `models/z_image_dit.py:157`；ERNIE（`[S,B,H]` 布局 token 维 0） |
| 复制的 cross-attention（文本只作上下文） | `no_exchange_modules=("cross_attn",)`，可列多个 | Wan `models/wan_video_dit.py:189`；LTX-2 `("attn2","audio_attn2")` |
| 复制的 KV 前缀（缓存文本/参考条件） | `kv_prefix_inputs={"kv_prefix": 1}`（前缀序列维按自身布局）；写缓存遍用 `sequence_parallel_disabled` | Qwen-Image-2.1 `models/qwen_image_21_dit.py:361`；SenseNova（前缀维 2） |
| 双流/多流（联合注意力一起更新） | 各流与各自 RoPE 都声明；gather 按**返回顺序**写（可与输入顺序相反） | FLUX `models/flux_dit.py:110`；Qwen-Image；LTX-2 video/audio |
| 块间旁路需完整序列 | pipeline 置 `gather_between_blocks=True`，每块各自成栈 | MOVA `pipelines/mova_audio_video.py:87` |
| varlen / 段边界 / 混合注意力范围 | 用 `cu_seqlens` 替代按段循环、稠密 mask、段编号；AR+双向用两遍 varlen 按本地 token_types 合并 | FLUX.3、Ideogram4、LingBot、HiDream-O1 |
| 自动 padding 精确一致 | 保留真实长度 mask 截掉尾部补齐；或重排打包 + 全 True mask；中段补齐无法裁除时接受微小偏差 | ERNIE、Krea2；Boogu/ACE-Step（中段偏差） |
| 无法并行的函数 | `@sequence_parallel_disabled()` 整份运行（写 KV cache 前缀编码等） | SenseNova、Qwen-Image-2.1 |
| 输出留本卡（流式 KV） | `gather_dimensions_for_outputs` 该项填 `None`，不收集不裁剪 | Vidu-S3：`{"target": 0, "source": 0, "video_kv": None}` |

最小可运行例子见接入指南 §3.4。

## 约束与冲突清单

- **头数整除**：参与交换的 Q 头数与 KV 头数都要被序列轴份数整除（GQA 由 KV 头数定上限）；CFG 轴与头数无关
- **cfg_scale=1 禁 CFG 轴**（蒸馏模型无负分支，启用直接 ValueError）
- **正负拼 batch 一次前向与 CFG 轴互斥**（显式报错）
- **跨支共享可变状态**按分支分开（否则跳步决策与单卡不同）
- **EP 与 FSDP 不能作用于同一模型**
- **FSDP 分片组件不能同时 vram_limit/量化**
- **recipe 声明不继承**（只认类自己的 `__dict__`）
- **padding 偏差**：尾部可裁除；中段补齐（Boogu/ACE-Step）无法截除，接受微小偏差并归因
- **use_usp（xfuser 旧方案）与 parallel_config 互斥**，不要同时启用（旧方案已停止维护）

## 核心原则

- **单卡向后兼容**：改造前后单卡输出一致是验收门槛；不传 `parallel_config` 即单卡路径
- **可行性优先**：先判定各轴能不能接（CFG/EP 可能接不了），再按优先级规划，不默认全开
- **验证以默认并行脚本为准**：实际轴组合一起跑一起验证，不分轴单跑；并行偏差须归因，不强求逐位一致
- **显式报错优于静默降级**：不支持的结构（attn_mask/KV cache/batch 合并/cfg_scale=1）明确抛错
- **不改单卡推理逻辑**：recipe 是类级声明；注意力/varlen 改写以单卡一致为约束
- **不做训练回归**：训练路径不受影响，由单卡兼容守卫

## 蓝图需求

本 skill 从蓝图报告获取：Conda 环境名称、Pipeline 类名、模型组件清单、功能列表、并行可行性分析章节（block 栈/头数 GQA/cross-attn/KV 前缀/MoE/guidance）。独立执行无蓝图时，Step 3 自行分析。

## 输出

### 生成的文件

- **并行示例脚本**：`{diffsynth_root}/examples/{series}/model_inference_parallel/{feature}.py`（每个 `model_inference/{feature}.py` 对应一个）
- **模型/pipeline 适配**：recipe 声明、注意力统一、`_repeated_blocks`、`from_pretrained` 透传、CFG 入口、EP mixin（如适用）
- **计划**：`packages/{model-name}/.sisyphus/plans/parallel-inference-plan.md`
- **执行日志**：`packages/{model-name}/.sisyphus/execution-logs/{timestamp}_parallel-inference/`（outputs/scripts/checkpoints）

### 渐进式步骤报告

**每个步骤完成后立即追加记录**。格式详见 [step-report.md](../diffsynth-integrator/references/step-report.md)。报告路径：`packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md`。独立执行时同样适用本路径约定。

**首次创建（skill 开始时）**：

```bash
mkdir -p packages/{model-name}/.sisyphus/skill_work_report

cat > packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md << EOF
# diffsynth-parallel-inference 执行报告

> 自动生成，记录本 skill 执行过程中的每个步骤。

## 基本信息

| 字段 | 值 |
|------|-----|
| 模型名称 | {model-name} |
| Skill | diffsynth-parallel-inference |
| 开始时间 | \$(date -Iseconds) |
| 状态 | 进行中 |

## 步骤对照表

| Step | 名称 | 对应 Workflow | 状态 |
|------|------|---------------|------|
| 1 | 读取蓝图信息 | Step 0 | ⬜ |
| 2 | 初始化执行日志目录 | Step 1 | ⬜ |
| 3 | 制定执行计划 | Step 2 | ⬜ |
| 4 | 并行可行性分析与轴规划 | Step 3 | ⬜ |
| 5 | 模型侧适配 | Step 4 | ⬜ |
| 6 | pipeline 侧适配 | Step 5 | ⬜ |
| 7 | 生成并行示例脚本 | Step 6 | ⬜ |
| 8 | 验证 | Step 7 | ⬜ |
| 9 | 文档登记 | Step 8 | ⬜ |
| 10 | 最终验证 | Step 9 | ⬜ |

---

## 执行时间线
EOF
```

**每完成一个步骤后追加**：

```bash
cat >> packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md << EOF

### Step {N}: {步骤名称}
- **状态**: ✅ 完成 / ❌ 失败 / ⬜ 跳过
- **完成时间**: \$(date -Iseconds)
- **做了什么**: {简要描述}
- **关键结果**: {1-2 句话说明结果}
- **输出文件**: \`{文件路径}\`
EOF
```

同时更新步骤对照表状态：

```bash
sed -i 's/| {N} | {步骤名称} | ... | ⬜ |/| {N} | {步骤名称} | ... | ✅ |/' \
  packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md
```

**全部完成后追加摘要**：

```bash
cat >> packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md << EOF

---

## 执行摘要

- **总步骤数**: 10
- **成功**: {N}
- **失败**: {N}
- **跳过**: {N}
- **轴规划**: {SP/CFG/EP/FSDP 份数与总卡数}
- **总耗时**: {duration}
EOF

sed -i 's/| 状态 | 进行中 |/| 状态 | 已完成 |/' \
  packages/{model-name}/.sisyphus/skill_work_report/parallel-inference-report.md
```

### 向用户报告

并行接入完成后，向用户报告 **必须写入文件**：

```bash
cat > packages/{model-name}/.sisyphus/user_report/parallel-inference-report.md << 'OUTER_EOF'
## ✅ 并行推理接入完成

执行日志: `packages/{model-name}/.sisyphus/execution-logs/latest/`

### 轴规划与可行性

| 轴 | 可行性 | 份数 | 依据 |
|----|--------|------|------|
| SP | {可接/不可接} | {N} | {…} |
| CFG | {…} | {…} | {…} |
| EP | {…} | {…} | {…} |
| FSDP | {…} | {…} | {96G 门槛取舍} |

### 生成的文件

- 并行示例脚本: `{diffsynth_root}/examples/{series}/model_inference_parallel/`
- 模型/pipeline 适配: {recipe/注意力/_repeated_blocks/透传/EP}

### 验证结果

| 字段 | 值 |
|------|-----|
| 单卡向后兼容 | PASSED / FAILED |
| 并行 vs 单卡偏差 | {max/mean + 归因} |
| 各 rank 一致性 | PASSED / FAILED |
| 耗时（DiT / 端到端） | {…} |

请确认并行脚本与结果是否符合预期。
OUTER_EOF
```