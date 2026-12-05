# 环境变量

`DiffSynth-Studio` 可通过环境变量控制一些设置。

在 `Python` 代码中，可以使用 `os.environ` 设置环境变量。请注意，环境变量需在 `import diffsynth` 前设置。

```python
import os
os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "./path_to_my_models"
import diffsynth
```

在 Linux 操作系统上，也可在命令行临时设置环境变量：

```shell
DIFFSYNTH_MODEL_BASE_PATH="./path_to_my_models" python xxx.py
```

以下是 `DiffSynth-Studio` 所支持的环境变量。

## `DIFFSYNTH_SKIP_DOWNLOAD`

是否跳过模型下载。可设置为 `True`、`true`、`False`、`false`，若 `ModelConfig` 中没有设置 `skip_download`，则会根据这一环境变量决定是否跳过模型下载。

## `DIFFSYNTH_MODEL_BASE_PATH`

模型下载根目录。可设置为任意本地路径，若 `ModelConfig` 中没有设置 `local_model_path`，则会将模型文件下载到这一环境变量指向的路径。若两者都未设置，则会将模型文件下载到 `./models`。

## `DIFFSYNTH_ATTENTION_IMPLEMENTATION`

注意力机制实现的方式，可以设置为 `customized_fa_kernel`、`flash_attention_4`、`flash_attention_3`、`flash_attention_2`、`sage_attention`、`xformers`、`torch`。若未设置这一环境变量，则按 `customized_fa_kernel`、`flash_attention_4`、`flash_attention_3`、`flash_attention_2`、`xformers`、`torch` 的顺序自动选择可用的实现。由于 Sage Attention 在梯度反向传播时存在较大误差，会导致训练效果变差，我们不会自动启用它，如需使用请显式设置 `sage_attention`。若取值未知或对应实现不可用，会抛出 `ValueError` 并列出当前可用的实现。详见 [`./core/attention.md`](../API_Reference/core/attention.md).

## `DIFFSYNTH_DISK_MAP_BUFFER_SIZE`

硬盘直连中的 Buffer 大小，默认是 1B（1000000000），数值越大，占用内存越大，速度越快。

## `DIFFSYNTH_PREFETCH_DEPTH`

CPU Offload 推理时异步预取的深度（提前预取多少个模块），默认是 `1`，设为 `0` 可关闭。启用后，流式模块（未常驻 GPU 的层）在计算的同时，后续模块的权重会在独立 CUDA stream 上异步拷贝到 GPU，可隐藏部分拷贝耗时。需与 `DIFFSYNTH_PREFETCH_MIN_BYTES` 配合选择：实测 MAGI-2-preview 单卡 CPU Offload 场景下，`2` + 64 MiB 阈值提速约 11%（最优组合）；`1` + 256 MiB 阈值提速约 7%；`3` 及以上可能因在途副本与激活超出显存保留而 OOM，不建议设置。仅对使用 `layer_fast` Fast 包装器、且权重常驻 pinned CPU 的模型生效。

## `DIFFSYNTH_PREFETCH_MIN_BYTES`

参与异步预取的模块自有权重字节数下限，默认是 `67108864`（64 MiB）。只有不小于该值的流式模块才会被预取。该值与预取深度存在交互效应：深度为 `1` 时降低阈值（32/16 MiB）会让小模块插入调度链、推迟大模块拷贝，反而劣化；深度为 `2` 时配合 64 MiB 可补偿这一推迟，达到最优提速。推荐组合：`DIFFSYNTH_PREFETCH_DEPTH=2` + `DIFFSYNTH_PREFETCH_MIN_BYTES=67108864`。

## `DIFFSYNTH_DOWNLOAD_SOURCE`

远程模型下载源，可设置为 `modelscope` 或 `huggingface`，控制模型下载的来源，默认值为 `modelscope`。
