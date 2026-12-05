# Environment Variables

`DiffSynth-Studio` can control some settings through environment variables.

In `Python` code, you can set environment variables using `os.environ`. Please note that environment variables must be set before `import diffsynth`.

```python
import os
os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "./path_to_my_models"
import diffsynth
```

On Linux operating systems, you can also temporarily set environment variables from the command line:

```shell
DIFFSYNTH_MODEL_BASE_PATH="./path_to_my_models" python xxx.py
```

Below are the environment variables supported by `DiffSynth-Studio`.

## `DIFFSYNTH_SKIP_DOWNLOAD`

Whether to skip model downloads. Can be set to `True`, `true`, `False`, `false`. If `skip_download` is not set in `ModelConfig`, this environment variable will determine whether to skip model downloads.

## `DIFFSYNTH_MODEL_BASE_PATH`

Model download root directory. Can be set to any local path. If `local_model_path` is not set in `ModelConfig`, model files will be downloaded to the path pointed to by this environment variable. If neither is set, model files will be downloaded to `./models`.

## `DIFFSYNTH_ATTENTION_IMPLEMENTATION`

Attention mechanism implementation method. Can be set to `customized_fa_kernel`, `flash_attention_4`, `flash_attention_3`, `flash_attention_2`, `sage_attention`, `xformers`, or `torch`. When this environment variable is not set, the implementation is selected automatically in the order `customized_fa_kernel`, `flash_attention_4`, `flash_attention_3`, `flash_attention_2`, `xformers`, `torch`. Sage Attention is not enabled automatically because its gradient backward pass introduces a large error that degrades training quality; set `sage_attention` explicitly to use it. An unknown or unavailable value raises a `ValueError` listing the currently available implementations. See [`./core/attention.md`](../API_Reference/core/attention.md) for details.

## `DIFFSYNTH_DISK_MAP_BUFFER_SIZE`

Buffer size in disk mapping. Default is 1B (1000000000). Larger values occupy more memory but result in faster speeds.

## `DIFFSYNTH_PREFETCH_DEPTH`

Depth of asynchronous weight prefetch (how many modules to prefetch ahead) in CPU-offload inference. Default is `1`; set `0` to disable. When enabled, while a streaming module (a layer not resident in GPU memory) is computing, the weights of upcoming modules are copied to the GPU on a dedicated CUDA stream, hiding part of the copy time. Must be chosen together with `DIFFSYNTH_PREFETCH_MIN_BYTES`: measured on MAGI-2-preview single-card CPU offload, `2` with a 64 MiB threshold gives ~11% speedup (best combination); `1` with a 256 MiB threshold gives ~7%; `3` or more may OOM because in-flight replicas plus activations exceed the reserved memory headroom, and is not recommended. Only effective for models using the `layer_fast` Fast wrappers with weights resident in pinned CPU memory.

## `DIFFSYNTH_PREFETCH_MIN_BYTES`

Minimum own-weight byte size for a module to participate in asynchronous prefetch. Default is `67108864` (64 MiB). Only streaming modules at least this large are prefetched. This value interacts with the prefetch depth: at depth `1`, lowering the threshold (32/16 MiB) lets small modules into the prefetch chain and delays the copies of large modules, degrading the speedup; at depth `2`, combining with 64 MiB compensates for that delay and achieves the best speedup. Recommended combination: `DIFFSYNTH_PREFETCH_DEPTH=2` + `DIFFSYNTH_PREFETCH_MIN_BYTES=67108864`.

## `DIFFSYNTH_DOWNLOAD_SOURCE`

Remote model download source. Can be set to `modelscope` or `huggingface` to control the source of model downloads. Default value is `modelscope`.