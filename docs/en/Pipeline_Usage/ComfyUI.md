# ComfyUI

[DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI) is the official custom node pack built on `DiffSynth-Studio` for [ComfyUI](https://github.com/Comfy-Org/ComfyUI). It integrates model loading, VRAM management, model quantization, LoRA loading, and model inference into ComfyUI, enabling image and video generation and editing, audio generation, and audio-video generation through visual workflows.

Unlike the native ComfyUI model loading and sampling workflow, DiffSynth-ComfyUI uses the Pipeline of DiffSynth-Studio to run inference. Each supported model architecture has corresponding Loader and Inference nodes, so the model's inference logic is consistent with the Python interface introduced in [Model Inference](./Model_Inference.md). Model files can be downloaded from ModelScope or Hugging Face according to the workflow configuration.

* [DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI): Custom nodes, installation, and plugin updates.
* [Official Workflows](https://github.com/modelscope/DiffSynth-Studio/tree/main/ComfyUI): Example workflows for supported models.

[![DiffSynth-ComfyUI](https://github.com/user-attachments/assets/be990357-5b44-4f3b-b646-a80f2f7567d5)](https://github.com/modelscope/DiffSynth-ComfyUI)

## Installation

### Installing ComfyUI

If you have not installed [ComfyUI](https://github.com/Comfy-Org/ComfyUI), follow its [official installation guide](https://github.com/Comfy-Org/ComfyUI#installing). Comfy Desktop is a convenient choice for users who prefer a graphical installer; Windows Portable and manual installation are also available. If you can already run ComfyUI successfully, skip this step.

### Installing DiffSynth-ComfyUI

There are two ways to install [DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI): through ComfyUI-Manager or manually with Git. Both require the `diffsynth` Python package in the environment used to run ComfyUI. It is installed as a dependency of the node pack; there is no need to clone DiffSynth-Studio or launch a separate server for normal use.

#### Method 1: ComfyUI-Manager (recommended)

Comfy Desktop includes ComfyUI-Manager by default. If you use a manual or portable installation and Manager is not available, follow the [ComfyUI-Manager installation guide](https://docs.comfy.org/manager/install) to enable it. There is no need to install Manager again if it is already working.

1. Open ComfyUI and click **Manage Extensions** in the sidebar. If you use the legacy Manager interface, click **Manager** and open **Install Custom Nodes** (or **Custom Nodes Manager**).
2. Search for **DiffSynth-ComfyUI**. In the new interface, search by node pack (Node Pack) rather than by individual node. The publisher is `diffsynth`, and the Registry ID is `diffsynth-studio-comfyui`.
3. Select the pack and click **Install**. Use a released version that is compatible with your workflow. Manager installs the custom node pack and handles its declared Python dependencies, including `diffsynth`.
4. After installation, restart ComfyUI and refresh the interface. Allow any pending dependency installation tasks to finish during startup.
5. Find `DiffSynth` in the node menu. Once the DiffSynth configuration, Loader, and Inference nodes are available, follow [Quick Start](#quick-start) to run a workflow.

For more information about the Manager interface, refer to the [new UI guide](https://docs.comfy.org/manager/pack-management) or [legacy UI guide](https://docs.comfy.org/manager/legacy-ui).

#### Method 2: Manual installation

Manager is not required when installing the node pack manually. This method is suitable for users who prefer Git or need a specific source revision.

Stop ComfyUI first. Locate its installation directory and activate the Python environment used to run it. Run the following commands from the ComfyUI root directory:

```shell
git clone https://github.com/modelscope/DiffSynth-ComfyUI.git custom_nodes/DiffSynth-ComfyUI
python -m pip install -r custom_nodes/DiffSynth-ComfyUI/requirements.txt
```

If you use Windows Portable, run the equivalent commands from the extracted portable directory in PowerShell:

```powershell
git clone https://github.com/modelscope/DiffSynth-ComfyUI.git ComfyUI/custom_nodes/DiffSynth-ComfyUI
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\DiffSynth-ComfyUI\requirements.txt
```

Restart ComfyUI using your usual launch command or script. Search for `DiffSynth` in the node menu to verify that the nodes are available.

The first command downloads the custom node code, while the second installs the Python dependencies declared in [requirements.txt](https://github.com/modelscope/DiffSynth-ComfyUI/blob/main/requirements.txt). Running `git clone` alone is not sufficient. Do not install a second copy of the plugin if it is already installed through Manager.

### Installing Optional Dependencies

The basic installation is sufficient to load supported nodes whose dependencies are available in the environment. Some workflows require additional packages, such as quantization backends or audio processing libraries. Install only those required for your workflow, using the same Python environment as ComfyUI.

| Feature | Example installation command |
| --- | --- |
| NF4 quantization | `python -m pip install bitsandbytes` |
| Optional quantization backends | `python -m pip install "diffsynth[quant]"` |
| Additional audio dependencies | `python -m pip install "diffsynth[audio]"` |
| EntroPack with a supported CUDA 12 environment | `python -m pip install "entropack[cuda12]"` |
| EntroPack with a supported CUDA 13 environment | `python -m pip install "entropack[cuda13]"` |
| YuE2 model | `python -m pip install "diffsynth[yue2,audio]"` |

For Windows Portable, replace `python` with `.\python_embeded\python.exe` when running these commands from the portable root. If using `uv`, specify the same target interpreter with `--python`. Choose the EntroPack extra that matches your environment; do not install both variants. For a source installation of DiffSynth-Studio, install the relevant extras from the same source revision.

See [Installing Dependencies](./Setup.md), [Model Quantization](./Quantization.md), and the [EntroPack project](https://github.com/modelscope/entropack) for detailed dependency information and hardware compatibility requirements. Some models require additional model-specific dependencies; refer to their respective Model Details documentation. Restart ComfyUI after installing additional dependencies.

## Quick Start

This section uses Qwen-Image as an example to introduce how to run DiffSynth-Studio inference in ComfyUI. The [official workflow](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/general_qwen_image.json) already includes the configuration required to download and load the model, manage VRAM, run inference, and save the output.

### Loading a Workflow

There are two ways to load an official workflow:

* **JSON file:** Select a workflow from the [Workflow Index](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/README.md#workflow-index), open its JSON file on GitHub, click **Download raw file**, and drag the downloaded JSON file onto the ComfyUI canvas. If you cloned DiffSynth-Studio, you can use the JSON file in its `ComfyUI/` directory directly.
* **Template browser:** Click **Templates** in the ComfyUI frontend sidebar to open the template browser, then select a workflow provided by DiffSynth-ComfyUI.

The workflow JSON stores the nodes, links, and parameter values. It does not contain model weights or the Python dependencies required to execute those nodes. If the imported workflow has missing nodes, install or update DiffSynth-ComfyUI and restart ComfyUI. See [Troubleshooting](#troubleshooting) below if the problem persists.

### Running Inference

The Qwen-Image workflow consists of the following groups:

| Group | Purpose |
| --- | --- |
| VRAM/Quantization Config | Configure the model's storage and computation devices, precision, and optional quantization. |
| Model Config | Specify the model repositories and files required by the pipeline. |
| Loader | Load the models and construct the Qwen-Image pipeline. |
| Inference | Set the prompt and inference parameters, generate an image, and save the result. |

1. Enter a prompt in the **DiffSynth: Qwen Image Inference** node.
2. Adjust `seed`, `num_inference_steps`, `height`, and `width` as needed. If the node exposes additional parameters such as `negative_prompt` and `cfg_scale`, configure them as needed.
3. Click **Run**. ComfyUI executes the connected nodes. DiffSynth-Studio resolves and downloads missing model files according to the ModelConfig nodes, loads the model, and runs inference. The first run may take longer because it typically involves downloading model files and initializing the models. Check the server terminal for download and loading progress.
4. The generated image is passed to the **Save Image** node and saved to ComfyUI's output directory by default.

You can modify the prompt or seed and run the workflow again. Save the workflow as a JSON file to keep your configuration. Supported models and inference parameters vary across pipelines; see the [Model Details](../README.md#section-2-model-details) section of the documentation.

For image editing and other conditional tasks, use a workflow designed for that task. For example, an image editing model may require a **Load Image** node connected to the Inference node's `edit_image` or `input_image` input. Video and audio workflows similarly require the appropriate input and output nodes. Do not assume that all models use the same input names, support all tasks, or use the same sampling settings.

## Building a Workflow

DiffSynth-ComfyUI nodes are located under the `DiffSynth` category. Right-click the canvas or use ComfyUI's node search to add them. The nodes are currently organized into four main subcategories:

| Category | Nodes | Corresponding DiffSynth-Studio interface |
| --- | --- | --- |
| `DiffSynth/config` | VRAM Config, Quantization Config, Mixed Quantize Config, ModelConfig, Merge ModelConfigs, VRAM Limit | `vram_config`, `QuantizeConfig`, `MixedQuantizeConfig`, `ModelConfig`, `model_configs`, `vram_limit` |
| `DiffSynth/loader` | Model-specific Loader | `Pipeline.from_pretrained(...)` |
| `DiffSynth/LoRA` | LoRA Clear, LoRA Load | `pipe.clear_lora()`, `pipe.load_lora(...)` |
| `DiffSynth/inference` | Model-specific Inference | `pipe(...)` |

Loader and Inference nodes are generated from the registered DiffSynth-Studio pipelines and their `from_pretrained` and `__call__` method signatures. The available node parameters therefore vary across model architectures and versions, and some specialized parameters of the Python interface are not exposed in the nodes. See the [Node Reference](#node-reference) below for detailed parameter descriptions and connection instructions.

### Example: Qwen-Image Text-to-Image

To construct the workflow manually, add four **DiffSynth: ModelConfig** nodes. Configure the model ID and file patterns as follows:

| Component | `model_id` | `origin_file_pattern` |
| --- | --- | --- |
| DiT | `Qwen/Qwen-Image` | `transformer/diffusion_pytorch_model*.safetensors` |
| Text Encoder | `Qwen/Qwen-Image` | `text_encoder/model*.safetensors` |
| VAE | `Qwen/Qwen-Image` | `vae/diffusion_pytorch_model.safetensors` |
| Tokenizer | `Qwen/Qwen-Image` | `tokenizer/` |

Connect the nodes as follows:

```mermaid
flowchart TD
    subgraph A["VRAM Configuration"]
        VC["VRAM Config"]
        VL["VRAM Limit"]
    end

    subgraph B["Model Configuration"]
        D["DiT ModelConfig"]
        T["Text Encoder ModelConfig"]
        V["VAE ModelConfig"]
        TK["Tokenizer ModelConfig"]
        M["Merge ModelConfigs"]

        D --> M
        T --> M
        V --> M
    end

    VC -.-> D
    VC -.-> T
    VC -.-> V

    M -->|model_configs| L["Qwen Image Loader"]
    TK -->|tokenizer_config| L
    VL -.->|vram_limit| L

    L -->|pipe| I["Qwen Image Inference"]
    I -->|image| S["Save Image"]
```

1. Connect the first three ModelConfig nodes to **Merge ModelConfigs**, then connect its output to the Qwen Image Loader's `model_configs` input. The tokenizer configuration is connected separately to `tokenizer_config` instead of being included in the list of model weight configurations.
2. To enable VRAM management, connect a **VRAM Config** node to the `vram_config` input of the three model weight ModelConfig nodes, and connect a **VRAM Limit** node to the Loader's `vram_limit` input. For initial settings, see [VRAM Config](#vram-config) and [VRAM Limit](#vram-limit) below. If sufficient VRAM is available, these nodes may be omitted.
3. Set the Loader's `device` to `cuda` and `torch_dtype` to `bfloat16` on a GPU that supports BF16 computation. Connect the Loader's `pipe` output to **DiffSynth: Qwen Image Inference**.
4. Connect the Inference node's `image` output to **Save Image**. Set the prompt and other parameters and run the workflow.

Some pipelines require additional configurations, such as `processor_config`, additional encoders, or LoRA-related configuration inputs. Start from the official workflow for that model rather than copying the Qwen-Image configuration unchanged. For example, the Qwen-Image-2.1 workflow connects a processor configuration to its Loader.

## Node Reference

This section introduces DiffSynth-ComfyUI nodes in the order of data flow in a typical workflow. First, configure VRAM management and quantization strategies for the model components. Then specify the model files, merge their configurations, and construct the pipeline. To use LoRA, insert the corresponding nodes between Loader and Inference. Finally, run inference and save the results. VRAM management, quantization, and LoRA nodes are optional; VRAM Limit connects directly to Loader rather than ModelConfig.

### VRAM Config

VRAM management is one of the distinctive features of DiffSynth-Studio. The **VRAM Config** node controls how model parameters are stored, transferred, and used for computation at different stages. Connect its `vram_config` output to the `vram_config` input of each model weight ModelConfig node that requires VRAM management.

The node has eight parameters, corresponding to the four states of DiffSynth-Studio's VRAM management mechanism:

| State | Device / dtype parameters | Description |
| --- | --- | --- |
| Offload | `offload_device`, `offload_dtype` | Storage when the model is not needed by the current inference stage. |
| Onload | `onload_device`, `onload_dtype` | Storage when the model is about to be used. |
| Preparing | `preparing_device`, `preparing_dtype` | Intermediate storage for model layers that can be prepared in advance for computation. |
| Computation | `computation_device`, `computation_dtype` | Device and precision used during model computation. |

The Loader's `torch_dtype` and `device` specify pipeline computation defaults; the VRAM Config node provides per-model placement and precision settings. The following are example configurations for a CUDA GPU supporting BF16. Each cell specifies `device / dtype`.

| Strategy | Offload | Onload | Preparing | Computation |
| --- | --- | --- | --- | --- |
| CPU Offload | `cpu / bfloat16` | `cuda / bfloat16` | `cuda / bfloat16` | `cuda / bfloat16` |
| Dynamic VRAM Management | `cpu / bfloat16` | `cpu / bfloat16` | `cuda / bfloat16` | `cuda / bfloat16` |
| Dynamic VRAM Management with FP8 storage | `cpu / float8_e4m3fn` | `cpu / float8_e4m3fn` | `cuda / float8_e4m3fn` | `cuda / bfloat16` |
| Disk Offload | `disk / disk` | `disk / disk` | `cuda / bfloat16` | `cuda / bfloat16` |

CPU Offload transfers inactive components to system memory. Dynamic VRAM management can additionally keep only part of a model on the GPU and load the remaining layers as needed, when supported by the model's module map. Disk Offload further reduces system memory requirements by loading parameters from disk on demand; use a fast SSD and check the model's compatibility. Disk Offload is limited to compatible `.safetensors` weights and conversion schemes. Combining it with model quantization requires a supported pre-quantized checkpoint rather than online quantization.

FP8 storage in VRAM Config is not the same as enabling a native FP8 computation backend: the configuration above computes in BF16 and stores weights with lower precision. It may introduce quality degradation. See [VRAM Management](./VRAM_management.md) for the full mechanism and limitations.

### Quantization Config

The **Quantization Config** node corresponds to `QuantizeConfig` in DiffSynth-Studio. It quantizes eligible linear layers (`nn.Linear`) using backends such as bitsandbytes, torchao, and EntroPack. Connect its `quant_config` output to the `quant_config` input of the ModelConfig node for the component to be quantized. Multiple model components can share a quantization configuration or use different configurations.

| Parameter | Description |
| --- | --- |
| `method` | Registered quantization method. Available choices depend on the plugin version. |
| `mode` | `dynamic` retains quantized linear layers during inference; `dequant_once` performs a one-time dequantization after quantization or loading quantized weights, restoring ordinary floating-point linear layers. The quantization error remains, but the same ongoing VRAM savings no longer apply. |
| `target_modules` | Names of the modules to quantize. Leave empty to select eligible linear layers by default. |
| `exclude_modules` | Exclude matching module names from quantization. |
| `load_prequantized` | Set to `True` only when loading a checkpoint saved in the matching quantized format. |

`target_modules` and `exclude_modules` accept comma-separated or newline-separated module names. The underlying framework matches full module names or dotted name suffixes. Model architecture, GPU support, backend installation, and the quantization method determine whether a configuration is usable. For example, the current node exposes methods including `bitsandbytes_nf4`, `torchao_int8_w8a16`, `comfy_kitchen_int8_w8a8`, and `entropack_lossy_quant_int8_raw`, but it does not expose every method in the Python quantization registry.

#### Example: Z-Image-Turbo NF4 Online Quantization

The [Z-Image-Turbo NF4 workflow](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/featured_z_image_turbo.json) demonstrates how to load the original model weights and apply NF4 quantization to the DiT and text encoder.

To reproduce the configuration, install the bitsandbytes dependency as described in [Installing Optional Dependencies](#installing-optional-dependencies), add a Quantization Config node, and set:

| Parameter | Value |
| --- | --- |
| `method` | `bitsandbytes_nf4` |
| `mode` | `dynamic` |
| `target_modules` | Empty |
| `exclude_modules` | Empty |
| `load_prequantized` | `False` |

Connect the `quant_config` output to the ModelConfig nodes for the DiT and text encoder, keeping the original model file patterns and VRAM management settings of the example workflow. DiffSynth-Studio quantizes eligible linear layers during model loading.

#### Loading Pre-quantized Weights

If a model is already quantized, we recommend using the corresponding official workflow rather than quantizing the original model again. For an explicitly configured pre-quantized checkpoint, the quantization method and selected modules must match its format, and `load_prequantized` must be enabled at the appropriate configuration level.

Pre-quantized weight packages with an accompanying model configuration JSON can also be loaded using the `register_sidecar` option of ModelConfig. See the [ModelConfig](#modelconfig) node for details.

### Mixed Quantize Config

The **Mixed Quantize Config** node combines the configurations of up to four Quantization Config nodes into one `MixedQuantizeConfig`. Connect their `quant_config` outputs to the `quant_config_1` through `quant_config_4` inputs, then connect the mixed node's `quant_config` output to the model's ModelConfig node.

For example, when a model has quantization-sensitive modulation layers, use NF4 for the remaining eligible linear layers and INT8 for the modulation layers. Specify the actual module names in `target_modules` and `exclude_modules` so that the linear layers selected by the configurations do not overlap. All component configurations must use the same `mode`. To load mixed pre-quantized weights, enable `load_prequantized` on the Mixed Quantize Config node itself rather than on the individual configurations.

For detailed methods, compatible GPUs, backend installation, and quantization limitations, see [Model Quantization](./Quantization.md).

### ModelConfig

The **ModelConfig** node constructs a `ModelConfig` object and resolves the corresponding model files. Its `model_config` output can be connected to Merge ModelConfigs, a resource configuration input of Loader (such as `tokenizer_config`), or the `lora_config` input of LoRA Load. This differs from native ComfyUI model loaders, which select model files from predefined directories organized by category.

| Parameter | Description |
| --- | --- |
| `model_id` | Model repository ID on ModelScope or Hugging Face, such as `Qwen/Qwen-Image`. |
| `origin_file_pattern` | The file or file pattern inside the repository. For example, `transformer/*.safetensors` selects matching files, while `tokenizer/` selects the tokenizer directory. |
| `download_source` | Model download platform: `modelscope` (default) or `huggingface`. |
| `path` | Explicit path to an existing model file or the expected model resource directory on the machine running ComfyUI. Leave it empty for remote loading. |
| `vram_config` | Optional input from the VRAM Config node. |
| `quant_config` | Optional input from Quantization Config or Mixed Quantize Config. |
| `register_sidecar` | Enable registration of the accompanying model configuration JSON for supported packaged checkpoints, such as certain EntroPack packages. Use the setting in the official workflow. |

#### Downloading Models Automatically

For remote loading, fill in `model_id` and `origin_file_pattern`, select a `download_source`, and leave `path` empty. Model files are downloaded by DiffSynth-Studio as the workflow executes. The file pattern is important: different components of a pipeline usually require different files, even when they come from the same repository.

By default, model files are downloaded to `./models/<model_id>` relative to the working directory of the ComfyUI process. To share model files with other DiffSynth-Studio scripts, set the `DIFFSYNTH_MODEL_BASE_PATH` environment variable to an absolute path before starting ComfyUI.

To use ModelScope International, set `MODELSCOPE_ENDPOINT=https://modelscope.ai` in the launch environment as needed. To download from Hugging Face, change `download_source` in the relevant ModelConfig nodes and verify that the model IDs and file patterns are correct for that platform. The explicit `download_source` value in the node takes precedence over the `DIFFSYNTH_DOWNLOAD_SOURCE` environment variable.

#### Loading Local Model Files

If you have already downloaded a single weight file or a tokenizer/processor directory, enter its actual path in the `path` field. For example:

```text
path: /data/diffsynth_models/Qwen/Qwen-Image/vae/diffusion_pytorch_model.safetensors
```

When `path` is non-empty, `ModelConfig` uses the specified resource directly instead of downloading the corresponding model weights. For workflows with `register_sidecar` enabled, the node still resolves the configuration JSON separately using `model_id` and `origin_file_pattern`. Therefore, even when specifying a local weight path, retain the correct model repository ID and the file pattern pointing to a specific `.safetensors` file. The path refers to the machine running the ComfyUI server, not the machine running the browser. Use absolute paths to avoid issues caused by different working directories.

For sharded weights, prefer keeping the original repository directory structure under `DIFFSYNTH_MODEL_BASE_PATH` and using `model_id` with a matching `origin_file_pattern`. The current ModelConfig node's `path` field is a string; unlike the Python API, it does not provide a list-of-paths editor. Do not paste a Python list or a wildcard into this field and assume it will be expanded.

If all required files are already present in the expected directory structure, set `DIFFSYNTH_SKIP_DOWNLOAD=True` before starting ComfyUI to skip DiffSynth-Studio's remote download step. Make sure that the required files, including tokenizers, processors, and any configuration sidecars, are present locally. An explicit local path also avoids the corresponding weight download. The environment variable does not disable all possible network access by third-party libraries.

For more information, see [Environment Variables](./Environment_Variables.md) and [Model Inference](./Model_Inference.md).

#### Loading Pre-quantized Models with Sidecar Configurations

DiffSynth-Studio provides pre-quantized weight packages with accompanying model configuration JSON files. For example, the [Qwen-Image-2.1 EntroPack workflow](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/general_qwen_image_2_1_entropack.json) uses the following model files:

| Component | `model_id` | `origin_file_pattern` |
| --- | --- | --- |
| DiT | `DiffSynth-Studio/EntroPackPreQuants` | `models/Qwen-Image-2.1/dit_4bpp.safetensors` |
| Text Encoder | `DiffSynth-Studio/EntroPackPreQuants` | `models/Qwen-Image-2.1/text_encoder_4bpp.safetensors` |
| VAE | `Qwen/Qwen-Image-2.1` | `vae/diffusion_pytorch_model*.safetensors` |
| Processor | `Qwen/Qwen-Image-2.1` | `processor/` |

In this workflow, `register_sidecar` is enabled on the ModelConfig nodes for the DiT and text encoder. Each node reads the `.json` file with the same base name as the `.safetensors` weight package and registers the model configuration with DiffSynth-Studio. The VAE and processor retain their original configurations. This workflow loads pre-quantized weights through ModelConfig without requiring a separate Quantization Config node. Keep the sidecar registration settings and install an EntroPack backend compatible with your environment.

### Merge ModelConfigs

The **Merge ModelConfigs** node combines individual `ModelConfig` objects into the `model_configs` list required by Loader. It is intended for pipelines consisting of multiple model components.

| Input or output | Description |
| --- | --- |
| `model_config_1` | Configuration of the first model component (required). |
| `model_config_2` through `model_config_8` | Configurations of additional model components. Connect as needed. |
| `model_configs` (output) | Merged list of model configurations. Connect it to the `model_configs` input of the corresponding Loader. |

For example, the DiT, text encoder, and VAE of Qwen-Image are configured using three separate ModelConfig nodes and combined through Merge ModelConfigs. Resource configurations with dedicated Loader inputs, such as the tokenizer and processor, should be connected directly to their corresponding inputs rather than included in this list.

### VRAM Limit

The **VRAM Limit** node calculates a memory budget for the Loader. Connect its `vram_limit` output to the Loader's `vram_limit` input and set:

* `device`: `cuda` for a CUDA GPU.
* `buffer_size`: Reserved memory in GiB, default `0.5`.

The node reads the total GPU memory and subtracts `buffer_size` (clamped to a non-negative result). For example, for a GPU with 16 GiB of total VRAM and `buffer_size=0.5`, the resulting budget is 15.5 GiB. It does not subtract the memory currently used by other processes. If CUDA is unavailable or the memory query fails, the current implementation returns an unlimited value.

This budget is used by DiffSynth-Studio's dynamic model parameter scheduling mechanism and is not a hard limit on total process VRAM usage. Intermediate activations, temporary tensors, other processes, and necessary model computations may cause memory usage to exceed this value. If this input is left disconnected, `None` is passed to the Loader and no VRAM limit is set automatically. Increasing the reserved memory reduces the budget but may increase parameter transfer overhead and slow down inference.

Start with the configuration of an official workflow. If VRAM is insufficient, reduce resolution or video length, choose a compatible lower-memory workflow, enable model quantization, or increase the reserved buffer as appropriate. If VRAM is sufficient, a simpler configuration with less offloading may be faster.

### Loader

The **Loader** node corresponds to the `from_pretrained(...)` method of each model pipeline in DiffSynth-Studio. It loads the model weights and required resources and constructs a pipeline object ready for inference. Each model architecture has its own Loader.

| Parameter or input | Description |
| --- | --- |
| `model_configs` | List of model component configurations. Connect the output of Merge ModelConfigs. |
| `torch_dtype` | Default computation dtype of the pipeline: `bfloat16`, `float16`, or `float32`. |
| `device` | Default device of the pipeline: `cuda` or `cpu`. Device compatibility varies by model. |
| `vram_limit` | Optional VRAM budget. Connect the output of the VRAM Limit node. |
| `tokenizer_config`, `processor_config`, etc. | Model-specific resource configurations. Available inputs depend on the pipeline's `from_pretrained` method signature. |

Loader outputs `pipe`, which can be connected directly to the corresponding model's Inference node or passed through LoRA Clear or LoRA Load before inference. Use the Inference node corresponding to the Loader rather than connecting `pipe` directly to native ComfyUI sampling nodes.

### LoRA Clear

The **LoRA Clear** node corresponds to `pipe.clear_lora()` and clears hot-loaded LoRA weights from the pipeline. It accepts the `pipe` output of Loader or another LoRA node and returns `pipe` after clearing, which can be connected to LoRA Load or Inference.

### LoRA Load

The **LoRA Load** node corresponds to `pipe.load_lora(...)` and loads LoRA weights into a specified model module within the pipeline. Unlike native ComfyUI LoRA loaders, it accepts a pipeline object rather than `MODEL` and `CLIP` objects.

| Parameter or input | Description |
| --- | --- |
| `pipe` | Pipeline to which LoRA weights will be applied. Connect the output of Loader, LoRA Clear, or a preceding LoRA Load node. |
| `lora_config` | Output of the ModelConfig node for the LoRA weights, which can refer to a remote model repository or a local weight file. |
| `module` | Target module name in the pipeline. The default is `dit`. |
| `alpha` | LoRA strength. The default is `1.0`. |

Add a ModelConfig node for the LoRA weights, connect it to the `lora_config` input of LoRA Load, and set `module` and `alpha`. The target module and LoRA weights must be compatible with the base model architecture. The `pipe` output of LoRA Load can be connected to the corresponding Inference node. When using a compatible LoRA distilled for accelerated inference, also follow its recommended inference steps, guidance scale, and other settings.

#### Loading Multiple LoRAs

Multiple LoRAs can be loaded by connecting LoRA Load nodes in sequence. When using hot-loaded LoRAs, place [LoRA Clear](#lora-clear) before these LoRA Load nodes so that previously hot-loaded weights are cleared when LoRA Clear executes, before applying the desired combination of LoRAs:

```mermaid
flowchart LR
    L["Loader"] --> C["LoRA Clear"]
    C --> A["LoRA Load A"]
    A --> B["LoRA Load B"]
    B --> I["Inference"]

    CA["LoRA ModelConfig A"] -->|lora_config| A
    CB["LoRA ModelConfig B"] -->|lora_config| B
```

For more information, see [Loading LoRA in Model Inference](./Model_Inference.md#loading-lora).

### Inference

The **Inference** node corresponds to the `__call__(...)` method of a DiffSynth-Studio pipeline. It accepts prompts, conditioning inputs, and inference parameters to run the corresponding model. Connect the `pipe` output of Loader or the last LoRA node to the corresponding model's Inference node.

Inference node parameters are generated from the pipeline's method signature. Supported inputs and parameters vary by model. Common parameters and inputs include:

| Parameter or input | Description |
| --- | --- |
| `pipe` | Pipeline used for inference. |
| `prompt`, `negative_prompt` | Positive and negative prompts, where supported by the model. |
| `seed` | Random seed. |
| `num_inference_steps` | Number of inference steps. |
| `height`, `width` | Resolution of the generated output. |
| `cfg_scale` | Guidance scale, where supported by the model. |
| `input_image`, `edit_image`, etc. | Model-specific conditioning inputs. Connect the appropriate input nodes according to the workflow. |

Video and audio models may also expose parameters for the number of frames, audio duration, lyrics, or other task-specific settings. For details, refer to the official workflow for the corresponding model and its [Model Details](../README.md#section-2-model-details) documentation.

#### Inference Outputs

DiffSynth-ComfyUI converts pipeline outputs to ComfyUI-compatible data types. Connect the appropriate preview or save nodes for the model you are using.

| Pipeline output | ComfyUI data type | Example output connection |
| --- | --- | --- |
| Image | `IMAGE` | `Save Image` or `Preview Image` |
| Video | `IMAGE` | `Create Video` or a compatible frame-to-video node, followed by `Save Video` |
| Audio | `AUDIO` | `Save Audio` |
| Audio-video | `IMAGE` and `AUDIO` | Connect frames and audio to `Create Video`, then to `Save Video` |

For video and audio-video workflows, set the frame rate of Create Video to match the model's output frame rate. We recommend keeping the frame rate specified in the official workflow.

## Updating DiffSynth-ComfyUI

DiffSynth-ComfyUI is continuously updated alongside DiffSynth-Studio to support new models and features. Choose the appropriate update method based on how the node pack was installed.

### Updating through ComfyUI-Manager

If you installed the node pack through ComfyUI-Manager, follow these steps to update it:

1. Open **Manage Extensions** or **Manager** and search for **DiffSynth-ComfyUI**.
2. Click **Update** and select the desired version.
3. Once the node pack and its dependencies have been updated, restart ComfyUI.

### Manual Update

If you installed the node pack using Git, stop ComfyUI and run the following commands from its root directory:

```shell
git -C custom_nodes/DiffSynth-ComfyUI pull --ff-only
python -m pip install -r custom_nodes/DiffSynth-ComfyUI/requirements.txt
```

For Windows Portable, run the following commands from the portable root directory:

```powershell
git -C ComfyUI/custom_nodes/DiffSynth-ComfyUI pull --ff-only
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\DiffSynth-ComfyUI\requirements.txt
```

Restart ComfyUI after the update is complete.

### Updating the DiffSynth-Studio dependency

DiffSynth-ComfyUI depends on the `diffsynth` Python package. If the installed version already satisfies the minimum version requirement of the node pack, updating the node pack may not upgrade `diffsynth`.

To use a newer version of DiffSynth-Studio, run the following command in the Python environment used by ComfyUI:

```shell
python -m pip install --upgrade diffsynth
```

If the required feature has not yet been released to PyPI, you can also install a compatible version of DiffSynth-Studio from source on GitHub:

```shell
python -m pip install "git+https://github.com/modelscope/DiffSynth-Studio.git"
```

Make sure that the versions of DiffSynth-Studio and DiffSynth-ComfyUI are compatible, and restart ComfyUI after updating.

## Troubleshooting

| Problem | Possible cause and solution |
| --- | --- |
| Manager is not visible | Desktop includes Manager by default. For other installations, see the [official Manager installation guide](https://docs.comfy.org/manager/install). Alternatively, install DiffSynth-ComfyUI manually. |
| DiffSynth nodes are missing after importing a workflow | Install or update DiffSynth-ComfyUI and restart ComfyUI. Check the terminal for import failures. The Manager can help identify missing packs, but automatic identification is not guaranteed for every custom node or workflow. |
| Only some DiffSynth Loader/Inference nodes are missing | The plugin generates nodes at startup and may skip a pipeline that cannot be imported. Check for `[DiffSynth-ComfyUI] Skipping ...` messages and resolve the missing dependency or incompatible DiffSynth-Studio version. |
| `ModuleNotFoundError` or a quantization backend error | Install the missing dependency in the same Python environment as ComfyUI. Check the interpreter path, Python version, PyTorch build, and backend compatibility before changing packages. |
| Model download or loading fails | Check the server's network access, `model_id`, `origin_file_pattern`, `download_source`, and the actual local path. Verify that all shards and any required sidecar JSON files are present. |
| CUDA out of memory | Start with a compatible low-VRAM or quantized workflow, reduce resolution or video length, and adjust the VRAM Config and VRAM Limit settings. Close other GPU workloads when necessary. The VRAM budget does not guarantee that total allocations remain below it. |
| System memory is insufficient or inference is slow | CPU/Disk Offload reduces GPU memory use at the cost of transfers. Check system RAM and disk throughput. Use less offloading if sufficient VRAM is available. |
| Workflow inputs or node parameters do not match | Check the workflow's intended plugin and DiffSynth-Studio versions. Update to compatible versions and reopen the JSON, or start from a workflow bundled with your installed plugin. |
