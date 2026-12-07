# ComfyUI

[DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI) 是基于 `DiffSynth-Studio` 构建的官方 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 自定义节点包，将模型加载、显存管理、模型量化、LoRA 加载及模型推理等能力集成至 ComfyUI，支持通过可视化工作流进行图像和视频生成与编辑、音频生成以及音视频联合生成。

与 ComfyUI 原生的模型加载及采样工作流不同，DiffSynth-ComfyUI 通过 DiffSynth-Studio 的 Pipeline 执行模型推理。每种已支持的模型架构均有对应的 Loader 和 Inference 节点，模型的推理逻辑与[模型推理](./Model_Inference.md)文档中介绍的 Python 接口一致。模型文件可根据工作流中的配置从魔搭社区或 Hugging Face 下载。

* [DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI)：自定义节点、安装指南及插件更新。
* [官方工作流](https://github.com/modelscope/DiffSynth-Studio/tree/main/ComfyUI)：各模型的示例工作流。

[![DiffSynth-ComfyUI](https://github.com/user-attachments/assets/be990357-5b44-4f3b-b646-a80f2f7567d5)](https://github.com/modelscope/DiffSynth-ComfyUI)

## 安装

### 安装 ComfyUI

若尚未安装 [ComfyUI](https://github.com/Comfy-Org/ComfyUI)，请参考其[官方安装指南](https://github.com/Comfy-Org/ComfyUI#installing)。希望使用图形化安装界面的用户可选择 Comfy Desktop，也可根据需要使用 Windows 便携版或手动安装方式。若已能够正常运行 ComfyUI，可跳过此步骤。

### 安装 DiffSynth-ComfyUI

[DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI) 支持通过 ComfyUI-Manager 安装，也支持通过 Git 手动安装。两种方式均需要在运行 ComfyUI 的 Python 环境中安装 `diffsynth` Python 包。该包作为节点包的依赖安装，正常使用时无需单独克隆 DiffSynth-Studio 仓库或启动独立服务。

#### 方式一：通过 ComfyUI-Manager 安装（推荐）

Comfy Desktop 默认集成 ComfyUI-Manager。若使用手动安装或便携版的 ComfyUI，且尚未启用 Manager，请参考 [ComfyUI-Manager 官方安装指南](https://docs.comfy.org/manager/install)。若 Manager 已可正常使用，无需重复安装。

1. 打开 ComfyUI，点击侧边栏中的 **Manage Extensions**。若使用旧版 Manager 界面，点击 **Manager**，进入 **Install Custom Nodes**（或 **Custom Nodes Manager**）。
2. 搜索 **DiffSynth-ComfyUI**。在新版界面中，选择搜索节点包（Node Pack），而非单个节点。该节点包的发布者为 `diffsynth`，Registry ID 为 `diffsynth-studio-comfyui`。
3. 选择对应的节点包，点击 **Install**，安装与所需工作流兼容的已发布版本。Manager 会安装自定义节点包并处理其声明的 Python 依赖，包括 `diffsynth`。
4. 安装后重启 ComfyUI 并刷新界面。若仍有待执行的依赖安装任务，请等待其在启动过程中完成。
5. 在节点菜单中找到 `DiffSynth`。确认 DiffSynth 的配置节点、Loader 和 Inference 节点可用后，即可参考[快速开始](#快速开始)运行工作流。

关于 Manager 界面的更多操作，请参考[新版界面使用指南](https://docs.comfy.org/manager/pack-management)或[旧版界面使用指南](https://docs.comfy.org/manager/legacy-ui)。

#### 方式二：手动安装

手动安装节点包无需使用 Manager，适合习惯使用 Git 或需要指定源码版本的用户。

首先停止 ComfyUI，找到其安装目录，并激活运行 ComfyUI 时使用的 Python 环境。在 ComfyUI 根目录下执行以下命令：

```shell
git clone https://github.com/modelscope/DiffSynth-ComfyUI.git custom_nodes/DiffSynth-ComfyUI
python -m pip install -r custom_nodes/DiffSynth-ComfyUI/requirements.txt
```

若使用 Windows 便携版，请在解压后的便携版根目录下打开 PowerShell，执行：

```powershell
git clone https://github.com/modelscope/DiffSynth-ComfyUI.git ComfyUI/custom_nodes/DiffSynth-ComfyUI
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\DiffSynth-ComfyUI\requirements.txt
```

安装完成后，使用原有的启动命令或脚本重新启动 ComfyUI，并在节点菜单中搜索 `DiffSynth`，确认节点已正常加载。

第一条命令用于下载自定义节点代码，第二条命令用于安装 [requirements.txt](https://github.com/modelscope/DiffSynth-ComfyUI/blob/main/requirements.txt) 中声明的 Python 依赖。仅执行 `git clone` 无法完成依赖安装。若已通过 Manager 安装插件，请勿重复安装第二份节点包。

### 安装可选依赖

基础安装可加载已满足依赖要求的模型节点。部分工作流还需要额外的量化后端或音频处理库。请根据所用工作流，在 ComfyUI 的同一 Python 环境中安装相应依赖。

| 功能 | 安装命令示例 |
| --- | --- |
| NF4 量化 | `python -m pip install bitsandbytes` |
| 可选量化后端 | `python -m pip install "diffsynth[quant]"` |
| 音频模型的额外依赖 | `python -m pip install "diffsynth[audio]"` |
| EntroPack（适用于受支持的 CUDA 12 环境） | `python -m pip install "entropack[cuda12]"` |
| EntroPack（适用于受支持的 CUDA 13 环境） | `python -m pip install "entropack[cuda13]"` |
| YuE2 模型 | `python -m pip install "diffsynth[yue2,audio]"` |

对于 Windows 便携版，在便携版根目录执行上述命令时，将 `python` 替换为 `.\python_embeded\python.exe`。若使用 `uv`，请通过 `--python` 指定同一解释器。EntroPack 应根据自身环境选择对应版本，无需同时安装两个 CUDA 版本。若通过源码安装了 DiffSynth-Studio，请使用同一源码版本安装其可选依赖。

完整的依赖说明和硬件兼容性要求请参考[安装依赖](./Setup.md)、[模型量化](./Quantization.md)及 [EntroPack 项目](https://github.com/modelscope/entropack)。部分模型还需要独立的额外依赖，请参考对应的模型详解文档。安装额外依赖后，请重新启动 ComfyUI。

## 快速开始

本节以 Qwen-Image 模型为例，介绍如何通过 ComfyUI 使用 DiffSynth-Studio 进行模型推理。[官方工作流](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/general_qwen_image.json) 已包含模型下载与加载、显存管理、模型推理及结果保存所需的配置。

### 加载工作流

可通过以下两种方式加载官方工作流：

* **JSON 文件：** 从[工作流索引](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/README_zh.md#工作流索引)选择所需工作流，在 GitHub 的 JSON 文件页面点击 **Download raw file**，下载后将 JSON 文件拖入 ComfyUI 画布。若已克隆 DiffSynth-Studio 仓库，也可直接使用其 `ComfyUI/` 目录中的 JSON 文件。
* **模板浏览器：** 通过 ComfyUI 前端侧边栏中的 **Templates** 打开模板浏览器，即可选择 DiffSynth-ComfyUI 提供的工作流。

工作流 JSON 保存节点、连接关系及参数配置，不包含模型权重和运行节点所需的 Python 依赖。若导入时提示节点缺失，请安装或更新 DiffSynth-ComfyUI 并重启 ComfyUI。若问题仍然存在，请参考文末的[常见问题](#常见问题)。

### 启动推理

Qwen-Image 工作流主要由以下几组节点构成：

| 节点分组 | 用途 |
| --- | --- |
| VRAM/Quantization Config | 配置模型存储、计算设备、精度及可选的模型量化方案。 |
| Model Config | 配置 Pipeline 所需的模型仓库及文件。 |
| Loader | 加载模型并构建 Qwen-Image Pipeline。 |
| Inference | 设置提示词及推理参数、生成图像并保存结果。 |

1. 在 **DiffSynth: Qwen Image Inference** 节点中输入提示词。
2. 根据需要调整 `seed`、`num_inference_steps`、`height`、`width` 等参数。若节点提供 `negative_prompt`、`cfg_scale` 等参数，也可根据需求进行配置。
3. 点击 **Run**。ComfyUI 执行相互连接的节点，DiffSynth-Studio 根据 ModelConfig 节点的配置解析并下载所需模型文件、加载模型并执行推理。首次运行通常需要下载及初始化模型，耗时可能较长，可在服务端终端查看下载和加载进度。
4. 生成的图片将传入 **Save Image** 节点，默认保存至 ComfyUI 的输出目录。

修改提示词或随机种子后，即可再次运行工作流。也可将工作流保存为 JSON 文件以保留当前配置。不同 Pipeline 支持的模型和推理参数有所区别，具体请参考文档中的[模型详解](../README.md#section-2-模型详解)。

对于图像编辑等条件生成任务，应选择相应任务的工作流。例如，图像编辑模型可能需要将 **Load Image** 节点的输出连接至 Inference 节点的 `edit_image` 或 `input_image` 输入端口。视频及音频工作流同样需要连接对应的输入和输出节点。不同模型不一定具有相同的输入参数、支持相同的任务或采用相同的采样配置。

## 构建工作流

DiffSynth-ComfyUI 的节点位于 `DiffSynth` 分类下。可以右键点击画布或使用 ComfyUI 的节点搜索功能添加节点。目前节点主要分为四类：

| 节点分类 | 节点 | 对应的 DiffSynth-Studio 接口 |
| --- | --- | --- |
| `DiffSynth/config` | VRAM Config、Quantization Config、Mixed Quantize Config、ModelConfig、Merge ModelConfigs、VRAM Limit | `vram_config`、`QuantizeConfig`、`MixedQuantizeConfig`、`ModelConfig`、`model_configs`、`vram_limit` |
| `DiffSynth/loader` | 各模型对应的 Loader | `Pipeline.from_pretrained(...)` |
| `DiffSynth/LoRA` | LoRA Clear、LoRA Load | `pipe.clear_lora()`、`pipe.load_lora(...)` |
| `DiffSynth/inference` | 各模型对应的 Inference | `pipe(...)` |

Loader 和 Inference 节点根据已注册的 DiffSynth-Studio Pipeline 及其 `from_pretrained`、`__call__` 方法签名生成。因此，不同模型架构及不同版本的节点参数有所区别，部分 Python 接口中的专用参数不会暴露至节点中。各节点的详细参数与连接方式请参考下文的[节点说明](#节点说明)。

### 示例：Qwen-Image 文生图

若希望手动构建工作流，首先添加四个 **DiffSynth: ModelConfig** 节点，分别填写以下模型 ID 和文件匹配规则：

| 模型组件 | `model_id` | `origin_file_pattern` |
| --- | --- | --- |
| DiT | `Qwen/Qwen-Image` | `transformer/diffusion_pytorch_model*.safetensors` |
| Text Encoder | `Qwen/Qwen-Image` | `text_encoder/model*.safetensors` |
| VAE | `Qwen/Qwen-Image` | `vae/diffusion_pytorch_model.safetensors` |
| Tokenizer | `Qwen/Qwen-Image` | `tokenizer/` |

节点之间的连接关系如下：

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

1. 将前三个 ModelConfig 节点连接至 **Merge ModelConfigs**，再将其输出连接至 Qwen Image Loader 的 `model_configs` 输入端口。Tokenizer 配置应单独连接至 `tokenizer_config`，而非合并至模型权重配置列表中。
2. 如需启用显存管理，将 **VRAM Config** 节点连接至上述三个模型权重 ModelConfig 节点的 `vram_config` 输入端口，并将 **VRAM Limit** 节点连接至 Loader 的 `vram_limit` 输入端口。初始配置请参考下文的 [VRAM Config](#vram-config) 和 [VRAM Limit](#vram-limit)。显存充足时，可省略这些节点。
3. 对于支持 BF16 计算的 GPU，将 Loader 节点的 `device` 设为 `cuda`、`torch_dtype` 设为 `bfloat16`。将 Loader 的 `pipe` 输出连接至 **DiffSynth: Qwen Image Inference** 节点。
4. 将 Inference 节点的 `image` 输出连接至 **Save Image** 节点，填写提示词和其他推理参数后，即可运行工作流。

部分 Pipeline 还需要 `processor_config`、额外编码器或 LoRA 相关配置等输入。使用其他模型时，建议从相应模型的官方工作流开始，而非直接照搬 Qwen-Image 的配置。例如，Qwen-Image-2.1 的工作流需要将 processor 配置连接至其 Loader。

## 节点说明

以下按照典型工作流的数据流介绍 DiffSynth-ComfyUI 的节点：首先配置模型组件的显存管理和量化策略，然后指定模型文件、合并配置并构建 Pipeline；如需使用 LoRA，可在 Loader 和 Inference 之间插入相应节点，最后执行推理并保存结果。显存配置、量化配置及 LoRA 节点均可按需使用，其中 VRAM Limit 直接连接 Loader，而非 ModelConfig。

### VRAM Config

显存管理是 DiffSynth-Studio 的特色功能之一。**VRAM Config** 节点用于控制模型参数在不同阶段的存储、传输和计算方式。将其 `vram_config` 输出连接至需要使用显存管理策略的各模型权重 ModelConfig 节点的 `vram_config` 输入端口。

该节点包含八个参数，对应 DiffSynth-Studio 显存管理机制中的四种状态：

| 状态 | 设备及精度参数 | 说明 |
| --- | --- | --- |
| Offload | `offload_device`、`offload_dtype` | 当前推理阶段暂时不使用模型时的存储方式。 |
| Onload | `onload_device`、`onload_dtype` | 模型即将被调用时的存储方式。 |
| Preparing | `preparing_device`、`preparing_dtype` | 模型层可提前准备进行计算时的中间存储方式。 |
| Computation | `computation_device`、`computation_dtype` | 模型实际计算时所使用的设备和精度。 |

Loader 节点中的 `torch_dtype` 和 `device` 用于设置 Pipeline 的默认计算精度和设备，VRAM Config 则针对模型组件配置不同状态下的存储和计算方式。以支持 BF16 计算的 CUDA GPU 为例，可使用以下几种配置。各表格单元采用 `device / dtype` 表示设备与精度。

| 显存管理策略 | Offload | Onload | Preparing | Computation |
| --- | --- | --- | --- | --- |
| CPU Offload | `cpu / bfloat16` | `cuda / bfloat16` | `cuda / bfloat16` | `cuda / bfloat16` |
| 动态显存管理 | `cpu / bfloat16` | `cpu / bfloat16` | `cuda / bfloat16` | `cuda / bfloat16` |
| 动态显存管理与 FP8 存储 | `cpu / float8_e4m3fn` | `cpu / float8_e4m3fn` | `cuda / float8_e4m3fn` | `cuda / bfloat16` |
| Disk Offload | `disk / disk` | `disk / disk` | `cuda / bfloat16` | `cuda / bfloat16` |

CPU Offload 将暂时不使用的模型组件卸载至内存。对于已提供相应显存管理模块映射的模型，动态显存管理还可仅将部分模型参数保留在显存中，其余模型层在需要时再加载。Disk Offload 则通过按需从磁盘加载参数进一步降低内存需求，建议使用高速 SSD，并确认模型兼容性。Disk Offload 仅支持兼容的 `.safetensors` 权重文件及权重转换方案；若要同时启用模型量化，应使用支持的预量化权重，而非在线量化。

VRAM Config 中的 FP8 存储精度与启用原生 FP8 计算后端有所区别。上表对应的方案以低精度存储参数，在计算时使用 BF16，可能产生一定的精度损失。完整原理及限制请参考[显存管理](./VRAM_management.md)。

### Quantization Config

**Quantization Config** 节点对应 DiffSynth-Studio 的 `QuantizeConfig`，用于通过 bitsandbytes、torchao、EntroPack 等量化后端，对模型中符合条件的线性层（`nn.Linear`）进行量化。将其 `quant_config` 输出连接至需要量化的 ModelConfig 节点的 `quant_config` 输入端口。多个模型组件既可共用同一量化配置，也可分别设置不同的量化方案。

| 参数 | 说明 |
| --- | --- |
| `method` | 已注册的量化方法。可选方法取决于插件版本。 |
| `mode` | `dynamic` 在推理中保留量化后的线性层；`dequant_once` 在量化或加载量化权重后一次性反量化，恢复为普通浮点线性层，保留量化误差，但不再具有相同的持续显存节省效果。 |
| `target_modules` | 指定需要量化的模块名称；留空时默认选择符合条件的线性层。 |
| `exclude_modules` | 指定不进行量化的模块名称。 |
| `load_prequantized` | 仅在加载采用对应量化格式保存的权重时设为 `True`。 |

`target_modules` 和 `exclude_modules` 支持使用逗号或换行分隔多个模块名称，底层框架根据完整模块名或以点号分隔的名称后缀进行匹配。模型架构、GPU 支持、后端安装情况及量化方式共同决定配置是否可用。例如，当前节点提供 `bitsandbytes_nf4`、`torchao_int8_w8a16`、`comfy_kitchen_int8_w8a8`、`entropack_lossy_quant_int8_raw` 等量化方法，但并未暴露 Python 量化注册表中的所有方法。

#### 示例：Z-Image-Turbo NF4 在线量化

[Z-Image-Turbo NF4 工作流](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/featured_z_image_turbo.json) 展示了如何加载原始模型权重，对 DiT 和 Text Encoder 启用 NF4 量化。

若希望复现该配置，请根据[安装可选依赖](#安装可选依赖)中的说明安装 bitsandbytes，添加 Quantization Config 节点并填写以下参数：

| 参数 | 取值 |
| --- | --- |
| `method` | `bitsandbytes_nf4` |
| `mode` | `dynamic` |
| `target_modules` | 留空 |
| `exclude_modules` | 留空 |
| `load_prequantized` | `False` |

将 `quant_config` 输出连接至 DiT 和 Text Encoder 对应的 ModelConfig 节点，并保留示例工作流中原有的模型文件匹配规则与显存管理配置。DiffSynth-Studio 将在模型加载过程中对符合条件的线性层 进行量化。

#### 加载预量化权重

若模型权重已完成量化，建议使用对应的官方工作流，而非再次对原始模型进行量化。对于通过显式量化配置加载的预量化权重，量化方法及目标模块需与该权重的格式保持一致，并在相应的量化配置层级启用 `load_prequantized`。

对于附带模型配置 JSON 的预量化权重包，还可通过 ModelConfig 的 `register_sidecar` 加载，详见 [ModelConfig](#modelconfig) 节点。

### Mixed Quantize Config

**Mixed Quantize Config** 节点将最多四个 Quantization Config 节点的配置合并为一个 `MixedQuantizeConfig`。将各量化节点的 `quant_config` 输出依次连接至 `quant_config_1` 至 `quant_config_4` 输入端口，再将混合量化节点的 `quant_config` 输出连接至模型的 ModelConfig 节点。

例如，对于调制层对量化较为敏感的模型，可以对其余支持量化的线性层 使用 NF4，对调制层使用 INT8。在 `target_modules` 和 `exclude_modules` 中填写该模型实际的模块名称，确保各量化配置所选中的线性层 互不重叠。各子配置应使用相同的 `mode`。若加载混合量化的预量化权重，应在 Mixed Quantize Config 节点本身启用 `load_prequantized`，而非在各子配置中启用。

关于各量化方法、兼容 GPU、量化后端安装及相关限制，请参考[模型量化](./Quantization.md)。

### ModelConfig

**ModelConfig** 节点构建 `ModelConfig` 对象并解析对应的模型文件。其 `model_config` 输出可连接至 Merge ModelConfigs、Loader 的资源配置端口（如 `tokenizer_config`）或 LoRA Load 的 `lora_config` 输入端口。这与 ComfyUI 原生模型加载节点从预定义的分类目录中选择模型文件的方式不同。

| 参数 | 说明 |
| --- | --- |
| `model_id` | ModelScope 或 Hugging Face 的模型仓库 ID，例如 `Qwen/Qwen-Image`。 |
| `origin_file_pattern` | 模型仓库中的文件名或文件匹配规则。例如 `transformer/*.safetensors` 用于匹配权重文件，`tokenizer/` 用于选择 tokenizer 目录。 |
| `download_source` | 模型下载平台，`modelscope`（默认）或 `huggingface`。 |
| `path` | 运行 ComfyUI 的机器上的模型文件或所需模型资源目录的显式路径。使用远程加载时留空。 |
| `vram_config` | 可连接 VRAM Config 节点提供的显存管理配置。 |
| `quant_config` | 可连接 Quantization Config 或 Mixed Quantize Config 节点提供的量化配置。 |
| `register_sidecar` | 对于支持附带模型配置 JSON 的权重包（例如部分 EntroPack 模型），启用相应配置的注册功能。建议沿用官方工作流的设置。 |

#### 自动下载模型

从远程仓库加载模型时，填写 `model_id` 和 `origin_file_pattern`，选择 `download_source`，将 `path` 留空。执行工作流时，DiffSynth-Studio 会自动下载所需文件。同一个模型仓库中的不同组件通常需要使用不同的文件，因此应准确填写文件匹配规则。

默认情况下，模型文件下载至相对于 ComfyUI 进程工作目录的 `./models/<model_id>` 路径。若希望与其他 DiffSynth-Studio 脚本共用模型文件，可以在启动 ComfyUI 前通过 `DIFFSYNTH_MODEL_BASE_PATH` 环境变量指定绝对路径作为模型下载根目录。

若希望使用魔搭国际站，可根据需要在启动环境中设置 `MODELSCOPE_ENDPOINT=https://modelscope.ai`。若需从 Hugging Face 下载，则修改相应 ModelConfig 节点的 `download_source`，并确认该平台上的模型 ID 与文件匹配规则正确。节点中显式设置的 `download_source` 优先于 `DIFFSYNTH_DOWNLOAD_SOURCE` 环境变量。

#### 加载本地模型文件

若已下载单个模型权重文件，或 tokenizer、processor 等资源目录，可直接在 `path` 字段中填写相应的实际路径，例如：

```text
path: /data/diffsynth_models/Qwen/Qwen-Image/vae/diffusion_pytorch_model.safetensors
```

当 `path` 非空时，`ModelConfig` 将直接使用该资源，而非下载对应模型权重。对于启用了 `register_sidecar` 的工作流，节点仍会根据 `model_id` 和 `origin_file_pattern` 单独解析配置 JSON，因此即使指定了本地权重路径，也应保留正确的模型仓库 ID 和指向具体 `.safetensors` 文件的匹配规则。这里的路径是 ComfyUI 服务端所在机器上的路径，而非浏览器所在机器上的路径。建议使用绝对路径，避免工作目录不同导致的问题。

对于由多个分片组成的模型权重，推荐在 `DIFFSYNTH_MODEL_BASE_PATH` 下保留原有模型仓库目录结构，并使用 `model_id` 和相应的 `origin_file_pattern` 匹配文件。当前 ModelConfig 节点的 `path` 字段为字符串，不像 Python 接口一样提供文件路径列表配置。因此，不应直接在该字段中填写 Python 列表或假设其会展开通配符。

若所有所需文件均已按照预期的目录结构下载至本地，可在启动 ComfyUI 前设置 `DIFFSYNTH_SKIP_DOWNLOAD=True`，跳过 DiffSynth-Studio 的远程下载步骤。应确认模型权重、tokenizer、processor 和所需的附带配置 JSON 等资源均已存在。本地显式路径也可避免对应的权重下载。该环境变量并不等同于禁止第三方库的一切网络请求。

更多信息请参考[环境变量](./Environment_Variables.md)和[模型推理](./Model_Inference.md)。

#### 加载附带配置的预量化模型

DiffSynth-Studio 提供附带模型配置 JSON 的预量化权重包。例如，[Qwen-Image-2.1 EntroPack 工作流](https://github.com/modelscope/DiffSynth-Studio/blob/main/ComfyUI/general_qwen_image_2_1_entropack.json) 使用以下模型文件：

| 模型组件 | `model_id` | `origin_file_pattern` |
| --- | --- | --- |
| DiT | `DiffSynth-Studio/EntroPackPreQuants` | `models/Qwen-Image-2.1/dit_4bpp.safetensors` |
| Text Encoder | `DiffSynth-Studio/EntroPackPreQuants` | `models/Qwen-Image-2.1/text_encoder_4bpp.safetensors` |
| VAE | `Qwen/Qwen-Image-2.1` | `vae/diffusion_pytorch_model*.safetensors` |
| Processor | `Qwen/Qwen-Image-2.1` | `processor/` |

该工作流中，DiT 和 Text Encoder 的 ModelConfig 节点启用了 `register_sidecar`。节点将读取与 `.safetensors` 权重包同名的 `.json` 文件，并将模型配置注册至 DiffSynth-Studio。VAE 与 Processor 则保留原有配置。该工作流通过 ModelConfig 加载预量化权重，无需额外连接 Quantization Config 节点。使用时应保留其附带模型配置的注册设置，并安装与当前环境兼容的 EntroPack 后端。

### Merge ModelConfigs

**Merge ModelConfigs** 节点将多个独立的 `ModelConfig` 对象合并为 Loader 所需的 `model_configs` 列表，适用于由多个模型组件组成的 Pipeline。

| 输入或输出 | 说明 |
| --- | --- |
| `model_config_1` | 第一个模型组件的配置，必需。 |
| `model_config_2` 至 `model_config_8` | 其他模型组件的配置，按需连接。 |
| `model_configs`（输出） | 合并后的模型配置列表，连接至对应 Loader 的 `model_configs` 输入端口。 |

例如，Qwen-Image 的 DiT、Text Encoder 和 VAE 分别由三个 ModelConfig 节点配置，再通过 Merge ModelConfigs 合并。Tokenizer、Processor 等具有独立 Loader 输入端口的资源配置应直接连接至对应端口，而非合并至该列表。

### VRAM Limit

**VRAM Limit** 节点用于计算传递给 Loader 的显存预算。将其 `vram_limit` 输出连接至 Loader 的 `vram_limit` 输入端口，并配置：

* `device`：使用 CUDA GPU 时设为 `cuda`。
* `buffer_size`：预留显存大小，单位为 GiB，默认值为 `0.5`。

该节点读取 GPU 的总显存，减去 `buffer_size` 后得到非负的显存预算。例如，总显存为 16 GiB 的 GPU，设置 `buffer_size=0.5` 后，显存预算为 15.5 GiB。该节点不会自动扣除其他进程当前占用的显存。当 CUDA 不可用或显存查询失败时，当前实现会返回无限制的值。

该预算用于 DiffSynth-Studio 的动态模型参数调度，并非进程总显存占用的硬性上限。中间激活、临时张量、其他进程及必要的模型计算等均可能使显存占用超过这一数值。若不连接该端口，传递给 Loader 的参数为 `None`，不会自动设置显存限制。增加预留显存可以降低预算，但可能增加模型参数的传输开销，降低推理速度。

建议首先使用官方工作流提供的配置。显存不足时，可降低分辨率或视频长度，选择兼容的低显存工作流，启用模型量化，或适当增加预留显存。显存充足时，可以减少 Offload 操作以提高推理速度。

### Loader

**Loader** 节点对应 DiffSynth-Studio 各模型 Pipeline 的 `from_pretrained(...)` 方法，用于加载模型权重及所需资源，并构建可用于推理的 Pipeline 对象，不同模型架构使用各自的 Loader。

| 参数或输入 | 说明 |
| --- | --- |
| `model_configs` | 模型组件的配置列表，连接 Merge ModelConfigs 的输出。 |
| `torch_dtype` | Pipeline 的默认计算精度，支持 `bfloat16`、`float16`、`float32`。 |
| `device` | Pipeline 的默认设备，可选 `cuda` 或 `cpu`，具体模型的设备兼容性有所区别。 |
| `vram_limit` | 可选显存预算，连接 VRAM Limit 节点的输出。 |
| `tokenizer_config`、`processor_config` 等 | 模型特定的资源配置，具体端口取决于 Pipeline 的 `from_pretrained` 方法签名。 |

Loader 的输出为 `pipe`，可直接连接对应模型的 Inference 节点，也可先连接 LoRA Clear 或 LoRA Load 节点，再进行推理。应选择与 Loader 对应的 Inference 节点，而不是将 `pipe` 直接连接至 ComfyUI 原生的模型采样节点。

### LoRA Clear

**LoRA Clear** 节点对应 `pipe.clear_lora()`，用于清除 Pipeline 中已热加载的 LoRA 权重。该节点接收 Loader 或其他 LoRA 节点输出的 `pipe`，并返回清除操作后的 `pipe`，可继续连接 LoRA Load 或 Inference 节点。

### LoRA Load

**LoRA Load** 节点对应 `pipe.load_lora(...)`，用于将 LoRA 权重加载至 Pipeline 中指定的模型模块。与 ComfyUI 原生 LoRA 加载节点不同，该节点接收的是 Pipeline 对象，而非 `MODEL` 和 `CLIP` 对象。

| 参数或输入 | 说明 |
| --- | --- |
| `pipe` | 待加载 LoRA 的 Pipeline，连接 Loader、LoRA Clear 或前一个 LoRA Load 节点的输出。 |
| `lora_config` | LoRA 权重的 ModelConfig 节点输出，支持远程模型仓库或本地权重文件。 |
| `module` | Pipeline 中的目标模块名称，默认为 `dit`。 |
| `alpha` | LoRA 强度，默认为 `1.0`。 |

添加一个 ModelConfig 节点配置 LoRA 权重，连接至 LoRA Load 的 `lora_config` 输入端口，并设置 `module` 和 `alpha`。目标模块及 LoRA 权重必须与基础模型架构兼容。LoRA Load 的 `pipe` 输出可连接对应的 Inference 节点。若使用兼容的蒸馏加速 LoRA，还需按照该 LoRA 的要求设置推理步数、引导系数等参数。

#### 加载多个 LoRA

可依次连接多个 LoRA Load 节点，从而加载多个 LoRA。对于采用热加载方式加载的 LoRA，可在这些 LoRA Load 节点之前连接 [LoRA Clear](#lora-clear)，在该节点执行时先清除原有的热加载权重，再加载所需的 LoRA 组合：

```mermaid
flowchart LR
    L["Loader"] --> C["LoRA Clear"]
    C --> A["LoRA Load A"]
    A --> B["LoRA Load B"]
    B --> I["Inference"]

    CA["LoRA ModelConfig A"] -->|lora_config| A
    CB["LoRA ModelConfig B"] -->|lora_config| B
```

更多信息请参考[模型推理中的 LoRA 加载](./Model_Inference.md#加载-lora)。

### Inference

**Inference** 节点对应 DiffSynth-Studio Pipeline 的 `__call__(...)` 方法，用于接收提示词、条件输入及推理参数，执行相应模型的推理。将 Loader 或最后一个 LoRA 节点的 `pipe` 输出连接至对应模型的 Inference 节点。

Inference 节点的参数根据 Pipeline 的方法签名生成，不同模型支持的输入和参数有所不同。以下为常见参数及输入：

| 参数或输入 | 说明 |
| --- | --- |
| `pipe` | 待执行推理的 Pipeline。 |
| `prompt`、`negative_prompt` | 正向及负向提示词（若模型支持）。 |
| `seed` | 随机种子。 |
| `num_inference_steps` | 推理步数。 |
| `height`、`width` | 生成结果的分辨率。 |
| `cfg_scale` | 引导系数（若模型支持）。 |
| `input_image`、`edit_image` 等 | 模型特定的条件输入；根据工作流连接相应的输入节点。 |

对于视频及音频模型，还可能提供帧数、音频时长、歌词或其他任务相关参数。具体设置应参考对应模型的官方工作流及[模型详解](../README.md#section-2-模型详解)。

#### 推理结果

DiffSynth-ComfyUI 将 Pipeline 的输出转换为 ComfyUI 支持的数据类型。请根据所使用的模型连接相应的结果预览或保存节点。

| Pipeline 输出 | ComfyUI 数据类型 | 输出节点连接示例 |
| --- | --- | --- |
| 图像 | `IMAGE` | `Save Image` 或 `Preview Image` |
| 视频 | `IMAGE` | `Create Video` 或兼容的视频合成节点，再连接至 `Save Video` |
| 音频 | `AUDIO` | `Save Audio` |
| 音视频 | `IMAGE` 和 `AUDIO` | 将视频帧和音频连接至 `Create Video`，再连接至 `Save Video` |

对于视频及音视频工作流，请根据模型输出的帧率设置 Create Video 节点，建议沿用官方工作流中的帧率配置。

## 更新 DiffSynth-ComfyUI

DiffSynth-ComfyUI 随 DiffSynth-Studio 持续更新，以支持新的模型及功能。请根据节点包的安装方式选择相应的更新方法。

### 通过 ComfyUI-Manager 更新

若通过 ComfyUI-Manager 安装了节点包，请按照以下步骤更新：

1. 打开 **Manage Extensions** 或 **Manager**，搜索 **DiffSynth-ComfyUI**。
2. 点击 **Update**，选择所需的版本。
3. 等待节点包及相关依赖更新完成，重启 ComfyUI。

### 手动更新

若通过 Git 安装了节点包，请停止 ComfyUI，在其根目录下执行：

```shell
git -C custom_nodes/DiffSynth-ComfyUI pull --ff-only
python -m pip install -r custom_nodes/DiffSynth-ComfyUI/requirements.txt
```

若使用 Windows 便携版，请在便携版根目录下执行：

```powershell
git -C ComfyUI/custom_nodes/DiffSynth-ComfyUI pull --ff-only
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\DiffSynth-ComfyUI\requirements.txt
```

更新完成后，重新启动 ComfyUI。

### 更新 DiffSynth-Studio 依赖

DiffSynth-ComfyUI 依赖 `diffsynth` Python 包。当已安装的版本满足节点包的最低版本要求时，更新节点包不一定会同时升级 `diffsynth`。

若需要使用较新版本的 DiffSynth-Studio，可在 ComfyUI 的 Python 环境中执行：

```shell
python -m pip install --upgrade diffsynth
```

若所需功能尚未发布至 PyPI，也可从 GitHub 安装兼容的 DiffSynth-Studio 源码版本：

```shell
python -m pip install "git+https://github.com/modelscope/DiffSynth-Studio.git"
```

请确保 DiffSynth-Studio 与 DiffSynth-ComfyUI 的版本相互兼容，并在更新完成后重新启动 ComfyUI。

## 常见问题

| 问题 | 可能原因及解决方法 |
| --- | --- |
| 界面中没有 Manager | Desktop 默认集成 Manager。其他安装方式请参考 [Manager 官方安装指南](https://docs.comfy.org/manager/install)，也可直接手动安装 DiffSynth-ComfyUI。 |
| 导入工作流后提示 DiffSynth 节点缺失 | 安装或更新 DiffSynth-ComfyUI，重启 ComfyUI，并查看终端是否存在节点导入失败的信息。Manager 可以辅助识别缺失的节点包，但并非所有自定义节点或工作流都能被自动识别。 |
| 仅部分 DiffSynth Loader 或 Inference 节点缺失 | 插件会在启动时根据 Pipeline 生成节点；若某 Pipeline 导入失败，对应节点可能被跳过。查看 `[DiffSynth-ComfyUI] Skipping ...` 日志，检查缺失依赖或 DiffSynth-Studio 的版本兼容性。 |
| `ModuleNotFoundError` 或量化后端报错 | 将缺失依赖安装至运行 ComfyUI 的 Python 环境。修改依赖前，检查解释器路径、Python 版本、PyTorch 版本及量化后端兼容性。 |
| 模型下载或加载失败 | 检查服务端的网络连接、`model_id`、`origin_file_pattern`、`download_source` 和实际本地路径，确认所需模型分片及附带的配置 JSON 均已存在。 |
| CUDA out of memory | 使用兼容的低显存或量化工作流，降低分辨率、视频长度，适当调整 VRAM Config 和 VRAM Limit，并在必要时关闭其他 GPU 任务。显存预算并不能保证实际总显存占用始终低于该数值。 |
| 系统内存不足或推理速度较慢 | CPU/Disk Offload 可减少 GPU 显存占用，但会引入参数传输开销。检查系统内存及磁盘吞吐；显存充足时可减少 Offload。 |
| 工作流输入端口或节点参数不匹配 | 检查工作流所需的插件版本与 DiffSynth-Studio 版本。更新至兼容版本后重新导入 JSON，或从当前插件版本随附的工作流开始。 |
