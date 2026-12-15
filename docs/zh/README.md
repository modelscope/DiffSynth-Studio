# DiffSynth-Studio 文档

欢迎来到 Diffusion 模型的魔法世界！`DiffSynth-Studio` 是由[魔搭社区](https://www.modelscope.cn/)团队开发和维护的开源 Diffusion 模型引擎。我们期望构建一个通用的 Diffusion 模型框架，以框架建设孵化技术创新，凝聚开源社区的力量，探索生成式模型技术的边界！

<details>

<summary>文档阅读导引</summary>

```mermaid
graph LR;
    我想要使用模型进行推理和训练-->sec1[Section 1: 上手使用];
    我想要使用模型进行推理和训练-->sec2[Section 2: 模型详解];
    我想要使用模型进行推理和训练-->sec3[Section 3: 训练框架];
    我想要基于此框架进行二次开发-->sec3[Section 3: 训练框架];
    我想要使用模型进行推理和训练-->sec4[Section 4: 模型量化];
    我想要基于此框架进行二次开发-->sec5[Section 5: 模型接入];
    我想要基于此框架进行二次开发-->sec6[Section 6: API 参考];
    我想要基于本项目探索新的技术-->sec5[Section 5: 模型接入];
    我想要基于本项目探索新的技术-->sec6[Section 6: API 参考];
    我想要基于本项目探索新的技术-->sec7[Section 7: Diffusion Templates]
    我想要基于本项目探索新的技术-->sec8[Section 8: 学术导引];
    我遇到了问题-->sec9[Section 9: 常见问题];
```

</details>

## Section 1: 上手使用

本节介绍 `DiffSynth-Studio` 的基本使用方式，包括如何启用显存管理从而在极低显存的 GPU 上进行推理，以及如何训练任意基础模型、LoRA、ControlNet 等模型。

* [安装依赖](./Pipeline_Usage/Setup.md)
* [模型推理](./Pipeline_Usage/Model_Inference.md)
* [ComfyUI](./Pipeline_Usage/ComfyUI.md)
* [加速推理](./Pipeline_Usage/Accelerated_Inference.md)
* [显存管理](./Pipeline_Usage/VRAM_management.md)
* [模型量化](./Pipeline_Usage/Quantization.md)
* [上下文压缩](./Pipeline_Usage/KV_Cache_Compression.md)
* [模型训练](./Pipeline_Usage/Model_Training.md)
* [环境变量](./Pipeline_Usage/Environment_Variables.md)
* [GPU/NPU 支持](./Pipeline_Usage/GPU_support.md)
* [推理 WebUI](./Pipeline_Usage/Inference_WebUI.md)

## Section 2: 模型详解

本节介绍 `DiffSynth-Studio` 所支持的 Diffusion 模型，部分模型 Pipeline 具备可控生成、并行加速等特色功能。

* [FLUX.1](./Model_Details/FLUX.md)
* [Wan](./Model_Details/Wan.md)
* [Qwen-Image](./Model_Details/Qwen-Image.md)
* [Qwen-Video-Edit](./Model_Details/Qwen-Video-Edit.md)
* [FLUX.2](./Model_Details/FLUX2.md)
* [Z-Image](./Model_Details/Z-Image.md)
* [Anima](./Model_Details/Anima.md)
* [LTX-2](./Model_Details/LTX-2.md)
* [ERNIE-Image](./Model_Details/ERNIE-Image.md)
* [JoyAI-Image](./Model_Details/JoyAI-Image.md)
* [ACE-Step](./Model_Details/ACE-Step.md)
* [HiDream-O1-Image](./Model_Details/HiDream-O1-Image.md)
* [Stable Diffusion](./Model_Details/Stable-Diffusion.md)
* [Stable Diffusion XL](./Model_Details/Stable-Diffusion-XL.md)
* [图像质量评估指标](./Model_Details/Image-Quality-Metrics.md)
* [Ideogram 4](./Model_Details/Ideogram-4.md)
* [Krea-2](./Model_Details/Krea-2.md)
* [Boogu-Image](./Model_Details/Boogu-Image.md)
* [LingBot-Video](./Model_Details/LingBot-Video.md)
* [MiniMax-H3](./Model_Details/MiniMax-H3.md)
* [MiniMax-H3-Image](./Model_Details/MiniMax-H3-Image.md)
* [DiffSynth-Music](./Model_Details/DiffSynth-Music.md)
* [MiniMax-Music3](./Model_Details/MiniMax-Music3.md)
* [YuE2](./Model_Details/YuE2.md)
* [ACE-Music](./Model_Details/ACE-Music.md)
* [SenseNova-U1](./Model_Details/SenseNova-U1.md)
* [Qwen-Image-2.1](./Model_Details/Qwen-Image-2.1.md)
* [FLUX.3](./Model_Details/FLUX.3.md)
* [MOSS-Image](./Model_Details/MOSS-Image.md)
* [Fibo 2.0](./Model_Details/Fibo.md)
* [MAGI-2-preview](./Model_Details/MAGI-2-preview.md)
* [Ming-Image](./Model_Details/Ming-Image.md)
* [HiUni](./Model_Details/HiUni.md)
* [Vidu-S3](./Model_Details/Vidu-S3.md)

## Section 3: 训练框架

本节介绍 `DiffSynth-Studio` 中训练框架的设计思路，帮助开发者理解 Diffusion 模型训练算法的原理。

* [Diffusion 模型基本原理](./Training/Understanding_Diffusion_models.md)
* [标准监督训练](./Training/Supervised_Fine_Tuning.md)
* [在训练中启用 FP8 精度](./Training/FP8_Precision.md)
* [蒸馏加速训练](./Training/Distillation.md)
* [端到端的蒸馏加速训练](./Training/Direct_Distill.md)
* [两阶段拆分训练](./Training/Split_Training.md)
* [差分 LoRA 训练](./Training/Differential_LoRA.md)
* [启用 DeepSpeed](./Training/DeepSpeed.md)
* [Offload Training](./Training/Offload_Training.md)

## Section 4: 模型量化

本节介绍如何选择量化后端，以及如何在推理和 LoRA 训练中使用量化模型。

* [量化概览](./Quantization/overview.md)
* [EntroPack](./Quantization/entropack.md)
* [bitsandbytes](./Quantization/bitsandbytes.md)
* [torchao](./Quantization/torchao.md)
* [comfy-kitchen](./Quantization/comfy_kitchen.md)
* [DeepGEMM](./Quantization/deep_gemm.md)

## Section 5: 模型接入

本节介绍如何将模型接入 `DiffSynth-Studio` 从而使用框架基础功能，帮助开发者为本项目提供新模型的支持，或进行私有化模型的推理和训练。

* [接入模型结构](./Developer_Guide/Integrating_Your_Model.md)
* [接入 Pipeline](./Developer_Guide/Building_a_Pipeline.md)
* [接入细粒度显存管理](./Developer_Guide/Enabling_VRAM_management.md)
* [接入模型训练](./Developer_Guide/Training_Diffusion_Models.md)
* [接入量化后端](./Developer_Guide/Integrating_Quantization_Backend.md)

> 我们开源了 [**DiffSynth-Studio Model Integration Skills**](https://www.modelscope.cn/collections/DiffSynth-Studio/DiffSynth-Studio-Model-Integration-Skills)。这是一套可组合的 Agent Skill 合集，将外部扩散模型（图像 / 视频 / 音频）接入 DiffSynth-Studio 的全流程自动化。它沉淀并定义了 DiffSynth-Studio 的模型接入规范，将代码库分析、模型代码接入、Pipeline 设计、低显存管理与训练支持等最佳实践固化为可复用的标准流程。遵循这套规范，能显著降低接入门槛、减少反复调试，大幅提升新模型的接入效率。建议从 [diffsynth-integrator](https://www.modelscope.cn/skills/DiffSynth-Studio/diffsynth-integrator) 的[使用示例](https://www.modelscope.cn/skills/DiffSynth-Studio/diffsynth-integrator/file/view/master/example.md?status=1)开始，快速上手、加速模型接入。


## Section 6: API 参考

本节介绍 `DiffSynth-Studio` 中的独立核心模块 `diffsynth.core`，介绍内部的功能是如何设计和运作的，开发者如有需要，可将其中的功能模块用于其他代码库的开发中。

* [`diffsynth.core.attention`](./API_Reference/core/attention.md): 注意力机制实现
* [`diffsynth.core.data`](./API_Reference/core/data.md): 数据处理算子与通用数据集
* [`diffsynth.core.gradient`](./API_Reference/core/gradient.md): 梯度检查点
* [`diffsynth.core.loader`](./API_Reference/core/loader.md): 模型下载与加载
* [`diffsynth.core.quant`](./API_Reference/core/quant.md): 模型量化
* [`diffsynth.core.vram`](./API_Reference/core/vram.md): 显存管理

## Section 7: Diffusion Templates

本节介绍 Diffusion 模型可控生成插件框架 Diffusion Templates，讲解 Diffusion Templates 框架的运行机制，展示如何使用 Template 模型进行推理和训练。

* [Diffusion Templates 简介](./Diffusion_Templates/Introducing_Diffusion_Templates.md)
* [Diffusion Templates 架构详解](./Diffusion_Templates/Understanding_Diffusion_Templates.md)
* [Template 模型推理](./Diffusion_Templates/Template_Model_Inference.md)
* [Template 模型训练](./Diffusion_Templates/Template_Model_Training.md)

## Section 8: 学术导引

本节介绍如何利用 `DiffSynth-Studio` 训练新的模型，帮助科研工作者探索新的模型技术。

* [从零开始训练模型](./Research_Tutorial/train_from_scratch.md)
* [推理改进优化技术](./Research_Tutorial/inference_time_scaling.md)
* [设计可控生成模型](./Research_Tutorial/controllable_models.md)
* 创建新的训练范式【coming soon】

## Section 9: 常见问题

本节总结了开发者常见的问题，如果你在使用和开发中遇到了问题，请参考本节内容，如果仍无法解决，请到 GitHub 上给我们提 issue。

* [常见问题](./QA.md)
