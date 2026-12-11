# 在 ComfyUI 中使用 DiffSynth

[English](./README.md)

[DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI) 是基于 DiffSynth-Studio 构建的官方 ComfyUI 自定义节点包，将模型推理、显存管理、模型量化和 LoRA 等能力集成至 ComfyUI。欢迎体验我们提供的图像生成与编辑、视频生成与编辑以及音频生成工作流。

<p align="center">
  <a href="https://github.com/modelscope/DiffSynth-ComfyUI"><img src="https://github.com/user-attachments/assets/be990357-5b44-4f3b-b646-a80f2f7567d5" alt="DiffSynth-ComfyUI" width="100%"></a>
</p>
<p align="center">
  <a href="https://github.com/modelscope/DiffSynth-ComfyUI"><b>GitHub</b></a> |
  <a href="../docs/zh/Pipeline_Usage/ComfyUI.md"><b>使用文档</b></a> |
  <a href="https://github.com/modelscope/DiffSynth-ComfyUI#node-reference"><b>节点说明</b></a>
</p>

## 快速开始

1. 通过以下任意一种方式安装 **DiffSynth-ComfyUI**：

   - **ComfyUI Manager（推荐）：** 打开 **Manage Extensions** 或 **Manager**，搜索 **DiffSynth-ComfyUI**，安装或更新该自定义节点包。
   - **手动安装：** 在 ComfyUI 根目录下，使用其对应的 Python 环境执行以下命令：

     ```shell
     git clone https://github.com/modelscope/DiffSynth-ComfyUI.git custom_nodes/DiffSynth-ComfyUI
     python -m pip install -r custom_nodes/DiffSynth-ComfyUI/requirements.txt
     ```

2. 重启 ComfyUI。
3. 从[工作流索引](#工作流索引)中选择所需的工作流，在 GitHub 文件页面点击 **Download raw file** 下载 JSON 文件，并将其拖入 ComfyUI 画布。也可以在 ComfyUI 的模板浏览器中选择 DiffSynth 工作流。
4. 设置提示词及其他推理参数，按需提供输入图像、视频或音频，然后点击 **Run**。

如果遇到节点缺失的问题，请更新 DiffSynth-ComfyUI 并重启 ComfyUI。有关详细安装步骤及节点使用方法，请参考 [ComfyUI 使用指南](../docs/zh/Pipeline_Usage/ComfyUI.md)。

## 工作流索引

请在下方选择所需的模型，查看对应的工作流。我们还提供采用 NF4、EntroPack 等量化方式的工作流，以降低显存需求。

### 图像生成与编辑

| 模型 | 工作流 |
| --- | --- |
| Anima | [Preview](./general_anima_preview.json) |
| Boogu-Image | [Base](./general_boogu_image_base.json) · [Turbo](./general_boogu_image_turbo.json) · [Edit](./general_boogu_image_edit.json) |
| ERNIE-Image | [标准版](./general_ernie_image.json) · [Turbo](./general_ernie_image_turbo.json) |
| Fibo 2.0 | [Dev](./general_fibo_2.json) |
| FLUX.1 | [Dev](./general_flux_flux1_dev.json) · [FLEX.2 Preview](./general_flux_flex2_preview.json) |
| FLUX.2 | [Dev](./general_flux2_dev.json) · [Klein 4B](./general_flux2_klein_4b.json) · [Klein 9B](./general_flux2_klein_9b.json) |
| FLUX.3 | [Klein](./general_flux3_klein.json) · [EntroPack](./general_flux3_entropack.json) |
| HiDream-O1-Image | [图像生成](./general_hidream_o1_image.json) |
| HiUni | [文生图](./general_hiuni.json) |
| Ideogram 4 | [FP8](./general_ideogram4_fp8.json) |
| Ideogram 4.6 | [Dev BF16](./general_ideogram4_6_dev.json) |
| JoyAI-Image | [图像编辑](./general_joyai_image_edit.json) |
| Krea 2 | [Raw](./general_krea2_raw.json) · [Turbo](./general_krea2_turbo.json) |
| Ming-Image-0.2-Design | [文生图](./general_ming_image_0_2_design.json) |
| MiniMax-H3-Image | [文生图](./general_minimax_h3_image.json) · [图像编辑](./general_minimax_h3_image_edit.json) · [EntroPack](./featured_minimax_h3_image_entropack.json) |
| MOSS-Image | [Base](./general_moss_image_base.json) · [SFT](./general_moss_image_sft.json) |
| Qwen-Image | [标准版](./general_qwen_image.json) · [2512](./general_qwen_image_2512.json) · [Edit](./general_qwen_image_edit.json) · [Edit-2511 Lightning](./featured_qwen_image_edit_2511_lightning.json) |
| Qwen-Image-2.1 | [标准版](./featured_qwen_image_2_1.json) · [EntroPack](./general_qwen_image_2_1_entropack.json) |
| SenseNova-U1.5 | [MoT](./general_sensenova_u1_5_mot.json) |
| Stable Diffusion | [v1.5](./general_stable_diffusion_v1_5.json) · [XL Base 1.0](./general_stable_diffusion_xl_base_1_0.json) |
| Z-Image | [标准版](./general_z_image.json) · [Turbo](./general_z_image_turbo.json) · [Turbo NF4](./featured_z_image_turbo.json) · [Turbo EntroPack](./general_z_image_turbo_entropack.json) |

### 视频生成与编辑

| 模型 | 工作流 |
| --- | --- |
| LingBot-Video | [文生视频](./general_lingbot_video_t2v.json) |
| LTX-2 | [双阶段生成](./general_ltx2_t2av_two_stage.json) · [2.3 双阶段生成](./general_ltx2_3_t2av_two_stage.json) |
| MAGI-2-Preview | [音视频生成](./general_magi2_preview.json) |
| MiniMax-H3 | [FL2VA](./general_minimax_h3_fl2va.json) · [FL2VA EntroPack](./general_minimax_h3_fl2va_entropack.json) · [Ref2VA](./general_minimax_h3_ref2va.json) · [Ref2VA EntroPack](./general_minimax_h3_ref2va_entropack.json) · [剪枝 NF4](./featured_minimax_h3_prund_nf4.json) |
| MOVA | [360P 图生音视频](./general_mova_360p_i2av.json) |
| Qwen-Video-Edit | [视频编辑](./general_qwen_video_edit.json) |
| Vidu-S3 Mini | [音频驱动人像](./general_vidu_s3_mini_avatar.json) · [音频驱动人像 EntroPack](./general_vidu_s3_mini_avatar_entropack.json) · [视频编辑](./general_vidu_s3_mini_editing.json) · [视频编辑 EntroPack](./general_vidu_s3_mini_editing_entropack.json) |
| Wan | [文生视频 1.3B](./general_wan_video_t2v_1_3b.json) · [文生视频 14B](./general_wan_video_t2v_14b.json) · [Fun A14B Control](./general_wan_video_fun_a14b_control.json) |

### 音频生成

| 模型 | 工作流 |
| --- | --- |
| ACE-Step 1.5 | [标准版](./general_ace_step_1_5.json) · [XL SFT](./featured_ace_step_1_5_xl_sft.json) |
| MiniMax Music 3 | [音乐生成](./general_minimax_music3.json) |
| YuE2 | [音乐生成](./general_yue2.json) |

## 使用文档

- [ComfyUI 使用指南](../docs/zh/Pipeline_Usage/ComfyUI.md) | [English](../docs/en/Pipeline_Usage/ComfyUI.md)：在 ComfyUI 中使用 DiffSynth-Studio 的完整指南。
- [DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI)：自定义节点、版本发布及节点说明。