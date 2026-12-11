# DiffSynth in ComfyUI
[切换到中文版](./README_zh.md)

[DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI) is the official ComfyUI custom node pack built on DiffSynth-Studio, bringing model inference, VRAM management, quantization, and LoRA capabilities into ComfyUI. Explore our workflows for image and video generation and editing, as well as audio generation.

<p align="center">
  <a href="https://github.com/modelscope/DiffSynth-ComfyUI"><img src="https://github.com/user-attachments/assets/be990357-5b44-4f3b-b646-a80f2f7567d5" alt="DiffSynth-ComfyUI" width="100%"></a>
</p>
<p align="center">
  <a href="https://github.com/modelscope/DiffSynth-ComfyUI"><b>GitHub</b></a> |
  <a href="../docs/en/Pipeline_Usage/ComfyUI.md"><b>Documentation</b></a> |
  <a href="https://github.com/modelscope/DiffSynth-ComfyUI#node-reference"><b>Node Reference</b></a>
</p>

## Quick Start

1. Install **DiffSynth-ComfyUI** using either of the following methods:

   - **ComfyUI Manager (Recommended):** Open **Manage Extensions** or **Manager**, search for **DiffSynth-ComfyUI**, and install or update the custom node pack.
   - **Manual Installation:** Run the following commands from the ComfyUI root directory using its Python environment:

     ```shell
     git clone https://github.com/modelscope/DiffSynth-ComfyUI.git custom_nodes/DiffSynth-ComfyUI
     python -m pip install -r custom_nodes/DiffSynth-ComfyUI/requirements.txt
     ```

2. Restart ComfyUI.
3. Select a workflow from the [Workflow Index](#workflow-index), click **Download raw file** on the GitHub file page, and drag the downloaded JSON onto the ComfyUI canvas. Alternatively, select a DiffSynth workflow from the template browser.
4. Set the prompt and other inference parameters, provide any required input images, videos, or audio, and click **Run**.

If nodes are missing, update DiffSynth-ComfyUI and restart ComfyUI. For detailed installation instructions and node usage, refer to the [ComfyUI User Guide](../docs/en/Pipeline_Usage/ComfyUI.md).

## Workflow Index

Select a model below to explore its available workflows. Workflows with NF4 and EntroPack quantization are also provided to reduce VRAM requirements.

### Image Generation & Editing

| Model | Workflows |
| --- | --- |
| Anima | [Preview](./general_anima_preview.json) |
| Boogu-Image | [Base](./general_boogu_image_base.json) · [Turbo](./general_boogu_image_turbo.json) · [Edit](./general_boogu_image_edit.json) |
| ERNIE-Image | [Standard](./general_ernie_image.json) · [Turbo](./general_ernie_image_turbo.json) |
| Fibo 2.0 | [Dev](./general_fibo_2.json) |
| FLUX.1 | [Dev](./general_flux_flux1_dev.json) · [FLEX.2 Preview](./general_flux_flex2_preview.json) |
| FLUX.2 | [Dev](./general_flux2_dev.json) · [Klein 4B](./general_flux2_klein_4b.json) · [Klein 9B](./general_flux2_klein_9b.json) |
| FLUX.3 | [Klein](./general_flux3_klein.json) · [EntroPack](./general_flux3_entropack.json) |
| HiDream-O1-Image | [Image](./general_hidream_o1_image.json) |
| HiUni | [Text-to-Image](./general_hiuni.json) |
| Ideogram 4 | [FP8](./general_ideogram4_fp8.json) |
| Ideogram 4.6 | [Dev BF16](./general_ideogram4_6_dev.json) |
| JoyAI-Image | [Edit](./general_joyai_image_edit.json) |
| Krea 2 | [Raw](./general_krea2_raw.json) · [Turbo](./general_krea2_turbo.json) |
| Ming-Image-0.2-Design | [Text-to-Image](./general_ming_image_0_2_design.json) |
| MiniMax-H3-Image | [Text-to-Image](./general_minimax_h3_image.json) · [Edit](./general_minimax_h3_image_edit.json) · [EntroPack](./featured_minimax_h3_image_entropack.json) |
| MOSS-Image | [Base](./general_moss_image_base.json) · [SFT](./general_moss_image_sft.json) |
| Qwen-Image | [Standard](./general_qwen_image.json) · [2512](./general_qwen_image_2512.json) · [Edit](./general_qwen_image_edit.json) · [Edit-2511 Lightning](./featured_qwen_image_edit_2511_lightning.json) |
| Qwen-Image-2.1 | [Standard](./featured_qwen_image_2_1.json) · [EntroPack](./general_qwen_image_2_1_entropack.json) |
| SenseNova-U1.5 | [MoT](./general_sensenova_u1_5_mot.json) |
| Stable Diffusion | [v1.5](./general_stable_diffusion_v1_5.json) · [XL Base 1.0](./general_stable_diffusion_xl_base_1_0.json) |
| Z-Image | [Standard](./general_z_image.json) · [Turbo](./general_z_image_turbo.json) · [Turbo NF4](./featured_z_image_turbo.json) · [Turbo EntroPack](./general_z_image_turbo_entropack.json) |

### Video Generation & Editing

| Model | Workflows |
| --- | --- |
| LingBot-Video | [Text-to-Video](./general_lingbot_video_t2v.json) |
| LTX-2 | [Two-Stage](./general_ltx2_t2av_two_stage.json) · [2.3 Two-Stage](./general_ltx2_3_t2av_two_stage.json) |
| MAGI-2-Preview | [Audio-Video Generation](./general_magi2_preview.json) |
| MiniMax-H3 | [FL2VA](./general_minimax_h3_fl2va.json) · [FL2VA EntroPack](./general_minimax_h3_fl2va_entropack.json) · [Ref2VA](./general_minimax_h3_ref2va.json) · [Ref2VA EntroPack](./general_minimax_h3_ref2va_entropack.json) · [Pruned NF4](./featured_minimax_h3_prund_nf4.json) |
| MOVA | [360P Image-to-Audio-Video](./general_mova_360p_i2av.json) |
| Qwen-Video-Edit | [Video Editing](./general_qwen_video_edit.json) |
| Vidu-S3 Mini | [Avatar](./general_vidu_s3_mini_avatar.json) · [Avatar EntroPack](./general_vidu_s3_mini_avatar_entropack.json) · [Editing](./general_vidu_s3_mini_editing.json) · [Editing EntroPack](./general_vidu_s3_mini_editing_entropack.json) |
| Wan | [Text-to-Video 1.3B](./general_wan_video_t2v_1_3b.json) · [Text-to-Video 14B](./general_wan_video_t2v_14b.json) · [Fun A14B Control](./general_wan_video_fun_a14b_control.json) |

### Audio Generation

| Model | Workflows |
| --- | --- |
| ACE-Step 1.5 | [Standard](./general_ace_step_1_5.json) · [XL SFT](./featured_ace_step_1_5_xl_sft.json) |
| MiniMax Music 3 | [Music Generation](./general_minimax_music3.json) |
| YuE2 | [Music Generation](./general_yue2.json) |

## Documentation

- [ComfyUI User Guide](../docs/en/Pipeline_Usage/ComfyUI.md) | [中文使用指南](../docs/zh/Pipeline_Usage/ComfyUI.md): A comprehensive guide to using DiffSynth-Studio in ComfyUI.
- [DiffSynth-ComfyUI](https://github.com/modelscope/DiffSynth-ComfyUI): Custom nodes, releases, and node reference.