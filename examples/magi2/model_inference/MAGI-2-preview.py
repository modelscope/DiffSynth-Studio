import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from diffsynth.pipelines.magi2_preview import Magi2PreviewPipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = Magi2PreviewPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="preview/model-*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="refiner/model-*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors", **vram_config),
        ModelConfig(model_id="DiffSynth-Studio/MAGI-2-preview-VAE-Repackage", origin_file_pattern="turbo_vae/turbo_vae.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="vae/Wan2.2_VAE.pth", **vram_config),
    ],
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 16,
)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="magi2/MAGI-2-preview/*",
)
prompt = open("data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.txt").read().strip()
video, audio, fps = pipe(
    prompt=prompt, negative_prompt=pipe.default_negative_prompt, height=512, width=896, seed=42, num_inference_steps=100, cfg_merge=True,
    use_refiner=True, refiner_height=1088, refiner_width=1920,
)
write_video_audio(video, audio, "video_MAGI-2-preview-T2AV.mp4", fps=fps, audio_sample_rate=44100, video_quality=8)
video, audio, fps = pipe(
    prompt=prompt, negative_prompt=pipe.default_negative_prompt, reference_images=[Image.open("data/diffsynth_example_dataset/magi2/MAGI-2-preview/sample_000.jpeg")],
    height=512, width=896, seed=42, num_inference_steps=100, cfg_merge=True,
    use_refiner=True, refiner_height=1088, refiner_width=1920,
)
write_video_audio(video, audio, "video_MAGI-2-preview-I2AV.mp4", fps=fps, audio_sample_rate=44100, video_quality=8)
