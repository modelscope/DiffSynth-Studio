import os
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"
os.environ["DIFFSYNTH_PREFETCH_DEPTH"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
from diffsynth.utils.data import VideoData
from diffsynth.utils.data.audio import read_audio
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio

register_attention_implementation("sage_attention_8bit", sage_attention_8bit)

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = ViduS3AvatarPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=24,
    model_configs=[
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/avatar_mini_int8_6.5bpp.safetensors", **vram_config),
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/refiner_avatar_int8_pruned.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
)
pipe.load_lora(pipe.dit, "models/train/Vidu-S3-Mini-Avatar-EntroPack_lora/epoch-4.safetensors")

video_path = "data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/video.mp4"
height, width, duration = 384, 672, 5
first_frame = VideoData(video_path, height=height, width=width)[0]
audio, sample_rate = read_audio(video_path, duration=duration + 1 / pipe.fps)

images = pipe(
    prompts=["A girl is very happy, she is speaking in english: “I enjoy working with Diffsynth-Studio, it's a perfect framework.”"],
    time_ranges=[[0, duration]],
    first_frame=first_frame,
    audio=audio[..., sample_rate // pipe.fps:],
    audio_sample_rate=sample_rate,
    height=height,
    width=width,
    duration=duration,
    seed=42,
)
write_video_audio(images, audio, "video_Vidu-S3-Mini-Avatar-EntroPack_lora.mp4", fps=pipe.fps, audio_sample_rate=sample_rate)
