import os
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import json
import torch
from diffsynth.utils.data import VideoData
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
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
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="avatar-mini/backbone/bf16/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/avatar/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./", **vram_config),
)
# Replace with a checkpoint from models/train/Vidu-S3-Pose-to-Avatar_lora to validate a training run.
pipe.load_lora(pipe.dit, ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/model.safetensors"))

sample = "data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar"
duration, height, width = 5, 688, 384
num_frames = 1 + round(duration * pipe.fps)
first_frame = VideoData(f"{sample}/target.mp4", height=height, width=width)[0]
pose_video = VideoData(f"{sample}/pose.mp4", height=height, width=width)
pose_frames = [pose_video[i] for i in range(num_frames)]
audio, sample_rate = read_audio(f"{sample}/avatar_example_audio.wav", duration=duration + 1 / pipe.fps, resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
timeline = json.load(open(f"{sample}/prompt_no_action.json"))

images = pipe(
    prompts=[seg["prompt"] for seg in timeline],
    time_ranges=[seg["time_range"] for seg in timeline],
    first_frame=first_frame,
    context_video=pose_frames,
    audio=audio[..., sample_rate // pipe.fps:],
    audio_sample_rate=sample_rate,
    height=height,
    width=width,
    duration=duration,
    seed=42,
)
write_video_audio(images, audio, "video_Vidu-S3-Pose-to-Avatar_lora.mp4", fps=pipe.fps, audio_sample_rate=sample_rate)