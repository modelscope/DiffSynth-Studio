import os
# Attention backend. Replace with any available implementation, e.g.
# "flash_attention_3", "flash_attention_2", "sage_attention", "xformers", "torch".
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import json
import torch
from PIL import Image
from tqdm import tqdm
from diffsynth.core.loader import load_state_dict
from diffsynth.pipelines.vidu_s3 import ModelConfig
from diffsynth.pipelines.vidu_s3_streaming import ViduS3AvatarStreamingPipeline
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data import VideoData
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download, snapshot_download

register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Pose-to-Avatar/*",
)

sample = "data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar"
first_frame = Image.open(f"{sample}/avatar_example_image.png")
audio, sample_rate = read_audio(f"{sample}/avatar_example_audio.wav", duration=10, resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
duration, height, width = 10, 688, 384
pose_video = VideoData(f"{sample}/pose.mp4", height=height, width=width)
pose_frames = [pose_video[i] for i in range(1 + round(duration * 24))]
timeline = json.load(open(f"{sample}/prompt_no_action.json"))
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :(1 + round(duration * 24)) * 2000]


# To cut memory usage, feed precomputed silent-audio and prompt embeddings, so the text encoder and
# audio models are never loaded. For real audio or prompts, use the normal inference inputs instead.
pipe = ViduS3AvatarStreamingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/backbone_pruned_fixed_prompt_int8.safetensors",
                    origin_config_file="models/backbone_pruned_fixed_prompt_int8.json"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
)
model_dir = snapshot_download("DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", allow_patterns=["models/fixed_prompt_embedding.safetensors", "models/silent_audio.safetensors"])
prompt_embedding = load_state_dict(f"{model_dir}/models/fixed_prompt_embedding.safetensors", torch_dtype=torch.bfloat16, device="cuda")["hidden"]
silent_audio_embedding = load_state_dict(f"{model_dir}/models/silent_audio.safetensors", torch_dtype=torch.bfloat16, device="cuda")
pipe.init(first_frame, height=height, width=width, seed=42, use_refiner=False,
          fixed_prompt_embedding=prompt_embedding, fixed_silent_audio_embedding=silent_audio_embedding)
images = []
for index in tqdm(range(round(duration * 2))):
    images += pipe(context_video=pose_frames[1 + index * 12:1 + (index + 1) * 12])
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Pose-to-Avatar-FixedPrompt.mp4", fps=24, audio_sample_rate=48000)


del pipe
torch.cuda.empty_cache()

# Standard prompt variant: your own prompts control the video together with the pose.
pipe = ViduS3AvatarStreamingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/backbone_pruned_standard_int8.safetensors",
                    origin_config_file="models/backbone_pruned_standard_int8.json"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors"),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
)
pipe.init(first_frame, height=height, width=width, seed=42, use_refiner=False)
images = []
for index in tqdm(range(round(duration * 2))):
    prompt = [p for p, (start, _) in zip([s["prompt"] for s in timeline], [s["time_range"] for s in timeline]) if start <= index * 0.5][-1]
    images += pipe(prompt=prompt, audio=audio[..., index * 24000:(index + 1) * 24000], audio_sample_rate=sample_rate,
                   context_video=pose_frames[1 + index * 12:1 + (index + 1) * 12])
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Pose-to-Avatar.mp4", fps=24, audio_sample_rate=48000)
