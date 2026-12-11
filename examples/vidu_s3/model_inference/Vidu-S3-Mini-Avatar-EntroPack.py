import os
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"
os.environ["DIFFSYNTH_PREFETCH_DEPTH"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import torch
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download

register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Mini-Avatar/*",
)
timeline = json.load(open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_prompt.json"))
prompts = [seg["prompt"] for seg in timeline]
time_ranges = [seg["time_range"] for seg in timeline]
first_frame = Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_image.png")
audio, _ = read_audio("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_audio.wav", resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}

# 24 GB case: int8 6.5bpp backbone + pruned refiner + bf16 TE.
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
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame,
              height=688, width=384, audio=audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-24GB.mp4", fps=24, audio_sample_rate=48000)
del pipe
torch.cuda.empty_cache()

# 12 GB case: int8 4bpp backbone + 5bpp refiner + 8-bit TE + 4-bit KV compression.
pipe = ViduS3AvatarPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/avatar_mini_int8_4bpp_5bpp.safetensors", **vram_config),
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/refiner_avatar_int8_5bpp.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/text_encoder_8bpp.safetensors", **vram_config),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
)
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame,
              height=688, width=384, audio=audio, duration=10, seed=42,
              kv_compress_config=[{"method": "entropack", "target_bpp": 4.0}])
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-12GB.mp4", fps=24, audio_sample_rate=48000)
