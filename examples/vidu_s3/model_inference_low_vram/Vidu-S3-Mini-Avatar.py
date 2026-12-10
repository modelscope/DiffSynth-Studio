import os
# Attention backend. Replace with any available implementation, e.g.
# "flash_attention_3", "flash_attention_2", "sage_attention", "xformers", "torch".
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import json
import torch
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio
from diffsynth.core.quant import QuantizeConfig, MixedQuantizeConfig
from modelscope import dataset_snapshot_download

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
}
quantize = MixedQuantizeConfig(configs=[
    QuantizeConfig(method="entropack_lossy_quant", exclude_modules=["c_mlp.linear_fc1", "c_mlp.linear_fc2"], backend_config_kwargs={"target_bpp": 4}),
    QuantizeConfig(method="entropack_lossy_quant", target_modules=["c_mlp.linear_fc1", "c_mlp.linear_fc2"], backend_config_kwargs={"target_bpp": 6}),
])
def load_timeline(path):
    data = json.load(open(path))
    return [seg["prompt"] for seg in data], [seg["time_range"] for seg in data]


register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
pipe = ViduS3AvatarPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="avatar-mini/backbone/bf16/model-*.safetensors", **vram_config, quantize=quantize),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/avatar/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config, quantize=quantize),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./", **vram_config),
)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Mini-Avatar/*",
)

# Speech-driven avatar.
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_prompt.json")
first_frame = Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_image.png")
audio, sample_rate = read_audio("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_example_audio.wav", resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, height=688, width=384, audio=audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar.mp4", fps=24, audio_sample_rate=48000)

# Silent audio: motion driven by prompt only.
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_prompt_silent.json")
silent_audio = torch.zeros_like(audio)
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, height=688, width=384, audio=silent_audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), silent_audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-Silent.mp4", fps=24, audio_sample_rate=48000)

# Speech-driven avatar with a reference image.
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/avatar_prompt_reference.json")
reference_images = [Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/plush_bear.png")]
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame,
              references=[[], reference_images], reference_time_ranges=[[0.0, 5.0], [5.0, 10.0]],
              height=688, width=384, audio=audio, duration=10, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-Reference.mp4", fps=24, audio_sample_rate=48000)

# Enable KV-Cache compression to reduce memory.
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame,
              references=[[], reference_images], reference_time_ranges=[[0.0, 5.0], [5.0, 10.0]],
              height=688, width=384, audio=audio, duration=10, seed=42,
              kv_compress_config=[{"method": "entropack", "target_bpp": 4.0}])
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-Avatar-Reference-EntroPack.mp4", fps=24, audio_sample_rate=48000)
