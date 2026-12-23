import os
# Attention backend. Replace with any available implementation, e.g.
# "flash_attention_3", "flash_attention_2", "sage_attention", "xformers", "torch".
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import json
import torch
from diffsynth.utils.data import VideoData
from diffsynth.utils.data.audio import read_audio, convert_to_stereo
from PIL import Image
from tqdm import tqdm
from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
from diffsynth.pipelines.vidu_s3_streaming import ViduS3AvatarStreamingPipeline
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download

FIXED_PROMPT = """# Multimodal Input Description
None

# Visual Style
The visual style, lighting and atmosphere follow the opening frame.

# Static Description
<Subject1>: The person visible in the opening frame, defined by that frame's face, hair, build, clothing and accessories.
<Scene1>: The environment visible in the opening frame, defined by that frame's layout, furnishings and lighting.

# Retention Analysis
None

# Shot Overview
<Subject1> is framed in <Scene1>.

# Dynamic Description
<Subject1> retains the identity and appearance defined above.

# Frame Overlays
No subtitles, captions, watermarks or graphic overlays are added to the frame.
"""


def load_timeline(path):
    data = json.load(open(path))
    return [seg["prompt"] for seg in data], [seg["time_range"] for seg in data]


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
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Pose-to-Avatar/*",
)

first_frame = Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar/avatar_example_image.png")
audio, sample_rate = read_audio("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar/avatar_example_audio.wav",
                                duration=10, resample=True, resample_rate=48000)
audio = convert_to_stereo(audio).unsqueeze(0)
duration = 10
height, width = 688, 384
pose_video = VideoData("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar/pose.mp4", height=height, width=width)
pose_frames = [pose_video[i] for i in range(1 + round(duration * pipe.fps))]

# Pose-driven avatar with the fixed-prompt LoRA: one prompt covering the whole clip.
pipe.load_lora(pipe.dit, ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/model_fixed_prompt.safetensors"))
images = pipe(prompts=[FIXED_PROMPT], time_ranges=[[0.0, duration]], first_frame=first_frame, context_video=pose_frames,
              audio=audio, height=height, width=width, duration=duration, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Pose-to-Avatar-FixedPrompt.mp4", fps=24, audio_sample_rate=48000)

# Pose-driven avatar with the timeline-prompt LoRA: one prompt per time segment.
pipe.clear_lora()
pipe.load_lora(pipe.dit, ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/model.safetensors"))
prompts, time_ranges = load_timeline("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar/prompt_no_action.json")
images = pipe(prompts=prompts, time_ranges=time_ranges, first_frame=first_frame, context_video=pose_frames,
              audio=audio, height=height, width=width, duration=duration, seed=42)
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Pose-to-Avatar.mp4", fps=24, audio_sample_rate=48000)

# Streaming with the fixed-prompt LoRA: one 0.5s chunk per call.
del pipe
torch.cuda.empty_cache()
stream_pipe = ViduS3AvatarStreamingPipeline.from_pretrained(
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
stream_pipe.load_lora(stream_pipe.dit, ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/model_fixed_prompt.safetensors"))
stream_pipe.init(first_frame, height=height, width=width, seed=42)
images = []
for index in tqdm(range(round(duration * 2))):
    images += stream_pipe(prompt=FIXED_PROMPT, audio=audio[..., index * 24000:(index + 1) * 24000], audio_sample_rate=sample_rate,
                          context_video=pose_frames[1 + index * 12:1 + (index + 1) * 12])
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Pose-to-Avatar-FixedPrompt-Streaming.mp4", fps=24, audio_sample_rate=48000)

# Streaming with the timeline-prompt LoRA: the prompt of each chunk follows the timeline.
stream_pipe.clear_lora()
stream_pipe.load_lora(stream_pipe.dit, ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Pose-to-Avatar", origin_file_pattern="models/model.safetensors"))
stream_pipe.init(first_frame, height=height, width=width, seed=42)
images = []
for index in tqdm(range(round(duration * 2))):
    prompt = [p for p, (start, _) in zip(prompts, time_ranges) if start <= index * 0.5][-1]
    images += stream_pipe(prompt=prompt, audio=audio[..., index * 24000:(index + 1) * 24000], audio_sample_rate=sample_rate,
                          context_video=pose_frames[1 + index * 12:1 + (index + 1) * 12])
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(images) * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Pose-to-Avatar-Streaming.mp4", fps=24, audio_sample_rate=48000)
