import os
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"
os.environ["DIFFSYNTH_PREFETCH_DEPTH"] = "1"  # Prefetch one layer of weights ahead.

import torch
from diffsynth.utils.data import VideoData
from PIL import Image
from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingPipeline, ModelConfig
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download

register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = ViduS3EditingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 20,  # lower this value if oom occurs
    model_configs=[
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-Repackage", origin_file_pattern="editing-pro/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/editing/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./", **vram_config),
)
dataset_snapshot_download(
    dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
    local_dir="data/diffsynth_example_dataset",
    allow_file_pattern="vidu_s3/Vidu-S3-Pro-W4A8-Editing/*",
)
prompt = open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pro-W4A8-Editing/editing_example_prompt.txt").read()
video_data = VideoData("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pro-W4A8-Editing/editing_example_source.mp4")
video = [video_data[i] for i in range(241)]  # ~10s at 24fps (4k+1 frames)
reference_images = [
    Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pro-W4A8-Editing/editing_example_subject.webp"),
    Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pro-W4A8-Editing/editing_example_background.png"),
]
images = pipe(prompt=prompt, video=video, reference_images=reference_images, height=624, width=416, seed=42)
write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Pro-W4A8-Editing.mp4", fps=24)

# Enable KV-Cache compression to reduce memory.
images = pipe(prompt=prompt, video=video, reference_images=reference_images, height=624, width=416, seed=42,
              kv_compress_config=[{"method": "entropack", "target_bpp": 4.0}])
write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Pro-W4A8-Editing-EntroPack.mp4", fps=24)
