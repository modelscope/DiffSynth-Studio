# torchrun --standalone --nproc_per_node=8 examples/vidu_s3/model_inference_parallel/Vidu-S3-Mini-Editing-Pruned.py
import os
# Attention backend. Replace with any available implementation, e.g.
# "flash_attention_3", "flash_attention_2", "sage_attention", "xformers", "torch".
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "sage_attention_8bit"

import torch
import torch.distributed as dist
from diffsynth.utils.data import VideoData
from PIL import Image
from diffsynth.pipelines.vidu_s3_editing import ViduS3EditingPipeline, ModelConfig
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig
from diffsynth.core.attention.registry import register_attention_implementation
from diffsynth.utils.custom_ops import sage_attention_8bit
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import dataset_snapshot_download

register_attention_implementation("sage_attention_8bit", sage_attention_8bit)
pipe = ViduS3EditingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/editing_mini_bf16_pruned.safetensors"),
        ModelConfig(model_id="DiffSynth-Studio/Vidu-S3-EntroPack", origin_file_pattern="models/refiner_editing_int8_pruned.safetensors"),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors"),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
    parallel_config=ParallelConfig(sequence=SequenceParallelConfig(backend="ulysses")),
)
if dist.get_rank() == 0:
    dataset_snapshot_download(
        dataset_id="DiffSynth-Studio/diffsynth_example_dataset",
        local_dir="data/diffsynth_example_dataset",
        allow_file_pattern="vidu_s3/Vidu-S3-Mini-Editing/*",
    )
dist.barrier()
prompt = open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_prompt.txt").read()
video_data = VideoData("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_source.mp4")
video = [video_data[i] for i in range(241)]  # ~10s at 24fps (4k+1 frames)
reference_images = [
    Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_subject.webp"),
    Image.open("data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/editing_example_background.png"),
]
images = pipe(prompt=prompt, video=video, reference_images=reference_images, height=624, width=416, seed=42)
if dist.get_rank() == 0:
    write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Mini-Editing.mp4", fps=24)
