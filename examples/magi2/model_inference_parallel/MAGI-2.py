"""torchrun --standalone --nproc_per_node=8 examples/magi2/model_inference_parallel/MAGI-2.py"""
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("DIFFSYNTH_PREFETCH_DEPTH", "2")

import torch
from PIL import Image
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, ExpertParallelConfig

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = Magi2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2", origin_file_pattern="model-*.safetensors", **vram_config),
        ModelConfig(model_id="Qwen/Qwen3.5-27B", origin_file_pattern="model*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-TurboVAED", origin_file_pattern="model.safetensors", download_source="huggingface", pin_memory=True),
        ModelConfig(model_id="earlab/EAR_VAE", origin_file_pattern="pretrained_weight/ear_vae_44k.pyt", download_source="huggingface", computation_dtype=torch.float32, pin_memory=True),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", computation_dtype=torch.float32, pin_memory=True),
    ],
    vram_limit=max(0, torch.cuda.mem_get_info("cuda")[1] / 2**30 - 32),  # reduce vram_limit if OOM
    parallel_config=ParallelConfig(sequence=SequenceParallelConfig(backend="ulysses"), expert=ExpertParallelConfig(ep_size=8)),
)
rank = torch.distributed.get_rank()

# Text -> Audio + Video
prompt = open("data/diffsynth_example_dataset/magi2/MAGI-2/sample_enhanced_t2v.txt").read().strip()
video, audio = pipe(prompt=prompt, height=512, width=896, fps=25, seconds=5, seed=42, num_inference_steps=16)
if rank == 0:
    write_video_audio(video, audio, "video_MAGI-2-T2AV.mp4", fps=25, audio_sample_rate=44100, video_quality=8)

# First frame -> Audio + Video
prompt = open("data/diffsynth_example_dataset/magi2/MAGI-2/sample_000.txt").read().strip()
image = Image.open("data/diffsynth_example_dataset/magi2/MAGI-2/sample_000.jpeg")
video, audio = pipe(prompt=prompt, first_frame=image, height=512, width=896, fps=25, seconds=5, seed=42, num_inference_steps=16)
if rank == 0:
    write_video_audio(video, audio, "video_MAGI-2-I2AV.mp4", fps=25, audio_sample_rate=44100, video_quality=8)

# Reference media -> Audio + Video
prompt = "Use ref_1 as the visual reference. " + open("data/diffsynth_example_dataset/magi2/MAGI-2/sample_000.txt").read().strip()
image = Image.open("data/diffsynth_example_dataset/magi2/MAGI-2/sample_000.jpeg")
video, audio = pipe(prompt=prompt, reference_groups=[{"type": "image", "image": image}], height=512, width=896, fps=25, seconds=5, seed=42, num_inference_steps=16)
if rank == 0:
    write_video_audio(video, audio, "video_MAGI-2-R2AV.mp4", fps=25, audio_sample_rate=44100, video_quality=8)
