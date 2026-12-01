"""torchrun --standalone --nproc_per_node=8 examples/magi2/model_inference_parallel/MAGI-2-preview-I2AV.py

Image+text to video+audio, 540p, CFG parallel (cfg_size=2) + Ulysses SP + head-sharded EP4.
"""
import os

import torch
import numpy as np
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, ExpertParallelConfig, CFGParallelConfig

EP_SIZE = 4
STEPS = 100
OUT_DIR = "output_parallel_i2av"
DECODE_STEP = 2
SAVE_LATENT_PATH = os.path.join(OUT_DIR, "latents")
os.makedirs(OUT_DIR, exist_ok=True)

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cuda",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
}
pipe = Magi2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="preview/model-*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="turbo_vae/turbo_vae.safetensors", **vram_config),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="vae/Wan2.2_VAE.pth", **vram_config),
    ],
    parallel_config=ParallelConfig(
        sequence=SequenceParallelConfig(backend="ulysses"),
        cfg=CFGParallelConfig(),
        expert=ExpertParallelConfig(ep_size=EP_SIZE),
    ),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 16,
)
pipe.turbo_vae.step_size = DECODE_STEP
prompt = open("../MAGI-2-preview/assets/sample_000.txt").read().strip()
video, audio, fps = pipe(
    prompt=prompt, height=512, width=896, seed=42, num_inference_steps=STEPS,
    input_image="../MAGI-2-preview/assets/sample_000.jpeg",
    save_latent_path=SAVE_LATENT_PATH,
)
rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
if rank == 0:
    write_video_audio(video, audio, f"{OUT_DIR}/sample_000.mp4", fps=fps, audio_sample_rate=44100, video_quality=8)
    v = np.stack([np.array(f) for f in video])
    print(f"PARALLEL_I2AV video mean={v.mean():.3f} std={v.std():.3f} frames={len(v)}", flush=True)