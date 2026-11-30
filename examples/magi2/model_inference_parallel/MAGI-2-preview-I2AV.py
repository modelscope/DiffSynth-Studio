"""torchrun --standalone --nproc_per_node=8 examples/magi2/model_inference_parallel/MAGI-2-preview-I2AV.py

Image+text to video+audio, 540p, Ulysses SP + head-sharded EP.
"""
import os

import torch, imageio
import numpy as np
import soundfile as sf
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig, ExpertParallelConfig

EP_SIZE = 4
STEPS = 100
OUT_DIR = "output_parallel_i2av"
DECODE_STEP = 2
SAVE_LATENT_PATH = os.path.join(OUT_DIR, "latents")
os.makedirs(OUT_DIR, exist_ok=True)
os.environ["MAGI2_DECODE_STEP"] = str(DECODE_STEP)
os.environ["MAGI2_SAVE_LATENT_PATH"] = SAVE_LATENT_PATH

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
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors",
                    **{**vram_config, "offload_dtype": torch.float32, "onload_dtype": torch.float32,
                       "preparing_dtype": torch.float32, "computation_dtype": torch.float32}),
        # fp32 Wan2.2 VAE for first-frame encode (I2AV).
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="vae/Wan2.2_VAE.pth",
                    **{**vram_config, "offload_dtype": torch.float32, "onload_dtype": torch.float32,
                       "preparing_dtype": torch.float32, "computation_dtype": torch.float32}),
    ],
    parallel_config=ParallelConfig(
        sequence=SequenceParallelConfig(backend="ulysses"),
        expert=ExpertParallelConfig(ep_size=EP_SIZE),
    ),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 16,
)
prompt = open("../MAGI-2-preview/assets/sample_000.txt").read().strip()
video, audio, fps = pipe(
    prompt=prompt, height=512, width=896, seed=42, num_inference_steps=STEPS,
    input_image="../MAGI-2-preview/assets/sample_000.jpeg",
)
rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
if rank == 0:
    imageio.mimwrite(f"{OUT_DIR}/sample_000.mp4", [np.array(frame) for frame in video], fps=fps, quality=8)
    sf.write(f"{OUT_DIR}/sample_000.wav", audio.T.numpy(), 44100)
    v = np.stack([np.array(f) for f in video])
    print(f"PARALLEL_I2AV video mean={v.mean():.3f} std={v.std():.3f} frames={len(v)}", flush=True)