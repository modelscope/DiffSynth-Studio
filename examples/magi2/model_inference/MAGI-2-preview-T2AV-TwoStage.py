import torch, imageio
import numpy as np
import soundfile as sf
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig

pipe = Magi2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="preview/model-*.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="refiner/model-*.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="turbo_vae/turbo_vae.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors"),
    ],
)
prompt = open("../MAGI-2-preview/assets/sample_000.txt").read().strip()
video, audio, fps = pipe(
    prompt=prompt, height=512, width=896, seed=42, num_inference_steps=100,
    use_refiner=True, refiner_height=1088, refiner_width=1920,
)
imageio.mimwrite("video_MAGI-2-preview-T2AV-TwoStage.mp4", [np.array(frame) for frame in video], fps=fps, quality=8)
sf.write("audio_MAGI-2-preview-T2AV-TwoStage.wav", audio.T.numpy(), 44100)
