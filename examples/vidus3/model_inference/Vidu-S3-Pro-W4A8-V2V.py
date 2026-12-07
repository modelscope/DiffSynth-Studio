import torch
import imageio.v2 as imageio
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio

vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = ViduS3Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 16,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="editing-pro/backbone/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/editing/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="tokenizer.json", **vram_config),
)
prompt = open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_prompt.txt").read()
reader = imageio.get_reader("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_source.mp4")
video = torch.stack([torch.from_numpy(f).permute(2, 0, 1).float() / 127.5 - 1 for f in reader][:25])
reference_images = [
    Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_subject.webp"),
    Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-V2V/editing_example_background.png"),
]
frames = pipe(task="editing", prompt=prompt, video=video, reference_images=reference_images, resolution="512", seed=42)
images = [Image.fromarray(((f.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).to(torch.uint8).numpy()) for f in frames]
write_video_audio(images, None, audio_sample_rate=48000, output_path="video_Vidu-S3-Pro-W4A8-V2V.mp4", fps=24)
