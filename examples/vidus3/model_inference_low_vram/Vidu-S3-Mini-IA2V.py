import torch
import soundfile as sf
from PIL import Image
from diffsynth.pipelines.vidu_s3 import ViduS3Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio

vram_config = {
    "offload_dtype": "disk", "offload_device": "disk",
    "onload_dtype": "disk", "onload_device": "disk",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    "pin_memory": True,
}
pipe = ViduS3Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
    model_configs=[
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="avatar-mini/backbone/bf16/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="refiner/avatar/quantized/model-*.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="lightvae/decoder.safetensors", **vram_config),
        ModelConfig(model_id="GensPI/Vidu-S3", origin_file_pattern="audio_vae/model.safetensors", computation_dtype=torch.float32, **vram_config),
        ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="model-*.safetensors", **vram_config),
        ModelConfig(model_id="facebook/wav2vec2-base-960h", origin_file_pattern="model.safetensors", **vram_config),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="tokenizer.json", **vram_config),
)
prompt = open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_prompt.json").read()
image = Image.open("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_image.png")
audio, sample_rate = sf.read("data/diffsynth_example_dataset/vidus3/Vidu-S3-Mini-IA2V/avatar_example_audio.wav", always_2d=True, dtype="float32")
audio = torch.from_numpy(audio).transpose(0, 1).unsqueeze(0)
if audio.shape[1] == 1:
    audio = audio.repeat(1, 2, 1)
if sample_rate != 48000:
    audio = torch.nn.functional.interpolate(audio, size=int(round(audio.shape[-1] * 48000 / sample_rate)), mode="linear", align_corners=False)
frames = pipe(task="avatar", prompt=prompt, image=image, audio=audio, duration=60.0, resolution="512", seed=42)
images = [Image.fromarray(((f.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).to(torch.uint8).numpy()) for f in frames]
mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :frames.shape[0] * 2000]
write_video_audio(images, mux_audio[0], "video_Vidu-S3-Mini-IA2V.mp4", fps=24, audio_sample_rate=48000)
