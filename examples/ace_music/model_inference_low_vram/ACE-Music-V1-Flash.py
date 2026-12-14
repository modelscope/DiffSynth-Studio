import torch
from diffsynth.pipelines.ace_music import AceMusicPipeline, ModelConfig
from diffsynth.utils.data.audio import save_audio
from diffsynth.core.quant import QuantizeConfig

vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
    "quantize": QuantizeConfig(method="entropack_lossy_quant_int8_raw", exclude_modules=["tokenizer.quantizer.project_out"]),
}
pipe = AceMusicPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="dit/weights.safetensors", **vram_config),
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="decoder/weights.safetensors", **vram_config),
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="lm/model.safetensors", **vram_config),
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="lm/loop/weights.safetensors", **vram_config),
    ],
    text_tokenizer_config=ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="dit/tokenizer/"),
    lm_tokenizer_config=ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="lm/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)

prompt = "Mandarin pop ballad, warm female vocal, piano and strings, 4/4, sincere and tender, slow build from a single piano to a full string arrangement"
lyrics = """[Verse 1]
夜风轻轻吹过窗台
把旧时光慢慢翻开
你说过的那句话
还在耳边轻轻摇摆

[Chorus]
让我再听一遍
那年夏天的和弦
就算世界都改变
还有你留在我心里面
"""

audio = pipe(prompt=prompt, lyrics=lyrics, duration=30, seed=42)
save_audio(audio, pipe.sample_rate, "ace_music_v1_flash.wav")
