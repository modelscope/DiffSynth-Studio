import torch
from diffsynth.pipelines.ace_music import AceMusicPipeline, ModelConfig
from diffsynth.utils.data.audio import save_audio

pipe = AceMusicPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="dit/weights.safetensors"),
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="decoder/weights.safetensors"),
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="lm/model.safetensors"),
        ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="lm/loop/weights.safetensors"),
    ],
    text_tokenizer_config=ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="dit/tokenizer/"),
    lm_tokenizer_config=ModelConfig(model_id="acemusic/ACE-Music-V1-Flash", origin_file_pattern="lm/"),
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
