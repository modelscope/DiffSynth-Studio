from diffsynth.pipelines.ideogram4_6 import Ideogram4_6Pipeline
from diffsynth.core import ModelConfig
import torch

vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}
pipe = Ideogram4_6Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-fp8", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors", **vram_config),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-fp8", origin_file_pattern="text_encoder/model*.safetensors", **vram_config),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-fp8", origin_file_pattern="vae/diffusion_pytorch_model.safetensors", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-fp8", origin_file_pattern="tokenizer/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)
prompt = r"""
{
  "high_level_description": "A ginger cat wearing a tiny purple wizard hat, sitting on a stack of old books and reading a spellbook in a candle-lit attic.",
  "style_description": {
    "aesthetics": "warm, cozy, whimsical, storybook illustration",
    "lighting": "candle light, soft orange glow, deep shadows",
    "medium": "digital painting"
  },
  "compositional_deconstruction": {
    "background": "A dusty attic at night, wooden beams and shelves of spellbooks, floating dust in the candle light.",
    "elements": [
      {"type": "obj", "bbox": [300, 300, 724, 900], "desc": "A fluffy ginger cat with bright green eyes, wearing a small purple wizard hat with golden stars, looking down at an open spellbook."},
      {"type": "obj", "bbox": [420, 700, 604, 860], "desc": "An open leather spellbook with glowing runes on its pages."}
    ]
  }
}
"""
image = pipe(prompt=prompt, height=1024, width=1024, seed=42)
image.save("image_Ideogram-4.6-dev-fp8_low_vram.jpg")
