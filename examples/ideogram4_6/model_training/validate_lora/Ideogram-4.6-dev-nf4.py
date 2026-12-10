from diffsynth.pipelines.ideogram4_6 import Ideogram4_6Pipeline
from diffsynth.core import ModelConfig
import torch


pipe = Ideogram4_6Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-nf4", origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-nf4", origin_file_pattern="text_encoder/model*.safetensors"),
        ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-nf4", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="ideogram-ai/Ideogram-4.6-dev-nf4", origin_file_pattern="tokenizer/"),
)
pipe.load_lora(pipe.dit, "models/train/Ideogram-4.6-dev-nf4_lora/epoch-4.safetensors", alpha=1)

prompt = r"""
{
  "high_level_description": "A close-up photograph of a happy Pembroke Welsh Corgi sitting on a concrete wall, panting with its tongue out, set against a backdrop of blurred pink cherry blossoms and blue sky.",
  "style_description": {
    "aesthetics": "joyful, vibrant, spring-like, cute, energetic",
    "lighting": "bright natural daylight, soft diffuse sunlight, shallow depth of field",
    "photo": "85mm lens, f/2.0, bokeh background, sharp focus on dog face",
    "medium": "photograph"
  },
  "compositional_deconstruction": {
    "background": "Softly blurred background of pink cherry blossom branches against a pale blue sky.",
    "elements": [
      {"type": "obj", "bbox": [150, 200, 900, 850], "desc": "A Pembroke Welsh Corgi with fluffy orange and white fur, mouth open and tongue out, ears perked up."},
      {"type": "obj", "bbox": [850, 0, 1000, 1000], "desc": "A grey concrete wall at the bottom of the frame, rough texture."}
    ]
  }
}
"""
image = pipe(prompt=prompt, height=1024, width=1024, seed=0)
image.save("image_Ideogram-4.6-dev-nf4_lora.jpg")
