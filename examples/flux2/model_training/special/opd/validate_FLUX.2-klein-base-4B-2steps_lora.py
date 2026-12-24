import torch
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig

# Replace with local path or download from ModelScope:
#   from modelscope.hub.file_download import model_file_download
#   lora_checkpoint = model_file_download(
#       "Mercurydust12/FLUX.2-klein-4B-OPD-DMD-2Step-LoRA",
#       "flux2_klein_4b_opd_dmd_2step_ema.safetensors",
#   )
lora_checkpoint = "models/train/FLUX.2-klein-base-4B_opd_dmd_2steps/step-400-ema.safetensors"

pipe = Flux2ImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="tokenizer/"),
)

pipe.load_lora(pipe.dit, lora_checkpoint)

prompt = "Rainy cyberpunk alley at night with a glowing red neon sign reading OPEN 24H, wet asphalt reflections, cinematic lighting"
image = pipe(prompt, height=768, width=768, seed=0, num_inference_steps=2, cfg_scale=1.0)
image.save("image_flux2_opd_dmd_lora_2steps.jpg")
