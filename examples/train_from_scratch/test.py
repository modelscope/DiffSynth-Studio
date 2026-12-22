from modelscope import snapshot_download
from AAAMyPipeline import AAAImagePipeline, ModelConfig, AAADiT
from diffsynth import load_model
import torch

pipe = AAAImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="tokenizer/"),
)
snapshot_download("DiffSynth-Studio/AAAImageModel", allow_file_pattern="model.safetensors", local_dir="models/DiffSynth-Studio/AAAImageModel")
pipe.dit = load_model(
    AAADiT,
    "models/DiffSynth-Studio/AAAImageModel/model.safetensors",
    torch_dtype=torch.bfloat16,
    device="cuda",
)
prompt = "An orange cat sitting on the desk."
image = pipe(
    prompt=["Photo. " + prompt],
    negative_prompt=["Blurry, ugly, distorted, abnormal limbs, fake"],
    num_inference_steps=50,
    cfg_scale=4,
    height=512, width=512,
    seed=0,
)
image.save("image.jpg")
