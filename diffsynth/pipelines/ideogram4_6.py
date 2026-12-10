from typing import Union

import torch
from PIL import Image
from tqdm import tqdm

from ..core import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowMatchScheduler
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..models.flux2_vae import Flux2VAE
from ..models.ideogram4_6_dit import Ideogram4_6DiT
from ..models.ideogram4_dit import IMAGE_POSITION_OFFSET, INPUT_IMAGE_LATENT_INDICATOR, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR
from ..models.ideogram4_text_encoder import Ideogram4TextEncoder
from ..models.ideogram4_vae import decode, encode, encode_reference
from transformers import AutoTokenizer


class Ideogram4_6Pipeline(BasePipeline):

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16,
        )
        self.scheduler = FlowMatchScheduler("Ideogram4.6")
        self.text_encoder: Ideogram4TextEncoder = None
        self.dit: Ideogram4_6DiT = None
        self.vae: Flux2VAE = None
        self.tokenizer: AutoTokenizer = None
        self.in_iteration_models = ("dit",)
        self.units = [
            Ideogram4_6Unit_ShapeChecker(),
            Ideogram4_6Unit_EditImageEmbedder(),
            Ideogram4_6Unit_PromptEmbedder(),
            Ideogram4_6Unit_NoiseInitializer(),
            Ideogram4_6Unit_InputImageEmbedder(),
        ]
        self.model_fn = model_fn_ideogram4_6
        self.compilable_models = ["dit"]

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = None,
        vram_limit: float = None,
        parallel_config=None,
    ):
        pipe = Ideogram4_6Pipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)

        pipe.dit = model_pool.fetch_model("ideogram4_6_dit")
        pipe.text_encoder = model_pool.fetch_model("ideogram4_text_encoder")
        pipe.vae = model_pool.fetch_model("flux2_vae")

        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            pipe.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.path)

        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str = "",
        negative_prompt: str = "",
        cfg_scale: float = 1.0,
        # Edit image
        edit_image: Union[Image.Image, list[Image.Image]] = None,
        # Input image
        input_image: Image.Image = None,
        denoising_strength: float = 1.0,
        # Shape
        height: int = None,
        width: int = None,
        # Randomness
        seed: int = None,
        rand_device: str = "cpu",
        # Steps
        num_inference_steps: int = 12,
        # Progress bar
        progress_bar_cmd=tqdm,
    ):
        inputs_posi = {
            "prompt": prompt,
        }
        inputs_nega = {
            "prompt": negative_prompt,
        }
        inputs_shared = {
            "cfg_scale": cfg_scale,
            "edit_image": edit_image,
            "input_image": input_image, "denoising_strength": denoising_strength,
            "height": height, "width": width,
            "seed": seed, "rand_device": rand_device,
            "num_inference_steps": num_inference_steps,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, image_resolution=(inputs_shared["height"], inputs_shared["width"]))

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=torch.float32, device=self.device)
            noise_pred = self.cfg_guided_model_fn(
                self.model_fn, cfg_scale, inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep
            )
            inputs_shared["latents"] = self.step(self.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs_shared)

        # Decode
        self.load_models_to_device(["vae"])
        image = decode(self.vae, inputs_shared["latents"], inputs_shared["height"], inputs_shared["width"], self.torch_dtype)
        image = self.vae_output_to_image(image)
        self.load_models_to_device([])
        return image


class Ideogram4_6Unit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "edit_image"),
            output_params=("height", "width"),
        )

    def process(self, pipe: "Ideogram4_6Pipeline", height, width, edit_image=None):
        if height is None and width is None and edit_image is not None:
            image = edit_image[0] if isinstance(edit_image, list) else edit_image
            width, height = image.size
        height, width = pipe.check_resize_height_width(height or 1024, width or 1024)
        return {"height": height, "width": width}


class Ideogram4_6Unit_EditImageEmbedder(PipelineUnit):
    _PIXELS_PER_TOKEN = 32
    _MAX_REFERENCE_PIXELS = 4096 * 4096

    def __init__(self):
        super().__init__(
            input_params=("edit_image",),
            output_params=("edit_latents", "edit_grids"),
            onload_model_names=("vae",)
        )

    @classmethod
    def snap_size(cls, size):
        scale = min(1.0, (cls._MAX_REFERENCE_PIXELS / (size[0] * size[1])) ** 0.5)
        return tuple(max(cls._PIXELS_PER_TOKEN, int(side * scale) // cls._PIXELS_PER_TOKEN * cls._PIXELS_PER_TOKEN) for side in size)

    def process(self, pipe: "Ideogram4_6Pipeline", edit_image):
        if not edit_image:
            return {}
        if isinstance(edit_image, Image.Image):
            edit_image = [edit_image]
        pipe.load_models_to_device(self.onload_model_names)
        edit_latents, edit_grids = [], []
        for image in edit_image:
            width, height = self.snap_size(image.size)
            image = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            latents = encode_reference(pipe.vae, pipe.preprocess_image(image), height, width, pipe.torch_dtype)
            edit_latents.append(latents[0])
            edit_grids.append((height // self._PIXELS_PER_TOKEN, width // self._PIXELS_PER_TOKEN))
        return {"edit_latents": torch.cat(edit_latents, dim=0), "edit_grids": edit_grids}


class Ideogram4_6Unit_PromptEmbedder(PipelineUnit):
    max_text_tokens = 2048

    def __init__(self):
        super().__init__(
            take_over=True,
            output_params=("llm_features", "ref_latents", "position_ids", "segment_ids", "indicator", "cond_len"),
            onload_model_names=("text_encoder",)
        )

    @staticmethod
    def reference_position_ids(grids, start_position):
        # Reference latents are laid out like the image tokens of a Qwen-VL prompt, each grid starts one position past the previous block.
        blocks = []
        next_start = 0
        for grid_h, grid_w in grids:
            offset = next_start + 1
            h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
            w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
            blocks.append(torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + offset)
            next_start = offset + max(grid_h, grid_w)
        position_ids = torch.cat(blocks, dim=0)
        return position_ids - int(position_ids.min()) + start_position

    def build_inputs(self, pipe: "Ideogram4_6Pipeline", prompt, height, width, edit_latents, edit_grids):
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = pipe.tokenizer.apply_chat_template(messages, add_generation_prompt=edit_latents is None, tokenize=False)
        token_ids = pipe.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        num_text_tokens = int(token_ids.shape[0])
        if num_text_tokens > self.max_text_tokens:
            raise ValueError(f"prompt has {num_text_tokens} tokens, exceeds max_text_tokens={self.max_text_tokens}")

        patch = pipe.dit.patch_size * 8
        grid_h = height // patch
        grid_w = width // patch
        num_edit_tokens = 0 if edit_latents is None else edit_latents.shape[0]
        cond_len = num_text_tokens + num_edit_tokens
        total_seq_len = cond_len + grid_h * grid_w

        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

        token_ids_padded = torch.zeros(1, total_seq_len, dtype=torch.long)
        text_position_ids = torch.zeros(1, total_seq_len, 3, dtype=torch.long)
        position_ids = torch.zeros(1, total_seq_len, 3, dtype=torch.long)
        segment_ids = torch.ones(1, total_seq_len, dtype=torch.long)
        indicator = torch.zeros(1, total_seq_len, dtype=torch.long)

        token_ids_padded[0, :num_text_tokens] = token_ids
        text_pos = torch.arange(num_text_tokens)
        text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
        text_position_ids[0, :num_text_tokens] = text_pos_3d
        position_ids[0, :num_text_tokens] = text_pos_3d
        if num_edit_tokens > 0:
            position_ids[0, num_text_tokens:cond_len] = self.reference_position_ids(edit_grids, num_text_tokens)
        position_ids[0, cond_len:] = image_pos
        indicator[0, :num_text_tokens] = LLM_TOKEN_INDICATOR
        indicator[0, num_text_tokens:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
        indicator[0, cond_len:] = OUTPUT_IMAGE_INDICATOR

        token_ids_padded = token_ids_padded.to(pipe.device)
        segment_ids = segment_ids.to(pipe.device)
        indicator = indicator.to(pipe.device)
        attention_mask = (indicator == LLM_TOKEN_INDICATOR).to(torch.long)

        with torch.no_grad():
            llm_features = pipe.text_encoder(token_ids_padded, attention_mask, text_position_ids[..., 0].contiguous().to(pipe.device))

        ref_latents = torch.zeros(1, total_seq_len, pipe.dit.config.ref_in_channels, dtype=torch.float32, device=pipe.device)
        if num_edit_tokens > 0:
            ref_latents[0, num_text_tokens:cond_len] = edit_latents

        return {
            "llm_features": llm_features,
            "ref_latents": ref_latents,
            "position_ids": position_ids.to(pipe.device),
            "segment_ids": segment_ids,
            "indicator": indicator,
            "cond_len": cond_len,
        }

    def process(self, pipe: "Ideogram4_6Pipeline", inputs_shared, inputs_posi, inputs_nega):
        height = inputs_shared.get("height")
        width = inputs_shared.get("width")
        edit_latents = inputs_shared.get("edit_latents")
        edit_grids = inputs_shared.get("edit_grids", [])

        pipe.load_models_to_device(self.onload_model_names)
        inputs_posi.update(self.build_inputs(pipe, inputs_posi.get("prompt", ""), height, width, edit_latents, edit_grids))
        if inputs_shared.get("cfg_scale", 1.0) != 1:
            inputs_nega.update(self.build_inputs(pipe, inputs_nega.get("prompt", ""), height, width, edit_latents, edit_grids))
        return inputs_shared, inputs_posi, inputs_nega


class Ideogram4_6Unit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "seed", "rand_device"),
            output_params=("noise", "latents"),
        )

    def process(self, pipe: "Ideogram4_6Pipeline", height, width, seed, rand_device):
        patch = pipe.dit.patch_size * 8
        num_image_tokens = (height // patch) * (width // patch)
        noise = pipe.generate_noise((1, num_image_tokens, pipe.dit.config.in_channels), seed=seed, rand_device=rand_device, rand_torch_dtype=torch.float32)
        return {"noise": noise, "latents": noise}


class Ideogram4_6Unit_InputImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "noise", "height", "width"),
            output_params=("latents", "input_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: "Ideogram4_6Pipeline", input_image, noise, height, width):
        if input_image is None:
            return {"latents": noise, "input_latents": None}
        pipe.load_models_to_device(["vae"])
        image = pipe.preprocess_image(input_image)
        input_latents = encode(pipe.vae, image, height, width, torch.bfloat16)
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents, "input_latents": input_latents}


def model_fn_ideogram4_6(
    dit: Ideogram4_6DiT = None,
    latents=None,
    timestep=None,
    llm_features=None,
    ref_latents=None,
    position_ids=None,
    segment_ids=None,
    indicator=None,
    cond_len=0,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs,
):
    cond_z_padding = torch.zeros(1, cond_len, latents.shape[-1], dtype=torch.float32, device=latents.device)
    z = torch.cat([cond_z_padding, latents], dim=1)

    out = dit(
        llm_features=llm_features, x=z, ref_latents=ref_latents, t=timestep.to(torch.float32),
        position_ids=position_ids, segment_ids=segment_ids, indicator=indicator,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    return -out[:, cond_len:]
