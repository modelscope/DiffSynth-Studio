import math

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..diffusion.flow_match import FlowMatchScheduler
from ..core.loader.config import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..models.vidu_s3_dit import ViduS3DiT, EditingPositions
from ..models.vidu_s3_moe_dit import ViduS3MoEDiT, EditingWindow
from ..models.vidu_s3_refiner import ViduS3Refiner
from ..models.vidu_s3_text_encoder import ViduS3TextEncoder
from ..models.vidu_s3_light_vae import ViduS3LightVAE
from ..models.wan_video_vae import WanVideoVAE38
from ..models.vidu_s3_kernels import video_rotary, temporal_rotary
from .vidu_s3 import (
    ViduS3AvatarPipeline, ViduS3AvatarUnit_InputImageEmbedder, ViduS3AvatarUnit_PromptEmbedder,
    model_fn_vidu_s3_refiner,
)


def editing_resolution(area, width, height):
    scale = math.sqrt(area / (width * height))
    return max(1, int(height * scale / 16)) * 16, max(1, int(width * scale / 16)) * 16


class ViduS3EditingPipeline(BasePipeline):
    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16,
                         time_division_factor=4, time_division_remainder=1)
        self.scheduler = FlowMatchScheduler("Vidu-S3")
        self.scheduler_refiner = FlowMatchScheduler("Vidu-S3")
        self.text_encoder: ViduS3TextEncoder = None
        self.dit: ViduS3DiT = None
        self.refiner_dit: ViduS3Refiner = None
        self.vae: WanVideoVAE38 = None
        self.light_vae: ViduS3LightVAE = None
        self.tokenizer = None
        self.in_iteration_models = ("dit",)
        self.in_iteration_models_refiner = ("refiner_dit",)
        self.units = [
            ViduS3EditingUnit_ShapeChecker(),
            ViduS3EditingUnit_PromptEmbedder(),
            ViduS3EditingUnit_NoiseInitializer(),
            ViduS3EditingUnit_InputVideoEmbedder(),
            ViduS3EditingUnit_ReferenceEmbedder(),
        ]
        self.model_fn = model_fn_vidu_s3_editing
        self.model_fn_refiner = model_fn_vidu_s3_refiner
        self.compilable_models = ["dit", "refiner_dit"]
        self.fps = 24

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = None,
        vram_limit: float = None,
    ):
        pipe = ViduS3EditingPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)
        pipe.text_encoder = model_pool.fetch_model("vidu_s3_text_encoder")
        pipe.dit = model_pool.fetch_model("vidu_s3_dit")
        if pipe.dit is None:
            pipe.dit = model_pool.fetch_model("vidu_s3_moe_dit")
        pipe.refiner_dit = model_pool.fetch_model("vidu_s3_refiner")
        pipe.vae = model_pool.fetch_model("wan_video_vae")
        pipe.light_vae = model_pool.fetch_model("vidu_s3_light_vae")
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            from transformers import AutoTokenizer
            pipe.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.path)
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @torch.inference_mode()
    def __call__(
        self,
        prompt="",
        video=None,
        reference_images=None,
        num_frames=None,
        height=512,
        width=512,
        seed=42,
        rand_device="cpu",
        progress_bar_cmd=tqdm,
    ):
        inputs_shared = {
            "prompt": prompt, "video": video, "reference_images": reference_images,
            "num_frames": num_frames, "height": height, "width": width,
            "seed": seed, "rand_device": rand_device, "cfg_scale": 1.0,
        }
        inputs_posi, inputs_nega = {}, {}
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        latents = self.generate_editing(inputs_shared, progress_bar_cmd)
        frames = ViduS3AvatarPipeline.refine_and_decode(self, inputs_shared, latents, progress_bar_cmd, task="editing")
        return frames

    def generate_editing(self, inputs, progress_bar_cmd):
        dit = self.dit
        dit.reset()
        if isinstance(dit, ViduS3MoEDiT):
            return self.generate_editing_moe(inputs, progress_bar_cmd)
        sigmas, timesteps = self.scheduler.set_timesteps_fn(special_case="editing")
        self.scheduler.sigmas, self.scheduler.timesteps = sigmas, timesteps
        source = inputs["source_latent"]
        grid = inputs["grid"]
        refs = inputs["reference_latents"]
        caption = dit.prepare_caption(inputs["captions"][0]["hidden"], inputs["captions"][0]["mask"], True)
        noise = inputs["noise"]
        chunks = source.shape[2]
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Editing backbone"):
            prefill = chunk == 0
            latents_chunk = model_fn_vidu_s3_editing(
                self, dit, chunk, prefill, grid, caption, source, refs, noise, sigmas, timesteps,
            )
            latents.append(latents_chunk)
        return latents

    def generate_editing_moe(self, inputs, progress_bar_cmd):
        dit = self.dit
        source = inputs["source_latent"]
        grid = inputs["grid"]
        dit.grid = grid
        refs = dit.prepare_references(inputs["reference_latents"], 2)
        dit.references = refs
        prompt = dit.prepare_caption(inputs["captions"][0]["hidden"], inputs["captions"][0]["mask"])
        dit.prompt = prompt
        noise = inputs["noise"]
        chunks = source.shape[2]
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Editing MoE backbone"):
            video = model_fn_vidu_s3_editing_moe(
                self, dit, chunk, grid, prompt, source, refs, noise,
            )
            latents.append(video)
        return latents


class ViduS3EditingUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("video", "num_frames", "height", "width"),
                         output_params=("height", "width", "num_frames", "duration", "grid"))

    def process(self, pipe, video, num_frames, height, width):
        frames = video.shape[0] if isinstance(video, torch.Tensor) else num_frames
        inference_frames = max(9, frames)
        height, width, inference_frames = pipe.check_resize_height_width(height, width, inference_frames)
        return {"height": height, "width": width, "num_frames": inference_frames, "duration": frames / 24,
                "grid": (height // 16, width // 16)}


class ViduS3EditingUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("prompt",), output_params=("captions",),
                         onload_model_names=("text_encoder",))

    def process(self, pipe, prompt):
        pipe.load_models_to_device(self.onload_model_names)
        hidden, mask = ViduS3AvatarUnit_PromptEmbedder.encode_prompt(pipe, prompt)
        return {"captions": [{"hidden": hidden, "mask": mask}]}


class ViduS3EditingUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("video", "height", "width", "num_frames"),
                         output_params=("source_latent",), onload_model_names=("vae",))

    def process(self, pipe, video, height, width, num_frames):
        pipe.load_models_to_device(self.onload_model_names)
        if not isinstance(video, torch.Tensor):
            raise ValueError("editing video must be a [T,3,H,W] or [3,T,H,W] tensor in [-1,1]")
        pixels = video.float()
        if pixels.ndim == 4:
            pixels = pixels.permute(1, 0, 2, 3).unsqueeze(0)
        pixels = F.interpolate(pixels[0], size=(height, width), mode="bilinear", align_corners=False, antialias=True)
        pixels = pixels.unsqueeze(0)
        n = pixels.shape[2]
        if n < num_frames:
            pixels = torch.cat([pixels, pixels[:, :, -1:].expand(-1, -1, num_frames - n, -1, -1)], dim=2)
        return {"source_latent": pipe.vae.encode([pixels[0].to(dtype=torch.bfloat16)], device=pipe.device).cpu()}


class ViduS3EditingUnit_ReferenceEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("reference_images", "height", "width"),
                         output_params=("reference_latents",), onload_model_names=("vae",))

    def process(self, pipe, reference_images, height, width):
        pipe.load_models_to_device(self.onload_model_names)
        refs = reference_images or ()
        if not 1 <= len(refs) <= 2:
            raise ValueError("Editing requires one or two reference images")
        ref_latents = []
        for r in refs:
            rw, rh = r.size if isinstance(r, Image.Image) else (r.shape[-1], r.shape[-2])
            r_height, r_width = editing_resolution(height * width, rw, rh)
            ref_latents.append(pipe.vae.encode([ViduS3AvatarUnit_InputImageEmbedder.load_image_tensor(pipe, r, r_height, r_width, resample=Image.BILINEAR)[0].to(dtype=torch.bfloat16)], device=pipe.device).cpu())
        return {"reference_latents": tuple(ref_latents)}


class ViduS3EditingUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed", "rand_device", "grid", "num_frames"), output_params=("noise",))

    def process(self, pipe, seed, rand_device, grid, num_frames):
        height, width = grid
        latent_frames = 1 + (num_frames - 1) // 4
        shape = (latent_frames * height * width, 48)
        noise = pipe.generate_noise(shape, seed=seed, rand_device="cpu",
                                    rand_torch_dtype=torch.float32, device="cpu", torch_dtype=torch.float32)
        return {"noise": noise}


def model_fn_vidu_s3_editing(pipe, dit, chunk, prefill, grid, caption, source, refs, noise, sigmas, timesteps):
    dit.ensure_precomputed()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else next(dit.parameters()).device
    dit.refresh_modulation_device(device)
    dtype = dit.dtype
    height, width = grid
    head_dim = dit.patch_embed[0].out_features // dit.num_heads
    source_frame = source[0, :, chunk].flatten(1).T.to(device, dtype)
    if prefill:
        ref_grids = [tuple(r.shape[2:]) for r in refs]
        reference_rope = video_rotary(ref_grids, 0, head_dim, device, mode="pow", pinned=len(refs) > 1)
        reference_segment = temporal_rotary(2, 1, head_dim, device, mode="pow", dtype=dtype)
        reference = refs[0][0, :, 0].flatten(1).T.to(device, dtype)
        if len(refs) == 2:
            reference = torch.cat((reference, refs[1][0, :, 0].flatten(1).T.to(device, dtype)))
        reference = dit.patch_embed(reference)
        caption_tokens = dit.c_embed(caption)
        conditions = []
        for block in dit.vidu_blocks:
            reference, caption_tokens, condition = block.prefill_editing(reference, caption_tokens, reference_rope, reference_segment)
            conditions.append(condition)
        dit.static_conditions = tuple(conditions)
    cache = dit.editing_cache
    sink_count = min(dit.sink_chunks, len(cache))
    source_segment = temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=dtype)
    pos = EditingPositions(
        video_rotary([(1, height, width)], len(cache), head_dim, device, mode="pow"),
        video_rotary([(len(cache) - sink_count, height, width)], sink_count, head_dim, device, mode="pow"),
        source_segment, sink_count)
    video = noise[chunk * height * width: (chunk + 1) * height * width].to(device)
    for step in range(len(dit.timesteps) - 1, 0, -1):
        s, t = dit.timesteps[step - 1], dit.timesteps[step]
        velocity, current = dit.editing_step(video.to(dtype), source_frame, step, pos, cache,
                                             cache_sink=chunk < dit.sink_chunks, write=step == 1)
        video = video + velocity * (s - t)
    cache = (*cache, current)
    if len(cache) > dit.sink_chunks + dit.window_chunks:
        cache = cache[:dit.sink_chunks] + cache[-dit.window_chunks:]
    dit.editing_cache = cache
    return video.T.reshape(1, 48, 1, height, width).contiguous()


def model_fn_vidu_s3_editing_moe(pipe, dit, chunk, grid, prompt, source, refs, noise):
    height, width = grid
    source_frame = source[:, :, chunk].unsqueeze(2).to(dit.device, torch.float32)
    chunk_noise = noise[chunk * height * width: (chunk + 1) * height * width]
    video = chunk_noise.to(dit.device).reshape(1, 1, height, width, 48).permute(0, 4, 1, 2, 3)
    window = None
    if len(dit.timesteps) > 2:
        window = EditingWindow(
            dit.editing_positions(1, height, width, len(dit.history[0])),
            dit.history, tuple({} for _ in dit.history),
        )
    for evaluation, (t, next_t) in enumerate(zip(dit.timesteps[:0:-1], dit.timesteps[-2::-1])):
        step_source = None if window is not None and evaluation > 0 else source_frame
        velocity = dit.forward_with_context(
            video, prompt, t, audio=None, source=step_source, references=refs,
            commit=next_t == 0.0, editing_window=window,
        )
        video = video + (next_t - t) * velocity
    return video.contiguous()