import hashlib
import math
from collections.abc import Callable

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
from .vidu_s3 import ViduS3AvatarUnit_InputImageEmbedder, ViduS3AvatarUnit_PromptEmbedder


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
        self.in_iteration_models_refiner = ("refiner_dit", "light_vae", "vae")
        self.units = [
            ViduS3EditingUnit_ShapeChecker(),
            ViduS3EditingUnit_PromptEmbedder(),
            ViduS3EditingUnit_NoiseInitializer(),
            ViduS3EditingUnit_InputVideoEmbedder(),
            ViduS3EditingUnit_ReferenceEmbedder(),
        ]
        self.model_fn = model_fn_vidu_s3_editing
        self.model_fn_refiner = model_fn_vidu_s3_editing_refiner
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

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        video: torch.Tensor,
        reference_images: list[Image.Image] | None = None,
        num_frames: int | None = None,
        height: int = 512,
        width: int = 512,
        seed: int = 42,
        rand_device: str = "cpu",
        progress_bar_cmd: Callable = tqdm,
    ):
        inputs_shared = {
            "prompt": prompt, "video": video, "reference_images": reference_images,
            "num_frames": num_frames, "height": height, "width": width,
            "seed": seed, "rand_device": rand_device, "cfg_scale": 1.0,
        }
        inputs_posi, inputs_nega = {}, {}
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        if isinstance(self.dit, ViduS3MoEDiT):
            latents = self.generate_editing_moe(inputs_shared, progress_bar_cmd)
        else:
            latents = self.generate_editing(inputs_shared, progress_bar_cmd)
        frames = self.refine_and_decode(inputs_shared, latents, progress_bar_cmd)
        return frames

    def refine_and_decode(self, inputs, latents, progress_bar_cmd):
        refiner = self.refiner_dit
        refiner.reset()
        light_vae = self.light_vae
        self.load_models_to_device(self.in_iteration_models_refiner)
        device = self.device
        self.scheduler_refiner.set_timesteps(special_case="refiner")
        reference = None
        start = 0
        decoded = []
        for index, window in enumerate(progress_bar_cmd(latents, desc="Refiner")):
            refined = model_fn_vidu_s3_editing_refiner(refiner, window, reference, start, inputs["seed"])
            frames = light_vae.decode_streaming_chunk(refined.to(device=device, dtype=torch.bfloat16))
            frames = frames.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous()
            if index + 1 < len(latents):
                reference = self.vae.encode([frames[-1:].permute(1, 0, 2, 3).to(dtype=torch.bfloat16)], device=self.device)
            decoded.append(frames.cpu())
            start += window.shape[2]
        light_vae.decode_streaming_finish()
        return self.vae_output_to_video(torch.cat(decoded), pattern="T C H W")

    def generate_editing(self, inputs, progress_bar_cmd):
        dit = self.dit
        dit.reset()
        self.scheduler.set_timesteps(special_case="editing")
        self.load_models_to_device(self.in_iteration_models)
        chunks = inputs["source_latent"].shape[2]
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Editing backbone"):
            prefill = chunk == 0
            source_frame, pos, height, width, device, dtype = prepare_editing_chunk(dit, chunk, prefill, self.torch_dtype, **inputs)
            noise = inputs["noise"]
            video = noise[chunk * height * width: (chunk + 1) * height * width].to(device)
            for progress_id in range(len(self.scheduler.timesteps) - 1):
                step = len(dit.timesteps) - 1 - progress_id
                velocity, current = model_fn_vidu_s3_editing(dit, video.to(dtype), source_frame, step, pos, dit.editing_cache,
                                                             chunk < dit.sink_chunks, step == 1)
                video = self.step(self.scheduler, video, progress_id, velocity)
            cache = (*dit.editing_cache, current)
            if len(cache) > dit.sink_chunks + dit.window_chunks:
                cache = cache[:dit.sink_chunks] + cache[-dit.window_chunks:]
            dit.editing_cache = cache
            latents.append(video.T.reshape(1, 48, 1, height, width).contiguous())
        return latents

    def generate_editing_moe(self, inputs, progress_bar_cmd):
        dit = self.dit
        dit.reset()
        height, width = inputs["grid"]
        dit.grid = inputs["grid"]
        dit.references = dit.prepare_references(inputs["reference_latents"], 2)
        dit.prompt = dit.prepare_caption(inputs["captions"][0]["hidden"], inputs["captions"][0]["mask"])
        chunks = inputs["source_latent"].shape[2]
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Editing MoE backbone"):
            source_frame = inputs["source_latent"][:, :, chunk].unsqueeze(2).to(self.device, torch.float32)
            chunk_noise = inputs["noise"][chunk * height * width: (chunk + 1) * height * width]
            video = chunk_noise.to(self.device).reshape(1, 1, height, width, 48).permute(0, 4, 1, 2, 3)
            window = None
            if len(dit.timesteps) > 2:
                window = EditingWindow(
                    dit.editing_positions(1, height, width, len(dit.history[0])),
                    dit.history, tuple({} for _ in dit.history),
                )
            for evaluation, (t, next_t) in enumerate(zip(dit.timesteps[:0:-1], dit.timesteps[-2::-1])):
                step_source = None if window is not None and evaluation > 0 else source_frame
                velocity = model_fn_vidu_s3_editing_moe(dit, video, dit.prompt, t, step_source, dit.references, next_t == 0.0, window)
                video = video + (next_t - t) * velocity
            latents.append(video.contiguous())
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
        return {"source_latent": pipe.vae.encode([pixels[0].to(dtype=torch.bfloat16)], device=pipe.device)}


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
            rw, rh = r.size
            r_height, r_width = editing_resolution(height * width, rw, rh)
            ref_latents.append(pipe.vae.encode([ViduS3AvatarUnit_InputImageEmbedder.load_image_tensor(pipe, r, r_height, r_width, resample=Image.BILINEAR)[0].to(dtype=torch.bfloat16)], device=pipe.device))
        return {"reference_latents": tuple(ref_latents)}


class ViduS3EditingUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed", "rand_device", "grid", "num_frames"), output_params=("noise",))

    def process(self, pipe, seed, rand_device, grid, num_frames):
        height, width = grid
        latent_frames = 1 + (num_frames - 1) // 4
        shape = (latent_frames * height * width, 48)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device, rand_torch_dtype=torch.float32,
                                    device=pipe.device, torch_dtype=torch.float32)
        return {"noise": noise}


def prepare_editing_chunk(dit, chunk, prefill, dtype, grid, source_latent, reference_latents, captions, **kwargs):
    device = kwargs["noise"].device
    dit.ensure_precomputed(device)
    height, width = grid
    head_dim = dit.patch_embed[0].out_features // dit.num_heads
    source_frame = source_latent[0, :, chunk].flatten(1).T.to(device, dtype)
    if prefill:
        caption = dit.prepare_caption(captions[0]["hidden"], captions[0]["mask"], True)
        ref_grids = [tuple(r.shape[2:]) for r in reference_latents]
        reference_rope = video_rotary(ref_grids, 0, head_dim, device, mode="pow", pinned=len(reference_latents) > 1)
        reference_segment = temporal_rotary(2, 1, head_dim, device, mode="pow", dtype=dtype)
        reference = reference_latents[0][0, :, 0].flatten(1).T.to(device, dtype)
        if len(reference_latents) == 2:
            reference = torch.cat((reference, reference_latents[1][0, :, 0].flatten(1).T.to(device, dtype)))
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
    return source_frame, pos, height, width, device, dtype


def model_fn_vidu_s3_editing(dit, video, source_frame, step, pos, cache, cache_sink, write):
    return dit.editing_step(video, source_frame, step, pos, cache, cache_sink=cache_sink, write=write)


def model_fn_vidu_s3_editing_moe(dit, video, prompt, t, source, refs, commit, window):
    return dit.forward_with_context(video, prompt, t, audio=None, source=source, references=refs,
                                    commit=commit, editing_window=window)


def model_fn_vidu_s3_editing_refiner(refiner, window, reference, start, seed):
    device = window.device
    previous = refiner.previous_lr
    first = previous is None
    prefix = int(not first)
    window_in = window if first else torch.cat((previous, window), dim=2)
    state = refiner.upscaler(window_in)
    if reference is not None:
        state[:, :, :1] = reference.to(device, state.dtype)
    new = state[:, :, prefix:]
    for offset in range(new.shape[2]):
        key = f"astra-windowed-refiner-v1:{seed}:{start + offset}".encode("ascii")
        noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
        generator = torch.Generator(device=device).manual_seed(noise_seed)
        frame = new[0, :, offset]
        noise = torch.randn(frame.shape, generator=generator, device=device, dtype=frame.dtype)
        frame.copy_(0.5 * frame + 0.5 * noise)
    positions = refiner.prepare_positions(state, None)
    velocity = refiner.forward_with_positions(state, None, positions)
    new.sub_(0.5 * velocity[:, :, prefix:].to(new.dtype))
    refiner.previous_lr = window[:, :, -1:].clone()
    refiner.next_start = start + window.shape[2]
    return new