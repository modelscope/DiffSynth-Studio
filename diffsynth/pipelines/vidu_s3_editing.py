import math
from collections.abc import Callable

import torch
from PIL import Image
from tqdm import tqdm

from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..diffusion.flow_match import FlowMatchScheduler
from ..core.loader.config import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..models.vidu_s3_dit import ViduS3EditingDiT
from ..models.vidu_s3_moe_dit import ViduS3EditingMoEDiT
from ..models.vidu_s3_kvcache import build_kv_compressor
from ..models.vidu_s3_refiner import ViduS3Refiner
from ..models.vidu_s3_text_encoder import ViduS3TextEncoder
from ..models.vidu_s3_light_vae import ViduS3LightVAE
from ..models.wan_video_vae import WanVideoVAE38
from .vidu_s3 import ViduS3AvatarUnit_InputImageEmbedder, ViduS3AvatarUnit_InputVideoEmbedder, ViduS3AvatarUnit_PromptEmbedder, decode_backbone_latents


class ViduS3EditingPipeline(BasePipeline):
    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16,
                         time_division_factor=4, time_division_remainder=1)
        self.scheduler = FlowMatchScheduler("Vidu-S3")
        self.scheduler_refiner = FlowMatchScheduler("Vidu-S3")
        self.text_encoder: ViduS3TextEncoder = None
        self.dit: ViduS3EditingDiT = None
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
            ViduS3EditingUnit_SourceVideoEmbedder(),
            ViduS3EditingUnit_ReferenceEmbedder(),
            ViduS3AvatarUnit_InputVideoEmbedder(),
            ViduS3EditingUnit_TrainingChunk(),
        ]
        self.backbone_units = [ViduS3EditingUnit_Conditioner()]
        self.refiner_units = [ViduS3EditingUnit_RefinerConditioner()]
        self.refine_units = [
            ViduS3EditingUnit_ShapeChecker(),
            ViduS3EditingUnit_SourceVideoEmbedder(),
            ViduS3EditingUnit_NoiseInitializer(),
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
        parallel_config=None,
    ):
        pipe = ViduS3EditingPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)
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
        video: list[Image.Image],
        reference_images: list[Image.Image] | None = None,
        height: int = 512,
        width: int = 512,
        seed: int = 42,
        rand_device: str = "cpu",
        progress_bar_cmd: Callable = tqdm,
        kv_compress_config: list | dict | None = None,
        use_refiner: bool = True,
    ):
        self.scheduler.set_timesteps(special_case="editing")
        inputs_shared = {
            "prompt": prompt, "video": video, "reference_images": reference_images,
            "height": height, "width": width,
            "seed": seed, "rand_device": rand_device, "cfg_scale": 1.0,
            "kv_compress_config": kv_compress_config,
        }
        inputs_posi, inputs_nega = {}, {}
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        latents = self.denoise_backbone(inputs_shared, inputs_posi, inputs_nega, progress_bar_cmd)
        if use_refiner:
            frames = self.refine_and_decode(inputs_shared, latents, progress_bar_cmd)
        else:
            frames = decode_backbone_latents(self, latents)
        return self.vae_output_to_video(frames, pattern="T C H W")

    @torch.no_grad()
    def refine_video(self, video, height=512, width=512, seed=42, rand_device="cpu", progress_bar_cmd=tqdm):
        """Upsample a video 2x with the refiner only, skipping the backbone.

        height/width are the input (LR) resolution; the output is 2x.
        """
        self.scheduler.set_timesteps(special_case="editing")
        inputs = {"video": video, "height": height, "width": width, "seed": seed,
                  "rand_device": rand_device, "tiled": True, "cfg_scale": 1.0}
        for unit in self.refine_units:
            inputs, _, _ = self.unit_runner(unit, self, inputs, {}, {})
        source = inputs["source_latent"]
        latents = [source[:, :, i:i + 1].contiguous() for i in range(source.shape[2])]
        frames = self.refine_and_decode(inputs, latents, progress_bar_cmd)
        return self.vae_output_to_video(frames, pattern="T C H W")

    def denoise_backbone(self, inputs_shared, inputs_posi, inputs_nega, progress_bar_cmd):
        self.dit.reset()
        self.dit.kv_compressor = build_kv_compressor(inputs_shared["kv_compress_config"], self.parallel_config)
        self.load_models_to_device(self.in_iteration_models)
        timesteps = self.scheduler.timesteps
        self.dit.precompute(self.scheduler.sigmas.flip(0), inputs_shared["noise"].device, self.torch_dtype)
        inputs_shared["chunk_id"] = 0
        latents = []
        for chunk_id in progress_bar_cmd(range(inputs_shared["source_latent"].shape[2]), desc="Editing backbone"):
            inputs_shared["chunk_id"] = chunk_id
            for unit in self.backbone_units:
                inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
            video = inputs_shared["chunk_video"]
            for progress_id, timestep in enumerate(timesteps[:-1]):
                write = progress_id == len(timesteps) - 2
                velocity = self.model_fn(self.dit, video.to(self.torch_dtype), timestep, write=write, **inputs_shared)
                video = self.step(self.scheduler, video, progress_id, velocity)
            latents.append(video.contiguous())
        self.dit.reset()
        return latents

    def refine_and_decode(self, inputs, latents, progress_bar_cmd):
        self.refiner_dit.reset()
        self.load_models_to_device(self.in_iteration_models_refiner)
        self.scheduler_refiner.set_timesteps(special_case="refiner")
        inputs.update(reference=None, last_frame=None, latents=latents)
        decoded = []
        for index in progress_bar_cmd(range(len(latents)), desc="Refiner"):
            inputs.update(refiner_index=index)
            for unit in self.refiner_units:
                inputs, _, _ = self.unit_runner(unit, self, inputs, {}, {})
            refined = self.model_fn_refiner(self.refiner_dit, **inputs)
            frames = self.light_vae.decode_streaming_chunk(refined.to(dtype=self.torch_dtype))
            frames = frames.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous()
            inputs["last_frame"] = frames[-1:] if index + 1 < len(latents) else None
            decoded.append(frames.cpu())
        self.light_vae.decode_streaming_finish()
        return torch.cat(decoded)

class ViduS3EditingUnit_Conditioner(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("chunk_id", "noise", "grid", "source_latent", "reference_latents", "captions"),
            output_params=("chunk_video", "source_frame"),
            onload_model_names=("dit",),
        )

    def process(self, pipe, chunk_id, noise, grid, source_latent, reference_latents, captions):
        pipe.load_models_to_device(self.onload_model_names)
        height, width = grid

        # Static conditions
        if pipe.dit.conditions is None:
            self.prepare_conditions(pipe, reference_latents, captions, noise.device)

        # Video and source
        video = noise[chunk_id * height * width: (chunk_id + 1) * height * width].to(noise.device) \
            .reshape(1, 1, height, width, 48).permute(0, 4, 1, 2, 3)
        source_frame = source_latent[:, :, chunk_id].unsqueeze(2).to(noise.device, pipe.torch_dtype)
        return {"chunk_video": video, "source_frame": source_frame}

    @staticmethod
    def prepare_conditions(pipe, reference_latents, captions, device):
        references = tuple(ref.to(pipe.torch_dtype) for ref in reference_latents)
        pipe.dit.prefill(references, captions[0]["hidden"], device, pipe.torch_dtype)


class ViduS3EditingUnit_RefinerConditioner(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("refiner_index", "reference", "last_frame", "latents"),
            output_params=("reference", "window_in", "first", "start"),
            onload_model_names=("refiner_dit", "light_vae", "vae"),
        )

    def process(self, pipe, refiner_index, reference, last_frame, latents):
        pipe.load_models_to_device(self.onload_model_names)
        window = latents[refiner_index]
        first = pipe.refiner_dit.previous_lr is None

        # Window
        window_in = window if first else torch.cat((pipe.refiner_dit.previous_lr, window), dim=2)
        pipe.refiner_dit.previous_lr = window[:, :, -1:].clone()

        # Reference
        if last_frame is not None:
            reference = pipe.vae.encode([last_frame.permute(1, 0, 2, 3).to(dtype=pipe.torch_dtype)], device=pipe.device)
        return {"reference": reference, "window_in": window_in, "first": first,
                "start": sum(w.shape[2] for w in latents[:refiner_index])}


class ViduS3EditingUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("video", "height", "width"),
                         output_params=("height", "width", "num_frames", "duration", "grid"))

    def process(self, pipe, video, height, width):
        frames = (len(video) - 1) // 4 * 4 + 1
        height, width, inference_frames = pipe.check_resize_height_width(height, width, frames)
        return {"height": height, "width": width, "num_frames": inference_frames, "duration": frames / 24,
                "grid": (height // 16, width // 16)}


class ViduS3EditingUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("prompt",), output_params=("captions",),
                         onload_model_names=("text_encoder",))

    def process(self, pipe, prompt):
        pipe.load_models_to_device(self.onload_model_names)
        return {"captions": [{"hidden": ViduS3AvatarUnit_PromptEmbedder.encode_prompt(pipe, prompt)}]}


class ViduS3EditingUnit_SourceVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("video", "height", "width", "num_frames", "tiled"),
                         output_params=("source_latent",), onload_model_names=("vae",))

    def process(self, pipe, video, height, width, num_frames, tiled=None):
        pipe.load_models_to_device(self.onload_model_names)
        frames = [frame.convert("RGB").resize((width, height), Image.BICUBIC) for frame in video[:num_frames]]
        pixels = pipe.preprocess_video(frames, torch_dtype=torch.float32, device=pipe.device)
        latent = pipe.vae.encode([pixels[0].to(dtype=torch.bfloat16)], device=pipe.device, tiled=bool(tiled))
        return {"source_latent": latent.to(pipe.device) if tiled else latent}


class ViduS3EditingUnit_ReferenceEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("reference_images", "source_latent", "height", "width"),
                         output_params=("reference_latents",), onload_model_names=("vae",))

    @staticmethod
    def editing_resolution(area, width, height):
        scale = math.sqrt(area / (width * height))
        return max(1, int(height * scale / 16)) * 16, max(1, int(width * scale / 16)) * 16

    def process(self, pipe, reference_images, source_latent, height, width):
        pipe.load_models_to_device(self.onload_model_names)
        refs = reference_images or ()
        if len(refs) > 2:
            raise ValueError("Editing supports up to two reference images")
        if not refs:
            return {"reference_latents": (source_latent[:, :, :1],)}
        ref_latents = []
        for r in refs:
            rw, rh = r.size
            r_height, r_width = self.editing_resolution(height * width, rw, rh)
            ref_latents.append(pipe.vae.encode([ViduS3AvatarUnit_InputImageEmbedder.load_image_tensor(pipe, r, r_height, r_width, resample=Image.BILINEAR)[0].to(dtype=torch.bfloat16)], device=pipe.device))
        return {"reference_latents": tuple(ref_latents)}


class ViduS3EditingUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed", "rand_device", "grid", "num_frames"),
                         output_params=("noise", "refiner_noise"))

    def process(self, pipe, seed, rand_device, grid, num_frames):
        if pipe.scheduler.training:
            return {}
        height, width = grid
        latent_frames = 1 + (num_frames - 1) // 4
        shape = (latent_frames * height * width, 48)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device, torch_dtype=torch.float32)
        refiner_shape = (latent_frames, 48, height * 2, width * 2)
        refiner_noise = pipe.generate_noise(refiner_shape, seed=seed, rand_device=noise.device, torch_dtype=torch.float32)
        return {"noise": noise, "refiner_noise": refiner_noise}


class ViduS3EditingUnit_TrainingChunk(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("clip_latents", "source_latent", "reference_latents", "captions", "enable_grad_on_past_chunks",
                          "use_gradient_checkpointing", "use_gradient_checkpointing_offload"),
            output_params=("input_latents", "source_frame"),
            onload_model_names=("dit",),
        )

    def process(self, pipe, clip_latents, source_latent, reference_latents, captions, enable_grad_on_past_chunks=False,
                use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        if not pipe.scheduler.training:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        dit = pipe.dit
        k = torch.randint(0, min(clip_latents.shape[2], source_latent.shape[2]), (1,)).item()
        dit.reset()
        dit.kv_compressor = None
        with torch.no_grad():
            dit.precompute(pipe.scheduler.sigmas.flip(0), source_latent.device, pipe.torch_dtype)
        ViduS3EditingUnit_Conditioner.prepare_conditions(pipe, reference_latents, captions, source_latent.device)
        with torch.set_grad_enabled(bool(enable_grad_on_past_chunks)):
            # Editing writes every chunk, including the sink, on the last denoising step.
            timestep = pipe.scheduler.timesteps[-2]
            for j in range(k):
                latents = clip_latents[:, :, j:j + 1]
                latents = pipe.scheduler.add_noise(latents, torch.randn_like(latents), timestep)
                pipe.model_fn(
                    dit, latents, timestep, write=True, source_frame=source_latent[:, :, j:j + 1],
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                )
        return {"input_latents": clip_latents[:, :, k:k + 1].contiguous(), "source_frame": source_latent[:, :, k:k + 1]}


def model_fn_vidu_s3_editing(
    dit,
    latents,
    timestep,
    write=False,
    source_frame=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs,
):
    step = (dit.adaln_timesteps - timestep).abs().argmin(keepdim=True)
    if isinstance(dit, ViduS3EditingMoEDiT):
        return dit(latents, source_frame, step, commit=write)
    return dit(latents, source_frame, step, commit=write,
               use_gradient_checkpointing=use_gradient_checkpointing,
               use_gradient_checkpointing_offload=use_gradient_checkpointing_offload)


def model_fn_vidu_s3_editing_refiner(refiner, window_in, reference, start, first, refiner_noise, **kwargs):
    prefix = int(not first)

    # Upscale and restore the reference frame
    state = refiner.upscaler(window_in)
    if reference is not None:
        state[:, :, :1] = reference.to(window_in.device, state.dtype)
    new = state[:, :, prefix:]

    # Re-noise every new frame to t=0.5
    for offset in range(new.shape[2]):
        frame = new[0, :, offset]
        frame.copy_(0.5 * frame + 0.5 * refiner_noise[start + offset])

    # Refine
    positions = refiner.prepare_positions(state, None)
    velocity = refiner.forward_with_positions(state, None, positions)
    new.sub_(0.5 * velocity[:, :, prefix:].to(new.dtype))
    return new
