import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm

from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..diffusion.flow_match import FlowMatchScheduler
from ..core.loader.config import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..models.vidu_s3_dit import ViduS3AvatarDiT
from ..models.vidu_s3_moe_dit import ViduS3AvatarMoEDiT
from ..models.vidu_s3_kvcache import build_kv_compressor, kv_tokens
from ..models.vidu_s3_refiner import ViduS3Refiner
from ..models.vidu_s3_text_encoder import ViduS3TextEncoder
from ..models.vidu_s3_wav2vec import ViduS3Wav2Vec
from ..models.vidu_s3_audio_vae import ViduS3AudioVAE
from ..models.vidu_s3_light_vae import ViduS3LightVAE
from ..models.wan_video_vae import WanVideoVAE38
from ..models.vidu_s3_kernels import video_rotary, temporal_rotary
from ..utils.data.audio import convert_to_stereo, resample_waveform


HEAD_SECONDS = 1 / 6
AUDIO_SAMPLE_RATE = 48000
CHUNK_SAMPLES = 24000
CHUNK_TOKENS = 25
AUDIO_LATENT_CHANNELS = 64
BODY_FRAMES = 3


class ViduS3AvatarPipeline(BasePipeline):
    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16,
                         time_division_factor=4, time_division_remainder=1)
        self.scheduler = FlowMatchScheduler("Vidu-S3")
        self.scheduler_refiner = FlowMatchScheduler("Vidu-S3")
        self.text_encoder: ViduS3TextEncoder = None
        self.dit: ViduS3AvatarDiT = None
        self.refiner_dit: ViduS3Refiner = None
        self.vae: WanVideoVAE38 = None
        self.light_vae: ViduS3LightVAE = None
        self.audio_vae: ViduS3AudioVAE = None
        self.wav2vec: ViduS3Wav2Vec = None
        self.tokenizer = None
        self.in_iteration_models = ("dit",)
        self.in_iteration_models_refiner = ("refiner_dit", "light_vae", "vae")
        self.units = [
            ViduS3AvatarUnit_ShapeChecker(),
            ViduS3AvatarUnit_PromptEmbedder(),
            ViduS3AvatarUnit_NoiseInitializer(),
            ViduS3AvatarUnit_InputImageEmbedder(),
            ViduS3AvatarUnit_InputVideoEmbedder(),
            ViduS3AvatarUnit_ContextVideoEmbedder(),
            ViduS3AvatarUnit_InputAudioEmbedder(),
            ViduS3AvatarUnit_TrainingChunk(),
        ]
        self.backbone_units = [ViduS3AvatarUnit_MoEConditioner(), ViduS3AvatarUnit_DenseConditioner()]
        self.refiner_units = [ViduS3AvatarUnit_RefinerConditioner()]
        self.refine_units = [
            ViduS3AvatarUnit_ShapeChecker(),
            ViduS3AvatarUnit_RefineVideoEmbedder(),
            ViduS3AvatarUnit_InputImageEmbedder(),
            ViduS3AvatarUnit_InputAudioEmbedder(),
            ViduS3AvatarUnit_NoiseInitializer(),
        ]
        self.model_fn = model_fn_vidu_s3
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
        parallel_config=None,
    ):
        pipe = ViduS3AvatarPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)
        pipe.text_encoder = model_pool.fetch_model("vidu_s3_text_encoder")
        pipe.dit = model_pool.fetch_model("vidu_s3_dit")
        if pipe.dit is None:
            pipe.dit = model_pool.fetch_model("vidu_s3_moe_dit")
        pipe.refiner_dit = model_pool.fetch_model("vidu_s3_refiner")
        pipe.vae = model_pool.fetch_model("wan_video_vae")
        pipe.light_vae = model_pool.fetch_model("vidu_s3_light_vae")
        pipe.audio_vae = model_pool.fetch_model("vidu_s3_audio_vae")
        pipe.wav2vec = model_pool.fetch_model("vidu_s3_wav2vec")
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            from transformers import AutoTokenizer
            pipe.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.path)
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        prompts: list[str],
        time_ranges: list[list[float]],
        first_frame: Image.Image,
        audio: torch.Tensor,
        audio_sample_rate: int = AUDIO_SAMPLE_RATE,
        references: list[list[Image.Image]] | None = None,
        reference_time_ranges: list[list[float]] | None = None,
        duration: float = 10,
        height: int = 512,
        width: int = 512,
        seed: int = 42,
        rand_device: str = "cpu",
        progress_bar_cmd: Callable = tqdm,
        kv_compress_config: list | dict | None = None,
        context_video: list[Image.Image] | None = None,
        use_refiner: bool = True,
    ):
        self.scheduler.set_timesteps(special_case="avatar")
        inputs_shared = {
            "prompts": prompts, "time_ranges": time_ranges, "first_frame": first_frame,
            "audio": (audio, audio_sample_rate),
            "references": references, "reference_time_ranges": reference_time_ranges, "duration": duration,
            "height": height, "width": width, "seed": seed,
            "rand_device": rand_device, "cfg_scale": 1.0,
            "kv_compress_config": kv_compress_config, "context_video": context_video,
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
    def refine_video(
        self,
        video,
        height=512,
        width=512,
        first_frame=None,
        audio: torch.Tensor | None = None,
        audio_sample_rate: int = AUDIO_SAMPLE_RATE,
        seed=42,
        rand_device="cpu",
        progress_bar_cmd=tqdm,
    ):
        """Upsample a video 2x with the refiner only, skipping the backbone.

        height/width are the input (LR) resolution; the output is 2x.
        first_frame anchors the first refined window; when None every frame,
        including the first, is refined.
        """
        self.scheduler.set_timesteps(special_case="avatar")
        num_frames = 1 + ((len(video) - 1) // 12) * 12
        duration = (num_frames - 1) / 24
        if audio is None:
            audio_sample_rate = AUDIO_SAMPLE_RATE
            audio = torch.zeros(1, 2, round(duration * AUDIO_SAMPLE_RATE))
        inputs = {"video": video, "first_frame": first_frame,
                  "references": None, "reference_time_ranges": None,
                  "audio": (audio, audio_sample_rate),
                  "duration": duration, "height": height, "width": width, "seed": seed,
                  "rand_device": rand_device, "cfg_scale": 1.0}
        for unit in self.refine_units:
            inputs, _, _ = self.unit_runner(unit, self, inputs, {}, {})
        frames = self.refine_and_decode(inputs, inputs["latents"], progress_bar_cmd)
        return self.vae_output_to_video(frames, pattern="T C H W")

    def denoise_backbone(self, inputs_shared, inputs_posi, inputs_nega, progress_bar_cmd):
        self.dit.reset()
        self.dit.kv_compressor = build_kv_compressor(inputs_shared["kv_compress_config"], self.parallel_config)
        self.load_models_to_device(self.in_iteration_models)
        timesteps = self.scheduler.timesteps
        self.dit.precompute(self.scheduler.sigmas.flip(0), inputs_shared["noise"].device, self.torch_dtype)
        inputs_shared["chunk_id"] = 0
        latents = []
        for chunk_id in progress_bar_cmd(range(1 + round(inputs_shared["duration"] * 2)), desc="Avatar backbone"):
            inputs_shared["chunk_id"] = chunk_id
            for unit in self.backbone_units:
                inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
            video = inputs_shared["chunk_video"]
            if chunk_id == 0:
                self.model_fn(self.dit, video, timesteps[-1], write=True, **inputs_shared)
            else:
                clean_sink = chunk_id <= (self.dit.sink_frames - 1) // BODY_FRAMES
                for progress_id, timestep in enumerate(timesteps[:-1]):
                    write = progress_id == len(timesteps) - 2 and not clean_sink
                    velocity = self.model_fn(self.dit, video.to(self.torch_dtype), timestep, write=write, **inputs_shared)
                    video = self.step(self.scheduler, video, progress_id, velocity)
                if clean_sink:
                    self.model_fn(self.dit, video.to(self.torch_dtype), timesteps[-1], write=True, **inputs_shared)
            latents.append(video.contiguous())
        self.dit.reset()
        return latents

    def refine_and_decode(self, inputs, latents, progress_bar_cmd):
        self.refiner_dit.reset()
        self.load_models_to_device(self.in_iteration_models_refiner)
        self.scheduler_refiner.set_timesteps(special_case="refiner")
        inputs.update(latents=latents, last_frame=None)
        decoded = []
        for index in progress_bar_cmd(range(len(latents) - 1), desc="Refiner"):
            inputs.update(refiner_index=index)
            for unit in self.refiner_units:
                inputs, _, _ = self.unit_runner(unit, self, inputs, {}, {})
            refined = self.model_fn_refiner(self.refiner_dit, **inputs)
            frames = self.light_vae.decode_streaming_chunk(refined.to(dtype=self.torch_dtype))
            frames = frames.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous()
            inputs["last_frame"] = frames[-1:] if index + 2 < len(latents) else None
            decoded.append(frames.cpu())
        self.light_vae.decode_streaming_finish()
        return torch.cat(decoded)


class ViduS3AvatarUnit_DenseConditioner(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("chunk_id", "noise", "grid", "captions", "audio_ref", "speech_cond", "reference_segments", "head_latent", "context_latents"),
            output_params=("chunk_video", "conditions", "video_rope", "history_rope"),
            onload_model_names=("dit",),
        )

    def process(self, pipe, chunk_id, noise, grid, captions, audio_ref, speech_cond, reference_segments, head_latent, context_latents=None):
        if not isinstance(pipe.dit, ViduS3AvatarDiT):
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        frames = 1 if chunk_id == 0 else BODY_FRAMES
        height, width = grid

        # Video
        if chunk_id == 0:
            video = head_latent
        else:
            start = (chunk_id - 1) * frames * height * width
            video = noise[start:start + frames * height * width].to(noise.device, pipe.torch_dtype).float() \
                .reshape(1, frames, height, width, 48).permute(0, 4, 1, 2, 3)

        conditions = self.prepare_conditions(pipe, chunk_id, grid, captions, audio_ref, speech_cond, reference_segments, context_latents)
        return {"chunk_video": video, **conditions}

    @staticmethod
    def prepare_conditions(pipe, chunk_id, grid, captions, audio_ref, speech_cond, reference_segments=(), context_latents=None,
                           use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        frames = 1 if chunk_id == 0 else BODY_FRAMES
        height, width = grid
        head_dim = pipe.dit.patch_embed[0].out_features // pipe.dit.num_heads
        device = audio_ref.device

        # Caption and audio
        prompt_time = max(0, chunk_id - 1) * 0.5
        caption = captions[max((i for i, seg in enumerate(captions) if seg["start"] <= prompt_time), default=0)]["hidden"]
        audio_ref, speech_cond = slice_audio_chunk(audio_ref, speech_cond, chunk_id)
        dac, speech = audio_ref[0].T, speech_cond[0].T
        audio = torch.cat((dac, speech), dim=-1)

        # Reference
        segment = next((s for s in reference_segments if s["start"] <= prompt_time < s["end"]), None)
        reference_latents = segment["latents"] if segment else ()
        ref_grids = [tuple(ref.shape[2:]) for ref in reference_latents]
        ref_tensors = [ref[0, :, 0].flatten(1).T.to(device, pipe.torch_dtype) for ref in reference_latents]
        ref_rope = video_rotary(ref_grids, 0, head_dim, device, mode="exp2", pinned=True) if ref_grids else None
        reference_ids = torch.tensor([i for i, shape in enumerate(ref_grids, 1) for _ in range(math.prod(shape))],
                                     device=device, dtype=torch.long)

        # RoPE
        history_frames = sum(kv_tokens(p[0], 0) for p in pipe.dit.history) // (height * width)
        history_audio = sum(kv_tokens(p[0], 2) for p in pipe.dit.history)
        history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, device, mode="exp2")
        video_rope = video_rotary([(frames, height, width)], history_frames, head_dim, device, mode="exp2")
        audio_rope = temporal_rotary(history_audio, len(dac), head_dim // 4, device, mode="exp2",
                                     interpolation=pipe.dit.rope_interpolate_factor)
        audio_history_rope = temporal_rotary(0, history_audio, head_dim // 4, device, mode="exp2",
                                             interpolation=pipe.dit.rope_interpolate_factor)

        # Slice by absolute chunk index, but share the current video's rolling RoPE.
        context = None
        if context_latents is not None and chunk_id > 0:
            chunk = ViduS3AvatarUnit_TrainingChunk.body_slice(context_latents, chunk_id)
            context = chunk[0].permute(1, 2, 3, 0).flatten(0, 2).to(device, pipe.torch_dtype)

        # Conditions
        conditions = pipe.dit.prepare_conditions(
            caption, audio, torch.cat(ref_tensors) if ref_tensors else None,
            audio_rope, audio_history_rope, ref_rope, reference_ids, context, video_rope,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        return {"conditions": conditions, "video_rope": video_rope, "history_rope": history_rope}


class ViduS3AvatarUnit_MoEConditioner(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("chunk_id", "noise", "grid", "captions", "audio_ref", "speech_cond", "reference_segments", "head_latent"),
            output_params=("chunk_video", "prompt", "audio", "refs"),
        )

    def process(self, pipe, chunk_id, noise, grid, captions, audio_ref, speech_cond, reference_segments, head_latent):
        if not isinstance(pipe.dit, ViduS3AvatarMoEDiT):
            return {}
        frames = 1 if chunk_id == 0 else BODY_FRAMES
        height, width = grid

        # Video
        if chunk_id == 0:
            video = head_latent
        else:
            start = (chunk_id - 1) * frames * height * width
            video = noise[start:start + frames * height * width].to(noise.device) \
                .reshape(1, frames, height, width, 48).permute(0, 4, 1, 2, 3)

        # Conditions
        prompt_time = max(0, chunk_id - 1) * 0.5
        segment = next((s for s in reference_segments if s["start"] <= prompt_time < s["end"]), None)
        reference_latents = segment["latents"] if segment else ()
        refs = tuple(ref.to(pipe.torch_dtype) for ref in reference_latents)
        prompt = captions[max((i for i, seg in enumerate(captions) if seg["start"] <= prompt_time), default=0)]["hidden"]
        audio = torch.cat(slice_audio_chunk(audio_ref, speech_cond, chunk_id), dim=1)
        return {"chunk_video": video, "prompt": prompt, "audio": audio, "refs": refs}


class ViduS3AvatarUnit_RefinerConditioner(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("refiner_index", "audio_ref", "latents", "hr_reference", "last_frame"),
            output_params=("window_in", "audio", "first", "start", "reference"),
            onload_model_names=("refiner_dit", "light_vae", "vae"),
        )

    def process(self, pipe, refiner_index, audio_ref, latents, hr_reference, last_frame):
        pipe.load_models_to_device(self.onload_model_names)
        windows = [torch.cat(latents[:2], dim=2), *latents[2:]]
        window = windows[refiner_index]
        first = pipe.refiner_dit.previous_lr is None

        # Audio
        audio_start = 8 + refiner_index * 25
        dac = audio_ref[..., audio_start:audio_start + 25].to(window.device, torch.bfloat16)
        audio = dac if pipe.refiner_dit.dac_tail is None else torch.cat((pipe.refiner_dit.dac_tail, dac), dim=-1)

        # Window
        window_in = window if first else torch.cat((pipe.refiner_dit.previous_lr, window), dim=2)
        pipe.refiner_dit.previous_lr = window[:, :, -1:].clone()
        pipe.refiner_dit.dac_tail = dac[..., -2:].clone()

        # Reference
        reference = hr_reference if last_frame is None else pipe.vae.encode(
            [last_frame.permute(1, 0, 2, 3).to(dtype=pipe.torch_dtype)], device=pipe.device)
        return {"window_in": window_in, "audio": audio, "first": first, "reference": reference,
                "start": sum(w.shape[2] for w in windows[:refiner_index])}


class ViduS3AvatarUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("duration", "height", "width"),
                         output_params=("height", "width", "duration", "grid"))

    def process(self, pipe, duration, height, width):
        if abs(duration * 2 - round(duration * 2)) > 1e-6 or duration < 1:
            raise ValueError("avatar duration must be >=1s in 0.5s steps")
        height, width = pipe.check_resize_height_width(height, width)
        return {"height": height, "width": width, "duration": duration,
                "grid": (height // 16, width // 16)}


class ViduS3AvatarUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("prompts", "time_ranges", "duration"), output_params=("captions",),
                         onload_model_names=("text_encoder",))

    @staticmethod
    def build_segments(prompts, time_ranges, duration=None):
        if len(prompts) != len(time_ranges):
            raise ValueError("prompts and time_ranges must have the same length")
        segments = [(float(s), float(e), t) for t, (s, e) in zip(prompts, time_ranges)]
        segments.sort(key=lambda s: s[0])
        previous_end = None
        for index, (start, end, _) in enumerate(segments):
            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError(f"prompt timeline item {index} has non-finite times")
            if start < 0 or end <= start:
                raise ValueError(f"prompt timeline item {index} has invalid range [{start}, {end}]")
            if previous_end is not None and start < previous_end - 1e-6:
                raise ValueError(f"prompt timeline item {index} overlaps the previous segment")
            previous_end = end
        if duration is not None:
            segments = [s for s in segments if s[0] < duration]
            if segments:
                segments[-1] = (segments[-1][0], duration, segments[-1][2])
        return segments

    @staticmethod
    def encode_prompt(pipe, prompt, max_length=4096):
        batch = pipe.tokenizer([prompt], truncation=True, max_length=max_length, padding=False, return_tensors="pt")
        device = pipe.device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        hidden = pipe.text_encoder(input_ids, attention_mask)
        if hidden.ndim == 3 and hidden.shape[0] == 1:
            hidden = hidden[0]
        if attention_mask.ndim == 2 and attention_mask.shape[0] == 1:
            attention_mask = attention_mask[0]
        hidden = hidden[attention_mask.to(device=hidden.device, dtype=torch.bool)]
        if not len(hidden):
            raise ValueError("prompt must contain unmasked embeddings")
        return hidden

    def process(self, pipe, prompts, time_ranges, duration):
        pipe.load_models_to_device(self.onload_model_names)
        segments = self.build_segments(prompts, time_ranges, duration)
        captions = []
        for start, end, text in segments:
            captions.append({"start": start, "end": end, "hidden": self.encode_prompt(pipe, text)})
        return {"captions": captions}


class ViduS3AvatarUnit_InputImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("first_frame", "references", "reference_time_ranges", "height", "width", "duration"),
            output_params=("head_latent", "hr_reference", "reference_segments"),
            onload_model_names=("vae",))

    @staticmethod
    def load_image_tensor(pipe, image, height, width, resample=Image.BICUBIC):
        if not isinstance(image, Image.Image):
            raise TypeError("load_image_tensor expects a PIL.Image.Image")
        image = ImageOps.exif_transpose(image)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        image = image.convert("RGB").resize((width, height), resample)
        tensor = pipe.preprocess_image(image, torch_dtype=torch.float32, device=pipe.device)
        return tensor.unsqueeze(2)

    def process(self, pipe, first_frame, references, reference_time_ranges, height, width, duration):
        pipe.load_models_to_device(self.onload_model_names)
        if first_frame is None:
            return {"head_latent": None, "hr_reference": None, "reference_segments": []}
        pixels = self.load_image_tensor(pipe, first_frame, height, width)
        hr_pixels = self.load_image_tensor(pipe, first_frame, 2 * height, 2 * width)
        head_latent = pipe.vae.encode([pixels[0].to(dtype=pipe.torch_dtype)], device=pipe.device)
        hr_reference = pipe.vae.encode([hr_pixels[0].to(dtype=pipe.torch_dtype)], device=pipe.device)
        references = references or []
        if reference_time_ranges is None:
            reference_time_ranges = [[0, duration]] if len(references) == 1 else []
        if len(references) != len(reference_time_ranges):
            raise ValueError("references and reference_time_ranges must have the same length")
        segments = []
        for images, (start, end) in zip(references, reference_time_ranges):
            if start >= duration:
                continue
            if len(images) > 3:
                raise ValueError("Avatar supports up to three reference images per segment")
            latents = []
            for image in images:
                scale = math.sqrt(height * width / (image.width * image.height))
                size = (max(1, round(image.height * scale / 16)) * 16, max(1, round(image.width * scale / 16)) * 16)
                pixels = self.load_image_tensor(pipe, image, *size)[0].to(dtype=pipe.torch_dtype)
                latents.append(pipe.vae.encode([pixels], device=pipe.device))
            segments.append({"start": start, "end": min(end, duration), "latents": tuple(latents)})
        reference_segments = sorted(segments, key=lambda s: s["start"])
        return {"head_latent": head_latent, "hr_reference": hr_reference, "reference_segments": reference_segments}


class ViduS3AvatarUnit_RefineVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("video", "height", "width"), output_params=("latents",),
                         onload_model_names=("vae",))

    def process(self, pipe, video, height, width):
        pipe.load_models_to_device(self.onload_model_names)
        num_frames = 1 + ((len(video) - 1) // 12) * 12
        _, _, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        frames = [f.convert("RGB").resize((width, height), Image.BICUBIC) for f in video[:num_frames]]
        pixels = pipe.preprocess_video(frames, torch_dtype=torch.float32, device=pipe.device)
        latent = pipe.vae.encode([pixels[0].to(dtype=pipe.torch_dtype)], device=pipe.device, tiled=True).to(pipe.device)
        latents = [latent[:, :, :1]] + [latent[:, :, 1 + 3 * i:4 + 3 * i].contiguous() for i in range((latent.shape[2] - 1) // 3)]
        return {"latents": latents}


class ViduS3AvatarUnit_InputAudioEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("audio", "duration"), output_params=("audio_ref", "speech_cond"),
                         onload_model_names=("audio_vae", "wav2vec"))

    def encode_audio_chunks(self, audio_vae, waveform, token_boundaries, overlap_tokens=0):
        stride = audio_vae.downsampling_ratio
        pieces = []
        for start, stop in zip(token_boundaries, token_boundaries[1:]):
            left = max(0, (start - overlap_tokens) * stride)
            right = min(waveform.shape[-1], (stop + overlap_tokens) * stride)
            latent = audio_vae.encode(waveform[..., left:right])
            drop = start - left // stride
            pieces.append(latent[..., drop:drop + stop - start])
        return torch.cat(pieces, dim=2)

    def fit_audio(self, audio, duration):
        if audio.ndim != 3 or audio.shape[0] != 1:
            raise ValueError(f"audio must be [1, C, T], got {tuple(audio.shape)}")
        audio = convert_to_stereo(audio)
        target = max(1, int(duration * AUDIO_SAMPLE_RATE))
        target = -(-target // CHUNK_SAMPLES) * CHUNK_SAMPLES
        audio = audio.clamp(-1, 1)[..., :target]
        return F.pad(audio, (0, max(0, target - audio.shape[-1])))

    def build_avatar_audio(self, audio, duration, audio_vae, wav2vec, device):
        body = self.fit_audio(audio, duration)
        head = body.new_zeros(1, body.shape[1], round(AUDIO_SAMPLE_RATE * HEAD_SECONDS))
        boundaries = range(0, body.shape[-1] // 960 + 1, CHUNK_TOKENS)
        latents = torch.cat(
            [audio_vae.encode(head), self.encode_audio_chunks(audio_vae, body, boundaries, overlap_tokens=5)], dim=2)
        speech = wav2vec.encode(torch.cat([head, body], dim=-1)).transpose(1, 2)
        if latents.shape[-1] != speech.shape[-1]:
            raise ValueError(f"audio condition length mismatch: {latents.shape[-1]} != {speech.shape[-1]}")
        return torch.cat([latents.to(device), speech.to(device)], dim=1)

    def process(self, pipe, audio, duration):
        if audio is None or audio[0] is None:
            raise ValueError("avatar requires driving audio")
        pipe.load_models_to_device(self.onload_model_names)
        waveform, sample_rate = audio
        audio = resample_waveform(waveform.float(), sample_rate, AUDIO_SAMPLE_RATE)
        audio = audio.unsqueeze(0) if audio.ndim == 2 else audio
        features = self.build_avatar_audio(audio, duration, pipe.audio_vae, pipe.wav2vec, pipe.device)
        audio_ref, speech_cond = features[:, :AUDIO_LATENT_CHANNELS], features[:, AUDIO_LATENT_CHANNELS:]
        if audio_ref.ndim != 3 or speech_cond.ndim != 3 or audio_ref.shape[0] != 1 or speech_cond.shape[0] != 1 \
                or audio_ref.shape[-1] != speech_cond.shape[-1]:
            raise ValueError("Avatar requires aligned DAC and Wav2Vec features shaped [1,C,T]")
        return {"audio_ref": audio_ref.to(pipe.torch_dtype), "speech_cond": speech_cond.to(pipe.torch_dtype)}


class ViduS3AvatarUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed", "rand_device", "grid", "duration"),
                         output_params=("noise", "refiner_noise"))

    def process(self, pipe, seed, rand_device, grid, duration):
        if pipe.scheduler.training:
            return {}
        height, width = grid
        n_decode = round(duration * 2)
        shape = (n_decode * BODY_FRAMES * height * width, 48)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device, torch_dtype=torch.float32)
        refiner_shape = (1 + n_decode * BODY_FRAMES, 48, height * 2, width * 2)
        refiner_noise = pipe.generate_noise(refiner_shape, seed=seed, rand_device=noise.device, torch_dtype=torch.float32)
        return {"noise": noise, "refiner_noise": refiner_noise}


class ViduS3AvatarUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_video", "height", "width"),
            output_params=("clip_latents",),
            onload_model_names=("vae",),
        )

    @staticmethod
    def encode_video(pipe, video, height, width):
        frames = [frame.convert("RGB").resize((width, height), Image.BICUBIC) for frame in video]
        pixels = pipe.preprocess_video(frames, torch_dtype=torch.float32, device=pipe.device)
        return pipe.vae.encode([pixels[0].to(dtype=pipe.torch_dtype)], device=pipe.device, tiled=False).to(pipe.device)

    def process(self, pipe, input_video, height, width):
        if not pipe.scheduler.training:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        return {"clip_latents": self.encode_video(pipe, input_video, height, width)}


class ViduS3AvatarUnit_ContextVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("context_video", "height", "width", "duration"),
            output_params=("context_latents",),
            onload_model_names=("vae",),
        )

    def process(self, pipe, context_video, height, width, duration):
        if context_video is None:
            return {}
        if isinstance(pipe.dit, ViduS3AvatarMoEDiT):
            raise ValueError("context_video is only supported by Avatar-Mini.")
        num_frames = 1 + round(duration * pipe.fps)
        context_video = context_video[:num_frames]
        if len(context_video) < num_frames:
            context_video = context_video + [Image.new("RGB", (width, height), (0, 0, 0))] * (num_frames - len(context_video))
        pipe.load_models_to_device(self.onload_model_names)
        context_latents = ViduS3AvatarUnit_InputVideoEmbedder.encode_video(pipe, context_video, height, width)
        return {"context_latents": context_latents}


class ViduS3AvatarUnit_TrainingChunk(PipelineUnit):
    """Sample one body chunk for the loss, optionally backpropagating through its history."""

    def __init__(self):
        super().__init__(
            input_params=("clip_latents", "head_latent", "grid", "captions", "audio_ref", "speech_cond", "reference_segments",
                          "context_latents", "enable_grad_on_past_chunks", "use_gradient_checkpointing", "use_gradient_checkpointing_offload"),
            output_params=("input_latents", "conditions", "video_rope", "history_rope"),
            onload_model_names=("dit",),
        )

    @staticmethod
    def body_slice(clip_latents, chunk_id):
        start = 1 + BODY_FRAMES * (chunk_id - 1)
        return clip_latents[:, :, start:start + BODY_FRAMES]

    def process(self, pipe, clip_latents, head_latent, grid, captions, audio_ref, speech_cond, reference_segments, context_latents=None,
                enable_grad_on_past_chunks=False, use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        if not pipe.scheduler.training:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        dit = pipe.dit
        prepare_conditions = ViduS3AvatarUnit_DenseConditioner.prepare_conditions
        reference_segments = reference_segments or ()
        num_chunks = (clip_latents.shape[2] - 1) // BODY_FRAMES
        k = torch.randint(1, num_chunks + 1, (1,)).item()
        dit.reset()
        dit.kv_compressor = None
        timesteps = pipe.scheduler.timesteps
        with torch.no_grad():
            dit.precompute(pipe.scheduler.sigmas.flip(0), pipe.device, pipe.torch_dtype)
        with torch.set_grad_enabled(bool(enable_grad_on_past_chunks)):
            for j in range(k):
                latents = head_latent if j == 0 else self.body_slice(clip_latents, j)
                timestep = timesteps[-1]
                if j >= dit.sink_chunks:
                    # Rolling KV is written on the last denoising step.
                    timestep = timesteps[-2]
                    noise = torch.randn_like(latents)
                    latents = pipe.scheduler.add_noise(latents, noise, timestep)
                conditions = prepare_conditions(
                    pipe, j, grid, captions, audio_ref, speech_cond, reference_segments, context_latents,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                )
                pipe.model_fn(
                    dit, latents, timestep, write=True,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                    **conditions,
                )
        target = self.body_slice(clip_latents, k).contiguous()
        conditions = prepare_conditions(
            pipe, k, grid, captions, audio_ref, speech_cond, reference_segments, context_latents,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        return {"input_latents": target, **conditions}


def decode_backbone_latents(pipe, latents, tiled=False):
    pipe.load_models_to_device(("vae",))
    latent = torch.cat(latents, dim=2).to(dtype=pipe.torch_dtype)
    frames = pipe.vae.decode([latent[0]], device=pipe.device, tiled=tiled)
    return frames.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous().cpu()


def slice_audio_chunk(audio_ref, speech_cond, chunk_id):
    count = 8 if chunk_id == 0 else 25
    tokens = audio_ref.shape[-1]
    if tokens != count:
        start = 0 if chunk_id == 0 else 8 + (chunk_id - 1) * 25
        if (tokens - 8) % 25 or tokens < start + count:
            raise ValueError(f"Chunk {chunk_id} needs {count} audio tokens or an aligned 8+25N timeline")
        audio_ref, speech_cond = audio_ref[..., start:start + count], speech_cond[..., start:start + count]
    return audio_ref, speech_cond


def model_fn_vidu_s3(
    dit,
    latents,
    timestep,
    write=False,
    prompt=None,
    audio=None,
    refs=None,
    conditions=None,
    video_rope=None,
    history_rope=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs,
):
    step = (dit.adaln_timesteps - timestep.cpu()).abs().argmin().item()
    if isinstance(dit, ViduS3AvatarMoEDiT):
        return dit(latents, prompt, step, audio, refs, commit=write)
    return dit(latents, step, conditions, video_rope, history_rope, write=write,
               use_gradient_checkpointing=use_gradient_checkpointing,
               use_gradient_checkpointing_offload=use_gradient_checkpointing_offload)


def model_fn_vidu_s3_refiner(refiner, window_in, reference, audio, start, first, refiner_noise, **kwargs):
    # Upscale and restore the reference frame
    state = refiner.upscaler(window_in)
    if reference is not None:
        state[:, :, :1] = reference.to(window_in.device, state.dtype)
    new = state[:, :, 1:]

    # Re-noise every new frame to t=0.5
    for offset in range(new.shape[2]):
        frame = new[0, :, offset]
        frame.copy_(0.5 * frame + 0.5 * refiner_noise[start + int(first) + offset])

    # Refine
    positions = refiner.prepare_positions(state, audio)
    velocity = refiner.forward_with_positions(state, audio, positions)
    new.sub_(0.5 * velocity[:, :, 1:].to(new.dtype))
    return state if first else new
