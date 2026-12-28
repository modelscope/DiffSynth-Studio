import math

import torch
from PIL import Image

from ..core.device.npu_compatible_device import get_device_type
from ..core.loader.config import ModelConfig
from ..core import load_state_dict
from ..core.data.operators import LoadImage, LoadVideo, ImageCropAndResize, LoadPureAudioWithTorchaudio, GetElement
from ..diffusion.base_pipeline import PipelineUnit
from ..models.vidu_s3_kvcache import build_kv_compressor
from ..models.vidu_s3_moe_dit import ViduS3AvatarMoEDiT
from ..utils.data.audio import resample_waveform
from .vidu_s3 import (
    AUDIO_SAMPLE_RATE, BODY_FRAMES, CHUNK_TOKENS, HEAD_SECONDS, ViduS3AvatarPipeline,
    ViduS3AvatarUnit_InputAudioEmbedder, ViduS3AvatarUnit_InputImageEmbedder, ViduS3AvatarUnit_InputVideoEmbedder,
    ViduS3AvatarUnit_PromptEmbedder, ViduS3AvatarUnit_ShapeChecker,
)


class ViduS3AvatarStreamingPipeline(ViduS3AvatarPipeline):
    """Causal streaming avatar: init once, then one 0.5s chunk per call."""

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype)
        self.prompt_cache = {}
        self.inputs_shared = {}
        self.init_units = [
            ViduS3AvatarUnit_ShapeChecker(),
            ViduS3AvatarUnit_InputImageEmbedder(),
            ViduS3StreamingUnit_HeadAudioEmbedder(),
            ViduS3StreamingUnit_NoiseState(),
        ]
        self.units = [
            ViduS3StreamingUnit_PromptEmbedder(),
            ViduS3StreamingUnit_AudioEmbedder(),
            ViduS3StreamingUnit_ReferenceEmbedder(),
            ViduS3StreamingUnit_ContextEmbedder(),
            ViduS3StreamingUnit_NoiseInitializer(),
        ]

    @classmethod
    def from_pretrained(
        cls,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = None,
        vram_limit: float = None,
        parallel_config=None,
    ):
        pipe = cls(device=device, torch_dtype=torch_dtype)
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

    def get_fixed_embedding(self, config: ModelConfig):
        config.download_if_necessary()
        embedding = load_state_dict(config.path, torch_dtype=self.torch_dtype, device=self.device)
        return embedding

    def init(self, first_frame, height=512, width=512, seed=42, rand_device="cpu", use_refiner=True, kv_compress_config=None,
             prompt_embedding=None, audio_embedding=None):
        self.clear()
        self.inputs_shared = {
            "first_frame": first_frame, "height": height, "width": width,
            "seed": seed, "rand_device": rand_device,
            "use_refiner": use_refiner, "kv_compress_config": kv_compress_config,
            "fixed_prompt_embedding": prompt_embedding, "fixed_silent_audio_embedding": audio_embedding,
            "chunk_id": 0, "audio_tail": None, "last_frame": None, "last_lr_frame": None,
            # ShapeChecker and InputImageEmbedder are shared with the offline pipeline, which requires a duration.
            "duration": 1, "references": None, "reference_time_ranges": None,
        }
        for unit in self.init_units:
            self.inputs_shared, _, _ = self.unit_runner(unit, self, self.inputs_shared, {}, {})
        self.scheduler.set_timesteps(special_case="avatar")
        self.scheduler_refiner.set_timesteps(special_case="refiner")
        self.dit.reset()
        self.dit.kv_compressor = build_kv_compressor(kv_compress_config, self.parallel_config)
        self.load_models_to_device(self.in_iteration_models)
        self.dit.precompute(self.scheduler.sigmas.flip(0), self.device, self.torch_dtype)
        self.vae.model.encoder.compile(dynamic=False)

    def get_data_loader(self, max_pixels=512*512, num_frames=99999999):
        image_processor = ImageCropAndResize(
            height=None, width=None, max_pixels=max_pixels,
            height_division_factor=16, width_division_factor=16,
        )
        video_config = dict(
            num_frames=num_frames, time_division_factor=12, time_division_remainder=1,
            frame_rate=24, fix_frame_rate=True,
        )
        image_loader = LoadImage() >> image_processor
        video_loader = LoadVideo(**video_config, frame_processor=image_processor)
        audio_loader = LoadPureAudioWithTorchaudio(target_sample_rate=48000) >> GetElement(index=0)
        return image_loader, video_loader, audio_loader

    def clear(self):
        self.inputs_shared = {}
        self.dit.reset()
        self.dit.kv_compressor = None
        if self.refiner_dit is not None:
            self.refiner_dit.reset()
        if self.light_vae is not None:
            self.light_vae.decode_streaming_finish()

    @torch.no_grad()
    def __call__(self, prompt=None, audio=None, audio_sample_rate=AUDIO_SAMPLE_RATE, references=None, context_video=None):
        self.inputs_shared.update(prompt=prompt, audio=(audio, audio_sample_rate), references=references, context_video=context_video)
        for unit in self.units:
            self.inputs_shared, _, _ = self.unit_runner(unit, self, self.inputs_shared, {}, {})
        inputs = self.inputs_shared
        first = inputs["chunk_id"] == 0

        # Denoise
        if first:
            head_inputs = dict(inputs, chunk_id=0, context_latents=None, audio_ref=inputs["head_dac"], speech_cond=inputs["head_speech"])
            self.denoise_backbone(head_inputs, {}, {})
        body = self.denoise_backbone(dict(inputs, chunk_id=1), {}, {})
        latents = [inputs["head_latent"], body] if first else [body]

        # Decode
        if inputs["use_refiner"]:
            audio_ref = torch.cat([inputs["head_dac"], inputs["audio_ref"]], dim=-1)
            frames = self.refine_and_decode(dict(inputs, audio_ref=audio_ref), latents)
        else:
            self.load_models_to_device(("light_vae",))
            decoded = self.light_vae.decode_streaming_chunk(torch.cat(latents, dim=2).to(self.torch_dtype))
            frames = decoded.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous()

        inputs["chunk_id"] += 1
        inputs["last_frame"] = frames[-1:]
        inputs["last_lr_frame"] = self.vae_output_to_image(frames[-1], pattern="C H W")
        return self.vae_output_to_video(frames.cpu(), pattern="T C H W")

    def denoise_backbone(self, inputs_shared, inputs_posi, inputs_nega, progress_bar_cmd=None):
        for unit in self.backbone_units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        video = inputs_shared["chunk_video"]
        timesteps = self.scheduler.timesteps
        if inputs_shared["chunk_id"] == 0:
            self.model_fn(self.dit, video, timesteps[-1], write=True, **inputs_shared)
            return video.contiguous()

        # Units always see chunk 1; the sink schedule needs the absolute chunk index.
        chunk_id = self.inputs_shared["chunk_id"] + 1
        clean_sink = chunk_id <= (self.dit.sink_frames - 1) // BODY_FRAMES
        for progress_id, timestep in enumerate(timesteps[:-1]):
            write = progress_id == len(timesteps) - 2 and not clean_sink
            velocity = self.model_fn(self.dit, video.to(self.torch_dtype), timestep, write=write, **inputs_shared)
            video = self.step(self.scheduler, video, progress_id, velocity)
        if clean_sink:
            self.model_fn(self.dit, video.to(self.torch_dtype), timesteps[-1], write=True, **inputs_shared)
        return video.contiguous()

    def refine_and_decode(self, inputs, latents, progress_bar_cmd=None):
        self.load_models_to_device(self.in_iteration_models_refiner)
        inputs = dict(inputs, refiner_index=0, latents=latents)
        for unit in self.refiner_units:
            inputs, _, _ = self.unit_runner(unit, self, inputs, {}, {})
        height, width = inputs["grid"]
        num_frames = 4 if inputs["first"] else 3
        generator = inputs["refiner_generator"]
        noise = torch.randn((num_frames, 48, height * 2, width * 2), generator=generator, device=generator.device, dtype=torch.float32)
        refined = self.model_fn_refiner(self.refiner_dit, refiner_noise=noise, **inputs)
        decoded = self.light_vae.decode_streaming_chunk(refined.to(dtype=self.torch_dtype))
        return decoded.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous()


class ViduS3StreamingUnit_NoiseState(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed", "rand_device"), output_params=("noise_generator", "refiner_generator"))

    def process(self, pipe, seed, rand_device):
        return {"noise_generator": torch.Generator(rand_device).manual_seed(seed),
                "refiner_generator": torch.Generator(pipe.device).manual_seed(seed)}


class ViduS3StreamingUnit_HeadAudioEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("fixed_silent_audio_embedding",), output_params=("head_dac", "head_speech"),
                         onload_model_names=("audio_vae", "wav2vec"))

    def process(self, pipe, fixed_silent_audio_embedding):
        if fixed_silent_audio_embedding is not None:
            return {"head_dac": fixed_silent_audio_embedding["head_dac"], "head_speech": fixed_silent_audio_embedding["head_speech"]}
        pipe.load_models_to_device(self.onload_model_names)
        silence = torch.zeros(1, 2, round(AUDIO_SAMPLE_RATE * HEAD_SECONDS))
        return {"head_dac": pipe.audio_vae.encode(silence).to(pipe.device, pipe.torch_dtype),
                "head_speech": pipe.wav2vec.encode(silence).transpose(1, 2).to(pipe.device, pipe.torch_dtype)}


class ViduS3StreamingUnit_PromptEmbedder(ViduS3AvatarUnit_PromptEmbedder):
    def __init__(self):
        super().__init__()
        self.input_params = ("prompt", "fixed_prompt_embedding")

    def process(self, pipe, prompt, fixed_prompt_embedding):
        if fixed_prompt_embedding is None:
            if prompt not in pipe.prompt_cache:
                pipe.load_models_to_device(self.onload_model_names)
                pipe.prompt_cache[prompt] = self.encode_prompt(pipe, prompt)
            fixed_prompt_embedding = pipe.prompt_cache[prompt]
        return {"captions": [{"start": 0, "hidden": fixed_prompt_embedding}]}


class ViduS3StreamingUnit_AudioEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("chunk_id", "audio", "audio_tail", "fixed_silent_audio_embedding"),
                         output_params=("audio_ref", "speech_cond", "audio_tail"),
                         onload_model_names=("audio_vae", "wav2vec"))

    def process(self, pipe, chunk_id, audio, audio_tail, fixed_silent_audio_embedding):
        if fixed_silent_audio_embedding is not None:
            dac = fixed_silent_audio_embedding["dac_first" if chunk_id == 0 else "dac"]
            return {"audio_ref": dac, "speech_cond": fixed_silent_audio_embedding["speech"], "audio_tail": audio_tail}
        pipe.load_models_to_device(self.onload_model_names)
        waveform, sample_rate = audio
        waveform = resample_waveform(waveform.float(), sample_rate, AUDIO_SAMPLE_RATE)
        waveform = waveform.unsqueeze(0) if waveform.ndim == 2 else waveform
        chunk = ViduS3AvatarUnit_InputAudioEmbedder().fit_audio(waveform, 0.5)
        left = audio_tail if audio_tail is not None else chunk[..., :0]
        dac = pipe.audio_vae.encode(torch.cat([left, chunk], dim=-1))[..., -CHUNK_TOKENS:]
        speech = pipe.wav2vec.encode(chunk).transpose(1, 2)
        return {"audio_ref": dac.to(pipe.device, pipe.torch_dtype), "speech_cond": speech.to(pipe.device, pipe.torch_dtype),
                "audio_tail": chunk[..., -5 * pipe.audio_vae.downsampling_ratio:]}


class ViduS3StreamingUnit_ReferenceEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("references", "height", "width"), output_params=("reference_segments",), onload_model_names=("vae",))

    def process(self, pipe, references, height, width):
        if not references:
            return {"reference_segments": []}
        if len(references) > 3:
            raise ValueError("Avatar supports up to three reference images per segment")
        pipe.load_models_to_device(self.onload_model_names)
        latents = []
        for image in references:
            scale = math.sqrt(height * width / (image.width * image.height))
            size = (max(1, round(image.height * scale / 16)) * 16, max(1, round(image.width * scale / 16)) * 16)
            pixels = ViduS3AvatarUnit_InputImageEmbedder.load_image_tensor(pipe, image, *size)[0].to(dtype=pipe.torch_dtype)
            latents.append(pipe.vae.encode([pixels], device=pipe.device))
        return {"reference_segments": [{"start": 0, "end": math.inf, "latents": tuple(latents)}]}


class ViduS3StreamingUnit_ContextEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("context_video", "last_lr_frame", "first_frame", "height", "width"),
                         output_params=("context_latents",), onload_model_names=("vae",))

    def process(self, pipe, context_video, last_lr_frame, first_frame, height, width):
        if context_video is None:
            return {"context_latents": None}
        if isinstance(pipe.dit, ViduS3AvatarMoEDiT):
            raise ValueError("context_video is only supported by Avatar-Mini.")
        pipe.load_models_to_device(self.onload_model_names)
        anchor = last_lr_frame if last_lr_frame is not None else first_frame
        frames = [anchor] + list(context_video)[:BODY_FRAMES * 4]
        frames += [Image.new("RGB", (width, height))] * (1 + BODY_FRAMES * 4 - len(frames))
        return {"context_latents": ViduS3AvatarUnit_InputVideoEmbedder.encode_video(pipe, frames, height, width)}


class ViduS3StreamingUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("grid", "noise_generator"), output_params=("noise",))

    def process(self, pipe, grid, noise_generator):
        height, width = grid
        shape = (BODY_FRAMES * height * width, 48)
        noise = torch.randn(shape, generator=noise_generator, device=noise_generator.device, dtype=torch.float32)
        return {"noise": noise.to(pipe.device)}