import math
import hashlib

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm

from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..diffusion.flow_match import FlowMatchScheduler
from ..core.loader.config import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..models.vidu_s3_dit import ViduS3DiT, ChunkKV, split_sequence, sequence_counts
from ..models.vidu_s3_moe_dit import ViduS3MoEDiT
from ..models.vidu_s3_refiner import ViduS3Refiner
from ..models.vidu_s3_text_encoder import ViduS3TextEncoder
from ..models.vidu_s3_wav2vec import ViduS3Wav2Vec
from ..models.vidu_s3_audio_vae import ViduS3AudioVAE
from ..models.vidu_s3_light_vae import ViduS3LightVAE
from ..models.wan_video_vae import WanVideoVAE38
from ..models.vidu_s3_kernels import video_rotary, temporal_rotary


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
        self.dit: ViduS3DiT = None
        self.refiner_dit: ViduS3Refiner = None
        self.vae: WanVideoVAE38 = None
        self.light_vae: ViduS3LightVAE = None
        self.audio_vae: ViduS3AudioVAE = None
        self.wav2vec: ViduS3Wav2Vec = None
        self.tokenizer = None
        self.in_iteration_models = ("dit",)
        self.in_iteration_models_refiner = ("refiner_dit",)
        self.units = [
            ViduS3AvatarUnit_ShapeChecker(),
            ViduS3AvatarUnit_PromptEmbedder(),
            ViduS3AvatarUnit_NoiseInitializer(),
            ViduS3AvatarUnit_InputImageEmbedder(),
            ViduS3AvatarUnit_InputAudioEmbedder(),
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
    ):
        pipe = ViduS3AvatarPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)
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

    @torch.inference_mode()
    def __call__(
        self,
        prompts=None,
        time_ranges=None,
        first_frame=None,
        audio=None,
        reference_images=None,
        duration=10,
        height=512,
        width=512,
        seed=42,
        rand_device="cpu",
        progress_bar_cmd=tqdm,
    ):
        inputs_shared = {
            "prompts": prompts, "time_ranges": time_ranges, "first_frame": first_frame, "audio": audio,
            "reference_images": reference_images, "duration": duration,
            "height": height, "width": width, "seed": seed,
            "rand_device": rand_device, "cfg_scale": 1.0,
        }
        inputs_posi, inputs_nega = {}, {}
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        latents = self.generate_avatar(inputs_shared, progress_bar_cmd)
        frames = self.refine_and_decode(inputs_shared, latents, progress_bar_cmd, task="avatar")
        return frames

    def generate_avatar(self, inputs, progress_bar_cmd):
        dit = self.dit
        dit.reset()
        if isinstance(dit, ViduS3MoEDiT):
            return self.generate_avatar_moe(inputs, progress_bar_cmd)
        sigmas, timesteps = self.scheduler.set_timesteps_fn(special_case="avatar")
        self.scheduler.sigmas, self.scheduler.timesteps = sigmas, timesteps
        grid = inputs["grid"]
        captions = inputs["captions"]
        audio_ref, speech_cond = inputs["audio_ref"], inputs["speech_cond"]
        head = inputs["head_latent"]
        refs = inputs.get("reference_latents", ())
        noise = inputs["noise"]
        chunks = 1 + round(inputs["duration"] * 2)
        cache = ()
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Avatar backbone"):
            prefill = chunk == 0
            latents_chunk, cache = model_fn_vidu_s3(
                self, dit, chunk, prefill, grid, captions, audio_ref, speech_cond,
                head, refs, cache, noise, sigmas, timesteps,
            )
            latents.append(latents_chunk)
        return latents

    def refine_and_decode(self, inputs, latents, progress_bar_cmd, task="avatar"):
        refiner = self.refiner_dit
        refiner.reset()
        light_vae = self.light_vae
        device = next(refiner.parameters()).device
        sigmas, timesteps = self.scheduler_refiner.set_timesteps_fn(special_case="refiner")
        if task == "avatar":
            windows = [torch.cat(latents[:2], dim=2), *latents[2:]]
            reference = inputs["hr_reference"]
            audio_ref = inputs["audio_ref"]
        else:
            windows = latents
            reference = None
            audio_ref = None
        start = 0
        decoded = []
        for index, window in enumerate(progress_bar_cmd(windows, desc="Refiner")):
            if task == "avatar":
                audio_start = 8 + index * 25
                audio_slice = audio_ref[..., audio_start:audio_start + 25]
            else:
                audio_slice = None
            refined = model_fn_vidu_s3_refiner(
                self, refiner, window, reference, audio_slice, start, inputs["seed"], task,
            )
            with torch.autocast(device.type, dtype=torch.bfloat16):
                frames = light_vae.decode_streaming_chunk(refined.to(device=device, dtype=torch.bfloat16))
            frames = frames.float().clamp_(-1, 1).squeeze(0).permute(1, 0, 2, 3).contiguous()
            if index + 1 < len(windows):
                reference = self.vae.encode([frames[-1:].permute(1, 0, 2, 3).to(dtype=torch.bfloat16)], device=self.device)
            decoded.append(frames.cpu())
            start += window.shape[2]
        light_vae.decode_streaming_finish()
        return torch.cat(decoded)

    def generate_avatar_moe(self, inputs, progress_bar_cmd):
        dit = self.dit
        sigmas, timesteps = self.scheduler.set_timesteps_fn(special_case="avatar")
        grid = inputs["grid"]
        dit.grid = grid
        captions = inputs["captions"]
        audio_ref, speech_cond = inputs["audio_ref"], inputs["speech_cond"]
        head = inputs["head_latent"]
        refs = dit.prepare_references(inputs.get("reference_latents", ()), 3)
        noise = inputs["noise"]
        chunks = 1 + round(inputs["duration"] * 2)
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Avatar MoE backbone"):
            prefill = chunk == 0
            video = model_fn_vidu_s3_moe(
                self, dit, chunk, prefill, grid, captions, audio_ref, speech_cond,
                head, refs, noise, sigmas, timesteps,
            )
            latents.append(video)
        return latents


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
        device = next(pipe.text_encoder.parameters()).device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        hidden = pipe.text_encoder(input_ids, attention_mask)
        return hidden, attention_mask

    def process(self, pipe, prompts, time_ranges, duration):
        pipe.load_models_to_device(self.onload_model_names)
        segments = self.build_segments(prompts, time_ranges, duration)
        captions = []
        for start, end, text in segments:
            hidden, mask = self.encode_prompt(pipe, text)
            captions.append({"start": start, "end": end, "hidden": hidden, "mask": mask})
        return {"captions": captions}


class ViduS3AvatarUnit_InputImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("first_frame", "reference_images", "height", "width"),
                         output_params=("head_latent", "hr_reference", "reference_latents"),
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
        tensor = pipe.preprocess_image(image, torch_dtype=torch.float32, device="cpu")
        return tensor.unsqueeze(2)

    @staticmethod
    def reference_resolution(area, width, height):
        scale = math.sqrt(area / (width * height))
        return max(1, round(height * scale / 16)) * 16, max(1, round(width * scale / 16)) * 16

    def process(self, pipe, first_frame, reference_images, height, width):
        pipe.load_models_to_device(self.onload_model_names)
        pixels = self.load_image_tensor(pipe, first_frame, height, width)
        hr_pixels = self.load_image_tensor(pipe, first_frame, 2 * height, 2 * width)
        out = {"head_latent": pipe.vae.encode([pixels[0].to(dtype=torch.bfloat16)], device=pipe.device).cpu(),
               "hr_reference": pipe.vae.encode([hr_pixels[0].to(dtype=torch.bfloat16)], device=pipe.device).cpu()}
        refs = reference_images or ()
        ref_latents = []
        for r in refs:
            rw, rh = r.size if isinstance(r, Image.Image) else (r.shape[-1], r.shape[-2])
            r_height, r_width = self.reference_resolution(height * width, rw, rh)
            ref_latents.append(pipe.vae.encode([self.load_image_tensor(pipe, r, r_height, r_width)[0].to(dtype=torch.bfloat16)], device=pipe.device).cpu())
        out["reference_latents"] = tuple(ref_latents)
        return out


class ViduS3AvatarUnit_InputAudioEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("audio", "duration"), output_params=("audio_ref", "speech_cond"),
                         onload_model_names=("audio_vae", "wav2vec"))

    @staticmethod
    def audio_vae_downsampling_ratio(audio_vae):
        return 960

    @staticmethod
    def encode_audio_chunks(audio_vae, waveform, token_boundaries, overlap_tokens=0):
        stride = ViduS3AvatarUnit_InputAudioEmbedder.audio_vae_downsampling_ratio(audio_vae)
        pieces = []
        for start, stop in zip(token_boundaries, token_boundaries[1:]):
            left = max(0, (start - overlap_tokens) * stride)
            right = min(waveform.shape[-1], (stop + overlap_tokens) * stride)
            latent = audio_vae.encode(waveform[..., left:right])
            drop = start - left // stride
            pieces.append(latent[..., drop:drop + stop - start])
        return torch.cat(pieces, dim=2)

    @staticmethod
    def fit_audio(audio, duration):
        if audio.ndim != 3 or audio.shape[0] != 1:
            raise ValueError(f"audio must be [1, C, T], got {tuple(audio.shape)}")
        if audio.shape[1] == 1:
            audio = audio.repeat(1, 2, 1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        target = max(1, int(duration * AUDIO_SAMPLE_RATE))
        target = -(-target // CHUNK_SAMPLES) * CHUNK_SAMPLES
        audio = audio.clamp(-1, 1)[..., :target]
        return F.pad(audio, (0, max(0, target - audio.shape[-1])))

    @staticmethod
    def build_avatar_audio(audio, duration, audio_vae, wav2vec, device):
        if abs(duration * 2 - round(duration * 2)) > 1e-6:
            raise ValueError("avatar audio requires duration in 0.5 s steps")
        body = ViduS3AvatarUnit_InputAudioEmbedder.fit_audio(audio, duration)
        head = body.new_zeros(1, body.shape[1], round(AUDIO_SAMPLE_RATE * HEAD_SECONDS))
        boundaries = range(0, body.shape[-1] // 960 + 1, CHUNK_TOKENS)
        latents = torch.cat(
            [audio_vae.encode(head), ViduS3AvatarUnit_InputAudioEmbedder.encode_audio_chunks(audio_vae, body, boundaries, overlap_tokens=5)], dim=2)
        speech = wav2vec.encode(torch.cat([head, body], dim=-1)).transpose(1, 2)
        if latents.shape[-1] != speech.shape[-1]:
            raise ValueError(f"audio condition length mismatch: {latents.shape[-1]} != {speech.shape[-1]}")
        return torch.cat([latents.to(device), speech.to(device)], dim=1)

    def process(self, pipe, audio, duration):
        if audio is None:
            raise ValueError("avatar requires driving audio")
        pipe.load_models_to_device(self.onload_model_names)
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        device = torch.device(pipe.device)
        features = self.build_avatar_audio(audio, duration, pipe.audio_vae, pipe.wav2vec, device)
        return {"audio_ref": features[:, :AUDIO_LATENT_CHANNELS], "speech_cond": features[:, AUDIO_LATENT_CHANNELS:]}


class ViduS3AvatarUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed", "rand_device", "grid", "duration"), output_params=("noise",))

    def process(self, pipe, seed, rand_device, grid, duration):
        height, width = grid
        n_decode = round(duration * 2)
        shape = (n_decode * BODY_FRAMES * height * width, 48)
        noise = pipe.generate_noise(shape, seed=seed, rand_device="cpu",
                                    rand_torch_dtype=torch.float32, device="cpu", torch_dtype=torch.float32)
        return {"noise": noise}


def model_fn_vidu_s3(pipe, dit, chunk, prefill, grid, captions, audio_ref, speech_cond,
                     head, refs, cache, noise, sigmas, timesteps):
    frames = 1 if prefill else BODY_FRAMES
    prompt_time = max(0, chunk - 1) * 0.5
    seg_index = 0
    for i, seg in enumerate(captions):
        if seg["start"] <= prompt_time:
            seg_index = i
    seg = captions[seg_index]
    new_prompt = prefill or seg["hidden"] is not getattr(dit, "_active_caption_hidden", None)
    if new_prompt:
        caption = dit.prepare_caption(seg["hidden"], seg["mask"], prefill)
        dit._active_caption_hidden = seg["hidden"]
        dit.prompt = caption
    else:
        caption = dit.prompt
    dit.ensure_precomputed()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else next(dit.parameters()).device
    dit.refresh_modulation_device(device)
    dtype = dit.dtype
    head_dim = dit.patch_embed[0].out_features // dit.num_heads
    dac, audio = dit.prepare_audio(audio_ref, speech_cond, chunk)
    ref_tensors, ref_grids = [], []
    for ref in refs:
        ref_grids.append(tuple(ref.shape[2:]))
        ref_tensors.append(ref[0, :, 0].flatten(1).T.to(device, dtype))
    ref_rope = video_rotary(ref_grids, 0, head_dim, device, mode="exp2", pinned=True) if ref_grids else None
    reference_ids = torch.tensor([i for i, shape in enumerate(ref_grids, 1) for _ in range(math.prod(shape))],
                                 device=device, dtype=torch.long)
    height, width = grid
    history_frames = sum(len(p.video[0].key) for p in cache) // (height * width)
    history_audio = sum(len(p.audio[0].key) for p in cache)
    history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, device, mode="exp2")
    video_rope = video_rotary([(frames, height, width)], history_frames, head_dim, device, mode="exp2")
    audio_rope = temporal_rotary(history_audio, len(dac), head_dim // 4, device, mode="exp2", interpolation=dit.rope_interpolate_factor)
    audio_history_rope = temporal_rotary(0, history_audio, head_dim // 4, device, mode="exp2", interpolation=dit.rope_interpolate_factor)
    caption_counts = sequence_counts(len(caption), None)
    caption_tokens = dit.c_embed(split_sequence(caption, None))
    audio_tokens = dit.a_embed(split_sequence(audio, None))
    reference_tokens = dit.patch_embed(split_sequence(torch.cat(ref_tensors), None)) if ref_tensors else None
    conditions, new_audio = [], []
    for i, block in enumerate(dit.vidu_blocks):
        caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = block.prepare_conditions(
            caption_tokens, audio_tokens, reference_tokens,
            [p.audio[i] for p in cache], audio_rope, audio_history_rope, ref_rope, reference_ids, caption_counts)
        conditions.append(condition)
        new_audio.append(raw_audio)
    if prefill:
        video = head[0, :, 0].flatten(1).T.to(device, dtype)
        _, new_video = dit(video, 0, conditions, cache, video_rope, history_rope, write=True)
    else:
        video = noise[(chunk - 1) * frames * height * width: chunk * frames * height * width]
        video = video.to(device, dtype).float()
        in_sink = chunk < dit.sink_chunks
        for step in range(len(dit.timesteps) - 1, 0, -1):
            s, t = dit.timesteps[step - 1], dit.timesteps[step]
            velocity, new_video = dit(video.to(dtype), step, conditions, cache, video_rope, history_rope,
                                      write=not in_sink and step == 1)
            video = video + velocity * (s - t)
        video = video.to(dtype)
        if in_sink:
            _, new_video = dit(video, 0, conditions, cache, video_rope, history_rope, write=True)
    cache = (*cache, ChunkKV(new_video, new_audio))
    if len(cache) > dit.sink_chunks + dit.window_chunks:
        cache = cache[:dit.sink_chunks] + cache[-dit.window_chunks:]
    video = video.reshape(frames, height, width, 48).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return video, cache


def model_fn_vidu_s3_moe(pipe, dit, chunk, prefill, grid, captions, audio_ref, speech_cond,
                         head, refs, noise, sigmas, timesteps):
    prompt_time = max(0, chunk - 1) * 0.5
    seg_index = 0
    for i, seg in enumerate(captions):
        if seg["start"] <= prompt_time:
            seg_index = i
    seg = captions[seg_index]
    new_prompt = prefill or seg["hidden"] is not getattr(dit, "_active_caption_hidden", None)
    prompt = dit.prepare_caption(seg["hidden"], seg["mask"]) if new_prompt else dit.prompt
    dit._active_caption_hidden = seg["hidden"]
    caption_cache = [] if new_prompt else dit.caption_cache
    audio = dit.prepare_audio(audio_ref, speech_cond, prefill)
    height, width = grid
    if prefill:
        dit.forward_with_context(head, prompt, 0.0, audio=audio, source=None, references=refs,
                                 commit=True, caption_cache=caption_cache)
        video = head
    else:
        frames = BODY_FRAMES
        clean_sink = dit.chunk_index <= (dit.sink_frames - 1) // frames
        chunk_noise = noise[(chunk - 1) * frames * height * width: chunk * frames * height * width]
        video = chunk_noise.to(dit.device).reshape(1, frames, height, width, 48).permute(0, 4, 1, 2, 3)
        for t, next_t in zip(dit.timesteps[:0:-1], dit.timesteps[-2::-1]):
            velocity = dit.forward_with_context(
                video, prompt, t, audio=audio, source=None, references=refs,
                commit=next_t == 0.0 and not clean_sink, caption_cache=caption_cache,
            )
            video = video + (next_t - t) * velocity
        if clean_sink:
            dit.forward_with_context(video, prompt, 0.0, audio=audio, source=None, references=refs,
                                     commit=True, caption_cache=caption_cache)
    dit.prompt = prompt
    dit.caption_cache = caption_cache
    return video.contiguous()


def model_fn_vidu_s3_refiner(pipe, refiner, window, reference, audio_slice, start, seed, task):
    device = next(refiner.parameters()).device
    avatar = task == "avatar"
    frames = window.shape[2]
    previous = refiner.previous_lr
    first = previous is None
    prefix = int(avatar or not first)
    dac = audio = None
    if avatar:
        dac = audio_slice.to(device, refiner.dtype)
        audio = dac if refiner.dac_tail is None else torch.cat((refiner.dac_tail, dac), dim=-1)
    video = window.to(device, torch.float32)
    window_in = video if first else torch.cat((previous, video), dim=2)
    first_new = start + int(avatar and first)
    with torch.autocast(device.type, enabled=False):
        state = refiner.upscaler(window_in)
        if reference is not None:
            state[:, :, :1] = reference.to(device, torch.float32)
        new = state[:, :, prefix:]
        for offset in range(new.shape[2]):
            key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode("ascii")
            noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
            generator = torch.Generator(device=device).manual_seed(noise_seed)
            frame = new[0, :, offset]
            noise = torch.randn(frame.shape, generator=generator, device=device, dtype=torch.float32)
            frame.copy_(0.5 * frame + 0.5 * noise)
        positions = refiner.prepare_positions(state, audio)
        velocity = refiner.forward_with_positions(state, audio, positions)
        new.sub_(0.5 * velocity[:, :, prefix:])
    refiner.previous_lr = video[:, :, -1:].clone()
    refiner.dac_tail = None if dac is None else dac[..., -2:].clone()
    refiner.next_start = start + frames
    return state if avatar and first else new