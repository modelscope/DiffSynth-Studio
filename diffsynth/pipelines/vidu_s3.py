import math
import hashlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..diffusion.flow_match import FlowMatchScheduler
from ..core.loader.config import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..models.vidu_s3_dit import ViduS3DiT, ChunkKV, EditingPositions, split_sequence, gather_sequence, sequence_counts
from ..models.vidu_s3_moe_dit import ViduS3MoEDiT, EditingWindow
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
RESOLUTION_PRESETS = {"512": 512, "720p": 960, "1080p": 1440}


@dataclass
class PromptSegment:
    start: float
    end: float
    prompt: str


def parse_prompt_timeline(prompt, duration=None):
    import json
    if isinstance(prompt, str):
        stripped = prompt.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            prompt = json.loads(stripped)
        else:
            return [PromptSegment(0.0, duration if duration is not None else float("inf"), prompt)]
    if isinstance(prompt, dict):
        prompt = [prompt]
    segments = []
    for item in prompt:
        if isinstance(item, dict):
            if "time_range" in item:
                start, end = item["time_range"]
                rest = {k: v for k, v in item.items() if k != "time_range"}
                text = rest["prompt"] if list(rest.keys()) == ["prompt"] else json.dumps(rest, ensure_ascii=False)
            else:
                start, end, text = item["start"], item["end"], item["prompt"]
        else:
            start, end, text = item
        segments.append(PromptSegment(float(start), float(end), text))
    segments.sort(key=lambda s: s.start)
    if duration is not None:
        segments = [s for s in segments if s.start < duration]
        if segments:
            segments[-1] = PromptSegment(segments[-1].start, duration, segments[-1].prompt)
    return segments


def resolve_resolution(preset, image=None):
    side = RESOLUTION_PRESETS.get(str(preset), int(preset))
    if image is None:
        height = width = side
    else:
        w, h = image.size if isinstance(image, Image.Image) else (image.shape[-1], image.shape[-2])
        scale = math.sqrt(side * side / (w * h))
        height, width = h * scale, w * scale
    height = max(16, round(height / 16) * 16)
    width = max(16, round(width / 16) * 16)
    return height, width


def editing_resolution(preset, width, height):
    side = RESOLUTION_PRESETS.get(str(preset), int(preset))
    scale = math.sqrt(side * side / (width * height))
    return max(1, int(height * scale / 16)) * 16, max(1, int(width * scale / 16)) * 16


def load_image_tensor(image, height, width, resample=Image.BICUBIC):
    if isinstance(image, Image.Image):
        from PIL import ImageOps
        image = ImageOps.exif_transpose(image)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        image = image.convert("RGB").resize((width, height), resample)
        import numpy as np
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
    else:
        tensor = image.float()
        if tensor.ndim == 3:
            tensor = F.interpolate(tensor.unsqueeze(0), size=(height, width), mode="bicubic", align_corners=False)[0]
    return (tensor / 127.5 - 1).unsqueeze(0).unsqueeze(2)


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


def encode_audio_chunks(audio_vae, waveform, token_boundaries, overlap_tokens=0):
    stride = audio_vae_downsampling_ratio(audio_vae)
    pieces = []
    for start, stop in zip(token_boundaries, token_boundaries[1:]):
        left = max(0, (start - overlap_tokens) * stride)
        right = min(waveform.shape[-1], (stop + overlap_tokens) * stride)
        latent = audio_vae.encode(waveform[..., left:right])
        drop = start - left // stride
        pieces.append(latent[..., drop:drop + stop - start])
    return torch.cat(pieces, dim=2)


def audio_vae_downsampling_ratio(audio_vae):
    return 960


def build_avatar_audio(audio, duration, audio_vae, wav2vec, device):
    if abs(duration * 2 - round(duration * 2)) > 1e-6:
        raise ValueError("avatar audio requires duration in 0.5 s steps")
    body = fit_audio(audio, duration)
    head = body.new_zeros(1, body.shape[1], round(AUDIO_SAMPLE_RATE * HEAD_SECONDS))
    boundaries = range(0, body.shape[-1] // 960 + 1, CHUNK_TOKENS)
    latents = torch.cat(
        [audio_vae.encode(head), encode_audio_chunks(audio_vae, body, boundaries, overlap_tokens=5)], dim=2)
    speech = wav2vec.encode(torch.cat([head, body], dim=-1)).transpose(1, 2)
    if latents.shape[-1] != speech.shape[-1]:
        raise ValueError(f"audio condition length mismatch: {latents.shape[-1]} != {speech.shape[-1]}")
    return torch.cat([latents.to(device), speech.to(device)], dim=1)


def vae_encode(pipe, pixels):
    vae = pipe.vae
    device = next(vae.model.parameters()).device
    with torch.autocast("cuda", enabled=False):
        mean = vae.mean.to(dtype=torch.bfloat16, device=device)
        inv_std = 1.0 / vae.std.to(dtype=torch.bfloat16, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        return vae.model.encode(pixels.to(device=device, dtype=torch.bfloat16), [mean, inv_std])


class ViduS3Pipeline(BasePipeline):
    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16)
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
            ViduS3Unit_ShapeChecker(),
            ViduS3Unit_PromptEmbedder(),
            ViduS3Unit_InputImageEmbedder(),
            ViduS3Unit_InputAudioEmbedder(),
            ViduS3Unit_NoiseInitializer(),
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
        pipe = ViduS3Pipeline(device=device, torch_dtype=torch_dtype)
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
            tokenizer_config.skip_download = True
            tokenizer_config.download_if_necessary()
            from transformers import AutoTokenizer
            import os
            path = tokenizer_config.path
            if isinstance(path, list):
                path = os.path.dirname(path[0])
            elif isinstance(path, str) and os.path.isfile(path):
                path = os.path.dirname(path)
            pipe.tokenizer = AutoTokenizer.from_pretrained(path)
            pipe.tokenizer.padding_side = "right"
        return pipe

    def encode_prompt(self, prompt, max_length=4096):
        batch = self.tokenizer([prompt], truncation=True, max_length=max_length, padding=False, return_tensors="pt")
        device = next(self.text_encoder.parameters()).device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        hidden = self.text_encoder(input_ids, attention_mask)
        return hidden, attention_mask

    @torch.inference_mode()
    def __call__(
        self,
        task="avatar",
        prompt="",
        image=None,
        audio=None,
        video=None,
        reference_images=None,
        duration=None,
        num_frames=None,
        height=None,
        width=None,
        resolution="512",
        seed=42,
        progress_bar_cmd=tqdm,
    ):
        self.scheduler.set_timesteps_fn = FlowMatchScheduler.set_timesteps_vidu_s3
        self.scheduler_refiner.set_timesteps_fn = FlowMatchScheduler.set_timesteps_vidu_s3
        # audio encoding on CPU (fp32 DAC + bf16 wav2vec) to match the offline reference
        if self.audio_vae is not None:
            self.audio_vae.cpu()
        if self.wav2vec is not None:
            self.wav2vec.cpu()
        inputs_shared = {
            "task": task, "prompt": prompt, "image": image, "audio": audio, "video": video,
            "reference_images": reference_images, "duration": duration, "num_frames": num_frames,
            "height": height, "width": width, "resolution": resolution, "seed": seed,
        }
        inputs_posi, inputs_nega = {}, {}
        for unit in self.units:
            data = unit.process(self, inputs_shared, inputs_posi, inputs_nega)
            if data:
                inputs_shared.update(data)
        if task == "avatar":
            latents = self.generate_avatar(inputs_shared, progress_bar_cmd)
        else:
            latents = self.generate_editing(inputs_shared, progress_bar_cmd)
        frames = self.refine_and_decode(inputs_shared, latents, progress_bar_cmd)
        return frames

    def generate_avatar(self, inputs, progress_bar_cmd):
        dit = self.dit
        dit.reset()
        if isinstance(dit, ViduS3MoEDiT):
            return self.generate_avatar_moe(inputs, progress_bar_cmd)
        sigmas, timesteps = self.scheduler.set_timesteps_fn(special_case="avatar")
        self.scheduler.sigmas, self.scheduler.timesteps = sigmas, timesteps
        grid = (inputs["height"] // 16, inputs["width"] // 16)
        generator = torch.Generator(device="cpu").manual_seed(inputs["seed"])
        captions = inputs["captions"]
        audio_ref, speech_cond = inputs["audio_ref"], inputs["speech_cond"]
        head = inputs["head_latent"]
        refs = inputs.get("reference_latents", ())
        duration = inputs["duration"]
        chunks = 1 + round(duration * 2)
        cache = ()
        latents = []
        active_caption = None
        caption = None
        for chunk in progress_bar_cmd(range(chunks), desc="Avatar backbone"):
            prefill = chunk == 0
            frames = 1 if prefill else BODY_FRAMES
            prompt_time = max(0, chunk - 1) * 0.5
            seg_index = 0
            for i, seg in enumerate(captions):
                if seg["start"] <= prompt_time:
                    seg_index = i
            seg = captions[seg_index]
            new_prompt = prefill or seg["hidden"] is not active_caption
            if new_prompt:
                caption = dit.prepare_caption(seg["hidden"], seg["mask"], prefill)
                active_caption = seg["hidden"]
                dit.prompt = caption
            else:
                caption = dit.prompt
            latents_chunk, cache, generator = model_fn_vidu_s3(
                self, dit, chunk, prefill, frames, grid, caption, audio_ref, speech_cond,
                head, refs, cache, generator, sigmas, timesteps,
            )
            latents.append(latents_chunk)
        return latents

    def generate_editing(self, inputs, progress_bar_cmd):
        dit = self.dit
        dit.reset()
        if isinstance(dit, ViduS3MoEDiT):
            return self.generate_editing_moe(inputs, progress_bar_cmd)
        sigmas, timesteps = self.scheduler.set_timesteps_fn(special_case="editing")
        self.scheduler.sigmas, self.scheduler.timesteps = sigmas, timesteps
        source = inputs["source_latent"]
        grid = tuple(source.shape[-2:])
        refs = inputs["reference_latents"]
        caption = dit.prepare_caption(inputs["captions"][0]["hidden"], inputs["captions"][0]["mask"], True)
        generator = torch.Generator(device="cpu").manual_seed(inputs["seed"])
        chunks = source.shape[2]
        latents = []
        for chunk in progress_bar_cmd(range(chunks), desc="Editing backbone"):
            prefill = chunk == 0
            latents_chunk, generator = model_fn_vidu_s3_editing(
                self, dit, chunk, prefill, grid, caption, source, refs, generator, sigmas, timesteps,
            )
            latents.append(latents_chunk)
        return latents

    def refine_and_decode(self, inputs, latents, progress_bar_cmd):
        task = inputs["task"]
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
                reference = vae_encode(self, frames[-1:].permute(1, 0, 2, 3).unsqueeze(0))
            decoded.append(frames.cpu())
            start += window.shape[2]
        light_vae.decode_streaming_finish()
        return torch.cat(decoded)

    def generate_avatar_moe(self, inputs, progress_bar_cmd):
        dit = self.dit
        sigmas, timesteps = self.scheduler.set_timesteps_fn(special_case="avatar")
        grid = (inputs["height"] // 16, inputs["width"] // 16)
        dit.grid = grid
        dit.generator = torch.Generator(device="cpu").manual_seed(inputs["seed"])
        captions = inputs["captions"]
        audio_ref, speech_cond = inputs["audio_ref"], inputs["speech_cond"]
        head = inputs["head_latent"]
        refs = dit.prepare_references(inputs.get("reference_latents", ()), 3)
        duration = inputs["duration"]
        chunks = 1 + round(duration * 2)
        latents = []
        active_caption = None
        for chunk in progress_bar_cmd(range(chunks), desc="Avatar MoE backbone"):
            prefill = chunk == 0
            prompt_time = max(0, chunk - 1) * 0.5
            seg_index = 0
            for i, seg in enumerate(captions):
                if seg["start"] <= prompt_time:
                    seg_index = i
            seg = captions[seg_index]
            new_prompt = prefill or seg["hidden"] is not active_caption
            prompt = dit.prepare_caption(seg["hidden"], seg["mask"]) if new_prompt else dit.prompt
            active_caption = seg["hidden"]
            caption_cache = [] if new_prompt else dit.caption_cache
            audio = dit.prepare_audio(audio_ref, speech_cond, prefill)
            if prefill:
                dit.forward_with_context(head, prompt, 0.0, audio=audio, source=None, references=refs,
                                         commit=True, caption_cache=caption_cache)
                video = head
            else:
                frames = 3
                height, width = grid
                clean_sink = dit.chunk_index <= (dit.sink_frames - 1) // frames
                noise = torch.randn((frames * height * width, 48), generator=dit.generator, device="cpu", dtype=torch.float32)
                video = noise.to(dit.device).reshape(1, frames, height, width, 48).permute(0, 4, 1, 2, 3)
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
            latents.append(video.contiguous())
        return latents

    def generate_editing_moe(self, inputs, progress_bar_cmd):
        dit = self.dit
        source = inputs["source_latent"]
        grid = tuple(source.shape[-2:])
        dit.grid = grid
        dit.generator = torch.Generator(device="cpu").manual_seed(inputs["seed"])
        refs = dit.prepare_references(inputs["reference_latents"], 2)
        dit.references = refs
        prompt = dit.prepare_caption(inputs["captions"][0]["hidden"], inputs["captions"][0]["mask"])
        dit.prompt = prompt
        chunks = source.shape[2]
        latents = []
        height, width = grid
        for chunk in progress_bar_cmd(range(chunks), desc="Editing MoE backbone"):
            source_frame = source[:, :, chunk].unsqueeze(2).to(dit.device, torch.float32)
            noise = torch.randn((height * width, 48), generator=dit.generator, device="cpu", dtype=torch.float32)
            video = noise.to(dit.device).reshape(1, 1, height, width, 48).permute(0, 4, 1, 2, 3)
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
            latents.append(video.contiguous())
        return latents


class ViduS3Unit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("task", "image", "video", "duration", "num_frames", "height", "width", "resolution"),
                         output_params=("height", "width", "duration", "num_frames"))

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        task = inputs_shared["task"]
        if task == "avatar":
            duration = inputs_shared["duration"]
            if duration is None:
                duration = (inputs_shared["num_frames"] - 1) / 24
            if abs(duration * 2 - round(duration * 2)) > 1e-6 or duration < 1:
                raise ValueError("avatar duration must be >=1s in 0.5s steps")
            num_frames = round(duration * 24) + 1
            image = inputs_shared["image"]
            if inputs_shared["height"] is not None:
                height, width = inputs_shared["height"], inputs_shared["width"]
            else:
                height, width = resolve_resolution(inputs_shared["resolution"], image)
            return {"height": height, "width": width, "duration": duration, "num_frames": num_frames}
        video = inputs_shared["video"]
        frames = video.shape[0] if isinstance(video, torch.Tensor) else inputs_shared["num_frames"]
        inference_frames = max(9, frames)
        inference_frames += (1 - inference_frames) % 4
        if inputs_shared["height"] is not None:
            height, width = inputs_shared["height"], inputs_shared["width"]
        else:
            src_h, src_w = video.shape[-2:]
            height, width = editing_resolution(inputs_shared["resolution"], src_w, src_h)
        return {"height": height, "width": width, "num_frames": inference_frames, "duration": frames / 24}


class ViduS3Unit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("task", "prompt", "duration"), output_params=("captions",),
                         onload_model_names=("text_encoder",))

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        task = inputs_shared["task"]
        duration = inputs_shared["duration"]
        segments = parse_prompt_timeline(inputs_shared["prompt"], duration if task == "avatar" else None)
        if task == "editing" and len(segments) != 1:
            raise ValueError("Editing uses one static prompt")
        captions = []
        for seg in segments:
            hidden, mask = pipe.encode_prompt(seg.prompt)
            captions.append({"start": seg.start, "end": seg.end, "hidden": hidden, "mask": mask})
        return {"captions": captions}


class ViduS3Unit_InputImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("task", "image", "video", "reference_images", "height", "width", "num_frames"),
                         output_params=("head_latent", "hr_reference", "source_latent", "reference_latents"),
                         onload_model_names=("vae",))

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        task = inputs_shared["task"]
        height, width = inputs_shared["height"], inputs_shared["width"]
        out = {}
        if task == "avatar":
            image = inputs_shared["image"]
            pixels = load_image_tensor(image, height, width)
            hr_pixels = load_image_tensor(image, 2 * height, 2 * width)
            out["head_latent"] = vae_encode(pipe, pixels).cpu()
            out["hr_reference"] = vae_encode(pipe, hr_pixels).cpu()
            refs = inputs_shared.get("reference_images") or ()
            out["reference_latents"] = tuple(vae_encode(pipe, load_image_tensor(r, height, width)).cpu() for r in refs)
        else:
            video = inputs_shared["video"]
            if isinstance(video, torch.Tensor):
                pixels = video.float()
                if pixels.ndim == 4:
                    pixels = pixels.permute(1, 0, 2, 3).unsqueeze(0)
                pixels = F.interpolate(pixels[0], size=(height, width), mode="bilinear", align_corners=False, antialias=True)
                pixels = pixels.unsqueeze(0)
            else:
                raise ValueError("editing video must be a [T,3,H,W] or [3,T,H,W] tensor in [-1,1]")
            n = pixels.shape[2]
            target = inputs_shared["num_frames"]
            if n < target:
                pixels = torch.cat([pixels, pixels[:, :, -1:].expand(-1, -1, target - n, -1, -1)], dim=2)
            out["source_latent"] = vae_encode(pipe, pixels).cpu()
            refs = inputs_shared.get("reference_images") or ()
            if not 1 <= len(refs) <= 2:
                raise ValueError("Editing requires one or two reference images")
            ref_latents = []
            for r in refs:
                rw, rh = r.size if isinstance(r, Image.Image) else (r.shape[-1], r.shape[-2])
                r_height, r_width = editing_resolution(inputs_shared["resolution"], rw, rh)
                ref_latents.append(vae_encode(pipe, load_image_tensor(r, r_height, r_width, resample=Image.BILINEAR)).cpu())
            out["reference_latents"] = tuple(ref_latents)
        return out


class ViduS3Unit_InputAudioEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("task", "audio", "duration"), output_params=("audio_ref", "speech_cond"),
                         onload_model_names=("audio_vae", "wav2vec"))

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared["task"] != "avatar":
            return {}
        audio = inputs_shared["audio"]
        if audio is None:
            raise ValueError("avatar requires driving audio")
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        device = torch.device(pipe.device)
        features = build_avatar_audio(audio, inputs_shared["duration"], pipe.audio_vae, pipe.wav2vec, device)
        return {"audio_ref": features[:, :AUDIO_LATENT_CHANNELS], "speech_cond": features[:, AUDIO_LATENT_CHANNELS:]}


class ViduS3Unit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("seed",), output_params=("noise_seed",))

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        return {"noise_seed": inputs_shared["seed"]}


def model_fn_vidu_s3(pipe, dit, chunk, prefill, frames, grid, caption, audio_ref, speech_cond,
                     head, refs, cache, generator, sigmas, timesteps):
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
        video = torch.randn((frames * height * width, 48), generator=generator, device="cpu", dtype=torch.float32)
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
    return video, cache, generator


def model_fn_vidu_s3_editing(pipe, dit, chunk, prefill, grid, caption, source, refs, generator, sigmas, timesteps):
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
    else:
        generator = generator.clone_state()
    cache = dit.editing_cache
    sink_count = min(dit.sink_chunks, len(cache))
    source_segment = temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=dtype)
    pos = EditingPositions(
        video_rotary([(1, height, width)], len(cache), head_dim, device, mode="pow"),
        video_rotary([(len(cache) - sink_count, height, width)], sink_count, head_dim, device, mode="pow"),
        source_segment, sink_count)
    video = torch.randn((height * width, 48), generator=generator, device="cpu", dtype=torch.float32).to(device)
    for step in range(len(dit.timesteps) - 1, 0, -1):
        s, t = dit.timesteps[step - 1], dit.timesteps[step]
        velocity, current = dit.editing_step(video.to(dtype), source_frame, step, pos, cache,
                                             cache_sink=chunk < dit.sink_chunks, write=step == 1)
        video = video + velocity * (s - t)
    cache = (*cache, current)
    if len(cache) > dit.sink_chunks + dit.window_chunks:
        cache = cache[:dit.sink_chunks] + cache[-dit.window_chunks:]
    dit.editing_cache = cache
    return video.T.reshape(1, 48, 1, height, width).contiguous(), generator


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