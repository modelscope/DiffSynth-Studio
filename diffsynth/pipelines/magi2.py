import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from transformers import AutoProcessor
from transformers.video_utils import VideoMetadata

from ..core import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..core.distributed import parallel_context
from ..diffusion import FlowMatchScheduler
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..models.magi2_dit import AUDIO, TEXT, VIDEO
from ..models.magi2_ear_vae import AudioVAE
from ..models.magi2_text_encoder import FEATURE_LAYER
from ..utils.data.audio import convert_to_stereo, resample_waveform


class Magi2Pipeline(BasePipeline):
    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16)
        self.scheduler = FlowMatchScheduler("MAGI-2")
        self.scheduler_audio = FlowMatchScheduler("MAGI-2")
        self.dit = None
        self.text_encoder = None
        self.processor = None
        self.turbo_vae = None
        self.audio_vae = None
        self.audio_codec = None
        self.wan_vae = None
        self.in_iteration_models = ("dit",)
        self.units = [
            Magi2Unit_ShapeChecker(),
            Magi2Unit_ParseReferences(),
            Magi2Unit_PromptEmbedder(),
            Magi2Unit_NoiseInitializer(),
            Magi2Unit_InputEmbedder(),
            Magi2Unit_FirstFrameEmbedder(),
            Magi2Unit_ReferenceEncoder(),
            Magi2Unit_PackedSequenceBuilder(),
        ]
        self.model_fn = model_fn_magi2

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = get_device_type(),
        model_configs: list[ModelConfig] = [],
        processor_config: ModelConfig = ModelConfig(model_id="Qwen/Qwen3.5-27B", origin_file_pattern="./"),
        audio_stats_config: ModelConfig = ModelConfig(model_id="sand-ai/MAGI-2", origin_file_pattern="audio_latent_stats.safetensors"),
        vram_limit: float = None,
        parallel_config=None,
    ):
        if parallel_config is not None and parallel_config.cfg_enabled:
            raise ValueError("MAGI-2 does not use CFG parallelism")

        pipe = Magi2Pipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)

        pipe.dit = model_pool.fetch_model("magi2_dit")
        pipe.text_encoder = model_pool.fetch_model("magi2_text_encoder")
        pipe.turbo_vae = model_pool.fetch_model("magi2_turbo_vaed")
        pipe.audio_vae = model_pool.fetch_model("magi2_ear_vae")
        pipe.wan_vae = model_pool.fetch_model("wan_video_vae")

        processor_config.download_if_necessary()
        pipe.processor = AutoProcessor.from_pretrained(processor_config.path, local_files_only=True)

        audio_stats_config.download_if_necessary()
        pipe.audio_codec = AudioVAE(pipe.audio_vae, audio_stats_config.path)

        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        height: int = 720,
        width: int = 1280,
        fps: float = 25.0,
        seconds: float = 10.0,
        seed: int = 42,
        num_inference_steps: int = 16,
        first_frame=None,
        reference_groups=None,
        progress_bar_cmd=tqdm,
    ):
        """Generate a joint video + audio sample in one pass (no CFG, no refiner).

        `height` and `width` are the output canvas in pixels; each must be a
        positive multiple of 16. The latent grid is (height//16, width//16).

        `fps` is the output frame rate, either 25.0 or 12.5. At 25 fps one extra
        copy of the last decoded frame is appended so the clip reaches `seconds`;
        at 12.5 fps no tail frame is added. `seconds` is the requested clip length.
        The video latent count is snapped to 1 + 4k and the audio latent count to
        ceil(clip_seconds * 44100 / 1024), so the returned clip may be slightly
        longer than requested.

        `first_frame` (I2AV) is an optional PIL image used as the clean first
        frame. It is center-cropped to the canvas aspect ratio, lanczos-resized,
        VAE-encoded, and held at diffusion time 0 for every denoising step. Pass
        None for pure text-to-audio-video.

        `reference_groups` (R2AV) is an optional list of dicts in request order;
        the prompt refers to them as ref_1, ref_2, ... Each entry is one of:

            {"type": "image",       "image": PIL.Image}
            {"type": "video",       "video": list[PIL.Image]}   # silent
            {"type": "audio",       "audio": Tensor[C, T], "sample_rate": int}
            {"type": "video_audio", "video": list[PIL.Image],
                                    "audio": Tensor[C, T], "sample_rate": int}

        Input contract: `video` frame lists must ALREADY be sampled at 12.5 fps
        (the reference-video rate); the pipeline never resamples their frame rate
        and re-samples them only for the Qwen vision tower. `audio` is a
        floating-point tensor of shape [C, T] with C in {1, 2}; `sample_rate` is
        its rate in Hz and is resampled to the audio VAE rate internally. A
        `video_audio` entry shares one ref_N slot between its frames and its
        soundtrack; align the two before passing them in. Reference images are
        fit into the nearest aspect bucket on black; reference videos are resized
        to the latent grid. Limits: at most 50 images, 10 videos, 10 standalone
        audios; each video/standalone audio runs 2-30 s, at most 60 s of either in
        all. All media must be loaded in memory by the caller; the pipeline does
        not read file paths. Pass None for generation without references.

        Returns (video, audio): video is a list of PIL images, audio is a
        [2, samples] float32 tensor at 44.1 kHz.
        """
        self.scheduler.set_timesteps(num_inference_steps, shift=7.0)
        self.scheduler_audio.set_timesteps(num_inference_steps, shift=3.0)
        inputs_shared = dict(
            cfg_scale=1.0, height=height, width=width, fps=fps, seconds=seconds,
            seed=seed, first_frame=first_frame, reference_groups=reference_groups,
        )
        inputs_posi, inputs_nega = {"prompt": prompt}, {}
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for step_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            audio_ts = self.scheduler_audio.timesteps[step_id]
            video_velocity, audio_velocity = self.cfg_guided_model_fn(
                self.model_fn, 1.0, inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, audio_timestep=audio_ts,
            )
            latents = self.step(self.scheduler, inputs_shared["latents"], step_id, video_velocity)
            inputs_shared["latents"] = Magi2Unit_FirstFrameEmbedder.hold(latents, inputs_shared["first_frame_latents"])
            inputs_shared["audio_latents"] = self.step(self.scheduler_audio, inputs_shared["audio_latents"], step_id, audio_velocity)
        self.load_models_to_device(["turbo_vae"])
        video = self.decode_video(inputs_shared["latents"], inputs_shared["tail_frames"])
        self.load_models_to_device(["audio_vae"])
        audio = self.output_audio_format_check(self.audio_codec.decode(inputs_shared["audio_latents"]))
        self.load_models_to_device([])
        return video, audio

    def decode_video(self, latents, tail_frames):
        video = self.turbo_vae.decode(latents[None].to(dtype=self.torch_dtype))
        frames = self.vae_output_to_video(video, min_value=-1, max_value=1)
        return frames + [frames[-1]] * tail_frames


class Magi2Unit_ShapeChecker(PipelineUnit):
    _SIZES = {
        "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (832, 624), "3:4": (624, 832), "1:1": (720, 720), "21:9": (1120, 480)},
        "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1120, 832), "3:4": (832, 1120), "1:1": (960, 960), "21:9": (1472, 640)},
    }

    def __init__(self):
        super().__init__(input_params=("height", "width", "fps", "seconds"), output_params=("grid", "audio_len", "tail_frames"))

    def process(self, pipe, height, width, fps, seconds):
        for name, size in (("height", height), ("width", width)):
            if not isinstance(size, int) or size <= 0 or size % 16:
                raise ValueError(f"{name} must be a positive multiple of 16, got {size!r}")
        if fps not in (25.0, 12.5):
            raise ValueError("MAGI-2 supports 25 or 12.5 fps")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be positive and finite")
        frames = seconds * fps
        if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6):
            frames = round(frames)
        tail = int(fps == 25.0)
        video_len = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
        clip_seconds = (1 + 4 * (video_len - 1) + tail) / fps
        audio_len = max(1, math.ceil(clip_seconds * 44100 / 1024))
        return {"grid": (video_len, height // 16, width // 16), "audio_len": audio_len, "tail_frames": tail}


class Magi2Unit_ParseReferences(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("reference_groups",), output_params=("reference_groups", "reference_split"))

    REFERENCE_VIDEO_FPS = 12.5
    MAX_REFERENCE_SECONDS = 30.0
    CLIP_SECONDS, TOTAL_SECONDS, SECONDS_SLACK = (2.0, 30.0), 60.0, 0.1
    REFERENCE_KEYS = {
        "image": {"type", "image"},
        "video": {"type", "video"},
        "audio": {"type", "audio", "sample_rate"},
        "video_audio": {"type", "video", "audio", "sample_rate"},
    }

    @classmethod
    def parse_groups(cls, groups):
        if groups is None:
            return []
        if not isinstance(groups, list):
            raise TypeError("reference_groups must be a list of media dictionaries")
        for index, group in enumerate(groups, 1):
            if not isinstance(group, dict) or not isinstance(group.get("type"), str):
                raise TypeError(f"reference {index} must be a dictionary with a media type")
            keys = cls.REFERENCE_KEYS.get(group["type"])
            if keys is None or group.keys() != keys:
                raise ValueError(f"invalid fields for reference {index}: {group['type']}")
            if "image" in group and not isinstance(group["image"], Image.Image):
                raise TypeError(f"reference {index} image must be a PIL image")
            if "video" in group:
                frames = group["video"]
                if not isinstance(frames, list) or not frames or not all(isinstance(frame, Image.Image) for frame in frames):
                    raise TypeError(f"reference {index} video must be a non-empty list of PIL images at 12.5 fps")
            if "audio" in group:
                waveform, rate = group["audio"], group["sample_rate"]
                if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2 or waveform.shape[0] not in (1, 2) or not waveform.shape[1] or not waveform.is_floating_point():
                    raise TypeError(f"reference {index} audio must be a non-empty float tensor [1 or 2, samples]")
                if type(rate) is not int or rate <= 0:
                    raise ValueError(f"reference {index} sample_rate must be a positive integer")
        return groups

    @staticmethod
    def split_groups(groups):
        images, videos, audios, parents = [], [], [], []
        for group in groups:
            if "image" in group:
                images.append(group["image"])
            elif "video" in group:
                videos.append(group["video"])
            if "audio" in group:
                audios.append((group["audio"], group["sample_rate"]))
                parents.append(len(videos) - 1 if "video" in group else -1)
        return images, videos, audios, parents

    @classmethod
    def _check_limits(cls, images, videos, audios, parents):
        standalone = [waveform.shape[-1] / rate for (waveform, rate), parent in zip(audios, parents) if parent == -1]
        for name, items, limit in (("images", images, 50), ("videos", videos, 10), ("standalone audios", standalone, 10)):
            if len(items) > limit:
                raise ValueError(f"at most {limit} reference {name}, got {len(items)}")
        low, high = cls.CLIP_SECONDS
        for name, durations in (("videos", [len(frames) / cls.REFERENCE_VIDEO_FPS for frames in videos]), ("standalone audios", standalone)):
            if any(not low - cls.SECONDS_SLACK <= s <= high + cls.SECONDS_SLACK for s in durations):
                raise ValueError(f"reference {name} must run {low:g}-{high:g} seconds each")
            if sum(durations) > cls.TOTAL_SECONDS + cls.SECONDS_SLACK * len(durations):
                raise ValueError(f"reference {name} must run at most {cls.TOTAL_SECONDS:g} seconds in all")

    def process(self, pipe, reference_groups):
        groups = self.parse_groups(reference_groups)
        images, videos, audios, parents = self.split_groups(groups)
        self._check_limits(images, videos, audios, parents)
        return {"reference_groups": groups, "reference_split": (images, videos, audios, parents)}


class Magi2Unit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True, input_params=("reference_groups",),
            input_params_posi={"prompt": "prompt"}, input_params_nega={},
            output_params=("prompt_embeds",), onload_model_names=("text_encoder",),
        )

    RULES = (
        "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
        "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
        "请结合参考素材理解后面的 User Prompt。\n\n"
    )
    USER_PROMPT_LABEL = "User Prompt:"
    USER_PROMPT_MARKER = "User Prompt:\n"
    AUDIO_PLACEHOLDER = "[音频素材]"
    MAX_PROMPT_TOKENS = 16384
    QWEN_VIDEO_FPS = 2.0
    QWEN_MAX_VIDEO_FRAMES = 768

    @staticmethod
    def _size_value(size, name: str) -> int:
        value = getattr(size, name, None)
        return int(value if value is not None else size[name])

    @classmethod
    def _qwen_video_frames(cls, frames, processor):
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

        source_fps = Magi2Unit_ParseReferences.REFERENCE_VIDEO_FPS
        frames = frames[:int(Magi2Unit_ParseReferences.MAX_REFERENCE_SECONDS * source_fps)]
        seconds = len(frames) / source_fps
        visual = processor.video_processor
        max_frames = min(cls.QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
        fps = min(cls.QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
        count = max(2, min(max_frames, round(seconds * fps)))
        width, height = frames[0].size
        height, width = smart_resize(
            num_frames=count, height=height, width=width,
            temporal_factor=visual.temporal_patch_size, factor=visual.patch_size * visual.merge_size,
            min_pixels=cls._size_value(visual.size, "shortest_edge"),
            max_pixels=cls._size_value(visual.size, "longest_edge"),
        )
        indices = [min(int((i + 0.5) * source_fps / fps), len(frames) - 1) for i in range(count)]
        return [frames[i].convert("RGB").resize((width, height), Image.Resampling.LANCZOS) for i in indices], fps

    @staticmethod
    def _find(ids: list[int], needle: list[int]) -> int:
        for index in range(len(ids) - len(needle) + 1):
            if ids[index : index + len(needle)] == needle:
                return index
        raise ValueError(f"missing Qwen marker {needle}")

    @classmethod
    def prepare_inputs(
        cls, processor: Any, prompt: str, groups: Sequence[dict[str, Any]] = (),
    ) -> tuple[dict[str, torch.Tensor], int]:
        content: list[dict[str, Any]] = [{"type": "text", "text": cls.RULES}]
        counts = dict.fromkeys(("figure", "video", "audio"), 0)
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            if "image" in group:
                kind = "figure"
                item = {"type": "image", "image": ImageOps.exif_transpose(group["image"]).convert("RGB")}
            elif "video" in group:
                kind = "video"
                frames, fps = cls._qwen_video_frames(group["video"], processor)
                width, height = frames[0].size
                metadata.append(VideoMetadata(
                    total_num_frames=len(frames), fps=fps, width=width, height=height,
                    duration=len(frames) / fps, frames_indices=list(range(len(frames))),
                ))
                item = {"type": "video", "video": frames}
            else:
                kind = "audio"
                item = {"type": "text", "text": cls.AUDIO_PLACEHOLDER}
            counts[kind] += 1
            content.extend((
                {"type": "text", "text": f"ref_{ordinal} / {kind}_{counts[kind]}: "},
                item,
                {"type": "text", "text": "\n"},
            ))
        content.append({"type": "text", "text": cls.USER_PROMPT_MARKER + prompt})

        tokenizer = processor.tokenizer
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > cls.MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {cls.MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=cls.QWEN_VIDEO_FPS)
        # Some local checkpoints (including Preview) store the VL template on
        # the tokenizer rather than in a separate processor chat_template file.
        template = None
        if not processor.chat_template:
            template = getattr(tokenizer, "chat_template", None)
            if not template:
                raise ValueError("the local Qwen3.5 processor/tokenizer has no chat template")
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            chat_template=template,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # Tokenize the newline and prompt separately: BPE may merge them and
        # the chat template may trim whitespace. Keep the closing chat tokens.
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(cls.USER_PROMPT_LABEL, add_special_tokens=False)
        separator = cls._find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key]
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.cat((old[:, :separator], old.new_tensor([fill]), old[:, prompt_end:]), dim=1)
        return {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}, separator + len(delimiter)

    def process(self, pipe, prompt, reference_groups):
        pipe.load_models_to_device(self.onload_model_names)
        inputs, start = self.prepare_inputs(pipe.processor, prompt, reference_groups)
        inputs = {k: v if k.startswith("pixel_values") else v.to(pipe.device) for k, v in inputs.items()}
        embeds, positions = pipe.text_encoder.embed(inputs)
        features = pipe.text_encoder(
            inputs_embeds=embeds, position_ids=positions, attention_mask=inputs["attention_mask"],
            output_hidden_states=[FEATURE_LAYER],
        )
        return {"prompt_embeds": features[0, start:].to(torch.bfloat16)}


class Magi2Unit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("grid", "audio_len", "seed"), output_params=("noise", "audio_noise"))

    @staticmethod
    def stream_seed(seed, stream):
        digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
        return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)

    def process(self, pipe, grid, audio_len, seed):
        noise = pipe.generate_noise((1, 48, *grid), self.stream_seed(seed, "base_video"), torch_dtype=torch.float32)[0]
        audio = pipe.generate_noise((1, audio_len, 64), self.stream_seed(seed, "base_audio"), torch_dtype=torch.float32)[0]
        return {"noise": noise, "audio_noise": audio}


class Magi2Unit_InputEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("noise", "audio_noise"), output_params=("latents", "audio_latents"))

    def process(self, pipe, noise, audio_noise):
        return {"latents": noise, "audio_latents": audio_noise}


class Magi2Unit_FirstFrameEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("first_frame", "grid", "latents"), output_params=("first_frame_latents", "latents"), onload_model_names=("wan_vae",))

    @staticmethod
    def hold(latents, first_frame):
        return latents if first_frame is None else torch.cat((first_frame, latents[:, 1:]), dim=1)

    @staticmethod
    def pixels(image, width, height, device):
        image = ImageOps.exif_transpose(image).convert("RGB")
        w, h = image.size
        if h / w > height / width:
            crop_w, crop_h = w, int(w * height / width)
        else:
            crop_w, crop_h = int(h * width / height), h
        left, top = (w - crop_w) / 2, (h - crop_h) / 2
        image = image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        return (2.0 * pixels - 1.0).to(device=device, dtype=torch.bfloat16)[:, None].float()

    def process(self, pipe, first_frame, grid, latents):
        if first_frame is None:
            return {"first_frame_latents": None}
        if pipe.wan_vae is None:
            raise ValueError("first_frame requires a Wan2.2 VAE checkpoint")
        pipe.load_models_to_device(self.onload_model_names)
        pixels = self.pixels(first_frame, grid[2] * 16, grid[1] * 16, pipe.device)
        first_frame_latents = pipe.wan_vae.encode([pixels], device=pipe.device)[0]
        return {"first_frame_latents": first_frame_latents, "latents": self.hold(latents, first_frame_latents)}


class Magi2Unit_ReferenceEncoder(PipelineUnit):
    REFERENCE_VIDEO_PIXELS = 896 * 512
    IMAGE_BUCKETS = (
        (1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360), (1440, 720),
        (720, 1440), (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048),
    )  # fmt: skip
    PAD_CELL = 16

    @classmethod
    def _select_bucket(cls, width: int, height: int) -> tuple[int, int]:
        return min(cls.IMAGE_BUCKETS, key=lambda size: abs(math.log(width / height) - math.log(size[0] / size[1])))

    @staticmethod
    def _contain_size(width: int, height: int, bucket_w: int, bucket_h: int) -> tuple[int, int]:
        if width / height > bucket_w / bucket_h:
            return bucket_w, round(height / width * bucket_w)
        if width / height < bucket_w / bucket_h:
            return round(width / height * bucket_h), bucket_h
        return bucket_w, bucket_h

    @classmethod
    def _cell_pad(cls, pad: int) -> int:
        return (pad + cls.PAD_CELL // 2) // cls.PAD_CELL * cls.PAD_CELL

    @classmethod
    def prepare_reference_image(cls, image) -> np.ndarray:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = cls._select_bucket(*image.size)
        fit_w, fit_h = cls._contain_size(*image.size, width, height)
        pad_w, pad_h = width - fit_w, height - fit_h
        left, right = cls._cell_pad(pad_w // 2), cls._cell_pad(pad_w - pad_w // 2)
        top, bottom = cls._cell_pad(pad_h // 2), cls._cell_pad(pad_h - pad_h // 2)
        size = (width - left - right, height - top - bottom)
        if min(size) < 1:
            left, top, size = pad_w // 2, pad_h // 2, (fit_w, fit_h)
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
        return np.asarray(canvas).copy()[None]

    @staticmethod
    def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16) -> tuple[int, int]:
        """Fit the closest aspect ratio on the latent grid without upscaling."""
        limit = min(width * height, max_pixels)
        cells = limit // (multiple * multiple)
        if cells < 1:
            raise ValueError(f"source area {width * height} cannot fit one {multiple}x{multiple} cell")
        if width % multiple == height % multiple == 0 and width * height <= limit:
            return width, height
        scale = math.sqrt(limit / (width * height))
        ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
        if min(ideal_w, ideal_h) < 1:
            return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
        candidates = set()
        for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
            for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
                if w * h <= cells:
                    candidates.add((w, h))
            if w <= cells:
                candidates.add((w, max(1, min(math.ceil(ideal_h), cells // w))))
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            if h <= cells:
                candidates.add((max(1, min(math.ceil(ideal_w), cells // h)), h))
        w, h = min(candidates, key=lambda s: (abs(math.log((s[0] / s[1]) / (width / height))), -s[0] * s[1]))
        return w * multiple, h * multiple

    @classmethod
    def prepare_reference_video(cls, frames) -> np.ndarray:
        frame_limit = int(Magi2Unit_ParseReferences.MAX_REFERENCE_SECONDS * Magi2Unit_ParseReferences.REFERENCE_VIDEO_FPS)
        size = cls.area_resize(*frames[0].size, cls.REFERENCE_VIDEO_PIXELS)
        frames = [np.asarray(frame.convert("RGB").resize(size, Image.Resampling.LANCZOS)) for frame in frames[:frame_limit]]
        return np.stack(frames + [frames[-1]] * ((1 - len(frames)) % 4))

    @staticmethod
    def prepare_reference_audio(waveform, sample_rate, target_rate):
        waveform = waveform[:, :int(Magi2Unit_ParseReferences.MAX_REFERENCE_SECONDS * sample_rate)].float()
        if not torch.isfinite(waveform).all():
            raise ValueError("reference audio has nonfinite samples")
        waveform = convert_to_stereo(resample_waveform(waveform, sample_rate, target_rate))
        rms = waveform.square().mean().sqrt()
        return waveform * (10 ** (-31 / 20) / rms.clamp_min(torch.finfo(waveform.dtype).tiny)).clamp_max(1.0)

    def __init__(self):
        super().__init__(input_params=("reference_split",), output_params=("reference_latents",))

    @staticmethod
    def video_latent(vae, frames, device):
        pixels = torch.from_numpy(frames).to(device).permute(3, 0, 1, 2).float().div_(127.5).sub_(1)
        return vae.encode([pixels], device=device)[0]

    def process(self, pipe, reference_split):
        images, videos, audios, parents = reference_split
        if not (images or videos or audios):
            return {"reference_latents": ([], [], [], [])}
        ref_images, ref_videos, ref_audios = [], [], []
        if images or videos:
            if pipe.wan_vae is None:
                raise ValueError("Visual references require a Wan2.2 VAE checkpoint")
            pipe.load_models_to_device(("wan_vae",))
            ref_images = [self.video_latent(pipe.wan_vae, self.prepare_reference_image(image), pipe.device) for image in images]
            ref_videos = [self.video_latent(pipe.wan_vae, self.prepare_reference_video(frames), pipe.device) for frames in videos]
        if audios:
            pipe.load_models_to_device(("audio_vae",))
            for waveform, sample_rate in audios:
                waveform = self.prepare_reference_audio(waveform, sample_rate, pipe.audio_codec.sample_rate)
                ref_audios.append(pipe.audio_codec.encode(waveform.to(pipe.device)))
        return {"reference_latents": (ref_audios, ref_images, ref_videos, parents)}


class Magi2Unit_PackedSequenceBuilder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True, input_params=("grid", "fps", "audio_len", "reference_latents"),
            input_params_posi={"prompt_embeds": "prompt_embeds"}, input_params_nega={},
            output_params=("packed_text", "coords", "modality", "valid", "reference_rows"),
        )

    @staticmethod
    def coords(shape, reference, positions, text_pos, device):
        t, h, w = shape
        indices = torch.meshgrid(
            torch.arange(t, device=device, dtype=torch.float32) if positions is None else positions.float(),
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32), indexing="ij",
        )
        positions = torch.stack(indices, dim=-1).reshape(-1, 3)
        if isinstance(text_pos, int):
            text_pos = torch.full((positions.shape[0],), text_pos, device=device, dtype=torch.float32)
        else:
            positions = torch.zeros_like(positions)
        sizes = torch.tensor([*shape, *reference], device=device, dtype=torch.float32)
        return torch.cat([text_pos[:, None], positions, sizes.expand(positions.shape[0], -1)], dim=-1)

    @staticmethod
    def video_positions(t, fps, seconds, device):
        zero = torch.zeros(1, device=device)
        if t == 1:
            return zero
        interval = (seconds - 1.0 / fps) / (t - 1)
        index = torch.arange(t - 1, device=device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + interval * (index + 0.5)]) * 5.0

    def pack_references(self, references, seconds, cursor, device):
        audios, images, videos, parents = references
        paired = {parent: k for k, parent in enumerate(parents) if parent >= 0}
        slots = [(('audio', k), clip.shape[0] / 43.066) for k, clip in enumerate(audios) if parents[k] < 0]
        slots += [(('image', k), 0.0) for k in range(len(images))]
        ref_fps = Magi2Unit_ParseReferences.REFERENCE_VIDEO_FPS
        for k, clip in enumerate(videos):
            span = (1 + 4 * (clip.shape[1] - 1)) / ref_fps
            if k in paired:
                span = max(span, audios[paired[k]].shape[0] / 43.066)
            slots.append((('video', k), span))
        positions = {}
        start = (seconds + 1.0) * 5.0
        for key, span in slots:
            positions[key] = (cursor, start)
            cursor += 1
            start += (span + 1.0) * 5.0
        coords, chunks = [], []
        for k, (audio, parent) in enumerate(zip(audios, parents)):
            group, offset = positions[('audio', k) if parent < 0 else ('video', parent)]
            shape = (audio.shape[0], 1, 1)
            ticks = offset + (torch.arange(shape[0], device=device, dtype=torch.float32) + 0.5) * (1 / 43.066) * 5.0
            coords.append(self.coords(shape, shape, ticks, group, device))
            chunks.append((AUDIO, audio))
        for kind, clips in (('image', images), ('video', videos)):
            for k, clip in enumerate(clips):
                group, offset = positions[(kind, k)]
                shape = tuple(clip.shape[1:])
                span = (1 + 4 * (shape[0] - 1)) / ref_fps
                ticks = offset + self.video_positions(shape[0], ref_fps, span, device)
                coords.append(self.coords(shape, shape, ticks, group, device))
                chunks.append((VIDEO, clip.flatten(1).T))
        return coords, chunks

    def process(self, pipe, grid, fps, audio_len, prompt_embeds, reference_latents):
        device = prompt_embeds.device
        t = grid[0]
        video_len = math.prod(grid)
        text_len = prompt_embeds.shape[0]
        seconds = max((1.0 + (t - 1) * 4) / fps, audio_len / 43.066)
        ref_coords, ref_chunks = self.pack_references(reference_latents, seconds, text_len + 3, device)
        valid = video_len + audio_len + text_len + sum(len(rows) for _, rows in ref_chunks)
        pad = -valid % parallel_context.get_sequence_world_size()
        video_t = self.video_positions(t, fps, seconds, device)
        audio_t = 0.0 + (torch.arange(audio_len, device=device, dtype=torch.float32) + 0.5) * (seconds / audio_len) * 5.0
        coords = torch.cat([
            self.coords(grid, grid, video_t, 0, device),
            self.coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, 1, device),
            self.coords((text_len, 1, 1), (1, 1, 1), None, torch.arange(2, text_len + 2, device=device).float(), device),
            *ref_coords,
            self.coords((pad, 1, 1), (pad, 1, 1), None, torch.zeros(pad, device=device), device),
        ])
        sizes = [(VIDEO, video_len), (AUDIO, audio_len), (TEXT, text_len)]
        sizes.extend((kind, len(rows)) for kind, rows in ref_chunks)
        sizes.append((TEXT, pad))
        modality = torch.cat([torch.full((count,), kind, device=device, dtype=torch.int64) for kind, count in sizes])
        text = torch.cat([prompt_embeds, prompt_embeds.new_zeros(pad, prompt_embeds.shape[1])])
        return {"packed_text": text, "coords": coords, "modality": modality, "valid": valid,
                "reference_rows": [rows for _, rows in ref_chunks]}


def model_fn_magi2(dit, latents, audio_latents, packed_text, coords, modality, valid, timestep, audio_timestep,
                         first_frame_latents=None, reference_rows=(), **kwargs):
    channels, t, h, w = latents.shape
    n_video, n_audio = t * h * w, audio_latents.shape[0]
    x = latents.new_zeros(coords.shape[0], 64)
    x[:n_video, :channels] = latents.flatten(1).T
    x[n_video:n_video + n_audio] = audio_latents
    start = valid - sum(len(rows) for rows in reference_rows)
    for rows in reference_rows:
        x[start:start + len(rows), :rows.shape[1]] = rows
        start += len(rows)
    times = x.new_zeros(coords.shape[0])
    times[:n_video] = timestep.to(x.device) / 1000.0
    if first_frame_latents is not None:
        times[:h * w] = 0
    times[n_video:n_video + n_audio] = audio_timestep.to(x.device) / 1000.0
    freqs = torch.exp(-math.log(10000) * torch.arange(32, dtype=torch.float32, device=x.device) / 32)
    args = (times * 1000)[:, None] * freqs[None]
    time_features = torch.cat([args.cos(), args.sin()], dim=-1)
    time_features[valid:] = 0
    out = dit(x, packed_text, coords, modality, time_features, valid)
    video = out[:n_video, :channels].reshape(t, h, w, channels).permute(3, 0, 1, 2)
    return video, out[n_video:n_video + n_audio]
