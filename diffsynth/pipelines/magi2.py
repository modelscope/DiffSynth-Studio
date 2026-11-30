import json, math, re
import os
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image, ImageOps
from tqdm import tqdm

from ..core import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowUniPCScheduler
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..models.magi2_preview_dit import Magi2PreviewDiT, Modality, VarlenHandler
from ..models.magi2_refiner_dit import Magi2RefinerDiT, FFAHandler, VarlenHandler as RefinerVarlenHandler
from ..models.magi2_text_encoder import Magi2TextEncoder
from ..models.magi2_turbo_vaed import Magi2TurboVAED
from ..models.magi2_audio_vae import Magi2AudioVAE
from ..models.wan_video_vae import WanVideoVAE38
from ..utils.data.audio import resample_waveform


class Magi2Pipeline(BasePipeline):

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16)
        self.scheduler = FlowUniPCScheduler(shift=7.0)
        self.scheduler_audio = FlowUniPCScheduler(shift=7.0)
        self.scheduler_refiner = FlowUniPCScheduler(shift=5.0)
        self.text_encoder: Magi2TextEncoder = None
        self.dit: Magi2PreviewDiT = None
        self.refiner_dit: Magi2RefinerDiT = None
        self.turbo_vae: Magi2TurboVAED = None
        self.audio_vae: Magi2AudioVAE = None
        self.vae: WanVideoVAE38 = None
        self.tokenizer = None
        self.in_iteration_models = ("dit",)
        self.in_iteration_models_refiner = ("refiner_dit",)
        self.units = [
            Magi2Unit_ShapeChecker(),
            Magi2Unit_ReferenceImageEmbedder(),
            Magi2Unit_PromptEmbedder(),
            Magi2Unit_FigureTokenPooler(),
            Magi2Unit_NoiseInitializer(),
            Magi2Unit_InputEmbedder(),
            Magi2Unit_PackedSequenceBuilder(),
        ]
        self.refiner_units = [
            Magi2Unit_RefinerPreparer(),
            Magi2Unit_RefinerSequenceBuilder(),
        ]
        self.model_fn = model_fn_magi2
        self.model_fn_refiner = model_fn_magi2_refiner
        self.compilable_models = ["dit", "refiner_dit"]

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = get_device_type(),
        model_configs: list[ModelConfig] = [],
        # Tokenizers
        tokenizer_config: ModelConfig = ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/"),
        # Optional
        vram_limit: float = None,
        parallel_config=None,
    ):
        pipe = Magi2Pipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)
        pipe.dit = model_pool.fetch_model("magi2_preview_dit")
        pipe.refiner_dit = model_pool.fetch_model("magi2_refiner_dit")
        pipe.text_encoder = model_pool.fetch_model("magi2_text_encoder")
        pipe.turbo_vae = model_pool.fetch_model("magi2_turbo_vaed")
        pipe.audio_vae = model_pool.fetch_model("magi2_audio_vae")
        pipe.vae = model_pool.fetch_model("wan_video_vae")
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            from transformers import AutoTokenizer
            pipe.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.path, padding_side="right")
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    def denoise(self, inputs_shared, inputs_posi, inputs_nega, video_cfg_scale, audio_cfg_scale, progress_bar_cmd=tqdm):
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(device=self.device)
            inputs_model = {
                **inputs_shared,
                "latents": inputs_shared["latents"].to(self.torch_dtype),
                "audio_latents": inputs_shared["audio_latents"].to(self.torch_dtype),
            }
            pred_posi = self.model_fn(
                **inputs_posi, **inputs_model, **models,
                timestep=timestep, progress_id=progress_id,
            )
            if video_cfg_scale != 1.0 or audio_cfg_scale != 1.0:
                pred_nega = self.model_fn(
                    **inputs_nega, **inputs_model, **models,
                    timestep=timestep, progress_id=progress_id,
                )
                video_pred = pred_nega[0] + video_cfg_scale * (pred_posi[0] - pred_nega[0])
                audio_pred = pred_nega[1] + audio_cfg_scale * (pred_posi[1] - pred_nega[1])
            else:
                video_pred, audio_pred = pred_posi
            inputs_shared["latents"] = self.step(
                self.scheduler, inputs_shared["latents"], progress_id=progress_id, noise_pred=video_pred,
            )
            inputs_shared["audio_latents"] = self.step(
                self.scheduler_audio, inputs_shared["audio_latents"], progress_id=progress_id, noise_pred=audio_pred,
            )
        return inputs_shared

    def denoise_refiner(self, inputs_shared, inputs_posi, inputs_nega, refiner_cfg_scale, progress_bar_cmd=tqdm):
        self.load_models_to_device(self.in_iteration_models_refiner)
        models = {name: getattr(self, name) for name in self.in_iteration_models_refiner}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler_refiner.timesteps)):
            timestep = timestep.unsqueeze(0).to(device=self.device)
            inputs_model = {
                **inputs_shared,
                "refiner_latents": inputs_shared["refiner_latents"].to(self.torch_dtype),
            }
            pred_posi = self.model_fn_refiner(
                **inputs_posi, **inputs_model, **models,
                timestep=timestep, progress_id=progress_id,
            )
            if refiner_cfg_scale != 1.0:
                pred_nega = self.model_fn_refiner(
                    **inputs_nega, **inputs_model, **models,
                    timestep=timestep, progress_id=progress_id,
                )
                video_pred = pred_nega + refiner_cfg_scale * (pred_posi - pred_nega)
            else:
                video_pred = pred_posi
            inputs_shared["refiner_latents"] = self.step(
                self.scheduler_refiner, inputs_shared["refiner_latents"], progress_id=progress_id, noise_pred=video_pred,
            )
        return inputs_shared

    def decode_audio(self, audio_latents):
        # The audio VAE computes fp32 (computation_dtype=float32 in its ModelConfig).
        waveform = self.audio_vae.decode(audio_latents.squeeze(0).T.to(torch.float32))
        # 512 -> 441 matches the orig 441/512 time-stretch to 44.1kHz.
        return resample_waveform(waveform.squeeze(0).float(), 512, 441).cpu()

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: str = None,
        video_cfg_scale: float = 5.0,
        audio_cfg_scale: float = 7.0,
        # Shape
        height: int = 512,
        width: int = 896,
        # Randomness
        seed: int = None,
        rand_device: str = "cpu",
        # Steps
        num_inference_steps: int = 100,
        shift: float = 7.0,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        progress_bar_cmd=tqdm,
        # Image to Video
        input_image=None,
        use_ref_for_uncond: bool = True,
        # Refiner
        use_refiner: bool = False,
        refiner_height: int = 1088,
        refiner_width: int = 1920,
        refiner_num_inference_steps: int = 5,
        refiner_shift: float = 5.0,
        refiner_cfg_scale: float = 2.0,
        noise_value: int = 220,
    ):
        """Generate a 10-second video with synchronized audio, optionally refined to high resolution."""
        if os.environ.get("MAGI2_DETERMINISTIC", "0") == "1":
            import random
            os.environ["MAGI_ATTENTION_DETERMINISTIC_MODE"] = "1"
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            random.seed(seed if seed is not None else 0)
            np.random.seed(seed if seed is not None else 0)
            torch.manual_seed(seed if seed is not None else 0)
            torch.cuda.manual_seed_all(seed if seed is not None else 0)
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, shift=shift)
        self.scheduler_audio.set_timesteps(num_inference_steps, shift=shift)
        cfg_scale = max(video_cfg_scale, audio_cfg_scale)
        if use_refiner:
            cfg_scale = max(cfg_scale, refiner_cfg_scale)

        # Parameters
        inputs_posi = {"prompt": prompt}
        inputs_nega = {"negative_prompt": negative_prompt if negative_prompt is not None else Magi2Unit_PromptEmbedder._DEFAULT_NEGATIVE_PROMPT}
        inputs_shared = {
            # unit_runner only encodes the negative prompt when cfg_scale != 1
            "cfg_scale": cfg_scale,
            "video_cfg_scale": video_cfg_scale, "audio_cfg_scale": audio_cfg_scale,
            "height": height, "width": width,
            "seed": seed, "rand_device": rand_device,
            "use_gradient_checkpointing": use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": use_gradient_checkpointing_offload,
            "input_image": input_image,
            "use_ref_for_uncond": use_ref_for_uncond,
            "refiner_height": refiner_height, "refiner_width": refiner_width,
            "noise_value": noise_value,
        }

        save_dir = os.environ.get("MAGI2_SAVE_LATENT_PATH")
        resume_stage = os.environ.get("MAGI2_RESUME_STAGE", "")
        resume_dir = os.environ.get("MAGI2_RESUME_PATH") or save_dir

        def _save_stage(name):
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                torch.save({"shared": inputs_shared, "posi": inputs_posi, "nega": inputs_nega},
                           os.path.join(save_dir, f"stage_{name}.pt"))

        def _load_stage(name):
            path = os.path.join(resume_dir, f"stage_{name}.pt")
            try:
                st = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                # Self-produced stage checkpoints contain dataclasses (VarlenHandler etc.).
                st = torch.load(path, map_location="cpu", weights_only=False)

            def dev(o):
                if torch.is_tensor(o):
                    return o.to(self.device)
                if isinstance(o, dict):
                    return {k: dev(v) for k, v in o.items()}
                if isinstance(o, (list, tuple)):
                    return type(o)(dev(v) for v in o)
                return o

            return dev(st["shared"]), dev(st["posi"]), dev(st["nega"])

        if resume_stage == "preview":
            inputs_shared, inputs_posi, inputs_nega = _load_stage("encoded")
        elif resume_stage in ("refiner", "decode"):
            src = "preview" if resume_stage == "refiner" else ("refiner" if use_refiner else "preview")
            inputs_shared, inputs_posi, inputs_nega = _load_stage(src)
        else:
            for unit in self.units:
                inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
            _save_stage("encoded")

        # Deterministic algorithms only for denoise (TE linear-attention SSM breaks under it).
        if os.environ.get("MAGI2_DETERMINISTIC", "0") == "1":
            torch.use_deterministic_algorithms(True)
            import torch._inductor.config as _ic
            _ic.dynamic_scale_rblock = False
            _ic.shape_padding = False
            _ic.comprehensive_padding = False
            _ic.benchmark_epilogue_fusion = False
            _ic.coordinate_descent_tuning = False

        # Denoise
        if resume_stage not in ("refiner", "decode"):
            inputs_shared = self.denoise(inputs_shared, inputs_posi, inputs_nega, video_cfg_scale, audio_cfg_scale, progress_bar_cmd)
        save_latent = os.environ.get("MAGI2_SAVE_LATENT_PATH")
        if save_latent:
            os.makedirs(save_latent, exist_ok=True)
            torch.save(
                {"latents": inputs_shared["latents"].cpu(), "audio_latents": inputs_shared["audio_latents"].cpu()},
                os.path.join(save_latent, "latent_post_preview.pt"),
            )
        _save_stage("preview")
        if use_refiner and resume_stage != "decode":
            self.scheduler_refiner.set_timesteps(refiner_num_inference_steps, shift=refiner_shift)
            for unit in self.refiner_units:
                inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
            inputs_shared = self.denoise_refiner(inputs_shared, inputs_posi, inputs_nega, refiner_cfg_scale, progress_bar_cmd)
            inputs_shared["latents"] = inputs_shared["refiner_latents"]
            _save_stage("refiner")

        # Decode
        self.load_models_to_device(["turbo_vae"])
        video = self.turbo_vae.decode(inputs_shared["latents"].to(dtype=self.torch_dtype))
        video = self.vae_output_to_video(video.float())
        self.load_models_to_device(["audio_vae"])
        audio = self.decode_audio(inputs_shared["audio_latents"])
        self.load_models_to_device([])
        return video, audio, Magi2Unit_NoiseInitializer._FPS * (2 if use_refiner else 1)


class Magi2Unit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width"),
            output_params=("height", "width"),
        )

    def process(self, pipe: Magi2Pipeline, height, width):
        height, width = pipe.check_resize_height_width(height, width)
        return {"height": height, "width": width}


class Magi2Unit_ReferenceImageEmbedder(PipelineUnit):
    _VAE_SCALE_FACTOR = 32
    _REFERENCE_HINT = "The first frame refers to <Figure 1>"

    def __init__(self):
        super().__init__(
            take_over=True,
            input_params=("input_image", "height", "width", "use_ref_for_uncond"),
            output_params=("ref_image_feat", "ref_image_feat_len", "ref_image_ids"),
            onload_model_names=("vae",),
        )

    @staticmethod
    def parse_image_paths(image):
        if image is None:
            return {}
        if not isinstance(image, str):
            return {"<Figure 1>": image}
        value = image.strip()
        if not value:
            return {}
        if value.startswith("{"):
            return {str(k): str(v) for k, v in json.loads(value).items()}
        return {"<Figure 1>": value}

    @staticmethod
    def parse_figure_id(token_key):
        match = re.search(r"\d+", token_key)
        return int(match.group()) if match else 1

    @staticmethod
    def ensure_figure_tokens(prompt):
        try:
            prompt_obj = json.loads(prompt)
            if not isinstance(prompt_obj, dict):
                raise ValueError("prompt JSON is not an object")
            prompt_obj["reference_layer"] = [Magi2Unit_ReferenceImageEmbedder._REFERENCE_HINT]
            return json.dumps(prompt_obj, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError, ValueError):
            return prompt + "reference_layer:" + Magi2Unit_ReferenceImageEmbedder._REFERENCE_HINT

    @staticmethod
    def load_image(image):
        if isinstance(image, str):
            image = Image.open(image)
        return ImageOps.exif_transpose(image).convert("RGB")

    @staticmethod
    def resizepad(image, th, tw):
        w, h = image.size
        scale = min(tw / w, th / h)
        target_w = max(1, int(round(w * scale)))
        target_h = max(1, int(round(h * scale)))
        resized = image.convert("RGB").resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tw, th), (255, 255, 255))
        canvas.paste(resized, ((tw - target_w) // 2, (th - target_h) // 2))
        return canvas

    def preprocess_image(self, pipe: Magi2Pipeline, image, height, width):
        image = self.load_image(image)
        max_length = max(height, width)
        if image.width > image.height:
            target_w = max_length
            target_h = int(image.height * max_length / image.width)
        else:
            target_h = max_length
            target_w = int(image.width * max_length / image.height)
        image = self.resizepad(image, target_h, target_w)
        target_h = target_h // self._VAE_SCALE_FACTOR * self._VAE_SCALE_FACTOR
        target_w = target_w // self._VAE_SCALE_FACTOR * self._VAE_SCALE_FACTOR
        if image.size != (target_w, target_h):
            image = image.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)
        pixels = (2.0 * pixels - 1.0).permute(2, 0, 1).unsqueeze(0)
        return pixels.to(device=pipe.device, dtype=pipe.torch_dtype).unsqueeze(2)[:, :3]

    def encode_image(self, pipe: Magi2Pipeline, image, height, width):
        pixels = self.preprocess_image(pipe, image, height, width)
        return pipe.vae.encode([pixels[0].float()], device=pipe.device)[0].unsqueeze(0)

    def process(self, pipe: Magi2Pipeline, inputs_shared, inputs_posi, inputs_nega):
        image_dict = self.parse_image_paths(inputs_shared.get("input_image"))
        if not image_dict:
            return inputs_shared, inputs_posi, inputs_nega
        pipe.load_models_to_device(self.onload_model_names)
        height, width = inputs_shared["height"], inputs_shared["width"]
        feats, figure_ids = [], []
        for token_key in sorted(image_dict.keys()):
            feats.append(self.encode_image(pipe, image_dict[token_key], height, width))
            figure_ids.append(self.parse_figure_id(token_key))
        ref_image_feat = torch.stack([f.squeeze(0) for f in feats], dim=0).unsqueeze(0)
        num_images = ref_image_feat.shape[1]
        latent_h, latent_w = int(ref_image_feat.shape[4]), int(ref_image_feat.shape[5])
        inputs_shared["ref_image_feat_len"] = torch.tensor([[[latent_h, latent_w]] * num_images], dtype=torch.long)
        inputs_shared["ref_image_ids"] = torch.tensor([figure_ids], dtype=torch.long)
        inputs_posi["prompt"] = self.ensure_figure_tokens(inputs_posi["prompt"])
        inputs_posi["ref_image_feat"] = ref_image_feat
        inputs_nega["ref_image_feat"] = (
            ref_image_feat if inputs_shared.get("use_ref_for_uncond", True) else torch.zeros_like(ref_image_feat)
        )
        return inputs_shared, inputs_posi, inputs_nega


class Magi2Unit_PromptEmbedder(PipelineUnit):
    _MAX_LENGTH = 7000
    _DEFAULT_NEGATIVE_PROMPT = (
        "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
        "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
        "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
        "background, three legs, many people in the background, walking backwards"
        ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
        "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
        "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
        "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
        "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
        "disorganized, messy, cheap sound"
        ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
        "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, "
        "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, "
        "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky "
        "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, "
        "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
        "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, "
        "off-key, autotune artifacts"
    )

    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("prompt_embeds",),
            onload_model_names=("text_encoder",),
        )

    @staticmethod
    def insert_cjk_split(tokenizer):
        from tokenizers import Regex, pre_tokenizers
        cjk_split = pre_tokenizers.Split(
            pattern=Regex(
                r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
            ),
            behavior="isolated",
        )
        tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [cjk_split, tokenizer.backend_tokenizer.pre_tokenizer]
        )
        tokenizer._magi2_cjk_split = True

    @staticmethod
    def json_to_compact_markdown(raw_json):
        def strip_empty(obj):
            if isinstance(obj, dict):
                return {
                    key: value
                    for key, value in ((key, strip_empty(value)) for key, value in obj.items())
                    if value is not None and value != [] and value != {}
                }
            if isinstance(obj, list):
                return [strip_empty(value) for value in obj if value is not None]
            return obj

        def one_line(value):
            if value is None:
                return ""
            if not isinstance(value, str):
                value = str(value)
            return " ".join(value.split())

        def as_dict(value):
            return value if isinstance(value, dict) else {}

        def as_list(value):
            if value is None:
                return []
            return value if isinstance(value, list) else [value]

        def pick(values, keys):
            return [
                (key, values[key])
                for key in keys
                if key in values and values[key] not in (None, [], {})
            ]

        if isinstance(raw_json, str):
            obj = json.loads(raw_json.strip())
        else:
            obj = raw_json

        obj = strip_empty(obj)
        if not isinstance(obj, dict) or "global_layer" not in obj:
            return (
                raw_json
                if isinstance(raw_json, str)
                else json.dumps(raw_json, ensure_ascii=False)
            )

        global_layer = as_dict(obj.get("global_layer"))
        dynamic_layer = as_dict(obj.get("dynamic_layer"))
        reference_layer = obj.get("reference_layer", [])

        lines = []
        context = one_line(global_layer.get("context"))
        description = one_line(global_layer.get("description"))
        if context or description:
            lines.append(f"context: {context}" if context else "context")
            if description:
                lines.append(description)

        aesthetics = as_dict(global_layer.get("aesthetics"))
        aesthetic_parts = []
        for label, key in (
            ("style", "style"),
            ("mood", "mood_atmosphere"),
            ("color", "color_scheme"),
        ):
            value = one_line(aesthetics.get(key))
            if value:
                aesthetic_parts.append(f"{label}={value}")
        if aesthetic_parts:
            lines.append("aesthetics: " + "; ".join(aesthetic_parts))

        audio = as_dict(global_layer.get("audio_baseline"))
        dialogue = as_dict(audio.get("dialogue"))
        audio_parts = []
        language = one_line(dialogue.get("language"))
        speakers = as_list(dialogue.get("speaker_tags"))
        ambience = one_line(audio.get("ambience"))
        if language:
            audio_parts.append(f"language={language}")
        if speakers:
            audio_parts.append("speakers=" + ",".join(map(one_line, speakers)))
        if ambience:
            audio_parts.append(f"ambience={ambience}")
        if audio_parts:
            lines.append("audio: " + "; ".join(audio_parts))

        subjects = global_layer.get("alive_subjects_static")
        if isinstance(subjects, list) and subjects:
            lines.append("subjects:")
            for subject in subjects:
                if not isinstance(subject, dict):
                    continue
                sid = one_line(subject.get("subject_id"))
                desc = one_line(subject.get("description"))
                position = one_line(subject.get("position"))
                orientation = one_line(subject.get("orientation"))
                attrs = []
                for key, value in pick(
                    as_dict(subject.get("visual_attributes")),
                    ["gender", "age_group", "ethnicity", "clothing", "appearance_details"],
                ):
                    value = one_line(value)
                    if value:
                        attrs.append(f"{key}={value}")
                row = " - " + " | ".join([part for part in [sid, desc] if part])
                extra = "; ".join([part for part in [position, orientation] if part])
                if extra:
                    row += f" ({extra})"
                if attrs:
                    row += " :: " + "; ".join(attrs)
                lines.append(row)

        objects = global_layer.get("objects_static")
        if isinstance(objects, list) and objects:
            lines.append("objects:")
            for obj_item in objects:
                if not isinstance(obj_item, dict):
                    continue
                oid = one_line(obj_item.get("object_id"))
                desc = one_line(obj_item.get("description"))
                shape = one_line(obj_item.get("shape_and_color"))
                position = one_line(obj_item.get("position"))
                row = " - " + " | ".join([part for part in [oid, desc] if part])
                details = "; ".join([part for part in [shape, position] if part])
                if details:
                    row += " :: " + details
                lines.append(row)

        segments = dynamic_layer.get("timeline_segments")
        if isinstance(segments, list) and segments:
            lines.append("timeline:")
            for segment in segments:
                if not isinstance(segment, dict):
                    continue
                basic = as_dict(segment.get("segment_basic_info"))
                timestamp = one_line(basic.get("timestamp_range"))
                desc = one_line(basic.get("segment_description"))
                head = f" - {timestamp}" if timestamp else " -"
                if desc:
                    head += f" {desc}"
                lines.append(head.rstrip())

                segment_audio = as_dict(segment.get("audio"))
                for dialogue_line in segment_audio.get("dialogue_lines", []) or []:
                    if not isinstance(dialogue_line, dict):
                        continue
                    speaker = one_line(dialogue_line.get("speaker"))
                    text = one_line(dialogue_line.get("text"))
                    timestamp = one_line(dialogue_line.get("timestamp"))
                    if text:
                        prefix = (
                            f"   - dialogue {speaker}: " if speaker else "   - dialogue: "
                        )
                        line = prefix + text
                        if timestamp:
                            line += f" ({timestamp})"
                        lines.append(line)

                for alive in segment.get("alive_subjects", []) or []:
                    if not isinstance(alive, dict):
                        continue
                    sid = one_line(alive.get("subject_id"))
                    action = as_dict(alive.get("action"))
                    parts = [
                        one_line(action.get("primary_action")),
                        one_line(action.get("interaction")),
                        one_line(action.get("facial_expression")),
                    ]
                    parts = [part for part in parts if part]
                    if parts:
                        lines.append(f"   - action {sid}: " + "; ".join(parts))

                for obj_item in segment.get("objects", []) or []:
                    if not isinstance(obj_item, dict):
                        continue
                    oid = one_line(obj_item.get("object_id"))
                    state = as_dict(obj_item.get("dynamic_state"))
                    parts = [
                        one_line(state.get("state_change")),
                        one_line(state.get("motion_detail")),
                    ]
                    parts = [part for part in parts if part]
                    if parts:
                        lines.append(f"   - objects {oid}: " + "; ".join(parts))

        if isinstance(reference_layer, list):
            lines.extend(str(line) for line in reference_layer if str(line).strip())

        return "\n".join(line for line in lines if line.strip())

    @staticmethod
    def normalize_prompt(prompt):
        try:
            parsed_json = json.loads(prompt)
            if isinstance(parsed_json, (dict, list)):
                return Magi2Unit_PromptEmbedder.json_to_compact_markdown(prompt)
        except (json.JSONDecodeError, TypeError):
            pass
        return prompt

    def encode_prompt(self, pipe: Magi2Pipeline, prompt):
        if not getattr(pipe.tokenizer, "_magi2_cjk_split", False):
            self.insert_cjk_split(pipe.tokenizer)
        prompt = self.normalize_prompt(prompt)
        if getattr(pipe.text_encoder, "vram_management_enabled", False):
            device = pipe.device
        else:
            device = next(pipe.text_encoder.parameters()).device
        inputs = pipe.tokenizer(
            [prompt],
            return_tensors="pt",
            padding="longest",
            max_length=self._MAX_LENGTH,
            truncation=True,
        ).to(device)
        return pipe.text_encoder(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).to(pipe.torch_dtype)

    def process(self, pipe: Magi2Pipeline, prompt):
        if prompt is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        prompt_embeds = self.encode_prompt(pipe, prompt)
        return {"prompt_embeds": prompt_embeds}


class Magi2Unit_FigureTokenPooler(PipelineUnit):
    def __init__(self):
        super().__init__(
            take_over=True,
            input_params=("ref_image_ids",),
            output_params=("special_token_embeds",),
        )

    @staticmethod
    def get_target_token_indices(pipe: Magi2Pipeline, prompt, target_str):
        if not target_str:
            return None
        prompt = Magi2Unit_PromptEmbedder.normalize_prompt(prompt)
        if not getattr(pipe.tokenizer, "_magi2_cjk_split", False):
            Magi2Unit_PromptEmbedder.insert_cjk_split(pipe.tokenizer)
        inputs = pipe.tokenizer(
            [prompt],
            return_tensors="pt",
            padding="longest",
            return_offsets_mapping=True,
            max_length=Magi2Unit_PromptEmbedder._MAX_LENGTH,
            truncation=True,
        )
        offsets = inputs["offset_mapping"][0]
        start_char_idx = prompt.find(target_str)
        if start_char_idx == -1:
            return None
        end_char_idx = start_char_idx + len(target_str)
        indices = []
        for index, (start, end) in enumerate(offsets):
            if start == 0 and end == 0 and index != 0:
                continue
            if max(start, start_char_idx) < min(end, end_char_idx):
                indices.append(index)
        return indices

    def get_special_token(self, pipe: Magi2Pipeline, prompt, figure_ids, text_feature):
        embeddings = []
        for figure_id in figure_ids.reshape(-1).tolist():
            indices = self.get_target_token_indices(pipe, prompt, f"<Figure {int(figure_id)}>")
            if indices:
                embeddings.append(text_feature[0, indices, :].mean(dim=0).clone())
            else:
                embeddings.append(
                    torch.zeros(text_feature.shape[-1], device=text_feature.device, dtype=text_feature.dtype)
                )
        return torch.stack(embeddings, dim=0)

    def process(self, pipe: Magi2Pipeline, inputs_shared, inputs_posi, inputs_nega):
        figure_ids = inputs_shared.get("ref_image_ids")
        prompt_embeds = inputs_posi.get("prompt_embeds")
        if figure_ids is None or prompt_embeds is None:
            return inputs_shared, inputs_posi, inputs_nega
        special_token_embeds = self.get_special_token(
            pipe, inputs_posi["prompt"], figure_ids, prompt_embeds
        ).unsqueeze(0)
        inputs_posi["special_token_embeds"] = special_token_embeds
        inputs_nega["special_token_embeds"] = special_token_embeds
        return inputs_shared, inputs_posi, inputs_nega


class Magi2Unit_NoiseInitializer(PipelineUnit):
    _SECONDS = 10.0
    _FPS = 12.5
    _VAE_STRIDE_T = 8
    _AUDIO_LATENT_FPS = 25.0
    _Z_DIM = 48
    _AUDIO_LATENT_DIM = 64

    def __init__(self):
        super().__init__(
            input_params=("height", "width", "seed", "rand_device"),
            output_params=("noise", "audio_noise"),
        )

    def process(self, pipe: Magi2Pipeline, height, width, seed, rand_device):
        video_frame_length = round(self._SECONDS * self._FPS * 2)
        video_latent_t = (video_frame_length - 1) // self._VAE_STRIDE_T + 1
        audio_latent_l = round(self._SECONDS * self._AUDIO_LATENT_FPS)
        # orig draws video then audio sequentially from the global CUDA RNG seeded once.
        torch.cuda.manual_seed_all(seed if seed is not None else 0)
        noise = torch.randn(
            (1, self._Z_DIM, video_latent_t, height // 16, width // 16),
            device=pipe.device, dtype=torch.float32,
        )
        audio_noise = torch.randn(
            (1, audio_latent_l, self._AUDIO_LATENT_DIM),
            device=pipe.device, dtype=torch.float32,
        )
        return {"noise": noise, "audio_noise": audio_noise}


class Magi2Unit_InputEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("noise", "audio_noise"),
            output_params=("latents", "audio_latents", "input_latents"),
        )

    def process(self, pipe: Magi2Pipeline, noise, audio_noise):
        return {"latents": noise, "audio_latents": audio_noise, "input_latents": None}


class Magi2Unit_PackedSequenceBuilder(PipelineUnit):
    _TIME_CHANNEL_DIM = 64
    _AUDIO_ROPE_COMPRESSION = 8

    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={
                "prompt_embeds": "prompt_embeds",
                "ref_image_feat": "ref_image_feat",
                "special_token_embeds": "special_token_embeds",
            },
            input_params_nega={
                "prompt_embeds": "prompt_embeds",
                "ref_image_feat": "ref_image_feat",
                "special_token_embeds": "special_token_embeds",
            },
            input_params=("latents", "audio_latents", "ref_image_feat_len"),
            output_params=("packed",),
        )

    @staticmethod
    def get_coords(shape, ref_feat_shape, offset_thw=(0, 0, 0), device=None, dtype=torch.float32):
        ori_t, ori_h, ori_w = shape
        ref_t, ref_h, ref_w = ref_feat_shape
        offset_t, offset_h, offset_w = offset_thw
        time_rng = torch.arange(ori_t, device=device, dtype=dtype) + offset_t
        height_rng = torch.arange(ori_h, device=device, dtype=dtype) + offset_h
        width_rng = torch.arange(ori_w, device=device, dtype=dtype) + offset_w
        time_grid, height_grid, width_grid = torch.meshgrid(time_rng, height_rng, width_rng, indexing="ij")
        coords_flat = torch.stack([time_grid, height_grid, width_grid], dim=-1).reshape(-1, 3)
        meta = torch.tensor([ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], device=device, dtype=dtype)
        return torch.cat([coords_flat, meta.expand(coords_flat.size(0), -1)], dim=-1)

    @staticmethod
    def sinusoidal_embedding_1d(dim, position):
        position = position.to(torch.float32) * 1000.0
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=position.device)
            / half
        )
        args = position[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    @staticmethod
    def ref_image_token_nums(ref_image_feat, ref_image_feat_len):
        if ref_image_feat is None or ref_image_feat_len is None:
            return []
        return [
            int(ref_image_feat_len[0, k, 0]) * int(ref_image_feat_len[0, k, 1])
            for k in range(ref_image_feat.shape[1])
        ]

    @staticmethod
    def pack_tokens(
        latents, audio_latents, prompt_embeds,
        ref_image_feat=None, special_token_embeds=None, ref_image_token_nums=(),
    ):
        video_tokens = rearrange(latents[0], "c t h w -> (t h w) c")
        tensors = [video_tokens, audio_latents[0], prompt_embeds[0]]
        if ref_image_feat is not None and special_token_embeds is not None:
            for k, num in enumerate(ref_image_token_nums):
                tensors.append(special_token_embeds[0, k].unsqueeze(0))
                tensors.append(rearrange(ref_image_feat[0, k], "c t h w -> (t h w) c")[:num])
        max_channel = max(t.shape[-1] for t in tensors)
        return torch.cat(
            [
                F.pad(t.to(device=latents.device, dtype=latents.dtype), (0, max_channel - t.shape[-1]))
                for t in tensors
            ],
            dim=0,
        )

    @staticmethod
    def time_token_sequence(packed, t):
        nv, na, nt = packed["video_token_num"], packed["audio_feat_len"], packed["txt_feat_len"]
        device = packed["coords_mapping"].device
        parts = [t.expand(nv), t.expand(na), torch.zeros(nt, device=device)]
        for num in packed["ref_image_token_nums"]:
            parts.append(torch.zeros(1 + num, device=device))
        raw_t = torch.cat(parts)
        return Magi2Unit_PackedSequenceBuilder.sinusoidal_embedding_1d(
            Magi2Unit_PackedSequenceBuilder._TIME_CHANNEL_DIM, raw_t
        )

    @staticmethod
    def unpack_output(x, packed):
        nv, na = packed["video_token_num"], packed["audio_feat_len"]
        t, h, w = packed["video_shape"]
        video = rearrange(
            x[:nv, : packed["video_channel"]], "(t h w) c -> c t h w", t=t, h=h, w=w
        ).unsqueeze(0)
        audio = x[nv : nv + na, : packed["audio_channel"]].unsqueeze(0)
        return video, audio

    def process(
        self, pipe: Magi2Pipeline, latents, audio_latents, prompt_embeds,
        ref_image_feat=None, special_token_embeds=None, ref_image_feat_len=None,
    ):
        if latents is None or audio_latents is None or prompt_embeds is None:
            return {}
        _, video_channel, t, h, w = latents.shape
        audio_channel = audio_latents.shape[2]
        na = audio_latents.shape[1]
        nt = prompt_embeds.shape[1]
        nv = t * h * w
        # Coords stay fp32 (orig rope precision) regardless of latents dtype.
        device, dtype = latents.device, torch.float32
        ref_nums = (
            self.ref_image_token_nums(ref_image_feat, ref_image_feat_len)
            if special_token_embeds is not None else []
        )
        coords = [
            self.get_coords((t, h, w), (t, h, w), device=device, dtype=dtype),
            self.get_coords(
                (na, 1, 1),
                ((na - 1) // self._AUDIO_ROPE_COMPRESSION + 1, 1, 1),
                device=device, dtype=dtype,
            ),
            self.get_coords((nt, 1, 1), (1, 1, 1), offset_thw=(-nt, 0, 0), device=device, dtype=dtype),
        ]
        seqlens = [nv, na, nt]
        maps = [int(Modality.VIDEO), int(Modality.AUDIO), int(Modality.TEXT)]
        for k, num in enumerate(ref_nums):
            h_i, w_i = int(ref_image_feat_len[0, k, 0]), int(ref_image_feat_len[0, k, 1])
            t_off = t + 2 + k
            coords.append(
                torch.tensor([[t_off, -1, -1, 1, h_i, w_i, 1, h_i, w_i]], device=device, dtype=dtype)
            )
            coords.append(
                self.get_coords((1, h_i, w_i), (1, h_i, w_i), offset_thw=(t_off, 0, 0), device=device, dtype=dtype)[:num]
            )
            seqlens.extend([1, num])
            maps.extend([int(Modality.TEXT), int(Modality.VIDEO)])
        coords_mapping = torch.cat(coords, dim=0)
        modality_mapping = torch.repeat_interleave(
            torch.tensor(maps, device=device),
            torch.tensor(seqlens, device=device),
        ).to(torch.int32)
        total = nv + na + nt + sum(ref_nums) + len(ref_nums)
        cu_seqlens = torch.tensor([0, total], dtype=torch.int32, device=device)
        varlen_handler = VarlenHandler(
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=total, max_seqlen_k=total,
        )
        return {
            "packed": {
                "coords_mapping": coords_mapping,
                "modality_mapping": modality_mapping,
                "varlen_handler": varlen_handler,
                "video_token_num": nv,
                "audio_feat_len": na,
                "txt_feat_len": nt,
                "video_shape": (t, h, w),
                "video_channel": video_channel,
                "audio_channel": audio_channel,
                "ref_image_token_nums": ref_nums,
            }
        }


def model_fn_magi2(
    dit: Magi2PreviewDiT,
    latents=None,
    audio_latents=None,
    prompt_embeds=None,
    packed=None,
    timestep=None,
    progress_id=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    ref_image_feat=None,
    special_token_embeds=None,
    **kwargs,
):
    t = timestep.reshape(-1)[0].to(device=latents.device, dtype=torch.float32) / 1000.0
    if prompt_embeds is not None and prompt_embeds.device != latents.device:
        prompt_embeds = prompt_embeds.to(latents.device)
    if ref_image_feat is not None and ref_image_feat.device != latents.device:
        ref_image_feat = ref_image_feat.to(latents.device)
    if special_token_embeds is not None and special_token_embeds.device != latents.device:
        special_token_embeds = special_token_embeds.to(latents.device)
    x = Magi2Unit_PackedSequenceBuilder.pack_tokens(
        latents, audio_latents, prompt_embeds,
        ref_image_feat=ref_image_feat, special_token_embeds=special_token_embeds,
        ref_image_token_nums=packed["ref_image_token_nums"],
    )
    time_token_sequence = Magi2Unit_PackedSequenceBuilder.time_token_sequence(packed, t)
    output = dit(
        x,
        packed["coords_mapping"],
        packed["modality_mapping"],
        packed["varlen_handler"],
        time_token_sequence,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    video, audio = Magi2Unit_PackedSequenceBuilder.unpack_output(output, packed)
    return video.float(), audio.float()


class Magi2Unit_RefinerPreparer(PipelineUnit):
    _VAE_STRIDE = 16
    _NUM_TRAIN_TIMESTEPS = 1000
    _LINEAR_START = 0.00085
    _LINEAR_END = 0.0120

    def __init__(self):
        super().__init__(
            input_params=("latents", "refiner_height", "refiner_width", "noise_value", "seed", "rand_device"),
            output_params=("refiner_latents", "refiner_height", "refiner_width"),
        )

    @staticmethod
    def zero_snr_sigmas(n=1000, do_append_zero=False, flip=True):
        num_timesteps = Magi2Unit_RefinerPreparer._NUM_TRAIN_TIMESTEPS
        betas = torch.linspace(
            Magi2Unit_RefinerPreparer._LINEAR_START ** 0.5,
            Magi2Unit_RefinerPreparer._LINEAR_END ** 0.5,
            num_timesteps, dtype=torch.float64,
        ) ** 2
        alphas = 1.0 - betas.numpy()
        alphas_cumprod = np.cumprod(alphas, axis=0)
        if n < num_timesteps:
            timesteps = np.linspace(num_timesteps - 1, 0, n, endpoint=False).astype(int)[::-1]
            alphas_cumprod = alphas_cumprod[timesteps]
        elif n > num_timesteps:
            raise ValueError(f"n must be <= {num_timesteps}, got {n}")
        alphas_cumprod = torch.tensor(alphas_cumprod, dtype=torch.float32)
        sigmas = alphas_cumprod.sqrt()
        sigma_0 = sigmas[0].clone()
        sigma_t = sigmas[-1].clone()
        sigmas -= sigma_t
        sigmas *= sigma_0 / (sigma_0 - sigma_t)
        sigmas = torch.flip(sigmas, (0,))
        if do_append_zero:
            sigmas = torch.cat([sigmas, sigmas.new_zeros([1])])
        return torch.flip(sigmas, (0,)) if flip else sigmas

    def process(self, pipe: Magi2Pipeline, latents, refiner_height, refiner_width, noise_value, seed, rand_device):
        if latents is None:
            return {}
        refiner_height = refiner_height // self._VAE_STRIDE * self._VAE_STRIDE
        refiner_width = refiner_width // self._VAE_STRIDE * self._VAE_STRIDE
        refiner_latents = F.interpolate(
            latents,
            size=(latents.shape[2] * 2 - 1, refiner_height // self._VAE_STRIDE, refiner_width // self._VAE_STRIDE),
            mode="trilinear", align_corners=True,
        )
        if noise_value != 0:
            noise = pipe.generate_noise(
                refiner_latents.shape, seed=seed, rand_device=rand_device,
                rand_torch_dtype=torch.float32, torch_dtype=torch.float32,
            )
            sigma = self.zero_snr_sigmas()[noise_value].to(refiner_latents.device)
            refiner_latents = refiner_latents * sigma + noise * (1 - sigma ** 2) ** 0.5
        return {"refiner_latents": refiner_latents, "refiner_height": refiner_height, "refiner_width": refiner_width}


class Magi2Unit_RefinerSequenceBuilder(PipelineUnit):
    _BLOCK_SIZES = (8, 4, 4)
    _BLOCK_RADII = (2, 2, 2)

    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt_embeds": "prompt_embeds"},
            input_params_nega={"prompt_embeds": "prompt_embeds"},
            input_params=("refiner_latents",),
            output_params=("refiner_packed",),
        )

    @staticmethod
    def _dim_block_sizes(dim_size, block_size, device):
        sizes = torch.full((math.ceil(dim_size / block_size),), block_size, device=device, dtype=torch.int32)
        sizes[-1] = dim_size - block_size * (sizes.numel() - 1)
        return sizes

    @classmethod
    def _build_video_block_ranges(cls, patch_nums, block_sizes, device):
        t_num, h_num, w_num = patch_nums
        bs_t, bs_h, bs_w = block_sizes
        t_sizes = cls._dim_block_sizes(t_num, bs_t, device)
        h_sizes = cls._dim_block_sizes(h_num, bs_h, device)
        w_sizes = cls._dim_block_sizes(w_num, bs_w, device)
        block_sizes_tensor = (t_sizes[:, None, None] * h_sizes[None, :, None] * w_sizes[None, None, :]).flatten()
        ends = torch.cumsum(block_sizes_tensor, dim=0)
        starts = ends - block_sizes_tensor
        return torch.stack([starts, ends], dim=1).contiguous()

    @classmethod
    def _build_block_order(cls, patch_nums, block_sizes, valid_token_num, device):
        video_token_num = math.prod(patch_nums)
        video_token_indices = torch.arange(video_token_num, device=device, dtype=torch.int32).view(*patch_nums)
        padded_nums = tuple(
            math.ceil(patch_num / block_size) * block_size
            for patch_num, block_size in zip(patch_nums, block_sizes)
        )
        padded_video_token_indices = torch.full(padded_nums, -1, dtype=torch.int32, device=device)
        padded_video_token_indices[: patch_nums[0], : patch_nums[1], : patch_nums[2]] = video_token_indices
        bs_t, bs_h, bs_w = block_sizes
        padded_video_token_indices = (
            padded_video_token_indices.view(
                padded_nums[0] // bs_t, bs_t,
                padded_nums[1] // bs_h, bs_h,
                padded_nums[2] // bs_w, bs_w,
            )
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .view(-1)
        )
        video_order = padded_video_token_indices[padded_video_token_indices >= 0]
        tail_indices = torch.arange(video_token_num, valid_token_num, device=device, dtype=torch.int32)
        token_order = torch.cat([video_order, tail_indices], dim=0)
        token_restore_order = torch.empty_like(token_order)
        token_restore_order[token_order] = torch.arange(token_order.numel(), device=device, dtype=torch.int32)
        block_grid_shape = tuple(
            math.ceil(patch_num / block_size)
            for patch_num, block_size in zip(patch_nums, block_sizes)
        )
        video_block_ranges = cls._build_video_block_ranges(patch_nums, block_sizes, device)
        return token_order, token_restore_order, video_block_ranges, block_grid_shape

    @staticmethod
    def _max_range_len(ranges):
        if ranges.numel() == 0:
            return 0
        lengths = ranges[:, 1].to(torch.int64) - ranges[:, 0].to(torch.int64)
        return int(lengths.max().item())

    @staticmethod
    def _cat_ranges(*ranges, device):
        valid_ranges = [r for r in ranges if r is not None and r.numel() > 0]
        if valid_ranges:
            return torch.cat(valid_ranges, dim=0).to(dtype=torch.int32).contiguous()
        return torch.empty((0, 2), device=device, dtype=torch.int32)

    @staticmethod
    def _dense_context_q_ranges(q_range, block_size, device):
        q_start, q_end = q_range
        if q_end <= q_start:
            return torch.empty((0, 2), device=device, dtype=torch.int32)
        q_starts = torch.arange(q_start, q_end, max(1, block_size), device=device, dtype=torch.int32)
        q_ends = torch.clamp(q_starts + max(1, block_size), max=q_end)
        return torch.stack((q_starts, q_ends), dim=1).contiguous()

    @classmethod
    def _build_grid_window_ranges(cls, block_ranges_tensor, block_grid_shape, radius, device):
        num_blocks = int(block_ranges_tensor.shape[0])
        if num_blocks == 0:
            empty = torch.empty((0, 2), device=device, dtype=torch.int32)
            return empty, empty, 0
        nt, nh, nw = block_grid_shape
        rt, rh, rw = radius
        q_block = torch.arange(num_blocks, device=device, dtype=torch.int64)
        q_t = q_block // (nh * nw)
        q_h = (q_block // nw) % nh
        q_w = q_block % nw
        q_ranges_by_block = block_ranges_tensor[q_block]
        q_ranges_parts, k_ranges_parts = [], []
        for dt in range(-rt, rt + 1):
            kt = q_t + dt
            valid_t = (kt >= 0) & (kt < nt)
            if not bool(valid_t.any()):
                continue
            for dh in range(-rh, rh + 1):
                kh = q_h + dh
                valid_th = valid_t & (kh >= 0) & (kh < nh)
                if not bool(valid_th.any()):
                    continue
                for dw in range(-rw, rw + 1):
                    kw = q_w + dw
                    valid = valid_th & (kw >= 0) & (kw < nw)
                    if not bool(valid.any()):
                        continue
                    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
                    k_block = kt * (nh * nw) + kh * nw + kw
                    q_ranges_parts.append(q_ranges_by_block[valid_idx])
                    k_ranges_parts.append(block_ranges_tensor[k_block[valid_idx]])
        q_ranges = torch.cat(q_ranges_parts, dim=0).to(dtype=torch.int32).contiguous()
        k_ranges = torch.cat(k_ranges_parts, dim=0).to(dtype=torch.int32).contiguous()
        return q_ranges, k_ranges, cls._max_range_len(q_ranges)

    @classmethod
    def _build_window_handler(cls, patch_nums, total_token_num, device):
        video_token_num = math.prod(patch_nums)
        _, _, video_block_ranges, block_grid_shape = cls._build_block_order(
            patch_nums, cls._BLOCK_SIZES, total_token_num, device,
        )
        window_q_ranges, window_k_ranges, window_max_q_len = cls._build_grid_window_ranges(
            video_block_ranges, block_grid_shape, cls._BLOCK_RADII, device,
        )
        tail_range = (video_token_num, total_token_num)
        video_range = (0, video_token_num)
        dense_q_ranges = torch.empty((0, 2), device=device, dtype=torch.int32)
        dense_k_ranges = torch.empty((0, 2), device=device, dtype=torch.int32)
        if tail_range[0] < tail_range[1]:
            dense_context_q_block_size = max(math.prod(cls._BLOCK_SIZES), 1)
            q_parts = [
                video_block_ranges,
                cls._dense_context_q_ranges(tail_range, dense_context_q_block_size, device),
                cls._dense_context_q_ranges(tail_range, dense_context_q_block_size, device),
            ]
            k_parts = [
                torch.tensor(tail_range, device=device, dtype=torch.int32).view(1, 2).expand(video_block_ranges.shape[0], 2),
                torch.tensor(video_range, device=device, dtype=torch.int32).view(1, 2).expand(q_parts[1].shape[0], 2),
                torch.tensor(tail_range, device=device, dtype=torch.int32).view(1, 2).expand(q_parts[2].shape[0], 2),
            ]
            dense_q_ranges = torch.cat(q_parts, dim=0).contiguous()
            dense_k_ranges = torch.cat(k_parts, dim=0).contiguous()
        q_ranges = cls._cat_ranges(dense_q_ranges, window_q_ranges, device=device)
        k_ranges = cls._cat_ranges(dense_k_ranges, window_k_ranges, device=device)
        return FFAHandler(
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            max_seqlen_q=max(cls._max_range_len(q_ranges), window_max_q_len),
            max_seqlen_k=total_token_num,
            attn_type_map=torch.zeros([q_ranges.shape[0]], device=device, dtype=torch.int32),
            auto_range_merge=True,
            sparse_load=False,
        )

    def process(self, pipe: Magi2Pipeline, refiner_latents, prompt_embeds):
        if refiner_latents is None or prompt_embeds is None:
            return {}
        _, video_channel, t, h, w = refiner_latents.shape
        nv = t * h * w
        nt = prompt_embeds.shape[1]
        total = nv + nt
        device, dtype = refiner_latents.device, torch.float32
        coords_mapping = torch.cat(
            [
                Magi2Unit_PackedSequenceBuilder.get_coords((t, h, w), (t, h, w), device=device, dtype=dtype),
                Magi2Unit_PackedSequenceBuilder.get_coords((nt, 1, 1), (1, 1, 1), offset_thw=(-nt, 0, 0), device=device, dtype=dtype),
            ],
            dim=0,
        )
        modality_mapping = torch.repeat_interleave(
            torch.tensor([int(Modality.VIDEO), int(Modality.TEXT)], device=device),
            torch.tensor([nv, nt], device=device),
        ).to(torch.int32)
        token_order, token_restore_order, _, _ = self._build_block_order((t, h, w), self._BLOCK_SIZES, total, device)
        local_attn_handler = self._build_window_handler((t, h, w), total, device)
        cu_seqlens = torch.tensor([0, total], dtype=torch.int32, device=device)
        varlen_handler = RefinerVarlenHandler(
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=total, max_seqlen_k=total,
        )
        return {
            "refiner_packed": {
                "coords_mapping": coords_mapping[token_order],
                "modality_mapping": modality_mapping[token_order],
                "varlen_handler": varlen_handler,
                "local_attn_handler": local_attn_handler,
                "token_order": token_order,
                "token_restore_order": token_restore_order,
                "video_token_num": nv,
                "video_shape": (t, h, w),
                "video_channel": video_channel,
            }
        }


def model_fn_magi2_refiner(
    refiner_dit: Magi2RefinerDiT,
    refiner_latents=None,
    prompt_embeds=None,
    refiner_packed=None,
    timestep=None,
    progress_id=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs,
):
    empty_audio = torch.zeros(1, 0, 64, device=refiner_latents.device, dtype=refiner_latents.dtype)
    if prompt_embeds is not None and prompt_embeds.device != refiner_latents.device:
        prompt_embeds = prompt_embeds.to(refiner_latents.device)
    x = Magi2Unit_PackedSequenceBuilder.pack_tokens(refiner_latents, empty_audio, prompt_embeds)
    x = x[refiner_packed["token_order"]]
    output = refiner_dit(
        x,
        refiner_packed["coords_mapping"],
        refiner_packed["modality_mapping"],
        refiner_packed["varlen_handler"],
        refiner_packed["local_attn_handler"],
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    output = output[refiner_packed["token_restore_order"]]
    nv = refiner_packed["video_token_num"]
    t, h, w = refiner_packed["video_shape"]
    video = rearrange(
        output[:nv, : refiner_packed["video_channel"]], "(t h w) c -> c t h w", t=t, h=h, w=w
    ).unsqueeze(0)
    return video.float()
