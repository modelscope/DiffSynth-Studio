import math
import re

import torch
import yaml
from tqdm import tqdm
from einops import repeat

from ..core import ModelConfig
from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowMatchScheduler
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit

from ..models.ace_music_decoder import AceMusicFlashAudioDecoder
from ..models.ace_music_dit import AceMusicFlashDiT
from ..models.ace_music_lm import AceMusicFlashLM, LoopInjection
from ..models.ace_music_text_encoder import AceMusicTextEncoder


def model_fn_ace_music(
    dit: AceMusicFlashDiT,
    latents=None,
    timestep=None,
    prompt_embeds=None,
    lyrics_embeds=None,
    music_tokens=None,
    **kwargs,
):
    chunk_mask = torch.ones((len(latents),), dtype=torch.long, device=latents.device)
    if len(latents) % 2 == 1:
        music_tokens = torch.cat((music_tokens, music_tokens[-1:]))
        chunk_mask = torch.concat([chunk_mask, torch.zeros((1,), dtype=torch.long, device=latents.device)])
        latents = torch.concat([latents, dit.silence[len(latents) % len(dit.silence)].unsqueeze(0)])
        pad = True
    else:
        pad = False
    source_latents = repeat(dit.silence, "L C -> (N L) C", N=len(latents) // len(dit.silence) + 1)[:len(latents)]
    
    velocity = dit(
        latents=latents,
        timestep=timestep,
        music_tokens=music_tokens,
        prompt_embeds=prompt_embeds,
        lyrics_embeds=lyrics_embeds,
        source_latents=source_latents,
        chunk_mask=chunk_mask,
    )
    if pad: velocity = velocity[:-1]
    return velocity.float()


class AceMusicPipeline(BasePipeline):

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(device=device, torch_dtype=torch_dtype)
        self.scheduler = FlowMatchScheduler("ACE-Music")
        self.lm: AceMusicFlashLM = None
        self.loop_injection: LoopInjection = None
        self.prompt_encoder: AceMusicTextEncoder = None
        self.lyrics_encoder: AceMusicTextEncoder = None
        self.dit: AceMusicFlashDiT = None
        self.audio_decoder: AceMusicFlashAudioDecoder = None
        self.text_tokenizer = None
        self.lm_tokenizer = None

        self.in_iteration_models = ("dit",)
        self.units = [
            AceMusicUnit_PlanGenerator(),
            AceMusicUnit_MusicTokenGenerator(),
            AceMusicUnit_ConditionEmbedder(),
            AceMusicUnit_NoiseInitializer(),
        ]
        self.model_fn = model_fn_ace_music
        self.compilable_models = ["dit"]

        self.sample_rate = 48000

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = get_device_type(),
        model_configs: list[ModelConfig] = [],
        text_tokenizer_config: ModelConfig = ModelConfig(model_id="ACE-Music/ACE-Music-V1-Flash", origin_file_pattern="dit/tokenizer/"),
        lm_tokenizer_config: ModelConfig = ModelConfig(model_id="ACE-Music/ACE-Music-V1-Flash", origin_file_pattern="lm/"),
        vram_limit: float = None,
        parallel_config=None,
    ):
        pipe = AceMusicPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit, parallel_config=parallel_config)

        pipe.lm = model_pool.fetch_model("ace_music_lm")
        # With VRAM management every model is wrapped in an `AutoWrappedModule`, whose `__setattr__`
        # keeps a new submodule on the wrapper instead of the model it wraps. The loop boundary has
        # to sit inside the language model's own tree, so that `_bind_layout` sees it and so that
        # onload / offload move it together with the LM.
        lm = getattr(pipe.lm, "module", pipe.lm)
        loop_injection = model_pool.fetch_model("ace_music_loop_injection")
        lm.loop_injection = getattr(loop_injection, "module", loop_injection)
        pipe.prompt_encoder = model_pool.fetch_model("ace_music_prompt_encoder")
        pipe.lyrics_encoder = model_pool.fetch_model("ace_music_lyrics_encoder")
        pipe.dit = model_pool.fetch_model("ace_music_dit")
        pipe.audio_decoder = model_pool.fetch_model("ace_music_audio_decoder")

        from transformers import AutoTokenizer
        text_tokenizer_config.download_if_necessary()
        lm_tokenizer_config.download_if_necessary()
        pipe.text_tokenizer = AutoTokenizer.from_pretrained(text_tokenizer_config.path)
        pipe.lm_tokenizer = AutoTokenizer.from_pretrained(lm_tokenizer_config.path, extra_special_tokens={})
        pipe.lm.set_tokenizer(pipe.lm_tokenizer)

        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        lyrics: str = "",
        negative_prompt: str = None,
        # Musical form
        abc: bool = False,
        # Plan overrides
        duration: float = None,
        bpm: int = None,
        keyscale: str = None,
        timesignature: str = None,
        # Classifier-free guidance
        cfg_scale: float = 1.0,
        # Randomness
        seed: int = 42,
        noise: torch.Tensor = None,
        # Flow solver
        num_inference_steps: int = 15,
        shift: float = 1.0,
        # Progress
        progress_bar_cmd=tqdm,
    ):
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps, shift=shift)
        inputs_posi = {"positive": True}
        inputs_nega = {"positive": False}
        inputs_shared = {
            "cfg_scale": cfg_scale,
            "prompt": prompt,
            "lyrics": lyrics,
            "negative_prompt": negative_prompt,
            "abc": abc,
            "duration": duration,
            "bpm": bpm,
            "keyscale": keyscale,
            "timesignature": timesignature,
            "seed": seed,
            "noise": noise,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps[:-1])):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred = self.cfg_guided_model_fn(self.model_fn, cfg_scale, inputs_shared, inputs_posi, inputs_nega, **models, timestep=timestep)
            inputs_shared["latents"] = self.step(self.scheduler, inputs_shared["latents"], progress_id, noise_pred)

        # Decode
        self.load_models_to_device(["audio_decoder"])
        audio = self.audio_decoder.decode(inputs_shared["latents"]).transpose(0, 1).float()
        audio = audio * (10 ** (-1 / 20.0) / torch.max(torch.abs(audio)).clamp_min(1e-6))
        self.load_models_to_device([])
        return self.output_audio_format_check(audio)


class AceMusicUnit_PlanGenerator(PipelineUnit):
    system_prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
    plan_fields = ("caption", "bpm", "keyscale", "timesignature", "duration", "language")
    def __init__(self):
        super().__init__(
            input_params=("prompt", "lyrics", "abc", "duration", "bpm", "keyscale", "timesignature", "seed"),
            output_params=("plan", "condition", "lm_chat", "seed"),
            onload_model_names=("lm",),
        )

    def parse_input_metadata(self, bpm, keyscale, timesignature, duration):
        parse_fn = lambda x: str(int(x) if isinstance(x, float) and x.is_integer() else x)
        given = {}
        if bpm: given["bpm"] = parse_fn(bpm)
        if keyscale: given["keyscale"] = parse_fn(keyscale)
        if timesignature: given["timesignature"] = parse_fn(timesignature)
        if duration: given["duration"] = format(min(duration, 600), ".15g")
        return given

    def process(self, pipe: AceMusicPipeline, prompt, lyrics, abc, duration, bpm, keyscale, timesignature, seed):
        pipe.load_models_to_device(self.onload_model_names)
        lm = pipe.lm
        chat = self.chat(prompt, lyrics, abc)
        if seed is None: seed = torch.randint(0, 10**9, (1,)).item()
        given = self.parse_input_metadata(bpm, keyscale, timesignature, duration)

        state = {"stage": "plan", "prefix": lm.encode(chat), "ids": [], "music_tokens": []}
        if "bpm" in given: state["ids"] = lm.encode(f"<think>\nbpm: {given['bpm']}\n")

        while True:
            lm.generate(state, seed=seed, limit=1024, temperature=1.0, top_k=30, top_p=0.9, penalty=1.0, window=0)
            
            plan, complete = self.extract_plan(lm.decode(state["ids"]))
            forced = self.given_prefix(plan, given)
            if forced is not None:
                state["ids"] = lm.encode(forced)
                continue
            metadata = self.parse_plan(plan)
            seconds = float(metadata.get("duration"))
            if "duration" not in given:
                seconds = max(30, min(seconds, 600))

            condition = {
                "caption": metadata.get("caption") or prompt,
                "lyrics": lyrics,
                "duration_seconds": seconds,
                "bpm": metadata.get("bpm"),
                "timesignature": metadata.get("timesignature"),
                "keyscale": metadata.get("keyscale"),
                "vocal_language": metadata.get("language"),
            }
            return {"plan": plan, "condition": condition, "lm_chat": chat, "seed": seed}

    def chat(self, prompt, lyrics, abc):
        user_prompt = self.prepare_user_prompt(prompt, lyrics)
        return (
            f"<|im_start|>system\n{self.system_prompt.rstrip()}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}\n\n# Reference\nnone\nuse_abc: {str(abc).lower()}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    @staticmethod
    def prepare_user_prompt(prompt, lyrics):
        if not prompt.strip():
            raise ValueError("The prompt cannot be empty")
        lyrics = "\n".join(line.strip() for line in lyrics.replace("\r\n", "\n").replace("\r", "\n").splitlines())
        if AceMusicUnit_PlanGenerator.instrumental(lyrics):
            lyrics = "[Instrumental]"
        return f"# Caption\n{prompt.strip()}\n\n# Lyric\n{lyrics}\n"[:4096]

    @staticmethod
    def instrumental(lyrics):
        """A lyric is instrumental when every line is empty or a section tag."""
        for line in lyrics.splitlines():
            stripped = line.strip()
            if not stripped or re.fullmatch(r"\[\s*\*\s*\]", stripped):
                continue
            if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
                continue
            return False
        return True

    @staticmethod
    def extract_plan(text):
        marker = "</think>"
        if marker in text:
            return text.split(marker, 1)[0] + marker, True
        return text, False

    def parse_plan(self, plan):
        try:
            parsed = yaml.safe_load(plan.replace("<think>", "").replace("</think>", "").strip())
        except Exception as error:
            raise ValueError(f"The plan is not valid YAML: {error}") from error
        if not isinstance(parsed, dict):
            raise TypeError(f"The plan must be a mapping, got {type(parsed).__name__}")
        metadata = {}
        for key in self.plan_fields:
            value = parsed.get(key)
            if key == "caption":
                value = self.usable_caption(value)
            if value in (None, "", "N/A"):
                continue
            metadata[key] = str(value) if key == "timesignature" else value
        return metadata

    @staticmethod
    def usable_caption(value):
        if not isinstance(value, str):
            return None
        text = value.strip()
        return text if text and text.casefold() not in {"n/a", "none", "null"} else None

    @classmethod
    def given_prefix(cls, plan, given):
        """Cut the plan at the first given field written differently, and write it as given."""
        fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", plan)]
        for key in cls.plan_fields:
            if key not in given:
                continue
            written = next((field for field in fields if field[1] == key), None)
            if written is not None and written[2] == given[key]:
                continue
            if written is not None:
                cut = written[0]
            else:
                # A missing field goes before the first field that follows it in the plan.
                order = {name: index for index, name in enumerate(cls.plan_fields)}
                later = [field[0] for field in fields if order.get(field[1], -1) > order[key]]
                cut = min(later) if later else plan.index("</think>")
            return plan[:cut] + f"{key}: {given[key]}\n"
        return None

    @staticmethod
    def set_duration(plan, seconds):
        value = format(seconds, ".15g")
        return re.sub(r"(?m)^(duration:[ \t]*).*$", lambda match: match.group(1) + value, plan, count=1)


class AceMusicUnit_MusicTokenGenerator(PipelineUnit):

    def __init__(self):
        super().__init__(
            input_params=("plan", "lm_chat", "abc", "seed", "duration", "max_duration"),
            output_params=("music_tokens",),
            onload_model_names=("lm",),
        )

    def process(self, pipe: AceMusicPipeline, plan, lm_chat, abc, seed, duration, max_duration):
        pipe.load_models_to_device(self.onload_model_names)
        lm = pipe.lm
        state = {"stage": "music", "prefix": lm.encode(lm_chat + plan + "\n\n"), "ids": [], "music_tokens": []}
        if abc:
            score = {"stage": "abc", "prefix": lm.encode(lm_chat + plan + "\n<abc>\n"), "ids": [], "music_tokens": []}
            lm.generate(score, seed=seed, limit=8192, temperature=0.7, top_k=30, top_p=0.9, penalty=1.005, window=100)
            text = lm.decode(score["ids"])
            if "</abc>" in text and not text.endswith("</abc>"):
                text = text[: text.index("</abc>") + len("</abc>")]
            if not text.endswith("</abc>"):
                bars = self.complete_bars(text)
                if bars:
                    text = bars + "\n</abc>"
                else:
                    # The model wrote no playable bar: make the song without a score.
                    abc = False
            if abc:
                state["prefix"] = lm.encode(lm_chat + plan + "\n<abc>\n" + text + "\n\n")
        # The released recipe decodes up to the requested length, or the hard ceiling.
        lm.generate(
            state, seed=seed + 1, limit=math.floor((duration or max_duration or 600) * 25),
            temperature=1.0, top_k=100, top_p=0.95, penalty=1.2, window=50,
        )
        if not state["music_tokens"]:
            raise ValueError("The language model emitted no music tokens")
        return {"music_tokens": torch.as_tensor(state["music_tokens"], dtype=torch.long, device=pipe.device)}

    @staticmethod
    def complete_bars(text):
        """Recover the score only through the last emitted measure separator."""
        header = re.search(r"^K:[^\n]*\n", text, re.M)
        if header is None:
            return ""
        # Comments and quoted chord names can contain bar characters.
        excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
        notation = excluded.sub(lambda match: " " * len(match[0]), text[header.end() :])
        boundary = None
        for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
            boundary = match.end()
        if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
            return ""
        return text[: header.end() + boundary]


class AceMusicUnit_ConditionEmbedder(PipelineUnit):

    caption_prompt = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
    lyric_prompt = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n"
    task = "Generate audio semantic tokens based on the given conditions:"
    languages = (
        "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi",
        "ar", "he", "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca", "ro", "ms",
        "fa", "sr", "pa", "bn", "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg", "lt", "kk", "is",
        "ur", "la",
    )

    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params=("condition", "negative_prompt"),
            input_params_posi={"positive": "positive"},
            input_params_nega={"positive": "positive"},
            output_params=("prompt_embeds", "lyrics_embeds"),
            onload_model_names=("prompt_encoder", "lyrics_encoder"),
        )
        self.identifier = None

    def process(self, pipe: AceMusicPipeline, condition, positive, negative_prompt=None):
        pipe.load_models_to_device(self.onload_model_names)
        if positive:
            prompt_text, lyric_text = self.documents(**condition)
            return {
                "prompt_embeds": pipe.prompt_encoder(self.tokens(pipe, prompt_text, 512)),
                "lyrics_embeds": pipe.lyrics_encoder(self.tokens(pipe, lyric_text, 2048)),
            }
        else:
            if negative_prompt is None:
                return {"prompt_embeds": pipe.dit.prompt_null_emb[None], "lyrics_embeds": pipe.dit.lyrics_null_emb[None]}
            condition = dict(condition, caption=negative_prompt.strip())
            prompt_text, lyric_text = self.documents(**condition)
            return {
                "prompt_embeds": pipe.prompt_encoder(self.tokens(pipe, prompt_text, 512)),
                "lyrics_embeds": pipe.lyrics_encoder(self.tokens(pipe, lyric_text, 2048)),
            }

    @staticmethod
    def tokens(pipe, text, limit):
        input_ids = pipe.text_tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=limit, return_tensors="pt"
        ).input_ids
        return input_ids.to(pipe.prompt_encoder.embed_tokens.weight.device)

    def documents(self, caption, lyrics, duration_seconds, bpm, timesignature, keyscale, vocal_language):
        """The caption/metadata document and the lyric document the DiT is conditioned on."""
        timesignature = self.field(timesignature)
        if timesignature != "N/A":
            timesignature = timesignature.replace("time signature", "").strip() or "N/A"
        metadata = (
            f"- bpm: {self.field(bpm)}\n"
            f"- timesignature: {timesignature}\n"
            f"- keyscale: {self.field(keyscale)}\n"
            f"- duration: {math.ceil(duration_seconds)} seconds\n"
        )
        caption_prompt = self.caption_prompt.format(self.task, caption, metadata)
        return caption_prompt, self.lyric_prompt.format(self.language(vocal_language, lyrics), lyrics)

    @staticmethod
    def field(value):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "N/A"
        text = str(value).strip()
        return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text

    def language(self, planned, lyrics):
        """The DiT's language line, written as in training: always one language code."""
        words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
        if not words:
            return "zxx"
        first = str(planned or "").split(",")[0].strip()
        if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
            return first
        if self.identifier is None:
            from py3langid.langid import MODEL_FILE, LanguageIdentifier

            self.identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
            self.identifier.set_languages(list(self.languages))
        return self.identifier.classify(words)[0]


class AceMusicUnit_NoiseInitializer(PipelineUnit):

    def __init__(self):
        super().__init__(
            input_params=("music_tokens", "noise", "seed"),
            output_params=("noise", "source_latents", "chunk_mask", "music_codes"),
        )

    def process(self, pipe: AceMusicPipeline, music_tokens, noise, seed):
        if noise is None:
            noise = pipe.generate_noise((len(music_tokens), 128), seed=seed, torch_dtype=torch.float32, device=pipe.device)
        return {"latents": noise}
