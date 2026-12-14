# ACE-Music

ACE Music v1 Flash (`ACE-Music/ACE-Music-V1-Flash`) makes full songs locally: a looped language model (a Qwen3.5-2B rewrite, 1.95 B) writes a plan (bpm / key / duration / language), an optional ABC score, and then 25 music tokens per second; a DiT (2.95 B) turns the tokens into a 128-channel audio latent; an audio decoder (0.18 B) renders 48 kHz stereo with a 4096-point iSTFT.

This integration follows the official PyTorch + Transformers path (no vLLM or MLX backend), renders whole songs, and covers inference only.

## Installation

Before performing model inference, please install DiffSynth-Studio first.

```shell
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e ".[audio]"
```

The `audio` extra installs the audio utilities used by `save_audio`. For more information on installation, please refer to [Setup Dependencies](../Pipeline_Usage/Setup.md).

The language model is based on Qwen3.5 and needs a recent `transformers` (the release requires `>=5.20`; this integration was verified on 5.27.0). When the plan carries no language, the pipeline reads the lyrics' language with `py3langid`, the version the release pins (`>=0.3,<0.4`); it is imported only on that path, so install it if you rely on automatic language detection:

```shell
pip install "py3langid>=0.3,<0.4"
```

The weights live on HuggingFace; there is no ModelScope repository:

```shell
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/diffsynth_model_base
hf download ACE-Music/ACE-Music-V1-Flash \
  --local-dir "$DIFFSYNTH_MODEL_BASE_PATH/ACE-Music/ACE-Music-V1-Flash" \
  --include config.json "lm/*" "dit/*" "decoder/*"
```

## Quick Start

Running the following code will load the [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) model and generate a 30-second song. The same code is in [examples/ace_music/model_inference/ACE-Music-V1-Flash.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference/ACE-Music-V1-Flash.py), and a low VRAM variant is in [examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py).

```python
import torch
from diffsynth.pipelines.ace_music import AceMusicPipeline, ModelConfig
from diffsynth.utils.data.audio import save_audio


MODEL_ID = "ACE-Music/ACE-Music-V1-Flash"

pipe = AceMusicPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="dit/weights.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="decoder/weights.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/model.safetensors"),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/loop/weights.safetensors"),
    ],
)

prompt = (
    "Mandarin pop ballad, warm female vocal, piano and strings, 4/4, sincere and tender, "
    "slow build from a single piano to a full string arrangement"
)
lyrics = """[Verse 1]
夜风轻轻吹过窗台
把旧时光慢慢翻开
你说过的那句话
还在耳边轻轻摇摆

[Chorus]
让我再听一遍
那年夏天的和弦
就算世界都改变
还有你留在我心里面
"""

audio = pipe(prompt=prompt, lyrics=lyrics, duration=30, seed=42)
save_audio(audio, pipe.sample_rate, "ace_music_v1_flash.wav")
```

## Model Overview

|Model ID|Inference|Low VRAM Inference|Parallel Inference|Full Training|Full Training Validation|LoRA Training|LoRA Training Validation|
|-|-|-|-|-|-|-|-|
|[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference/ACE-Music-V1-Flash.py)|[code](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py)|-|-|-|-|-|

## Model Inference

The model is loaded through `AceMusicPipeline.from_pretrained`, see [Load Models](../Pipeline_Usage/Model_Inference.md#load-models).

Four weight files are needed: `dit/weights.safetensors` (the DiT and both text encoders), `decoder/weights.safetensors`, `lm/model.safetensors` and `lm/loop/weights.safetensors`. The two tokenizers are read from the checkpoint directories and defaulted by `from_pretrained`.

The input parameters of `AceMusicPipeline` are:

* `prompt`: the music description (style, instrumentation, mood, vocal character).
* `lyrics`: the lyric text, with `[Verse]` / `[Chorus]` section tags; empty or `[Instrumental]` for an instrumental.
* `negative_prompt`: text for the unconditional branch; `None` by default, which keeps the null text embeddings shipped in the checkpoint. It only matters when `cfg_scale > 1`.
* `abc`: whether the language model writes an ABC score before the music tokens, default `False`. The score is cut back to its last complete bar, and dropped when it holds no playable bar.
* `duration`: target length in seconds, capped at 600 s; left empty, the model decides (30–600 s). The music-token budget is `duration × 25`, and the language model may stop before reaching it.
* `bpm`: writes a tempo into the plan instead of letting the language model choose it.
* `keyscale`: writes a key into the plan, e.g. `"F major"`.
* `timesignature`: writes a time signature into the plan, e.g. `"4"`.
* `cfg_scale`: classifier-free guidance strength, default 1.0 (the released Flash recipe, one DiT forward per step); above 1 the unconditional branch is evaluated as well.
* `seed`: the random seed, default 42.
* `noise`: optional `[N, 128]` initial latent noise, for reproducing one specific run. `N` must equal the number of music tokens the language model emits for that run (usually `duration × 25`, fewer when it stops early); the DiT consumes one latent frame per music token and cannot align a different row count.
* `num_inference_steps`: DiT solver steps, default 15 (15 model evaluations, 30 when `cfg_scale > 1`).
* `shift`: solver time shift, default 1.0.
* `progress_bar_cmd`: progress bar.

The return value is a 48 kHz stereo waveform of shape `[2, samples]`, ready for `diffsynth.utils.data.audio.save_audio`.

Generation runs in three stages: the language model writes the plan (and the ABC score when asked), then one music token per 1/25 s; the DiT denoises a latent with one frame per music token; the audio decoder turns the latent into 48 kHz stereo. The DiT works on an even number of frames, so an odd token count is padded with one frame of the learnt silence prefix and trimmed afterwards.

### Low VRAM Inference

Pass VRAM-management and quantization settings through `ModelConfig`, and give `from_pretrained` a `vram_limit`. [examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ace_music/model_inference_low_vram/ACE-Music-V1-Flash.py) loads all four weight files that way, and runs the same 30-second prompt:

```python
from diffsynth.core.quant import QuantizeConfig

vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
    "quantize": QuantizeConfig(
        method="entropack_lossy_quant_int8_raw",
        exclude_modules=["tokenizer.quantizer.project_out"],
    ),
}

pipe = AceMusicPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="dit/weights.safetensors", **vram_config),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="decoder/weights.safetensors", **vram_config),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/model.safetensors", **vram_config),
        ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/loop/weights.safetensors", **vram_config),
    ],
    text_tokenizer_config=ModelConfig(model_id=MODEL_ID, origin_file_pattern="dit/tokenizer/"),
    lm_tokenizer_config=ModelConfig(model_id=MODEL_ID, origin_file_pattern="lm/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 0.5,
)
```

* `entropack_lossy_quant_int8_raw` stores INT8 weights and quantizes the activations per row; `tokenizer.quantizer.project_out` stays in BF16 because the text tokenizer path reads its raw weight.
* One model at a time is on the device, the others are offloaded to the host between stages.
* For a 30-second song the low VRAM script peaks at about 2.6 GB of VRAM (PyTorch allocator) on a 96 GB device, against 12.8 GB for the BF16 script, at roughly 2.5× the wall time.
* See [VRAM Management](../Pipeline_Usage/VRAM_management.md) and [Model Quantization](../Pipeline_Usage/Quantization.md) for the loading options.

## Model Training

Training is not supported for ACE-Music: the release ships no training code, and this integration covers inference only.

## Notes

* The release ships no training code, so there are no full-training, LoRA or parallel-inference scripts.
* Only the whole-song renderer is integrated (the release's `acemusic generate --whole-song`); its streaming window renderer (30.72 s windows with look-back and overlap blending) is not.
* The DiT node times come from `FlowMatchScheduler("ACE-Music")`; the denoise loop integrates the latents along them with Euler, one model evaluation per step. The release's own DiT defaults to an AB3 sampler (one extra evaluation), which this integration does not expose.
* The released Flash recipe is evaluated with guidance scale 1 (the default); `cfg_scale > 1` guides the DiT with the null text embeddings shipped in the checkpoint.
* The initial noise comes from the framework's `generate_noise` (`torch.randn`), while the release draws it with MLX's counter-based generator, so the same `seed` yields a different song. Pass a released noise matrix through `noise` to reproduce one specific run.
* The release masters its files with a gated -16 LUFS gain and an oversampled soft clip; like the other audio pipelines of the framework, this one only normalizes the peak to -1 dBFS.
* The released `lm-fp8` / `lm-int8` / `lm-int4` / `lm-mxfp8` checkpoints are readable only by vLLM or MLX. This integration supports the BF16 `lm/` checkpoint with the Transformers backend only, and does not include DSpark speculative decoding.
