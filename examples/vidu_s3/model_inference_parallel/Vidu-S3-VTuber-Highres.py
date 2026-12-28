# torchrun --standalone --nproc_per_node=8 examples/vidu_s3/model_inference_parallel/Vidu-S3-VTuber-Highres.py
import torch
import torch.distributed as dist
from tqdm import tqdm
from diffsynth.pipelines.vidu_s3_streaming import ModelConfig, ViduS3AvatarStreamingPipeline
from diffsynth.core.distributed import ParallelConfig, SequenceParallelConfig
from diffsynth.utils.data.audio_video import write_video_audio
from modelscope import snapshot_download


vram_config = {
    "offload_dtype": torch.bfloat16, "offload_device": "cpu",
    "onload_dtype": torch.bfloat16, "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16, "computation_device": "cuda",
}
vram_config_fp32 = {
    "offload_dtype": torch.float32, "offload_device": "cpu",
    "onload_dtype": torch.float32, "onload_device": "cpu",
    "preparing_dtype": torch.float32, "preparing_device": "cuda",
    "computation_dtype": torch.float32, "computation_device": "cuda",
}
pipe = ViduS3AvatarStreamingPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    model_configs=[
        ModelConfig(
            model_id="DiffSynth-Studio/Vidu-S3-VTuber",
            origin_file_pattern="dit_int8.safetensors",
            origin_config_file="dit_int8.json",
        ),
        ModelConfig(
            model_id="DiffSynth-Studio/Vidu-S3-VTuber",
            origin_file_pattern="lightvae_decoder.safetensors",
        ),
        ModelConfig(
            model_id="DiffSynth-Studio/Vidu-S3-VTuber",
            origin_file_pattern="vae.safetensors",
        ),
        ModelConfig(
            model_id="DiffSynth-Studio/Vidu-S3-VTuber",
            origin_file_pattern="text_encoder.safetensors",
            origin_config_file="text_encoder.json",
            **vram_config,
        ),
        # [Optional] For high-resolution generation
        ModelConfig(
            model_id="GensPI/Vidu-S3",
            origin_file_pattern="refiner/avatar/quantized/model-*.safetensors",
        ),
        # [Optional] For audio controlling
        ModelConfig(
            model_id="DiffSynth-Studio/Vidu-S3-VTuber",
            origin_file_pattern="audio_encoder.safetensors",
            origin_config_file="audio_encoder.json",
            **vram_config,
        ),
        ModelConfig(
            model_id="GensPI/Vidu-S3",
            origin_file_pattern="audio_vae/model.safetensors",
            **vram_config_fp32,
        ),
    ],
    tokenizer_config=ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 2,
    parallel_config=ParallelConfig(sequence=SequenceParallelConfig(backend="ulysses")),
)

if dist.get_rank() == 0:
    snapshot_download("DiffSynth-Studio/Vidu-S3-VTuber", local_dir="./data", allow_file_pattern="assets/example_1/*")
dist.barrier()
image_loader, video_loader, audio_loader = pipe.get_data_loader(max_pixels=512*512)
image = image_loader("data/assets/example_1/image_1.webp")
video = video_loader("data/assets/example_1/pose_video.mp4")
audio = audio_loader("data/assets/example_1/pose_video.mp4")
prompt = """
# Multimodal Input Description
None

# Visual Style
Flat 2D cel-shaded anime illustration with clean vector-like line work, soft even pastel lighting, and a calm, dreamy pop-art atmosphere.

# Static Description
<Subject1>: A young woman with long, wavy pastel-pink hair swept voluminously to her left side, bright turquoise-blue eyes, thin mauve-pink eyebrows, fair skin, a small cyan five-pointed star mark on her left cheek just below the eye, soft rose-pink lips, and a light blue-and-white horizontal-striped top visible only at her shoulder.
<Scene1>: A minimal flat pale-lavender backdrop with a soft, blurred warm cream glow in the lower-right corner, containing no props or furnishings.

# Retention Analysis
None

# Shot Overview
In a single steady close-up, <Subject1> against <Scene1> comes to life from her still portrait: she blinks, tilts her head, gives one brief relaxed hand wave, and settles back into a soft closed-lip smile.

# Dynamic Description
The camera holds a steady close-up bust shot of centered against the flat lavender field of, preserving the opening portrait's slight three-quarter angle. Releasing her still opening pose, blinks once slowly, and her long pink hair sways with a soft delayed follow-through as loose strands drift across her shoulder. Her head tilts a few degrees toward her right while her bright blue eyes lift to meet the lens, warming into a playful, affectionate expression. Her lightly parted lips ease together into a relaxed, closed-mouth smile and stay gently sealed through this silent segment, her cheeks rising softly. Her striped top's shoulder line rises and falls with calm breathing, and stray hairs keep fluttering faintly. The warm cream glow at the lower right of the backdrop remains constant, and the framing never cuts or zooms. Finally, she settles back toward her original angle, smile softening and eyes half-lidded in quiet contentment as the shot closes.

# Frame Overlays
The frame remains clean throughout, with no subtitles, watermarks, or graphic overlays.
"""

pipe.init(
    image, height=image.height, width=image.width,
    seed=42, use_refiner=True,
)
output_video = []
for i in tqdm(range((len(video) - 1) // 12)):
    output_video.extend(pipe(
        context_video=video[1 + i * 12: 1 + (i + 1) * 12],
        prompt=prompt,
        audio=audio[..., 2000 + i * 24000: 2000 + (i + 1) * 24000],
    ))
if dist.get_rank() == 0:
    write_video_audio(output_video, audio, "video_Vidu-S3-VTuber-Highres.mp4", fps=24, audio_sample_rate=48000)
