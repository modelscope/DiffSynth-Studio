"""Multi-reference example: two ordered reference images bind to <Figure 1> and <Figure 2>.

The first image is the first-frame subject reference; the second is an additional
scene/subject reference. The prompt must name each <Figure k> explicitly (only
<Figure 1> gets an automatic hint). Both images must process to the same latent
size (the reference encoder stacks them).
"""
import torch
from PIL import Image
from diffsynth.pipelines.magi2 import Magi2Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio

pipe = Magi2Pipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="preview/model-*.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="text_encoder/model*.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="turbo_vae/turbo_vae.safetensors"),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="stable-audio-open-1.0/model.safetensors", computation_dtype=torch.float32),
        ModelConfig(model_id="sand-ai/MAGI-2-preview", origin_file_pattern="vae/Wan2.2_VAE.pth"),
    ],
)
prompt = """# global_caption

core_caption:A 10-second cinematic sequence of a fluffy corgi dog exploring the vast plain in front of a solitary white church beneath snow-capped mountains and a dramatic overcast sky.
format_and_structure:10-second photorealistic cinematic short. Linear chronological progression with a slow lateral follow-camera.
narrative_and_emotional_design:Calm, contemplative mood; the small lively dog contrasts with the vast solemn landscape.
visual_design:Photorealistic cinematic finish. Desaturated cold blues and greys, dramatic volumetric clouds, snow-capped peaks, dark tussock plain; the warm orange-and-white corgi provides a focal color contrast.
audio_design:Ambient naturalistic: soft wind across the plain, distant muffled atmosphere, light panting and paw steps of the dog. No dialogue or background music.

continuity_requirements:Maintain photorealistic style throughout. | Lock the corgi identity: orange-and-white fluffy coat, erect ears, white facial blaze, pink tongue. | Lock the church: white walls, black pitched roof, small bell spire with cross. | Maintain spatial continuity of the mountains and drifting clouds.

# reference_bank

## reference_bank1
reference_identifier:ref_scene
reference_type:setting
label:Church and Mountain Plain
role:First-frame environment
description:The exact scene of <Figure 1>: a solitary white church with a black roof on a dark tussock plain, snow-capped mountains and heavy clouds behind.
appearance_or_design:White wooden church, black pitched roof, small bell spire with cross; brown grass plain; layered snowy peaks; dramatic grey clouds.

## reference_bank2
reference_identifier:ref_corgi
reference_type:character
label:Corgi Dog
role:Primary subject moving through the scene
description:The fluffy corgi dog shown in <Figure 2>.
appearance_or_design:Orange-and-white long coat, erect ears, white blaze on face, pink tongue out, short legs.

# shot_timeline

## shot_timeline1
shot_identifier:shot_01_corgi_plain
time_range_seconds:0.0 | 10.0
scene_reference_identifier:ref_scene
shot_caption:Starting from the exact framing of <Figure 1>, the corgi from <Figure 2> trots into the plain in front of the white church, moving left to right, tongue out, ears bouncing. The camera slowly follows; clouds drift over the snowy peaks.
camera_lighting_and_composition:Slow stabilized lateral follow-camera at low mid-level; soft overcast key light, cold ambient tones, the warm dog as focal contrast.
motion_and_physical_logic:Quadruped trot gait with realistic weight transfer; fur and ears secondary motion; drifting clouds and swaying grass.
reference_identifiers:ref_scene | ref_corgi
audio_event_identifiers:audio_wind | audio_panting | audio_paws
"""
video, audio, fps = pipe(
    prompt=prompt,
    negative_prompt=pipe.default_negative_prompt,
    reference_images=[Image.open("21.png"), Image.open("3.jpg")],
    height=512, width=896, seed=42, num_inference_steps=100,
)
write_video_audio(video, audio, "video_MAGI-2-preview-MultiRef.mp4", fps=fps, audio_sample_rate=44100, video_quality=8)