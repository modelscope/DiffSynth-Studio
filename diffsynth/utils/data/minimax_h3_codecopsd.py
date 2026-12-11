from bisect import bisect_right
from contextlib import contextmanager, ExitStack
import subprocess
from tempfile import TemporaryFile

from imageio.plugins.ffmpeg import get_exe
import torch
import torch.nn.functional as F


def _h264_luma(frames):
    width, height = frames[0].size
    picture = len(frames) == 1
    gop = 1 if picture else 250
    preset, crf = ("superfast", "35") if picture else ("ultrafast", "33")
    ffmpeg = [get_exe(), "-nostdin", "-v", "error"]
    rgb_input = ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", "16", "-i", "pipe:0"]
    luma_output = ["-vf", "format=yuv444p,extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]

    with TemporaryFile() as source:
        for frame in frames:
            source.write(frame.tobytes())
        source.seek(0)
        stream = subprocess.run(
            ffmpeg + rgb_input + [
                "-an", "-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv444p",
                "-threads", str(max(1, height // 32)),
                "-x264-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:aq-mode=0",
                "-f", "h264", "pipe:1",
            ],
            stdin=source, stdout=subprocess.PIPE, check=True,
        ).stdout
    decoded = subprocess.run(
        ffmpeg + ["-f", "h264", "-i", "pipe:0"] + luma_output,
        input=stream, stdout=subprocess.PIPE, check=True,
    ).stdout
    first = subprocess.run(
        ffmpeg + rgb_input + luma_output,
        input=frames[0].tobytes(), stdout=subprocess.PIPE, check=True,
    ).stdout
    if len(decoded) != len(frames) * width * height or len(first) != width * height:
        raise RuntimeError("Unexpected frame size or count from the CodecOPSD H.264 encode/decode.")
    decoded = torch.frombuffer(bytearray(decoded), dtype=torch.uint8).reshape(-1, 1, height, width)
    first = torch.frombuffer(bytearray(first), dtype=torch.uint8).reshape(1, 1, height, width)
    return decoded, first


def _match_motion(current, previous):
    # Estimate one displacement per visual token on luma downsampled by four.
    windows = F.pad(previous, (2, 2, 2, 2), mode="replicate").unfold(2, 5, 1).unfold(3, 5, 1)
    error = (windows - current[..., None, None]).abs().flatten(4).permute(0, 4, 1, 2, 3).flatten(1, 2)
    costs = F.avg_pool2d(error, 8)[0]
    offsets = torch.arange(-2, 3, dtype=costs.dtype, device=costs.device)
    distances = 4 * torch.hypot(offsets[:, None], offsets[None, :]).flatten()
    best = (costs + distances[:, None, None] * 1e-4).argmin(dim=0)
    return distances[best], costs.gather(0, best[None]).squeeze(0)


def _codec_signals(frames, token_starts):
    decoded, first = _h264_luma(frames)
    error = (decoded[:1].float() - first).abs()
    residuals = [F.avg_pool2d(error, 32)[0, 0]]
    motions = [torch.zeros_like(residuals[0])]
    if len(frames) > 1:
        luma = F.avg_pool2d(decoded.float(), 4)
        for i in range(1, len(frames)):
            motion, residual = _match_motion(luma[i:i + 1], luma[i - 1:i])
            motions.append(motion)
            residuals.append(residual)
    ends = [*token_starts[1:], len(frames)]
    motion = torch.stack(motions)
    residual = torch.stack(residuals)
    return (
        torch.stack([motion[start:end].amax(dim=0) for start, end in zip(token_starts, ends)]),
        torch.stack([residual[start:end].amax(dim=0) for start, end in zip(token_starts, ends)]),
    )


def _percentile_rank(values):
    _, inverse, counts = torch.unique(values.flatten(), sorted=True, return_inverse=True, return_counts=True)
    if counts.numel() == 1:
        return torch.zeros_like(values.flatten())
    ranks = counts.cumsum(0) - (counts + 1) * 0.5
    return ranks[inverse] / (values.numel() - 1)


def reference_token_masks(frames, token_starts):
    """Approximate CodecOPSD reference masks from reconstructed luma and block matching."""
    width, height = frames[0].size
    motion, residual = _codec_signals(frames, token_starts)
    if len(frames) == 1:
        threshold = 1.5 * (1024 / max(1024, min(height, width))) ** 0.5
        keep = residual > threshold
        vlm_keep = residual > threshold * 0.25
    else:
        motion_threshold = 5.0 * (height * width / (480 * 640)) ** 0.5
        keep = (motion >= motion_threshold) | (residual > 1.0)
        drop = 0.7
        if 1.0 - int(keep.sum()) / keep.numel() < drop:
            limit = max(1, round((1.0 - drop) * keep.numel()))
            score = _percentile_rank(residual) * (1 + _percentile_rank(motion))
            keep.zero_()
            keep.flatten()[torch.argsort(score, descending=True, stable=True)[:limit]] = True
        vlm_keep = keep
    if not keep.any():
        keep.flatten()[0] = True
    return keep, vlm_keep | keep


def reference_masks(ref_blocks, clip, stride):
    visual_blocks, ref_masks = [], []
    for block in ref_blocks:
        if block["kind"] == "audio":
            continue
        frames = [block["prepared_image"]] if block["kind"] == "image" else block["prepared_frames"]
        starts = [
            start + offset for start in range(0, len(frames), clip)
            for offset in (0, *range(1, clip, stride)) if start + offset < len(frames)
        ]
        keep, vlm_keep = reference_token_masks(frames, starts)
        expected_shape = (block["latent_t"], block["latent_h"] // 2, block["latent_w"] // 2)
        if keep.shape != expected_shape:
            raise ValueError(f"CodecOPSD mask has shape {tuple(keep.shape)}, expected {expected_shape}.")
        visual_blocks.append({**block, "codecopsd_vlm_keep": vlm_keep, "codecopsd_token_starts": starts})
        ref_masks.append(keep.flatten())
    return visual_blocks, torch.cat(ref_masks)


def _vision_token_keep(visual_blocks, grids, processor):
    from ...models.minimax_h3_text_encoder import sample_qwen_video_frames

    images = iter(grids.get("image_grid_thw", ()))
    videos = iter(grids.get("video_grid_thw", ()))
    masks = []
    for block in visual_blocks:
        keep = block["codecopsd_vlm_keep"]
        if block["kind"] == "image":
            _, rows, cols = map(int, next(images))
            merge = processor.image_processor.merge_size
            grid_masks = [keep[0]]
        else:
            blocks, rows, cols = map(int, next(videos))
            merge = processor.video_processor.merge_size
            patch = processor.video_processor.temporal_patch_size
            sampled, _ = sample_qwen_video_frames(range(len(block["prepared_frames"])))
            ends = [sampled[min(i + patch, len(sampled)) - 1] for i in range(0, len(sampled), patch)]
            if len(ends) != blocks:
                raise ValueError(f"CodecOPSD sampled {len(ends)} video blocks for a VLM grid with {blocks} blocks.")
            starts = block["codecopsd_token_starts"]
            grid_masks = [
                keep[bisect_right(starts, start) - 1:bisect_right(starts, end)].any(dim=0)
                for start, end in zip([0, *(end + 1 for end in ends[:-1])], ends)
            ]
        masks.extend(
            F.adaptive_max_pool2d(mask[None, None].float(), (rows // merge, cols // merge)).flatten().bool()
            for mask in grid_masks
        )
    return torch.cat(masks)


@contextmanager
def prune_vision_rows(text_encoder, visual_blocks, processor):
    selected = {}
    keep = None

    def read_vision_grids(module, args, kwargs):
        nonlocal keep
        grids = {name: kwargs[name] for name in ("image_grid_thw", "video_grid_thw") if kwargs.get(name) is not None}
        keep = _vision_token_keep(visual_blocks, grids, processor)

    def select_rows(module, args, kwargs):
        vision = kwargs["visual_pos_masks"]
        if int(vision.sum()) != keep.numel():
            raise ValueError(f"CodecOPSD has {keep.numel()} mask entries for {int(vision.sum())} vision tokens.")
        keep_vision = keep.to(vision.device)
        rows = torch.ones_like(vision[0])
        rows[vision[0]] = keep_vision
        selected["rows"] = rows.cpu()
        for name in ("inputs_embeds", "attention_mask", "visual_pos_masks"):
            kwargs[name] = kwargs[name][:, rows]
        kwargs["position_ids"] = kwargs["position_ids"][..., rows]
        kwargs["deepstack_visual_embeds"] = [features[keep_vision] for features in kwargs["deepstack_visual_embeds"]]
        return args, kwargs

    with ExitStack() as stack:
        stack.callback(text_encoder.register_forward_pre_hook(read_vision_grids, with_kwargs=True).remove)
        stack.callback(text_encoder.model.language_model.register_forward_pre_hook(select_rows, with_kwargs=True).remove)
        yield selected
