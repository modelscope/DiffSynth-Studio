"""CodecOPSD reference-token sparsification for MiniMax-H3 Ref2VA.

CodecOPSD uses H.264 motion and residuals from the optional codecopsd-codec
reader or estimates them from decoded luma. Dropped tokens are pruned from the
Qwen3-VL text encoder and from the packed DiT sequence, and the CodecOPSD LoRA
residual is applied to the remaining reference rows only.
"""

from contextlib import contextmanager, ExitStack
from functools import partial
from importlib.util import find_spec
import os
from tempfile import TemporaryDirectory

import imageio
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

from ..core.distributed import current_sequence_parallel_state, parallel_context
from ..core.loader.file import load_state_dict
from .minimax_h3_text_encoder import sample_qwen_video_frames


def _luma_frames(source):
    """Decode every frame of `source` and yield its luma plane."""
    return iio.imiter(
        source, plugin="pyav", format="gray",
        filter_sequence=[("format", "yuv444p"), ("extractplanes", "y")],
    )


def _read_codec_signals(video, frames, token_starts):
    """Pool coded 16x16 macroblocks into 32x32 tokens, then over each token's frames."""
    from codecopsd_codec import read

    width, height = frames[0].size
    signals = read(video, len(frames), height, width, min(8, os.cpu_count() or 1))
    motion_sq, residual, skip = (
        np.frombuffer(buf, dtype).reshape(len(frames), height // 32, 2, width // 32, 2)
        for buf, dtype in zip(signals, (np.int32, np.int32, np.uint8))
    )
    coded = skip == 0
    motion_sq = np.maximum.reduceat((motion_sq * coded).max((2, 4)), token_starts)
    residual = np.maximum.reduceat((residual * coded).sum((2, 4)), token_starts)
    return torch.from_numpy(np.sqrt(motion_sq.astype(np.float32))), torch.from_numpy(residual).float() / (32 * 32)


def _codec_signals(frames, token_starts):
    """Use the CodecOPSD reader when available, otherwise estimate signals from luma."""
    _, height = frames[0].size
    picture = len(frames) == 1
    gop = 1 if picture else 250
    preset, crf = ("superfast", "35") if picture else ("ultrafast", "33")
    with TemporaryDirectory() as directory:
        use_reader = find_spec("codecopsd_codec") is not None
        video = os.path.join(directory, "codecopsd.mp4" if use_reader else "codecopsd.h264")
        writer = imageio.get_writer(
            video, format="FFMPEG", fps=16, codec="libx264", pixelformat="yuv444p",
            macro_block_size=1, ffmpeg_log_level="error",
            output_params=[
                "-preset", preset, "-crf", crf, "-threads", str(max(1, height // 32)),
                "-x264-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:aq-mode=0",
            ],
        )
        for frame in frames:
            writer.append_data(np.asarray(frame))
        writer.close()
        if use_reader:
            return _read_codec_signals(video, frames, token_starts)
        decoded = np.stack([np.asarray(frame) for frame in _luma_frames(video)])
    first = np.stack([np.asarray(frame) for frame in _luma_frames(iio.imwrite("<bytes>", np.asarray(frames[0]), extension=".png"))])
    if decoded.shape[0] != len(frames):
        raise RuntimeError("Unexpected frame count from the CodecOPSD H.264 round-trip.")
    return _estimate_codec_signals(torch.from_numpy(decoded)[:, None], torch.from_numpy(first)[:, None], token_starts)


def _match_motion(current, previous):
    # Estimate one displacement per visual token on luma downsampled by four.
    windows = F.pad(previous, (2, 2, 2, 2), mode="replicate").unfold(2, 5, 1).unfold(3, 5, 1)
    error = (windows - current[..., None, None]).abs().flatten(4).permute(0, 4, 1, 2, 3).flatten(1, 2)
    costs = F.avg_pool2d(error, 8)[0]
    offsets = torch.arange(-2, 3, dtype=costs.dtype, device=costs.device)
    distances = 4 * torch.hypot(offsets[:, None], offsets[None, :]).flatten()
    best = (costs + distances[:, None, None] * 1e-4).argmin(dim=0)
    return distances[best], costs.gather(0, best[None]).squeeze(0)


def _estimate_codec_signals(decoded, first, token_starts):
    error = (decoded[:1].float() - first).abs()
    residuals = [F.avg_pool2d(error, 32)[0, 0]]
    motions = [torch.zeros_like(residuals[0])]
    if len(decoded) > 1:
        luma = F.avg_pool2d(decoded.float(), 4)
        for i in range(1, len(decoded)):
            motion, residual = _match_motion(luma[i:i + 1], luma[i - 1:i])
            motions.append(motion)
            residuals.append(residual)
    ends = [*token_starts[1:], len(decoded)]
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


def _reference_token_masks(frames, token_starts):
    """Compute the DiT and VLM reference masks from H.264 signals."""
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


def prune_references(anchor, ref_blocks, clip, stride):
    """Compute the CodecOPSD reference masks and drop the non-salient anchor rows."""
    blocks, masks = [], []
    for block in ref_blocks:
        if block["kind"] == "audio":
            continue
        frames = [block["prepared_image"]] if block["kind"] == "image" else block["prepared_frames"]
        starts = [
            start + offset for start in range(0, len(frames), clip)
            for offset in (0, *range(1, clip, stride)) if start + offset < len(frames)
        ]
        keep, vlm_keep = _reference_token_masks(frames, starts)
        expected_shape = (block["latent_t"], block["latent_h"] // 2, block["latent_w"] // 2)
        if keep.shape != expected_shape:
            raise ValueError(f"CodecOPSD mask has shape {tuple(keep.shape)}, expected {expected_shape}.")
        blocks.append({**block, "codecopsd_vlm_keep": vlm_keep, "codecopsd_token_starts": starts})
        masks.append(keep.flatten())
    masks = torch.cat(masks)
    return {
        "ref_visual_anchor": anchor[masks.to(anchor.device)],
        "codecopsd_visual_blocks": blocks,
        "codecopsd_ref_keep": masks,
    }


def _token_slice(starts, start, end):
    """Latent tokens whose frame span overlaps frames [start, end]."""
    return slice(np.searchsorted(starts, start, side="right") - 1, np.searchsorted(starts, end, side="right"))


def _vision_token_keep(visual_blocks, grids, processor):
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
                keep[_token_slice(starts, start, end)].any(dim=0)
                for start, end in zip([0, *(end + 1 for end in ends[:-1])], ends)
            ]
        masks.extend(
            F.adaptive_max_pool2d(mask[None, None].float(), (rows // merge, cols // merge)).flatten().bool()
            for mask in grid_masks
        )
    return torch.cat(masks)


@contextmanager
def prune_vision_rows(text_encoder, visual_blocks, processor):
    """Make the Qwen3-VL encoder emit only the kept reference vision tokens.

    Yields ``{"rows": keep_mask}`` (per text token) while the encoder runs, or
    None when CodecOPSD is disabled.
    """
    if visual_blocks is None:
        yield None
        return
    pruned = {}

    def read_vision_grids(module, args, kwargs):
        grids = {name: kwargs[name] for name in ("image_grid_thw", "video_grid_thw") if kwargs.get(name) is not None}
        pruned["keep"] = _vision_token_keep(visual_blocks, grids, processor)

    def select_rows(module, args, kwargs):
        keep = pruned["keep"].to(kwargs["visual_pos_masks"].device)
        vision = kwargs["visual_pos_masks"]
        if int(vision.sum()) != keep.numel():
            raise ValueError(f"CodecOPSD has {keep.numel()} mask entries for {int(vision.sum())} vision tokens.")
        rows = torch.ones_like(vision[0])
        rows[vision[0]] = keep
        pruned["rows"] = rows.cpu()
        for name in ("inputs_embeds", "attention_mask", "visual_pos_masks"):
            kwargs[name] = kwargs[name][:, rows]
        kwargs["position_ids"] = kwargs["position_ids"][..., rows]
        kwargs["deepstack_visual_embeds"] = [features[keep] for features in kwargs["deepstack_visual_embeds"]]

    with ExitStack() as stack:
        stack.callback(text_encoder.register_forward_pre_hook(read_vision_grids, with_kwargs=True).remove)
        stack.callback(text_encoder.model.language_model.register_forward_pre_hook(select_rows, with_kwargs=True).remove)
        yield pruned


def prune_packed(packed, ref_keep, text_keep, align):
    """Rebuild a packed Ref2VA sequence without the dropped reference / text rows.

    The kept rows keep their dense RoPE coordinates but are remapped compactly.
    """
    used = int(packed["cu_seqlens"][1])
    keep = torch.ones(used, dtype=torch.bool)
    keep[packed["img_pos"][: len(ref_keep)]] = ref_keep
    if text_keep is not None:
        keep[packed["text_pos"]] = text_keep
    remap = keep.cumsum(0) - 1
    for name in ("img_pos", "audio_pos", "text_pos"):
        positions = packed[name]
        packed[name] = remap[positions[keep[positions]]]
    count = int(keep.sum())
    seq_len = align(count)
    packed["img_position_ids"] = F.pad(packed["img_position_ids"][:, :used][:, keep], (0, 0, 0, seq_len - count))
    packed["token_tags"] = F.pad(packed["token_tags"][:used][keep], (0, seq_len - count), value=-1)
    packed["cu_seqlens"] = torch.tensor([0, count, seq_len], dtype=torch.int32)
    packed["seq_len"] = seq_len


def load_codecopsd_lora(dit, lora_config, alpha=1, torch_dtype=torch.bfloat16, device="cpu"):
    """Attach the CodecOPSD LoRA to the DiT projections as a reference-row residual.

    ``alpha`` is the LoRA scale; the released checkpoint ships alpha == rank == 128.
    """
    if isinstance(lora_config, str):
        path = lora_config
    else:
        lora_config.download_if_necessary()
        path = lora_config.path
    state_dict = load_state_dict(path, torch_dtype=torch_dtype, device=device)
    for name, factors in align_codecopsd_state_dict(state_dict, alpha).items():
        projection = dit.get_submodule(name)
        head_dim = dit.get_submodule(name.removesuffix(".qkv_proj")).head_dim if name.endswith(".qkv_proj") else None
        projection.register_forward_hook(partial(_add_residual, model=dit, factors=factors, head_dim=head_dim))


def align_codecopsd_state_dict(state_dict, alpha):
    """Convert the PEFT state dict to diffsynth projection names and (down, up, scale) factors."""
    converted, qkv = {}, {}
    projections = {
        "attn.to_out.0": "attn.out_proj",
        "ff.net.0.proj": "mlp.fc1",
        "ff.net.2": "mlp.fc2",
    }
    for key, down in state_dict.items():
        if not key.endswith(".lora_A.weight"):
            continue
        source = key.removesuffix(".lora_A.weight")
        _, block_id, projection = source.split(".", 2)
        up = state_dict[source + ".lora_B.weight"]
        if projection in ("attn.to_q", "attn.to_k", "attn.to_v"):
            qkv.setdefault(f"blocks.{block_id}.attn.qkv_proj", {})[projection] = (down, up, alpha)
        else:
            target = f"blocks.{block_id}.{projections[projection]}"
            if projection == "ff.net.0.proj":
                up, gate = up.chunk(2, dim=0)
                up = torch.cat((gate, up), dim=0)
            converted[target] = ((down, up, alpha),)
    for target, pairs in qkv.items():
        converted[target] = tuple(pairs.get(f"attn.to_{name}") for name in "qkv")
    return converted


def _add_residual(module, args, output, *, model, factors, head_dim):
    positions = getattr(model, "codecopsd_rows", None)
    if positions is None:
        return
    x = args[0]
    if current_sequence_parallel_state() is not None:
        shard = x.shape[0]
        positions = positions - parallel_context.get_sequence_rank() * shard
        positions = positions[(positions >= 0) & (positions < shard)]
    if positions.numel() == 0:
        return
    rows = x.index_select(0, positions)
    deltas = [None if pair is None else ((rows @ pair[0].to(rows).T) @ pair[1].to(rows).T) * pair[2] for pair in factors]
    if head_dim is None:
        delta = deltas[0]
    else:
        shape = (len(rows), module.out_features // (3 * head_dim), head_dim)
        qkv = [rows.new_zeros(shape) if value is None else value.reshape(shape) for value in deltas]
        delta = torch.stack(qkv, dim=-2).flatten(1)
    output.index_copy_(0, positions, output.index_select(0, positions) + delta)
    return output
