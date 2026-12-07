"""Generic head-sharded expert parallelism (EP) skeleton.

Core provides only the parallel strategy and lifecycle orchestration: EP process
groups, head-sharded dispatch/combine (pure all-to-all, no reduction), and the
install driver that swaps in local-sized modules. Weight loading is NOT done here
— each model owns its layout and exposes local row ranges (e.g. ``ep_disk_ranges``);
the loader feeds those to SliceDiskMap, which reads just this rank's rows on both
initial load and VRAM disk onload. Head-major row slicing is just one possible
layout (MAGI-2's); per-expert keys, fused or quantized layouts plug in through the
same range interface without touching core.

A rank owns a contiguous run of whole MoE heads, so top-k routing stays
rank-local. Requires num_heads % ep_size == 0 (no padding). EP groups are
contiguous rank chunks inside the sequence axis, so EP collectives compose with
Ulysses SP on the SP-local shard.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .collectives import all_to_all_4d
from .context import parallel_context
from ..vram.initialization import skip_model_initialization


class HeadShardedMoEMixin:
    """Contract for a head-sharded MoE module. Subclasses own the weight layout.

    Core drives install through ``from_pure``; weight loading is the model's own
    concern — it exposes local row ranges (e.g. ``ep_disk_ranges``) that the loader
    passes to SliceDiskMap, so reads return this rank's rows on both initial load
    and VRAM disk onload.
    """

    # Set by install_expert_parallel; marks this module as EP-sharded.
    ep_sharded: bool = False

    @property
    def ep_num_heads(self) -> int:
        """Total MoE head count H; subclasses must implement."""
        raise NotImplementedError

    @property
    def ep_num_experts(self) -> int:
        """Per-head expert count E; subclasses must implement."""
        raise NotImplementedError

    def from_pure(self, ep_size: int) -> "HeadShardedMoEMixin":
        """Return a local-head-sized copy of this EP-agnostic module; subclasses must implement."""
        raise NotImplementedError

    def ep_dispatch(self, x_heads: torch.Tensor) -> torch.Tensor:
        """[B, T, H, D] -> [B, ep*T, H//ep, D]: shard the head dim, gather the token dim to head owners."""
        return all_to_all_4d(x_heads, 2, 1, parallel_context.get_expert_group())

    def ep_combine(self, y_local: torch.Tensor) -> torch.Tensor:
        """[B, ep*T, H//ep, D] -> [B, T, H, D]: shard the token dim, gather the head dim (inverse of dispatch)."""
        return all_to_all_4d(y_local, 1, 2, parallel_context.get_expert_group())


def install_expert_parallel(model, parallel_config) -> None:
    if parallel_config is None or not parallel_config.expert_enabled:
        return
    ep_size = parallel_config.expert.ep_size
    if ep_size <= 1:
        return
    group = parallel_context.get_expert_group()
    if group is None:
        raise RuntimeError("expert parallelism requires init_parallel() with an expert config")
    targets = [(name, m) for name, m in model.named_modules() if isinstance(m, HeadShardedMoEMixin)]
    for name, module in targets:
        num_heads = module.ep_num_heads
        if num_heads % ep_size != 0:
            raise ValueError(f"num_heads {num_heads} must be divisible by ep_size {ep_size}")
        with skip_model_initialization():
            new_module = module.from_pure(ep_size)
        new_module.ep_sharded = True
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, new_module)