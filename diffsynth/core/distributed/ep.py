"""Expert parallelism (EP) for head-sharded and expert-sharded MoE layers.

MAGI-2 splits MoE heads across ranks. Each rank routes tokens within its
own heads, then sends the results back to the ranks that own the tokens.

Vidu-S3 Pro splits experts across ranks and keeps a full router on each rank.
Each rank computes the global top-k, runs its local experts, and contributes
to the sum for each token. Replicated inputs skip dispatch and use all-reduce.

``install_expert_parallel`` replaces each MoE layer with its local shard via
``from_pure``. The model provides ``ep_disk_ranges`` so the loader can read
only the weight rows owned by this rank.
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


class ExpertShardedMoEMixin:
    """Shard whole experts across P ranks. Each rank has T input tokens of width D and a full router."""

    ep_sharded: bool = False

    @property
    def ep_num_experts(self) -> int:
        """Total expert count E; subclasses must implement."""
        raise NotImplementedError

    def from_pure(self, ep_size: int) -> "ExpertShardedMoEMixin":
        """Return a local-expert-sized copy; subclasses must implement."""
        raise NotImplementedError

    def ep_dispatch(self, x: torch.Tensor) -> torch.Tensor:
        """[B, P, T, D] -> [B, 1, P*T, D] in rank order."""
        return all_to_all_4d(x, 1, 2, parallel_context.get_expert_group())

    def ep_combine(self, y_local: torch.Tensor, *, replicated: bool = False) -> torch.Tensor:
        """[B, 1, P*T, D] -> [B, 1, T, D]. Replicated inputs use all-reduce on [B, 1, T, D]."""
        group = parallel_context.get_expert_group()
        if replicated:
            y_local = y_local.contiguous()
            dist.all_reduce(y_local, group=group)
            return y_local
        return all_to_all_4d(y_local, 2, 1, group).sum(dim=1, keepdim=True)


def install_expert_parallel(model, parallel_config) -> bool:
    """Return whether this component contains any sharded modules."""
    if parallel_config is None or not parallel_config.expert_enabled:
        return False
    ep_size = parallel_config.expert.ep_size
    group = parallel_context.get_expert_group()
    if group is None:
        raise RuntimeError("expert parallelism requires init_parallel() with an expert config")
    targets = [(name, m) for name, m in model.named_modules() if isinstance(m, (HeadShardedMoEMixin, ExpertShardedMoEMixin))]
    if not targets:
        return False
    for name, module in targets:
        with skip_model_initialization():
            new_module = module.from_pure(ep_size)
        new_module.ep_sharded = True
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, new_module)
    return True
