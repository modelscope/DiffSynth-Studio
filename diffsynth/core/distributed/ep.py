"""Generic head-sharded expert parallelism (EP).

A rank owns a contiguous run of whole MoE heads, so top-k routing stays
rank-local and no expert score crosses a rank: dispatch/combine are pure
all-to-all data movement with no reduction. Requires num_heads % ep_size == 0
(no padding). EP groups are contiguous rank chunks inside the sequence axis,
so EP collectives compose with Ulysses SP on the SP-local shard.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from .collectives import all_to_all_head_shard
from .context import parallel_context


@dataclass(frozen=True)
class ExpertParallelState:
    group: dist.ProcessGroup
    rank: int
    world_size: int
    head_start: int
    num_local_heads: int
    num_experts: int

    def __deepcopy__(self, memo):
        # ProcessGroup is not picklable; the state is immutable and shareable.
        return self


def expert_parallel_recipe(sharded_param_dims: dict[str, int], *,
                           num_heads_attr: str = "num_heads",
                           num_experts_attr: str = "num_experts"):
    """Class decorator declaring which params/buffers shard along head-major
    flattened-expert rows (H*E) or heads (H), and on which dim."""
    def deco(cls):
        cls._expert_parallel_recipe = {
            "sharded_param_dims": dict(sharded_param_dims),
            "num_heads_attr": num_heads_attr,
            "num_experts_attr": num_experts_attr,
        }
        return cls
    return deco


def _recipe_of(module):
    for cls in type(module).__mro__:
        recipe = cls.__dict__.get("_expert_parallel_recipe")
        if recipe is not None:
            return recipe
    return None


class HeadShardedMoEMixin:
    ep_state: ExpertParallelState | None = None

    def ep_dispatch(self, x_heads: torch.Tensor) -> torch.Tensor:
        """[T, H, D] -> [ep*T, H_local, D] (tokens gathered for owned heads)."""
        st = self.ep_state
        T, H, D = x_heads.shape
        ep = st.world_size
        x = x_heads.view(T, ep, st.num_local_heads, D).transpose(0, 1).contiguous()
        y = all_to_all_head_shard(x, st.group)
        return y.reshape(ep * T, st.num_local_heads, D)

    def ep_combine(self, y_local: torch.Tensor) -> torch.Tensor:
        """[ep*T, H_local, D] -> [T, H, D] (inverse of ep_dispatch)."""
        st = self.ep_state
        ep = st.world_size
        T = y_local.shape[0] // ep
        D = y_local.shape[-1]
        y = y_local.view(ep, T, st.num_local_heads, D)
        x = all_to_all_head_shard(y, st.group)
        return x.transpose(0, 1).reshape(T, ep * st.num_local_heads, D)

    def ep_row_range(self) -> tuple[int, int]:
        st = self.ep_state
        rows = st.num_local_heads * st.num_experts
        return st.rank * rows, (st.rank + 1) * rows


def install_expert_parallel(model, parallel_config) -> None:
    if parallel_config is None or not parallel_config.expert_enabled:
        return
    ep_size = parallel_config.expert.ep_size
    if ep_size <= 1:
        return
    group = parallel_context.get_expert_group()
    if group is None:
        raise RuntimeError("expert parallelism requires init_parallel() with an expert config")
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    for module in model.modules():
        recipe = _recipe_of(module)
        if recipe is None:
            continue
        num_heads = getattr(module, recipe["num_heads_attr"])
        num_experts = getattr(module, recipe["num_experts_attr"])
        if num_heads % ep_size != 0:
            raise ValueError(f"num_heads {num_heads} must be divisible by ep_size {ep_size}")
        local_heads = num_heads // ep_size
        module.ep_state = ExpertParallelState(group, rank, world, rank * local_heads, local_heads, num_experts)
        for name, dim in recipe["sharded_param_dims"].items():
            holder = module
            parts = name.split(".")
            for p in parts[:-1]:
                holder = getattr(holder, p)
            leaf = parts[-1]
            old = getattr(holder, leaf)
            shape = list(old.shape)
            shape[dim] //= ep_size
            new = old.new_empty(shape)
            if isinstance(old, torch.nn.Parameter):
                holder._parameters[leaf] = torch.nn.Parameter(new, requires_grad=old.requires_grad)
            else:
                holder._buffers[leaf] = new


class EpShardMap(dict):
    """Lazy row-slicing dict view over a state dict or DiskMap for EP-owned keys.

    Subclasses dict so torch.load_state_dict accepts it; all access is overridden
    to stay lazy (no full materialization)."""

    def __init__(self, underlying, ranges: dict[str, tuple[int, int, int]]):
        super().__init__()
        self.underlying = underlying
        self.ranges = ranges

    def __getitem__(self, key):
        tensor = self.underlying[key]
        if key in self.ranges:
            start, stop, dim = self.ranges[key]
            # clone: a narrow view would pin the full tensor's storage alive
            return tensor.narrow(dim, start, stop - start).clone()
        return tensor

    def __iter__(self):
        return iter(self.underlying)

    def __len__(self):
        return sum(1 for _ in self.underlying)

    def __contains__(self, key):
        return key in self.underlying

    def keys(self):
        return list(self.underlying)

    def items(self):
        return ((k, self[k]) for k in self.underlying)

    def values(self):
        return (self[k] for k in self.underlying)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def shard_state_dict_for_expert_parallel(model, state_dict):
    if isinstance(state_dict, EpShardMap):
        return state_dict
    ranges = {}
    for prefix, module in model.named_modules():
        if getattr(module, "ep_state", None) is None:
            continue
        recipe = _recipe_of(module)
        start, stop = module.ep_row_range()
        for name, dim in recipe["sharded_param_dims"].items():
            key = f"{prefix}.{name}" if prefix else name
            ranges[key] = (start, stop, dim)
    if not ranges:
        return state_dict
    return EpShardMap(state_dict, ranges)


def ep_slice_loaded_tensor(module, name: str, tensor: torch.Tensor) -> torch.Tensor:
    """No-op unless the module is EP-sharded; used by VRAM disk onloads."""
    state = getattr(module, "ep_state", None)
    recipe = _recipe_of(module)
    if state is None or recipe is None or name not in recipe["sharded_param_dims"]:
        return tensor
    start, stop = module.ep_row_range()
    return tensor.narrow(recipe["sharded_param_dims"][name], start, stop - start).clone()


def iter_head_chunks(num_local_heads: int, num_experts: int, max_flatten_experts: int):
    """Balanced head chunks keeping chunk_heads*E <= limit (kernel ceilings)."""
    if max_flatten_experts <= 0 or num_local_heads * num_experts <= max_flatten_experts:
        yield 0, num_local_heads
        return
    per_chunk = max(1, max_flatten_experts // num_experts)
    n_chunks = (num_local_heads + per_chunk - 1) // per_chunk
    per_chunk = (num_local_heads + n_chunks - 1) // n_chunks
    for start in range(0, num_local_heads, per_chunk):
        yield start, min(start + per_chunk, num_local_heads)