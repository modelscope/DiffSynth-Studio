from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
import torch

from ...core.distributed import current_sequence_parallel_state, parallel_context
from ...core.loader.file import load_state_dict
from ..state_dict_converters.minimax_h3_dit import minimax_h3_diffusers_parameter_name
from .general import GeneralLoRALoader


_codecopsd_reference_rows = ContextVar("codecopsd_reference_rows", default=(None, None))


class MiniMaxH3LoRALoader(GeneralLoRALoader):
    def __init__(self, device="cpu", torch_dtype=torch.float32):
        super().__init__(device=device, torch_dtype=torch_dtype)

    def load_codecopsd(self, module, lora_config, alpha=1):
        if isinstance(lora_config, str):
            path = lora_config
        else:
            lora_config.download_if_necessary()
            path = lora_config.path
        state_dict = load_state_dict(path, torch_dtype=self.torch_dtype, device=self.device)
        converted = MiniMaxH3LoRAConverter.align_codecopsd_to_diffsynth_format(state_dict, alpha)
        hooks = {}
        for name, factors in converted.items():
            projection = module.get_submodule(name)
            head_dim = module.get_submodule(name.removesuffix(".qkv_proj")).head_dim if name.endswith(".qkv_proj") else None
            hooks[projection] = partial(self._add_codecopsd_residual, model=module, factors=factors, head_dim=head_dim)
        for projection, hook in hooks.items():
            projection.register_forward_hook(hook)

    @classmethod
    def wrap_model_fn(cls, model_fn):
        if getattr(model_fn, "_codecopsd_wrapped", False):
            return model_fn

        @wraps(model_fn)
        def wrapped(*args, **kwargs):
            anchor = kwargs.get("ref_visual_anchor")
            if not kwargs.get("codecopsd") or anchor is None:
                return model_fn(*args, **kwargs)
            ref_rows = kwargs["packed"]["img_pos"][:len(anchor)]
            with cls.codecopsd_reference_rows(kwargs["dit"], ref_rows):
                return model_fn(*args, **kwargs)

        wrapped._codecopsd_wrapped = True
        return wrapped

    @staticmethod
    @contextmanager
    def codecopsd_reference_rows(model, positions):
        token = _codecopsd_reference_rows.set((model, positions))
        try:
            yield
        finally:
            _codecopsd_reference_rows.reset(token)

    @staticmethod
    def _add_codecopsd_residual(module, args, output, *, model, factors, head_dim):
        active_model, positions = _codecopsd_reference_rows.get()
        if active_model is not model:
            return
        x = args[0]
        if current_sequence_parallel_state() is not None:
            shard_size = x.shape[0]
            positions = positions - parallel_context.get_sequence_rank() * shard_size
            positions = positions[(positions >= 0) & (positions < shard_size)]
        if positions.numel() == 0:
            return
        rows = x.index_select(0, positions)
        deltas = []
        for pair in factors:
            if pair is None:
                deltas.append(None)
            else:
                down, up, scale = pair
                deltas.append(((rows @ down.to(rows).T) @ up.to(rows).T) * scale)
        if head_dim is None:
            delta = deltas[0]
        else:
            shape = (len(rows), module.out_features // (3 * head_dim), head_dim)
            qkv = [rows.new_zeros(shape) if value is None else value.reshape(shape) for value in deltas]
            delta = torch.stack(qkv, dim=-2).flatten(1)
        output.index_copy_(0, positions, output.index_select(0, positions) + delta)
        return output

    @staticmethod
    def is_lightx2v_format(state_dict):
        for key in state_dict:
            if key.startswith("transformer_blocks.") and ".attn.to_q.lora_A.default.weight" in key:
                return True
        return False

    @staticmethod
    def is_vdn_adapter(state_dict):
        for key in state_dict:
            if key.startswith("transformer_blocks.") and ".attn.orig.to_q.lora_A." in key:
                return True
        return False

    @staticmethod
    def is_pi_h3_adapter(state_dict):
        suffixes = (".attn.to_out.0.lora_A.weight", ".ff.net.0.proj.lora_A.weight", ".ff.net.2.lora_A.weight")
        return any(key.startswith("transformer_blocks.") and key.endswith(suffixes) for key in state_dict)

    def convert_state_dict(self, state_dict, suffix=".weight"):
        if self.is_lightx2v_format(state_dict):
            state_dict = MiniMaxH3LoRAConverter.align_to_diffsynth_format(state_dict)
        elif self.is_vdn_adapter(state_dict):
            state_dict = MiniMaxH3LoRAConverter.align_vdn_to_diffsynth_format(state_dict)
        elif self.is_pi_h3_adapter(state_dict):
            state_dict = MiniMaxH3LoRAConverter.align_pi_h3_to_diffsynth_format(state_dict)
        return super().convert_state_dict(state_dict, suffix=suffix)


class MiniMaxH3LoRAConverter:

    @staticmethod
    def _source_prefix(target_prefix):
        if target_prefix.startswith("transformer_blocks."):
            return target_prefix.replace("transformer_blocks.", "blocks.", 1)
        if target_prefix.startswith("token_refiner.refiner_blocks."):
            return target_prefix.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.", 1)
        return target_prefix

    @staticmethod
    def _pair(state_dict, prefix):
        return (
            state_dict[f"{prefix}.lora_A.default.weight"],
            state_dict[f"{prefix}.lora_B.default.weight"],
        )

    @classmethod
    def align_to_diffsynth_format(cls, state_dict):
        converted = {}
        prefixes = {
            key.removesuffix(".lora_A.default.weight")
            for key in state_dict
            if key.endswith(".lora_A.default.weight")
        }

        attention_prefixes = sorted(
            prefix.removesuffix(".to_q")
            for prefix in prefixes
            if prefix.endswith(".attn.to_q")
        )
        consumed = set()
        for prefix in attention_prefixes:
            pairs = [cls._pair(state_dict, f"{prefix}.to_{name}") for name in "qkv"]
            ranks = {a.shape[0] for a, _ in pairs}
            rank = ranks.pop()
            out_features_set = {b.shape[0] for _, b in pairs}
            out_features = out_features_set.pop()

            a_fused = torch.cat([a for a, _ in pairs], dim=0)
            b_fused = torch.zeros(
                out_features * 3,
                rank * 3,
                dtype=pairs[0][1].dtype,
                device=pairs[0][1].device,
            )
            heads = out_features // 128
            for modality, (_, b) in enumerate(pairs):
                rows = (
                    torch.arange(out_features, device=b.device).reshape(heads, 128)
                    + modality * 128
                    + torch.arange(heads, device=b.device)[:, None] * 256
                ).reshape(-1)
                b_fused[rows, modality * rank : (modality + 1) * rank] = b

            target = cls._source_prefix(prefix) + ".qkv_proj"
            converted[target + ".lora_A.default.weight"] = a_fused
            converted[target + ".lora_B.default.weight"] = b_fused
            consumed.update(f"{prefix}.to_{name}" for name in "qkv")

        for prefix in sorted(prefixes - consumed):
            a, b = cls._pair(state_dict, prefix)
            target = cls._source_prefix(prefix)
            if target.endswith(".attn.to_out.0"):
                target = target.removesuffix(".to_out.0") + ".out_proj"
            elif target.endswith(".ff.net.0.proj"):
                target = target.removesuffix(".ff.net.0.proj") + ".mlp.fc1"
                up, gate = b.chunk(2, dim=0)
                b = torch.cat([gate, up], dim=0)
            elif target.endswith(".ff.net.2"):
                target = target.removesuffix(".ff.net.2") + ".mlp.fc2"
            else:
                raise ValueError(f"Unsupported LoRA target: {prefix}")
            converted[target + ".lora_A.default.weight"] = a
            converted[target + ".lora_B.default.weight"] = b
        return converted

    @staticmethod
    def _detect_vdn_adapter_name(state_dict):
        for key in state_dict:
            if ".lora_A." in key:
                return key.split(".lora_A.")[1].split(".")[0]
        return "default"

    @classmethod
    def _vdn_pair(cls, state_dict, prefix, adapter_name):
        return (
            state_dict[f"{prefix}.lora_A.{adapter_name}.weight"],
            state_dict[f"{prefix}.lora_B.{adapter_name}.weight"],
        )

    @classmethod
    def align_vdn_to_diffsynth_format(cls, state_dict, adapter_name=None):
        if adapter_name is None:
            adapter_name = cls._detect_vdn_adapter_name(state_dict)

        def base_prefix(prefix):
            return prefix.replace(".attn.orig.", ".attn.")

        a_suffix = f".lora_A.{adapter_name}.weight"
        found = {key.removesuffix(a_suffix) for key in state_dict if key.endswith(a_suffix)}
        base_to_found = {base_prefix(p): p for p in found}

        attention_prefixes = sorted(
            bp.removesuffix(".to_q")
            for bp in base_to_found
            if bp.endswith(".attn.to_q")
        )
        consumed = set()
        converted = {}
        for prefix in attention_prefixes:
            src_root = base_to_found[prefix + ".to_q"].removesuffix(".to_q")
            pairs = [cls._vdn_pair(state_dict, f"{src_root}.to_{name}", adapter_name) for name in "qkv"]
            ranks = {a.shape[0] for a, _ in pairs}
            rank = ranks.pop()
            out_features_set = {b.shape[0] for _, b in pairs}
            out_features = out_features_set.pop()

            a_fused = torch.cat([a for a, _ in pairs], dim=0)
            b_fused = torch.zeros(
                out_features * 3,
                rank * 3,
                dtype=pairs[0][1].dtype,
                device=pairs[0][1].device,
            )
            heads = out_features // 128
            for modality, (_, b) in enumerate(pairs):
                rows = (
                    torch.arange(out_features, device=b.device).reshape(heads, 128)
                    + modality * 128
                    + torch.arange(heads, device=b.device)[:, None] * 256
                ).reshape(-1)
                b_fused[rows, modality * rank : (modality + 1) * rank] = b

            target = cls._source_prefix(prefix) + ".qkv_proj"
            converted[target + ".lora_A.default.weight"] = a_fused
            converted[target + ".lora_B.default.weight"] = b_fused
            consumed.update(f"{src_root}.to_{name}" for name in "qkv")

        for src in sorted(found - consumed):
            a, b = cls._vdn_pair(state_dict, src, adapter_name)
            target = cls._source_prefix(base_prefix(src))
            if target.endswith(".attn.to_out.0"):
                target = target.removesuffix(".to_out.0") + ".out_proj"
            elif target.endswith(".ff.net.0.proj"):
                target = target.removesuffix(".ff.net.0.proj") + ".mlp.fc1"
                up, gate = b.chunk(2, dim=0)
                b = torch.cat([gate, up], dim=0)
            elif target.endswith(".ff.net.2"):
                target = target.removesuffix(".ff.net.2") + ".mlp.fc2"
            elif target == "norm_out.linear":
                target = "final_layer.adaln_proj.linear"
            elif target.endswith(".adaln_proj.linear"):
                pass
            else:
                raise ValueError(f"Unsupported LoRA target: {src}")
            converted[target + ".lora_A.default.weight"] = a
            converted[target + ".lora_B.default.weight"] = b
        return converted

    @staticmethod
    def align_pi_h3_to_diffsynth_format(state_dict):
        converted = {}
        for source_name in state_dict:
            if not source_name.endswith((".lora_A.weight", ".lora_B.weight")):
                continue
            name = minimax_h3_diffusers_parameter_name(source_name)
            weight = state_dict[source_name]
            if name.endswith(".mlp.fc1.lora_B.weight"):
                up, gate = weight.chunk(2, dim=0)
                weight = torch.cat((gate, up), dim=0)
            converted[name] = weight
        return converted

    @staticmethod
    def align_codecopsd_to_diffsynth_format(state_dict, alpha):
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
                target = f"blocks.{block_id}.attn.qkv_proj"
                qkv.setdefault(target, {})[projection] = (down, up, alpha)
            else:
                target = f"blocks.{block_id}.{projections[projection]}"
                if projection == "ff.net.0.proj":
                    up, gate = up.chunk(2, dim=0)
                    up = torch.cat((gate, up), dim=0)
                converted[target] = ((down, up, alpha),)
        for target, pairs in qkv.items():
            converted[target] = tuple(pairs.get(f"attn.to_{name}") for name in "qkv")
        return converted
