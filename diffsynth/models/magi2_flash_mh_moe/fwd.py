# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Flash-MH-MoE forward — fused Triton kernel with deterministic scatter."""

from __future__ import annotations

import os

import torch


def _is_deterministic() -> bool:
    return os.environ.get("MAGI2_DETERMINISTIC", "0") == "1"


_atomic_bf16_ok = None


def _atomic_bf16_supported() -> bool:
    """One-shot probe: some accelerators lack bf16 tl.atomic_add; fall back to
    the deterministic host scatter path there."""
    global _atomic_bf16_ok
    if _atomic_bf16_ok is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _probe(p):
                tl.atomic_add(p + tl.arange(0, 1), tl.full((1,), 1.0, tl.bfloat16))

            buf = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
            _probe[(1,)](buf)
            torch.cuda.synchronize()
            _atomic_bf16_ok = bool(buf.item() == 1.0)
        except Exception:
            _atomic_bf16_ok = False
    return _atomic_bf16_ok


def flash_mh_moe_fwd(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
) -> torch.Tensor:
    """Flash-MH-MoE forward: gather → gate/up GEMM → SwiGLU7 → down GEMM → scatter.

    When ``MAGI2_DETERMINISTIC=1``, uses sequential scatter for bit-exact reproducibility.
    """
    from .triton import mh_moe_fwd_func

    return mh_moe_fwd_func(
        x=x,
        gather_ids=gather_ids,
        probs=probs,
        expert_offsets=expert_offsets,
        W_gate=W_gate,
        W_up=W_up,
        W_down=W_down,
        deterministic=_is_deterministic() or not _atomic_bf16_supported(),
    )
