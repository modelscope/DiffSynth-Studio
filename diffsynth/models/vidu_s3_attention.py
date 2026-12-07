import torch
from torch import Tensor

from ..core.attention import attention_forward
from ..core.attention.common import rearrange_qkv, rearrange_out


def sage_attention(q: Tensor, k: Tensor, v: Tensor, *, tensor_layout: str = "NHD") -> Tensor:
    from flash_attn import flash_attn_func
    from sageattention import sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp8_cuda_sm90
    capability = torch.cuda.get_device_capability(q.device)
    with torch.cuda.device(q.device):
        if capability == (9, 0):
            return sageattn_qk_int8_pv_fp8_cuda_sm90(
                q, k, v, tensor_layout=tensor_layout, is_causal=False,
                qk_quant_gran="per_thread", pv_accum_dtype="fp32+fp32", smooth_k=True,
            )
        if capability in ((8, 9), (12, 0), (12, 1)):
            granularity = "per_thread" if capability == (8, 9) else "per_warp"
            return sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, tensor_layout=tensor_layout, is_causal=False,
                qk_quant_gran=granularity, pv_accum_dtype="fp32+fp32", smooth_k=True, smooth_v=False,
            )
        if capability in ((10, 0), (10, 3)):
            if tensor_layout == "NHD":
                return flash_attn_func(q, k, v, causal=False)
            if tensor_layout == "HND":
                result = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False)
                return result.transpose(1, 2)
            raise ValueError(f"Invalid attention tensor layout: {tensor_layout}")
    raise NotImplementedError(f"Vidu-S3 attention is unavailable for SM{capability[0]}{capability[1]}")


def flash_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    from flash_attn import flash_attn_func
    return flash_attn_func(q, k, v, causal=False)


def _sage_local(q, k, v, q_pattern, k_pattern, v_pattern, out_pattern, **kwargs):
    q, k, v = rearrange_qkv(q, k, v, q_pattern, k_pattern, v_pattern, "b s n d", None)
    out = sage_attention(q, k, v, tensor_layout="NHD")
    return rearrange_out(out, out_pattern, "b s n d", None)


def _flash_local(q, k, v, q_pattern, k_pattern, v_pattern, out_pattern, **kwargs):
    q, k, v = rearrange_qkv(q, k, v, q_pattern, k_pattern, v_pattern, "b s n d", None)
    out = flash_attention(q, k, v)
    return rearrange_out(out, out_pattern, "b s n d", None)


def vidu_sage_attention_forward(q, k, v):
    return attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d",
                             out_pattern="b s n d", customized_attention_forward=_sage_local)


def vidu_flash_attention_forward(q, k, v):
    return attention_forward(q, k, v, q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d",
                             out_pattern="b s n d", customized_attention_forward=_flash_local)