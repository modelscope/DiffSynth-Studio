import warnings

import torch
import torch.nn.functional as F

from ...core.attention.common import rearrange_qkv, rearrange_out

try:
    from sageattention import sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp8_cuda_sm90
    SAGE_ATTN_AVAILABLE = True
except Exception:
    SAGE_ATTN_AVAILABLE = False


def sage_attention(q, k, v, *, tensor_layout="NHD"):
    if q.device.type != "cuda":
        warnings.warn("sage_attention_8bit requires a CUDA device; falling back to SDPA.")
    elif not SAGE_ATTN_AVAILABLE:
        warnings.warn("sageattention is not installed; falling back to SDPA. Install it with `pip install sageattention`.")
    else:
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
        warnings.warn(f"sage_attention_8bit does not support SM{capability[0]}{capability[1]}; falling back to SDPA.")
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=q.shape[1] != k.shape[1])
    return out.transpose(1, 2)


def sage_attention_8bit(q, k, v, q_pattern="b n s d", k_pattern="b n s d", v_pattern="b n s d", out_pattern="b n s d", dims=None, scale=None):
    q, k, v = rearrange_qkv(q, k, v, q_pattern, k_pattern, v_pattern, "b s n d", dims)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = sage_attention(q, k, v, tensor_layout="NHD")
    return rearrange_out(out, out_pattern, "b s n d", dims)
