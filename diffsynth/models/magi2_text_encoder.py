import torch
from typing import Optional


class Magi2TextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        config = Qwen3_5TextConfig(**{
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_act": "silu",
            "hidden_size": 5120,
            "initializer_range": 0.02,
            "intermediate_size": 17408,
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "mlp_only_layers": [],
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": 24,
            "num_hidden_layers": 64,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-06,
            "use_cache": True,
            "vocab_size": 248320,
            "mamba_ssm_dtype": "float32",
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        })
        self.model = Qwen3_5TextModel(config)
        self.config = config

    def _ensure_fp32_rope(self):
        # .to(bf16) casts the inv_freq buffer and shifts rope angles; rebuild it in fp32.
        rotary = self.model.rotary_emb
        if rotary.inv_freq.dtype == torch.float32:
            return
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        init_fn = rotary.compute_default_rope_parameters if rotary.rope_type == "default" else ROPE_INIT_FUNCTIONS[rotary.rope_type]
        inv_freq, rotary.attention_scaling = init_fn(self.config, rotary.inv_freq.device)
        rotary.inv_freq = inv_freq
        rotary.original_inv_freq = inv_freq.clone()

    def _prepare_conv1d(self):
        # Qwen3.5 reads `conv1d.weight` directly instead of calling the module, so its
        # VRAM wrapper never gets a forward call to trigger lazy loading.
        for layer in self.model.layers:
            conv1d = getattr(getattr(layer, "linear_attn", None), "conv1d", None)
            if conv1d is not None and hasattr(conv1d, "preparing"):
                conv1d.preparing()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        self._ensure_fp32_rope()
        self._prepare_conv1d()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        return outputs.hidden_states[-3]


def insert_cjk_split(tokenizer):
    from tokenizers import Regex, pre_tokenizers
    cjk_split = pre_tokenizers.Split(
        pattern=Regex(
            r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
        ),
        behavior="isolated",
    )
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [cjk_split, tokenizer.backend_tokenizer.pre_tokenizer]
    )
    tokenizer._magi2_cjk_split = True