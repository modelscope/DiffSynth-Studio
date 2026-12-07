import torch


class ViduS3TextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import T5GemmaConfig
        from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel
        config = T5GemmaConfig(**{
            "architectures": ["T5GemmaForConditionalGeneration"],
            "classifier_dropout_rate": 0.0,
            "dropout_rate": 0.0,
            "eos_token_id": [1, 107],
            "initializer_range": 0.02,
            "is_encoder_decoder": False,
            "model_type": "t5gemma",
            "pad_token_id": 0,
            "torch_dtype": "bfloat16",
            "use_cache": True,
            "encoder": {
                "attention_bias": False,
                "attention_dropout": 0.0,
                "attn_logit_softcapping": 50.0,
                "classifier_dropout_rate": 0.0,
                "dropout_rate": 0.0,
                "final_logit_softcapping": 30.0,
                "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": 3584,
                "initializer_range": 0.02,
                "intermediate_size": 14336,
                "layer_types": ["sliding_attention", "full_attention"] * 21,
                "max_position_embeddings": 8192,
                "model_type": "t5_gemma_module",
                "num_attention_heads": 16,
                "num_hidden_layers": 42,
                "num_key_value_heads": 8,
                "query_pre_attn_scalar": 256,
                "rms_norm_eps": 1e-06,
                "rope_theta": 10000.0,
                "sliding_window": 4096,
                "torch_dtype": "bfloat16",
                "use_cache": True,
                "vocab_size": 256000,
            },
        })
        config._attn_implementation = "sdpa"
        self.model = T5GemmaEncoderModel(config)
        self.config = config

    def forward(self, input_ids, attention_mask):
        rot = self.model.encoder.rotary_emb
        if rot.inv_freq.dtype != torch.float32:
            # dtype cast on load downcasts inv_freq; recompute RoPE in fp32
            base = rot.config.rope_parameters["rope_theta"]
            dim = getattr(rot.config, "head_dim", None) or rot.config.hidden_size // rot.config.num_attention_heads
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
            rot.inv_freq = inv_freq.to(rot.inv_freq.device)
            rot.original_inv_freq = rot.inv_freq.clone()
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
