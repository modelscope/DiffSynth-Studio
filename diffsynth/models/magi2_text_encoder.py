import torch
from typing import Optional

from ..core.vram import DtypeGuardMixin

FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers


class Magi2TextEncoder(DtypeGuardMixin, torch.nn.Module):
    """Qwen3.5-27B VL encoder shared by MAGI-2-preview (text-only) and MAGI-2 (joint chat).

    A pure model: the pipeline owns the tokenizer/processor and builds the inputs.
    Text-only calls pass ``input_ids``/``attention_mask``; joint calls pass the
    processor tensors (``pixel_values``/``pixel_values_videos``/``*_grid_thw``/
    ``mm_token_type_ids``) and ``output_hidden_states=[FEATURE_LAYER]``.
    """

    _repeated_blocks = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]

    def __init__(self):
        super().__init__()
        from transformers import Qwen3_5Config, Qwen3_5Model
        config = Qwen3_5Config(**{
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "image_token_id": 248056,
            "model_type": "qwen3_5",
            "tie_word_embeddings": False,
            "video_token_id": 248057,
            "vision_end_token_id": 248054,
            "vision_start_token_id": 248053,
            "text_config": {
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
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16,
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
                    "partial_rotary_factor": 0.25,
                },
            },
            "vision_config": {
                "deepstack_visual_indexes": [],
                "depth": 27,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152,
                "in_channels": 3,
                "initializer_range": 0.02,
                "intermediate_size": 4304,
                "model_type": "qwen3_5",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 5120,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
            },
        })
        self.model = Qwen3_5Model(config)
        self.config = config

    @property
    def dtype_guarded_tensor_names(self):
        return (
            "model.visual.rotary_pos_emb.inv_freq",
            "model.visual.rotary_pos_emb.original_inv_freq",
        )

    def _ensure_fp32_rope(self, device):
        # VRAM management moves wrapped layers, not the rotary buffers.
        rotary = self.model.language_model.rotary_emb
        if rotary.inv_freq.dtype != torch.float32:
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
            init_fn = rotary.compute_default_rope_parameters if rotary.rope_type == "default" else ROPE_INIT_FUNCTIONS[rotary.rope_type]
            inv_freq, rotary.attention_scaling = init_fn(self.config.text_config, device)
            rotary.inv_freq = inv_freq
            rotary.original_inv_freq = inv_freq.clone()
        rotary.to(device=device)

    def get_reference_features(self, pixels, grid, kind):
        self.model.visual.rotary_pos_emb.to(device=pixels.device)
        return getattr(self.model, f"get_{kind}_features")(pixels, grid, return_dict=True).pooler_output[0]

    def embed(self, inputs):
        # Run the vision tower one reference at a time; HF would batch them all
        # and keep every reference's features through each layer.
        self.model.rope_deltas = None
        model, ids = self.model, inputs["input_ids"]
        embeds = model.get_input_embeddings()(ids)
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid_thw = inputs[f"{kind}_grid_thw"]
            patches = grid_thw.prod(-1)
            slots = (
                (ids[0] == getattr(model.config, f"{kind}_token_id"))
                .nonzero(as_tuple=True)[0]
                .split((patches // model.visual.spatial_merge_size**2).tolist())
            )
            for pixels, grid, at in zip(inputs[key].split(patches.tolist()), grid_thw.split(1), slots):
                features = self.get_reference_features(pixels.to(ids.device), grid, kind)
                embeds[0, at] = features.to(embeds.dtype)
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
        )
        return embeds, positions

    def _prepare_conv1d(self):
        # Qwen3.5 reads `conv1d.weight` directly instead of calling the module, so its
        # VRAM wrapper never gets a forward call to trigger lazy loading.
        for layer in self.model.language_model.layers:
            conv1d = getattr(getattr(layer, "linear_attn", None), "conv1d", None)
            if conv1d is not None and hasattr(conv1d, "preparing"):
                conv1d.preparing()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        output_hidden_states=True,
    ):
        self._ensure_fp32_rope((input_ids if input_ids is not None else inputs_embeds).device)
        self._prepare_conv1d()
        # RoPE deltas are a generation cache, not state shared between chats.
        self.model.rope_deltas = None
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            output_hidden_states=output_hidden_states,
            use_cache=False,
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