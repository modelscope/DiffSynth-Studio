import math

import torch
import torch.nn.functional as F


def sinc_resample(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    if orig_freq == new_freq:
        return waveform

    orig_freq = int(orig_freq)
    new_freq = int(new_freq)
    gcd = math.gcd(orig_freq, new_freq)
    orig_freq //= gcd
    new_freq //= gcd

    in_shape = waveform.shape
    length = in_shape[-1]
    work = waveform.reshape(-1, 1, length).float()
    device = work.device

    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)

    idx = torch.arange(-width, width + orig_freq, device=device, dtype=torch.float32)
    t = (
        torch.arange(0, -new_freq, -1, device=device, dtype=torch.float32)[:, None, None] / new_freq
        + idx[None, None, :] / orig_freq
    )
    t = t * base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0, device=device), torch.sin(t) / t)
    kernels = kernels * window * scale

    work = F.pad(work, (width, width + orig_freq))
    resampled = F.conv1d(work, kernels, stride=orig_freq)
    resampled = resampled.transpose(1, 2).reshape(work.shape[0], -1)

    target_length = int(math.ceil(new_freq * length / orig_freq))
    resampled = resampled[..., :target_length]
    out = resampled.reshape(*in_shape[:-1], resampled.shape[-1])
    return out.to(waveform.dtype)


def _feature_output_len(num_samples: int, conv_kernel, conv_stride) -> int:
    length = num_samples
    for kernel, stride in zip(conv_kernel, conv_stride):
        length = (length - kernel) // stride + 1
    return max(length, 0)


def _pad_audio_to_feature_len(audio: torch.Tensor, target_len: int, conv_kernel, conv_stride) -> torch.Tensor:
    cur_len = _feature_output_len(audio.shape[-1], conv_kernel, conv_stride)
    if cur_len >= target_len:
        return audio
    lo = audio.shape[-1]
    stride0 = conv_stride[0]
    hi = lo + (target_len - cur_len) * stride0
    while _feature_output_len(hi, conv_kernel, conv_stride) < target_len:
        hi += stride0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _feature_output_len(mid, conv_kernel, conv_stride) >= target_len:
            hi = mid
        else:
            lo = mid
    return F.pad(audio, (0, hi - audio.shape[-1]))


class ViduS3Wav2Vec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        from transformers import Wav2Vec2FeatureExtractor
        config = Wav2Vec2Config(**{
            "activation_dropout": 0.1,
            "apply_spec_augment": True,
            "attention_dropout": 0.1,
            "bos_token_id": 1,
            "codevector_dim": 256,
            "contrastive_logits_temperature": 0.1,
            "conv_bias": False,
            "conv_dim": [512, 512, 512, 512, 512, 512, 512],
            "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
            "conv_stride": [5, 2, 2, 2, 2, 2, 2],
            "ctc_loss_reduction": "sum",
            "ctc_zero_infinity": False,
            "diversity_loss_weight": 0.1,
            "do_stable_layer_norm": False,
            "eos_token_id": 2,
            "feat_extract_activation": "gelu",
            "feat_extract_dropout": 0.0,
            "feat_extract_norm": "group",
            "feat_proj_dropout": 0.1,
            "feat_quantizer_dropout": 0.0,
            "final_dropout": 0.1,
            "gradient_checkpointing": False,
            "hidden_act": "gelu",
            "hidden_dropout": 0.1,
            "hidden_dropout_prob": 0.1,
            "hidden_size": 768,
            "initializer_range": 0.02,
            "intermediate_size": 3072,
            "layer_norm_eps": 1e-05,
            "layerdrop": 0.1,
            "mask_feature_length": 10,
            "mask_feature_prob": 0.0,
            "mask_time_length": 10,
            "mask_time_prob": 0.05,
            "model_type": "wav2vec2",
            "num_attention_heads": 12,
            "num_codevector_groups": 2,
            "num_codevectors_per_group": 320,
            "num_conv_pos_embedding_groups": 16,
            "num_conv_pos_embeddings": 128,
            "num_feat_extract_layers": 7,
            "num_hidden_layers": 12,
            "num_negatives": 100,
            "pad_token_id": 0,
            "proj_codevector_dim": 256,
            "vocab_size": 32,
        })
        self.model = Wav2Vec2Model(config)
        # masked_spec_embed absent from checkpoint (training-only); drop for strict load
        self.model.masked_spec_embed = None
        self.config = config
        self.feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1, sampling_rate=16000, padding_value=0.0,
            padding_side="right", do_normalize=True, return_attention_mask=False,
        )

    def forward(self, input_values):
        return self.model(input_values).last_hidden_state

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor, sample_rate: int = 48000) -> torch.Tensor:
        if waveform.ndim == 3:
            mono = waveform.detach().float().mean(dim=1)
        elif waveform.ndim == 2:
            mono = waveform.detach().float().mean(dim=0, keepdim=True)
        elif waveform.ndim == 1:
            mono = waveform.detach().float().unsqueeze(0)
        else:
            raise ValueError(f"unexpected waveform shape: {tuple(waveform.shape)}")
        if mono.shape[-1] == 0:
            raise ValueError("waveform is empty")

        target_len = max(1, int(round(mono.shape[-1] / float(sample_rate) * 50)))
        conv_kernel = self.model.config.conv_kernel
        conv_stride = self.model.config.conv_stride

        audio = sinc_resample(mono, sample_rate, 16000)
        audio = _pad_audio_to_feature_len(audio, target_len, conv_kernel, conv_stride)
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        input_values = self.feature_extractor(
            [row.cpu().numpy() for row in audio],
            sampling_rate=16000,
            return_tensors="pt",
        ).input_values.to(device, dtype)
        hidden = self.model(input_values).last_hidden_state
        if hidden.shape[1] < target_len:
            raise ValueError(f"wav2vec produced {hidden.shape[1]} frames < target_len={target_len}")
        return hidden[:, :target_len].contiguous()
