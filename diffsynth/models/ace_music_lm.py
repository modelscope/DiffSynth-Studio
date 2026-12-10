"""ACE Music v1 Flash language model: Qwen3.5-2B run as a looped transformer.

The 24 physical layers are visited as ``8, 8-15 (repeated), 16-23``; the middle eight are
shared by both core visits, and a learned boundary rewrites the hidden state at the start of
each visit. Decoding is the released recipe: window repetition penalty, top-k, then top-p,
fed from one KV cache entry per token.
"""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import DynamicCache, Qwen3_5TextConfig, Qwen3_5TextModel
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from .ace_music_tower import LM_CONFIG

CONTEXT = 24576
ORTHO_EPS = 1e-6
INITIAL_STATE_SEED = 42


def inject(state, decay, write):
    """Remove the retained state's component along the first write, then add the write."""
    retained = state * decay
    value, anchor = retained.float(), write.float()
    coefficient = (value * anchor).sum(dim=-1, keepdim=True) / (anchor.square().sum(dim=-1, keepdim=True) + ORTHO_EPS)
    return (value - coefficient * anchor).to(retained.dtype) + write


class LoopInjection(nn.Module):
    """The learned loop boundary: the projection, its step width and its decay."""

    def __init__(self, hidden_size=2048, context=CONTEXT):
        super().__init__()
        # The bundle stores the projection as a linear layer's weight.
        self.projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.register_buffer("log_a", torch.zeros(hidden_size))
        self.register_buffer("dt_bias", torch.zeros(hidden_size))
        # The release ships no position table: both runtimes build it from this seed.
        generator = torch.Generator(device="cpu").manual_seed(INITIAL_STATE_SEED)
        initial = torch.randn(context, hidden_size, generator=generator) / math.sqrt(hidden_size)
        self.register_buffer("initial_state", initial, persistent=False)
        self.write = None

    def step(self, dtype):
        return F.softplus(self.dt_bias.float()).to(dtype)

    def decay(self, dtype):
        return torch.exp(-self.step(torch.float32) * self.log_a.float().exp()).to(dtype)


class Boundary(nn.Module):
    """A core visit preceded by the loop boundary: the first writes it, the second reuses it."""

    def __init__(self, layer, loop, first):
        super().__init__()
        self.layer, self.loop, self.first = layer, loop, first

    def forward(self, hidden_states, position_embeddings, **kwargs):
        loop = self.loop
        if self.first:
            # `projection(hidden)` rather than `hidden @ weight.T`: a quantized projection keeps
            # its weight compressed, so it only accepts this module-level matmul.
            loop.write = loop.projection(hidden_states) * loop.step(hidden_states.dtype)
            # The first token of this call: the table starts where the cached prefix ended.
            position_ids = kwargs.get("position_ids")
            start = int(position_ids[0, 0]) if position_ids is not None else 0
            hidden_states = loop.initial_state[start : start + hidden_states.shape[1]].to(hidden_states.dtype)
        state = inject(hidden_states, loop.decay(hidden_states.dtype), loop.write)
        return self.layer(state, position_embeddings=position_embeddings, **kwargs)


def penalize(logits, history, penalty, window):
    """The Flash window repetition penalty: negative logits scale up, positive ones down."""
    if not window or penalty == 1:
        return logits
    counts = {}
    for token in history[-window:]:
        counts[token] = counts.get(token, 0) + 1
    rows = torch.tensor(list(counts), dtype=torch.long, device=logits.device)
    factor = torch.tensor([float(penalty) ** count for count in counts.values()], dtype=torch.float32, device=logits.device)
    out = logits.float()
    values = out[rows]
    return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))


def truncate(probs, top_p, top_k):
    """Top-k exactly, renormalize, then top-p, with ties kept by lowest token id."""
    size = probs.numel()
    limit = min(top_k, size) if top_k else size
    if limit == size and top_p >= 1.0:
        return probs
    # A stable descending sort keeps tied values in ascending id order: the tie rule itself.
    values, indices = torch.sort(probs, descending=True, stable=True)
    order = torch.arange(size, device=probs.device)
    keep = order < limit
    if top_p < 1.0:
        before = torch.cumsum(values, 0) - values
        keep = keep & ((before < top_p * values.sum()) | (order == 0))
    kept = values * keep
    out = torch.zeros_like(probs)
    out[indices] = kept / kept.sum()
    return out


class AceMusicFlashLM(nn.Module):
    """The looped Qwen3.5 language model with the released sampling recipe."""

    _repeated_blocks = ["Qwen3_5DecoderLayer"]

    def __init__(self, depth=2, context=CONTEXT):
        super().__init__()
        self.config = Qwen3_5TextConfig(**LM_CONFIG)
        with torch.device("meta"):
            # The release is the multimodal wrapper's text tower, so its key path is kept.
            self.model = nn.Module()
            self.model.language_model = Qwen3_5TextModel(self.config)
        # The rotary tables are non-persistent buffers, so the meta build leaves them without data.
        self.model.language_model.rotary_emb = qwen.Qwen3_5TextRotaryEmbedding(self.config)
        # The middle eight physical layers are visited twice.
        middle = tuple(range(8, 16))
        self.layout = (*range(8), *middle * depth, *range(16, 24))
        self.context = context
        self.loop_injection = None
        self.tokenizer = None
        self.masks = {}
        self.layout_bound = False

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer
        self.first = tokenizer.convert_tokens_to_ids("<|00000|>")
        self.last = tokenizer.convert_tokens_to_ids("<|32767|>")
        self.think_id = tokenizer.convert_tokens_to_ids("</think>")
        stops = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.stops = frozenset(int(token) for token in stops)
        self.cot_stops = self.stops | {self.think_id}
        device = self.model.language_model.embed_tokens.weight.device
        text = torch.ones(self.config.vocab_size, dtype=torch.bool, device=device)
        text[tokenizer.convert_tokens_to_ids("<|endoftext|>") :] = False
        music = torch.zeros_like(text)
        music[self.first : self.last + 1] = True
        music[list(self.stops)] = True
        self.masks = {"plan": torch.zeros_like(text), "abc": ~text, "music": ~music}

    def _alias_layer(self, source):
        """A module for a second visit of a shared physical layer, holding the same weights."""
        # A structural copy rather than a freshly built layer: quantization swaps the linear
        # layers for backend-specific classes, which only a copy of the source keeps. Every
        # tensor is memoized so the alias adds modules but no weights.
        tensors = list(source.parameters()) + list(source.buffers())
        return copy.deepcopy(source, {id(tensor): tensor for tensor in tensors})

    def _bind_layout(self):
        if self.layout_bound:
            return
        tower = self.model.language_model
        self.config.num_hidden_layers = len(self.layout)
        self.config.layer_types = [self.config.layer_types[layer] for layer in self.layout]
        layers = list(tower.layers)
        bound = []
        for logical, physical in enumerate(self.layout):
            first = self.layout.index(physical) == logical
            layer = layers[physical] if first else self._alias_layer(layers[physical])
            # Every visit owns its own cache slot.
            (layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn).layer_idx = logical
            bound.append(Boundary(layer, self.loop_injection, first=first) if physical == 8 else layer)
        tower.layers = nn.ModuleList(bound)
        self.layout_bound = True

    def _apply(self, fn, recurse=True):
        rotary = self.model.language_model.rotary_emb
        device = rotary.inv_freq.device if hasattr(rotary, "inv_freq") else torch.device("cpu")
        super()._apply(fn, recurse)
        # The released runtime builds its table on the host, so the frequencies stay host computed.
        with torch.device("cpu"):
            rebuilt = type(rotary)(self.config)
        self.model.language_model.rotary_emb = rebuilt if device.type == "cpu" else rebuilt.to(device)
        return self

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def _logits(self, tokens, cache):
        hidden = self.model.language_model(input_ids=tokens, cache=cache, use_cache=True).last_hidden_state
        return F.linear(hidden[:, -1], self.model.language_model.embed_tokens.weight)[0].float()

    @torch.inference_mode()
    def generate(self, state, *, seed, limit, temperature=1.0, top_k=0, top_p=1.0, penalty=1.0, window=0):
        """Prefill the stage's prefix once, then decode one token at a time into ``state``."""
        self._bind_layout()
        stage = state["stage"]
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.context - len(prefix))
        if remaining <= 0:
            return
        device = self.model.language_model.embed_tokens.weight.device
        # The masks come from `set_tokenizer`, which runs while a VRAM-managed LM is still
        # offloaded to the host, so bring the stage mask to the device the logits live on.
        mask = self.masks[stage].to(device)
        generator = torch.Generator(device=device).manual_seed(int(seed))
        cache = DynamicCache(config=self.config)
        logits = self._logits(torch.tensor([prefix], dtype=torch.long, device=device), cache)
        for index in range(remaining):
            logits = logits.masked_fill(mask, float("-inf"))
            probs = torch.softmax(penalize(logits, state["ids"], penalty, window) / temperature, dim=-1)
            token = int(torch.multinomial(truncate(probs, top_p, top_k), 1, generator=generator).item())
            state["ids"].append(token)
            if stage == "music":
                if token in self.stops:
                    return
                state["music_tokens"].append(token - self.first)
            elif token in self.cot_stops or (stage == "abc" and "</abc>" in self.decode(state["ids"])):
                return
            if index + 1 < remaining:
                logits = self._logits(torch.tensor([[token]], dtype=torch.long, device=device), cache)
