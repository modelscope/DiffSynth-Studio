"""State dict converter for the ACE Music v1 Flash DiT.

The bundle holds the DiT under ``model.``, the two text encoders under
``prompt_encoder.`` / ``lyrics_encoder.``, and the unconditional text and the trained
silence prefix at the top level. Only the DiT is split out here; its two legacy input
tables are not used by the release.
"""

# The top-level keys of the bundle that belong to the DiT.
TOP_LEVEL_KEYS = ("silence_latents", "prompt_null_emb", "lyrics_null_emb")
# The two legacy input tables of the DiT are not used by the release.
DROPPED_KEYS = ("model.embeddings.code_embed.weight", "model.embeddings.music_token_embed.weight")


def AceMusicFlashDiTStateDictConverter(state_dict):
    return {
        key.removeprefix("model."): state_dict[key]
        for key in state_dict
        if key not in DROPPED_KEYS and (key.startswith("model.") or key in TOP_LEVEL_KEYS)
    }
