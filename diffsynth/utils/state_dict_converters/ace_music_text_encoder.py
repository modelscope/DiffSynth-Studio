"""State dict converters for the two ACE Music v1 Flash text encoders.

Both encoders come from the DiT bundle, so each converter only splits its tower out.
"""


def _split(state_dict, prefix):
    return {key.removeprefix(prefix): state_dict[key] for key in state_dict if key.startswith(prefix)}


def AceMusicPromptEncoderStateDictConverter(state_dict):
    return _split(state_dict, "prompt_encoder.")


def AceMusicLyricsEncoderStateDictConverter(state_dict):
    return _split(state_dict, "lyrics_encoder.")
