def Magi2TextEncoderStateDictConverter(state_dict):
    # The Qwen3.5 VL checkpoint also carries a generation head (lm_head) and MTP
    # weights that the base Qwen3_5Model encoder does not use; keep only model.*
    # (language_model + visual). Preview uses the language_model part text-only.
    state_dict_ = {}
    for key in state_dict:
        if key.startswith("model."):
            state_dict_[key] = state_dict[key]
    return state_dict_