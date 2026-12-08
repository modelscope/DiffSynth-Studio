def ViduS3LightVAEStateDictConverter(state_dict):
    # checkpoint 同时含 raw（ae.student.*）与 EMA（model_ema.+去点）两套 key，use_ema=True 取 EMA
    state_dict_ = {}
    for name in state_dict:
        if name.startswith("ae.student."):
            raw = name[len("ae.student."):]
            ema = "model_ema." + name.replace(".", "")
            state_dict_[raw] = state_dict[ema] if ema in state_dict else state_dict[name]
    return state_dict_