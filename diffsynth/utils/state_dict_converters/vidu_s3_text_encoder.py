def ViduS3TextEncoderStateDictConverter(state_dict):
    state_dict_ = {}
    for name in state_dict:
        if name.startswith("model.encoder."):
            state_dict_[name] = state_dict[name]
    return state_dict_