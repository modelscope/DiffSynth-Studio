def ViduS3Wav2VecStateDictConverter(state_dict):
    state_dict_ = {}
    for name in state_dict:
        if name.startswith("wav2vec2."):
            state_dict_["model." + name[len("wav2vec2."):]] = state_dict[name]
    return state_dict_