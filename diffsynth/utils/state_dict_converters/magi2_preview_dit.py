def Magi2PreviewDiTStateDictConverter(state_dict):
    state_dict_ = {}
    for key in state_dict:
        state_dict_[key] = state_dict[key]
        if key.endswith('router.expert_bias_ema'):
            state_dict_[key[:-len('_ema')]] = state_dict[key]
    return state_dict_