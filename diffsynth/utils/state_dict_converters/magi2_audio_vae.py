def Magi2AudioVAEStateDictConverter(state_dict):
    state_dict_ = {}
    for name in state_dict:
        if name.startswith('pretransform.model.'):
            state_dict_[name[len('pretransform.model.'):]] = state_dict[name]
    return state_dict_