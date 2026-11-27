def Magi2TextEncoderStateDictConverter(state_dict):
    state_dict_ = {}
    for key in state_dict:
        if key.startswith('model.language_model.'):
            new_key = 'model.' + key[len('model.language_model.'):]
            state_dict_[new_key] = state_dict[key]
    return state_dict_