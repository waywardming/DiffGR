def build_optimizer_param_groups(model, config: dict):
    encoder_lr = config.get("encoder_lr")
    decoder_lr = config.get("decoder_lr")
    if encoder_lr is None and decoder_lr is None:
        return model.parameters()

    base_lr = float(config["lr"])
    encoder_lr = base_lr if encoder_lr is None else float(encoder_lr)
    decoder_lr = base_lr if decoder_lr is None else float(decoder_lr)
    encoder_parameters = [
        parameter
        for parameter in model.history_encoder.parameters()
        if parameter.requires_grad
    ]
    encoder_parameter_ids = {id(parameter) for parameter in encoder_parameters}
    decoder_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in encoder_parameter_ids
    ]
    return [
        {"params": encoder_parameters, "lr": encoder_lr},
        {"params": decoder_parameters, "lr": decoder_lr},
    ]
