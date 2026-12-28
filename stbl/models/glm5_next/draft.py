"""The draft head that mtp.cu loads: one MTP layer, stored after the main layers."""


def refused(ckpt, cfg, names):
    c = cfg["text_config"]
    if c["num_nextn_predict_layers"] != 1:
        return f"num_nextn_predict_layers {c['num_nextn_predict_layers']}: the engine takes 1"
    t = f"model.language_model.layers.{c['num_hidden_layers']}.enorm.weight"
    return None if t in names else f"no tensor {t}"
