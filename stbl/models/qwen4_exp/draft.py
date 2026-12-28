"""The draft head that mtp.cu loads: one MTP layer (mtp.*)."""


def refused(ckpt, cfg, names):
    n = cfg["text_config"]["mtp_num_hidden_layers"]
    if n != 1:
        return f"mtp_num_hidden_layers {n}: the engine takes 1"
    t = "mtp.pre_fc_norm_embedding.weight"
    return None if t in names else f"no tensor {t}"
