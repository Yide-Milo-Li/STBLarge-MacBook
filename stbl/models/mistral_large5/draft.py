"""The draft head that mtp.cu loads: one MTP layer that params.json's mtp record describes."""


def refused(ckpt, cfg, names):
    m, d = cfg["mtp"], cfg["dsa"]
    if m["n_layers"] != 1 or m["norm_strategy"] != "megatron" or not m["is_moe"] or not m["shortcut_moe"] or m["nope"] != "nope":
        return "an mtp record of another shape"
    if any(m["dsa"][k] != d[k] for k in ("topk", "n_heads", "head_dim", "norm_eps")):
        return "an mtp record whose indexer differs from the main model's"
    return next((f"no tensor {t}" for t in ("mtp_layers.0.attention_norm.weight", "mtp_norm.weight") if t not in names), None)
