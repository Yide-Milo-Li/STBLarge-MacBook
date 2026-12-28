"""The draft head that dfly.cu loads: DFly, the model.dfly_layers.* tensors that config.json's dfly_* keys describe."""

LAYER = ("self_attn.q_b_proj", "self_attn.linear_gate", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ONCE = ("mtp_fusion.eh_proj", "hidden_correction.gate_proj", "hidden_correction.up_proj", "hidden_correction.down_proj")


def refused(ckpt, cfg, names):
    c = {**cfg["text_config"], **{k: v for k, v in cfg.items() if k.startswith("dfly_")}}
    layers, targets = c["dfly_num_hidden_layers"], c["dfly_target_kv_layers"]
    if len(targets) != layers or targets != c["dfly_target_index_layer"]:
        return "dfly_target_kv_layers and dfly_target_index_layer: the engine takes the same layers for both, one a draft layer"
    if not all(0 <= t < c["num_hidden_layers"] and c["layer_types"][t] != "sliding_attention" for t in targets):
        return f"dfly_target_kv_layers {targets}: not all of them indexed layers of this model"
    drafts = cfg["speculative_config"]["num_speculative_tokens"]
    topk = c["compressed_indexer_group_topk"] * c["compressed_indexer_compress_ratio"]
    if c["dfly_mtp_fusion"] not in ("slot0", ["slot0"]) or not c["dfly_enable_hidden_correction"] or c["dfly_target_index_topk"] != topk or drafts != 5:
        return "a DFly head of another shape (dfly_mtp_fusion, dfly_enable_hidden_correction, dfly_target_index_topk or num_speculative_tokens)"
    c["dfly_mask_token_id"]  # a KeyError when it is not given
    need = [f"model.dfly_layers.{t}.weight" for t in [f"{i}.{x}" for i in range(layers) for x in LAYER] + list(ONCE)]
    return next((f"no tensor {t}" for t in need if t not in names), None)
