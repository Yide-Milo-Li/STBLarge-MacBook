"""The draft head that dspark_load.cu loads: DSpark, the mtp.* blocks that config.json's dspark_* keys describe."""


def refused(ckpt, cfg, names):
    c = cfg["text_config"]
    block, targets, blocks = c["dspark_block_size"], c["dspark_target_layer_ids"], c["num_nextn_predict_layers"]
    if not 1 <= block <= 7:  # a block and its token fit a forward (kMaxPos)
        return f"dspark_block_size {block}: the engine takes 1 to 7"
    if not targets or not all(0 <= t < c["num_hidden_layers"] for t in targets):
        return f"dspark_target_layer_ids {targets}: not layers of this model"
    if blocks < 1 or not 1 <= c["dspark_num_experts_per_tok"] <= c["dspark_n_routed_experts"] or c["dspark_markov_rank"] < 1:
        return "a DSpark head of another shape"
    c["dspark_noise_token_id"]  # a KeyError when it is not given
    return next((f"no tensor mtp.{s}.attn_norm.weight" for s in range(blocks) if f"mtp.{s}.attn_norm.weight" not in names), None)
