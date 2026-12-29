"""The draft head that drafter.cu loads: the DSpark block in mtp.safetensors, a file of its own that config.json's mtp_config
describes."""

import os


def refused(ckpt, cfg, names):
    c, m = cfg["text_config"], cfg["mtp_config"]
    targets = m["target_layer_ids"]
    if (m["markov_head_type"] != "rnn_hidden" or m["q_bias"] or m["o_bias"] or m["hidden_size"] != c["hidden_size"] or not 2 <= m["block_size"] <= 8
            or m["num_attention_heads"] % m["num_key_value_heads"] or m["head_dim"] % 32 or m["head_dim"] > 128 or m["markov_rank"] < 1
            or m["sliding_window_size"] < 1):
        return "an mtp_config of another shape"
    if len(targets) < 2 or targets[-1] != c["num_hidden_layers"] or targets != sorted(set(targets)):
        return f"mtp_config.target_layer_ids {targets}: the engine takes rising layers that end with the layer count"
    return None if os.path.isfile(os.path.join(ckpt, "mtp.safetensors")) else "no mtp.safetensors"
