"""Compare the mapped CPU runner with an ordinary small Transformers model."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "ref"))
from run_ref_qwen4_moe_cpu import build, capture, checkpoint_reader, model_api


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    cfg = Qwen4MoeTextConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=2, num_experts=4, num_experts_per_tok=2,
        hc_count=4, hc_lowrank=8, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        layer_types=["full_attention", "linear_attention"], num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, indexer_n_heads=2, indexer_head_dim=32, indexer_kv_heads=1,
        indexer_budget=8, indexer_compress_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.5,
                         "mrope_section": [3, 3, 2]}, ple_layer_ids=[2], ple_embed_dim=64,
        ngram_vocab_size_base=32, split_ngram_parts=2, eos_token_id=3, pad_token_id=0,
    )
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    original = model_api.Qwen4MoeForCausalLM(cfg).eval()
    state = {}
    for name, value in original.state_dict().items():
        key = name.replace("model.", "model.language_model.", 1)
        if value.is_floating_point():
            value = value.bfloat16()
        if key.endswith("ngram_embedding.weight"):
            for i, part in enumerate(value.chunk(2)):
                state[key.removesuffix("weight") + f"shard_{i}.weight"] = part
        else:
            state[key] = value
    original.bfloat16()
    original.model.rotary_emb = model_api.Qwen4MoeTextRotaryEmbedding(cfg)
    prompt = [1, 3, 9, 2]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        save_file({k: v.clone() for k, v in state.items()}, root / "tiny.safetensors")
        index = {"weight_map": {k: "tiny.safetensors" for k in state}}
        (root / "model.safetensors.index.json").write_text(json.dumps(index))
        with checkpoint_reader(root) as tensor:
            model = build(cfg, tensor)
            for mode in ("batch", "serial", "boundary"):
                count = 1 if mode == "boundary" else 8
                direct = capture(original, prompt, count, mode)
                mapped = capture(model, prompt, count, mode)
                for key in direct:
                    np.testing.assert_array_equal(direct[key], mapped[key], err_msg=f"{mode} {key}")
                positions = np.arange(7, 12) if mode == "boundary" else np.arange(11)
                np.testing.assert_array_equal(mapped["positions"], positions)
                assert mapped["streams"].shape == (len(positions), 2, 4, 64)
                assert mapped["routes"].shape == (len(positions), 2, 2)
                assert mapped["router_logits"].shape == (len(positions), 2, 4)
                scores = np.take_along_axis(mapped["router_logits"], mapped["routes"], axis=-1)
                np.testing.assert_array_equal(scores, np.sort(mapped["router_logits"], axis=-1)[..., -1:-3:-1])
                np.testing.assert_array_equal(mapped["qsa_layers"], [0])
                if mode == "boundary":
                    for pos, row in zip(positions, mapped["selected_indices"][:, 0], strict=True):
                        kept = row[row >= 0]
                        assert len(np.unique(kept)) == len(kept) == (8 if pos == 11 else pos + 1)
                        assert kept.max() <= pos
            # The two official runs of check 1, longer than the default capture and past the indexer's budget.
            runs = {mode: capture(model, prompt, 40, mode) for mode in ("batch", "serial")}
            for mode, run in runs.items():
                assert run["logits"].shape == (40, 128) and len(run["positions"]) == len(run["streams"]) == 43
                np.testing.assert_array_equal(run["ids"], run["logits"].argmax(-1))
                np.testing.assert_array_equal(run["ids"][:8], capture(model, prompt, 8, mode)["ids"])
                np.savez(root / f"{mode}.npz", **run)
            line = subprocess.run([sys.executable, ROOT / "scripts/compare.py", root / "batch.npz", root / "serial.npz"],
                                  check=True, capture_output=True, text=True).stdout.splitlines()[-1]
            assert line.startswith(("same 40 tokens", "first difference at token")), line
            # A reply ends at its first end token, whose logits and layers are kept.
            ids = runs["batch"]["ids"].tolist()
            last = max(map(ids.index, ids))
            assert last > 0
            ended = capture(model, prompt, 40, "batch", stop={ids[last]})
            for key in ("ids", "logits"):
                np.testing.assert_array_equal(ended[key], runs["batch"][key][:last + 1])
            for key in ("positions", "streams", "routes", "router_logits", "selected_indices"):
                assert len(ended[key]) == len(prompt) + last, key
    print("PASS batch, serial, indexer boundary and long captures on a two-layer synthetic model")


if __name__ == "__main__":
    main()
