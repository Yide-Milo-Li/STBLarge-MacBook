"""Run the host decode against Transformers on a small synthetic model with every layer type.

Needs torch and a Transformers release with qwen4_moe. The model has the structure of
Qwen4-35B-A3B at sizes the host reference's sum orders accept, random weights, an n-gram layer
and an indexer budget of two groups, so the selection drops groups within a short sequence.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ref"))
import stage_reference
from run_ref_qwen4_moe_cpu import capture, model_api

# The keys model_shape.cpp reads from text_config.
KEYS = ("hidden_size vocab_size num_hidden_layers num_experts num_experts_per_tok moe_intermediate_size "
        "shared_expert_intermediate_size hc_count hc_lowrank linear_num_key_heads linear_num_value_heads "
        "linear_key_head_dim linear_value_head_dim linear_conv_kernel_dim num_attention_heads num_key_value_heads "
        "head_dim indexer_n_heads indexer_head_dim indexer_budget indexer_compress_ratio indexer_kv_heads "
        "output_gate_type ple_conv_kernel_size ple_embed_dim ngram_size heads_per_ngram split_ngram_parts "
        "eos_token_id rms_norm_eps ple_layer_ids layer_types").split()


def main():
    tool = Path(sys.argv[1]).resolve()
    layer_types = ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"]
    torch.manual_seed(29)
    torch.set_num_threads(1)
    cfg = Qwen4MoeTextConfig(
        vocab_size=160, hidden_size=256, num_hidden_layers=5, num_experts=32, num_experts_per_tok=4,
        hc_count=4, hc_lowrank=32, moe_intermediate_size=64, shared_expert_intermediate_size=96,
        layer_types=list(layer_types),
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32, indexer_n_heads=2, indexer_head_dim=32, indexer_kv_heads=1,
        indexer_budget=8, indexer_compress_ratio=4, output_gate_type="sigmoid",
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.5,
                         "mrope_section": [3, 3, 2]}, ple_layer_ids=[2], ple_embed_dim=256,
        ngram_vocab_size_base=32, split_ngram_parts=2, eos_token_id=3, pad_token_id=0,
    )
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    model = model_api.Qwen4MoeForCausalLM(cfg).eval()
    # Default initialization leaves most norm weights and gates at values that hide mistakes.
    with torch.no_grad():
        for name, value in model.named_parameters():
            if value.ndim == 1:
                value.add_(torch.randn_like(value) * 0.2)
            elif "embed" not in name:
                value.mul_(4.0)
    model.bfloat16()
    model.model.rotary_emb = model_api.Qwen4MoeTextRotaryEmbedding(cfg)
    state = {}
    for name, value in model.state_dict().items():
        key = name.replace("model.", "model.language_model.", 1)
        if key.endswith("ngram_embedding.weight"):
            for i, part in enumerate(value.chunk(2)):
                state[key.removesuffix("weight") + f"shard_{i}.weight"] = part
        else:
            state[key] = value
    text = {key: getattr(cfg, key) for key in KEYS}
    unset = [key for key, value in text.items() if value is None]
    if unset:
        raise SystemExit(f"the configuration leaves {unset} unset")
    # The configuration renames full_attention in memory. A checkpoint's config.json keeps it.
    text["layer_types"] = layer_types
    text["rope_parameters"] = {"rope_theta": cfg.rope_parameters["rope_theta"],
                               "partial_rotary_factor": cfg.rope_parameters["partial_rotary_factor"]}
    prompt = [1, 9, 3, 17, 3, 3, 40, 2, 77, 5, 9, 3, 150, 21, 8, 60, 33, 12, 99, 4]
    failed = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        save_file({k: v.clone().contiguous() for k, v in state.items()}, root / "tiny.safetensors")
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "tiny.safetensors" for k in state}}))
        (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": text}))
        for mode in ("serial", "boundary"):
            result = capture(model, prompt, 1 if mode == "boundary" else 8, mode)
            if mode == "serial":
                kept = [int((row >= 0).sum()) for row in result["selected_indices"][-1]]
                assert kept == [8 + (len(prompt) + 7) % 4] * 2, kept  # the last position dropped groups
            np.savez(root / f"{mode}.npz", **result)
            command = [sys.executable, str(Path(__file__).with_name("compare_reference.py")), "--npz", str(root / f"{mode}.npz"),
                       "--tool", str(tool), "--ckpt", str(root), "--work", str(root / mode), "--any-shape",
                       "--report", str(root / f"{mode}.json")] + (["--trace"] if mode == "serial" else [])
            subprocess.run(command, check=True)
            report = json.loads((root / f"{mode}.json").read_text())
            forced = report["runs"]["forced"]
            identical = sum(item["identical"] for item in forced["layers"])
            clean = sum(item["clean"] for item in forced["layers"])
            print(f"{mode}: {identical} of {clean} forced layer positions identical in every word, "
                  f"{len(forced['changes'])} changed decisions")
            failed += [f"{mode}: {reason}" for reason in report["failed"]]
            # On a model this small most layer positions match the capture in every word.
            if mode == "serial" and identical < clean // 2:
                failed.append(f"{mode}: only {identical} of {clean} forced layer positions match the capture exactly")
            if mode == "serial":
                ids = [int(t) for t in result["prompt_ids"]] + [int(t) for t in result["ids"][:-1]]
        # Stage by stage, one token at a time and with a prompt of twelve tokens in one forward,
        # which already drops a group; there also three positions inside the prompt.
        for prefix in (0, 12):
            sample = [0, 5, 11] if prefix else []
            reference = stage_reference.capture(model, cfg, ids, prefix, sample)
            run = stage_reference.run_host(reference, tool, root, ids, root / f"stages{prefix}", True, prefix, sample=sample)
            if sample:
                prompt = stage_reference.compare(reference, run, prefix, len(ids), judge_share=False, at=sample)
                stage_reference.show("stages inside the prompt", prompt, sample)
                failed += [f"stages inside the prompt: {reason}" for reason in prompt["failed"]]
            # Sharp attention moves a whole head for one changed key row here: the order of the
            # differences is checked below instead of their share.
            report = stage_reference.compare(reference, run, prefix, len(ids), judge_share=False)
            stage_reference.show(f"stages with a prompt of {prefix}", report, prefix)
            failed += [f"stages {prefix}: {reason}" for reason in report["failed"]]
            if report["identical"] < 0.6 * report["layer_positions"]:
                failed.append(f"stages {prefix}: only {report['identical']} of {report['layer_positions']} layer positions identical")
            if len(report["selections"]) > 2:
                failed.append(f"stages {prefix}: {len(report['selections'])} positions select other tokens")
            # The stages that read kept state are checked here, where rounding is rare: the GDN
            # output is hardly ever the first difference, and with every position observed the
            # attention differs only after something before it did in the same layer.
            gated = sum(item["count"] for item in report["first_differences"] if item["stage"] == "gdn_gated")
            if gated > 2:
                failed.append(f"stages {prefix}: the GDN output is the first difference at {gated} layer positions")
            for layer, row in enumerate(report["rows"]):
                if prefix == 0 and row.strip("=")[:1] == "O":
                    failed.append(f"stages: layer {layer} first differs in its attention, at position {len(row) - len(row.lstrip('='))}")
    if failed:
        raise SystemExit("FAIL " + "; ".join(failed))
    print("PASS host decode against Transformers on a five-layer synthetic model")


if __name__ == "__main__":
    main()
