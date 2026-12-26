"""Compare the host draft head with Transformers' MtpModel on a small synthetic model.

Needs torch and a Transformers release with qwen4_moe and MtpModel. The capture and the
comparison can run apart, for a machine that has the tool but not torch:

    test_draft_reference.py TOOL                    capture into a temporary directory, then compare
    test_draft_reference.py --capture DIR           write the checkpoint and reference.json
    test_draft_reference.py TOOL --reference DIR    compare with an earlier capture

MtpModel holds one draft layer and drafts one token with it. The later drafts here repeat that
layer as vLLM and the CUDA engine do: its streams before the draft mixer and the embedding of
its own pick go back in, one position on.

Two things differ from Transformers' own generation and are set on purpose.

Positions. Transformers runs the row made from the main streams of position p at position
p + 1. The host follows the CUDA engine and runs it at p. Rotary attention only sees
differences, so while every row is attended the two give the same result up to rounding, and
the drafts below are compared at the host's positions. Past the indexer's dense range the
grouping differs as well: Transformers at a prompt of n tokens keeps what the host keeps at
n + 1. The second part of the check holds that relation, so a change on either side shows.

Prompt length. With a budget of 8 and groups of 4 the indexer attends to every row up to 11
visible positions. Seven drafts after a prompt of at most 4 tokens stay inside that range.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

KEYS = ("hidden_size vocab_size num_hidden_layers num_experts num_experts_per_tok moe_intermediate_size "
        "shared_expert_intermediate_size hc_count hc_lowrank linear_num_key_heads linear_num_value_heads "
        "linear_key_head_dim linear_value_head_dim linear_conv_kernel_dim num_attention_heads num_key_value_heads "
        "head_dim indexer_n_heads indexer_head_dim indexer_budget indexer_compress_ratio indexer_kv_heads "
        "output_gate_type ple_conv_kernel_size ple_embed_dim ngram_size heads_per_ngram split_ngram_parts "
        "eos_token_id rms_norm_eps ple_layer_ids layer_types").split()
# MtpModel's names for the tensors a checkpoint stores under mtp.
RENAMES = (("layers.0.enorm.", "mtp.pre_fc_norm_embedding."), ("layers.0.hnorm.", "mtp.pre_fc_norm_hidden."),
           ("layers.0.e_proj.", "mtp.fc_embedding."), ("layers.0.h_proj.", "mtp.fc_hidden."),
           ("layers.0.hyper_connection_mixer.", "mtp.hyper_connection_mixer."), ("layers.0.mtp_block.", "mtp.layers.0."))
DRAFTS = 7
# A top-two gap below four BF16 steps at these logits can turn on the rounding of one sum.
CLEAR = 0.0625
# One prompt a length from the dense range into the first dropped groups.
LONG = [5, 9, 17, 33, 41, 88, 120, 7, 19, 23, 57, 101, 66, 12, 91]
SELECTION = range(9, 15)


def capture(root):
    import torch
    from safetensors.torch import save_file
    from transformers.cache_utils import MtpCache
    from transformers.modeling_layers import MtpModel
    from transformers.models.qwen4_moe import modeling_qwen4_moe as model_api
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    layer_types = ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"]
    torch.manual_seed(31)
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
        ngram_vocab_size_base=32, split_ngram_parts=2, eos_token_id=3, pad_token_id=0, num_mtp_layers=1,
    )
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    model = model_api.Qwen4MoeForCausalLM(cfg).eval()
    mtp = MtpModel(model, 1).eval()
    mtp.config._attn_implementation = mtp.config._experts_implementation = "eager"
    # Default initialization leaves most norm weights and gates at values that hide mistakes.
    with torch.no_grad():
        for owner in (model, mtp):
            for name, value in owner.named_parameters():
                if owner is mtp and name.startswith(("embed_tokens", "shared_head")):
                    continue  # shared with the main model, already changed
                if value.ndim == 1:
                    value.add_(torch.randn_like(value) * 0.2)
                elif "embed" not in name:
                    value.mul_(4.0)
    model.bfloat16()
    mtp.bfloat16()
    model.model.rotary_emb = model_api.Qwen4MoeTextRotaryEmbedding(cfg)
    mtp.tie_with_main_model(model)

    state = {}
    for name, value in model.state_dict().items():
        key = name.replace("model.", "model.language_model.", 1)
        if key.endswith("ngram_embedding.weight"):
            for i, part in enumerate(value.chunk(2)):
                state[key.removesuffix("weight") + f"shard_{i}.weight"] = part
        else:
            state[key] = value
    for name, value in mtp.state_dict().items():
        if name.startswith(("embed_tokens", "shared_head")):
            continue
        new = next((new + name[len(old):] for old, new in RENAMES if name.startswith(old)), None)
        if new is None:
            raise SystemExit(f"MtpModel has a tensor this test does not place: {name}")
        state[new] = value
    text = {key: getattr(cfg, key) for key in KEYS}
    unset = [key for key, value in text.items() if value is None]
    if unset:
        raise SystemExit(f"the configuration leaves {unset} unset")
    # The configuration renames full_attention in memory. A checkpoint's config.json keeps it.
    text["layer_types"] = layer_types
    text["mtp_num_hidden_layers"] = 1
    text["rope_parameters"] = {"rope_theta": cfg.rope_parameters["rope_theta"],
                               "partial_rotary_factor": cfg.rope_parameters["partial_rotary_factor"]}
    root.mkdir(parents=True, exist_ok=True)
    save_file({k: v.clone().contiguous() for k, v in state.items()}, root / "tiny.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "tiny.safetensors" for k in state}}))
    (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": text}))

    streams, block, picked = [], [], []
    layer = mtp.layers[0]
    # The draft layer reads the main streams before the final mixer and feeds back its own.
    model.model.hyper_connection_mixer.register_forward_pre_hook(lambda module, args: streams.append(args[0]))
    layer.mtp_block.register_forward_hook(lambda module, args, output: block.append(output))
    layer.mtp_block.self_attn.indexer.register_forward_hook(lambda module, args, output: picked.append(output))
    per_stream = layer.hnorm
    # The CUDA recipe's default for this model: one variance over the four streams.
    whole = type(per_stream)(cfg.hc_count * cfg.hidden_size, group_size=cfg.hc_count * cfg.hidden_size, eps=cfg.rms_norm_eps)
    whole.load_state_dict(per_stream.state_dict())
    whole.bfloat16()

    def positions(first, count):
        return (torch.arange(count) + first).view(1, 1, -1).expand(4, 1, -1)

    def main_token(prompt):
        """The main model's pick after the prompt and its top-two gap."""
        streams.clear()
        with torch.no_grad():
            top = torch.topk(model(input_ids=torch.tensor([prompt])).logits[0, -1].float(), 2)
        return int(top.indices[0]), float(top.values[0] - top.values[1])

    gen = torch.Generator().manual_seed(131)
    cases = []
    for length in (2, 3, 4):
        for _ in range(6):
            prompt = [int(t) for t in torch.randint(4, cfg.vocab_size, (length,), generator=gen)]
            token, gap = main_token(prompt)
            case = dict(prompt=prompt, token=token, gap=gap)
            for label, norm in (("stream", per_stream), ("whole", whole)):
                layer.hnorm = norm
                cache = MtpCache(config=model.config.get_mtp_config())
                block.clear()
                ids, margins = [], []
                with torch.no_grad():
                    hidden = mtp.forward_layer(0, streams[-1], positions(0, length), cache,
                                               input_ids=torch.tensor([prompt[1:] + [case["token"]]]))
                    for k in range(DRAFTS):
                        top = torch.topk(mtp._project_to_logits(hidden[:, -1:, :])[0, 0].float(), 2)
                        ids.append(int(top.indices[0]))
                        margins.append(float(top.values[0] - top.values[1]))
                        if k + 1 < DRAFTS:
                            hidden = mtp.forward_layer(0, block[-1][:, -1:, :], positions(length + k, 1), cache,
                                                       input_ids=torch.tensor([[ids[-1]]]))
                case[label] = dict(ids=ids, margins=margins)
            cases.append(case)
    # How many entries the indexer keeps for the last row, at the positions Transformers itself uses.
    layer.hnorm = per_stream
    kept = {}
    for length in SELECTION:
        prompt = LONG[:length]
        token, _ = main_token(prompt)
        picked.clear()
        with torch.no_grad():
            mtp.forward_layer(0, streams[-1], positions(1, length), MtpCache(config=model.config.get_mtp_config()),
                              input_ids=torch.tensor([prompt[1:] + [token]]))
        last = picked[-1].reshape(-1, picked[-1].shape[-1])[-1]
        kept[str(length)] = int((last >= 0).sum())
    (root / "reference.json").write_text(json.dumps(dict(cases=cases, kept=kept)))
    print(f"captured {len(cases)} prompts of {DRAFTS} drafts in two norm layouts and {len(kept)} selections")


def run_host(tool, root, work, prompt, stream_norm=False):
    """One draft round after the prompt: the main token, (id, margin) per draft and the positions the anchor attends to."""
    name = "-".join(map(str, prompt)) + ("s" if stream_norm else "w")
    ids = work / f"{name}.ids"
    ids.write_text("\n".join(map(str, prompt)) + "\n")
    command = [str(tool), "--ckpt", str(root), "--ids", str(ids), "--out", str(work / f"{name}.stages"),
               "--any-shape", "--eager", "--threads", "1", "--draft", "1"] + (["--stream-norm"] if stream_norm else [])
    log = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    line = next(s for s in log.splitlines() if s.startswith("round 0 "))
    anchor = next(s for s in log.splitlines() if s.startswith("anchor "))
    drafts = [(int(a), float(b)) for a, b in re.findall(r"draft (\d+) margin (\S+)", line)]
    if len(drafts) != DRAFTS:
        raise SystemExit(f"expected {DRAFTS} drafts: {line}")
    return int(re.search(r"token (\d+)", line).group(1)), drafts, [int(t) for t in anchor.split("attends")[1].split()]


def check(tool, root):
    reference = json.loads((root / "reference.json").read_text())
    failed = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        same = ties = exact = 0
        for case in reference["cases"]:
            prompt = case["prompt"]
            for label in ("stream", "whole"):
                token, drafts, attended = run_host(tool, root, work, prompt, label == "stream")
                want = case[label]
                if token != case["token"]:
                    # The drafts then start from another token. test_reference_compare.py judges the main model.
                    if case["gap"] < CLEAR:
                        ties += 1
                    else:
                        failed.append(f"prompt {prompt}: the main model gives {token}, Transformers {case['token']} by {case['gap']:.4f}")
                    continue
                if attended != list(range(len(prompt))):
                    failed.append(f"prompt {prompt}: the anchor attends to {attended} inside the dense range")
                # A draft that differs puts every later one on another input, so stop there.
                for k, (got, margin) in enumerate(drafts):
                    if got == want["ids"][k]:
                        same += 1
                        exact += margin == want["margins"][k]
                        continue
                    if min(margin, want["margins"][k]) < CLEAR:
                        ties += 1
                    else:
                        failed.append(f"prompt {prompt}, {label} norm, draft {k}: {got} by {margin:.4f}, "
                                      f"Transformers {want['ids'][k]} by {want['margins'][k]:.4f}")
                    break
        total = 2 * DRAFTS * len(reference["cases"])
        print(f"drafts: {same} of {total} equal to Transformers, {exact} with the same top-two gap, {ties} rounds left at a near tie")
        if same < 0.75 * total:
            failed.append(f"only {same} of {total} drafts were compared and equal")
        # The offset of one position, where it changes what is attended. See the module text.
        host = {n: len(run_host(tool, root, work, LONG[:n])[2]) for n in range(SELECTION[0], SELECTION[-1] + 2)}
        for length in SELECTION:
            kept = reference["kept"][str(length)]
            print(f"prompt of {length:2d}: the host attends to {host[length]:2d} positions, Transformers keeps {kept:2d}, "
                  f"the host at {length + 1} attends to {host[length + 1]:2d}")
            if kept != host[length + 1]:
                failed.append(f"prompt of {length}: Transformers keeps {kept}, the host one token later {host[length + 1]}")
    if failed:
        raise SystemExit("\n".join(["test_draft_reference failed:"] + failed))
    print("PASS draft head against Transformers MtpModel in both norm layouts, and the position offset of its selection")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", nargs="?")
    parser.add_argument("--capture")
    parser.add_argument("--reference")
    args = parser.parse_args()
    if args.capture:
        if args.tool or args.reference:
            parser.error("--capture takes a directory and nothing else")
        return capture(Path(args.capture).resolve())
    if not args.tool:
        parser.error("give the host_decode tool, or --capture DIR")
    tool = Path(args.tool).resolve()
    if args.reference:
        return check(tool, Path(args.reference).resolve())
    with tempfile.TemporaryDirectory() as temp:
        capture(Path(temp))
        check(tool, Path(temp))


if __name__ == "__main__":
    main()
