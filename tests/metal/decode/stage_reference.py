"""Find where the host decode first leaves Transformers inside a layer.

Runs the Transformers model on CPU with hooks on the modules of every layer, then the host
decode (host_decode, built by stbl/metal/engine) over the same token IDs with every layer
started from the Transformers stream and the eager forms (DecodeForms). Each layer position is
then identical in every recorded stage, or has a first stage that differs.

The two sum in different orders, so a projection now and then rounds one output to the next
BF16 word. Such a word spreads: through the dense projections after it in the same layer, and
to later positions through what the layer keeps (the GDN state, the key and value rows). A
first difference is therefore expected to be one of

  a projection's output with one or two words one unit away, or
  a later stage of a layer whose kept state an earlier position already changed.

The stages cover every matrix product of a layer that Transformers runs as a module: inside
the two mixes of the gated residual (norm, low-rank down and up, inject) and inside the MoE
(the shared expert's three projections and its gate, the routed sum), so a first difference
names one operation.

The report counts first differences by layer type and stage, and compares routes, selected
tokens and predictions. It fails on
  a projection that is off by more than single words;
  an element-wise stage (a norm, an activation, a mix, a sum, a write-back) that changes more
    than half of its words: from identical inputs only the placement of a rounding differs;
  a stage without kept state that is the first difference nearly everywhere (a wrong operation);
  layer 0, whose mix depends on the token alone, giving two positions of one token different
    words on either side;
  another prediction from the same final stream.
The element-wise stages have no bound in units: where the terms of a sum nearly cancel, one
rounded term moves the result by many units of its own size.

The two stages that read kept state, the GDN output and the attention before its output
projection, differ at most positions of a model of full size once a sequence is a few tokens
long. They are judged by how much they move: at position 0, where nothing was kept, by the
bounds of a rounded word; later by the share of their words that differ. A small model, where
rounding is rare, checks them more tightly (test_reference_compare.py).

  stage_reference.py --ckpt DIR --tool host_decode --work DIR (--npz CAPTURE | --ids FILE)
                     [--positions N] [--prefix M [--prefix-sample K]] [--any-shape] [--report FILE]

--prefix M feeds the first M tokens to Transformers in one forward, as a prompt is, and the
rest one by one; the host decode is forced at all of them. It makes a long context affordable:
the indexer drops its first group past 2,051 tokens. --prefix-sample K also compares K positions
spread over the prompt, as a separate report: there Transformers computes the GDN by chunks and
the attention for all positions at once, so the two stateful stages follow other orders than
one token at a time and are counted, not judged by their share.
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from compare_reference import read_stages, units, value, words

# The stages compared, in the order a layer computes them: name, short mark, Transformers
# module below the layer ("" the layer itself), which of its values the stage is, and where
# the host decode's stage differs from the name: (host stage, part, parts), the part-th of
# `parts` equal slices.
STAGES = [
    ("attn_norm", "n", "attn_hyper_connection.hc_norm", "out"),
    ("attn_down", "d", "attn_hyper_connection.input_mix_weight_down", "out"),
    ("attn_inject", "y", "attn_hyper_connection.block_inject_weight", "out"),
    ("attn_act", "c", "attn_hyper_connection.input_mix_weight_up", "in"),
    ("attn_gate", "u", "attn_hyper_connection.input_mix_weight_up", "out"),
    ("attn_x", "x", "attn_hyper_connection", "out0"),
    ("attn_inj", "i", "attn_hyper_connection", "out2"),
    ("gdn_qkv", "G", "linear_attn.in_proj_qkv", "out"),
    ("gdn_z", "Z", "linear_attn.in_proj_z", "out"),
    ("gdn_a", "a", "linear_attn.in_proj_a", "out"),
    ("gdn_b", "b", "linear_attn.in_proj_b", "out"),
    ("gdn_gated", "g", "linear_attn.out_proj", "in"),
    ("qsa_qraw", "Q", "self_attn.q_proj", "out"),
    ("qsa_kraw", "K", "self_attn.k_proj", "out"),
    ("qsa_v", "V", "self_attn.v_proj", "out"),
    ("qsa_iqk", "I", "self_attn.indexer.index_qk_proj", "out"),
    ("qsa_o", "O", "self_attn.o_proj", "in"),
    ("attn_out", "A", "attention", "out0"),
    ("attn_stream", "s", "mlp_hyper_connection", "out1"),
    ("mlp_norm", "N", "mlp_hyper_connection.hc_norm", "out"),
    ("mlp_down", "D", "mlp_hyper_connection.input_mix_weight_down", "out"),
    ("mlp_inject", "Y", "mlp_hyper_connection.block_inject_weight", "out"),
    ("mlp_act", "C", "mlp_hyper_connection.input_mix_weight_up", "in"),
    ("mlp_gate", "U", "mlp_hyper_connection.input_mix_weight_up", "out"),
    ("mlp_x", "m", "mlp_hyper_connection", "out0"),
    ("mlp_inj", "j", "mlp_hyper_connection", "out2"),
    ("shared_gate_proj", "e", "mlp.shared_expert.gate_proj", "out", ("shared_gate_up", 0, 2)),
    ("shared_up_proj", "f", "mlp.shared_expert.up_proj", "out", ("shared_gate_up", 1, 2)),
    ("shared_mid", "h", "mlp.shared_expert.down_proj", "in"),
    ("shared_down", "H", "mlp.shared_expert", "out"),
    ("shared_gate", "w", "mlp.shared_expert_gate", "out"),
    ("routed", "r", "mlp.experts", "out"),
    ("moe_out", "M", "mlp", "out0"),
    ("stream", "S", "", "out0"),
]
# Outputs of one matrix product, where a first difference must be a rounding of single words.
PROJECTIONS = {"gdn_qkv", "gdn_z", "gdn_a", "gdn_b", "qsa_qraw", "qsa_kraw", "qsa_v", "qsa_iqk", "attn_out",
               "attn_down", "attn_inject", "attn_gate", "mlp_down", "mlp_inject", "mlp_gate",
               "shared_gate_proj", "shared_up_proj", "shared_down", "shared_gate"}
MAX_PROJECTION_WORDS = 4
# Stages computed from what earlier positions left: the recurrent state, the key and value rows.
STATEFUL = {"gdn_gated", "qsa_o"}
# Position 0 has no earlier position: the GDN state is zero and the attention sees its own row.
# A stateful stage that is the first difference there read the same inputs on both sides, so it
# must look like rounding: a few words, a few units (one rounded word passes through the norm,
# the weight and the gate, each of which can move it by up to two units).
FRESH_MAX_WORDS = 16
FRESH_MAX_UNITS = 4.0
# Later on a stateful stage carries what earlier positions changed, so it differs in more words,
# but on the real checkpoint rounding moves a part of the output: at most 28% of the words of one
# layer position and a median of at most 3% per layer type (Phase 4.1.1). A wrong operation (a
# decay, a rotation, a scale) moves nearly every word once a few positions have passed. A small
# model with sharp attention can move every word of a head for one changed key row, so its test
# checks the order of the differences instead (judge_share False).
STATEFUL_MAX_SHARE = 0.5
STATEFUL_MEDIAN_SHARE = 0.1
# Every other stage is element-wise over identical inputs where it is the first difference: two
# placements of a rounding agree on most words. A changed formula (a scale, a weight offset, a
# sign) moves nearly all of them.
LOCAL_MAX_SHARE = 0.5
# Stages that depend on the routes: another expert is not a difference of the arithmetic.
ROUTED = {"routed", "moe_out", "stream"}
# The stages of layer 0 that read nothing but the token's embedding.
TOKEN_ONLY = ["attn_norm", "attn_down", "attn_inject", "attn_act", "attn_gate", "attn_x", "attn_inj"]


def host_stage(run, pos, layer, name):
    """The host decode's words for a stage of STAGES."""
    spec = next(item for item in STAGES if item[0] == name)
    if len(spec) < 5:
        return run[(pos, layer, name)]
    host, part, parts = spec[4]
    words_ = run[(pos, layer, host)]
    size = len(words_) // parts
    return words_[part * size:(part + 1) * size]


def module_at(layer, path):
    if path == "attention":
        return getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
    module = layer
    for part in filter(None, path.split(".")):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def capture(model, config, ids, prefix, sample=()):
    """Every stage of every layer, the routes, the selected tokens and the greedy prediction
    after each forward. The stream has one row a position: it is what the host decode starts
    each layer from. The other stages have rows at the positions compared: `sample` (inside the
    prompt) and from position `prefix` on."""
    import torch
    from transformers import DynamicCache

    stages, routes, selected, predictions = {}, {}, {}, []
    start = [0]
    kept = sorted(set(sample) | set(range(prefix, len(ids))))

    def rows(tensor, count):
        return words(tensor.detach().float().reshape(count, -1).numpy())

    def keep(layer, name, tensor, count):
        if name == "stream":
            stages.setdefault((layer, name), []).append(rows(tensor, count))
            return
        wanted = [pos - start[0] for pos in kept if start[0] <= pos < start[0] + count]
        if wanted:
            stages.setdefault((layer, name), []).append(rows(tensor, count)[wanted])

    hooks = []
    layers = model.model.layers
    for index, layer in enumerate(layers):
        by_module = collections.defaultdict(list)
        for name, _, path, what, *_ in STAGES:
            module = module_at(layer, path)
            if module is not None:
                by_module[module].append((name, what))
        for module, wanted in by_module.items():
            def after(module, args, output, index=index, wanted=wanted):
                for name, what in wanted:
                    if what.startswith("out"):
                        tensor = output[int(what[3:] or 0)] if isinstance(output, tuple) else output
                        keep(index, name, tensor, count[0])

            def before(module, args, index=index, wanted=wanted):
                for name, what in wanted:
                    if what == "in":
                        keep(index, name, args[0], count[0])

            hooks.append(module.register_forward_hook(after))
            hooks.append(module.register_forward_pre_hook(before))
        hooks.append(layer.mlp.gate.register_forward_hook(
            lambda module, args, output, index=index: routes.setdefault(index, []).append(
                output[2].reshape(count[0], -1).numpy().copy())))
        if hasattr(layer, "self_attn"):
            hooks.append(layer.self_attn.indexer.register_forward_hook(
                lambda module, args, output, index=index: selected.setdefault(index, []).append(
                    (start[0], output.reshape(count[0], -1).numpy().copy()))))
    count = [0]
    chunks = ([ids[:prefix]] if prefix else []) + [[token] for token in ids[prefix:]]
    try:
        with torch.inference_mode():
            cache = DynamicCache(config=config)
            for chunk in chunks:
                count[0] = len(chunk)
                result = model(input_ids=torch.tensor([chunk], dtype=torch.long), cache=cache, use_cache=True, logits_to_keep=1)
                predictions.append((start[0] + len(chunk) - 1, result.logits[0, -1].float().numpy().copy()))
                start[0] += len(chunk)
    finally:
        for hook in hooks:
            hook.remove()
    kinds = ["ple" if getattr(layer, "ple", None) is not None else "gdn" if hasattr(layer, "linear_attn") else "qsa" for layer in layers]
    missing = sorted({name for name, *_ in STAGES} - {name for _, name in stages})
    if missing:
        raise RuntimeError(f"no Transformers module gave the stages {missing}")
    return {"stages": {key: np.concatenate(parts) for key, parts in stages.items()},
            "routes": {key: np.concatenate(parts) for key, parts in routes.items()},
            "selected": selected, "predictions": predictions, "kinds": kinds, "first": prefix, "ids": list(ids),
            "row": {pos: row for row, pos in enumerate(kept)}}


def row_of(reference, pos):
    """The row of a compared position in the stages other than the stream."""
    return reference["row"][pos] if "row" in reference else pos - reference["first"]


def run_host(reference, tool, ckpt, ids, work, any_shape, first, threads=0, sample=()):
    layers = len(reference["kinds"])
    work.mkdir(parents=True, exist_ok=True)
    (work / "ids.txt").write_text("\n".join(map(str, ids)) + "\n")
    np.stack([reference["stages"][(layer, "stream")] for layer in range(layers)], axis=1).tofile(work / "force.bin")
    names = sorted({item[4][0] if len(item) > 4 else item[0] for item in STAGES}) + ["routes", "qsa_tokens", "logits"]
    command = [str(tool), "--ckpt", str(ckpt), "--ids", str(work / "ids.txt"), "--out", str(work / "forced.bin"), "--eager",
               "--force", str(work / "force.bin"), "--force-from", "0", "--from", str(first), "--threads", str(threads),
               "--stages", ",".join(names)] + (["--any-shape"] if any_shape else []) + \
              (["--at", ",".join(map(str, sample))] if sample else [])
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)} failed: {done.stderr.strip()}")
    return read_stages(work / "forced.bin")


def compare(reference, run, first, positions, judge_share=True, at=None):
    """The first differing stage of every layer position from `first` on (or at the positions
    `at` lists), and the decisions. judge_share False leaves out the bounds on the share of a
    stateful stage's words."""
    kinds = reference["kinds"]
    compared = list(at) if at is not None else list(range(first, positions))
    wanted = set(compared)
    marks = {name: mark for name, mark, *_ in STAGES}
    found = collections.defaultdict(list)
    rows = [[] for _ in kinds]
    route_changes, failures = 0, []
    for layer, kind in enumerate(kinds):
        for pos in compared:
            same_routes = set(reference["routes"][layer][pos].tolist()) == set(run[(pos, layer, "routes")].tolist())
            route_changes += not same_routes
            mark = "="
            for name, *_ in STAGES:
                if (layer, name) not in reference["stages"]:
                    continue
                row = pos if name == "stream" else row_of(reference, pos)
                want, host = reference["stages"][(layer, name)][row], host_stage(run, pos, layer, name)
                if np.array_equal(want, host):
                    continue
                if name in ROUTED and not same_routes:
                    mark = "R"  # another expert: not a difference of the arithmetic
                    break
                rms = float(np.sqrt(np.mean(value(want).astype(np.float64) ** 2)))
                distance = units(host, want, rms / 64)
                differing, largest = int((distance > 0).sum()), float(distance.max())
                found[(kind, name)].append((differing, largest, len(want)))
                where = f"layer {layer} position {pos}: {name} differs in {differing} words, up to {largest:.1f} units"
                if name in PROJECTIONS and (differing > MAX_PROJECTION_WORDS or largest > 1.0):
                    failures.append(where)
                elif name in STATEFUL and pos == 0 and (differing > FRESH_MAX_WORDS or largest > FRESH_MAX_UNITS):
                    failures.append(where + " with no earlier position")
                elif name in STATEFUL and judge_share and differing > STATEFUL_MAX_SHARE * len(want):
                    failures.append(where)
                elif name not in PROJECTIONS and name not in STATEFUL and differing > LOCAL_MAX_SHARE * len(want):
                    failures.append(where + " from identical inputs")
                mark = marks[name]
                break
            rows[layer].append(mark)
    table = [{"type": kind, "stage": name, "count": len(items), "median_words": int(np.median([x[0] for x in items])),
              "max_words": max(x[0] for x in items), "of": items[0][2], "max_units": max(x[1] for x in items)}
             for (kind, name), items in sorted(found.items())]
    total = len(kinds) * len(compared)
    identical = sum(row.count("=") for row in rows)
    # A stage without kept state that differs nearly wherever its layer type runs is a wrong
    # operation, not rounding.
    per_kind = collections.Counter(kinds)
    for item in table:
        if item["stage"] not in STATEFUL and item["count"] > 0.9 * per_kind[item["type"]] * len(compared):
            failures.append(f"{item['type']} {item['stage']} is the first difference at {item['count']} layer positions")
    # A stateful stage may be the first difference anywhere, but over all those layer positions
    # it must move a small part of its words.
    for (kind, name), items in sorted(found.items()):
        share = float(np.median([x[0] / x[2] for x in items]))
        if name in STATEFUL and judge_share and share > STATEFUL_MEDIAN_SHARE:
            failures.append(f"{kind} {name}: where it is the first difference, a median {share:.3f} of its words differ")
    # Layer 0 reads the token's embedding alone, so a token gives its mix the same words at
    # every position, on each side. Then where the two differ, they differ alike at each
    # position of that token: a difference that comes and goes with the position is not rounding.
    # Only positions Transformers took one at a time count: inside a prompt its products run
    # over all rows at once.
    token_groups = 0
    if kinds[0] != "ple":
        by_token = collections.defaultdict(list)
        for pos in compared:
            if pos >= first:
                by_token[reference["ids"][pos]].append(pos)
        for token, where in sorted(by_token.items()):
            if len(where) < 2:
                continue
            token_groups += 1
            for name in TOKEN_ONLY:
                want = [reference["stages"][(0, name)][row_of(reference, pos)] for pos in where]
                host = [host_stage(run, pos, 0, name) for pos in where]
                for side, rows_ in (("Transformers", want), ("the host decode", host)):
                    if any(not np.array_equal(rows_[0], other) for other in rows_[1:]):
                        failures.append(f"layer 0 {name}: {side} gives token {token} different words at positions {where}")
    selections = []
    for layer, parts in reference["selected"].items():
        for start, block in parts:
            for offset, row in enumerate(block):
                pos = start + offset
                if pos not in wanted:
                    continue
                want, host = np.sort(row[row >= 0]), run[(pos, layer, "qsa_tokens")]
                if not np.array_equal(want, host):
                    selections.append({"layer": layer, "position": pos, "transformers_only": sorted(set(want.tolist()) - set(host.tolist())),
                                       "host_only": sorted(set(host.tolist()) - set(want.tolist()))})
    predictions = []
    layers = len(kinds)
    for pos, logits in reference["predictions"]:
        if pos not in wanted:
            continue
        host = value(run[(pos, layers, "logits")])
        predictions.append({"position": pos, "transformers": int(logits.argmax()), "host": int(host.argmax()),
                            "exact": float((words(logits) == run[(pos, layers, "logits")]).mean())})
        if predictions[-1]["transformers"] != predictions[-1]["host"]:
            failures.append(f"position {pos}: another prediction on the same final stream")
    return {"layer_positions": total, "identical": identical, "route_set_changes": route_changes, "first_differences": table,
            "rows": ["".join(row) for row in rows], "kinds": kinds, "selections": selections, "predictions": predictions,
            "token_groups": token_groups, "failed": failures}


def show(label, report, first):
    """`first` labels the rows: the first position, or a list of the positions compared."""
    print(f"{label}: {report['identical']} of {report['layer_positions']} layer positions identical in every stage, "
          f"{report['route_set_changes']} with another route set, {len(report['selections'])} with other selected tokens")
    print("  first difference by layer type and stage: layer positions | words differing (median, largest) of | largest distance in units")
    for item in report["first_differences"]:
        print(f"  {item['type']} {item['stage']:11s} | {item['count']:5d} | {item['median_words']:5d} {item['max_words']:5d} of {item['of']:5d} | {item['max_units']:7.1f}")
    if len(report["rows"][0]) <= 80:
        legend = " ".join(f"{mark} {name}" for name, mark, *_ in STAGES)
        where = f"positions {first} on" if isinstance(first, int) else f"positions {first}"
        print(f"  by layer, {where} (= identical, R another route set; first differing stage: {legend}):")
        for layer, row in enumerate(report["rows"]):
            print(f"  {layer:2d} {report['kinds'][layer]} {row}")
    print(f"  layer 0: {report['token_groups']} tokens seen at more than one position")
    for item in report["selections"]:
        print("  selection", json.dumps(item))
    for item in report["predictions"]:
        print(f"  prediction at {item['position']}: Transformers {item['transformers']} host {item['host']} logits exact {item['exact']:.4f}")
    for reason in report["failed"][:20]:
        print("  FAILED", reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--tool", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--npz", type=Path, help="a capture of ref/run_ref_qwen4_moe_cpu.py: its prompt and greedy IDs")
    source.add_argument("--ids", type=Path)
    parser.add_argument("--positions", type=int, default=0, help="the first N token IDs; all by default")
    parser.add_argument("--prefix", type=int, default=0)
    parser.add_argument("--prefix-sample", type=int, default=0, help="also compare this many positions spread over the prompt")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ref"))
    from run_ref_qwen4_moe_cpu import build, checkpoint_reader
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    if args.npz:
        data = np.load(args.npz)
        ids = [int(t) for t in data["prompt_ids"]] + [int(t) for t in data["ids"][:-1]]
    else:
        ids = [int(t) for t in args.ids.read_text().split()]
    ids = ids[:args.positions] if args.positions else ids
    if not 0 <= args.prefix < len(ids):
        parser.error("the prefix must leave at least one position")
    if not 0 <= args.prefix_sample <= args.prefix:
        parser.error("--prefix-sample takes at most as many positions as the prefix has")
    sample = sorted({int(round(x)) for x in np.linspace(0, args.prefix - 1, args.prefix_sample)}) if args.prefix_sample else []
    config = Qwen4MoeConfig.from_pretrained(str(args.ckpt), local_files_only=True).text_config
    with checkpoint_reader(args.ckpt) as tensor:
        reference = capture(build(config, tensor), config, ids, args.prefix, sample)
    run = run_host(reference, args.tool, args.ckpt, ids, args.work, False, args.prefix, args.threads, sample)
    report = compare(reference, run, args.prefix, len(ids))
    show(f"positions {args.prefix} to {len(ids) - 1}", report, args.prefix)
    failed = list(report["failed"])
    if sample:
        report["prompt"] = compare(reference, run, args.prefix, len(ids), judge_share=False, at=sample)
        show(f"{len(sample)} positions inside the prompt", report["prompt"], sample)
        failed += [f"inside the prompt: {reason}" for reason in report["prompt"]["failed"]]
    if args.report:
        args.report.write_text(json.dumps(dict(report, positions=len(ids), prefix=args.prefix), indent=1) + "\n")
    print("PASS" if not failed else "FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
