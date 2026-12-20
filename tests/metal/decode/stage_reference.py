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

The report counts first differences by layer type and stage, and compares routes, selected
tokens and predictions. It fails on a projection that is off by more than single words, on a
stage without kept state that is the first difference nearly everywhere (a wrong operation),
and on another prediction from the same final stream. The two stages that read kept state, the
GDN output and the attention before its output projection, differ at most positions of a
model of full size once a sequence is a few tokens long. They are judged by how much they
move: at position 0, where nothing was kept, by the bounds of a rounded word; later by the
share of their words that differ. A small model, where rounding is rare, checks them more
tightly (test_reference_compare.py).

  stage_reference.py --ckpt DIR --tool host_decode --work DIR (--npz CAPTURE | --ids FILE)
                     [--positions N] [--prefix M] [--any-shape] [--report FILE]

--prefix M feeds the first M tokens to Transformers in one forward, as a prompt is, and the
rest one by one; the host decode is forced at all of them. It makes a long context affordable:
the indexer drops its first group past 2,051 tokens.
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
# module below the layer ("" the layer itself) and which of its values the stage is.
STAGES = [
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
    ("mlp_x", "m", "mlp_hyper_connection", "out0"),
    ("mlp_inj", "j", "mlp_hyper_connection", "out2"),
    ("moe_out", "M", "mlp", "out0"),
    ("stream", "S", "", "out0"),
]
# Outputs of one matrix product, where a first difference must be a rounding of single words.
PROJECTIONS = {"gdn_qkv", "gdn_z", "gdn_a", "gdn_b", "qsa_qraw", "qsa_kraw", "qsa_v", "qsa_iqk"}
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


def module_at(layer, path):
    if path == "attention":
        return getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
    module = layer
    for part in filter(None, path.split(".")):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def capture(model, config, ids, prefix):
    """Every stage of every layer, the routes, the selected tokens and the greedy prediction
    after each forward. The stream has one row a position: it is what the host decode starts
    each layer from. The other stages have rows from position `prefix` on, the ones compared."""
    import torch
    from transformers import DynamicCache

    stages, routes, selected, predictions = {}, {}, {}, []
    start = [0]

    def rows(tensor, count):
        return words(tensor.detach().float().reshape(count, -1).numpy())

    def keep(layer, name, tensor, count):
        skipped = 0 if name == "stream" else max(0, prefix - start[0])
        if skipped < count:
            stages.setdefault((layer, name), []).append(rows(tensor, count)[skipped:])

    hooks = []
    layers = model.model.layers
    for index, layer in enumerate(layers):
        by_module = collections.defaultdict(list)
        for name, _, path, what in STAGES:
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
    return {"stages": {key: np.concatenate(parts) for key, parts in stages.items()},
            "routes": {key: np.concatenate(parts) for key, parts in routes.items()},
            "selected": selected, "predictions": predictions, "kinds": kinds, "first": prefix}


def run_host(reference, tool, ckpt, ids, work, any_shape, first, threads=0):
    layers = len(reference["kinds"])
    work.mkdir(parents=True, exist_ok=True)
    (work / "ids.txt").write_text("\n".join(map(str, ids)) + "\n")
    np.stack([reference["stages"][(layer, "stream")] for layer in range(layers)], axis=1).tofile(work / "force.bin")
    names = [name for name, _, _, _ in STAGES] + ["routes", "qsa_tokens", "logits"]
    command = [str(tool), "--ckpt", str(ckpt), "--ids", str(work / "ids.txt"), "--out", str(work / "forced.bin"), "--eager",
               "--force", str(work / "force.bin"), "--force-from", "0", "--from", str(first), "--threads", str(threads),
               "--stages", ",".join(names)] + (["--any-shape"] if any_shape else [])
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)} failed: {done.stderr.strip()}")
    return read_stages(work / "forced.bin")


def compare(reference, run, first, positions, judge_share=True):
    """The first differing stage of every layer position from `first` on, and the decisions.
    judge_share False leaves out the bounds on the share of a stateful stage's words."""
    kinds = reference["kinds"]
    marks = {name: mark for name, mark, _, _ in STAGES}
    found = collections.defaultdict(list)
    rows = [[] for _ in kinds]
    route_changes, failures = 0, []
    for layer, kind in enumerate(kinds):
        for pos in range(first, positions):
            same_routes = set(reference["routes"][layer][pos].tolist()) == set(run[(pos, layer, "routes")].tolist())
            route_changes += not same_routes
            mark = "="
            for name, _, _, _ in STAGES:
                if (layer, name) not in reference["stages"]:
                    continue
                row = pos if name == "stream" else pos - reference["first"]
                want, host = reference["stages"][(layer, name)][row], run[(pos, layer, name)]
                if np.array_equal(want, host):
                    continue
                if name in ("moe_out", "stream") and not same_routes:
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
                mark = marks[name]
                break
            rows[layer].append(mark)
    table = [{"type": kind, "stage": name, "count": len(items), "median_words": int(np.median([x[0] for x in items])),
              "max_words": max(x[0] for x in items), "of": items[0][2], "max_units": max(x[1] for x in items)}
             for (kind, name), items in sorted(found.items())]
    total = len(kinds) * (positions - first)
    identical = sum(row.count("=") for row in rows)
    # A stage without kept state that differs nearly wherever its layer type runs is a wrong
    # operation, not rounding.
    per_kind = collections.Counter(kinds)
    for item in table:
        if item["stage"] not in STATEFUL and item["count"] > 0.9 * per_kind[item["type"]] * (positions - first):
            failures.append(f"{item['type']} {item['stage']} is the first difference at {item['count']} layer positions")
    # A stateful stage may be the first difference anywhere, but over all those layer positions
    # it must move a small part of its words.
    for (kind, name), items in sorted(found.items()):
        share = float(np.median([x[0] / x[2] for x in items]))
        if name in STATEFUL and judge_share and share > STATEFUL_MEDIAN_SHARE:
            failures.append(f"{kind} {name}: where it is the first difference, a median {share:.3f} of its words differ")
    selections = []
    for layer, parts in reference["selected"].items():
        for start, block in parts:
            for offset, row in enumerate(block):
                pos = start + offset
                if pos < first:
                    continue
                want, host = np.sort(row[row >= 0]), run[(pos, layer, "qsa_tokens")]
                if not np.array_equal(want, host):
                    selections.append({"layer": layer, "position": pos, "transformers_only": sorted(set(want.tolist()) - set(host.tolist())),
                                       "host_only": sorted(set(host.tolist()) - set(want.tolist()))})
    predictions = []
    layers = len(kinds)
    for pos, logits in reference["predictions"]:
        if pos < first:
            continue
        host = value(run[(pos, layers, "logits")])
        predictions.append({"position": pos, "transformers": int(logits.argmax()), "host": int(host.argmax()),
                            "exact": float((words(logits) == run[(pos, layers, "logits")]).mean())})
        if predictions[-1]["transformers"] != predictions[-1]["host"]:
            failures.append(f"position {pos}: another prediction on the same final stream")
    return {"layer_positions": total, "identical": identical, "route_set_changes": route_changes, "first_differences": table,
            "rows": ["".join(row) for row in rows], "kinds": kinds, "selections": selections, "predictions": predictions,
            "failed": failures}


def show(label, report, first):
    print(f"{label}: {report['identical']} of {report['layer_positions']} layer positions identical in every stage, "
          f"{report['route_set_changes']} with another route set, {len(report['selections'])} with other selected tokens")
    print("  first difference by layer type and stage: layer positions | words differing (median, largest) of | largest distance in units")
    for item in report["first_differences"]:
        print(f"  {item['type']} {item['stage']:11s} | {item['count']:5d} | {item['median_words']:5d} {item['max_words']:5d} of {item['of']:5d} | {item['max_units']:7.1f}")
    if len(report["rows"][0]) <= 80:
        legend = " ".join(f"{mark} {name}" for name, mark, _, _ in STAGES)
        print(f"  by layer, positions {first} on (= identical, R another route set; first differing stage: {legend}):")
        for layer, row in enumerate(report["rows"]):
            print(f"  {layer:2d} {report['kinds'][layer]} {row}")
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
    config = Qwen4MoeConfig.from_pretrained(str(args.ckpt), local_files_only=True).text_config
    with checkpoint_reader(args.ckpt) as tensor:
        reference = capture(build(config, tensor), config, ids, args.prefix)
    run = run_host(reference, args.tool, args.ckpt, ids, args.work, False, args.prefix, args.threads)
    report = compare(reference, run, args.prefix, len(ids))
    show(f"positions {args.prefix} to {len(ids) - 1}", report, args.prefix)
    if args.report:
        args.report.write_text(json.dumps(dict(report, positions=len(ids), prefix=args.prefix), indent=1) + "\n")
    print("PASS" if not report["failed"] else "FAILED")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
