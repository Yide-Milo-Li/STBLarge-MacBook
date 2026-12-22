"""Compare the ordered host decode with a Transformers CPU capture of the same token IDs.

The capture comes from ref/run_ref_qwen4_moe_cpu.py, which runs Transformers' eager experts
and eager attention. The host decode (host_decode, built by stbl/metal/engine) runs over the
capture's inputs:

  free    eager forms; every layer reads what the layer before it computed, so differences
          accumulate
  forced  eager forms; every layer reads the capture's stream, so each layer is measured on
          its own
  engine  as forced, with the forms the engine decodes with (one rounding of the experts'
          sum, block-wise attention): how far those two operations move a layer

The implementations sum in different orders, so words differ by rounding. A decision that
changes (a route, a selected token, a prediction) must be one the measured score differences
can move: see `explained`. The forced run decides; the other two are reported.

A capture that starts after position 0 (the runner's boundary mode) is reported and not judged:
the host decode reaches its first position on its own, so the states and caches it attends to
are not the capture's. stage_reference.py forces a long context from its first position.

The free run also reports where it departs: the first layer position whose stream is no longer
identical, the first where fewer than MIN_WITHIN_ONE of its words are within one unit, and the
first changed decision. --trace narrows each prediction the free run changed down to where it
is made: the latest position P and the highest layer L such that, with every layer's stream
taken from the capture before P and the inputs of layers 1 to L taken from it from P on, the
host decode still predicts its own token. The change then needs nothing but layers L and above
computing on their own outputs from position P on. Each probe is a host decode up to the
prediction. On the M5 Pro the whole comparison with one trace of 11 probes took four minutes.
"""
import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

# BF16 arithmetic amplifies one changed word: a dense projection of a vector with a single word
# one unit off moves every output a little, and a few of them across a rounding boundary. A
# layer therefore either matches the capture in every word or in most of them, with the rest
# one unit away. Where the two made the same decisions inside a layer, at least this share of
# its words must be within one unit; a wrong operation leaves far fewer.
MIN_WITHIN_ONE = 0.85
# and at every such position at least this share.
MIN_WITHIN_ONE_ANYWHERE = 0.5
# A decision may change when the capture's gap between the two competing scores is at most
# this many times the largest difference measured anywhere else in that score vector,
GAP_FACTOR = 2.0
# and at most this many BF16 units of the larger of the two. The first bound follows the host's
# own error; the second keeps a layer that is wrong everywhere from explaining its own changes.
MAX_GAP_UNITS = 8.0
# Every layer must make the capture's decisions (routes and selected tokens) at this share of the
# positions at least, or its words are judged at too few of them.
MIN_CLEAN_SHARE = 0.5
# A changed selection passes when the host's own scores of the groups it swapped are within this
# share of its largest score: the capture records no group scores.
SELECTION_GAP_SHARE = 1e-3


def words(values):
    """BF16 words of a float32 array that holds BF16 values."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    if (bits & 0xFFFF).any():
        raise ValueError("the capture holds values that are not BF16")
    return (bits >> 16).astype(np.uint16)


def value(w):
    return (np.ascontiguousarray(w).astype(np.uint32) << 16).view(np.float32)


def units(a, b, floor):
    """The distance of two BF16 vectors in units of the last place of the larger value of each
    pair. Values below `floor` count as `floor`, so words near zero do not dominate."""
    va, vb = value(a).astype(np.float64), value(b).astype(np.float64)
    size = np.maximum(np.maximum(np.abs(va), np.abs(vb)), floor)
    return np.abs(va - vb) / 2.0 ** (np.floor(np.log2(size)) - 7)


def read_stages(path):
    data = Path(path).read_bytes()
    if data[:8] != b"STBLSTG1":
        raise ValueError(f"{path} is not a stage file")
    out, at = {}, 8
    while at < len(data):
        pos, layer, kind, count, name_len = struct.unpack_from("<qiIQI", data, at)
        at += 28
        name = data[at:at + name_len].decode()
        at += name_len + (8 - (4 + name_len) % 8) % 8
        dtype, width = (("<u2", 2), ("<f4", 4), ("<i4", 4))[kind]
        out[(pos, layer, name)] = np.frombuffer(data, dtype, count, at)
        at += count * width + (8 - count * width % 8) % 8
    return out


def explained(reference, host, a, b):
    """Whether the host may prefer entry b where the capture prefers a.

    The capture's gap between the two must not exceed GAP_FACTOR times the largest difference
    between the two score vectors over their other entries. The two entries themselves do not
    count: their difference is what the reversal consists of, and a reversal that needs a
    larger change than was measured anywhere else in the vector is not rounding. The gap must
    also be at most MAX_GAP_UNITS units of the larger of the two scores.
    """
    gap = float(reference[a] - reference[b])
    difference = np.abs(host - reference)
    difference[[a, b]] = 0
    noise = float(difference.max())
    size = max(abs(float(reference[a])), abs(float(reference[b])))
    gap_units = float(abs(gap) / 2.0 ** (np.floor(np.log2(size)) - 7)) if size > 0 else 0.0
    return abs(gap) <= GAP_FACTOR * noise and gap_units <= MAX_GAP_UNITS, gap, noise, gap_units


def reversals(reference, host):
    """The pairs (a, b) of experts the capture ranks a above b and the host b above a. An expert
    outside one side's routes ranks below all of them there; two such experts are not ordered."""
    below = len(reference)
    rank_ref = {int(e): r for r, e in enumerate(reference)}
    rank_host = {int(e): r for r, e in enumerate(host)}
    both = sorted(set(rank_ref) | set(rank_host))
    return [(a, b) for a in both for b in both
            if rank_ref.get(a, below) < rank_ref.get(b, below) and rank_host.get(b, below) < rank_host.get(a, below)]


def compare_run(ref, run, qsa_layers):
    positions = ref["positions"]
    streams = words(ref["streams"])
    router = ref["router_logits"]
    layers = streams.shape[1]
    report = {"layers": [], "changes": [], "unexplained": 0}
    for layer in range(layers):
        clean, changed = [], []
        route_sets = route_orders = selections = 0
        for i, pos in enumerate(positions):
            pos = int(pos)
            same_inside = True
            ref_logits = router[i, layer]
            host_logits = value(run[(pos, layer, "router_logits")])
            ref_routes = ref["routes"][i, layer].astype(np.int64)
            host_routes = run[(pos, layer, "routes")].astype(np.int64)
            if not np.array_equal(ref_routes, host_routes):
                same_set = set(ref_routes.tolist()) == set(host_routes.tolist())
                route_orders += same_set
                route_sets += not same_set
                same_inside = same_set
                # Each pair the two order differently. A rank by rank comparison would pair
                # experts that merely shifted by one place around the pair that changed.
                for a, b in reversals(ref_routes, host_routes):
                    ok, gap, noise, gap_units = explained(ref_logits, host_logits, a, b)
                    report["changes"].append({"kind": "route", "position": pos, "layer": layer, "reference": a, "host": b,
                                              "gap": gap, "gap_units": gap_units, "noise": noise, "explained": ok})
                    report["unexplained"] += not ok
            if layer in qsa_layers:
                kept = ref["selected_indices"][i, qsa_layers.index(layer)]
                kept = np.sort(kept[kept >= 0])
                host_kept = run[(pos, layer, "qsa_tokens")]
                if not np.array_equal(kept, host_kept):
                    selections += 1
                    same_inside = False
                    change = {"kind": "selection", "position": pos, "layer": layer,
                              "reference_only": sorted(set(kept.tolist()) - set(host_kept.tolist())),
                              "host_only": sorted(set(host_kept.tolist()) - set(kept.tolist()))}
                    scores = run.get((pos, layer, "qsa_scores"))
                    # The capture has no group scores. The host's own gap at the cut tells
                    # whether a rounding difference can move a group across it.
                    ok = False
                    if scores is not None and len(change["reference_only"]) == len(change["host_only"]) > 0:
                        dropped = sorted({t // 4 for t in change["reference_only"]})
                        taken = sorted({t // 4 for t in change["host_only"]})
                        # Rounding moves only groups at the cut, so all that changed places
                        # score alike. A close pair among them does not excuse the others.
                        swapped = [float(scores[g]) for g in dropped + taken]
                        gap = max(swapped) - min(swapped)
                        scale = float(np.abs(scores).max())
                        change.update(gap=gap, scale=scale)
                        ok = gap <= SELECTION_GAP_SHARE * scale
                    change["explained"] = ok
                    report["changes"].append(change)
                    report["unexplained"] += not ok
            host = run[(pos, layer, "stream")]
            want = streams[i, layer].reshape(-1)
            rms = float(np.sqrt(np.mean(value(want).astype(np.float64) ** 2)))
            distance = units(host, want, rms / 64)
            row = (float((distance == 0).mean()), float((distance <= 1).mean()), float(distance.max()))
            (clean if same_inside else changed).append(row)
            report.setdefault("streams", {})[(pos, layer)] = row
        # Positions where both made the same decisions inside the layer, and the others.
        report["layers"].append({
            "layer": layer, "clean": len(clean), "identical": sum(1 for row in clean if row[0] == 1.0),
            "exact": float(np.mean([row[0] for row in clean])) if clean else None,
            "within_one": float(np.mean([row[1] for row in clean])) if clean else None,
            "least_within_one": float(np.min([row[1] for row in clean])) if clean else None,
            "max_units": float(np.max([row[2] for row in clean])) if clean else None,
            "changed_exact": float(np.mean([row[0] for row in changed])) if changed else None,
            "route_sets": int(route_sets), "route_orders": int(route_orders), "selections": int(selections)})
    logits = ref["logits"]
    report["predictions"] = []
    for row, pos in zip(logits, positions[len(positions) - len(logits):]):
        host = value(run[(int(pos), layers, "logits")])
        a, b = int(row.argmax()), int(host.argmax())
        top = np.sort(row)[-2:]
        item = {"position": int(pos), "reference": a, "host": b, "margin": float(top[1] - top[0]),
                "exact": float((words(row) == run[(int(pos), layers, "logits")]).mean()),
                "max_difference": float(np.abs(host - row).max())}
        if a != b:
            ok, gap, noise, gap_units = explained(row, host, a, b)
            item.update(gap=gap, gap_units=gap_units, noise=noise, explained=ok)
            report["changes"].append(dict(item, kind="prediction"))
            report["unexplained"] += not ok
        report["predictions"].append(item)
    report["departure"] = departure(report, positions, layers)
    del report["streams"]
    return report


def departure(report, positions, layers):
    """Where a run's streams first leave the capture: the first layer position, in the order the
    decode computes them, that is not identical, and the first with fewer than MIN_WITHIN_ONE of
    its words within one unit; and the first changed decision. In a forced run each layer starts
    from the capture, so these mark the first layer that computes differently."""
    order = [(int(pos), layer) for pos in positions for layer in range(layers)]
    first_changed = next(([p, l] for p, l in order if report["streams"][(p, l)][0] < 1.0), None)
    first_beyond = next(([p, l, round(report["streams"][(p, l)][1], 4)] for p, l in order
                         if report["streams"][(p, l)][1] < MIN_WITHIN_ONE), None)
    decisions = sorted(((c["position"], c.get("layer", layers), c["kind"]) for c in report["changes"]))
    # Per position, the share of words within one unit at the last layer: how far the stream
    # that feeds the prediction has moved.
    last = [round(report["streams"][(int(pos), layers - 1)][1], 4) for pos in positions]
    return {"first_changed": first_changed, "first_beyond_rounding": first_beyond,
            "first_decision": list(decisions[0]) if decisions else None, "last_layer_within_one": last}


def trace(args, ref, inputs, position, capture_token):
    """Bisect where the free run's prediction at `position` is made (see the module docstring).
    Assumes that forcing more positions or layers does not bring the change back; every probe is
    listed, so a probe that contradicts that shows."""
    streams = words(ref["streams"])
    layers = streams.shape[1]
    work = args.work / f"trace{position}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "ids.txt").write_text("\n".join(map(str, inputs[:position + 1])) + "\n")
    probes = []

    def probe(first, layer=None):
        """The host's prediction with every layer forced before `first` and, with `layer`, the
        inputs of layers 1 to `layer` from `first` on."""
        out = work / f"p{first}_l{layer}.bin"
        extra = []
        if layer is None and first > 0:
            streams[:first].tofile(work / f"force{first}.bin")
            extra = ["--force", str(work / f"force{first}.bin"), "--force-from", "0"]
        elif layer is not None:
            streams[:position + 1].tofile(work / "force_all.bin")
            extra = ["--force", str(work / "force_all.bin"), "--force-from", "0", "--force-layers", str(layer),
                     "--force-layers-from", str(first)]
        run = run_tool(args, work / "ids.txt", out, ["--eager", "--from", str(position), "--stages", "logits"] + extra)
        token = int(value(run[(position, layers, "logits")]).argmax())
        probes.append([first, layer, token])
        return token != capture_token

    # Free from position 0 changes the prediction (the free run); forced through `position` does
    # not (the forced run). Find the latest start that still changes it.
    low, high = 0, position + 1
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if probe(mid) else (low, mid)
    start = low
    # Then the highest layer whose input can come from the capture as well.
    low, high = 0, layers
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if probe(start, mid) else (low, mid)
    return {"position": position, "reference": capture_token, "from_position": start, "from_layer": low, "probes": probes}


def run_tool(args, ids, out, extra):
    command = [str(args.tool), "--ckpt", str(args.ckpt), "--ids", str(ids), "--out", str(out), "--threads", str(args.threads)]
    command += (["--any-shape"] if args.any_shape else []) + extra
    tool = subprocess.run(command, capture_output=True, text=True)
    if tool.returncode:
        raise RuntimeError(f"{' '.join(command)} failed: {tool.stderr.strip()}")
    out.with_suffix(".log").write_text(tool.stdout)
    return read_stages(out)


def summarize(name, report):
    print(f"{name}: layer | positions with the same decisions: count, identical in every word, exact words, "
          "words within one unit (mean, least), largest distance in units | other positions: exact words | "
          "route sets, route orders, selections changed")
    number = lambda x: "   -  " if x is None else f"{x:.4f}"
    for item in report["layers"]:
        print(f"  {item['layer']:3d} | {item['clean']:3d} {item['identical']:3d} {number(item['exact'])} {number(item['within_one'])} "
              f"{number(item['least_within_one'])} {item['max_units'] or 0:7.1f} | {number(item['changed_exact'])} | "
              f"{item['route_sets']:3d} {item['route_orders']:3d} {item['selections']:3d}")
    for item in report["predictions"]:
        print(f"  prediction at {item['position']}: reference {item['reference']} host {item['host']} "
              f"margin {item['margin']:.4f} exact {item['exact']:.4f} largest difference {item['max_difference']:.4f}")
    routes = [item for item in report["changes"] if item["kind"] == "route"]
    ties = sum(1 for item in routes if item["gap"] == 0)
    print(f"  {len(routes)} pairs of experts in another order, {ties} of them between equal logits, "
          f"largest gap {max((item['gap_units'] for item in routes), default=0.0):.1f} units, "
          f"{sum(1 for item in routes if not item['explained'])} unexplained")
    for item in report["changes"]:
        if item["kind"] != "route" or not item["explained"]:
            print("  change", json.dumps(item)[:600])
    where = report["departure"]
    print(f"  first layer position (position, layer) not identical {where['first_changed']}, first beyond rounding "
          f"{where['first_beyond_rounding']}, first changed decision {where['first_decision']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--npz", required=True, type=Path)
    parser.add_argument("--tool", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path, help="an empty or new directory for the runs' files")
    parser.add_argument("--runs", default="free,forced,engine")
    parser.add_argument("--any-shape", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--strict", action="store_true", help="fail on an unexplained change or a layer error over the limit")
    parser.add_argument("--trace", action="store_true", help="bisect where each prediction the free run changed is made")
    args = parser.parse_args()
    ref = dict(np.load(args.npz))
    positions = ref["positions"]
    inputs = [int(t) for t in ref["prompt_ids"]] + [int(t) for t in ref["ids"][:-1]]
    if len(inputs) != int(positions[-1]) + 1 or not np.array_equal(positions, np.arange(positions[0], positions[-1] + 1)):
        raise ValueError("the capture's positions do not match its token IDs")
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "ids.txt").write_text("\n".join(map(str, inputs)) + "\n")
    words(ref["streams"]).tofile(args.work / "force.bin")
    qsa_layers = [int(x) for x in ref["qsa_layers"]]
    result = {"mode": str(ref["mode"]), "positions": [int(positions[0]), int(positions[-1])], "inputs": len(inputs),
              "torch": str(ref["torch_version"]), "transformers": str(ref["transformers_version"]),
              "min_within_one": MIN_WITHIN_ONE, "min_within_one_anywhere": MIN_WITHIN_ONE_ANYWHERE,
              "gap_factor": GAP_FACTOR, "max_gap_units": MAX_GAP_UNITS, "min_clean_share": MIN_CLEAN_SHARE,
              "selection_gap_share": SELECTION_GAP_SHARE, "runs": {}}
    failed = []
    for name in args.runs.split(","):
        if name not in ("free", "forced", "engine"):
            raise ValueError(f"unknown run {name}")
        extra = ["--from", str(int(positions[0]))]
        if name != "free":
            extra += ["--force", str(args.work / "force.bin"), "--force-from", str(int(positions[0]))]
        if name != "engine":
            extra.append("--eager")
        report = compare_run(ref, run_tool(args, args.work / "ids.txt", args.work / f"{name}.bin", extra), qsa_layers)
        summarize(name, report)
        result["runs"][name] = report
        if name == "forced" and int(positions[0]) == 0:
            for item in report["layers"]:
                if item["clean"] < MIN_CLEAN_SHARE * len(positions):
                    failed.append(f"layer {item['layer']} made the capture's decisions at only {item['clean']} of {len(positions)} positions")
            judged = [item for item in report["layers"] if item["clean"]]
            worst = min((item["within_one"] for item in judged), default=0.0)
            least = min((item["least_within_one"] for item in judged), default=0.0)
            if worst < MIN_WITHIN_ONE:
                failed.append(f"a forced layer has only {worst:.4f} of its words within one unit of the capture")
            elif least < MIN_WITHIN_ONE_ANYWHERE:
                failed.append(f"a forced layer has only {least:.4f} of its words within one unit of the capture at one position")
            if report["unexplained"]:
                failed.append(f"{report['unexplained']} changed decisions are larger than the measured differences")
    if args.trace and int(positions[0]) == 0 and {"free", "forced"} <= set(result["runs"]):
        forced = {item["position"]: item["host"] for item in result["runs"]["forced"]["predictions"]}
        result["traces"] = []
        for item in result["runs"]["free"]["predictions"]:
            if item["host"] == item["reference"]:
                continue
            if forced[item["position"]] != item["reference"]:
                result["traces"].append({"position": item["position"], "skipped": "the forced run changes it as well"})
                continue
            found = trace(args, ref, inputs, item["position"], item["reference"])
            result["traces"].append(found)
            print(f"trace of the prediction at {found['position']}: the host predicts another token with the capture's "
                  f"streams before position {found['from_position']} and at the inputs of layers 1 to {found['from_layer']} "
                  f"from there on; probes (position, layer, token) {found['probes']}")
    result["failed"] = failed
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n")
    if failed:
        print("NOT EXPLAINED:", "; ".join(failed))
        return 1 if args.strict else 0
    judged = "forced" in result["runs"] and int(positions[0]) == 0
    print("PASS" if judged else "DONE (not judged: needs a forced run from position 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
