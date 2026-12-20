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
"""
import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

# A layer on the capture's own input may leave its stream this far from the capture's, as a
# fraction of the stream's RMS, wherever both made the same decisions inside the layer.
MAX_LAYER_ERROR = 0.05
# A decision may change when the capture's gap between the two competing scores is at most
# this many times the largest difference measured anywhere in that score vector.
GAP_FACTOR = 2.0


def words(values):
    """BF16 words of a float32 array that holds BF16 values."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    if (bits & 0xFFFF).any():
        raise ValueError("the capture holds values that are not BF16")
    return (bits >> 16).astype(np.uint16)


def value(w):
    return (np.ascontiguousarray(w).astype(np.uint32) << 16).view(np.float32)


def ordinal(w):
    """An integer that orders BF16 words by value: one step is one unit in the last place."""
    w = w.astype(np.int32)
    return np.where(w & 0x8000, -(w & 0x7FFF), w & 0x7FFF)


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
    larger change than was measured anywhere else in the vector is not rounding.
    """
    gap = float(reference[a] - reference[b])
    difference = np.abs(host - reference)
    difference[[a, b]] = 0
    noise = float(difference.max())
    return abs(gap) <= GAP_FACTOR * noise, gap, noise


def compare_run(ref, run, qsa_layers):
    positions = ref["positions"]
    streams = words(ref["streams"])
    router = ref["router_logits"]
    layers, top_k = streams.shape[1], ref["routes"].shape[2]
    report = {"layers": [], "changes": [], "unexplained": 0}
    for layer in range(layers):
        exact, max_units, max_error, clean_error = [], 0, 0.0, 0.0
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
                # Each rank the host fills differently: the capture's expert there against the host's.
                for rank in range(top_k):
                    a, b = int(ref_routes[rank]), int(host_routes[rank])
                    if a == b:
                        continue
                    ok, gap, noise = explained(ref_logits, host_logits, a, b)
                    report["changes"].append({"kind": "route", "position": pos, "layer": layer, "rank": rank,
                                              "reference": a, "host": b, "gap": gap, "noise": noise, "explained": ok})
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
                        gap = float(min(scores[g] for g in taken) - max(scores[g] for g in dropped))
                        scale = float(np.abs(scores).max())
                        change.update(gap=gap, scale=scale)
                        ok = gap <= 1e-3 * scale
                    change["explained"] = ok
                    report["changes"].append(change)
                    report["unexplained"] += not ok
            host = run[(pos, layer, "stream")]
            want = streams[i, layer].reshape(-1)
            units = np.abs(ordinal(host) - ordinal(want))
            exact.append(float((units == 0).mean()))
            max_units = max(max_units, int(units.max()))
            want_values = value(want)
            error = float(np.abs(value(host) - want_values).max() / np.sqrt(np.mean(want_values.astype(np.float64) ** 2)))
            max_error = max(max_error, error)
            if same_inside:
                clean_error = max(clean_error, error)
        report["layers"].append({"layer": layer, "exact": float(np.mean(exact)), "min_exact": float(np.min(exact)),
                                 "max_units": max_units, "max_error": max_error, "clean_error": clean_error,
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
            ok, gap, noise = explained(row, host, a, b)
            item.update(gap=gap, noise=noise, explained=ok)
            report["changes"].append(dict(item, kind="prediction"))
            report["unexplained"] += not ok
        report["predictions"].append(item)
    return report


def summarize(name, report):
    print(f"{name}: layer, exact words (mean, least), largest distance in BF16 units, largest error / RMS "
          "(all, same decisions), route sets, route orders, selections changed")
    for item in report["layers"]:
        print(f"  {item['layer']:3d} {item['exact']:.4f} {item['min_exact']:.4f} {item['max_units']:6d} "
              f"{item['max_error']:.4f} {item['clean_error']:.4f} {item['route_sets']:3d} {item['route_orders']:3d} {item['selections']:3d}")
    for item in report["predictions"]:
        print(f"  prediction at {item['position']}: reference {item['reference']} host {item['host']} "
              f"margin {item['margin']:.4f} exact {item['exact']:.4f} largest difference {item['max_difference']:.4f}")
    routes = [item for item in report["changes"] if item["kind"] == "route"]
    ties = sum(1 for item in routes if item["gap"] == 0)
    print(f"  {len(routes)} route ranks changed, {ties} of them between equal logits, "
          f"{sum(1 for item in routes if not item['explained'])} unexplained")
    for item in report["changes"]:
        if item["kind"] != "route" or not item["explained"]:
            print("  change", json.dumps(item)[:600])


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
              "max_layer_error": MAX_LAYER_ERROR, "gap_factor": GAP_FACTOR, "runs": {}}
    failed = []
    for name in args.runs.split(","):
        out = args.work / f"{name}.bin"
        command = [str(args.tool), "--ckpt", str(args.ckpt), "--ids", str(args.work / "ids.txt"), "--out", str(out),
                   "--from", str(int(positions[0])), "--threads", str(args.threads)]
        if args.any_shape:
            command.append("--any-shape")
        if name not in ("free", "forced", "engine"):
            raise ValueError(f"unknown run {name}")
        if name != "free":
            command += ["--force", str(args.work / "force.bin"), "--force-from", str(int(positions[0]))]
        if name != "engine":
            command.append("--eager")
        tool = subprocess.run(command, capture_output=True, text=True)
        if tool.returncode:
            raise RuntimeError(f"{' '.join(command)} failed: {tool.stderr.strip()}")
        (args.work / f"{name}.log").write_text(tool.stdout)
        report = compare_run(ref, read_stages(out), qsa_layers)
        summarize(name, report)
        result["runs"][name] = report
        if name == "forced":
            worst = max(item["clean_error"] for item in report["layers"])
            if worst > MAX_LAYER_ERROR:
                failed.append(f"a forced layer is {worst:.4f} of the stream's RMS from the capture")
            if report["unexplained"]:
                failed.append(f"{report['unexplained']} changed decisions are larger than the measured differences")
    result["failed"] = failed
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n")
    if failed:
        print("NOT EXPLAINED:", "; ".join(failed))
        return 1 if args.strict else 0
    print("PASS" if "forced" in result["runs"] else "DONE (the forced run decides)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
