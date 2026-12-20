"""Condense the reports of compare_reference.py and stage_reference.py into one archive file.

The full reports list every changed route and run to megabytes. The archive keeps what the
Phase 4.1.1 report cites: per layer and per stage, the decisions, the predictions, where each
run departs from the capture and the traces of changed predictions, the limits the tools judged
with, and the SHA-256 of every input so the full files can be matched later.

  summarize_reference.py --out FILE --revision SHA --compare serial.json
                         --stages serial_stage.json boundary_stage.json --inputs serial.npz boundary.npz
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rounded(x, places=4):
    return None if x is None else round(float(x), places)


def compare_run(report):
    layers = report["layers"]
    keys = ("clean", "identical", "exact", "within_one", "least_within_one", "max_units", "changed_exact",
            "route_sets", "route_orders", "selections")
    routes = [c for c in report["changes"] if c["kind"] == "route"]
    return {
        # One array a field, one entry a layer.
        "layers": {key: [rounded(item[key]) if isinstance(item[key], float) else item[key] for item in layers] for key in keys},
        "route_pairs": len(routes),
        "route_pairs_tied": sum(1 for c in routes if c["gap"] == 0),
        "route_pairs_largest_gap_units": rounded(max((c["gap_units"] for c in routes), default=0.0), 2),
        "other_changes": [{k: rounded(v) if isinstance(v, float) else v for k, v in c.items()} for c in report["changes"] if c["kind"] != "route"],
        "unexplained": report["unexplained"],
        "predictions": [[p["position"], p["reference"], p["host"], rounded(p["margin"]), rounded(p["exact"])] for p in report["predictions"]],
        "departure": report.get("departure"),
    }


def stage_run(report):
    if report is None:
        return None
    return {
        "positions": report.get("positions"), "prefix": report.get("prefix"),
        "layer_positions": report["layer_positions"], "identical": report["identical"],
        "route_set_changes": report["route_set_changes"],
        "first_differences": [{k: rounded(v, 2) if isinstance(v, float) else v for k, v in item.items()} for item in report["first_differences"]],
        "kinds": report["kinds"], "rows": report["rows"], "selections": report["selections"],
        "predictions": [[p["position"], p["transformers"], p["host"], rounded(p["exact"])] for p in report["predictions"]],
        "token_groups": report.get("token_groups"),
        "failed": report["failed"],
        "prompt": stage_run(report.get("prompt")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--compare", required=True, type=Path)
    parser.add_argument("--stages", required=True, type=Path, nargs="+")
    parser.add_argument("--inputs", type=Path, nargs="*", default=[])
    parser.add_argument("--environment", default="", help="free text: machine, OS and package versions")
    args = parser.parse_args()
    compare = json.loads(args.compare.read_text())
    archive = {
        "format": "stbl-p411-reference-2", "revision": args.revision, "environment": args.environment,
        "files": {path.name: digest(path) for path in [args.compare, *args.stages, *args.inputs]},
        "compare": {
            "file": args.compare.name, "mode": compare["mode"], "positions": compare["positions"],
            "torch": compare["torch"], "transformers": compare["transformers"],
            "limits": {k: compare[k] for k in ("min_within_one", "min_within_one_anywhere", "gap_factor", "max_gap_units",
                                               "min_clean_share", "selection_gap_share")},
            "failed": compare["failed"],
            "runs": {name: compare_run(run) for name, run in compare["runs"].items()},
            "traces": compare.get("traces"),
        },
        "stages": {path.name: stage_run(json.loads(path.read_text())) for path in args.stages},
    }
    if args.out.exists():
        parser.error(f"{args.out} exists")
    args.out.write_text(json.dumps(archive, separators=(",", ":")) + "\n")
    print(f"{args.out}: {args.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
