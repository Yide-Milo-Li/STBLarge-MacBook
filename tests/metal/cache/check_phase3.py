#!/usr/bin/env python3
"""Checks the archived Phase 3 runs from the archived files alone.

  check_phase3.py [--dir DIR] [--prefix phase3-m5pro] [--pair selected] [--off-device] [--raw DIR]

The archive is six files, PREFIX-{manifest,replay-correct,replay-run1,replay-run2,faults,summary}.json,
written by run_phase3_archive.py in one session. This checks that

  - every file is the one the manifest names (SHA-256) and belongs to the manifest's session;
  - every replay report in them passes check_replay_report.py, ran the cell it is filed under, and
    was built at the manifest's revision with one kernel file on one device;
  - the two timing runs hold the same cells in opposite orders, on the same traces;
  - correctness runs that replay one trace end with the same output bytes, whatever the prefetch
    mode and the kernel pair;
  - the fault suite's summary lists every case and refusal of check_fault_report.py as it must end;
  - the summary is what build_summary() computes from the other files: the quantiles of the
    archived samples, the agreement of the two runs, and the token estimate;
  - the two runs agree within 5% at the p50 of a token's wall time in every cell.

--raw DIR also compares the archive with the session's raw reports (DIR/correct, DIR/run1,
DIR/run2, DIR/faults). --pair and --off-device are for an archive made on a mock build, which has
no qualified pair, no revision and no token time worth comparing: the revision and the agreement
of the two runs are then not judged. Needs only Python.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import check_fault_report
import check_replay_report

# name, trace, pair ("main": the archive's pair), prefetch
CELLS = (
    ("all-hit", "hit", "main", "none"),
    ("all-hit-scalar", "hit", "scalar", "none"),
    ("none", "miss", "main", "none"),
    ("oracle", "miss", "main", "oracle"),
    ("previous", "miss", "main", "previous"),
    ("lookahead-8", "miss", "main", "lookahead:8"),
)
# Correctness runs wait for every hinted read; this one leaves the reads to race the layers.
RACING = ("lookahead-8-racing", "miss", "main", "lookahead:8")
CORRECT_CELLS = CELLS + (RACING,)
PARTS = ("replay-correct", "replay-run1", "replay-run2", "faults", "summary")
AGREEMENT_LIMIT = 0.05
TIMES = ("wall_us", "gpu_us", "batch_us", "read_wait_us", "host_us")

# The work of a token outside the MoE sublayers is not measured before Phase 4. It is modeled as in
# docs/metal/phase0-m5pro-baseline.md (section 7): bytes read per token at the bandwidth behind that
# document's 40.21 tok/s BF16 ceiling. The resident linears count either at their packed F11 bytes
# or at the bytes of the same weights in BF16. The summary holds these constants, so changing one
# means writing an archive's summary again from its other files (build_summary).
PHASE0 = {
    "bf16_ceiling_tok_s": 40.21,
    "resident_linears_f11_gb": 2.70,
    "resident_linears_bf16_gb": 3.86,
    "lm_head_gb": 1.017,
    "routers_and_state_gb": 0.168,
    "experts_bf16_gb": 2.013,
}
# Phase 0 counts these bytes outside the routed experts, and the replay runs them: its measured
# token already holds every layer's router and shared expert. They leave the modeled part, or a
# token would pay for them twice. The shared experts are resident linears (f11res); their packed
# size is taken at the resident linears' own packed-to-BF16 ratio.
REPLAYED = {
    "routers_gb": 0.042,              # 40 x [256, 2048] BF16, part of routers_and_state_gb
    "shared_experts_bf16_gb": 0.252,  # 40 x 3 x [512, 2048] BF16, part of resident_linears_bf16_gb
}


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def parse(text):
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)


def dump(obj):
    """The archive's text: indented, with every array of numbers on one line."""
    text = json.dumps(obj, indent=1)
    flat = re.sub(r"\[\s+((?:-?[0-9][0-9.eE+-]*,\s+)*-?[0-9][0-9.eE+-]*)\s+\]",
                  lambda m: "[" + re.sub(r"\s+", "", m.group(1)) + "]", text)
    return flat + "\n"


def cell_pair(cell, pair):
    return pair if cell[2] == "main" else cell[2]


def non_moe_model():
    """The modeled time of a token outside the MoE sublayers, in ms, at both bounds."""
    p, m = PHASE0, REPLAYED
    other = p["lm_head_gb"] + p["routers_and_state_gb"]
    # The ceiling is over every byte of a token, the replayed ones included.
    gb_per_ms = (p["resident_linears_bf16_gb"] + other + p["experts_bf16_gb"]) * p["bf16_ceiling_tok_s"] / 1000.0
    shared_f11_gb = m["shared_experts_bf16_gb"] * p["resident_linears_f11_gb"] / p["resident_linears_bf16_gb"]
    packed_bytes = p["resident_linears_f11_gb"] + other - m["routers_gb"] - shared_f11_gb
    bf16_bytes = p["resident_linears_bf16_gb"] + other - m["routers_gb"] - m["shared_experts_bf16_gb"]
    return {
        "source": "docs/metal/phase0-m5pro-baseline.md, section 7",
        "inputs": dict(p),
        "measured_in_replay": dict(m),
        "bandwidth_gb_per_s": round(gb_per_ms * 1000.0, 3),
        "gb_packed": round(packed_bytes, 3),
        "gb_bf16_equivalent": round(bf16_bytes, 3),
        "ms_packed": round(packed_bytes / gb_per_ms, 3),
        "ms_bf16_equivalent": round(bf16_bytes / gb_per_ms, 3),
    }


def _ms(us):
    return round(us / 1000.0, 4)


def build_summary(manifest, correct, run1, run2, faults):
    """What the archive says, from its other files: per cell both runs' quantiles (recomputed from
    the samples), their agreement, the rates, and the token estimate with its modeled part."""
    model = non_moe_model()
    first = run1["cells"][0]["report"]
    by_name = [{c["name"]: c["report"] for c in run["cells"]} for run in (run1, run2)]
    traces = {}
    cells = []
    for cell in CELLS:
        name = cell[0]
        reports = [runs[name] for runs in by_name]
        cfg = reports[0]["config"]
        traces.setdefault(cell[1], {k: reports[0]["trace"][k] for k in
                                    ("sha256", "synthetic", "workload", "decode_records", "lookahead1")})
        entry = {
            "name": name,
            "trace": cell[1],
            "pair_asked": cfg["pair_asked"],
            "kernels": [cfg["gate_up"], cfg["down"]],
            "prefetch": cell[3],
            "capacity": cfg["capacity"],
            "readers": cfg["readers"],
            "timed_tokens": reports[0]["timing"]["timed_tokens"],
        }
        for rate in ("hit_rate", "covered_rate", "prefetch_accuracy"):
            entry[rate] = [round(r["timing"]["rates"][rate], 6) for r in reports]
        entry["read_mb_per_token"] = [round(r["timing"]["rates"]["read_bytes_per_token"] / 1e6, 3) for r in reports]
        for metric in TIMES:
            samples = [r["timing"]["samples"][metric] for r in reports]
            entry[metric[:-3] + "_ms"] = {
                "p50": [_ms(check_replay_report.quantile(s, 0.50)) for s in samples],
                "p95": [_ms(check_replay_report.quantile(s, 0.95)) for s in samples],
                "mean": [_ms(sum(s) / len(s)) for s in samples],
            }
        a, b = entry["wall_ms"]["p50"]
        entry["wall_p50_spread"] = round(abs(a - b) / min(a, b), 6)
        entry["agrees"] = entry["wall_p50_spread"] <= AGREEMENT_LIMIT
        # Throughput follows the mean token, not the median one.
        means = entry["wall_ms"]["mean"]
        entry["estimate"] = {
            "moe_and_io_ms_mean": means,
            "tok_s_packed": [round(1000.0 / (m + model["ms_packed"]), 2) for m in means],
            "tok_s_bf16_equivalent": [round(1000.0 / (m + model["ms_bf16_equivalent"]), 2) for m in means],
        }
        cells.append(entry)
    checked = []
    for c in correct["cells"]:
        r = c["report"]
        checked.append({
            "name": c["name"],
            "checked_tokens": r["correctness"]["checked_tokens"],
            "layers_compared": r["correctness"]["layers_compared"],
            "differing_bytes": sum(r["correctness"]["diff_bytes"].values()),
            "last_output_sha256": r["correctness"]["last_output_sha256"],
            "cancelled_reads": r["cache"]["cancelled_reads"],
            "simulator_comparable": r["simulator_comparable"],
            "matches_simulator": r["matches_simulator"],
        })
    suite = faults["suite"]
    return {
        "schema_version": 1,
        "kind": "phase3_archive_summary",
        "run_id": manifest["session_id"] + "-summary",
        "session_id": manifest["session_id"],
        "measured_revision": manifest["measured_revision"],
        "checkpoint_revision": first["checkpoint_revision"],
        "device": first["device"],
        "kernel_sha256": first["kernel_sha256"],
        "pair": manifest["pair"],
        "environment": {k: first["environment"].get(k) for k in ("os_name", "os_version", "os_build", "architecture", "power_source")},
        "traces": traces,
        "measured": "moe_and_io_ms_mean and every *_ms: the MoE sublayers of a token and the reads they waited for",
        "modeled": "the rest of a token, non_moe_model: not run on this device before Phase 4",
        "non_moe_model": model,
        "agreement_limit": AGREEMENT_LIMIT,
        "all_agree": all(c["agrees"] for c in cells),
        "cells": cells,
        "correctness": checked,
        "faults": {"pair": suite["parameters"]["pair"], "layer": suite["parameters"]["layer"], "cases": len(suite["cases"]),
                   "refusals": len(suite["refusals"]), "passed": suite["passed"],
                   "protected_reports_unchanged": suite["protected_reports_unchanged"]},
    }


class Archive:
    def __init__(self, directory, prefix):
        self.directory, self.prefix = directory, prefix
        self.problems = []

    def need(self, ok, text):
        if not ok:
            self.problems.append(text)

    def read(self, part):
        with open(os.path.join(self.directory, f"{self.prefix}-{part}.json"), "rb") as f:
            data = f.read()
        text = data.decode("utf-8")
        # An archived file names no place on the machine that made it.
        self.need(re.search(r"/Users/|/home/|[A-Za-z]:\\\\", text) is None, f"{part}: the file holds a local path")
        return data, parse(text)


def _check_cells(ar, part, doc, cells, mode, manifest, raw_dir):
    """The reports of one file against the cells it must hold, in the given order."""
    pair = manifest["pair"]
    ar.need([c["name"] for c in doc["cells"]] == [c[0] for c in cells], f"{part}: the cells are not the expected ones, in order")
    seen = {}
    for entry, cell in zip(doc["cells"], cells):
        name, r = cell[0], entry["report"]
        where = f"{part} {name}"
        found, _ = check_replay_report.check_text(json.dumps(r), mode, cell_pair(cell, pair))
        for e in found:
            ar.need(False, f"{where}: {e}")
        if found:
            continue
        cfg = r["config"]
        ar.need(cfg.get("trace_window", 1) == 1, f"{where}: the archive must not use future trace routes outside prefetch")
        prefetch = cfg["prefetch"] + (f":{cfg['prefetch_n']}" if cfg["prefetch"] == "lookahead" else "")
        ar.need(prefetch == cell[3], f"{where}: the prefetch mode is {prefetch}")
        ar.need(r["repo_revision"] == manifest["measured_revision"], f"{where}: built at another revision")
        ar.need(entry["trace"] == cell[1], f"{where}: filed under another trace")
        if mode == "correct":
            ar.need(cfg["settle_prefetch"] is (cell[3] != "none" and cell != RACING), f"{where}: settle_prefetch is not the cell's")
        seen[name] = r
        if raw_dir is not None:
            with open(os.path.join(raw_dir, f"{name}.json"), "rb") as f:
                data = f.read()
            ar.need(sha256_hex(data) == entry["raw_sha256"] and parse(data.decode("utf-8")) == r,
                    f"{where}: not the raw report")
        else:
            ar.need(re.fullmatch(r"[0-9a-f]{64}", str(entry["raw_sha256"])) is not None, f"{where}: no hash of the raw report")
    return seen


def _check_faults(ar, faults, manifest, raw_dir):
    suite = faults["suite"]
    ar.need(suite.get("schema_version") == 1 and suite.get("kind") == "phase3_replay_faults", "faults: not a fault suite's summary")
    ar.need(suite.get("passed") is True and suite.get("complete") is True and suite.get("protected_reports_unchanged") is True,
            "faults: the suite did not pass complete with the earlier reports unchanged")
    ar.need(suite.get("repo_revision") == manifest["measured_revision"], "faults: built at another revision")
    p = suite["parameters"]
    ar.need(p["pair"] == manifest["pair"], "faults: the suite ran another pair")
    cases = check_fault_report.suite_cases(p["layer"], p["capacity"], p["pinned_capacity"], p["revive_capacity"], p["revive_ms"],
                                           p.get("prefetch_fault", False))
    refusals = check_fault_report.refusal_cases(p["layer"], p["capacity"])
    for kind, listed, wanted in (("case", suite["cases"], cases), ("refusal", suite["refusals"], refusals)):
        ar.need([e["name"] for e in listed] == [c["name"] for c in wanted], f"faults: the {kind}s are not the suite's")
        for entry, case in zip(listed, wanted):
            ok = entry["exit_status"] == case["exit"] and entry["args"] == case["args"]
            if kind == "case":
                failed = case["exit"] != 0
                ok = ok and entry["fault"] == case["fault"] and entry["status"] == ("failed" if failed else "passed")
                ok = ok and (entry["failure"] is not None) == failed
                ok = ok and re.fullmatch(r"[0-9a-f]{64}", str(entry["report_sha256"])) is not None
            ar.need(ok, f"faults: {case['name']} did not end as the {kind} must")
    if raw_dir is not None:
        with open(os.path.join(raw_dir, "summary.json"), "rb") as f:
            data = f.read()
        ar.need(sha256_hex(data) == faults["suite_sha256"] and parse(data.decode("utf-8")) == suite, "faults: not the raw summary")
        found, _ = check_fault_report.check_suite(raw_dir)
        for e in found:
            ar.need(False, f"faults (raw): {e}")
    return suite


def check_archive(directory, prefix="phase3-m5pro", pair="selected", off_device=False, raw=None):
    """Returns (problems, a one-line account of the archive)."""
    ar = Archive(directory, prefix)
    try:
        _, manifest = ar.read("manifest")
        ar.need(manifest.get("manifest_version") == 1 and manifest.get("kind") == "phase3_archive_manifest", "not a Phase 3 manifest")
        ar.need(manifest["pair"] == pair, f"the archive's pair is {manifest['pair']}, expected {pair}")
        revision = manifest["measured_revision"]
        ar.need(off_device or re.fullmatch(r"[0-9a-f]{40}", str(revision)) is not None,
                f"measured at {revision}: not a clean revision")
        ar.need(sorted(manifest["files"]) == sorted(PARTS), "the manifest's files are not the archive's")
        docs = {}
        for part in PARTS:
            data, doc = ar.read(part)
            entry = manifest["files"][part]
            ar.need(sha256_hex(data) == entry["sha256"], f"{part}: not the file the manifest names")
            ar.need(doc.get("schema_version") == 1 and doc.get("run_id") == entry["run_id"] ==
                    f"{manifest['session_id']}-{part.replace('replay-', '')}", f"{part}: not this session's file")
            docs[part] = doc

        earlier = len(ar.problems)

        def sub(name):
            return None if raw is None else os.path.join(raw, name)

        correct = _check_cells(ar, "correct", docs["replay-correct"], CORRECT_CELLS, "correct", manifest, sub("correct"))
        runs = []
        for i, order in ((1, "forward"), (2, "reverse")):
            doc = docs[f"replay-run{i}"]
            ar.need(doc.get("kind") == "phase3_archive_run" and doc.get("run") == i and doc.get("order") == order,
                    f"run{i}: not timing run {i} in {order} order")
            runs.append(_check_cells(ar, f"run{i}", doc, CELLS if i == 1 else CELLS[::-1], "time", manifest, sub(f"run{i}")))
        suite = _check_faults(ar, docs["faults"], manifest, sub("faults"))
        # What follows reads the reports' fields, so it needs every report to be a sound one.
        if len(ar.problems) > earlier:
            return ar.problems, ""

        every = list(correct.values()) + [r for run in runs for r in run.values()]
        for field in ("kernel_sha256", "device", "checkpoint_revision", "spec"):
            ar.need(len({r[field] for r in every}) == 1, f"the reports disagree on {field}")
        ar.need(suite["kernel_sha256"] == every[0]["kernel_sha256"] and suite["device"] == every[0]["device"],
                "the fault suite ran another kernel file or device")
        ar.need(len({(r["config"]["capacity"], r["config"]["readers"], r["config"]["block_check"]) for r in every}) == 1,
                "the cells differ in capacity, readers or block check")
        # One trace per name, and the same tokens timed in both runs of a cell.
        for trace in ("hit", "miss"):
            hashes = {correct[c[0]]["trace"]["sha256"] for c in CORRECT_CELLS if c[1] == trace}
            hashes |= {run[c[0]]["trace"]["sha256"] for run in runs for c in CELLS if c[1] == trace}
            ar.need(len(hashes) == 1, f"the cells of trace '{trace}' replayed different traces")
        for cell in CELLS:
            a, b = runs[0][cell[0]], runs[1][cell[0]]
            ar.need(a["config"] == b["config"] and a["timing"]["timed_tokens"] == b["timing"]["timed_tokens"],
                    f"{cell[0]}: the two runs were not configured alike")
            ar.need(a["finished_utc"] <= b["started_utc"], f"{cell[0]}: run 2 began before run 1 ended")
        # The cache and the kernel pair never change a bit, so one trace has one set of outputs.
        for trace in ("hit", "miss"):
            outputs = {correct[c[0]]["correctness"]["last_output_sha256"] for c in CORRECT_CELLS if c[1] == trace}
            ar.need(len(outputs) == 1, f"the correctness runs of trace '{trace}' ended with different outputs")

        summary = docs["summary"]
        rebuilt = build_summary(manifest, docs["replay-correct"], docs["replay-run1"], docs["replay-run2"], docs["faults"])
        ar.need(summary == rebuilt, "the summary is not what the other files give")
        for c in rebuilt["cells"]:
            ar.need(off_device or c["agrees"], f"{c['name']}: the two runs differ by {c['wall_p50_spread']:.1%} at the wall p50 "
                                 f"({c['wall_ms']['p50'][0]} and {c['wall_ms']['p50'][1]} ms)")
        worst = max(c["wall_p50_spread"] for c in rebuilt["cells"])
        compared = sum(c["layers_compared"] for c in rebuilt["correctness"])
        line = (f"{len(CORRECT_CELLS)} correctness runs with {compared} layers compared and 0 differing bytes, "
                f"two orders of {len(CELLS)} timing cells within {worst:.2%} at the wall p50, "
                f"{len(suite['cases'])} fault cases and {len(suite['refusals'])} refusals")
        return ar.problems, line
    except (OSError, KeyError, TypeError, ValueError, IndexError) as e:
        return ar.problems + [f"unreadable archive: {e!r}"], ""


def estimate_table(summary):
    """The summary's cells as the table of docs/metal/phase3-m5pro.md."""
    def pair(v, digits=2):
        return f"{v[0]:.{digits}f} / {v[1]:.{digits}f}"

    rows = ["| Cell | Covered | Read per token | Wall p50 | Wall p95 | Wall mean | tok/s, packed | tok/s, BF16-equivalent | Spread |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in summary["cells"]:
        e = c["estimate"]
        rows.append(f"| {c['name']} | {c['covered_rate'][0]:.1%} | {c['read_mb_per_token'][0]:.1f} MB | {pair(c['wall_ms']['p50'])} | "
                    f"{pair(c['wall_ms']['p95'])} | {pair(c['wall_ms']['mean'])} | {pair(e['tok_s_packed'], 1)} | "
                    f"{pair(e['tok_s_bf16_equivalent'], 1)} | {c['wall_p50_spread']:.2%} |")
    return "\n".join(rows)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(here, "..", "..", "..", "docs", "metal"))
    ap.add_argument("--prefix", default="phase3-m5pro")
    ap.add_argument("--pair", default="selected", choices=("selected", "scalar", "gd"))
    ap.add_argument("--off-device", action="store_true", help="a mock build's archive: no revision, timing not judged")
    ap.add_argument("--raw", help="the session's raw reports, to compare the archive with")
    ap.add_argument("--table", action="store_true", help="print the cells as a Markdown table")
    args = ap.parse_args()
    problems, line = check_archive(args.dir, args.prefix, args.pair, args.off_device, args.raw)
    for e in problems:
        print(f"FAIL {e}", file=sys.stderr)
    if args.table and not any("unreadable" in e for e in problems):
        with open(os.path.join(args.dir, f"{args.prefix}-summary.json"), encoding="utf-8") as f:
            print(estimate_table(parse(f.read())))
    if problems:
        print(f"check_phase3: FAIL ({len(problems)} problems)")
        return 1
    print(f"check_phase3: PASS ({line})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
