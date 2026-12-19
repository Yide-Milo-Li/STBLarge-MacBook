#!/usr/bin/env python3
"""Reads Phase 0 result files and summarizes the runs of a configuration.

A configuration is one way of running metal/bench/phase0_bench.mm on one machine. Its runs are
separate processes, and what a summary reports for a value is the median of the runs with the
smallest and the largest beside it. Three runs are the least a summary accepts as complete.

The reader takes the results of every version of the benchmark: the first one (no `status`, no
`build`, no samples), the current one, and files somebody else sent with fields replaced by the
string "redacted". A value that is missing or redacted in a run is left out for that run and
reported; it is never read as a number.

    phase0_report.py --group ultra run1.json run2.json run3.json
    phase0_report.py --group pro a.json b.json c.json --group ultra d.json e.json f.json --md out.md
    phase0_report.py --check-session metal/runs/phase0-session-20261219T020000Z

--check-session takes the directory run_phase0_session.py wrote, or a copy of it, and checks that
its files still say what the session measured: every result has the hash the manifest recorded,
and the summary is what the results give when they are summarized again.

Needs Python 3.8 and nothing else.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys

REDACTED = "redacted"
MIN_RUNS = 3

# The field that names an element of a list of objects, in the order tried. A value is addressed
# by that name and not by its position, so two files that order a list differently still agree.
ELEMENT_NAMES = ("id", "label", "name", "qd", "threads", "hit_rate_pct")

# What has to be the same in every run of a configuration. A value a version of the benchmark does
# not record is None there, so files of two versions do not make one configuration.
IDENTITY = (
    "device.cpu_brand",
    "device.gpu_name",
    "device.ram_bytes",
    "io_file_gb",
    "run.suites",
    "build.kernel_sha256",
    "build.math_mode",
    "build.math_floating_point_functions",
    "gemv.order",
    "gemv.warmup_ms_requested",
    "ssd.scratch_data",
    "ssd.pread_file",
    "gemv_probe.kernel_sha256",
    "gemv_probe.shapes",
)

GEMV_CASES = (
    ("lm_head", "lm_head [248320,2048]"),
    ("8x gate_up", "8x gate_up [1024,2048]"),
    ("8x gate_up, ~10% exceptions", "8x gate_up ~10% exc"),
    ("8x down", "8x down [2048,512]"),
    ("dense", "dense [6144,2048]"),
)

# The rows of the Markdown summary: (title, path, digits). summary.json holds every number.
KEY_METRICS = [
    ("GPU read, shared buffer (GB/s)", "memory.gpu_read_shared_p50_gbps", 1),
    ("GPU copy, shared buffer (GB/s)", "memory.gpu_copy_shared_p50_gbps", 1),
]
for _title, _label in GEMV_CASES:
    KEY_METRICS += [
        ("%s, BF16 (us)" % _title, "gemv.benchmarks[%s].bf16_p50_us" % _label, 1),
        ("%s, F11 (us)" % _title, "gemv.benchmarks[%s].f11_p50_us" % _label, 1),
        ("%s, BF16 time / F11 time" % _title, "gemv.benchmarks[%s].speedup_vs_bf16" % _label, 3),
        ("%s, GPU warm-up before F11 (ms)" % _title, "gemv.benchmarks[%s].f11_warmup_gpu_ms" % _label, 1),
    ]
KEY_METRICS += [
    ("Write, F_NOCACHE (GB/s)", "ssd.write_nocache_gbps", 2),
    ("pread, random 2 MiB at QD16 (GB/s)", "ssd.pread_random_2mib_qd[16].gbps", 2),
    ("pread, random 4.17 MiB at QD16 (GB/s)", "ssd.pread_random_417mib_qd[16].gbps", 2),
    ("pread, shuffled pass (GB/s)", "ssd.pread_shuffled.pass1_gbps", 2),
    ("pread, the same blocks again (GB/s)", "ssd.pread_shuffled.pass2_same_blocks_gbps", 2),
    ("pread, 4 KiB p50 (ms)", "ssd.pread_4k_p50_ms", 4),
    ("MTLIO, 4.17 MiB at QD16, private (GB/s)", "ssd.mtlio.private_417mib_qd16_gbps", 2),
    ("MTLIO, first pass (GB/s)", "ssd.mtlio.ubc_pass1_gbps", 2),
    ("MTLIO, second pass (GB/s)", "ssd.mtlio.ubc_pass2_gbps", 2),
    ("GPU kept beside pread, F11 (%)", "contention.overlap_a_f11_pread_gpu_pct", 1),
    ("GPU kept beside MTLIO, F11 (%)", "contention.overlap_b_f11_mtlio_gpu_pct", 1),
    ("GPU kept beside CPU copy, F11 (%)", "contention.overlap_c_f11_cpu_gpu_pct", 1),
    ("GPU kept beside pread, BF16 (%)", "contention.overlap_d_bf16_pread_gpu_pct", 1),
    ("Wake of a waiting thread, p50 (us)", "overhead.wake_us_p50", 2),
    ("Commit and wait of an empty dispatch, p50 (us)", "overhead.sync_nop_us_p50", 1),
    ("Usable F11 expert slots", "model.budget.usable_slots", 0),
]

PROBE_AXES = (
    ("warmup", "Warm-up before the timed runs"),
    ("threadgroup", "Threads in a threadgroup"),
    ("density", "Share of exception codes"),
)


class ReportError(Exception):
    """A file that cannot be read as a Phase 0 result."""


class Result:
    def __init__(self, path, data):
        self.path = path
        self.data = data
        self.values = {}    # path -> float, every number of the file
        self.facts = {}     # path -> str or bool
        self.redacted = []  # paths whose value is the string "redacted"
        _flatten(data, "", self)

    @property
    def version(self):
        """`first` for a result of the first benchmark, which records neither a status nor a build."""
        return "current" if "build" in self.data and "status" in self.data else "first"

    @property
    def status(self):
        """A first-version file exists only for a run that finished, so it counts as ok."""
        return self.data.get("status", "ok")

    def get(self, path):
        if path in self.values:
            return self.values[path]
        return self.facts.get(path)


def _element_name(item, index, taken):
    name = None
    if isinstance(item, dict):
        for key in ELEMENT_NAMES:
            if isinstance(item.get(key), (str, int)) and not isinstance(item.get(key), bool):
                name = str(item[key])
                break
    if name is None:
        name = "#%d" % index
    unique, n = name, 1
    while unique in taken:
        n += 1
        unique = "%s#%d" % (name, n)
    taken.add(unique)
    return unique


def _flatten(node, prefix, result):
    if isinstance(node, dict):
        for key, value in node.items():
            _flatten(value, "%s.%s" % (prefix, key) if prefix else key, result)
    elif isinstance(node, list):
        if node and all(isinstance(item, dict) for item in node):
            taken = set()
            for index, item in enumerate(node):
                _flatten(item, "%s[%s]" % (prefix, _element_name(item, index, taken)), result)
        # A list of numbers holds the samples behind a value that is reported beside it.
    elif isinstance(node, bool):
        result.facts[prefix] = node
    elif isinstance(node, (int, float)):
        result.values[prefix] = float(node)
    elif node == REDACTED:
        result.redacted.append(prefix)
    elif isinstance(node, str):
        result.facts[prefix] = node
    # null: the benchmark had no value, for instance no write speed with --io-file.


def load(path):
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as err:
        raise ReportError("%s: %s" % (path, err.strerror or err))
    except ValueError as err:
        raise ReportError("%s: not JSON (%s)" % (path, err))
    if not isinstance(data, dict) or not isinstance(data.get("device"), dict):
        raise ReportError("%s: not a Phase 0 result (no device section)" % path)
    return Result(path, data)


def _stat(values):
    median = statistics.median(values)
    low, high = min(values), max(values)
    return {
        "n": len(values),
        "median": median,
        "min": low,
        "max": high,
        # How far the runs are apart, relative to their median. None when the median is 0.
        "range_pct": (high - low) / abs(median) * 100.0 if median else None,
        "values": values,
    }


def summarize(results, min_runs=MIN_RUNS):
    """Medians and ranges over the runs of one configuration.

    A failed run (a failed correctness gate, a probe kernel that differs) has no timings; it is
    listed and not counted. Every other run counts, also one that looks like an outlier.
    """
    passed = [r for r in results if r.status == "ok"]
    failed = [r.path for r in results if r.status != "ok"]
    problems = []
    if failed:
        problems.append("%d of %d runs failed" % (len(failed), len(results)))
    if len(passed) < min_runs:
        problems.append("%d runs that passed, %d are needed" % (len(passed), min_runs))

    identity = {}
    for key in IDENTITY:
        seen = []
        for r in passed:
            # A redacted field reads as None, like one the file does not have, so it does not
            # split a configuration.
            value = r.get(key)
            if value not in seen:
                seen.append(value)
        identity[key] = seen[0] if len(seen) == 1 else seen
        if len(seen) > 1:
            problems.append("the runs differ in %s: %s" % (key, ", ".join(repr(v) for v in seen)))

    keys = []
    known = set()
    for r in passed:
        for key in r.values:
            if key not in known:
                known.add(key)
                keys.append(key)
    metrics = {}
    missing = {}
    for key in keys:
        values = [r.values[key] for r in passed if key in r.values]
        metrics[key] = _stat(values)
        if len(values) < len(passed):
            missing[key] = len(values)

    redacted = sorted({path for r in passed for path in r.redacted})
    return {
        "runs": len(results),
        "runs_passed": len(passed),
        "min_runs": min_runs,
        "complete": not problems,
        "problems": problems,
        "versions": sorted({r.version for r in results}),
        "failed_runs": failed,
        "identity": identity,
        "redacted": redacted,
        "partly_missing": missing,
        "metrics": metrics,
    }


def _fmt(value, digits):
    if value is None:
        return "n/a"
    return "{:,.{d}f}".format(value, d=digits)


def _cell(stat, digits):
    """`median (min to max)`, the form of every table cell."""
    if stat is None:
        return "n/a"
    if stat["n"] == 1:
        return _fmt(stat["median"], digits)
    return "%s (%s to %s)" % (_fmt(stat["median"], digits), _fmt(stat["min"], digits), _fmt(stat["max"], digits))


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def render_markdown(groups):
    """`groups` is a list of (name, summary). One column a group, one row a key metric."""
    lines = []
    for name, summary in groups:
        state = "complete" if summary["complete"] else "NOT complete: " + "; ".join(summary["problems"])
        lines.append("- `%s`: %d runs, %d passed, %s" % (name, summary["runs"], summary["runs_passed"], state))
        if summary["redacted"]:
            lines.append("  - redacted in the files: %s" % ", ".join("`%s`" % p for p in summary["redacted"]))
    lines.append("")
    lines.append("Each cell is the median of the runs with the smallest and the largest in brackets.")
    lines.append("")

    # A group without any of the key metrics (the probe's) gets no column.
    shown = [(name, summary) for name, summary in groups
             if any(path in summary["metrics"] for _, path, _ in KEY_METRICS)]
    rows = []
    for title, path, digits in KEY_METRICS:
        cells = [_cell(summary["metrics"].get(path), digits) for _, summary in shown]
        if any(cell != "n/a" for cell in cells):
            rows.append([title] + cells)
    if rows:
        lines += _table(["Metric"] + ["`%s`" % name for name, _ in shown], rows)
        lines.append("")

    for axis, title in PROBE_AXES:
        for name, summary in groups:
            prefix = "gemv_probe.cells[%s/" % axis
            cells = []
            for key in summary["metrics"]:
                if key.startswith(prefix) and key.endswith("].speedup_vs_bf16"):
                    cells.append(key[len("gemv_probe.cells["):-len("].speedup_vs_bf16")])
            if not cells:
                continue
            lines.append("**%s, `%s`**" % (title, name))
            lines.append("")
            rows = []
            for cell in cells:
                base = "gemv_probe.cells[%s]." % cell
                get = summary["metrics"].get
                rows.append([
                    "`%s`" % cell,
                    _cell(get(base + "warmup_gpu_ms"), 1),
                    _cell(get(base + "f11_exc_pct"), 2),
                    _cell(get(base + "direct_group_pct"), 1),
                    _cell(get(base + "bf16_p50_us"), 1),
                    _cell(get(base + "f11_p50_us"), 1),
                    _cell(get(base + "speedup_vs_bf16"), 3),
                ])
            lines += _table(["Cell", "Warm-up (ms)", "Exceptions (%)", "Direct groups (%)", "BF16 (us)", "F11 (us)",
                             "BF16 / F11"], rows)
            lines.append("")
    return "\n".join(lines)


# The dispatcher's kernels of the Phase 2.7 selection, by shape of the variant benchmark.
DISPATCHER_SELECTED = {"gate_up": "dec4w_s0", "down": "dec4b_s0"}
DISPATCHER_SCALAR = "scalar_s256"


def summarize_dispatcher(paths, min_runs=MIN_RUNS):
    """Medians and ranges of the dispatcher's BF16, scalar and selected kernels.

    The files are reports of `make -C stbl/metal/compute bench` (kind `f11_variant_benchmark`),
    which runs on real expert weights. They are a separate measurement from Phase 0: other
    kernels, other weights, another way of taking samples. A value is the GPU p50 of a run, in
    microseconds per command buffer of eight projections.
    """
    reports = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except OSError as err:
            raise ReportError("%s: %s" % (path, err.strerror or err))
        except ValueError as err:
            raise ReportError("%s: not JSON (%s)" % (path, err))
        if not isinstance(data, dict) or data.get("kind") != "f11_variant_benchmark":
            raise ReportError("%s: not a report of the variant benchmark" % path)
        reports.append((path, data))

    passed = [(path, data) for path, data in reports if data.get("passed") is True]
    problems = []
    if len(passed) < len(reports):
        problems.append("%d of %d runs failed" % (len(reports) - len(passed), len(reports)))
    if len(passed) < min_runs:
        problems.append("%d runs that passed, %d are needed" % (len(passed), min_runs))
    for key in ("kernel_sha256", "expert_tag"):
        seen = sorted({str(data.get(key)) for _, data in passed})
        if len(seen) > 1:
            problems.append("the runs differ in %s: %s" % (key, ", ".join(seen)))

    shapes = {}
    for _, data in passed:
        for shape in data.get("shapes", []):
            by_name = {k.get("name"): k for k in shape.get("kernels", [])}
            wanted = (("bf16", "bf16"), ("scalar", DISPATCHER_SCALAR),
                      ("selected", DISPATCHER_SELECTED.get(shape.get("name"))))
            entry = shapes.setdefault(shape.get("name"), {"kernels": {}, "p50": {}, "ratio": {}})
            found = {}
            for role, kernel in wanted:
                p50 = by_name.get(kernel, {}).get("gpu_us", {}).get("p50")
                if isinstance(p50, (int, float)) and not isinstance(p50, bool):
                    entry["kernels"][role] = kernel
                    entry["p50"].setdefault(role, []).append(float(p50))
                    found[role] = float(p50)
            # Per run, so a run that was slow as a whole does not move the ratio; and from the
            # two values of one report, so a report without one of them shifts no other's pair.
            for role in ("scalar", "selected"):
                if "bf16" in found and found.get(role):
                    entry["ratio"].setdefault(role, []).append(found["bf16"] / found[role])
    out = {}
    for name, entry in shapes.items():
        stats = {role: _stat(values) for role, values in entry["p50"].items()}
        ratios = {role: _stat(values) for role, values in entry["ratio"].items()}
        out[name] = {"kernels": entry["kernels"], "gpu_p50_us": stats, "bf16_over_kernel": ratios}
    return {
        "runs": len(reports),
        "runs_passed": len(passed),
        "min_runs": min_runs,
        "complete": not problems,
        "problems": problems,
        "kernel_sha256": passed[0][1].get("kernel_sha256") if passed else None,
        "shapes": out,
    }


def render_dispatcher_markdown(summary):
    state = "complete" if summary["complete"] else "NOT complete: " + "; ".join(summary["problems"])
    lines = ["%d runs, %d passed, %s. GPU p50 per command buffer of eight projections, in microseconds."
             % (summary["runs"], summary["runs_passed"], state), ""]
    rows = []
    for name, shape in summary["shapes"].items():
        for role in ("bf16", "scalar", "selected"):
            if role not in shape["gpu_p50_us"]:
                continue
            rows.append([
                "%s, %s (`%s`)" % (name, role, shape["kernels"][role]),
                _cell(shape["gpu_p50_us"][role], 1),
                _cell(shape["bf16_over_kernel"].get(role), 3) if role != "bf16" else "1",
            ])
    lines += _table(["Kernel", "GPU p50 (us)", "BF16 time / kernel time"], rows)
    lines.append("")
    return "\n".join(lines)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as err:
        raise ReportError("%s: %s" % (path, err.strerror or err))
    except ValueError as err:
        raise ReportError("%s: not JSON (%s)" % (path, err))


def _sha256(path):
    """The SHA-256 of a result as the benchmark wrote it, with line feeds.

    A git checkout on Windows may hand the file out with CRLF line ends. JSON has no line end
    inside a value, so reading CRLF as LF gives back the bytes that were hashed.
    """
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()


def check_session(directory):
    """What is wrong with a session directory, as a list of sentences; empty when nothing is.

    Checked from the files alone: the manifest's hashes against the results, the summary against
    a new summary of the results, and the status against the problems.
    """
    manifest = _read_json(os.path.join(directory, "manifest.json"))
    summary = _read_json(os.path.join(directory, "summary.json"))
    if not isinstance(manifest, dict) or manifest.get("kind") != "phase0_session":
        raise ReportError("%s: not the manifest of a Phase 0 session" % os.path.join(directory, "manifest.json"))
    wrong = []

    def hashed(record):
        path = os.path.join(directory, record["file"])
        if "sha256" not in record:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                wrong.append("%s has a result the manifest does not know" % record["file"])
            return None
        if not os.path.isfile(path):
            wrong.append("%s is missing" % record["file"])
            return None
        if _sha256(path) != record["sha256"]:
            wrong.append("%s does not have the hash the manifest recorded" % record["file"])
            return None
        return path

    by_config = {}
    for record in manifest.get("runs", []):
        path = hashed(record)
        if path is not None:
            by_config.setdefault(record["configuration"], []).append(path)

    names = [c["name"] for c in manifest.get("workload", {}).get("configurations", [])]
    if sorted(summary.get("configurations", {})) != sorted(names):
        wrong.append("the summary's configurations are not the manifest's")
    for name in names:
        recorded = summary.get("configurations", {}).get(name)
        if recorded is None:
            continue
        results = []
        for path in by_config.get(name, []):
            try:
                results.append(load(path))
            except ReportError:
                pass  # counted by the runner as a run without a readable result
        # Through JSON, as the recorded summary went: tuples become lists there.
        again = json.loads(json.dumps(summarize(results)))
        for key in ("runs_passed", "identity", "redacted", "metrics"):
            if again[key] != recorded.get(key):
                wrong.append("%s: the summary's %s is not what its results give" % (name, key))
        if recorded.get("complete") and not again["complete"]:
            wrong.append("%s: the summary calls it complete, its results do not" % name)

    dispatcher_runs = manifest.get("dispatcher", {}).get("runs", [])
    if dispatcher_runs or summary.get("dispatcher"):
        paths = [path for path in [hashed(record) for record in dispatcher_runs] if path is not None]
        again = json.loads(json.dumps(summarize_dispatcher(paths)))
        if again["shapes"] != (summary.get("dispatcher") or {}).get("shapes"):
            wrong.append("dispatcher: the summary is not what its reports give")

    incomplete = [name for name in names if not summary.get("configurations", {}).get(name, {}).get("complete")]
    if manifest.get("status") == "complete" and (incomplete or manifest.get("problems")):
        wrong.append("the manifest's status is complete, but %s"
                     % ("it lists problems" if manifest.get("problems") else "%s is not" % ", ".join(incomplete)))
    if summary.get("status") != manifest.get("status"):
        wrong.append("the summary's status is not the manifest's")
    return wrong


def main(argv=None):
    ap = argparse.ArgumentParser(description="Summarize Phase 0 result files: medians and ranges per configuration.")
    ap.add_argument("--check-session", metavar="DIR", help="check a session directory against its own manifest and stop")
    ap.add_argument("--group", nargs="+", action="append", metavar="NAME FILE",
                    help="a name and the result files of one configuration; repeat for more")
    ap.add_argument("--min-runs", type=int, default=MIN_RUNS, help="runs a group needs (default %d)" % MIN_RUNS)
    ap.add_argument("--json", help="write the full summary here")
    ap.add_argument("--md", help="write the Markdown here instead of printing it")
    args = ap.parse_args(argv)

    if args.check_session:
        try:
            wrong = check_session(args.check_session)
        except ReportError as err:
            print("error: %s" % err, file=sys.stderr)
            return 2
        except (AttributeError, KeyError, TypeError) as err:
            # A manifest or a summary that is JSON but not laid out as the runner writes them.
            print("error: %s: not the files of a Phase 0 session (%s: %s)"
                  % (args.check_session, type(err).__name__, err), file=sys.stderr)
            return 2
        for sentence in wrong:
            print("WRONG: %s" % sentence)
        if not wrong:
            manifest = _read_json(os.path.join(args.check_session, "manifest.json"))
            print("%s: the results have the manifest's hashes and give the summary; status %s"
                  % (manifest.get("session"), manifest.get("status")))
        return 1 if wrong else 0
    if not args.group:
        ap.error("give --group NAME FILE... or --check-session DIR")

    groups = []
    try:
        for spec in args.group:
            if len(spec) < 2:
                ap.error("--group takes a name and at least one file")
            groups.append((spec[0], summarize([load(path) for path in spec[1:]], args.min_runs)))
    except ReportError as err:
        print("error: %s" % err, file=sys.stderr)
        return 2

    text = render_markdown(groups)
    if args.md:
        with open(args.md, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as handle:
            json.dump({name: summary for name, summary in groups}, handle, indent=2)
            handle.write("\n")
    return 0 if all(summary["complete"] for _, summary in groups) else 1


if __name__ == "__main__":
    sys.exit(main())
