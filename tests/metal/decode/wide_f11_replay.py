"""Validate one layer-prefill JSONL and stream its submission boundaries to the standalone F11 runner."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def require(ok, why):
    if not ok:
        raise ValueError(why)


def integer(value, upper, lower=1):
    require(type(value) is int and lower <= value <= upper, "count or cost out of range")
    return value


def unique(items):
    obj = dict(items)
    require(len(items) == len(obj), "duplicate key")
    return obj


def read_costs(path, output):
    """One positive integer cost per qualified dispatch, in the same units throughout a row."""
    costs = {}
    if path:
        with path.open("rb") as stream:
            raw = stream.read(4097)
        require(len(raw) <= 4096, "cost file too large")
        costs = json.loads(raw, object_pairs_hook=unique)
    require(type(costs) is dict and costs.keys() <= {"gate_up", "down"}, "invalid projection")
    for projection in ("gate_up", "down"):
        shape = costs.get(projection, {})
        require(type(shape) is dict and shape.keys() <= {"global", "window"}, "invalid binding")
        for binding in ("global", "window"):
            row = [0] * 11
            if binding in shape:
                entry = shape[binding]
                require(type(entry) is dict and entry.keys() <= {"control", "16", "32", "64"} and
                        type(entry.get("control")) is list and len(entry["control"]) == 8, "invalid dispatch costs")
                row[:8] = [integer(c, 2**31 - 1) for c in entry["control"]]
                for i, width in enumerate(("16", "32", "64"), 8):
                    if width in entry:
                        row[i] = integer(entry[width], 2**31 - 1)
            print(*row, file=output)


def extract(stream, output, *, batch_metadata=None):
    # Only the final summary grows with model size. Do not retain the
    # submissions in memory or start the runner before seeing that summary.
    digest = hashlib.sha256()
    summary = None
    jobs = runs = longest = grouped_total = submitted = 0
    batch_jobs = Counter()  # at most 64 sizes
    # A capture uses the same projection and activation modes throughout.
    modes = {(columns, packed) for columns in (False, True) for packed in (False, True)}
    for line in iter(lambda: stream.readline(4 * 1024 * 1024 + 1), b""):
        require(len(line) <= 4 * 1024 * 1024 and summary is None, "oversized or trailing record")
        digest.update(line)
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict, "invalid trace record")
        if "positions" in row:
            require(not ({"kind", "expert_runs", "expert_jobs"} & row.keys()), "invalid summary")
            summary = row
            continue
        require(type(row.get("kind")) is str, "missing submission kind")
        submitted += integer(row["dispatches"], 1 << 30)
        if "expert_runs" not in row and "expert_jobs" not in row:
            continue
        sizes = row["expert_runs"]
        count = integer(row["expert_jobs"], 64)
        require(row["kind"] == "mixed" and type(sizes) is list and 1 <= len(sizes) <= count and
                sum(integer(n, 64) for n in sizes) == count, "invalid submission runs")
        # Each routed batch includes both projections and either one
        # activation or one per rank. Grouped F11 can be off during capture.
        grouped = sum((n + 7) // 8 for n in sizes)
        dispatches = integer(row["dispatches"], 3 * count)
        modes = {(columns, packed) for columns, packed in modes
                 if dispatches == 2 * (grouped if columns else count) + (1 if packed else count)}
        require(modes, "wrong routed dispatch count")
        grouped_total += grouped
        print(count, len(sizes), *sizes, file=output)
        if batch_metadata:
            batch_metadata(row, output)
        jobs += count
        batch_jobs[count] += 1
        runs += len(sizes)
        longest = max(longest, max(sizes))

    batches = sum(batch_jobs.values())
    require(summary and batches, "need a completed layer trace with expert runs")
    n = integer(summary["positions"], 1 << 30, 9)
    integer(summary["spans"], n)
    k = integer(summary["expert_top_k"], 8)
    layers = integer(summary["expert_layers"], 1024)
    require(max(batch_jobs) <= 8 * k and longest <= n and jobs == n * k * layers and
            integer(summary["expert_run_jobs"], jobs) == jobs and integer(summary["expert_run_count"], jobs) == runs and
            integer(summary["routed_batches"], jobs) == batches, "wrong run totals")
    # The routes give the size of each expert's group in a span, apart from
    # the encoder. Only a full batch can end inside a group, at most one each.
    groups = summary["jobs_per_expert"]
    require(type(groups) is dict and all(size.isascii() and size.isdecimal() and not size.startswith("0")
                                         for size in groups), "invalid routed expert groups")
    groups = {integer(int(size), n): integer(v, jobs) for size, v in groups.items()}
    require(sum(size * v for size, v in groups.items()) == jobs and longest <= max(groups) and
            sum((size + 8 * k - 1) // (8 * k) * v for size, v in groups.items()) <= runs
            <= sum(groups.values()) + batch_jobs[8 * k], "runs disagree with the routed expert groups")
    stages = summary["stages"]
    # The stages count every submission of the call, dense ones included.
    require(type(stages) is dict and submitted == sum(integer(s["dispatches"], submitted) for s in stages.values()),
            "submissions disagree with the stage totals")
    packed = "batch_swiglu" in stages
    activation = "batch_swiglu" if packed else "rank_swiglu"
    projected = integer(stages["routed"]["dispatches"], 2 * jobs)
    require(packed != ("rank_swiglu" in stages) and
            integer(stages[activation]["dispatches"], jobs) == (batches if packed else jobs) and
            any(p == packed and projected == 2 * (grouped_total if c else jobs) for c, p in modes),
            "wrong routed stage totals")
    by_expert = summary["jobs_by_layer_expert"]
    require(type(by_expert) is list and layers * k <= len(by_expert) <= layers * 1024 and
            len(by_expert) % layers == 0, "invalid layer counts")
    experts = len(by_expert) // layers
    for i in range(0, len(by_expert), experts):
        require(sum(integer(v, n, 0) for v in by_expert[i:i + experts]) == n * k, "wrong layer job count")
    print(0, batches, runs, jobs, file=output)
    print(f"trace_sha256={digest.hexdigest()} positions={n} layers={layers} top_k={k} "
          f"submissions={batches} runs={runs} jobs={jobs}", flush=True)
    return summary, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--costs", type=Path)
    parser.add_argument("runner", nargs=4, metavar="RUNNER_OR_SHADER")
    args = parser.parse_args()
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="ascii") as workload:
            read_costs(args.costs, workload)
            with args.trace.open("rb") as stream:
                extract(stream, workload)
            workload.flush()
            return subprocess.run([*args.runner, "--replay", workload.name]).returncode
    except (KeyError, OSError, RecursionError, TypeError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
