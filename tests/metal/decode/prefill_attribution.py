"""Check one Qwen4 prefill JSONL or a trace session and group whole submissions by context."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

from draft_experiment_analysis import count, number
from prefill_arms import HOST_COUNTERS


TIMES = ("encode_us", "commit_us", "wait_us", "gpu_us", "qsa_select_us")
CALL_TIMES = ("row_wait_us", "slot_wait_us", "lookup_us", "route_us", "head_scan_us")
LIMIT = 4 * 1024 * 1024
TYPES = {"G": "gdn", "Q": "qsa"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate trace key")
    return obj


def records(stream, digest):
    for line in iter(lambda: stream.readline(LIMIT + 1), b""):
        require(len(line) <= LIMIT and line.endswith(b"\n"), "oversized or truncated line")
        digest.update(line)
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict, "expected a record")
        yield row


def tiles(base, rows, width=8):
    for offset in range(0, rows, width):
        yield base + offset, min(width, rows - offset)


class Capture:
    """Consume the schedule in decoder order, keeping only the current layer's expert coverage."""

    def __init__(self, summary, records, bucket):
        require("attribution" in summary, "need a completed attribution trace, one call per file")
        self.summary = summary
        self.meta = a = summary["attribution"]
        require(count(a["version"]) == 1 and re.fullmatch(r"[0-9]{1,20}", a["call_id"]), "invalid trace identity")
        self.n = count(summary["positions"], 1, 1 << 30)
        self.start = count(a["start"], 0, count(a["context"], 1) - self.n)
        self.pending = count(a["pending"], 0, min(8, self.start))
        self.fold = count(a["pending_fold"], 0, self.pending)
        require(self.fold in (0, self.pending), "invalid pending fold")
        self.capacity = count(a["span_capacity"], 0, self.n)
        self.width = count(a["reduce_rows"])
        if self.capacity:
            require(self.width in (64, 512) and self.capacity > 8 and
                    (self.capacity == self.n or self.capacity % 8 == 0), "invalid reduction or span width")
        else:
            require(self.width == 0, "chunked call has a layer reduction width")
        self.types = a["layer_types"]
        require(re.fullmatch("[GQ]{1,1024}", self.types), "invalid layer types")
        self.ple = count(a["ple_layer"], 0, len(self.types) - 1)
        self.experts = count(a["experts"], 1, 1024)
        self.k = count(a["top_k"], 1, min(self.experts, 8))
        # qsa_selects counts complete four-key groups, including the new key.
        budget = count(a["index_budget"], 4)
        require(budget % 4 == 0, "invalid QSA index budget")
        self.select_context = budget + 4
        self.parallel = None
        self.mtp = count(a["mtp"], 0, 1)
        self.bucket = count(bucket, 1)
        self.records = records
        self.row = next(records)
        self.totals, self.stages = Counter(), Counter()
        self.contexts, self.layers, self.spans = (defaultdict(Counter) for _ in range(3))
        self.projections = {"scalar", "grouped"}
        self.batches = self.runs = self.flushed = 0

    def take(self, phase, first, rows, stages, *, layer=-1, routed=-1, part=0, parallel=0, fold=0):
        row, seq = self.row, self.totals["submissions"]
        layer_type = "qsa" if phase == "mtp" else TYPES[self.types[layer]] if layer >= 0 else "none"
        expected = dict(call_id=self.meta["call_id"], seq=seq, span_start=self.base, span_rows=self.size,
                        phase=phase, first=first, rows=rows, layer=layer, layer_type=layer_type,
                        routed_layer=routed, part=part, parallel=parallel, fold_rows=fold)
        for key, value in expected.items():
            require(type(row.get(key)) is type(value) and row[key] == value, f"submission {seq}: wrong {key}")
        counts = row["stage_dispatches"]
        kind = "mixed" if len(stages) > 1 else next(iter(stages))
        require(type(counts) is dict and counts.keys() == stages and row["kind"] == kind and
                sum(count(n, 1) for n in counts.values()) == count(row["dispatches"], 1),
                f"submission {seq}: wrong stages or dispatches")
        require(not count(row["retry"], 0, 1) or "routed" in stages, "retry without a lease")
        # The host selects before a whole tile or between the halves of a split.
        # A chunked single position does it inside the encoder, without a timer.
        selects = (phase == "dense" and layer_type == "qsa" and part != 1 and not parallel and
                   (part == 2 or rows > 1 or self.capacity > 0))
        require(bool(row["qsa_select_us"]) == selects, "wrong host QSA selection")
        values = dict(submissions=1, dispatches=row["dispatches"], retries=row["retry"],
                      **{key: number(row[key]) for key in TIMES})
        # Bucket by inclusive causal lengths. Keep work crossing a boundary together,
        # including a preceding fold, sparse jobs and MTP's own anchor positions.
        lo, hi = first - fold + 1, first + rows
        if phase == "experts":
            positions = row["job_positions"]
            lo, hi = min(positions) + 1, max(positions) + 1
            values["jobs"] = len(positions)
        else:
            require(not {"expert_jobs", "expert_runs", "job_positions"} & row.keys(), "unexpected expert runs")
            if routed >= 0:
                values["jobs"] = rows * self.k
        left, right = (lo - 1) // self.bucket, (hi - 1) // self.bucket
        mode = ("whole", "front", "back")[part] if not parallel else "parallel"
        selection = "none"
        if phase == "dense" and layer_type == "qsa":
            selection = ("before" if first + rows < self.select_context else
                         "after" if first + 1 >= self.select_context else "crossing")
        label = (phase, layer_type, kind, mode, selection, TYPES[self.types[routed]] if routed >= 0 else "none",
                 bool(fold))
        context = self.contexts[left, right, *label]
        context["context_min"] = min(context.get("context_min", lo), lo)
        context["context_max"] = max(context.get("context_max", hi), hi)
        for group in (self.totals, context, self.layers[layer, routed, *label],
                      self.spans[self.base, self.size, phase]):
            group.update(values)
        self.stages.update(counts)
        self.row = next(self.records)
        return counts

    def dense(self, layer, first, rows, fold=0):
        body = TYPES[self.types[layer]]
        end = first + rows
        parallel = count(self.row["parallel"], 0, 1)
        # Both ends must fit parallel_qsa_position. The workspace is fixed at open.
        if body == "qsa" and first >= 256 and end <= 256 * 128:
            if self.parallel is None:
                self.parallel = parallel
            require(parallel == self.parallel, "changed parallel QSA path")
        else:
            require(not parallel, "invalid parallel QSA")
        split = body == "qsa" and end >= self.select_context and not parallel
        routed = layer - 1 if not self.capacity else -1
        stages = {"entry", body}
        if layer == self.ple:
            stages.add("ple")
        if routed >= 0:
            stages.add("routed")
        if (fold and "G" in self.types) or (self.capacity and body == "gdn"):
            stages.add("fold")
        exit_stages = {"exit", "router_shared"}
        if not split:
            stages.update(exit_stages)
        self.take("dense", first, rows, stages, layer=layer, routed=routed, part=int(split),
                  parallel=parallel, fold=fold)
        if split:
            self.take("dense", first, rows, exit_stages | {"qsa"}, layer=layer, part=2)

    def routed(self, layer):
        coverage = Counter()
        packed = "batch_swiglu" in self.summary["stages"]
        activation = "batch_swiglu" if packed else "rank_swiglu"
        while self.row.get("phase") == "experts":
            row = self.row
            jobs = count(row["expert_jobs"], 1, 8 * self.k)
            positions, runs = row["job_positions"], row["expert_runs"]
            require(type(positions) is list and len(positions) == jobs and type(runs) is list and
                    sum(count(n, 1, jobs) for n in runs) == jobs, "wrong expert batch")
            coverage.update(count(p, self.base, self.base + self.size - 1) for p in positions)
            offset = 0
            for length in runs:
                group = positions[offset:offset + length]
                require(group == sorted(set(group)), "reordered or repeated positions in an expert run")
                offset += length
            counts = self.take("experts", self.base, self.size, {"routed", activation}, layer=layer)
            if counts["routed"] != 2 * jobs:
                self.projections.discard("scalar")
            if counts["routed"] != 2 * sum((n + 7) // 8 for n in runs):
                self.projections.discard("grouped")
            require(self.projections and counts[activation] == (1 if packed else jobs), "wrong expert dispatches")
            self.batches += 1
            self.runs += len(runs)
        require(len(coverage) == self.size and set(coverage.values()) == {self.k}, "incomplete routed positions")
        fused = "fused_reduce" in self.summary["stages"]
        stage = "fused_reduce" if fused else "reduce"
        require(fused or self.width == 64, "coalescing without fusion")
        for first, rows in tiles(self.base, self.size, self.width):
            counts = self.take("reduce", first, rows, {stage}, layer=layer)
            require(counts[stage] == ((rows + 63) // 64 if fused else 2 * rows), "wrong reduction dispatches")

    def flush(self, first, rows):
        if not self.mtp:
            return
        self.flushed += rows
        # Token zero establishes the carry and has no preceding hidden row.
        # A hint may leave the final successor for a separate scalar projection.
        p, end = max(1, first), first + rows
        while p < end:
            n = count(self.row["rows"], 1, end - p)
            part = count(self.row["part"], 0, 1)
            require(not part or (n == 1 and p >= self.select_context), "invalid MTP split")
            self.take("mtp", p - 1, n, {"mtp"}, layer=0, part=part)
            if part:
                self.take("mtp", p - 1, n, {"mtp"}, layer=0, part=2)
            p += n

    def head(self, first, rows):
        routed = -1 if self.capacity else len(self.types) - 1
        stages = {"head"} if self.capacity else {"head", "routed"}
        if "vocabulary" in self.row["stage_dispatches"]:
            stages.add("vocabulary")
        self.take("head", first, rows, stages, routed=routed)
        if "vocabulary" not in stages:
            require(self.n >= 64 and first + rows < self.start + self.n, "missing vocabulary projection")
            if self.row.get("kind") == "vocabulary":
                self.take("head", first, rows, {"vocabulary"})

    def run(self):
        self.base, self.size = self.start - self.pending, self.pending
        self.flush(self.base, self.size)
        if self.capacity and self.fold and "G" in self.types:
            self.take("fold", self.base, self.size, {"fold"})
        for self.base, self.size in tiles(self.start, self.n, self.capacity or 8):
            for layer in range(len(self.types)):
                for first, rows in tiles(self.base, self.size):
                    self.dense(layer, first, rows, self.fold if not self.capacity and not layer else 0)
                if self.capacity:
                    self.routed(layer)
            for first, rows in tiles(self.base, self.size):
                self.head(first, rows)
                if self.capacity or first + rows < self.start + self.n:
                    self.flush(first, rows)
            self.fold = self.size
        require(self.row == self.summary and next(self.records, None) is None, "unexpected or trailing record")
        self.check_totals()
        labels = ("phase", "layer_type", "kind", "mode", "selection", "routed_type", "previous_fold")
        return dict(attribution=self.meta, positions=self.n, path="layer" if self.capacity else "chunked",
                    bucket_size=self.bucket, totals=dict(self.totals), mtp_flush_us=self.summary["mtp_flush_us"],
                    call_host={key: number(self.summary[key]) for key in CALL_TIMES},
                    stage_dispatches=dict(self.stages),
                    by_context=[dict(first_bucket=lo * self.bucket + 1, last_bucket=(hi + 1) * self.bucket,
                                     crossing=lo != hi, **dict(zip(labels, key)), **v)
                                for (lo, hi, *key), v in sorted(self.contexts.items())],
                    by_layer=[dict(layer=layer, routed_layer=routed, **dict(zip(labels, key)), **v)
                              for (layer, routed, *key), v in sorted(self.layers.items())],
                    by_span=[dict(start=start, rows=n, phase=phase, **v)
                             for (start, n, phase), v in sorted(self.spans.items())])

    def check_totals(self):
        s, a, totals = self.summary, self.meta, self.totals
        spans = (self.n + self.capacity - 1) // self.capacity if self.capacity else 0
        tiles = (self.n + 7) // 8
        jobs = self.k * self.n * len(self.types)
        count(s["readers"], 1)
        count(s["copies_bytes"], 1, 2**64 - 1)
        for key in TIMES:
            number(totals[key])
        require(count(a["count"], 1) == totals["submissions"] and count(s["retries"]) == totals["retries"] and
                count(s["spans"]) == spans and count(s["tiles"]) == tiles and count(s["routed_batches"]) == self.batches
                and count(s["direct_span_tiles"]) in (0, tiles * len(self.types) if spans else 0), "stale counters")
        require(count(s["ahead_leases"]) + count(s["deferred_leases"]) < max(1, self.batches), "stale lease counts")
        if HOST_COUNTERS.keys() & s.keys():
            require(all(key in s and count(s[key]) in (0, spans * len(self.types)) for key in HOST_COUNTERS),
                    "incomplete host planner counters")
        if spans:
            require(count(s["expert_top_k"]) == self.k and count(s["expert_layers"]) == len(self.types) and
                    count(s["expert_run_count"]) == self.runs and count(s["expert_run_jobs"]) == jobs,
                    "wrong routed totals")
        else:
            require(not {"expert_top_k", "expert_layers", "expert_run_count", "expert_run_jobs"} & s.keys(),
                    "layer runs in a chunked trace")
        per_expert = s["jobs_by_layer_expert"]
        groups = s["jobs_per_expert"]
        require(type(per_expert) is list and len(per_expert) == self.experts * len(self.types) and
                all(sum(count(x, 0, self.n) for x in per_expert[i:i + self.experts]) == self.n * self.k
                    for i in range(0, len(per_expert), self.experts)), "wrong layer jobs")
        require(type(groups) is dict and all(re.fullmatch("[1-9][0-9]*", k) for k in groups) and
                sum(count(int(k), 1, self.capacity or 8) * count(n, 1) for k, n in groups.items()) ==
                totals["jobs"] == jobs, "wrong expert histogram")
        flush = number(s["mtp_flush_us"])
        require(count(s["mtp_positions"]) == self.flushed and bool(flush) == bool(self.flushed), "wrong MTP coverage")
        drafts = sum(group[key] for (_, _, phase), group in self.spans.items() if phase == "mtp"
                     for key in ("encode_us", "commit_us", "wait_us"))
        require(drafts <= flush * (1 + 1e-6), "submissions exceed the MTP flush")
        require({k: count(v["dispatches"], 1) for k, v in s["stages"].items()} == self.stages and
                sum(number(v["encode_us"]) for v in s["stages"].values()) <= totals["encode_us"] * (1 + 1e-6) and
                math.isclose(number(s["qsa_select_us"]), totals["qsa_select_us"], rel_tol=1e-7, abs_tol=1e-5),
                "stale stage totals")


def analyze(path, bucket=2048):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        # The schedule and model dimensions live in the final line. Bound the
        # read independently of the number of submissions in a long capture.
        size = stream.seek(0, 2)
        stream.seek(max(0, size - LIMIT - 1))
        lines = stream.read().splitlines()
        require(lines, "empty trace")
        summary = json.loads(lines[-1], object_pairs_hook=unique)
        require(type(summary) is dict and "kind" not in summary, "missing trace summary")
        stream.seek(0)
        try:
            result = Capture(summary, records(stream, digest), bucket).run()
        except (KeyError, TypeError, AttributeError, StopIteration, OverflowError) as exc:
            raise ValueError(f"incomplete or malformed trace: {exc}") from exc
    return dict(trace_sha256=digest.hexdigest(), **result)


def session(path, bucket):
    from check_prefill_profile import check
    from prefill_cases import labels
    from run_suite_session import load

    report = check(path)
    require(report["label"] in ("trace", "mock trace"), "expected a trace session")
    attempts = load(path / "attempts.json")
    calls, seen = [], set()
    for i, attempt in enumerate(attempts):
        result = analyze(path / f"{i:03}.jsonl", bucket)
        identity = result["attribution"]["call_id"]
        require(identity not in seen and result["trace_sha256"] == attempt["jsonl"], "reused call or changed file")
        seen.add(identity)
        calls.append(dict(job=attempt["job"], **result))
    return dict(session=report["session"], label=report["label"],
                arms=report.get("arms") or labels(report["switch"]), calls=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--bucket-size", type=int, default=2048)
    args = parser.parse_args()
    try:
        reader = session if args.path.is_dir() else analyze
        print(json.dumps(reader(args.path, args.bucket_size), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
