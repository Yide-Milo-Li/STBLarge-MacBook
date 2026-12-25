"""Offline schedule and corruption tests for the diagnostic prefill trace."""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

from check_prefill_profile import trace_summary
from prefill_arms import COALESCE, SWITCHES
from prefill_attribution import CALL_TIMES, TIMES, analyze


def capture(n=11, *, chunked=False, mtp=True, parallel=False, start=2042):
    # One GDN and one QSA layer. The last three rows of the default case
    # see 2051, 2052 and 2053 keys, so only the final tile needs a split.
    pending = 3 if start else 0
    a = dict(version=1, call_id="1234", start=start, context=32768, pending=pending, pending_fold=pending,
             mtp=int(mtp), span_capacity=0 if chunked else n, reduce_rows=0 if chunked else 512,
             top_k=1, experts=1, index_budget=2048, ple_layer=0, layer_types="GQ")
    output, totals = [], Counter()
    base, size = start - pending, pending

    def add(phase, first, rows, stages, layer=-1, **extra):
        counts = dict.fromkeys(stages.split(), 1) if isinstance(stages, str) else stages
        totals.update(counts)
        output.append(dict(dict(kind=next(iter(counts)) if len(counts) == 1 else "mixed",
                                dispatches=sum(counts.values()), stage_dispatches=counts,
                                call_id=a["call_id"], seq=len(output), span_start=base, span_rows=size,
                                phase=phase, first=first, rows=rows, layer=layer,
                                layer_type="qsa" if phase == "mtp" or layer == 1 else "gdn" if layer == 0 else "none",
                                routed_layer=-1, part=0, parallel=0, fold_rows=0, retry=0,
                                encode_us=10, commit_us=1, wait_us=6, gpu_us=5, qsa_select_us=0), **extra))

    def draft(first, rows):
        if mtp and first + rows > max(1, first):
            add("mtp", max(0, first - 1), rows - int(first == 0), "mtp", 0)

    def dense(layer, p, width):
        if layer == 0:
            fold = pending if p == start else 8
            add("dense", p, width, "entry ple gdn exit router_shared" + (" fold" if not chunked or fold else ""),
                0, fold_rows=fold if chunked else 0)
            return
        front = "entry qsa" + (" routed" if chunked else "")
        if not parallel and p + width >= 2052:
            add("dense", p, width, front, 1, routed_layer=0 if chunked else -1, part=1)
            add("dense", p, width, "qsa exit router_shared", 1, part=2, qsa_select_us=1)
        else:
            # A chunked single position selects inside its encoder, without a timer.
            add("dense", p, width, front + " exit router_shared", 1, routed_layer=0 if chunked else -1,
                parallel=int(parallel), qsa_select_us=int(not parallel and (width > 1 or not chunked)))

    draft(base, size)
    blocks = [(start + i, min(8, n - i)) for i in range(0, n, 8)]
    if not chunked:
        if pending:
            add("fold", base, size, "fold")
        base, size = start, n
        for layer in (0, 1):
            for p, width in blocks:
                dense(layer, p, width)
            for p, width in blocks:
                add("experts", base, size, dict(routed=2, batch_swiglu=1), layer,
                    expert_jobs=width, expert_runs=[width], job_positions=list(range(p, p + width)),
                    retry=int(layer == 0 and p == start))
            add("reduce", base, size, dict(fused_reduce=(n + 63) // 64), layer)
    for p, width in blocks:
        if chunked:
            base, size = p, width
            dense(0, p, width)
            dense(1, p, width)
        add("head", p, width, "head vocabulary" + (" routed" if chunked else ""), routed_layer=1 if chunked else -1)
        if not chunked or p + width != start + n:
            draft(p, width)

    a["count"] = len(output)
    batches = 0 if chunked else len(blocks) * 2
    flushed = (pending + n - (blocks[-1][1] if chunked else 0)) * mtp
    groups = Counter(str(width) for _, width in blocks * 2) if chunked else {str(n): 2}
    s = dict(positions=n, tiles=len(blocks), spans=int(not chunked), retries=int(not chunked), readers=8,
             copies_bytes=512, **dict.fromkeys(CALL_TIMES, 0),
             direct_span_tiles=batches, ahead_leases=0, deferred_leases=0, routed_batches=batches,
             jobs_by_layer_expert=[n, n], jobs_per_expert=groups, attribution=a, mtp_positions=flushed,
             mtp_flush_us=100 if flushed else 0, qsa_select_us=sum(row["qsa_select_us"] for row in output),
             stages={k: dict(dispatches=v, encode_us=1) for k, v in totals.items()})
    if not chunked:
        s.update(expert_top_k=1, expert_layers=2, expert_run_count=batches, expert_run_jobs=2 * n)
    return [*output, s]


class Attribution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trace.jsonl"

    def read(self, records):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return analyze(self.path)

    def test_boundaries_and_overlapping_clocks(self):
        for chunked in (False, True):
            for n in (9, 10, 11):
                raw = capture(n, chunked=chunked)
                result = self.read(raw)
                self.assertEqual(result["totals"]["retries"], int(not chunked))
                self.assertEqual(result["totals"]["jobs"], 2 * n)
                self.assertEqual(result["mtp_flush_us"], 100)
                for table in ("by_context", "by_span", "by_layer"):
                    for key in TIMES:
                        self.assertEqual(sum(row[key] for row in result[table]), sum(row[key] for row in raw[:-1]))
                tail = [r for r in result["by_context"] if r["selection"] == "crossing"]
                self.assertEqual(sorted(r["mode"] for r in tail), ["back", "front"] if n >= 10 else [])
                self.assertTrue(all(r["first_bucket"] == 2049 and r["last_bucket"] == 4096 for r in tail))
                self.assertTrue(all(r["context_min"] == 2051 and r["context_max"] == 2042 + n for r in tail))
                self.assertTrue(any(r["crossing"] for r in result["by_context"]))
                self.assertTrue(any(r["start"] == 2039 for r in result["by_span"]))
                self.assertEqual(any(r["routed_layer"] == 0 and r["layer"] == 1 for r in result["by_layer"]), chunked)

    def test_parallel_coalesced_and_single_tail(self):
        result = self.read(capture(65, parallel=True, mtp=False))
        self.assertEqual(sum(r["submissions"] for r in result["by_context"] if r["mode"] == "parallel"), 9)
        self.assertEqual(sum(r["dispatches"] for r in result["by_layer"] if r["phase"] == "reduce"), 4)
        self.assertEqual(result["totals"]["qsa_select_us"], 0)
        self.read(capture(1, start=0, chunked=True))
        self.read(capture(17, start=0))

    def test_incomplete_and_mixed(self):
        raw = capture()
        for bad in ([], raw[:-1], raw[1:], raw + raw, raw + [raw[0]], raw[:4] + raw[5:]):
            with self.assertRaises(ValueError):
                self.read(bad)
        self.read(raw)
        data = self.path.read_bytes()
        for bad in (data[:-1], data[:-10], data.replace(b'"seq": 0', b'"seq": 0, "seq": 0')):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                analyze(self.path)

    def test_invalid_attribution(self):
        raw = capture()
        for phase, key, value in [
                ("mtp", "first", 2039), ("mtp", "layer_type", "gdn"), ("mtp", "rows", 1),
                ("dense", "layer", 1), ("dense", "call_id", "4321"), ("dense", "retry", 1),
                ("dense", "seq", 4), ("dense", "parallel", 1), ("dense", "wait_us", math.inf),
                ("dense", "gpu_us", -1), ("dense", "encode_us", True), ("dense", "first", 0),
                ("experts", "span_start", 0), ("experts", "expert_runs", [1]), ("experts", "retry", 0),
                ("experts", "job_positions", [2042] * 8), ("experts", "routed_layer", 1),
                ("reduce", "rows", 8), ("reduce", "dispatches", 2), ("head", "kind", "head")]:
            with self.subTest(phase=phase, key=key), self.assertRaises(ValueError):
                broken = deepcopy(raw)
                next(r for r in broken if r["phase"] == phase)[key] = value
                self.read(broken)

    def test_selection_time_identifies_the_path(self):
        # Below the index budget, no other field shows that QSA ran in parallel.
        for chunked in (False, True):
            raw = capture(9, chunked=chunked, parallel=True, start=1000)
            self.read(raw)
            with self.subTest(chunked=chunked), self.assertRaisesRegex(ValueError, "host QSA selection"):
                self.read([dict(r, parallel=0) if "parallel" in r else r for r in raw])
        # Move the time to a record that has none. The summary still agrees.
        for source, target in ((dict(part=2), dict(part=1)), (dict(layer=1, rows=8), dict(layer=1, rows=1))):
            raw = capture(9 if "rows" in target else 11, chunked=True)
            a, b = (next(r for r in raw if want.items() <= r.items()) for want in (source, target))
            a["qsa_select_us"], b["qsa_select_us"] = b["qsa_select_us"], a["qsa_select_us"]
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "host QSA selection"):
                self.read(raw)

    def test_host_planner_counts(self):
        for chunked in (False, True):
            trace = capture(chunked=chunked)
            self.read(trace)  # Archived captures predate both counters.
            trace[-1].update(batch_lookup_layers=0, fast_plan_layers=0 if chunked else 2)
            self.read(trace)
            for bad in (2 if chunked else 1, None, False):
                with self.subTest(chunked=chunked, bad=bad), self.assertRaises(ValueError):
                    self.read([*trace[:-1], dict(trace[-1], batch_lookup_layers=bad)])
            del trace[-1]["fast_plan_layers"]
            with self.assertRaisesRegex(ValueError, "host planner"):
                self.read(trace)

    def test_stale_summary_and_split(self):
        for key in ("retries", "tiles", "spans", "mtp_positions", "qsa_select_us", "routed_batches",
                    "expert_run_jobs", "expert_run_count", "direct_span_tiles"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = capture()
                bad[-1][key] += 1
                self.read(bad)
        for key, value in (("call_id", "9"), ("start", 0), ("count", 2), ("mtp", 0),
                           ("index_budget", 4096), ("layer_types", "QG"), ("span_capacity", 8)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = capture()
                bad[-1]["attribution"][key] = value
                self.read(bad)
        bad = capture(chunked=True)
        next(r for r in bad if r.get("part") == 2)["part"] = 1
        with self.assertRaises(ValueError):
            self.read(bad)

    def profile(self, data, seconds=1.0, settings=None):
        """Pass a capture to the session checker with the matching case, model and counters."""
        self.path.write_text("".join(json.dumps(row) + "\n" for row in data), encoding="utf-8")
        s = data[-1]
        case = dict(n=s["positions"], mtp="mtp" in s["stages"], context=32768)
        timing = [0, s["row_wait_us"], 0, s["lookup_us"] + s["route_us"] + s["qsa_select_us"], s["slot_wait_us"],
                  0, 0, s["head_scan_us"], 0]
        pf = dict(stats=dict(spans=s["spans"], span_capacity=s["positions"] * s["spans"]),
                  seconds=seconds, settings=settings or {},
                  delta=dict(main=[0, sum(s["jobs_per_expert"].values())], seconds=[t * 1e-6 for t in timing]))
        return trace_summary(self.path, case, dict(layers=2, experts=1, top_k=1, qsa_layers=1), pf, 8)

    def test_profile_identity_and_legacy_trace(self):
        raw = capture(17, start=0, chunked=True)
        self.assertEqual(self.profile(raw)["submissions"], len(raw) - 1)
        bad = deepcopy(raw)
        bad[1]["call_id"] = "5"
        with self.assertRaisesRegex(ValueError, "mixed"):
            self.profile(bad)
        bad = deepcopy(raw)
        bad[-1]["attribution"]["context"] = 16384
        with self.assertRaisesRegex(ValueError, "cold prefill"):
            self.profile(bad)
        legacy = [{k: r[k] for k in ("kind", "dispatches", "encode_us", "wait_us", "commit_us", "gpu_us")}
                  for r in raw[:-1]]
        legacy.append({k: v for k, v in raw[-1].items() if k != "attribution"})
        self.assertEqual(self.profile(legacy)["submissions"], len(raw) - 1)
        with self.assertRaisesRegex(ValueError, "attribution trace"):
            analyze(self.path)

    def test_profile_replays_the_schedule(self):
        # The profile totals still agree in every case below.
        raw = capture(17, start=0, chunked=True)
        dense = next(i for i, r in enumerate(raw) if r.get("layer") == 1)
        for i, key, value in [(dense, "layer", 0), (dense, "first", 8), (dense, "layer_type", "gdn"),
                              (dense, "stage_dispatches", {}), (dense, "retry", 1), (dense, "routed_layer", None),
                              (-1, "attribution", None), (-1, "attribution", dict(raw[-1]["attribution"], ple_layer=1))]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.profile([*raw[:i], dict(raw[i], **{key: value}), *raw[i:][1:]])
        for key in ("span_start", "phase", "qsa_select_us"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                bad = deepcopy(raw)
                del bad[dense][key]
                self.profile(bad)

    def test_reduction_width_follows_the_switch(self):
        raw = capture(65, start=0, mtp=False)
        settings = {k: "1" for k in (*SWITCHES.values(), COALESCE)}
        settings[SWITCHES["pipeline"]] = "0"
        self.assertEqual(self.profile(raw, settings=settings)["attribution"]["reduce_rows"], 512)
        for value in ("0", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "cold prefill"):
                self.profile(raw, settings=dict(settings, **{COALESCE: value}))

    def test_clocks_fit_the_call(self):
        # The submissions and other host intervals follow each other. They cannot add up to more than the call.
        steps = [k for k in TIMES if k != "gpu_us"]
        for chunked in (True, False):
            raw = capture(17, start=0, chunked=chunked)
            settings = {k: "1" for k in (*SWITCHES.values(), COALESCE)}
            settings[SWITCHES["pipeline"]] = "0"
            # An MTP flush stands for the submissions inside it.
            host = raw[-1]["mtp_flush_us"] + sum(r[k] for r in raw[:-1] if r["phase"] != "mtp" for k in steps)
            self.profile(raw, host * 1e-6, settings)
            with self.assertRaisesRegex(ValueError, "exceed the prefill call"):
                self.profile(raw, (host - 1) * 1e-6, settings)
            with self.assertRaisesRegex(ValueError, "exceed the prefill call"):
                self.profile([dict(raw[0], gpu_us=host + 1), *raw[1:]], host * 1e-6, settings)
            for key in (*CALL_TIMES, "mtp_flush_us"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "exceed the prefill call"):
                    self.profile([*raw[:-1], dict(raw[-1], **{key: raw[-1][key] + 1})], host * 1e-6, settings)

    def test_flush_covers_its_submissions(self):
        raw = capture()
        drafts = [r for r in raw if r.get("phase") == "mtp"]
        spent = sum(r[k] for r in drafts for k in ("encode_us", "commit_us", "wait_us"))
        raw[-1]["mtp_flush_us"] = spent
        self.read(raw)
        for key in ("encode_us", "commit_us", "wait_us"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "MTP flush"):
                bad = deepcopy(raw)
                next(r for r in bad if r["phase"] == "mtp")[key] += 1
                self.read(bad)



if __name__ == "__main__":
    unittest.main()
