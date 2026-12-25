"""Adversarial checks for explicit prefill comparisons. No device or checkpoint needed."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import capacity_probe
import capacity_scan
import check_prefill_profile as checker
import prefill_arms as arms
import prefill_cases as cases
import prefill_compare as compare
import prefill_latency_evidence as latency
import prefill_profile
import run_decode_capacity
import run_suite_session as suite
import test_capacity_scan as scan_fixture
import test_prefill_profile as fixture

ALL = "batch-swiglu+pipeline+fused-reduce+direct-span"
BASE = "batch-swiglu+pipeline+fused-reduce"
PAIR = dict(A=BASE, B=ALL)
BUDGET = 64 << 20


def write_trace(path, pf, check_groups):
    # Two mixed submissions suffice to exercise the stage and lease checks.
    stages = {k: dict(encode_us=1, dispatches=1) for k in
              ("routed", "head", "vocabulary", "router_shared", "gdn", "qsa", "ple")}
    stages["batch_swiglu"] = dict(encode_us=1, dispatches=2)
    n = pf["pos"]
    capacity = pf["stats"]["span_capacity"]
    rows = [min(capacity, n - first) for first in range(0, n, capacity)]
    stages["fused_reduce"] = dict(encode_us=1, dispatches=40 * sum((r + 63) // 64 for r in rows))
    submit = dict(kind="mixed", encode_us=8, gpu_us=5, commit_us=1, wait_us=3)
    reductions = []
    if check_groups:
        width = 8 if pf["settings"].get(arms.COALESCE) == "1" else 1
        for length in rows:
            launches = (length + 63) // 64
            batches = [dict(submit, kind="fused_reduce", dispatches=min(width, launches - start))
                       for start in range(0, launches, width)]
            reductions.extend(batches * 40)
    split = sum(s["dispatches"] for s in stages.values()) - 5 - sum(r["dispatches"] for r in reductions)
    lookups = sum(pf["delta"]["main"])
    group, extra = divmod(n * 40 * 8, lookups)
    summary = dict(positions=n, readers=8, spans=pf["stats"]["spans"], tiles=n // 8,
                   direct_span_tiles=40 * (n // 8) * int(pf["settings"]["STBL_METAL_PREFILL_DIRECT_SPAN"]),
                   retries=0, copies_bytes=1024,
                   jobs_by_layer_expert=[n // 32] * (40 * 256),
                   jobs_per_expert={str(group): lookups - extra, str(group + 1): extra}, stages=stages,
                   lookup_us=31250, route_us=0, qsa_select_us=0, row_wait_us=0, slot_wait_us=0, head_scan_us=0,
                   mtp_flush_us=0, mtp_positions=0, routed_batches=2, ahead_leases=1, deferred_leases=0)
    path.write_text("".join(json.dumps(row) + "\n" for row in
                            (dict(submit, dispatches=5), dict(submit, dispatches=split), *reductions, summary)))


def session(path, mode, key, companion=fixture.HASH, pair=PAIR, tiles=None):
    path.mkdir(exist_ok=True)
    seed = fixture.Profile()
    seed.out = path
    attempts = seed.create(mode=mode, session=key, switch="pipeline", tiles=tiles)
    manifest = suite.load(path / "manifest.json")
    manifest["plan"].update(switch=None, arms=pair)
    if mode == "trace":
        manifest["build"]["library"] = "f" * 64
        manifest.update(timing_library=companion, direct_span_counter=True)
    suite.write(path / "manifest.json", manifest)
    for i, row in enumerate(attempts):
        raw = path / f"{i:03}.json"
        data = suite.load(raw)
        arm, case = row["job"]["arm"], row["job"]["case"]
        data["manifest"] = row["manifest"] = suite.digest(manifest)
        row["verified_build"] = suite.digest(manifest["build"])
        if mode == "parity":
            records = data["parity"]
            records[2:2] = deepcopy(records[2:])
            for j, record in enumerate(records):
                record["arm"] = ("control", "A", "B")[j // 2]
                record["prefill"]["settings"] = cases.settings(case, record["arm"], pair, row["job"])
        else:
            data["prefill"]["settings"] = cases.settings(case, arm, pair, row["job"])
            if mode == "trace":
                trace = raw.with_suffix(".jsonl")
                write_trace(trace, data["prefill"], "coalesce-reduce" in arms.switches(pair["B"]))
                row["jsonl"] = suite.sha256_file(trace)
        suite.write(raw, data)
        row["json"] = suite.sha256_file(raw)
    suite.write(path / "attempts.json", attempts)


class Combinations(unittest.TestCase):
    def test_fused_shader_identity(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            session(directory, "time", "a")
            path = directory / "manifest.json"
            manifest = suite.load(path)
            del manifest["build"]["shaders"]["kernels_qwen4_prefill_reduce.metal"]
            checker.validate_build(manifest["build"], "pipeline")
            suite.write(path, manifest)
            with self.assertRaisesRegex(ValueError, "missing fused reduction shader"):
                checker.check(directory)

    def test_bf16_trace_must_match_timing(self):
        with TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / k for k in "abcd"]
            for path, mode in zip(dirs, ("time", "time", "parity", "trace")):
                session(path, mode, path.name, tiles=False)
            self.assertIs(compare.compare_profile(*dirs)["bf16_tiles_requested"], False)
            session(dirs[-1], "trace", "d", tiles=True)
            with self.assertRaisesRegex(ValueError, "BF16"):
                compare.compare_profile(*dirs)

    def test_joined_profile(self):
        with TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / k for k in "abcd"]
            for path, mode in zip(dirs, ("time", "time", "parity", "trace")):
                session(path, mode, path.name)
            result = compare.compare_profile(*dirs)
            self.assertEqual(result["plan"]["arms"], PAIR)
            self.assertEqual(result["activation"], "diagnostic build only")
            case, = result["results"]
            self.assertIsNone(case["comparison"]["meets_15_percent"])
            self.assertEqual(len(case["comparison"]["gains"]), 4)
            diag = case["diagnostics"]["B"]
            self.assertEqual(diag["gpu_us_by_kind"], {"mixed": 10})
            self.assertEqual(diag["exposed_us"]["wait_us"], 6)
            self.assertEqual(diag["counts"]["direct_span_tiles"], 20480)
            self.assertEqual(case["change_B_minus_A_us"]["slot_wait_us"], 0)
            # The live and restored calls of one arm must report the same spans.
            raw, attempts = dirs[2] / "000.json", dirs[2] / "attempts.json"
            data, rows = suite.load(raw), suite.load(attempts)
            data["parity"][2]["prefill"]["stats"]["span_bytes"] -= 1
            suite.write(raw, data)
            rows[0]["json"] = suite.sha256_file(raw)
            suite.write(attempts, rows)
            with self.assertRaisesRegex(ValueError, "live and restored"):
                compare.compare_profile(*dirs)
            session(dirs[2], "parity", "c")
            manifest = suite.load(dirs[0] / "manifest.json")
            candidate = dict(build=manifest["build"], revision=manifest["host"]["revision"], bf16_tiles_requested=None,
                             runs=[dict(host=manifest["host"], host_end=manifest["host"])])
            del candidate["build"]["tokenizer"]
            candidate["ctx"] = 8192
            link = dict(arms=PAIR, cache=dict(slots=4608, parallel_crc=0))
            compare.match_profile(dirs[0], link, candidate, BUDGET)
            self.assertEqual(link["profile_session"], "a" * 32)
            # The app opens zero slots. Without a profile case at its context, the recorded policy still applies.
            for ctx, slots, crc, ok in ((8192, 5120, 1, False), (8192, 4608, 1, False), (16384, 4608, 0, True),
                                        (16385, 3840, 0, True), (32768, 4096, 0, False), (65536, 3840, 0, True)):
                app = dict(candidate, ctx=ctx), dict(arms=PAIR, cache=dict(slots=slots, parallel_crc=crc))
                if ok:
                    compare.match_profile(dirs[0], app[1], app[0], BUDGET)
                else:
                    with self.assertRaisesRegex(ValueError, "application slots or CRC"):
                        compare.match_profile(dirs[0], app[1], app[0], BUDGET)
            candidate["runs"].append(dict(host=manifest["host"], host_end=dict(manifest["host"], machine="other")))
            with self.assertRaisesRegex(ValueError, "application host"):
                compare.match_profile(dirs[0], link, candidate, BUDGET)
            candidate["runs"].pop()
            scan = dict(build=candidate["build"], physical_bytes=48 << 30, model=manifest["model"],
                        chip="Apple M5 Pro", schema_version=5, bf16_tiles_requested=None)
            observation = dict(arms=PAIR, context=8192, capacity=4608, runs={"A": [dict(prefill=fixture.OPENED)]})
            compare.match_profile(dirs[0], observation, scan, BUDGET)
            self.assertEqual(observation["profile_schema"], cases.SCHEMA)
            for changed in (dict(scan, schema_version=3), dict(scan, chip="Other")):
                with self.assertRaisesRegex(ValueError, "capacity"):
                    compare.match_profile(dirs[0], observation, changed, BUDGET)
            with self.assertRaisesRegex(ValueError, "capacity context"):
                compare.match_profile(dirs[0], dict(observation, context=32768), scan, BUDGET)
            candidate["build"]["library"] = "2" * 64
            with self.assertRaisesRegex(ValueError, "profile build"):
                compare.match_profile(dirs[0], link, candidate, BUDGET)
            attempts = dirs[3] / "attempts.json"
            rows = suite.load(attempts)
            rows[0]["health"]["busy"] = ["other benchmark"]
            suite.write(attempts, rows)
            with self.assertRaisesRegex(ValueError, "flagged"):
                compare.compare_profile(*dirs)
            session(dirs[3], "trace", "d", companion="2" * 64)
            with self.assertRaisesRegex(ValueError, "experiment changed"):
                compare.compare_profile(*dirs)

    def test_matrix(self):
        cmd = [sys.executable, "-B", compare.__file__, "matrix"]
        pinned = json.loads(subprocess.check_output([*cmd, "--bf16-tiles", "1"]))
        self.assertIs(pinned["bf16_tiles_requested"], True)
        flags = [row["profile"] for row in pinned["pairs"]]
        flags.extend(args for arm in pinned["arms"].values() for args in arm.values())
        for args in flags:
            self.assertEqual(args[args.index("--bf16-tiles") + 1], "1")
        default = json.loads(subprocess.check_output(cmd))
        self.assertEqual(default, arms.matrix("pipeline", 64))
        self.assertEqual(set(default["arms"]), {"chunked", "layer", "pipeline"})
        matrix = arms.matrix(ALL, 64)
        self.assertEqual(json.loads(subprocess.check_output([*cmd, "--arm", ALL])), matrix)
        self.assertEqual(len(matrix["arms"]), 17)
        self.assertEqual(len(matrix["pairs"]), 59)
        edges = {(p["A"], p["B"]) for p in matrix["pairs"]}
        self.assertEqual(len(edges), 59)
        for a in ("chunked", "layer", BASE, "pipeline+fused-reduce+direct-span"):
            self.assertIn((a, ALL), edges)
        self.assertEqual(arms.canonical("pipeline+batch-swiglu"), "batch-swiglu+pipeline")
        for name in ("", "layer+pipeline", "pipeline+", "pipeline+pipeline", "missing"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                arms.canonical(name)
        for a, b in (("layer", "layer"), ("pipeline", "chunked"), ("pipeline", "batch-swiglu"), ("pipeline", ALL)):
            with self.assertRaises(ValueError):
                arms.pair(a, b)
        for mode, order in (("trace", "AB"), ("time", "ABBA"), ("parity", "P")):
            jobs = cases.schedule(dict(mode=mode, switch=None, arms=PAIR, mib=64, matrix="screen"))
            self.assertEqual("".join(job["arm"] for job in jobs), order)
        for switch, matrix in (("pipeline", "screen"), (None, "budgets")):
            with self.assertRaises(ValueError):
                cases.schedule(dict(mode="time", switch=switch, arms=PAIR, mib=64, matrix=matrix))

    def test_coalesced_arms(self):
        name = "fused-reduce+coalesce-reduce"
        for bad in ("coalesce-reduce", "pipeline+coalesce-reduce", "fused-reduce+coalesce-reduce=1"):
            with self.assertRaises(ValueError):
                arms.canonical(bad)
        pair = arms.pair("fused-reduce", name)
        case = dict(mode="trace", matrix="smoke", mib=64, switch=None, arms=pair)
        jobs = cases.schedule(case)
        self.assertEqual([(j["case"]["n"], j["case"]["context"]) for j in jobs], [(65, 128)] * 4)
        self.assertEqual(cases.cases("smoke", 64)[0]["n"], 17)
        for job in jobs:
            env = prefill_profile.environment(job, pair, True, None)
            self.assertEqual(env.get("STBL_METAL_PREFILL_COALESCE_REDUCE"), "1" if job["arm"] == "B" else None)
            self.assertEqual(arms.observed_settings(env), arms.arm_settings(pair[job["arm"]], BUDGET))
        matrix = arms.matrix(name, 64)
        self.assertEqual(set(matrix["arms"]), {"chunked", "layer", "fused-reduce", name})
        self.assertTrue(all(r["A"] in matrix["arms"] and r["B"] in matrix["arms"] for r in matrix["pairs"]))
        self.assertIn(("fused-reduce", name), [(r["A"], r["B"]) for r in matrix["pairs"]])

    def test_coalesced_submission_boundaries(self):
        # Two 520-row spans, then 65 rows. Neither layers nor spans can share a submission.
        rows = [520, 520, 65]
        expected = [8, 1, 8, 1] * 2 + [2, 2]
        checker.fused_submissions(rows, 2, True, expected)
        checker.fused_submissions(rows, 2, False, [1] * sum(expected))
        for bad in ([], [1] * sum(expected), [7, 2] + expected[2:], [8, 1] * 4 + [4]):
            with self.assertRaisesRegex(ValueError, "submission"):
                checker.fused_submissions(rows, 2, True, bad)
        with self.assertRaisesRegex(ValueError, "submission"):
            checker.fused_submissions(rows, 2, False, expected)
        with self.assertRaisesRegex(ValueError, "64"):
            checker.fused_submissions([64, 1], 2, True, [1] * 4)

    def test_coalesced_capture(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            session(directory, "trace", "a", pair=arms.pair(ALL, ALL + "+coalesce-reduce"))
            a, b = checker.check(directory)["results"][0]["runs"]
            self.assertEqual(a["trace"]["submissions_by_kind"]["fused_reduce"], 2760)
            self.assertEqual(b["trace"]["submissions_by_kind"]["fused_reduce"], 440)
            # Preserve the total number of dispatches but change the submission boundaries.
            path = directory / "001.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[2]["dispatches"] -= 1
            rows[3]["dispatches"] += 1
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            attempts = suite.load(directory / "attempts.json")
            attempts[1]["jsonl"] = suite.sha256_file(path)
            suite.write(directory / "attempts.json", attempts)
            with self.assertRaisesRegex(ValueError, "submission boundaries"):
                checker.check(directory)

    def test_span_limits(self):
        cap = "STBL_METAL_PREFILL_SPAN_CAP"
        tail = "STBL_METAL_PREFILL_SHORT_TAIL"
        name = "batch-swiglu+span-cap=776+short-tail=64"
        self.assertEqual(arms.canonical("short-tail=64+span-cap=776+batch-swiglu"), name)
        for bad in ("span-cap", "span-cap=0", "short-tail=01", "span-cap=4294967296", "short-tail=-1",
                    "span-cap=1_000", "span-cap=64+span-cap=16", "short-tail=1+short-tail=1", "pipeline=1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                arms.canonical(bad)
        self.assertEqual(arms.canonical("short-tail=4294967295"), "short-tail=4294967295")
        with self.assertRaises(ValueError):
            arms.pair("span-cap=776", "batch-swiglu+span-cap=1080")
        pair = arms.pair("batch-swiglu+span-cap=776", name)
        case = cases.cases("screen", 64)[0]
        with patch.dict(os.environ, {cap: "128", tail: "12"}):
            for arm, expected in (("P", {}), ("control", {}), ("A", {cap: "776"}), ("B", {cap: "776", tail: "64"})):
                env = prefill_profile.environment(dict(case=case, arm=arm), pair, False, None)
                self.assertEqual({k: env[k] for k in (cap, tail) if k in env}, expected)
                settings = arms.arm_settings(pair.get(arm, "chunked"), BUDGET if arm in pair else 0)
                self.assertEqual(arms.observed_settings(env), settings)
        with TemporaryDirectory() as tmp:
            lib = Path(tmp) / "library"
            lib.write_text(" ".join([*arms.SWITCHES.values(), cap]))
            with self.assertRaisesRegex(ValueError, "short-tail"):
                arms.check_library(lib, name)
        for row in arms.matrix(name, 64)["pairs"]:
            self.assertEqual(arms.pair(row["A"], row["B"]), {k: row[k] for k in "AB"})

    def test_span_evidence(self):
        def check(n, capacity, name):
            stats = dict(span_capacity=capacity, spans=(n + capacity - 1) // capacity,
                         span_bytes=123456, slots=4608, parallel_crc=0)
            capacity_probe.validate_prefill(stats, n, 4608, BUDGET, arms.arm_settings(name, BUDGET))

        check(4096, 776, "batch-swiglu+span-cap=776")
        check(4096, 1016, "batch-swiglu+short-tail=64")
        check(33, 16, "span-cap=24+short-tail=1")
        check(128, 128, "short-tail=1")  # No tile-aligned split leaves a single position.
        check(16, 16, "short-tail=8")  # An eight-position span would force chunked prefill.
        with self.assertRaisesRegex(ValueError, "span cap"):
            check(4096, 1080, "batch-swiglu+span-cap=776")
        with self.assertRaisesRegex(ValueError, "tail"):
            check(4096, 1080, "batch-swiglu+short-tail=64")

    def test_profile_rejects_ignored_span_cap(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            session(path, "time", "a", pair=arms.pair(BASE, BASE + "+span-cap=16"))
            with self.assertRaisesRegex(ValueError, "span cap"):
                checker.check(path)

    def test_no_ambient_settings(self):
        case = cases.cases("screen", 64)[0]
        inherited = dict.fromkeys((*arms.SWITCHES.values(), *arms.OPTIONS.values()), "1")
        with patch.dict(os.environ, inherited, STBL_METAL_PREFILL_TRACE_FILE="old"):
            for arm in ("A", "B", "control"):
                env = prefill_profile.environment(dict(case=case, arm=arm), PAIR, False, None)
                name = PAIR.get(arm, "chunked")
                self.assertEqual(arms.observed_settings(env), arms.arm_settings(name, 0 if arm == "control" else BUDGET))
                self.assertNotIn("STBL_METAL_PREFILL_TRACE_FILE", env)
        with TemporaryDirectory() as tmp:
            lib = Path(tmp) / "library"
            lib.write_text(" ".join(list(arms.SWITCHES.values())[:2]))
            self.assertFalse(arms.check_library(lib, "batch-swiglu+pipeline"))
            with self.assertRaisesRegex(ValueError, "fused-reduce"):
                arms.check_library(lib, ALL)

    def test_parity_opens_with_the_reduction_shader(self):
        # The engine loads the fused shader only if stbl_open sees the switch, and refuses to enable it later.
        case = cases.cases("screen", 64)[0]
        fused = arms.SWITCHES["fused-reduce"]
        pairs = [dict(A=p["A"], B=p["B"]) for p in arms.matrix(ALL, 64)["pairs"]]
        for selected in [None, *arms.SWITCHES, *pairs]:
            with self.subTest(selected=selected):
                opened = prefill_profile.environment(dict(case=case, arm="P"), selected, False, None)
                calls = [cases.settings(case, arm, selected) for arm in ("control", "A", "B")]
                needed = any(env.get(fused) == "1" for env in calls)
                self.assertEqual(opened.get(fused) == "1", needed)
                self.assertNotEqual(calls[0].get(fused), "1")
                # Nothing else may differ from the forced chunked state.
                self.assertEqual({k: v for k, v in opened.items() if k in calls[0] and k != fused},
                                 {k: v for k, v in calls[0].items() if k != fused})

    def test_reject_ignored_or_missing_options(self):
        for name, budget in (("chunked", 1), ("layer", 0), ("pipeline", 0), (ALL, 2**64)):
            with self.assertRaises(ValueError):
                arms.arm_settings(name, budget)
        for args in (["--arm", "layer", "--switch", "pipeline"], ["--against", "layer"],
                     ["--arm", ALL, "--mode", "trace"], ["--timing-lib", "."],
                     ["--arm", ALL, "--arm", "layer"]):
            argv = ["profile", "--ckpt", ".", "--lib", ".", "--out", ".", "--matrix", "smoke", *args]
            with patch.object(sys, "argv", argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                prefill_profile.main()
        for flags in (["--arm", ALL], ["--arm", "chunked", "--layer-prefill-bytes", "1"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run_decode_capacity.main(["--lib", ".", "--ckpt", ".", "--ids", ".", "--json", ".", *flags])

    def test_host_paths(self):
        both = "batch-lookup+fast-plan"
        self.assertEqual(arms.canonical("fast-plan+batch-lookup"), both)
        plan = arms.matrix(both, 64)
        self.assertEqual(set(plan["arms"]), {"chunked", "layer", "batch-lookup", "fast-plan", both})
        self.assertEqual({p["A"] for p in plan["pairs"] if p["B"] == both},
                         {"chunked", "layer", "batch-lookup", "fast-plan"})
        model = dict(layers=4, top_k=4)
        stats = dict(routed_batches=8, ahead_leases=0, deferred_leases=0, direct_span_tiles=0,
                     stages=dict(rank_swiglu=dict(dispatches=17 * 4 * 4), reduce=dict(dispatches=17 * 4 * 2)))
        for name in ("layer", "batch-lookup", "fast-plan", both):
            env = arms.arm_settings(name, BUDGET)
            self.assertEqual(arms.observed_settings(env), env)
            # Sixteen rows followed by a one-row tail still visit every layer twice.
            counts = dict(batch_lookup_layers=8 if "batch-lookup" in name else 0,
                          fast_plan_layers=8 if "fast-plan" in name else 0)
            checker.path_trace(stats | counts, env, 16, 17, model, 8, True)
            for key in counts:
                for bad in (4, 8 - counts[key], True):
                    with self.subTest(arm=name, key=key, bad=bad), self.assertRaises(ValueError):
                        checker.path_trace(stats | counts | {key: bad}, env, 16, 17, model, 8, True)
        with self.assertRaisesRegex(ValueError, "batch_lookup_layers"):
            checker.path_trace(stats, arms.arm_settings(both, BUDGET), 16, 17, model, 8, True)

    def test_host_control_needs_counters(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            session(path, "trace", "a", pair=arms.pair(ALL, ALL + "+fast-plan"))
            with self.assertRaisesRegex(ValueError, "missing host planner counters"):
                checker.check(path)
            attempts = suite.load(path / "attempts.json")
            for i, row in enumerate(attempts):
                trace = path / f"{i:03}.jsonl"
                records = [json.loads(line) for line in trace.read_text().splitlines()]
                records[-1].update(batch_lookup_layers=0, fast_plan_layers=40 * records[-1]["spans"] if i else 0)
                trace.write_text("".join(json.dumps(record) + "\n" for record in records))
                row["jsonl"] = suite.sha256_file(trace)
            suite.write(path / "attempts.json", attempts)
            self.assertEqual(checker.check(path)["arms"]["B"], ALL + "+fast-plan")

    def test_dispatch_evidence(self):
        env = arms.arm_settings(ALL, BUDGET)
        summary = dict(stages={"batch_swiglu": dict(dispatches=4), "fused_reduce": dict(dispatches=4)},
                       routed_batches=4, ahead_leases=1, deferred_leases=0, direct_span_tiles=12)
        model = dict(layers=4, top_k=4)
        checker.path_trace(summary, env, 17, 17, model, 8, True)
        for key, value in (("direct_span_tiles", 8), ("direct_span_tiles", 0), ("ahead_leases", 0),
                           ("routed_batches", 5), ("stages", dict(summary["stages"], reduce={})),
                           ("stages", dict(summary["stages"], rank_swiglu={})),
                           ("stages", dict(summary["stages"], fused_reduce=dict(dispatches=1))),
                           ("stages", dict(summary["stages"], fused_reduce=dict(dispatches=136))),
                           ("stages", dict(batch_swiglu=dict(dispatches=4), reduce={}))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                checker.path_trace({**summary, key: value}, env, 17, 17, model, 8, True)
        del summary["direct_span_tiles"]
        with self.assertRaisesRegex(ValueError, "tile"):
            checker.path_trace(summary, env, 17, 17, model, 8, False)
        legacy = arms.arm_settings("batch-swiglu+pipeline", BUDGET)
        del summary["stages"]["fused_reduce"]
        summary["stages"]["reduce"] = dict(dispatches=136)
        checker.path_trace(summary, legacy, 17, 17, model, 8, False)
        with self.assertRaisesRegex(ValueError, "tile"):
            checker.path_trace(summary, legacy, 17, 17, model, 8, True)
        with self.assertRaisesRegex(ValueError, "tile"):
            checker.path_trace(dict(summary, direct_span_tiles=12), legacy, 17, 17, model, 8, True)
        summary["stages"]["reduce"]["dispatches"] = 4
        with self.assertRaisesRegex(ValueError, "reduction"):
            checker.path_trace(summary, legacy, 17, 17, model, 8, False)

    def test_reduction_counts_follow_each_span(self):
        # A span is a multiple of eight rows, so its last reduction can be short before the prompt ends.
        model = dict(layers=40, top_k=8)
        env = arms.arm_settings("fused-reduce", BUDGET)
        summary = dict(stages=dict(rank_swiglu=dict(dispatches=4096 * 320)), routed_batches=30000,
                       ahead_leases=0, deferred_leases=0, direct_span_tiles=0)
        for n, capacity, per_layer in ((4096, 776, 5 * 13 + 4), (4096, 1080, 3 * 17 + 14), (4096, 4096, 64)):
            for count, ok in ((per_layer * 40, True), ((n + 63) // 64 * 40, per_layer == 64), (per_layer, False)):
                with self.subTest(capacity=capacity, count=count):
                    summary["stages"]["fused_reduce"] = dict(dispatches=count)
                    if ok:
                        checker.path_trace(summary, env, capacity, n, model, 30000, True)
                    else:
                        with self.assertRaisesRegex(ValueError, "reduction"):
                            checker.path_trace(summary, env, capacity, n, model, 30000, True)

    def test_trace_from_a_build_without_direct_span(self):
        # The fused reduction alone can come from a library that has no direct span counter.
        summary = dict(stages=dict(rank_swiglu=dict(dispatches=272), fused_reduce=dict(dispatches=4)),
                       routed_batches=12, ahead_leases=0, deferred_leases=0)
        env = arms.arm_settings("fused-reduce", BUDGET)
        checker.path_trace(summary, env, 17, 17, dict(layers=4, top_k=4), 40, False)
        with self.assertRaisesRegex(ValueError, "tile"):
            checker.path_trace(summary, env, 17, 17, dict(layers=4, top_k=4), 40, True)

    def test_capacity_child(self):
        case = dict(arm=ALL + "+span-cap=32", layer_prefill_bytes=BUDGET, context=64, capacity=80, mtp=True,
                    prefetch_fill=False)
        expected = arms.arm_settings(case["arm"], BUDGET)
        with (patch.dict(os.environ, dict.fromkeys(arms.SWITCHES.values(), "0"),
                         STBL_METAL_PREFILL_SPAN_CAP="16", STBL_METAL_PREFILL_SHORT_TAIL="1"),
              patch.object(capacity_probe, "bind") as bind, patch.object(capacity_probe, "exercise", return_value={})):
            bind.return_value.stbl_open.side_effect = lambda *_: arms.observed_settings(os.environ)
            data = capacity_probe.probe("mock", "fixture", [0], case)
            self.assertEqual(data["prefill_settings"], expected)
            bind.return_value.stbl_close.assert_called_once_with(expected)

    def test_capacity(self):
        scan = scan_fixture.ScanTests()
        scan.setUp()
        self.addCleanup(scan.doCleanups)
        res = Path(str(scan.root) + ".f11res")
        res.mkdir()
        (res / "res.manifest").touch()
        lib = scan.root.parent / "library"
        lib.write_text(" ".join(arms.SWITCHES.values()))
        scan.argv[1] = str(lib)
        args = ("--contexts", "32768", "--capacities", "4096", "--layer-prefill-bytes", str(384 << 20))
        reports = []
        for arm in (BASE, ALL):
            settings = arms.arm_settings(arm, 384 << 20)
            code, calls, report = scan.invoke(*args, "--arm", arm, alter=lambda d: d.update(prefill_settings=settings))
            self.assertEqual(code, 0)
            self.assertEqual([c["arm"] for c in calls], [arm, arm])
            self.assertTrue(all(r["fits"] is None and r["status"] == "observed" for r in report["runs"]))
            report["platform"] = "darwin"
            reports.append(report)
            with self.assertRaises(ValueError):
                capacity_scan.verify_pair(report, 32768, 4096, suite.growth)
        a, b = reports
        self.assertEqual(compare.compare_capacity(a, b, 32768, 4096)["activation"], "unverified")
        with self.assertRaisesRegex(ValueError, "BF16"):
            compare.compare_capacity(a, dict(b, bf16_tiles_requested=False), 32768, 4096)
        previous = [scan_fixture.previous(r) for r in reports]
        self.assertEqual(compare.compare_capacity(*previous, 32768, 4096)["schema_version"], 3)
        with self.assertRaisesRegex(ValueError, "schemas"):
            compare.compare_capacity(a, previous[1], 32768, 4096)
        uncapped = deepcopy(b)
        uncapped["arm"] = ALL + "+span-cap=16"
        for row in uncapped["runs"]:
            row["measured"]["prefill_settings"] = arms.arm_settings(uncapped["arm"], 384 << 20)
        with self.assertRaisesRegex(ValueError, "span cap"):
            capacity_scan.verify_pair(uncapped, 32768, 4096, suite.growth, arm=uncapped["arm"])
        missing = [deepcopy(r) for r in reports]
        for report in missing:
            del report["build"]["shaders"]["kernels_qwen4_prefill_reduce.metal"]
        with self.assertRaisesRegex(ValueError, "missing fused reduction shader"):
            compare.compare_capacity(*missing, 32768, 4096)
        for mutate in (lambda d: d.update(library_sha256="0" * 64), lambda d: d.update(arm=BASE),
                       lambda d: d["runs"][1]["measured"]["prefill_settings"].pop(arms.SWITCHES["direct-span"]),
                       lambda d: d["runs"][0]["vm"].update(alarm=True),
                       lambda d: d["runs"][0].update(fits=True)):
            bad = deepcopy(b)
            mutate(bad)
            with self.assertRaises(ValueError):
                compare.compare_capacity(a, bad, 32768, 4096)
        self.assertEqual(scan.invoke(*args, "--arm", ALL)[2]["runs"][0]["status"], "invalid_result")

    @unittest.skipUnless(os.name == "posix", "terminal chat requires a pseudo-terminal")
    def test_native_application_launch(self):
        import prefill_latency as app

        pre = fixture.health()["vm_preflight"]
        host = dict(power="AC", thermal_warning=False, revision="a" * 40, processes_listed=True)
        with (TemporaryDirectory() as tmp, patch.object(app, "wait_for_vm_quiet", return_value=pre),
              patch.object(app, "busy", return_value=False), patch.object(app, "environment", return_value=host),
              patch.object(app, "sample", return_value=pre["end"]), patch.dict(os.environ, MTL_HUD_ENABLED="1",
              STBL_METAL_PREFILL_TRACE_FILE="old", STBL_METAL_PREFILL_DIRECT_SPAN="1")):
            args = SimpleNamespace(root=Path(tmp), ckpt="fixture", lib="library", prompt="text", ctx=8192,
                                   mock=False, mtp=1, layer_bytes=BUDGET, arm=BASE + "+short-tail=64", lock=123)
            for name in ("run", "http-json"):
                # Stop at the OS boundary so this exercises native launch arguments even on Linux.
                with patch.object(app.subprocess, "Popen", side_effect=OSError) as start, self.assertRaises(OSError):
                    with app.launch(args, dict(runs=[]), name):
                        pass
                env = start.call_args.kwargs["env"]
                self.assertEqual(arms.observed_settings(env), arms.arm_settings(args.arm, BUDGET))
                self.assertEqual(env["STBL_DSPARK"], "1")
                self.assertNotIn("MTL_HUD_ENABLED", env)
                self.assertNotIn("STBL_METAL_PREFILL_TRACE_FILE", env)

    @unittest.skipUnless(os.name == "posix", "terminal chat requires a pseudo-terminal")
    def test_application(self):
        reports = []
        for key in "ABBA":
            out = subprocess.check_output([sys.executable, "-B", Path(__file__).with_name("prefill_latency.py"),
                                           "--mock", "--scenario", "fresh", "--tokens", "128",
                                           "--arm", PAIR[key], "--layer-bytes", str(BUDGET), "--bf16-tiles", "0"],
                                          env=dict(os.environ, STBL_METAL_PREFILL_DIRECT_SPAN="1", STBL_METAL_BF16_TILES="1"))
            reports.append(json.loads(out))
        result = latency.compare(reports)
        self.assertIs(result["bf16_tiles_requested"], False)
        self.assertEqual(reports[0]["runs"][0]["prefill_settings"]["STBL_METAL_BF16_TILES"], "0")
        self.assertEqual(len(result["results"]), 7)
        self.assertIsNone(result["cache"])
        self.assertFalse(any("ttft_s" in r for r in result["results"]))
        with self.assertRaisesRegex(ValueError, "reordered"):
            latency.compare(reports[::-1])
        for mutate in (lambda d: d.update(bf16_tiles_requested=True),
                       lambda d: d["runs"][0].pop("bf16_tiles_requested"),
                       lambda d: d.update(session=reports[0]["session"]), lambda d: d.update(completed=False),
                       lambda d: d.update(arm=BASE), lambda d: d["runs"].pop(),
                       lambda d: d["runs"][2]["turns"][0].update(logits_sha256="0" * 64),
                       lambda d: d["runs"][1]["turns"][0]["calls"][0]["prefill_settings"].update(
                           STBL_METAL_PREFILL_DIRECT_SPAN="0")):
            bad = deepcopy(reports)
            mutate(bad[1])
            with self.assertRaises(ValueError):
                latency.compare(bad)
        # Saved state bytes match across processes without MTP. With it they hold a draft price measured at open.
        bad = deepcopy(reports)
        bad[1]["runs"][3]["turns"][0]["history_state_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "outputs differ"):
            latency.compare(bad)
        bad = deepcopy(reports)
        bad[2]["runs"][3]["continued_state_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "state differs"):
            latency.compare(bad)
        for report in bad:
            report["mtp"] = 1
            for run in report["runs"]:
                run["draft"] = True
        bad[1]["runs"][3]["turns"][0]["history_state_sha256"] = "0" * 64
        latency.compare(bad)
        # Exercise the offline native branch with the mock's real call boundaries.
        with TemporaryDirectory() as tmp:
            seed = fixture.Profile()
            seed.out = Path(tmp)
            seed.create()
            build = suite.load(seed.out / "manifest.json")["build"]
            del build["tokenizer"]
        for report in reports:
            report.update(backend="metal", local_changes=False, revision="a" * 40, tokenizer_pin="b" * 40,
                          library_sha256=build["library"], build=build, shaders=build["shaders"],
                          stores={k: build[k] for k in ("f11", "f11res")})
            for run in report["runs"]:
                pre = fixture.health()["vm_preflight"]
                host = dict(power="AC", thermal_warning=False, revision=report["revision"], processes_listed=True,
                            machine="host", os="os")
                run.update(preflight=pre, host=host, host_end=host.copy(), flags=[], vm_end=pre["end"].copy())
                for call in run["turns"][0]["calls"]:
                    call["metal"] = dict(fixture.OPENED)
                    if call["length"] > 8:
                        call["metal"].update(spans=1, span_capacity=call["length"], span_bytes=1024)
        data = latency.compare(reports)
        self.assertEqual(len(data["results"][0]["ttft_s"]["gains"]), 2)
        self.assertEqual(data["cache"], dict(slots=4608, parallel_crc=0))
        uncapped = deepcopy(reports[1]["runs"][0]["turns"][0])
        capped = arms.arm_settings(ALL + "+span-cap=16", BUDGET)
        for call in uncapped["calls"]:
            call["prefill_settings"] = capped
        with self.assertRaisesRegex(ValueError, "span cap"):
            latency.checked_turn(uncapped, capped, False, set())
        missing = deepcopy(reports)
        for report in missing:
            report["build"]["shaders"].pop("kernels_qwen4_prefill_reduce.metal", None)
        with self.assertRaisesRegex(ValueError, "missing fused reduction shader"):
            latency.compare(missing)
        for mutate in (lambda r: r["runs"][1]["vm_end"].update(swapins=5), lambda r: r.update(library_sha256="c" * 64),
                       lambda r: r["runs"][0]["turns"][0]["calls"][0].update(metal=fixture.OPENED)):
            bad = deepcopy(reports)
            mutate(bad[1])
            with self.assertRaises(ValueError):
                latency.compare(bad)


if __name__ == "__main__":
    unittest.main()
