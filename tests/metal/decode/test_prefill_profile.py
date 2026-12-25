"""Offline tests. Construct a complete session, then corrupt one fact at a time."""
import argparse
from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_prefill_profile as check
import prefill_bf16 as bf16
import prefill_cases as cases
import prefill_profile
from prefill_profile import environment
import run_suite_session as suite

HASH = "1" * 64
SPANS = {64: (776, 66760832), 128: (1552, 133521664), 192: (2328, 200282496), 384: (4664, 401260544)}  # M5 Pro
OPENED = dict(slots=4608, parallel_crc=0, spans=0, span_capacity=0, span_bytes=0)


def interval(start, seconds):
    def snapshot(i):
        return dict(main=[i * 40000, i * 960], draft=[0, 0], seconds=[0, 0, 0, i / 32, 0, i / 8, 0, 0, 0])

    return dict(seconds=seconds, before=snapshot(start), after=snapshot(start + 1), delta=snapshot(1))


def health():
    vm = dict(swap_used_mb=0, swapouts=1, swapins=1, compressions=1, pageouts=0)
    return dict(exit=0, seconds=300, memory=[vm.copy(), vm.copy()], memory_growth=suite.growth(vm, vm),
                most_swap_used_mb=0, busy=[], power="AC", power_at_end="AC",
                thermal_warning=False, thermal_warning_at_end=False,
                vm_preflight=dict(requested_seconds=60, stable_seconds=60, waited_seconds=61, samples=13,
                                  end=dict(vm, pressure_level=1)))


def measurement(job, i, manifest, switch=None, session="a"):
    case = job["case"]
    opened = OPENED.copy()
    if case["context"] > 16384:
        opened.update(slots=3840 if check.PROFILE_POLICIES[cases.SCHEMA] == 3 else 4096, parallel_crc=0)
    pf = dict(interval(0, [100, 80, 81, 101][i % 4]), token=1, logits=HASH, pos=case["n"],
              settings=cases.settings(case, job["arm"], switch, job), stats=opened.copy())
    # Two mixes of the same length route to different experts.
    other = 500 * (case["mix"] == "code")
    pf["after"]["main"] = pf["delta"]["main"] = [50 * case["n"] + other, 21000]
    if job["arm"] == "B" or switch:
        capacity, size = SPANS[case["budget"] >> 20]
        whole = min(capacity, case["n"])
        pf["stats"].update(spans=(case["n"] + whole - 1) // whole, span_capacity=whole, span_bytes=size * whole // capacity)
        pf["after"]["main"] = pf["delta"]["main"] = [2000 * pf["stats"]["spans"] + other, 3200]
    first = dict(interval(1, 2), tokens=[1] * 128, next=1, pos=case["n"] + 128)
    steady = dict(interval(2, 2), tokens=[1] * 128, next=1, pos=case["n"] + 256)
    for j, (prev, w) in enumerate(((pf, first), (first, steady)), 1):
        w["before"] = prev["after"]
        # Distinct, exactly representable head times identify independent synthetic windows.
        w["delta"]["seconds"][7] = (128 * int(session, 16) + 2 * i + j) / 65536
        w["after"]["seconds"][7] = w["before"]["seconds"][7] + w["delta"]["seconds"][7]
        w["after"]["main"] = [a + b for a, b in zip(w["before"]["main"], w["delta"]["main"])]
        w["delta"]["draft"] = [900 * case["mtp"], 0]
        w["after"]["draft"] = [w["before"]["draft"][0] + 900 * case["mtp"], 0]
    return dict(seq=i, pid=i + 1, job=job, manifest=manifest, prefill=pf, open_seconds=10, backend="metal",
                peak_rss_bytes=1024, ready=0, free=opened["slots"], slots_argument=0, opened=opened,
                first=first, steady=steady, open_to_token_seconds=111, **bf16.fields(job))


class Profile(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def create(self, matrix="screen", mode="time", session="a", switch=None, tiles=None):
        plan = dict(matrix=matrix, mode=mode, switch=switch, mib=64)
        if cases.SCHEMA == check.SCHEMA:
            plan[bf16.FIELD] = tiles
        jobs = cases.schedule(plan)
        host = dict(power="AC", thermal_warning=False, processes_listed=True, local_changes=False,
                    chip="Apple M5 Pro", memory_bytes=48 << 30, machine="host", os="os", revision="0" * 40,
                    python="test", kernel="test", page_size=16384)
        files = {}
        for case in cases.cases(matrix, 64):
            path = self.out / cases.input_name(case)
            path.write_bytes(b"1\n" * case["n"])
            files[path.name] = dict(count=case["n"], cycle=1, sha256=suite.sha256_file(path))
        inputs = dict(training_sha256=suite.sha256_lf(cases.TRAIN), keys=cases.MIXES, reserved=cases.RESERVED,
                      files=files,
                      tokenizer_version="test", registry_revision="0" * 40)
        shaders = {p.name: HASH for base in (cases.ROOT / "stbl/metal/compute", cases.MODEL / "metal")
                   for p in base.glob("*.metal")}
        build = dict(library=HASH, f11=HASH, f11res=HASH, makefile=HASH, dispatcher=HASH, tokenizer=HASH,
                     shaders=shaders, checkpoint=dict(config_sha256=HASH, model_metadata_sha256=HASH))
        manifest = dict(schema=cases.SCHEMA, session=session * 32, plan=plan, jobs=jobs, readers=8, compiler="test",
                        os_file_cache="uncontrolled", source=inputs, host=host, build=build,
                        model=dict(vocab=128, layers=40, top_k=8, experts=256))
        suite.write(self.out / "manifest.json", manifest)
        attempts = []
        for i, job in enumerate(jobs):
            data = measurement(job, i, suite.digest(manifest), switch, session)
            if mode == "parity":
                data["parity"] = self.parity_records()
                for record in data["parity"]:
                    record["prefill"]["settings"].update(bf16.settings(plan))
                for key in ("prefill", "first", "steady"):
                    del data[key]
            log, raw = self.out / f"{i:03}.log", self.out / f"{i:03}.json"
            log.write_bytes(b"")
            suite.write(raw, data)
            attempts.append(dict(seq=i, job=job, manifest=data["manifest"], health=health(),
                                 verified_build=suite.digest(build), json=suite.sha256_file(raw), log=suite.sha256_file(log)))
        suite.write(self.out / "attempts.json", attempts)
        return attempts

    def test_clean(self):
        self.create("budgets")
        report = check.check(self.out)
        self.assertEqual(report["screen_budget_bytes"], 64 << 20)
        result = report["results"][0]
        self.assertEqual([r["arm"] for r in result["runs"]], list("ABBA"))
        self.assertEqual(result["runs"][1]["misses"], 3200)
        cmp = result["comparison"]
        self.assertAlmostEqual(cmp["gains"][1], 1 - 81 / 101)
        self.assertAlmostEqual(cmp["noise"], 1 / 80.5)
        self.assertTrue(cmp["meets_15_percent"] and cmp["meets_50_tokens_s"])
        self.assertFalse(check.comparison([100, 45, 101, 100], 4096)["meets_15_percent"])
        suite.write(self.out / "summary.json", report)
        self.assertEqual(check.check(self.out), report)
        suite.write(self.out / "summary.json", {})
        with self.assertRaisesRegex(ValueError, "summary"):
            check.check(self.out)

    def test_bad_measurement_even_with_new_hash(self):
        attempts = self.create()
        raw = self.out / "001.json"
        original = suite.load(raw)
        for key, change in {
            "wrong arm": lambda d: d["job"].update(arm="A"),
            "mixed trace": lambda d: d.update(trace={}),
            "different build": lambda d: d.update(manifest="2" * 64),
            "settings": lambda d: d["prefill"]["settings"].update(STBL_METAL_PREFILL_PIPELINE="1"),
            "logits": lambda d: d["prefill"].update(logits="2" * 64),
            "decode": lambda d: d["steady"]["tokens"].__setitem__(-1, 0),
            "reused": lambda d: d.update(pid=1),
            "mock": lambda d: d.update(backend="simulated"),
            "explicit": lambda d: d.update(slots_argument=d["free"]),
            "false zero": lambda d: d.update(slots_argument=False),
            "stale": lambda d: d["prefill"]["before"].update(main=[100, 1]),
            "timing": lambda d: d["prefill"]["delta"].update(seconds=[0] * 9),
            "fallback": lambda d: d["prefill"].update(stats=OPENED),
            "CRC": lambda d: d["prefill"]["stats"].update(parallel_crc=1),
            "spans": lambda d: d["prefill"]["stats"].update(spans=2),
            "warm": lambda d: d.update(ready=1),
            "missing draft": lambda d: d["first"]["delta"].update(draft=[1, 0]),
            "incomplete decode": lambda d: d["first"]["tokens"].pop(),
        }.items():
            with self.subTest(key=key):
                data = deepcopy(original)
                change(data)
                suite.write(raw, data)
                attempts[1]["json"] = suite.sha256_file(raw)
                suite.write(self.out / "attempts.json", attempts)
                with self.assertRaises(ValueError):
                    check.check(self.out)

    def shift_hits(self, out, i, hits):
        # Move every later snapshot too, so that each delta of the run still adds up.
        data = suite.load(out / f"{i:03}.json")
        for row, keys in (("prefill", ("after", "delta")), ("first", ("before", "after")), ("steady", ("before", "after"))):
            for key in keys:
                data[row][key]["main"][0] += hits
        suite.write(out / f"{i:03}.json", data)
        attempts = suite.load(out / "attempts.json")
        attempts[i]["json"] = suite.sha256_file(out / f"{i:03}.json")
        suite.write(out / "attempts.json", attempts)

    def test_lookups_repeat(self):
        # The routes fix the number of lookups, so a run that differs from its twin took another path.
        for i in (2, 3):
            self.create()
            self.shift_hits(self.out, i, 7000)
            with self.subTest(run=i), self.assertRaisesRegex(ValueError, "lookups"):
                check.check(self.out)

    def test_m5_pro_cache_policy(self):
        # Keep the rest of the evidence internally consistent, including its hashes.
        with patch.dict(OPENED, slots=5120, parallel_crc=1):
            self.create()
            with self.assertRaisesRegex(ValueError, "capacity"):
                check.check(self.out)
            with patch.object(cases, "SCHEMA", "stbl-metal-prefill-1"):
                self.create()
                check.check(self.out)
        with patch.object(cases, "SCHEMA", "stbl-metal-prefill-1"):
            self.create()
            with self.assertRaisesRegex(ValueError, "capacity"):
                check.check(self.out)
        with patch.dict(OPENED, parallel_crc=1):
            self.create()
            with self.assertRaisesRegex(ValueError, "CRC"):
                check.check(self.out)

    def test_acceptance_matrix(self):
        self.create("confirm")
        results = check.check(self.out)["results"]
        self.assertEqual(len(results), 12)
        self.assertEqual({(r["case"]["mix"], r["case"]["mtp"]) for r in results},
                         {(mix, mtp) for mix in cases.MIXES for mtp in (False, True)})
        self.assertTrue(all("comparison" in r for r in results))

    def test_historical_profiles(self):
        for schema, short, crc in (("stbl-metal-prefill-1", 5120, 1), ("stbl-metal-prefill-2", 4608, 0),
                                   ("stbl-metal-prefill-3", 4608, 0)):
            with patch.dict(OPENED, slots=short, parallel_crc=crc), patch.object(cases, "SCHEMA", schema):
                self.create("confirm")
            result = check.check(self.out)
            self.assertEqual(result["profile_schema"], schema)
            for row in result["results"]:
                long = 3840 if schema == "stbl-metal-prefill-3" else 4096
                expected = (short, crc) if row["case"]["context"] <= 16384 else (long, 0)
                self.assertEqual({(r["slots"], r["parallel_crc"]) for r in row["runs"]}, {expected})
            del result["profile_schema"]
            summary = self.out / "summary.json"
            suite.write(summary, result)
            check.check(self.out)
            summary.unlink()

    def test_budget_reaches_the_engine(self):
        # Every run of the sweep reports the 64 MiB span, as a library that ignores the budget would.
        attempts = self.create("budgets")
        span = suite.load(self.out / "001.json")["prefill"]["stats"]
        for i, row in enumerate(attempts):
            if row["job"]["arm"] == "B":
                data = suite.load(self.out / f"{i:03}.json")
                data["prefill"]["stats"] = span
                suite.write(self.out / f"{i:03}.json", data)
                row["json"] = suite.sha256_file(self.out / f"{i:03}.json")
        suite.write(self.out / "attempts.json", attempts)
        with self.assertRaisesRegex(ValueError, "budget"):
            check.check(self.out)

    def test_baseline(self):
        # The 15% rule compares with chunked prefill. A switch measures its gain over the layer pass.
        self.create()
        report = check.check(self.out)
        self.assertEqual((report["baseline"], report["switch"]), ("chunked", None))
        self.assertIs(report["results"][0]["comparison"]["meets_15_percent"], True)
        self.create(switch="pipeline")
        report = check.check(self.out)
        self.assertEqual((report["baseline"], report["switch"]), ("layer", "pipeline"))
        self.assertTrue(report["results"][0]["runs"][0]["spans"])
        self.assertGreater(report["results"][0]["comparison"]["median_gain"], .15)
        self.assertIsNone(report["results"][0]["comparison"]["meets_15_percent"])

    def test_bad_attempt(self):
        original = self.create()
        for field, value in [("busy", ["benchmark"]), ("exit", 1), ("power_at_end", "battery"),
                             ("thermal_warning", None), ("thermal_warning_at_end", True),
                             ("memory_growth", {}), ("vm_preflight", dict(requested_seconds=0))]:
            attempts = deepcopy(original)
            attempts[-1]["health"][field] = value
            suite.write(self.out / "attempts.json", attempts)
            with self.subTest(field=field), self.assertRaises((ValueError, suite.Refused)):
                check.check(self.out)
        attempts = deepcopy(original)
        attempts[-1]["health"]["memory"][-1]["swapins"] += 1
        attempts[-1]["health"]["memory_growth"]["swapins"] += 1
        refused = deepcopy(original)
        refused[0]["refused"] = "busy"
        for rows in (attempts, refused, original[::-1], original[:-1], original + original):
            suite.write(self.out / "attempts.json", rows)
            with self.assertRaises(ValueError):
                check.check(self.out)

    def test_hashes(self):
        self.create()
        for name in ("003.log", "003.json", "prose-4096.ids"):
            path = self.out / name
            old = path.read_bytes()
            path.write_bytes(old + b"\n")
            with self.assertRaises(ValueError):
                check.check(self.out)
            path.write_bytes(old)
        (self.out / "003.json").unlink()
        with self.assertRaises(ValueError):
            check.check(self.out)

    def test_plan(self):
        self.assertEqual(len(cases.cases("confirm", 192)), 12)
        self.assertEqual([c["n"] for c in cases.cases("crossover", 64)], [128, 256, 512, 1024, 2048, 4096, 8192])
        for mix in cases.MIXES:
            training = suite.load(cases.TRAIN)
            self.assertFalse(set(cases.MIXES[mix]) & set(cases.RESERVED))
            self.assertEqual(cases.training_cycle(list, mix), list("".join(training[k] + "\n\n" for k in cases.MIXES[mix])))
        for name, key in cases.SWITCHES.items():
            jobs = cases.schedule(dict(matrix="screen", mib=192, mode="time", switch=name))
            a, b = [environment(j, name, False, None) for j in jobs[:2]]
            self.assertEqual({k for k in a if a[k] != b[k]}, {key})
            self.assertEqual(a["STBL_METAL_LAYER_PREFILL_BYTES"], str(192 << 20))
            self.assertEqual(b[key], "1")
            self.assertNotIn("STBL_METAL_PREFILL_TRACE_FILE", a)

    def test_inputs(self):
        # Each mix is as long as the training prompts allow, and a report shows how often it repeats.
        training = suite.load(cases.TRAIN)
        self.assertLessEqual(set(cases.RESERVED), set(training))
        self.assertEqual(sorted(sum(cases.MIXES.values(), cases.RESERVED)), sorted(training))
        self.assertTrue(all(key.startswith("code-") for key in cases.MIXES["code"]))
        self.create("confirm")
        for result in check.check(self.out)["results"]:
            self.assertEqual(result["input"], dict(cycle=1, repeats=result["case"]["n"]))

    def test_environment(self):
        # Metal's validation, capture and HUD switches in the calling shell would slow every timed call.
        job = cases.schedule(dict(matrix="screen", mib=64, mode="time", switch=None))[0]
        with patch.dict(os.environ, METAL_DEVICE_WRAPPER_TYPE="1", METAL_CAPTURE_ENABLED="1", MTL_HUD_ENABLED="1",
                        STBL_METAL_F11_COLUMNS="0"):
            env = environment(job, None, False, None)
        kept = {k for k in env if k.startswith(("METAL_", "MTL_", "STBL_"))}
        self.assertEqual(kept, set(cases.settings(job["case"], "A", None)) | {"STBL_METAL_ROOT"})

    def test_bf16_cli(self):
        def parse(*values):
            parser = argparse.ArgumentParser()
            bf16.add_option(parser)
            args = parser.parse_args([s for value in values for s in ("--bf16-tiles", value)])
            bf16.resolve(parser, args)
            return vars(args)

        with patch.dict(os.environ, {bf16.VARIABLE: "1"}):
            self.assertIs(parse()[bf16.FIELD], True)
            self.assertIs(parse("0")[bf16.FIELD], False)
            self.assertIsNone(parse("auto")[bf16.FIELD])
            os.environ[bf16.VARIABLE] = ""
            self.assertIsNone(parse()[bf16.FIELD])
            os.environ[bf16.VARIABLE] = "invalid"
            for values in ((), ("-1",), ("1", "0"), ("auto", "auto")):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse(*values)
        path = self.out / "library"
        path.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, bf16.VARIABLE):
            bf16.check_library(parse("1"), path)
        path.write_bytes(bf16.VARIABLE.encode())
        bf16.check_library(parse("0"), path)

    def test_bf16_at_every_open(self):
        for request, expected in ((False, "0"), (True, "1"), (None, None)):
            for mode, size in (("time", 48), ("trace", 24), ("parity", 12)):
                plan = dict(matrix="confirm", mib=64, mode=mode, switch="pipeline", bf16_tiles_requested=request)
                jobs = cases.schedule(plan)
                self.assertEqual(len(jobs), size)
                with patch.dict(os.environ, {bf16.VARIABLE: "0" if request else "1", "STBL_DUMP": "old"}):
                    with self.assertRaises(ValueError):
                        bf16.observe(plan)
                    for job in jobs:
                        env = environment(job, plan["switch"], False, "path" if mode == "trace" else None)
                        self.assertNotIn("STBL_DUMP", env)
                        self.assertEqual(env.get(bf16.VARIABLE), expected)
                        with patch.dict(os.environ, env, clear=True):
                            self.assertIs(bf16.observe(job)[bf16.FIELD], request)

    def test_bf16_raw_evidence(self):
        root = self.out
        for mode in ("time", "parity"):
            self.out = root / mode
            self.out.mkdir()
            rows = self.create(mode=mode, tiles=True)
            self.assertIs(check.check(self.out)[bf16.FIELD], True)
            raw = self.out / "000.json"
            original = suite.load(raw)
            for value in (None, False, 1, "1", "absent", "call"):
                data = deepcopy(original)
                if value == "absent":
                    del data[bf16.FIELD]
                elif value == "call":
                    call = data["parity"][-1] if mode == "parity" else data
                    call["prefill"]["settings"][bf16.VARIABLE] = "0"
                else:
                    data[bf16.FIELD] = value
                suite.write(raw, data)
                rows[0]["json"] = suite.sha256_file(raw)
                suite.write(self.out / "attempts.json", rows)
                with self.subTest(mode=mode, value=value), self.assertRaises(ValueError):
                    check.check(self.out)

    def test_bf16_session_alignment(self):
        first, repeat, parity = [self.out / key for key in "abc"]
        for out, key, mode in ((first, "a", "time"), (repeat, "b", "time"), (parity, "c", "parity")):
            out.mkdir()
            self.out = out
            self.create(mode=mode, session=key, tiles=False)
        self.assertIs(check.confirm(first, repeat, parity)[bf16.FIELD], False)
        for tiles in (True, None):
            self.create(mode="parity", session="c", tiles=tiles)
            with self.assertRaisesRegex(ValueError, "BF16"):
                check.confirm(first, repeat, parity)
        with patch.object(cases, "SCHEMA", "stbl-metal-prefill-3"):
            self.create(mode="parity", session="c")
        self.assertNotIn(bf16.FIELD, check.check(parity))
        with self.assertRaisesRegex(ValueError, "BF16"):
            check.confirm(first, repeat, parity)

    def test_busy_lock(self):
        # Another measurement holds the lock. The retry can then use the same --out.
        out = self.out / "session"
        argv = ["prefill_profile.py", "--ckpt", ".", "--lib", ".", "--out", str(out), "--compiler", "test"]
        with patch.object(sys, "argv", argv), patch.object(sys, "platform", "darwin"), \
                patch.object(prefill_profile, "benchmark_lock", side_effect=suite.Refused("busy")), \
                self.assertRaises(suite.Refused):
            prefill_profile.main()
        self.assertFalse(out.exists())

    @unittest.skipUnless(os.name == "posix", "needs flock")
    def test_busy_lock_message(self):
        with patch("fcntl.flock", side_effect=BlockingIOError), self.assertRaisesRegex(suite.Refused, "Metal benchmark"):
            with prefill_profile.benchmark_lock():
                pass

    def parity_records(self):
        plan = dict(matrix="screen", mib=64, mode="time", switch=None)
        jobs = cases.schedule(plan)
        more = dict(steps=[[1, HASH], [2, HASH]], drafts=[], pos=4098, state=HASH)
        return [dict(arm=j["arm"], restored=r, prefill=measurement(j, i, HASH)["prefill"],
                     state=HASH, continuation=deepcopy(more)) for i, j in enumerate(jobs[:2]) for r in (False, True)]

    def test_restore(self):
        case = cases.cases("screen", 64)[0]
        model = dict(vocab=128, layers=40, top_k=8, experts=256)
        records = self.parity_records()
        check.parity(records, case, None, OPENED, model)
        records[-1]["state"] = "3" * 64
        with self.assertRaisesRegex(ValueError, "serialized"):
            check.parity(records, case, None, OPENED, model)
        records[-1]["state"] = HASH
        records[-1]["continuation"]["steps"][-1][1] = "3" * 64
        with self.assertRaisesRegex(ValueError, "continuation"):
            check.parity(records, case, None, OPENED, model)

    def test_confirm(self):
        first, repeat, parity = (self.out / k for k in ("first", "repeat", "parity"))
        for directory, mode, key in [(first, "time", "a"), (repeat, "time", "b"), (parity, "parity", "c")]:
            directory.mkdir()
            self.out = directory
            self.create(mode=mode, session=key)
        report = check.confirm(first, repeat, parity)
        self.assertEqual(len(report["results"][0]["comparison"]["gains"]), 4)
        with self.assertRaisesRegex(ValueError, "reused session"):
            check.confirm(first, first, parity)
        for i in (1, 2):
            self.shift_hits(repeat, i, 7000)
        with self.assertRaisesRegex(ValueError, "between sessions"):
            check.confirm(first, repeat, parity)
        for i in (1, 2):
            self.shift_hits(repeat, i, -7000)
        # A whole session can agree internally yet differ from the other process group.
        attempts = suite.load(repeat / "attempts.json")
        for i, row in enumerate(attempts):
            path = repeat / f"{i:03}.json"
            data = suite.load(path)
            data["prefill"]["logits"] = "f" * 64
            suite.write(path, data)
            row["json"] = suite.sha256_file(path)
        suite.write(repeat / "attempts.json", attempts)
        with self.assertRaisesRegex(ValueError, "cold run"):
            check.confirm(first, repeat, parity)

    def test_activation_trace(self):
        stages = {"batch_swiglu": {"dispatches": 4}}
        check.activation_trace(stages, True, 4, 32)
        with self.assertRaisesRegex(ValueError, "SwiGLU"):
            check.activation_trace(stages, False, 4, 32)
        with self.assertRaisesRegex(ValueError, "SwiGLU"):
            check.activation_trace(stages, True, 3, 32)
        with self.assertRaisesRegex(ValueError, "SwiGLU"):
            check.activation_trace(dict(stages, rank_swiglu={"dispatches": 32}), True, 4, 32)
        check.activation_trace({"rank_swiglu": {"dispatches": 32}}, False, 4, 32)

    def test_pipeline_trace(self):
        observed = dict(ahead_leases=3, deferred_leases=1)
        check.pipeline_trace(observed, True, 8)
        check.pipeline_trace(dict(ahead_leases=0, deferred_leases=0), False, 8)
        for counts, enabled in ((observed, False), (dict(ahead_leases=0, deferred_leases=4), True),
                                (dict(ahead_leases=6, deferred_leases=2), True)):
            with self.assertRaisesRegex(ValueError, "lease"):
                check.pipeline_trace(counts, enabled, 8)

    def test_trace(self):
        path = self.out / "trace"
        stages = {name: dict(encode_us=1, dispatches=1) for name in
                  ("gdn", "qsa", "head", "vocabulary", "ple", "router_shared", "routed", "mtp")}
        submit = dict(kind="mixed", encode_us=8, wait_us=4, gpu_us=3, commit_us=1, dispatches=8)
        summary = dict(positions=16, readers=8, spans=0, tiles=2, retries=0, copies_bytes=512,
                       jobs_by_layer_expert=[16, 0, 0, 16], jobs_per_expert={"8": 4}, stages=stages,
                       lookup_us=1, route_us=2, qsa_select_us=3, row_wait_us=4, slot_wait_us=5,
                       head_scan_us=6, mtp_flush_us=10, mtp_positions=8)
        pf = dict(stats=OPENED, delta=dict(main=[0, 4], seconds=[0, 4e-6, 0, 6e-6, 5e-6, 0, 0, 6e-6, 0]))

        def read(**change):
            path.write_text(json.dumps(submit) + "\n" + json.dumps(dict(summary, **change)) + "\n")
            return check.trace_summary(path, dict(n=16, mtp=True), dict(layers=2, experts=2, top_k=1), pf, 8)

        self.assertEqual(read()["gpu_us_by_kind"], {"mixed": 3})
        for change in (dict(tiles=1), dict(mtp_positions=16), dict(jobs_per_expert={"8": 3}),
                       dict(slot_wait_us=2), dict(jobs_by_layer_expert=[16, 0, 0, 15]), dict(stages={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read(**change)
        with self.assertRaisesRegex(ValueError, "encoding time"):
            read(stages=dict(stages, gdn=dict(encode_us=2, dispatches=1)))
        submit["dispatches"] = 7
        with self.assertRaisesRegex(ValueError, "dispatch mismatch"):
            read()


if __name__ == "__main__":
    unittest.main()
