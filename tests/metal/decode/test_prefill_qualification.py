"""Synthetic raw captures for the offline report. No measured speed or device result."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cache_policy import m5_defaults
import capacity_scan
import check_prefill_profile as profile
import prefill_arms as arms
import prefill_cases as cases
import prefill_bf16 as bf16
import prefill_latency_evidence as latency
import prefill_qualification as tool
import run_suite_session as suite
import test_capacity_scan as scans
import test_prefill_combinations as combo
import test_prefill_profile as fixture


def edit(directory, mutate):
    """Re-seal modified rows so tests reach the semantic checks beyond file integrity."""
    attempts = suite.load(directory / "attempts.json")
    manifest = suite.load(directory / "manifest.json")
    for i, record in enumerate(attempts):
        path = directory / f"{i:03}.json"
        data = suite.load(path)
        mutate(data, manifest)
        data["manifest"] = record["manifest"] = suite.digest(manifest)
        record["verified_build"] = suite.digest(manifest["build"])
        suite.write(path, data)
        record["json"] = suite.sha256_file(path)
    suite.write(directory / "manifest.json", manifest)
    suite.write(directory / "attempts.json", attempts)


def session(directory, key, matrix="screen", mode="time", switch=None):
    directory.mkdir(exist_ok=True)
    seed = fixture.Profile()
    seed.out = directory
    seed.create(matrix, mode, key, switch)

    def adjust(data, manifest):
        data["pid"] += 100 * int(key, 16)
        data["open_seconds"] -= int(key, 16) / 1000
        if mode != "parity":
            return
        case = data["job"]["case"]
        data["parity"] = []
        for label in (["control"] if switch else []) + ["A", "B"]:
            job = dict(case=case, arm=label)
            pf = fixture.measurement(job, 0, "", None if label == "control" else switch)["prefill"]
            pf["settings"] = cases.settings(case, label, switch)
            for restored in (False, True):
                more = dict(steps=[[1, fixture.HASH]] * 2, drafts=[1] * (7 * case["mtp"]),
                            pos=case["n"] + 2, state=fixture.HASH)
                data["parity"].append(dict(arm=label, restored=restored, prefill=pf,
                                           state=fixture.HASH, continuation=more))

    edit(directory, adjust)


def app_reports(first):
    base = suite.load(first / "manifest.json")
    request = bf16.fields(base["plan"])
    build, host = base["build"], base["host"]
    digest = build.pop("tokenizer")
    reports = []
    for i, arm in enumerate(("chunked", "layer", "layer", "chunked")):
        budget = 0 if arm == "chunked" else 64 << 20
        settings = arms.arm_settings(arm, budget) | bf16.settings(request)
        runs = []
        for name, _, chunk in latency.layout("fresh"):
            pre = fixture.health()["vm_preflight"]
            stats = dict(fixture.OPENED)
            if budget:
                stats.update(spans=6, span_capacity=776, span_bytes=66760832)
            call = dict(length=4096, offset=0, prefill_settings=settings, metal=stats, seconds=1)
            turn = dict(case="fresh", calls=[call], how="fresh", stream="stream" in name, ids=[1],
                        cached_tokens=0, new_tokens=4096, unfed_tokens=0, prompt_tokens=4096, position=4096,
                        prompt_sha256=digest, text_sha256=digest, logits_sha256=digest, continuation_logits_sha256=[],
                        history_state_sha256=None, pending=0, engine_ttft_s=1, ttft_s=2, first_text_s=3, elapsed_s=4)
            runs.append(dict(name=name, exit=0, draft=False, chunk_s=chunk, streams_only=name.startswith("http"),
                             prefill_settings=settings, turns=[turn], preflight=pre, vm_end=pre["end"].copy(),
                             flags=[], host=host, host_end=host.copy(), **request))
        reports.append(dict(arm=arm, session=str(i + 2) * 32, backend="metal", completed=True, activation="unverified",
                            scenario="fresh", tokens=4096, ctx=8192, mtp=0, layer_bytes=budget, runs=runs,
                            mix=["en-story-2", "en-story-4", "en-essay-1"], started_ns=10*i+1, finished_ns=10*i+2,
                            tokenizer_sha256=digest, tokenizer_pin=base["source"]["registry_revision"],
                            revision=host["revision"], local_changes=False, build=build, library_sha256=build["library"],
                            shaders=build["shaders"], stores={k: build[k] for k in ("f11", "f11res")}, **request))
    return reports


class Qualification(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.first, self.repeat, self.parity, self.trace = (self.root / k for k in "abcd")

    def write(self, reports):
        paths = [self.root / f"{i}.json" for i in range(len(reports))]
        for path, report in zip(paths, reports):
            suite.write(path, report)
        return paths

    def test_batch_swiglu_decode_regressions(self):
        session(self.first, "a", switch="batch-swiglu")

        def batch(row, manifest):
            b = row["job"]["arm"] == "B"
            row["prefill"]["seconds"] = 94.2 if b else 100
            row["first"]["seconds"] = 10.734 if b else 10
            row["steady"]["seconds"] = [8, 8.3, 8.4, 8.01][row["seq"]]

        edit(self.first, batch)
        report = tool.report(self.first)
        self.assertEqual(report["status"], "failed")
        case, = report["cases"]
        summary = case["pooled"]
        self.assertAlmostEqual(summary["prefill"]["median_gain"], .058)
        self.assertIsNone(case["meets_15_percent"])
        self.assertTrue(case["clears_prefill_noise"])
        self.assertAlmostEqual(summary["first"]["median_slowdown"], .0734)
        self.assertEqual(summary["first"]["B"]["misses"]["median"], 960)
        self.assertEqual(case["regressions"], ["first ABBA first", "first ABBA steady"])
        self.assertIn("slowdown 7.34%", "\n".join(tool.readable(report)))

    def test_thresholds_and_order(self):
        self.assertFalse(tool.slowdown([95, 104.5, 115.5, 105])["regression"])
        self.assertTrue(tool.slowdown([95, 104.51, 115.51, 105])["regression"])
        session(self.first, "a")

        def boundary(row, manifest):
            row["prefill"]["seconds"] = [100, 85, 85, 100][row["seq"]]
            row["first"]["seconds"] = [9.5, 10.45, 11.55, 10.5][row["seq"]]

        edit(self.first, boundary)
        result = tool.report(self.first)
        case, = result["cases"]
        self.assertTrue(case["meets_15_percent"])
        self.assertFalse(case["meets_50_tokens_s"])
        self.assertFalse(case["pooled"]["first"]["regression"])
        self.assertAlmostEqual(case["pooled"]["first"]["noise"], .1)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["coverage"][0]["primary_50_tokens_s"])
        edit(self.first, lambda r, m: r["prefill"].update(seconds=[100, 50, 100, 100][r["seq"]]))
        case, = tool.report(self.first)["cases"]
        self.assertFalse(case["meets_15_percent"])
        self.assertFalse(case["clears_prefill_noise"])
        edit(self.first, lambda r, m: r["prefill"].update(seconds=[100, 81.92, 81.92, 100][r["seq"]]))
        self.assertTrue(tool.report(self.first)["cases"][0]["meets_50_tokens_s"])

    def test_prefill_ties(self):
        session(self.parity, "c", mode="parity")
        # Binary floating point puts the first gain above its equal noise and the second gain below 15%.
        for seconds, gain, clears in (([92, 77.28, 90.72, 108], .16, False), ([90, 76.5, 88.4, 104], .15, True)):
            with self.subTest(gain=gain):
                for directory, key in ((self.first, "a"), (self.repeat, "b")):
                    session(directory, key)
                    edit(directory, lambda r, m: (r["prefill"].update(seconds=seconds[r["seq"]]),
                                                  r.update(open_to_token_seconds=200)))
                result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
                case, = result["cases"]
                self.assertAlmostEqual(case["pooled"]["prefill"]["median_gain"], gain)
                self.assertTrue(case["meets_15_percent"])
                self.assertIs(case["clears_prefill_noise"], clears)
                summary = tool.profile.comparison(seconds, 4096)
                self.assertTrue(summary["meets_15_percent"])
                self.assertIs(summary["clears_noise"], clears)
                self.assertEqual(case["status"], "promising" if clears else "incomplete")
                self.assertEqual(result["status"], "incomplete")

    def test_pooled_noise_cannot_erase_first_session(self):
        session(self.first, "a")
        session(self.repeat, "b")
        session(self.parity, "c", mode="parity")
        edit(self.first, lambda r, m: r["steady"].update(seconds=2.2 if r["job"]["arm"] == "B" else 2))
        edit(self.repeat, lambda r, m: r["steady"].update(seconds=4))
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual(result["status"], "failed")
        case, = result["cases"]
        self.assertEqual(case["regressions"], ["first ABBA steady"])
        self.assertFalse(case["pooled"]["steady"]["regression"])
        checked = profile.confirm(self.first, self.repeat, self.parity)
        self.assertEqual(checked["results"][0]["decode_regressions"], case["regressions"])

    def test_parent_only_cannot_pass_even_with_full_coverage(self):
        session(self.first, "a", "confirm", switch="pipeline")
        session(self.repeat, "b", "confirm", switch="pipeline")
        session(self.parity, "c", "confirm", "parity", switch="pipeline")
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertTrue(result["coverage"][0]["primary_50_tokens_s"])
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("Missing comparison against chunked", result["reasons"][0])

    def test_switch_needs_activation_evidence(self):
        pair = arms.pair("chunked", "pipeline")

        def explicit(row, manifest):
            manifest["plan"].update(switch=None, arms=pair)
            for call in row.get("parity", [row]):
                arm = call.get("arm", row["job"]["arm"])
                call["prefill"]["settings"] = cases.settings(row["job"]["case"], arm, pair)

        for path, mode in ((self.first, "time"), (self.repeat, "time"), (self.parity, "parity")):
            session(path, path.name, "confirm", mode)
            edit(path, explicit)
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual(result["status"], "incomplete", result["reasons"])
        self.assertIn("Switch activation is unverified", result["reasons"][0])

    def test_fast_candidate_loses_one_decode_window_in_repeat(self):
        session(self.first, "a", "confirm")
        session(self.repeat, "b", "confirm")
        session(self.parity, "c", "confirm", "parity")
        for window, seconds in (("first", 2.15), ("steady", 2.0284)):
            with self.subTest(window=window):
                def regress(row, manifest):
                    case = row["job"]["case"]
                    if case["context"] == 32768 and case["mix"] == "code" and case["mtp"] and row["job"]["arm"] == "B":
                        row["first"]["seconds"] = row["steady"]["seconds"] = 2
                        row[window]["seconds"] = seconds

                edit(self.repeat, regress)
                result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
                self.assertTrue(result["coverage"][0]["primary_50_tokens_s"])
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["cases"][-1]["regressions"], [f"repeat ABBA {window}"])

    def test_screen_excludes_regressions_before_ranking_and_rechecks_archives(self):
        session(self.first, "a", "budgets")

        def faster(row, manifest):
            if row["job"]["arm"] == "B" and row["job"]["case"]["budget"] == 192 << 20:
                row["prefill"]["seconds"] -= 10
                row["first"]["seconds"] = 2.15

        edit(self.first, faster)
        report = profile.check(self.first)
        self.assertEqual(report["screen_budget_bytes"], 64 << 20)
        self.assertEqual(report["results"][2]["decode_regressions"], ["first ABBA first"])
        saved = self.first / "summary.json"
        archive = deepcopy(report)
        for row in archive["results"]:
            del row["decode_regressions"]
        archive["screen_budget_bytes"] = 192 << 20
        suite.write(saved, archive)
        self.assertEqual(profile.check(self.first), report)
        for bad in (dict(archive, screen_budget_bytes=64 << 20), dict(report, screen_budget_bytes=192 << 20)):
            suite.write(saved, bad)
            with self.assertRaisesRegex(ValueError, "saved summary"):
                profile.check(self.first)
        suite.write(saved, report)
        session(self.repeat, "b", "budgets")
        session(self.parity, "c", "budgets", "parity")
        edit(self.repeat, lambda r, m: r["steady"].update(seconds=2.0284 if r["job"]["arm"] == "B" else 2))
        self.assertIsNone(profile.check(self.repeat)["screen_budget_bytes"])
        self.assertIsNone(profile.confirm(self.first, self.repeat, self.parity)["screen_budget_bytes"])

    def test_full_matrix_with_one_miss(self):
        session(self.first, "a", "confirm")
        session(self.repeat, "b", "confirm")
        session(self.parity, "c", "confirm", "parity")
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual(result["status"], "promising", result["reasons"])
        self.assertEqual(result["schema"], "stbl-metal-prefill-qualification-2")
        group, = result["coverage"]
        self.assertEqual((group["covered"], group["missing"]), (12, []))
        self.assertTrue(group["primary_50_tokens_s"])
        self.assertFalse(result["default_qualified"])
        cmd = [sys.executable, "-B", tool.__file__, self.first, "--repeat", self.repeat, "--parity", self.parity]
        self.assertIn("PROMISING", subprocess.check_output(cmd, text=True))
        missed = dict(n=4096, context=8192, mix="code", mtp=True, budget=64 << 20)
        for directory in (self.first, self.repeat):
            edit(directory, lambda r, m: r["prefill"].update(seconds=90 + r["seq"] / 100)
                 if r["job"]["case"] == missed and r["job"]["arm"] == "B" else None)
        group, = tool.report(self.first, repeat=self.repeat, parity=self.parity)["coverage"]
        self.assertFalse(group["primary_50_tokens_s"])
        self.assertEqual(group["misses_50_tokens_s"], [missed])
        self.assertEqual(group["misses_15_percent"], [missed])

    def test_legacy_is_independent(self):
        with patch.dict(fixture.OPENED, slots=5120, parallel_crc=1), patch.object(cases, "SCHEMA", profile.LEGACY_SCHEMA):
            session(self.first, "a")
            session(self.repeat, "b")
            session(self.parity, "c", mode="parity")
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual(result["status"], "incomplete", result["reasons"])
        self.assertEqual(result["cases"][0]["status"], "promising")
        self.assertIsNone(result["coverage"][0]["primary_50_tokens_s"])
        session(self.repeat, "b")
        self.assertEqual(tool.report(self.first, repeat=self.repeat)["status"], "failed")

    def test_budget_sweep_does_not_pool_cases(self):
        session(self.first, "a", "budgets")
        report = tool.report(self.first)
        self.assertEqual(len(report["coverage"]), len(cases.BUDGETS))
        for group in report["coverage"]:
            self.assertEqual(group["covered"], 1)
            self.assertEqual(len(group["missing"]), 11)
            self.assertIsNone(group["primary_50_tokens_s"])
            self.assertEqual({c["budget"] for c in group["missing"]}, {group["budget"]})
        self.assertNotIn("screen_budget_bytes", report)

    def test_smoke_replay_withholds_performance(self):
        session(self.first, "a", "smoke")

        def simulated(row, manifest):
            row.update(backend="simulated", slots_argument=80, free=80)
            row["opened"]["slots"] = row["prefill"]["stats"]["slots"] = 80
            row["prefill"]["after"]["main"] = row["prefill"]["delta"]["main"] = [1000, 1400]
            prev = row["prefill"]
            for i, key in enumerate(("first", "steady"), 1):
                window = row[key]
                window.update(pos=17+2*i, tokens=[1, 1], before=prev["after"])
                window["delta"]["main"] = [600, 40]
                window["after"]["main"] = [1000+600*i, 1400+40*i]
                prev = window

        edit(self.first, simulated)
        report = tool.report(self.first)
        self.assertEqual(report["status"], "incomplete", report["reasons"])
        self.assertIn("Mock", report["reasons"][0])
        self.assertFalse(report["cases"])
        self.assertNotIn("tokens_s", json.dumps(report))

    def test_bad_or_incomplete_evidence(self):
        session(self.first, "a")
        path = self.first / "attempts.json"
        original = suite.load(path)
        for field, value, status in (("busy", ["other"], "contaminated"), ("exit", 1, "failed"),
                                     ("power", "battery", "contaminated"), ("thermal_warning", True, "contaminated"),
                                     ("flags", ["failed"], "contaminated")):
            with self.subTest(field=field):
                rows = deepcopy(original)
                rows[2]["health"][field] = value
                suite.write(path, rows)
                result = tool.report(self.first)
                self.assertEqual(result["status"], status)
                self.assertFalse(result["cases"])
        rows = deepcopy(original)
        rows[1]["health"]["memory"][1]["swapins"] += 1
        suite.write(path, rows)
        self.assertEqual(tool.report(self.first)["status"], "contaminated")
        for rows in (original[::-1], original * 2, [original[0]] * 4):
            suite.write(path, rows)
            self.assertEqual(tool.report(self.first)["status"], "failed")
        suite.write(path, original[:-1])
        self.assertEqual(tool.report(self.first)["status"], "incomplete")
        suite.write(path, original)
        suite.write(self.first / "summary.json", {"comparison": "stale"})
        self.assertEqual(tool.report(self.first)["status"], "failed")
        path.write_text('[{"seq":1,"seq":2}]')
        self.assertIn("duplicate", tool.report(self.first)["reasons"][0])
        path.write_text('[{"seconds":1e999}]')
        self.assertEqual(tool.report(self.first)["status"], "failed")
        path.write_text("[" * 100000 + "]" * 100000)
        self.assertEqual(tool.report(self.first)["status"], "failed")
        rows = deepcopy(original)
        del rows[1]["health"]["vm_preflight"]
        suite.write(path, rows)
        self.assertIn("missing field 'vm_preflight'", tool.report(self.first)["reasons"][0])
        path.unlink()
        self.assertEqual(tool.report(self.first)["status"], "incomplete")

    def test_stale_repeat_and_policy_changes(self):
        session(self.first, "a")

        def relabel(row, manifest):
            source = suite.load(self.first / f"{row['seq']:03}.json")
            row.update(open_seconds=source["open_seconds"], first=source["first"], steady=source["steady"])

        self.assertEqual(tool.report(self.first, repeat=self.first)["status"], "failed")
        self.assertEqual(tool.report(self.first, revision="f" * 40)["status"], "failed")
        self.assertEqual(tool.report(self.first, library="f" * 64)["status"], "failed")
        for name, change in {
            "revision": lambda r, m: m["host"].update(revision="f" * 40),
            "machine": lambda r, m: m["host"].update(machine="other"),
            "library": lambda r, m: m["build"].update(library="2" * 64),
            "compiler": lambda r, m: m.update(compiler="changed"),
            "budget": lambda r, m: m["plan"].update(mib=128),
            "arm": lambda r, m: m["plan"].update(switch="pipeline"),
            "slots": lambda r, m: r["opened"].update(slots=5120),
            "CRC": lambda r, m: r["prefill"]["stats"].update(parallel_crc=1),
            "relabel": relabel,
            "counter": lambda r, m: r["first"]["before"].update(main=[100, 1]),
            "output": lambda r, m: r["steady"].update(next=2),
            "backend": lambda r, m: r.update(backend="simulated"),
        }.items():
            with self.subTest(name=name):
                session(self.repeat, "b")
                edit(self.repeat, change)
                result = tool.report(self.first, repeat=self.repeat)
                self.assertEqual(result["status"], "failed", result["reasons"])
                self.assertFalse(result["cases"])

    def test_copied_workers(self):
        session(self.first, "a")
        rows = [suite.load(self.first / f"{i:03}.json") for i in range(4)]
        session(self.repeat, "b")
        session(self.parity, "c", mode="parity")
        clean = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual(clean["status"], "incomplete")
        self.assertEqual(clean["cases"][0]["status"], "promising")
        for directory, order in ((self.repeat, (0, 1, 2, 3)), (self.repeat, (3, 2, 1, 0)), (self.first, (0, 1, 1, 0))):
            with self.subTest(directory=directory.name, order=order):
                session(self.first, "a")
                session(self.repeat, "b")
                # Keep the labels of the new slot and take the measurements from another one.
                edit(directory, lambda r, m: r.update({k: v for k, v in rows[order[r["seq"]]].items()
                                                       if k not in ("seq", "pid", "job", "manifest")}))
                result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
                self.assertEqual(result["status"], "failed")
                self.assertIn("duplicate timing worker", result["reasons"][0])

    def test_trace_and_cli(self):
        for directory, mode in zip((self.first, self.repeat, self.parity, self.trace),
                                   ("time", "time", "parity", "trace")):
            combo.session(directory, mode, directory.name)
        edit(self.repeat, lambda r, m: r.update(pid=r["pid"] + 10, open_seconds=9.99))
        cmd = [sys.executable, "-B", Path(tool.__file__), self.first, "--repeat", self.repeat,
               "--parity", self.parity, "--trace", self.trace]
        text = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        self.assertEqual(text.returncode, 1)
        self.assertIn("diagnostic build only", text.stdout)
        data = subprocess.run([*cmd, "--json"], stdout=subprocess.PIPE)
        self.assertEqual(data.returncode, 1)
        self.assertEqual(data.stdout, subprocess.run([*cmd, "--json"], stdout=subprocess.PIPE).stdout)
        result = json.loads(data.stdout)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(len(result["cases"][0]["pooled"]["prefill"]["gains"]), 4)
        self.assertIsNone(result["cases"][0]["meets_15_percent"])
        self.assertFalse(result["default_qualified"])
        combo.session(self.trace, "trace", "d", companion="2" * 64)
        bad = subprocess.run([*cmd, "--json"], stdout=subprocess.PIPE)
        self.assertEqual(bad.returncode, 1)
        self.assertEqual(json.loads(bad.stdout)["status"], "failed")

    def test_latency_join(self):
        session(self.first, "a")
        reports = app_reports(self.first)
        paths = self.write(reports)
        result = tool.report(self.first, latency=[paths])
        self.assertIn("latency", result, result["reasons"])
        self.assertEqual(len(result["latency"][0]["results"]), 7)
        mixed = deepcopy(reports)
        for report in mixed:
            report[bf16.FIELD] = True
            for run in report["runs"]:
                run[bf16.FIELD] = True
                run["prefill_settings"][bf16.VARIABLE] = "1"
        latency.compare(mixed)
        self.assertEqual(tool.report(self.first, latency=[self.write(mixed)])["status"], "failed")
        self.write(reports)
        self.assertFalse(result["latency"][0]["results"][0]["ttft_s"]["regression"])
        self.assertEqual(tool.report(self.first, latency=[paths, paths])["status"], "failed")
        for field, value in (("ctx", 16384), ("mix", ["code-c-1"]), ("tokenizer_sha256", "2" * 64),
                             ("tokenizer_pin", "b" * 40), ("backend", "mock")):
            with self.subTest(field=field):
                changed = [dict(r, **{field: value}) for r in reports]
                self.assertEqual(tool.report(self.first, latency=[self.write(changed)])["status"], "failed")
        for r in reports:
            for run in r["runs"]:
                run["turns"][0]["calls"][0]["metal"]["parallel_crc"] = 1
        self.assertEqual(tool.report(self.first, latency=[self.write(reports)])["status"], "failed")

    def test_scenario_coverage(self):
        session(self.first, "a")
        result = tool.report(self.first)
        self.assertIn("for fresh, sessions, cancel.", "\n".join(result["reasons"]))
        result = tool.report(self.first, latency=[self.write(app_reports(self.first))])
        self.assertIn("for sessions, cancel.", "\n".join(result["reasons"]))

    def test_application_regressions(self):
        session(self.first, "a")
        for key, slow in (("first_text_s", 3.9), ("ttft_s", 2.6), ("engine_ttft_s", 1.3)):
            with self.subTest(key=key):
                reports = app_reports(self.first)
                for report in reports[1:3]:
                    report["runs"][3]["turns"][0][key] = slow
                result = tool.report(self.first, latency=[self.write(reports)])
                self.assertTrue(result["latency"][0]["results"][3][key]["regression"])
                self.assertIn(f"beyond noise in {key}.", "\n".join(result["reasons"]))
                line, = (t for t in tool.readable(result) if "(regression)" in t)
                self.assertIn(key, line)

    def test_edited_host_keeps_a_cache_policy(self):
        # Without a policy for other devices, a changed host would skip the check of the recorded slots.
        for change in (dict(chip="Other"), dict(chip="Apple M5 Pro "), dict(memory_bytes=64 << 30)):
            session(self.first, "a")
            edit(self.first, lambda row, manifest: manifest["host"].update(change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "default capacity"):
                profile.check(self.first)
        with patch.dict(fixture.OPENED, slots=5120):
            session(self.first, "a")
            with self.assertRaisesRegex(ValueError, "default capacity"):
                profile.check(self.first)
            edit(self.first, lambda row, manifest: manifest["host"].update(chip="Other"))
            self.assertEqual(profile.check(self.first)["results"][0]["runs"][0]["slots"], 5120)

    def test_capacity_observation(self):
        session(self.first, "a", "confirm")
        manifest = suite.load(self.first / "manifest.json")
        build = manifest["build"]
        del build["tokenizer"]
        scan = scans.ScanTests()
        scan.setUp()
        self.addCleanup(scan.doCleanups)

        def observation(arm, slots=3840):
            policy = 3 if slots == 3840 else 2
            with patch.object(capacity_scan, "m5_defaults", lambda context: m5_defaults(context, policy)):
                _, _, data = scan.invoke("--capacities", str(slots), "--contexts", "32768", "--expect-default",
                                         memory=48 << 30)
            budget = 0 if arm == "chunked" else 64 << 20
            data.update(platform="darwin", schema_version=5, model=manifest["model"], arm=arm, build=build,
                        activation="unverified", layer_prefill_bytes=budget, library_sha256=build["library"],
                        config_sha256=build["checkpoint"]["config_sha256"], largest_fit={}, vm_quiet_seconds=60)
            for row in data["runs"]:
                row.update(status="observed", fits=None, vm_preflight=fixture.health()["vm_preflight"])
                stats = dict(fixture.OPENED, slots=slots)
                if budget:
                    row["estimated_bytes"]["span_budget"] = budget
                    row["estimated_bytes"]["subtotal"] += budget
                    stats.update(spans=43, span_capacity=776, span_bytes=66760832)
                row["measured"].update(prefill_settings=arms.arm_settings(arm, budget), prefill=stats)
            return data

        reports = [observation(arm) for arm in ("chunked", "layer")]
        result = tool.report(self.first, capacity=self.write(reports))
        self.assertIn("capacity", result, result["reasons"])
        self.assertEqual(result["capacity"]["status"], "observed")
        self.assertIsNone(result["capacity"]["fits"])
        self.assertFalse(result["default_qualified"])
        self.assertTrue(result["capacity"]["expect_default"])
        explicit = deepcopy(reports)
        for report in explicit:
            report["expect_default"] = False
            for row in report["runs"]:
                row["measured"]["slots_argument"] = 3840
        result = tool.report(self.first, capacity=self.write(explicit))
        self.assertFalse(result["capacity"]["expect_default"])
        self.assertIn("Explicit slot requests", " ".join(result["reasons"]))
        for pair in ((reports[0], explicit[1]), (reports[0], scans.previous(reports[1])),
                     list(map(scans.previous, reports)), (dict(reports[0], chip="Other"), reports[1])):
            self.assertEqual(tool.report(self.first, capacity=self.write(pair))["status"], "failed")
        # A historical fit with library and config hashes still lacks the complete
        # build identity and cannot qualify a default in this report.
        with patch.object(cases, "SCHEMA", "stbl-metal-prefill-2"):
            session(self.repeat, "b", "confirm")
        old = [scans.previous(observation(arm, 4096)) for arm in ("chunked", "layer")]
        result = tool.report(self.repeat, capacity=self.write(old))
        self.assertEqual(result["capacity"]["schema_version"], 3)
        for report in old:
            for key in ("arm", "activation", "build", "vm_quiet_seconds"):
                del report[key]
            report.update(schema_version=2, largest_fit={"32768": dict(mtp_off=4096, mtp_on=4096)})
            for row in report["runs"]:
                row.update(status="fit", fits=True)
                del row["measured"]["prefill_settings"]
        explicit_old = [dict(scans.legacy(r), expect_default=False) for r in old]
        for pair in (old, explicit_old):
            result = tool.report(self.repeat, capacity=self.write(pair))
            self.assertIn("capacity", result, result["reasons"])
            self.assertIsNone(result["capacity"]["fits"])
            self.assertIn("Legacy", result["capacity"]["limitation"])
            self.assertIn("Legacy library and config match only", "\n".join(tool.readable(result)))
        del old[0]["config_sha256"]
        self.assertEqual(tool.report(self.repeat, capacity=self.write(old))["status"], "failed")
        # The scan records an alarm in the last sample only as the status of the probe.
        for alarm in ("compression", "counter_reset", "missing_counters"):
            with self.subTest(alarm=alarm):
                late = deepcopy(reports)
                late[1]["runs"][1]["status"] = alarm
                self.assertEqual(tool.report(self.first, capacity=self.write(late))["status"], "contaminated")
        reports[1]["runs"][1]["vm"]["alarm"] = True
        self.assertEqual(tool.report(self.first, capacity=self.write(reports))["status"], "contaminated")
        del reports[1]["runs"][1]["vm"]["alarm"]
        for report in reports:
            for row in report["runs"]:
                row["measured"]["prefill"]["parallel_crc"] = 1
        self.assertEqual(tool.report(self.first, capacity=self.write(reports))["status"], "failed")


if __name__ == "__main__":
    unittest.main()
