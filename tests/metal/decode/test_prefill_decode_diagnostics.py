"""Synthetic captures for the offline decode diagnostic. No model, device or measured performance."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_prefill_profile as profile
import prefill_cases as cases
import prefill_decode_diagnostics as tool
import prefill_qualification as qualification
import run_suite_session as suite
import test_prefill_combinations as combo
import test_prefill_profile as fixture
from test_prefill_qualification import edit, session


def counters(row, manifest):
    # Use distinct, exactly representable slot deltas. The prefill totals are already nonzero.
    manifest["compiler"] = "clang"
    manifest["source"]["tokenizer_version"] = "0.22.2"
    if "parity" in row:
        return
    i = row["job"]["index"]
    offset = (row["seq"] + 64 * (int(manifest["session"][0], 16) - 10)) / 4096
    previous = row["prefill"]
    for j, key in enumerate(("first", "steady"), 1):
        window = row[key]
        misses = [30, 50, 110, 70][i] * j
        draft = [1120 - misses, misses] if row["job"]["case"]["mtp"] else [0, 0]
        read = [2, 4, 7, 3][i] * j / 64
        delta = dict(main=[40960 - misses, misses], draft=draft,
                     seconds=[0, j/128, 0, j/32, read, j/2 + offset, 0, j/256, 0])
        before = previous["after"]
        after = {k: [x + y for x, y in zip(before[k], delta[k], strict=True)] for k in before}
        window.update(before=before, after=after, delta=delta)
        previous = window


def capture(path, key, matrix="screen", mode="time", switch=None):
    session(path, key, matrix, mode, switch)
    edit(path, counters)


def rebase(row, deltas):
    """Give both windows new deltas and shift their snapshots to follow the row's own prefill."""
    before = row["prefill"]["after"]
    for key, delta in zip(profile.WINDOWS, deltas, strict=True):
        after = {k: [x + y for x, y in zip(before[k], delta[k], strict=True)] for k in before}
        row[key].update(before=before, after=after,
                        delta={k: [y - x for x, y in zip(before[k], after[k])] for k in before})
        before = after


class Diagnostics(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.first, self.repeat, self.parity, self.trace = (Path(temp.name) / k for k in "abcd")

    def rejected(self, result, status="failed"):
        self.assertEqual(result["status"], status, result["reasons"])
        self.assertFalse(result["default_qualified"])
        self.assertIsNone(result["regression"])
        self.assertIsNone(result["direct_chunked_regression"])
        self.assertEqual(result["cases"], [])
        self.assertNotIn("wall_s", json.dumps(result))

    def test_combination_loses_both_windows(self):
        arms = dict(A="chunked", B="batch-swiglu+pipeline")

        def change(row, manifest):
            manifest["plan"]["arms"] = arms
            job = row["job"]
            row["prefill"]["settings"] = cases.settings(job["case"], job["arm"], arms)
            if job["arm"] == "B":
                row["prefill"]["seconds"] = 72.6
                row["first"]["seconds"] = 2.15
                row["steady"]["seconds"] = 2.0284

        for key, path in (("a", self.first), ("b", self.repeat)):
            capture(path, key)
            edit(path, change)
        result = tool.report(self.first, repeat=self.repeat)
        self.assertEqual(result["status"], "regression", result["reasons"])
        self.assertTrue(result["direct_chunked_regression"])
        self.assertFalse(result["default_qualified"])
        case, = result["cases"]
        self.assertEqual([r["arm"] for r in case["runs"]], list("ABBAABBA"))
        self.assertEqual(list(case["groups"]), ["first ABBA", "repeat ABBA", "pooled"])
        self.assertEqual(len(case["regressions"]), 6)
        for group in case["groups"].values():
            self.assertEqual(group["first"]["median_slowdown"], .075)
            self.assertEqual(group["steady"]["median_slowdown"], .0142)
            self.assertTrue(group["first"]["regression"] and group["steady"]["regression"])
        first = case["groups"]["pooled"]["first"]["metrics"]
        self.assertEqual(first["expert_read_s"]["paired_B_minus_A"], [2/64, 4/64] * 2)
        self.assertEqual(first["main_hits"]["paired_B_minus_A"], [-20, -40] * 2)
        self.assertEqual(first["main_misses"]["median_B_minus_A"], 30)
        self.assertEqual(first["main_lookups"]["B"], 40960)
        self.assertEqual(first["draft_lookups"]["B"], 0)
        self.assertEqual(case["groups"]["pooled"]["steady"]["metrics"]["expert_read_s"]["A"], 5/64)
        run = case["runs"][0]["first"]
        self.assertEqual([run[name + "_s"] for name in tool.SLOTS], [2/64, 1/32, 1/128, 1/2, 1/256])
        text = "\n".join(tool.readable(result))
        for note in ("7.50%", "1.42%", "expert_read +46.875", "REGRESSION", "overlap", "Missing matched"):
            self.assertIn(note, text)
        args = [sys.executable, "-B", tool.__file__, self.first, "--repeat", self.repeat]
        self.assertEqual(subprocess.run(args, capture_output=True).returncode, 1)

    def test_partial_matrix_is_never_observed(self):
        for key, path, mode in (("a", self.first, "time"), ("b", self.repeat, "time"), ("c", self.parity, "parity")):
            capture(path, key, mode=mode)
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["reasons"], ["Missing the full 12-case confirmation matrix."])
        self.assertIsNone(result["direct_chunked_regression"])

    def test_confirm_keeps_mtp_and_32k_separate(self):
        for key, path, mode in (("a", self.first, "time"), ("b", self.repeat, "time"), ("c", self.parity, "parity")):
            capture(path, key, "confirm", mode)
        args = [sys.executable, "-B", tool.__file__, self.first, "--repeat", self.repeat, "--parity", self.parity]
        data = subprocess.check_output([*args, "--json"])
        self.assertEqual(data, subprocess.check_output([*args, "--json"]))
        result = json.loads(data)
        self.assertEqual(result["status"], "observed")
        self.assertFalse(result["default_qualified"])
        self.assertIs(result["regression"], False)
        self.assertIs(result["direct_chunked_regression"], False)
        self.assertIsNone(tool.report(self.first, repeat=self.repeat)["direct_chunked_regression"])
        self.assertEqual([r["case"] for r in result["cases"]], cases.cases("confirm", 64))
        for row in result["cases"]:
            c = row["case"]
            self.assertEqual(row["slots"], 3840 if c["context"] == 32768 else 4608)
            values = row["groups"]["pooled"]["first"]["metrics"]
            self.assertEqual(values["draft_lookups"]["A"], 1120 if c["mtp"] else 0)
            self.assertEqual(values["draft_hits"]["median_B_minus_A"], -30 if c["mtp"] else 0)
            self.assertEqual(values["draft_misses"]["median_B_minus_A"], 30 if c["mtp"] else 0)
        target = cases.cases("confirm", 64)[-1]

        def regress(row, manifest):
            if row["job"]["case"] == target and row["job"]["arm"] == "B":
                row["steady"]["seconds"] = 2.0284

        edit(self.repeat, regress)
        result = tool.report(self.first, repeat=self.repeat, parity=self.parity)
        self.assertEqual([r["case"] for r in result["cases"] if r["regressions"]], [target])
        self.assertEqual(result["cases"][-1]["regressions"], ["repeat ABBA steady"])
        self.assertEqual(result["status"], "regression")

    def test_drift_and_exact_noise_boundary(self):
        capture(self.first, "a")
        capture(self.repeat, "b")
        edit(self.first, lambda r, m: r["first"].update(seconds=[9.5, 10.45, 11.55, 10.5][r["seq"]]))
        edit(self.first, lambda r, m: r["steady"].update(seconds=2.15 if r["job"]["arm"] == "B" else 2))
        edit(self.repeat, lambda r, m: r["steady"].update(seconds=4))
        result = tool.report(self.first, repeat=self.repeat)
        case, = result["cases"]
        self.assertEqual(case["regressions"], ["first ABBA steady"])
        self.assertEqual(case["groups"]["first ABBA"]["first"]["noise"], .1)
        self.assertFalse(case["groups"]["pooled"]["steady"]["regression"])
        self.assertTrue(result["regression"])
        edit(self.first, lambda r, m: r["first"].update(seconds=[9.5, 10.451, 11.551, 10.5][r["seq"]]))
        self.assertTrue(tool.report(self.first)["cases"][0]["groups"]["first ABBA"]["first"]["regression"])

    def test_only_pooled_exceeds_noise(self):
        # Both per-session checks clear. The pooled medians change the denominators of the ranges.
        for key, path, wall in (("a", self.first, [10.5, 11.55, 10.55, 10.5]),
                                ("b", self.repeat, [9.5, 10.45, 11.55, 10.5])):
            capture(path, key)
            edit(path, lambda r, m: r["first"].update(seconds=wall[r["seq"]]))
        report = tool.report(self.first, repeat=self.repeat)
        self.assertEqual(report["status"], "regression")
        self.assertEqual(report["cases"][0]["regressions"], ["pooled first"])
        first = report["cases"][0]["groups"]["pooled"]["first"]
        self.assertAlmostEqual(first["metrics"]["wall_s"]["median_B_minus_A"], 1)
        self.assertEqual(first["median_slowdown"], .1)

    def test_parent_and_missing_evidence(self):
        capture(self.first, "a", switch="pipeline")
        report = tool.report(self.first)
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["direct_chunked_regression"])
        self.assertEqual(list(report["cases"][0]["groups"]), ["first ABBA"])
        args = [sys.executable, "-B", tool.__file__, self.first]
        text = subprocess.run(args, text=True, capture_output=True)
        self.assertEqual(text.returncode, 1)
        for note in ("Parent comparison", "against chunked", "Missing independent", "parity", "trace", "unqualified"):
            self.assertIn(note, text.stdout)
        edit(self.first, lambda r, m: r["first"].update(seconds=3 if r["job"]["arm"] == "B" else 2))
        report = tool.report(self.first)
        self.assertTrue(report["regression"])
        self.assertIsNone(report["direct_chunked_regression"])
        self.rejected(tool.report(self.first, repeat=self.repeat), "incomplete")
        self.assertEqual(subprocess.run([*args, "--repeat", self.first, "--repeat", self.repeat],
                                        capture_output=True).returncode, 2)

    def test_matched_trace_and_parity_are_never_timing_samples(self):
        for path, mode in ((self.first, "time"), (self.parity, "parity"), (self.trace, "trace")):
            combo.session(path, mode, path.name)
            edit(path, counters)
        result = tool.report(self.first, parity=self.parity, trace=self.trace)
        self.assertEqual(result["status"], "incomplete", result["reasons"])
        self.assertEqual(result["activation"], "diagnostic build only")
        self.assertEqual(len(result["cases"][0]["runs"]), 4)
        edit(self.trace, lambda r, m: m.update(timing_library="2" * 64))
        self.rejected(tool.report(self.first, trace=self.trace))
        self.rejected(tool.report(self.trace))
        self.rejected(tool.report(self.parity))

    def test_historical_summary_and_cache_policy(self):
        with (patch.dict(fixture.OPENED, slots=5120, parallel_crc=1),
              patch.object(cases, "SCHEMA", profile.LEGACY_SCHEMA)):
            capture(self.first, "a", "budgets")
            capture(self.repeat, "b", "budgets")
        summary = profile.check(self.first)
        for row in summary["results"]:
            del row["decode_regressions"]
        suite.write(self.first / "summary.json", summary)
        result = tool.report(self.first, repeat=self.repeat)
        self.assertEqual([r["case"]["budget"] >> 20 for r in result["cases"]], list(cases.BUDGETS))
        self.assertTrue(all((r["slots"], r["parallel_crc"]) == (5120, 1) for r in result["cases"]))
        capture(self.repeat, "b", "budgets")
        self.rejected(tool.report(self.first, repeat=self.repeat))
        edit(self.repeat, lambda r, m: m.update(schema=profile.LEGACY_SCHEMA))
        self.rejected(tool.report(self.repeat))
        summary["results"][0]["runs"][0]["first"]["seconds"] += 1
        suite.write(self.first / "summary.json", summary)
        self.rejected(tool.report(self.first))

    def test_previous_serial_policy(self):
        with patch.object(cases, "SCHEMA", "stbl-metal-prefill-2"):
            capture(self.first, "a", "confirm")
        result = tool.report(self.first)
        self.assertEqual({r["slots"] for r in result["cases"]}, {4096, 4608})
        capture(self.repeat, "b", "confirm")
        self.rejected(tool.report(self.first, repeat=self.repeat))
        edit(self.first, lambda r, m: m.update(schema=cases.SCHEMA))
        self.rejected(tool.report(self.first))

    def test_resealed_inconsistencies(self):
        capture(self.first, "a")
        for name, change in {
            "compiler": lambda r, m: m.update(compiler="other"),
            "explicit": lambda r, m: r.update(slots_argument=r["free"]),
            "outputs": lambda r, m: r["steady"].update(next=2),
            "cache": lambda r, m: r["opened"].update(parallel_crc=1),
            "counter": lambda r, m: r["first"]["delta"].update(main=[40960, 0]),
            "continuity": lambda r, m: r["steady"]["before"].update(main=[0, 0]),
            "wrong slot": lambda r, m: r["first"]["delta"]["seconds"].__setitem__(4, .1),
            "wrong unit": lambda r, m: r["steady"].update(seconds=.5),
            "extra field": lambda r, m: r["first"]["delta"].update(times=[0] * 9),
            "draft off": lambda r, m: r["steady"]["after"].update(draft=[1, 0]),
            "label": lambda r, m: r["job"]["case"].update(mtp=0),
            "mock": lambda r, m: r.update(backend="simulated"),
            "synthetic": lambda r, m: r.update(synthetic=True),
        }.items():
            with self.subTest(name=name):
                capture(self.repeat, "b")
                edit(self.repeat, change)
                self.rejected(tool.report(self.first, repeat=self.repeat))
        self.rejected(tool.report(self.first, revision="b" * 40))
        self.rejected(tool.report(self.first, library="b" * 64))

    def test_impossible_mtp_counters(self):
        capture(self.first, "a", "confirm")
        for group, hits in (("draft", 1), ("draft", 1121), ("draft", 7 * 8 * 129), ("main", 1), ("main", 10**6)):
            with self.subTest(group=group, hits=hits):
                def change(row, manifest):
                    if row["seq"] == 4:
                        w = row["steady"]
                        w["delta"][group] = [hits, 0]
                        a, b = w["before"][group]
                        w["after"][group] = [a + hits, b]

                edit(self.first, counters)
                edit(self.first, change)
                self.rejected(tool.report(self.first))

    def test_duplicate_and_contaminated_evidence(self):
        capture(self.first, "a")
        capture(self.repeat, "b")
        self.rejected(tool.report(self.first, repeat=self.first))
        source = suite.load(self.first / "000.json")

        def replay(row, manifest):
            if row["seq"] == 0:
                row.update(first=source["first"], steady=dict(source["steady"], seconds=2.1))

        edit(self.repeat, replay)
        self.assertIn("duplicate decode window", tool.report(self.first, repeat=self.repeat)["reasons"][0])
        edit(self.repeat, lambda r, m: r.update(open_seconds=9.99, steady=source["steady"]) if not r["seq"] else None)
        self.assertIn("duplicate timing worker", tool.report(self.first, repeat=self.repeat)["reasons"][0])
        path = self.first / "attempts.json"
        original = suite.load(path)
        for field, value in (("busy", ["other"]), ("flags", ["flagged"]), ("thermal_warning_at_end", True)):
            rows = deepcopy(original)
            rows[-1]["health"][field] = value
            suite.write(path, rows)
            self.rejected(tool.report(self.first), "contaminated")
        rows = deepcopy(original)
        rows[2]["health"]["memory"][-1]["swapins"] += 1
        suite.write(path, rows)
        self.rejected(tool.report(self.first), "contaminated")
        rows = deepcopy(original)
        rows[0]["health"]["seconds"] = 114.9
        suite.write(path, rows)
        self.rejected(tool.report(self.first))
        del rows[0]["health"]["seconds"]
        suite.write(path, rows)
        self.assertIn("missing field 'seconds'", tool.report(self.first)["reasons"][0])
        suite.write(path, original[:-1])
        self.rejected(tool.report(self.first), "incomplete")
        suite.write(path, original + original)
        self.rejected(tool.report(self.first))
        suite.write(path, original)
        (self.first / "002.log").write_bytes(b"changed")
        self.rejected(tool.report(self.first))
        path.write_text('[{"seq":1,"seq":1}]')
        self.assertIn("duplicate JSON field", tool.report(self.first)["reasons"][0])
        path.write_text('[{"seconds":1e999}]')
        self.rejected(tool.report(self.first))

    def test_rebased_window_cannot_hide_regression(self):
        capture(self.first, "a")
        edit(self.first, lambda r, m: r["first"].update(seconds=2.3 if r["job"]["arm"] == "B" else 2))
        result = tool.report(self.first)
        self.assertEqual(result["cases"][0]["regressions"], ["first ABBA first"])
        source = suite.load(self.first / "000.json")

        def replay(row, manifest):
            if row["seq"] == 1:
                rebase(row, [source[k]["delta"] for k in profile.WINDOWS])
                self.assertNotEqual(row["first"]["before"], source["first"]["before"])
                row["first"]["seconds"] = 2.0001

        edit(self.first, replay)
        result = tool.report(self.first)
        self.rejected(result)
        self.assertEqual(result["reasons"], ["duplicate decode window in first worker 1 (first)"])
        self.assertEqual(qualification.report(self.first)["status"], "failed")
        with self.assertRaisesRegex(ValueError, "duplicate decode window"):
            profile.check(self.first)

    def test_rebased_window_in_repeat_blocks_confirmation_and_budget_screen(self):
        capture(self.first, "a", "budgets")
        capture(self.repeat, "b", "budgets")
        capture(self.parity, "c", "budgets", "parity")
        source = suite.load(self.first / "000.json")

        def replay(row, manifest):
            if row["seq"] == 1:
                rebase(row, [source["first"]["delta"], row["steady"]["delta"]])
                row["first"]["seconds"] = 1.91

        edit(self.repeat, replay)
        self.assertIsNotNone(profile.check(self.repeat)["screen_budget_bytes"])
        with self.assertRaisesRegex(ValueError, "duplicate decode window in repeat worker 1"):
            profile.confirm(self.first, self.repeat, self.parity)
        for reporter in (tool, qualification):
            result = reporter.report(self.first, repeat=self.repeat, parity=self.parity)
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["cases"])
            self.assertIn("duplicate decode window in repeat worker 1", result["reasons"][0])

    def test_slots_fit_in_window(self):
        for change, reason in (({5: 1.75}, "slots exceed"), ({7: 0}, "stale head")):
            capture(self.first, "a")

            def slots(row, manifest):
                deltas = [row[k]["delta"] for k in profile.WINDOWS]
                for i, value in change.items():
                    deltas[1]["seconds"][i] = value
                rebase(row, deltas)
                self.assertLess(max(deltas[1]["seconds"]), row["steady"]["seconds"])

            edit(self.first, slots)
            result = tool.report(self.first)
            self.rejected(result)
            self.assertIn(reason, result["reasons"][0])
            self.assertEqual(qualification.report(self.first)["status"], "failed")
            with self.assertRaisesRegex(ValueError, reason):
                profile.check(self.first)

    def test_missing_sessions_are_named(self):
        capture(self.first, "a")
        self.assertEqual(tool.report(self.repeat)["reasons"], ["Missing manifest.json in the first session"])
        for role, path in (("repeat", self.repeat), ("parity", self.parity), ("trace", self.trace)):
            result = tool.report(self.first, **{role: path})
            self.rejected(result, "incomplete")
            self.assertEqual(result["reasons"], [f"Missing manifest.json in the {role} session"])
            self.assertEqual(qualification.report(self.first, **{role: path})["reasons"], result["reasons"])
        capture(self.repeat, "b")
        (self.repeat / "002.json").unlink()
        result = tool.report(self.first, repeat=self.repeat)
        self.rejected(result, "incomplete")
        self.assertEqual(result["reasons"], ["Missing 002.json in the repeat session"])

    def test_changed_worker_after_session_checks(self):
        capture(self.first, "a")
        verified = tool.evidence.sessions(self.first)
        path = self.first / "000.json"
        row = suite.load(path)
        row["steady"]["seconds"] = 5
        suite.write(path, row)
        with patch.object(tool.evidence, "sessions", return_value=verified):
            result = tool.report(self.first)
        self.rejected(result)
        self.assertIn("worker 0 changed during analysis", result["reasons"][0])
        for name in ("manifest.json", "attempts.json"):
            capture(self.first, "a")
            data = suite.load(self.first / name)
            (data if name == "manifest.json" else data[0]).update(note="changed")
            suite.write(self.first / name, data)
            with patch.object(tool.evidence, "sessions", return_value=verified):
                result = tool.report(self.first)
            self.rejected(result)
            self.assertIn("session changed during analysis", result["reasons"][0])

    def test_fixture_cannot_supply_performance(self):
        session(self.first, "a")
        self.rejected(tool.report(self.first))
        session(self.first, "a", "smoke")

        def simulate(row, manifest):
            row.update(backend="simulated", slots_argument=80, free=80)
            pf = row["prefill"]
            row["opened"]["slots"] = pf["stats"]["slots"] = 80
            pf["after"]["main"] = pf["delta"]["main"] = [1000, 1400]
            for i, key in enumerate(("first", "steady"), 1):
                w = row[key]
                w.update(pos=17+2*i, tokens=[1, 1], before=pf["after"])
                w["delta"]["main"] = [600, 40]
                w["after"]["main"] = [1000+600*i, 1400+40*i]
                pf = w

        edit(self.first, simulate)
        self.rejected(tool.report(self.first), "incomplete")


if __name__ == "__main__":
    unittest.main()
