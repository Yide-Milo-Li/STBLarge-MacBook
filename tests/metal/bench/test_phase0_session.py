#!/usr/bin/env python3
"""Host test of the Phase 0 session tooling: phase0_report.py and run_phase0_session.py.

    make -C metal test-session
    python3 tests/metal/bench/test_phase0_session.py [--external DIR]

Needs no Metal. The reader is tested on the archived first baseline, on copies of it with fields
redacted the way an external contributor's files had them, and on the archived reports of the
dispatcher's variant benchmark. The runner is tested end to end against fake_phase0_bench.py, in a
git checkout the test makes for itself, so the revision check runs on a real clean and a real
changed checkout.

--external DIR also reads result files that are not in the repository (three or more runs of one
machine) and checks that they summarize; without it that case is skipped.
"""

import copy
import datetime
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import phase0_report as report  # noqa: E402

BASELINE = os.path.join(REPO, "docs", "metal", "phase0-m5pro-results.json")
VARIANT_REPORTS = [os.path.join(REPO, "docs", "metal", "phase2.3-m5pro-bench-run%d.json" % n) for n in (1, 2, 3, 4)]
LM_HEAD = "gemv.benchmarks[lm_head [248320,2048]]."
# What the contributor's files had replaced by the string "redacted".
REDACTED_FIELDS = ["fs_free_bytes", "vm_external_bytes", "vm_reclaimable_bytes"]
EXTERNAL_DIR = None

CONFIGS = ["baseline", "gemv", "gemv-f11-first", "gemv-warm", "gemv-safe", "probe"]


def baseline():
    with open(BASELINE, encoding="utf-8") as handle:
        return json.load(handle)


class Files(unittest.TestCase):
    """A temporary directory and a way to put result files into it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="phase0-session-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as handle:
            if isinstance(data, str):
                handle.write(data)
            else:
                json.dump(data, handle)
        return path

    def runs(self, edits):
        """One file per element of `edits`, each the baseline after edit(data)."""
        paths = []
        for index, edit in enumerate(edits):
            data = baseline()
            if edit:
                edit(data)
            paths.append(self.write("run%d.json" % index, data))
        return [report.load(path) for path in paths]


class Reader(Files):
    def test_first_version_file(self):
        result = report.load(BASELINE)
        self.assertEqual(result.version, "first")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.redacted, [])
        self.assertEqual(result.values[LM_HEAD + "bf16_p50_us"], 3438.85)
        self.assertEqual(result.values["ssd.pread_random_2mib_qd[16].gbps"], 13.87)
        self.assertEqual(result.values["memory.cpu_scaling[1].read_gbps"], baseline()["memory"]["cpu_scaling"][0]["read_gbps"])
        self.assertEqual(result.facts["device.gpu_name"], "Apple M5 Pro")
        self.assertIs(result.facts["device.has_unified_memory"], True)
        self.assertNotIn("device.has_unified_memory", result.values)

    def test_current_version_file(self):
        def edit(data):
            data["status"] = "ok"
            data["build"] = {"kernel_sha256": "ab", "math_mode": "MTLMathModeFast"}
        result = self.runs([edit])[0]
        self.assertEqual(result.version, "current")
        self.assertEqual(result.get("build.math_mode"), "MTLMathModeFast")

    def test_redacted_fields_are_not_numbers(self):
        def edit(data):
            for field in REDACTED_FIELDS:
                data["device"][field] = "redacted"
        result = self.runs([edit])[0]
        self.assertEqual(sorted(result.redacted), ["device." + field for field in REDACTED_FIELDS])
        for field in REDACTED_FIELDS:
            self.assertNotIn("device." + field, result.values)
            self.assertNotIn("device." + field, result.facts)
        # Everything else is still read.
        self.assertEqual(result.values["device.ram_bytes"], float(baseline()["device"]["ram_bytes"]))

    def test_list_elements_are_addressed_by_name(self):
        def edit(data):
            data["gemv"]["benchmarks"].reverse()
            data["ssd"]["pread_random_2mib_qd"].reverse()
        plain, reversed_lists = self.runs([None, edit])
        self.assertEqual(plain.values, reversed_lists.values)

    def test_elements_with_one_name_stay_apart(self):
        def edit(data):
            data["gemv"]["benchmarks"].append(copy.deepcopy(data["gemv"]["benchmarks"][0]))
            data["gemv"]["benchmarks"][-1]["bf16_p50_us"] = 1.0
        result = self.runs([edit])[0]
        self.assertEqual(result.values[LM_HEAD + "bf16_p50_us"], 3438.85)
        self.assertEqual(result.values["gemv.benchmarks[lm_head [248320,2048]#2].bf16_p50_us"], 1.0)

    def test_samples_are_not_values(self):
        def edit(data):
            data["gemv"]["benchmarks"][0]["bf16_run_us"] = [1.0, 2.0, 3.0]
        result = self.runs([edit])[0]
        self.assertFalse([key for key in result.values if "bf16_run_us" in key])

    def test_null_is_a_missing_value(self):
        def edit(data):
            data["ssd"]["write_nocache_gbps"] = None
        result = self.runs([edit])[0]
        self.assertNotIn("ssd.write_nocache_gbps", result.values)
        self.assertEqual(result.redacted, [])

    def test_files_that_are_not_results(self):
        for name, text in (("empty.json", ""), ("text.json", "not json"), ("list.json", "[1, 2]"),
                           ("other.json", '{"kind": "something else"}')):
            with self.assertRaises(report.ReportError):
                report.load(self.write(name, text))
        with self.assertRaises(report.ReportError):
            report.load(os.path.join(self.tmp, "missing.json"))


class Summary(Files):
    def set_value(self, value):
        def edit(data):
            data["memory"]["gpu_read_shared_p50_gbps"] = value
        return edit

    def test_median_and_range(self):
        summary = report.summarize(self.runs([self.set_value(v) for v in (300.0, 100.0, 110.0)]))
        self.assertTrue(summary["complete"], summary["problems"])
        stat = summary["metrics"]["memory.gpu_read_shared_p50_gbps"]
        self.assertEqual((stat["n"], stat["median"], stat["min"], stat["max"]), (3, 110.0, 100.0, 300.0))
        self.assertAlmostEqual(stat["range_pct"], 200.0 / 110.0 * 100.0)
        # The outlier is kept: all three values are there, in the order of the runs.
        self.assertEqual(stat["values"], [300.0, 100.0, 110.0])

    def test_even_number_of_runs(self):
        summary = report.summarize(self.runs([self.set_value(v) for v in (1.0, 2.0, 4.0, 8.0)]))
        self.assertEqual(summary["metrics"]["memory.gpu_read_shared_p50_gbps"]["median"], 3.0)

    def test_two_runs_are_not_enough(self):
        summary = report.summarize(self.runs([None, None]))
        self.assertFalse(summary["complete"])
        self.assertIn("2 runs that passed, 3 are needed", summary["problems"])
        # The numbers are reported all the same.
        self.assertEqual(summary["metrics"]["memory.gpu_read_shared_p50_gbps"]["n"], 2)

    def test_a_failed_run_is_listed_and_not_counted(self):
        def failed(data):
            data["status"] = "failed"
            data["build"] = {}
            data["memory"]["gpu_read_shared_p50_gbps"] = 1.0
        summary = report.summarize(self.runs([None, None, None, failed]))
        self.assertFalse(summary["complete"])
        self.assertIn("1 of 4 runs failed", summary["problems"])
        self.assertEqual(len(summary["failed_runs"]), 1)
        self.assertEqual(summary["metrics"]["memory.gpu_read_shared_p50_gbps"]["n"], 3)
        self.assertEqual(summary["metrics"]["memory.gpu_read_shared_p50_gbps"]["min"],
                         baseline()["memory"]["gpu_read_shared_p50_gbps"])

    def test_runs_of_two_machines_are_not_one_configuration(self):
        def other(data):
            data["device"]["gpu_name"] = "Apple M5 Ultra"
        summary = report.summarize(self.runs([None, None, other]))
        self.assertFalse(summary["complete"])
        self.assertTrue([p for p in summary["problems"] if "device.gpu_name" in p], summary["problems"])

    def test_runs_of_two_math_modes_are_not_one_configuration(self):
        def mode(name):
            def edit(data):
                data["status"] = "ok"
                data["build"] = {"kernel_sha256": "ab", "math_mode": name}
            return edit
        summary = report.summarize(self.runs([mode("MTLMathModeFast"), mode("MTLMathModeFast"), mode("MTLMathModeSafe")]))
        self.assertTrue([p for p in summary["problems"] if "build.math_mode" in p], summary["problems"])

    def test_runs_of_two_kernel_files_are_not_one_configuration(self):
        def kernels(digest):
            def edit(data):
                data["status"] = "ok"
                data["build"] = {"kernel_sha256": digest, "math_mode": "MTLMathModeFast"}
            return edit
        summary = report.summarize(self.runs([kernels("ab"), kernels("ab"), kernels("cd")]))
        self.assertFalse(summary["complete"])
        self.assertTrue([p for p in summary["problems"] if "build.kernel_sha256" in p], summary["problems"])
        self.assertEqual(summary["identity"]["build.kernel_sha256"], ["ab", "cd"])
        self.assertEqual(summary["identity"]["build.math_mode"], "MTLMathModeFast")

    def test_files_of_two_versions_are_not_one_configuration(self):
        def current(data):
            data["status"] = "ok"
            data["build"] = {"kernel_sha256": "ab", "math_mode": "MTLMathModeFast"}
        summary = report.summarize(self.runs([None, None, current]))
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["versions"], ["current", "first"])

    def test_redacted_fields_do_not_break_a_summary(self):
        def edit(data):
            for field in REDACTED_FIELDS:
                data["device"][field] = "redacted"
        summary = report.summarize(self.runs([edit, edit, edit]))
        self.assertTrue(summary["complete"], summary["problems"])
        self.assertEqual(summary["redacted"], ["device." + field for field in REDACTED_FIELDS])
        self.assertNotIn("device.fs_free_bytes", summary["metrics"])

    def test_a_value_redacted_in_one_run(self):
        def redact(data):
            data["memory"]["gpu_read_shared_p50_gbps"] = "redacted"
        summary = report.summarize(self.runs([self.set_value(10.0), self.set_value(30.0), redact]))
        stat = summary["metrics"]["memory.gpu_read_shared_p50_gbps"]
        self.assertEqual((stat["n"], stat["median"]), (2, 20.0))
        self.assertEqual(summary["partly_missing"]["memory.gpu_read_shared_p50_gbps"], 2)
        self.assertEqual(summary["redacted"], ["memory.gpu_read_shared_p50_gbps"])

    def test_a_redacted_identity_field_does_not_split_a_configuration(self):
        def redact(data):
            data["device"]["cpu_brand"] = "redacted"
        summary = report.summarize(self.runs([redact, redact, redact]))
        self.assertTrue(summary["complete"], summary["problems"])

    def test_markdown(self):
        full = report.summarize(self.runs([self.set_value(v) for v in (300.0, 100.0, 110.0)]))

        def probe_only(data):
            for suite in ("memory", "gemv", "ssd", "contention", "overhead", "model"):
                del data[suite]
            data["gemv_probe"] = {"cells": [
                {"id": "warmup/gate_up/0ms", "bf16_p50_us": 100.0, "f11_p50_us": 125.0, "speedup_vs_bf16": 0.8,
                 "warmup_gpu_ms": 0.0, "f11_exc_pct": 1.5, "direct_group_pct": 0.0},
                {"id": "density/gate_up/10pct", "bf16_p50_us": 100.0, "f11_p50_us": 200.0, "speedup_vs_bf16": 0.5,
                 "warmup_gpu_ms": 250.0, "f11_exc_pct": 10.0, "direct_group_pct": 3.0},
            ]}
        probe = report.summarize(self.runs([probe_only] * 3))
        single = report.summarize(self.runs([self.set_value(42.0)]))
        text = report.render_markdown([("full", full), ("probe", probe), ("single", single)])
        # The probe has none of these rows, so no column. One run has no range to show.
        self.assertIn("\n| Metric | `full` | `single` |\n", text)
        self.assertIn("\n| GPU read, shared buffer (GB/s) | 110.0 (100.0 to 300.0) | 42.0 |\n", text)
        self.assertIn("- `single`: 1 runs, 1 passed, NOT complete: 1 runs that passed, 3 are needed", text)
        self.assertIn("**Warm-up before the timed runs, `probe`**", text)
        self.assertIn("| `warmup/gate_up/0ms` | 0.0 (0.0 to 0.0) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | "
                      "100.0 (100.0 to 100.0) | 125.0 (125.0 to 125.0) | 0.800 (0.800 to 0.800) |", text)
        self.assertIn("**Share of exception codes, `probe`**", text)
        self.assertNotIn("Threads in a threadgroup", text)

    def test_command_line(self):
        paths = [r.path for r in self.runs([None, None, None])]
        out = os.path.join(self.tmp, "summary.json")
        done = subprocess.run([sys.executable, os.path.join(HERE, "phase0_report.py"), "--group", "pro"] + paths +
                              ["--json", out], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(b"`pro`: 3 runs, 3 passed, complete", done.stdout)
        with open(out, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["pro"]["metrics"][LM_HEAD + "bf16_p50_us"]["median"], 3438.85)
        two = subprocess.run([sys.executable, os.path.join(HERE, "phase0_report.py"), "--group", "pro"] + paths[:2],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(two.returncode, 1)
        self.assertIn(b"NOT complete", two.stdout)
        bad = subprocess.run([sys.executable, os.path.join(HERE, "phase0_report.py"), "--group", "pro",
                              os.path.join(self.tmp, "missing.json")], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(bad.returncode, 2)

    def test_external_files(self):
        if not EXTERNAL_DIR:
            self.skipTest("no --external DIR")
        paths = sorted(os.path.join(EXTERNAL_DIR, name) for name in os.listdir(EXTERNAL_DIR) if name.endswith(".json"))
        self.assertGreaterEqual(len(paths), 3)
        results = [report.load(path) for path in paths]
        summary = report.summarize(results)
        self.assertTrue(summary["complete"], summary["problems"])
        for path, _, _ in report.KEY_METRICS:
            stat = summary["metrics"].get(path)
            if stat is not None:
                self.assertTrue(stat["min"] <= stat["median"] <= stat["max"], path)
        # Each file's own numbers are the ones summarized.
        key = LM_HEAD + "speedup_vs_bf16"
        direct = []
        for path in paths:
            with open(path, encoding="utf-8") as handle:
                direct.append(json.load(handle)["gemv"]["benchmarks"][0]["speedup_vs_bf16"])
        self.assertEqual(summary["metrics"][key]["values"], direct)
        self.assertEqual(summary["metrics"][key]["median"], statistics.median(direct))
        print("\n  external files: %d runs, redacted: %s" % (len(paths), ", ".join(summary["redacted"]) or "nothing"))


class PowerMode(unittest.TestCase):
    def test_pmset_output(self):
        sys.path.insert(0, HERE)
        import run_phase0_session as runner
        text = "System-wide power settings:\nCurrently in use:\n standby              1\n powermode            %s\n sleep 1\n"
        self.assertEqual(runner.power_mode(text % "0"), "automatic")
        self.assertEqual(runner.power_mode(text % "1"), "low_power")
        self.assertEqual(runner.power_mode(text % "2"), "high_power")
        self.assertIsNone(runner.power_mode(text % "7"))
        self.assertIsNone(runner.power_mode("Currently in use:\n lowpowermode 0\n"))
        self.assertIsNone(runner.power_mode(""))

    def test_pmset_batt_output(self):
        import run_phase0_session as runner
        text = "Now drawing from '%s'\n -InternalBattery-0 (id=1234567)\t80%%; %s; 5:00 remaining present: true\n"
        self.assertEqual(runner.power_source(text % ("AC Power", "charging")), "ac_power")
        self.assertEqual(runner.power_source(text % ("Battery Power", "discharging")), "battery_power")
        # Only the first line names the source; a desktop has no battery line at all.
        self.assertEqual(runner.power_source("Now drawing from 'AC Power'\n"), "ac_power")
        self.assertIsNone(runner.power_source("Now drawing from 'UPS Power'\n -Battery Power\n"))
        self.assertIsNone(runner.power_source(""))


class Dispatcher(Files):
    def test_archived_variant_reports(self):
        summary = report.summarize_dispatcher(VARIANT_REPORTS)
        self.assertTrue(summary["complete"], summary["problems"])
        self.assertEqual(summary["shapes"]["gate_up"]["kernels"],
                         {"bf16": "bf16", "scalar": "scalar_s256", "selected": "dec4w_s0"})
        self.assertEqual(summary["shapes"]["down"]["kernels"]["selected"], "dec4b_s0")
        p50 = []
        for path in VARIANT_REPORTS:
            with open(path, encoding="utf-8") as handle:
                shape = [s for s in json.load(handle)["shapes"] if s["name"] == "gate_up"][0]
            p50.append({k["name"]: k["gpu_us"]["p50"] for k in shape["kernels"]})
        stat = summary["shapes"]["gate_up"]["gpu_p50_us"]["selected"]
        self.assertEqual(stat["median"], statistics.median(p["dec4w_s0"] for p in p50))
        ratio = summary["shapes"]["gate_up"]["bf16_over_kernel"]["scalar"]
        self.assertEqual(ratio["values"], [p["bf16"] / p["scalar_s256"] for p in p50])
        text = report.render_dispatcher_markdown(summary)
        self.assertIn("gate_up, selected (`dec4w_s0`)", text)

    def test_two_reports_are_not_enough(self):
        summary = report.summarize_dispatcher(VARIANT_REPORTS[:2])
        self.assertFalse(summary["complete"])

    def test_a_failed_report_is_not_counted(self):
        with open(VARIANT_REPORTS[0], encoding="utf-8") as handle:
            data = json.load(handle)
        data["passed"] = False
        summary = report.summarize_dispatcher(VARIANT_REPORTS[1:] + [self.write("failed.json", data)])
        self.assertFalse(summary["complete"])
        self.assertEqual((summary["runs"], summary["runs_passed"]), (4, 3))
        self.assertEqual(summary["shapes"]["down"]["gpu_p50_us"]["bf16"]["n"], 3)

    def test_a_report_without_a_value_shifts_no_other_pair(self):
        paths, ratios = [], []
        for n, source in enumerate(VARIANT_REPORTS):
            with open(source, encoding="utf-8") as handle:
                data = json.load(handle)
            shape = [s for s in data["shapes"] if s["name"] == "gate_up"][0]
            kernels = {k["name"]: k["gpu_us"] for k in shape["kernels"]}
            if n == 0:
                del kernels["bf16"]["p50"]
            else:
                ratios.append(kernels["bf16"]["p50"] / kernels["scalar_s256"]["p50"])
            paths.append(self.write("partial%d.json" % n, data))
        gate_up = report.summarize_dispatcher(paths)["shapes"]["gate_up"]
        self.assertEqual((gate_up["gpu_p50_us"]["bf16"]["n"], gate_up["gpu_p50_us"]["scalar"]["n"]), (3, 4))
        # Each ratio is of the two values of one report: the first report has none to give.
        self.assertEqual(gate_up["bf16_over_kernel"]["scalar"]["values"], ratios)

    def test_a_phase0_result_is_not_a_variant_report(self):
        with self.assertRaises(report.ReportError):
            report.summarize_dispatcher([BASELINE])


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false"] + list(args),
                   cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Runner(unittest.TestCase):
    """Sessions against the stand-in benchmark, in a checkout made for the test."""

    @classmethod
    def setUpClass(cls):
        if shutil.which("git") is None:
            raise unittest.SkipTest("git is not installed")
        cls.checkout = tempfile.mkdtemp(prefix="phase0-session-checkout-")
        copies = [os.path.join("tests", "metal", "bench", name)
                  for name in ("run_phase0_session.py", "phase0_report.py", "fake_phase0_bench.py")]
        copies += [os.path.join("docs", "metal", "phase0-m5pro-results.json"),
                   os.path.join("metal", "bench", "phase0_kernels.metal"),
                   os.path.join("metal", "bench", "phase0_probe_kernels.metal")]
        for relative in copies:
            target = os.path.join(cls.checkout, relative)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(os.path.join(REPO, relative), target)
        # A stand-in for the dispatcher's benchmark: `make bench` leaves an archived report where
        # the real target leaves its own.
        compute = os.path.join(cls.checkout, "stbl", "metal", "compute")
        os.makedirs(compute)
        for n, source in enumerate(VARIANT_REPORTS[:3], start=1):
            shutil.copyfile(source, os.path.join(compute, "archived-run%d.json" % n))
        with open(os.path.join(compute, "Makefile"), "w", encoding="utf-8", newline="\n") as handle:
            # The checkpoint's path is echoed, as the real target echoes it. HANG_RUN names a run
            # that never ends; it leaves the process's id for the test. LATE_FAIL_RUN names one
            # that fails after it wrote its report.
            handle.write("bench:\n"
                         "\ttest -n \"$(CKPT)\"\n"
                         "\t@test \"$(RUN)\" != \"$(FAIL_RUN)\"\n"
                         "\t@mkdir -p ../../build/metal/compute\n"
                         "\t@if test \"$(RUN)\" = \"$(HANG_RUN)\"; then "
                         "echo $$$$ > ../../build/metal/compute/hung.pid; exec sleep 60; fi\n"
                         "\tcp archived-run$(RUN).json ../../build/metal/compute/phase2-bench-run$(RUN).json\n"
                         "\t@test \"$(RUN)\" != \"$(LATE_FAIL_RUN)\"\n")
        with open(os.path.join(cls.checkout, ".gitignore"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("/out*/\n/stbl/build/\n__pycache__/\n")
        git(cls.checkout, "init", "-q")
        git(cls.checkout, "add", "-A")
        git(cls.checkout, "commit", "-q", "-m", "the files a session needs")
        cls.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cls.checkout, check=True,
                                    stdout=subprocess.PIPE).stdout.decode().strip()
        cls.runner = os.path.join(cls.checkout, "tests", "metal", "bench", "run_phase0_session.py")
        cls.bench = os.path.join(cls.checkout, "tests", "metal", "bench", "fake_phase0_bench.py")
        cls.counter = 0
        # A home directory and a checkpoint in it, for what a session must not record.
        cls.home = os.path.join(cls.checkout, "home", "someone")
        cls.ckpt = os.path.join(cls.home, "models", "x")
        os.makedirs(cls.ckpt)
        os.makedirs(os.path.join(cls.home, "scratch"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.checkout, True)

    def session(self, *extra, env=None, expect=0, runs=3):
        """Runs a session into a directory of its own. Returns (its directory or None, output)."""
        type(self).counter += 1
        out = os.path.join(self.checkout, "out%d" % self.counter)
        argv = [sys.executable, self.runner, "--bench", self.bench, "--out-dir", out, "--cooldown-s", "0",
                "--io-dir", self.checkout, "--runs", str(runs)] + list(extra)
        full_env = dict(os.environ)
        full_env.update(env or {})
        done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=full_env)
        text = done.stdout.decode("utf-8", "replace")
        self.assertEqual(done.returncode, expect, text)
        sessions = sorted(os.listdir(out)) if os.path.isdir(out) else []
        return (os.path.join(out, sessions[-1]) if sessions else None), text

    def read(self, directory, name):
        with open(os.path.join(directory, name), encoding="utf-8") as handle:
            return json.load(handle)

    def test_complete_session(self):
        directory, text = self.session("--cxx=no-such-compiler", "--cxxflags=-O3 -std=c++17", "--ldflags=-pthread")
        self.assertIn("complete", text)
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["kind"], "phase0_session")
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["problems"], [])
        self.assertEqual(manifest["revision"], {"commit": self.commit, "dirty": False})
        self.assertEqual(manifest["build"]["cxxflags"], "-O3 -std=c++17")
        self.assertEqual(manifest["build"]["ldflags"], "-pthread")
        self.assertIsNone(manifest["build"]["cxx_version"])
        self.assertEqual(sorted(manifest["build"]["kernel_files"]), ["phase0_kernels.metal", "phase0_probe_kernels.metal"])
        self.assertEqual(manifest["device"]["gpu_name"], "Apple M5 Pro")
        self.assertEqual([c["name"] for c in manifest["workload"]["configurations"]], CONFIGS)
        self.assertEqual(manifest["workload"]["configurations"][0]["arguments"], ["--io-file-gb", "8"])
        self.assertTrue(manifest["host"]["os_name"])
        self.assertNotIn("hostname", json.dumps(manifest))

        # Forwards, backwards, forwards; every run is its own file with its own hash.
        order = [(r["round"], r["configuration"]) for r in manifest["runs"]]
        self.assertEqual(order, [(1, c) for c in CONFIGS] + [(2, c) for c in reversed(CONFIGS)] + [(3, c) for c in CONFIGS])
        self.assertEqual([r["sequence"] for r in manifest["runs"]], list(range(1, 19)))
        for run in manifest["runs"]:
            self.assertEqual((run["status"], run["exit_code"]), ("ok", 0))
            with open(os.path.join(directory, run["file"]), "rb") as handle:
                self.assertEqual(hashlib.sha256(handle.read()).hexdigest(), run["sha256"])
            self.assertTrue(os.path.getsize(os.path.join(directory, run["log"])) > 0)
            self.assertEqual(run["thermal_state_end"], "nominal")
        self.assertEqual(len({r["file"] for r in manifest["runs"]}), 18)

        summary = self.read(directory, "summary.json")
        self.assertEqual(sorted(summary["configurations"]), sorted(CONFIGS))
        for name in CONFIGS:
            self.assertTrue(summary["configurations"][name]["complete"], name)
            self.assertEqual(summary["configurations"][name]["runs_passed"], 3)
        raw = [self.read(directory, "raw/gemv-warm-run%d.json" % n)["gemv"]["benchmarks"][0]["f11_p50_us"] for n in (1, 2, 3)]
        stat = summary["configurations"]["gemv-warm"]["metrics"][LM_HEAD + "f11_p50_us"]
        self.assertEqual(stat["values"], raw)
        self.assertEqual((stat["median"], stat["min"], stat["max"]), (statistics.median(raw), min(raw), max(raw)))
        self.assertEqual(summary["configurations"]["gemv-warm"]["identity"]["gemv.warmup_ms_requested"], 250.0)
        self.assertEqual(summary["configurations"]["gemv-f11-first"]["identity"]["gemv.order"], "f11-first")
        self.assertEqual(summary["configurations"]["gemv-safe"]["identity"]["build.math_mode"], "MTLMathModeSafe")
        self.assertNotIn("ssd.write_nocache_gbps", summary["configurations"]["gemv"]["metrics"])
        self.assertIn("gemv_probe.cells[threadgroup/gate_up/256].speedup_vs_bf16", summary["configurations"]["probe"]["metrics"])
        self.assertIsNone(summary["dispatcher"])

        with open(os.path.join(directory, "summary.md"), encoding="utf-8") as handle:
            text = handle.read()
        for piece in ("- Status: **complete**", "- Revision: `%s`" % self.commit, "## Runs, in the order they ran",
                      "| Metric | `baseline` | `gemv` | `gemv-f11-first` | `gemv-warm` | `gemv-safe` |",
                      "**Threads in a threadgroup, `probe`**"):
            self.assertIn(piece, text)
        self.assertNotIn("Dispatcher kernels", text)

    def check(self, directory):
        done = subprocess.run([sys.executable, os.path.join(self.checkout, "tests", "metal", "bench", "phase0_report.py"),
                               "--check-session", directory], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return done.returncode, done.stdout.decode("utf-8", "replace")

    def test_a_session_checks_against_its_own_files(self):
        directory, _ = self.session("--configs", "gemv,probe", env={"FAKE_PHASE0_FAIL": "gemv-run3"}, expect=1)
        code, text = self.check(directory)
        self.assertEqual(code, 0, text)  # an incomplete session is still a consistent one
        self.assertIn("status incomplete", text)

        directory, _ = self.session("--configs", "gemv,probe")
        code, text = self.check(directory)
        self.assertEqual(code, 0, text)
        self.assertIn("status complete", text)

        def tampered(name, change, expected):
            copy_dir = os.path.join(self.checkout, "out-tampered-" + name)
            shutil.copytree(directory, copy_dir)
            change(copy_dir)
            code, text = self.check(copy_dir)
            self.assertEqual(code, 1, name + ": " + text)
            self.assertIn(expected, text, name)

        def edit_json(relative, edit):
            def change(copy_dir):
                path = os.path.join(copy_dir, relative)
                with open(path, encoding="utf-8") as handle:
                    data = json.load(handle)
                edit(data)
                with open(path, "w", encoding="utf-8", newline="\n") as handle:
                    json.dump(data, handle, indent=2)
                    handle.write("\n")
            return change

        def faster(data):
            data["gemv"]["benchmarks"][0]["f11_p50_us"] /= 2

        def better_median(data):
            data["configurations"]["gemv"]["metrics"][LM_HEAD + "f11_p50_us"]["median"] /= 2

        def fewer_runs(data):
            data["runs"] = [r for r in data["runs"] if not (r["configuration"] == "gemv" and r["round"] == 2)]

        def claim_complete(data):
            data["status"] = "complete"
            data["problems"] = ["something"]

        # A checkout that turned the line ends into CRLF still holds the same results.
        crlf = os.path.join(self.checkout, "out-crlf")
        shutil.copytree(directory, crlf)
        for name in os.listdir(os.path.join(crlf, "raw")) + ["../manifest.json", "../summary.json"]:
            path = os.path.join(crlf, "raw", name)
            with open(path, "rb") as handle:
                data = handle.read()
            self.assertNotIn(b"\r", data)
            with open(path, "wb") as handle:
                handle.write(data.replace(b"\n", b"\r\n"))
        code, text = self.check(crlf)
        self.assertEqual(code, 0, text)

        tampered("result", edit_json("raw/gemv-run2.json", faster), "raw/gemv-run2.json does not have the hash")
        tampered("summary", edit_json("summary.json", better_median), "gemv: the summary's metrics is not what its results give")
        tampered("dropped", edit_json("manifest.json", fewer_runs), "gemv: the summary's")
        tampered("status", edit_json("manifest.json", claim_complete), "the manifest's status is complete, but it lists problems")
        tampered("missing", lambda d: os.remove(os.path.join(d, "raw", "probe-run1.json")), "raw/probe-run1.json is missing")
        tampered("other-status", edit_json("summary.json", lambda data: data.update(status="incomplete")),
                 "the summary's status is not the manifest's")

        code, text = self.check(os.path.join(self.checkout, "docs"))
        self.assertEqual(code, 2, text)
        # JSON of the right kind that is not laid out as a session's is refused, not a traceback.
        odd = os.path.join(self.checkout, "out-odd")
        shutil.copytree(directory, odd)
        edit_json("manifest.json", lambda data: data.update(runs=[{"configuration": "gemv"}]))(odd)
        code, text = self.check(odd)
        self.assertEqual(code, 2, text)
        self.assertIn("not the files of a Phase 0 session", text)
        self.assertNotIn("Traceback", text)

    def test_home_directory_is_not_recorded(self):
        home = os.path.expanduser("~")
        directory, _ = self.session("--configs", "gemv", "--io-dir", os.path.join(self.home, "scratch"),
                                    env={"HOME": self.home, "USERPROFILE": self.home})
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["workload"]["io_dir"], "~/scratch")
        self.assertNotIn("someone", json.dumps(manifest))
        self.assertTrue(home)
        # The benchmark prints where its scratch files are. The log keeps that without the name.
        for run in manifest["runs"]:
            with open(os.path.join(directory, run["log"]), encoding="utf-8") as handle:
                log = handle.read()
            self.assertIn("Scratch", log)
            self.assertIn("~", log)
            self.assertNotIn("someone", log)

    def test_a_failed_run_stays_and_makes_the_session_incomplete(self):
        directory, text = self.session(env={"FAKE_PHASE0_FAIL": "gemv-run2"}, expect=1)
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["status"], "incomplete")
        failed = [r for r in manifest["runs"] if r["status"] != "ok"]
        self.assertEqual([(r["configuration"], r["round"], r["status"], r["exit_code"]) for r in failed],
                         [("gemv", 2, "failed", 1)])
        self.assertTrue(os.path.isfile(os.path.join(directory, "raw", "gemv-run2.json")))
        self.assertEqual(len(manifest["runs"]), 18)  # the runs after it still ran
        summary = self.read(directory, "summary.json")
        self.assertFalse(summary["configurations"]["gemv"]["complete"])
        self.assertEqual(summary["configurations"]["gemv"]["runs_passed"], 2)
        self.assertTrue(summary["configurations"]["baseline"]["complete"])
        self.assertIn("gemv: 1 of 3 runs failed", manifest["problems"])
        self.assertIn("incomplete", text)

    def test_a_run_without_a_result(self):
        directory, _ = self.session("--configs", "gemv,probe", env={"FAKE_PHASE0_CRASH": "probe-run3"}, expect=1)
        manifest = self.read(directory, "manifest.json")
        crashed = [r for r in manifest["runs"] if r["status"] != "ok"]
        self.assertEqual([(r["configuration"], r["round"], r["status"], r["exit_code"]) for r in crashed],
                         [("probe", 3, "no result", 3)])
        self.assertNotIn("sha256", crashed[0])
        self.assertIn("probe: 1 runs left no result that can be read", manifest["problems"])
        with open(os.path.join(directory, crashed[0]["log"]), encoding="utf-8") as handle:
            self.assertIn("told to crash", handle.read())

    def test_a_result_from_a_run_that_did_not_end_well(self):
        directory, _ = self.session("--configs", "gemv", env={"FAKE_PHASE0_BAD_EXIT": "gemv-run2"}, expect=1)
        manifest = self.read(directory, "manifest.json")
        self.assertEqual([r["status"] for r in manifest["runs"]], ["ok", "exit status 4", "ok"])
        self.assertIn("gemv: run 2 wrote a result and ended with exit status 4", manifest["problems"])
        self.assertEqual(manifest["status"], "incomplete")

    def test_runs_of_another_device(self):
        directory, _ = self.session("--configs", "gemv", env={"FAKE_PHASE0_OTHER_DEVICE": "gemv-run2"}, expect=1)
        manifest = self.read(directory, "manifest.json")
        self.assertTrue([p for p in manifest["problems"] if "device.gpu_name" in p], manifest["problems"])

    def test_a_hot_run_is_a_warning(self):
        directory, _ = self.session("--configs", "gemv", env={"FAKE_PHASE0_HOT": "gemv-run1"})
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["status"], "complete")
        # The machine the test runs on may add a warning of its own, about battery power.
        self.assertEqual(manifest["warnings"][0], "the thermal state was not nominal in: gemv run 1")
        self.assertEqual([w for w in manifest["warnings"][1:] if "battery" not in w], [])
        cool, _ = self.session("--configs", "gemv")
        self.assertEqual([w for w in self.read(cool, "manifest.json")["warnings"] if "thermal" in w], [])

    def test_fewer_than_three_runs(self):
        directory, text = self.session("--configs", "gemv", runs=2, expect=2)
        self.assertIsNone(directory)
        self.assertIn("needs --smoke", text)
        directory, _ = self.session("--configs", "gemv", "--smoke", runs=1)
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["status"], "smoke")
        self.assertTrue(manifest["smoke"])
        self.assertFalse(self.read(directory, "summary.json")["configurations"]["gemv"]["complete"])
        with open(os.path.join(directory, "summary.md"), encoding="utf-8") as handle:
            self.assertIn("not a measurement", handle.read())

    def test_bad_arguments(self):
        for extra, piece in ((["--configs", "gemv,nothing"], "unknown configuration nothing"),
                             (["--bench", os.path.join(self.checkout, "missing")], "is not a file"),
                             (["--compare", "gemv", BASELINE], "the name is a configuration's"),
                             (["--compare", "alone"], "a name and at least one file"),
                             (["--compare", "old", BASELINE, "--compare", "old", BASELINE], "the name is given twice"),
                             # Found before a run starts, not after the last one.
                             (["--compare", "old", os.path.join(self.checkout, "missing.json")], "--compare old:"),
                             (["--compare", "old", os.path.join(self.checkout, ".gitignore")], "not JSON"),
                             (["--ckpt", os.path.join(self.checkout, "missing")], "does not exist")):
            directory, text = self.session(*extra, expect=2)
            self.assertIsNone(directory)
            self.assertIn(piece, text)

    def test_compared_files(self):
        directory, _ = self.session("--configs", "gemv", "--compare", "first-baseline", BASELINE)
        summary = self.read(directory, "summary.json")
        self.assertEqual(summary["compared"]["first-baseline"]["runs"], 1)
        self.assertEqual(self.read(directory, "manifest.json")["status"], "complete")  # a compared group is not the session's
        with open(os.path.join(directory, "summary.md"), encoding="utf-8") as handle:
            self.assertIn("| Metric | `gemv` | `first-baseline` |", handle.read())

    def test_a_session_does_not_write_into_another(self):
        type(self).counter += 1
        out = os.path.join(self.checkout, "out%d" % self.counter)
        argv = [sys.executable, self.runner, "--bench", self.bench, "--out-dir", out, "--cooldown-s", "0",
                "--io-dir", self.checkout, "--configs", "gemv"]
        for _ in range(3):
            self.assertEqual(subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode, 0)
        sessions = sorted(os.listdir(out))
        self.assertEqual(len(sessions), 3)
        for name in sessions:
            self.assertEqual(self.read(os.path.join(out, name), "manifest.json")["session"], name)
            self.assertEqual(len(os.listdir(os.path.join(out, name, "raw"))), 3)

        # Whether two of those three started in one second is luck. Here the name is taken for
        # every second the next session can start in, so it has to take another.
        type(self).counter += 1
        out = os.path.join(self.checkout, "out%d" % self.counter)
        now = datetime.datetime.now(datetime.timezone.utc)
        taken = ["phase0-session-" + (now + datetime.timedelta(seconds=s)).strftime("%Y%m%dT%H%M%SZ") for s in range(-1, 60)]
        for name in taken:
            os.makedirs(os.path.join(out, name))
        argv[argv.index("--out-dir") + 1] = out
        self.assertEqual(subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode, 0)
        written = [name for name in os.listdir(out) if os.listdir(os.path.join(out, name))]
        self.assertEqual(len(written), 1)
        self.assertNotIn(written[0], taken)
        self.assertEqual(self.read(os.path.join(out, written[0]), "manifest.json")["session"], written[0])

    def test_changed_checkout(self):
        note = os.path.join(self.checkout, "docs", "metal", "phase0-m5pro-results.json")
        with open(note, "rb") as handle:
            original = handle.read()
        try:
            with open(note, "ab") as handle:
                handle.write(b"\n")
            directory, text = self.session("--configs", "gemv", expect=2)
            self.assertIsNone(directory)
            self.assertIn("local changes", text)
            directory, _ = self.session("--configs", "gemv", "--allow-dirty", expect=1)
            manifest = self.read(directory, "manifest.json")
            self.assertEqual(manifest["revision"], {"commit": self.commit, "dirty": True})
            self.assertEqual(manifest["status"], "incomplete")
            self.assertIn("the checkout had local changes, so the revision does not name what ran", manifest["problems"])
        finally:
            with open(note, "wb") as handle:
                handle.write(original)

    @unittest.skipIf(shutil.which("make") is None, "make is not installed")
    def test_dispatcher_runs(self):
        directory, _ = self.session("--configs", "gemv", "--ckpt", self.ckpt,
                                    env={"HOME": self.home, "USERPROFILE": self.home})
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual([r["status"] for r in manifest["dispatcher"]["runs"]], ["ok", "ok", "ok"])
        self.assertTrue(manifest["workload"]["checkpoint_given"])
        self.assertNotIn("models", json.dumps(manifest))  # the checkpoint's path stays out
        for run in manifest["dispatcher"]["runs"]:  # also out of what make printed
            with open(os.path.join(directory, run["log"]), encoding="utf-8") as handle:
                log = handle.read()
            self.assertIn('test -n "<checkpoint>"', log)
            self.assertNotIn("someone", log)
        self.assertEqual(self.check(directory)[0], 0)
        summary = self.read(directory, "summary.json")
        summary["dispatcher"]["shapes"]["gate_up"]["gpu_p50_us"]["selected"]["median"] /= 2
        with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle)
        self.assertIn("dispatcher: the summary is not what its reports give", self.check(directory)[1])
        summary["dispatcher"]["shapes"]["gate_up"]["gpu_p50_us"]["selected"]["median"] *= 2
        with open(os.path.join(directory, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle)
        self.assertEqual(self.check(directory)[0], 0)
        os.remove(os.path.join(directory, "raw", "dispatcher-run2.json"))
        self.assertIn("raw/dispatcher-run2.json is missing", self.check(directory)[1])
        shutil.copyfile(VARIANT_REPORTS[1], os.path.join(directory, "raw", "dispatcher-run2.json"))
        summary = self.read(directory, "summary.json")
        self.assertTrue(summary["dispatcher"]["complete"])
        self.assertEqual(summary["dispatcher"]["shapes"]["gate_up"]["kernels"]["selected"], "dec4w_s0")
        for n in (1, 2, 3):
            with open(VARIANT_REPORTS[n - 1], "rb") as source, \
                    open(os.path.join(directory, "raw", "dispatcher-run%d.json" % n), "rb") as copied:
                self.assertEqual(source.read(), copied.read())
        with open(os.path.join(directory, "summary.md"), encoding="utf-8") as handle:
            self.assertIn("## Dispatcher kernels", handle.read())

    @unittest.skipIf(shutil.which("make") is None, "make is not installed")
    def test_a_dispatcher_run_that_fails(self):
        # A report an earlier session left where this run would have written its own.
        build = os.path.join(self.checkout, "stbl", "build", "metal", "compute")
        os.makedirs(build, exist_ok=True)
        shutil.copyfile(VARIANT_REPORTS[1], os.path.join(build, "phase2-bench-run2.json"))
        directory, _ = self.session("--configs", "gemv", "--ckpt", self.ckpt, env={"MAKEFLAGS": "FAIL_RUN=2"}, expect=1)
        manifest = self.read(directory, "manifest.json")
        self.assertEqual([r["status"] for r in manifest["dispatcher"]["runs"]], ["ok", "no result", "ok"])
        self.assertFalse(os.path.exists(os.path.join(directory, "raw", "dispatcher-run2.json")))
        self.assertEqual(manifest["status"], "incomplete")
        self.assertIn("dispatcher: 1 of 3 dispatcher runs left no report", manifest["problems"])
        self.assertEqual(self.check(directory)[0], 0)
        self.assertTrue(self.read(directory, "summary.json")["configurations"]["gemv"]["complete"])

        # A run that wrote its report and then failed: the report is not taken for a result.
        directory, _ = self.session("--configs", "gemv", "--ckpt", self.ckpt, env={"MAKEFLAGS": "LATE_FAIL_RUN=3"}, expect=1)
        runs = self.read(directory, "manifest.json")["dispatcher"]["runs"]
        self.assertEqual([r["status"] for r in runs], ["ok", "ok", "no result"])
        self.assertTrue(os.path.isfile(os.path.join(build, "phase2-bench-run3.json")))
        self.assertNotEqual(runs[2]["exit_code"], 0)
        self.assertFalse(os.path.exists(os.path.join(directory, "raw", "dispatcher-run3.json")))

    @unittest.skipIf(os.name == "nt" or shutil.which("make") is None, "signals are POSIX; needs make")
    def test_a_dispatcher_run_that_hangs(self):
        pid_file = os.path.join(self.checkout, "stbl", "build", "metal", "compute", "hung.pid")
        directory, _ = self.session("--configs", "gemv", "--ckpt", self.ckpt, "--timeout-s", "3",
                                    env={"MAKEFLAGS": "HANG_RUN=2"}, expect=1)
        with open(pid_file, encoding="utf-8") as handle:
            pid = int(handle.read())
        os.remove(pid_file)
        self.addCleanup(lambda: self.alive(pid) and os.kill(pid, signal.SIGKILL))
        runs = self.read(directory, "manifest.json")["dispatcher"]["runs"]
        self.assertEqual([(r["status"], r.get("timed_out", False)) for r in runs],
                         [("ok", False), ("no result", True), ("ok", False)])
        # Stopping make must stop what make started, or the benchmark keeps the GPU.
        deadline = time.time() + 10
        while self.alive(pid) and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.alive(pid), "the process make started outlived the run")

    @staticmethod
    def alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    @unittest.skipIf(os.name == "nt", "signals are POSIX")
    def test_a_run_that_takes_too_long(self):
        directory, _ = self.session("--configs", "gemv", "--timeout-s", "3", env={"FAKE_PHASE0_SLEEP": "gemv-run2"}, expect=1)
        manifest = self.read(directory, "manifest.json")
        self.assertEqual([(r["status"], r["exit_code"], r.get("timed_out", False)) for r in manifest["runs"]],
                         [("ok", 0, False), ("no result", None, True), ("ok", 0, False)])
        self.assertIn("gemv: 1 runs left no result that can be read", manifest["problems"])

    @unittest.skipIf(os.name == "nt", "needs a shell script on PATH")
    def test_the_power_source_is_read_before_every_run(self):
        # A stand-in pmset: on AC power until it has been asked FAKE_PMSET_BATTERY_FROM times.
        tools = os.path.join(self.checkout, "out-tools")
        os.makedirs(tools, exist_ok=True)
        with open(os.path.join(tools, "pmset"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("#!/bin/sh\n"
                         'if [ "$2" != batt ]; then echo "Currently in use:"; echo " powermode            2"; exit 0; fi\n'
                         'n=$(($(cat "$FAKE_PMSET_COUNT" 2>/dev/null || echo 0) + 1))\n'
                         'echo $n > "$FAKE_PMSET_COUNT"\n'
                         'if [ $n -ge "$FAKE_PMSET_BATTERY_FROM" ]; then source=Battery; else source=AC; fi\n'
                         "echo \"Now drawing from '$source Power'\"\n")
        os.chmod(os.path.join(tools, "pmset"), 0o755)

        def session(battery_from, *extra):
            count = os.path.join(tools, "count%d" % battery_from)
            directory, _ = self.session("--configs", "gemv", *extra, env={
                "PATH": tools + os.pathsep + os.environ["PATH"], "FAKE_PMSET_COUNT": count,
                "FAKE_PMSET_BATTERY_FROM": str(battery_from)})
            return self.read(directory, "manifest.json")

        # Asked for the manifest, before each of the three runs and at the end. Unplugged before the second run:
        manifest = session(3)
        self.assertEqual((manifest["host"]["power_source"], manifest["host"]["power_mode"]), ("ac_power", "high_power"))
        self.assertEqual([r["power_source"] for r in manifest["runs"]], ["ac_power", "battery_power", "battery_power"])
        self.assertEqual(manifest["host"]["power_source_end"], "battery_power")
        self.assertEqual(manifest["warnings"],
                         ["the machine was on battery power before: gemv run 2, gemv run 3, the end of the session"])
        self.assertEqual(manifest["status"], "complete")
        # During the last run:
        self.assertEqual(session(5)["warnings"], ["the machine was on battery power before: the end of the session"])
        self.assertEqual(session(1)["warnings"], ["the machine ran on battery power"])
        self.assertEqual(session(9)["warnings"], [])
        if shutil.which("make") is not None:
            # The dispatcher's runs are asked about too: three more readings before the last one.
            manifest = session(6, "--ckpt", self.ckpt)
            self.assertEqual([r["power_source"] for r in manifest["dispatcher"]["runs"]],
                             ["ac_power", "battery_power", "battery_power"])
            self.assertEqual(manifest["warnings"], ["the machine was on battery power before: dispatcher run 2, "
                                                    "dispatcher run 3, the end of the session"])

    @unittest.skipIf(os.name == "nt", "signals are POSIX")
    def test_interrupted_between_two_runs(self):
        type(self).counter += 1
        out = os.path.join(self.checkout, "out%d" % self.counter)
        child = subprocess.Popen([sys.executable, self.runner, "--bench", self.bench, "--out-dir", out, "--cooldown-s", "30",
                                  "--io-dir", self.checkout, "--configs", "gemv"],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 60
            result = None
            while time.time() < deadline and result is None:
                for root, _, names in os.walk(out):
                    if "gemv-run1.json" in names and os.path.getsize(os.path.join(root, "gemv-run1.json")) > 0:
                        result = os.path.join(root, "gemv-run1.json")
                time.sleep(0.05)
            self.assertIsNotNone(result, "the first run never ended")
            time.sleep(1.0)  # the runner is in its pause by now
            sent = time.time()
            child.send_signal(signal.SIGINT)
            # The pause ends at once and no run starts after it. It used to last out its 30 s and start the next run.
            text = child.communicate(timeout=15)[0].decode("utf-8", "replace")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        self.assertLess(time.time() - sent, 10, text)
        self.assertEqual(child.returncode, 1, text)
        manifest = self.read(os.path.join(out, os.listdir(out)[0]), "manifest.json")
        self.assertEqual(manifest["problems"][0], "the session was interrupted")
        self.assertEqual([(r["round"], r["status"]) for r in manifest["runs"]], [(1, "ok")])

    @unittest.skipIf(os.name == "nt", "signals are POSIX")
    def test_interrupted_session(self):
        type(self).counter += 1
        out = os.path.join(self.checkout, "out%d" % self.counter)
        env = dict(os.environ, FAKE_PHASE0_SLEEP="gemv-run2")
        child = subprocess.Popen([sys.executable, self.runner, "--bench", self.bench, "--out-dir", out, "--cooldown-s", "0",
                                  "--io-dir", self.checkout, "--configs", "gemv"],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.time() + 60
            log = None
            while time.time() < deadline and log is None:
                for root, _, names in os.walk(out):
                    if "gemv-run2.log" in names and os.path.getsize(os.path.join(root, "gemv-run2.log")) > 0:
                        log = os.path.join(root, "gemv-run2.log")
                time.sleep(0.05)
            self.assertIsNotNone(log, "the second run never started")
            child.send_signal(signal.SIGINT)
            text = child.communicate(timeout=60)[0].decode("utf-8", "replace")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        self.assertEqual(child.returncode, 1, text)
        directory = os.path.join(out, os.listdir(out)[0])
        manifest = self.read(directory, "manifest.json")
        self.assertEqual(manifest["status"], "incomplete")
        self.assertEqual(manifest["problems"][0], "the session was interrupted")
        # The run that was stopped is in the manifest, and no run started after it.
        self.assertEqual([(r["round"], r["status"]) for r in manifest["runs"]], [(1, "ok"), (2, "no result")])


if __name__ == "__main__":
    if "--external" in sys.argv:
        at = sys.argv.index("--external")
        EXTERNAL_DIR = sys.argv[at + 1]
        del sys.argv[at:at + 2]
    unittest.main(verbosity=1)
