"""Causality, matched controls and vetoes for the synthetic adaptive screen."""

from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import hybrid_adaptive as adaptive
from hybrid_adaptive import Case, SLOTS, WINDOWS, screen


class Pilot(unittest.TestCase):
    def test_distinct_layer_keys_and_worst_block(self):
        # Give each layer the same IDs. The second block only covers half the experts of the first.
        data = bytearray()
        for i in range(512):
            base = 8 * (i % (8 if 128 <= i < 256 else 16))
            data += struct.pack("<II320H", i, 0, *(list(range(base, base + 8)) * 40))
        rows = adaptive.observe(data)
        self.assertEqual([r["distinct_keys"] for r in rows], [[5120, 2560, 5120, 5120], [5120, 5120], [5120]])
        self.assertEqual(adaptive.decide(rows, 4608), dict(admitted=True, arm="pilot-hybrid:256"))
        # Covering exactly the slot count is enough. One more slot rejects every size.
        self.assertEqual(adaptive.decide(rows, 5120), dict(admitted=True, arm="pilot-hybrid:256"))
        self.assertEqual(adaptive.decide(rows, 5121), dict(admitted=False, arm="pilot-chunked"))
        for wrong in (data[:-1], data + bytes(648)):
            with self.assertRaisesRegex(ValueError, "exactly one pilot"):
                adaptive.observe(wrong)

    def test_matrix(self):
        cases = adaptive.matrix()
        self.assertEqual(len(cases), len(set(cases)))
        for seed in (49, 50, 51):
            for reuse in (.5, .85, .95):
                self.assertIn(Case(4096, seed, 1, reuse), cases)
        for n in (4096, 8192, 16384, 32768):
            self.assertGreaterEqual(len({c.seed for c in cases if c.seed > 51 and c.tokens == n}), 3)
        self.assertTrue({0, .5, 1, 1.5, 2} <= {c.zipf for c in cases})
        self.assertTrue({1, 7} <= {c.tokens % 8 for c in cases})
        self.assertEqual(adaptive.TAILS, (128, 256, 512))
        self.assertEqual(SLOTS, (3840, 4096, 4608))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "out"
            cmd = [sys.executable, "-B", adaptive.__file__, "--replay", REPLAY, "--json", out]
            for extra in ([], ["--trace-tool", out], ["--trace-tool", TOOL, "--replay", REPLAY],
                          ["--trace-tool", TOOL, "--jobs", "0"], ["--trace-tool", TOOL, "--jobs", "9"]):
                result = subprocess.run(cmd + extra, text=True, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(out.exists())
            # A tool that kills its worker breaks the pool. That must also stop without a report.
            killer = Path(work) / "killer"
            killer.write_text("#!/bin/sh\nkill -9 $PPID\n")
            killer.chmod(0o755)
            result = subprocess.run(cmd + ["--trace-tool", killer], text=True, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr.startswith("hybrid_adaptive: "), result.stderr)
            self.assertFalse(out.exists())
            out.write_bytes(b"keep")
            result = subprocess.run(cmd + ["--trace-tool", TOOL], text=True, capture_output=True, timeout=10)
            self.assertIn("new --json", result.stderr)
            self.assertEqual(out.read_bytes(), b"keep")

    def test_missing_or_wrong_input(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "trace"
            case = Case(1041, 51, 1, .5)
            with self.assertRaisesRegex(ValueError, "regular file"):
                adaptive.evaluate(REPLAY, case, source, Path(work) / "missing")
            adaptive.generate(TOOL, case, source)
            with self.assertRaisesRegex(ValueError, "prefill_records"):
                adaptive.evaluate(REPLAY, Case(4096, 51, 1, .5), source, Path(work) / "wrong")
            source.write_bytes(source.read_bytes()[:-648])
            with self.assertRaisesRegex(ValueError, "size"):
                adaptive.evaluate(REPLAY, case, source, Path(work) / "short")
            # An extra decode step would shift the pilot, and scores are not part of the rule.
            for name, decode, extra, error in (("steps", 257, [], "decode_records"),
                                               ("scores", 256, ["--lookahead", "0.6"], "lookahead1")):
                subprocess.run([TOOL, "synth", "--out", source, "--shape", "40,256,8", "--prefill", "17",
                                "--decode", str(decode), *extra], stdout=subprocess.DEVNULL, check=True)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                    adaptive.evaluate(REPLAY, Case(17, 1, 1, .5), source, Path(work) / name)
        with self.assertRaisesRegex(ValueError, "layer call"):
            adaptive.schedules(1039)
        adaptive.schedules(1040)

    def test_edited_records(self):
        n = 1041
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "trace"

            def records(mutation):
                adaptive.generate(TOOL, Case(n, 51, 1, .5, mutation), path)
                data = path.read_bytes()
                start = len(data) - 4 - (n + 256) * 648
                return data[:start], [data[at:at + 648] for at in range(start, len(data) - 4, 648)]

            header, normal = records("none")
            for mutation, end in ("frozen-tail", n), ("frozen-tail-and-first", n + 128):
                edited = range(n - 512, end)
                start, rows = records(mutation)
                self.assertTrue(start == header, "changed header")
                # Compare indexes. A unittest diff of whole records takes minutes.
                self.assertEqual([i for i, (row, was) in enumerate(zip(rows, normal, strict=True))
                                  if row != was[:8] + (normal[n - 1] if i in edited else was)[8:]], [])

    def test_generator_settings(self):
        real = subprocess.run
        with tempfile.TemporaryDirectory() as work:
            for option in ("--seed", "--zipf", "--reuse"):
                def ignore(cmd, **kwargs):
                    if "synth" in cmd:
                        cmd = list(cmd)
                        cmd[cmd.index(option) + 1] = "0"
                    return real(cmd, **kwargs)
                for mutation in ("none", "frozen-tail"):
                    with self.subTest(option=option, mutation=mutation), patch.object(subprocess, "run", ignore), \
                            self.assertRaisesRegex(ValueError, "generator settings"):
                        adaptive.generate(TOOL, Case(1041, 51, 1, .5, mutation), Path(work) / "trace")

    def test_report(self):
        # Fresh interpreters keep each worker pool apart. Only the parent process reads the matrix.
        code = ("import hybrid_adaptive as a\n"
                "a.matrix = lambda: [a.Case(1048, 51, 1, .5), a.Case(1041, 52, 1, .85)]\n"
                "a.main()")
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            changing = root / "tool"
            changing.write_text(f'#!/bin/sh\necho "# changed" >> "$0"\nexec "{TOOL}" "$@"\n')
            changing.chmod(0o755)

            def start(name, tool, jobs):
                return subprocess.Popen([sys.executable, "-B", "-c", code, "--replay", REPLAY, "--trace-tool", tool,
                                         "--jobs", jobs, "--json", root / name], cwd=Path(adaptive.__file__).parent,
                                        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            runs = [start("one", TOOL, "1"), start("two", TOOL, "2"), start("changed", changing, "1")]
            results = [(*run.communicate(timeout=120), run.returncode) for run in runs]
            for out, err, status in results[:2]:
                self.assertEqual((err, status), ("", 0))
                self.assertIn("No recommendation.", out)
            self.assertIn("binary changed during screen", results[2][1])
            self.assertNotEqual(results[2][2], 0)
            self.assertFalse((root / "changed").exists())
            text = (root / "one").read_text()
            self.assertEqual(text, (root / "two").read_text())
        self.assertNotIn("/", text)  # no local paths
        report = json.loads(text)
        self.assertEqual((report["replay_sha256"], report["trace_tool_sha256"]),
                         (screen.sha256(REPLAY), screen.sha256(TOOL)))
        self.assertEqual([t["case"]["tokens"] for t in report["traces"]], [1048, 1041])
        case = Case(1048, 51, 1, .5)
        for bad in ([], [case, case]):
            with patch.object(adaptive, "matrix", return_value=bad), self.assertRaisesRegex(ValueError, "stress case"):
                adaptive.run(REPLAY, TOOL, 1)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [Case(4096, 49, 1, r) for r in (.5, .85, .95)] + [
            Case(4096, 49, 1, .5, "frozen-tail"), Case(4096, 49, 1, .5, "frozen-tail-and-first"),
            Case(4097, 13007, 1, .5), Case(8191, 25013, 1, .85), Case(4096, 51, 1, 1),
            Case(4096, 1008, 1, .7), Case(4096, 1011, 0, .93)]
        with patch.object(adaptive, "matrix", return_value=cls.cases):
            cls.report = adaptive.run(REPLAY, TOOL, 4)
        cls.traces = cls.report["traces"]

    def test_known_deltas(self):
        for trace, expected in zip(self.traces[:3], [(0, 0), (37, 0), (41, 22)], strict=True):
            row = trace["scenarios"][-1]
            self.assertEqual(row["capacity"], 4608)
            diff = row["arms"]["hybrid:128"]["vs_chunked"]
            self.assertEqual(tuple(diff[w]["misses"] for w in WINDOWS[1:]), expected)
        self.assertEqual(self.traces[0]["trace"]["ids_crc32c"], 3073388959)
        arms = self.traces[0]["scenarios"][-1]["arms"]
        self.assertEqual([arms[a]["prefill"]["misses"] for a in ("chunked", "layer", "hybrid:128")],
                         [140155, 57403, 59496])

    def test_controls(self):
        self.assertFalse(self.report["default_qualified"])
        self.assertIsNone(self.report["recommendation"])
        selected = set()
        for trace in self.traces:
            n = trace["case"]["tokens"]
            for row in trace["scenarios"]:
                arms = row["arms"]
                decision = row["decision"]
                selected.add(decision["arm"])
                self.assertEqual(row["adaptive_regressions"], arms[decision["arm"]]["regressions"])
                for name in ("chunked", "layer"):
                    piece, = arms[name]["pieces"]
                    self.assertEqual((piece["mode"], piece["tokens"]), (name, n))
                pilot = arms["pilot-chunked"]["pieces"][0]
                self.assertEqual((pilot["mode"], pilot["tokens"]), ("chunked", 512))
                self.assertGreater(pilot["prefill"]["misses"], 0)
                for w in WINDOWS:
                    self.assertEqual(arms["chunked"][w], arms["pilot-chunked"][w])
                for name in (*adaptive.PILOT_FIXED, "pilot-layer", "pilot-chunked"):
                    run = arms[name]
                    self.assertEqual(run["pieces"][0], pilot)
                    self.assertEqual(sum(p["tokens"] for p in run["pieces"]), n)
                    for k in screen.METRICS:
                        self.assertEqual(run["prefill"][k], sum(p["prefill"][k] for p in run["pieces"]))
                    for key in ("layer", "chunked", "pilot-layer", "pilot-chunked"):
                        for w in WINDOWS:
                            diff = run["vs_" + key.replace("-", "_")][w]
                            for k in screen.METRICS:
                                self.assertEqual(diff[k], run[w][k] - arms[key][w][k])
                for t in adaptive.TAILS:
                    self.assertEqual(arms[f"hybrid:{t}"]["pieces"][-1]["tokens"], t)
                    _, middle, tail = arms[f"pilot-hybrid:{t}"]["pieces"]
                    self.assertEqual((middle["mode"], middle["tokens"] % 8), ("layer", 0))
                    self.assertEqual((tail["mode"], tail["tokens"]), ("chunked", t + n % 8))
        self.assertEqual(selected, {"pilot-chunked", *adaptive.PILOT_FIXED})

    def test_suffix_and_continuation(self):
        normal, suffix, continuation = self.traces[0], self.traces[3], self.traces[4]
        self.assertEqual(len({t["consumed_ids_sha256"] for t in (normal, suffix, continuation)}), 3)
        for other in (suffix, continuation):
            self.assertEqual(other["coverage"], normal["coverage"])
        for a, b, c in zip(normal["scenarios"], suffix["scenarios"], continuation["scenarios"], strict=True):
            self.assertEqual(a["decision"], b["decision"])
            self.assertEqual(a["decision"], c["decision"])
            self.assertTrue(a["decision"]["admitted"])
            name = a["decision"]["arm"]
            self.assertNotEqual(a["arms"][name]["prefill"], b["arms"][name]["prefill"])
            for arm in a["arms"]:
                self.assertEqual(b["arms"][arm]["pieces"], c["arms"][arm]["pieces"])
            # Quiet first-window hits can defer the cost to the second window.
            self.assertIn("first_decode", b["adaptive_regressions"])
            self.assertEqual(c["adaptive_regressions"], ["steady_decode"])
        failures = self.report["candidates"]["adaptive"]["failures"]
        self.assertFalse(self.report["candidates"]["adaptive"]["survives"])
        self.assertTrue(all(any(f["trace"] == i and f["capacity"] == s for f in failures)
                            for i in (3, 4) for s in SLOTS))

    def test_unedited_routes(self):
        # Two generated prompts barely clear 4,608 keys in the pilot, then fall short at the end.
        for index, tail in ((8, 128), (9, 256)):
            trace = self.traces[index]
            self.assertEqual(trace["case"]["mutation"], "none")
            covered, = [r["distinct_keys"] for r in trace["coverage"] if r["tokens"] == tail]
            self.assertIn(min(covered), range(4608, 4640))
            row = trace["scenarios"][-1]
            arm = f"pilot-hybrid:{tail}"
            self.assertEqual((row["capacity"], row["decision"]["arm"]), (4608, arm))
            diff = row["arms"][arm]["vs_chunked"]
            self.assertEqual([diff[w]["misses"] for w in WINDOWS[1:]], [1, 0])
            self.assertIn(dict(trace=index, capacity=4608, arm=arm, reasons=["first_decode"]),
                          self.report["candidates"]["adaptive"]["failures"])

    def test_exact_decision_boundary(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "trace"
            case = self.cases[0]
            adaptive.generate(TOOL, case, source)
            data = bytearray(source.read_bytes())
            start = len(data) - 4 - (4096 + 256) * 648
            # Change the very next route through the last decode record, plus the generator label.
            data[:start] = data[:start].replace(b"seed 49", b"seed 99")
            for at in range(start + 512 * 648, len(data) - 4, 648):
                data[at + 8:at + 648] = data[start + 8:start + 648]
            struct.pack_into("<I", data, len(data) - 4, screen.crc32c(0, data[:-4]))
            source.write_bytes(data)
            changed = adaptive.evaluate(REPLAY, Case(4096, 99, 0, 0), source, Path(work) / "staged")
            normal = self.traces[0]
            self.assertEqual(changed["coverage"], normal["coverage"])
            for a, b in zip(normal["scenarios"], changed["scenarios"], strict=True):
                self.assertEqual(a["decision"], b["decision"])
                self.assertNotEqual(a["arms"]["chunked"]["first_decode"], b["arms"]["chunked"]["first_decode"])
                self.assertEqual(a["arms"]["pilot-layer"]["pieces"][0], b["arms"]["pilot-layer"]["pieces"][0])

    def test_missing_or_duplicate_evidence(self):
        with patch.object(adaptive, "matrix", return_value=self.cases):
            for traces in (self.traces[:-1], self.traces + self.traces[:1], self.traces[::-1]):
                with self.assertRaises(ValueError):
                    adaptive.verdict(traces)
            for change in ("duplicate", "capacity", "missing", "arm", "decision"):
                traces = deepcopy(self.traces)
                rows = traces[0]["scenarios"]
                if change == "duplicate":
                    traces[1]["consumed_ids_sha256"] = traces[0]["consumed_ids_sha256"]
                elif change == "capacity":
                    rows[1] = rows[0]
                elif change == "missing":
                    rows.pop()
                elif change == "arm":
                    del rows[0]["arms"]["layer"]
                else:
                    rows[0]["decision"] = dict(admitted=False, arm="pilot-chunked")
                with self.subTest(change=change), self.assertRaises(ValueError):
                    adaptive.verdict(traces)

    def test_no_pooling(self):
        # Totals improve in each window and at each capacity, but two separate cases lose one miss.
        traces = deepcopy(self.traces[:2])
        for i, trace in enumerate(traces):
            for j, row in enumerate(trace["scenarios"]):
                arms = row["arms"]
                name = row["decision"]["arm"]
                for k, w in enumerate(WINDOWS[1:]):
                    delta = 1 if i == j == k else -10
                    arm = arms[name][w]
                    arm["misses"] = arms["chunked"][w]["misses"] + delta
                    arm["read_bytes"] = arm["misses"] * screen.SLOT_BYTES
                    arm["hits"] = arm["lookups"] - arm["misses"]
                adaptive.compare(arms)
                row["adaptive_regressions"] = arms[name]["regressions"]
        with patch.object(adaptive, "matrix", return_value=self.cases[:2]):
            result = adaptive.verdict(traces)["adaptive"]
        self.assertFalse(result["survives"])
        self.assertEqual(result["failures"], [
            dict(trace=0, capacity=3840, arm="pilot-hybrid:128", reasons=["first_decode"]),
            dict(trace=1, capacity=4096, arm="pilot-hybrid:256", reasons=["steady_decode"])])

    def test_mismatched_pilot(self):
        for name, index in (("pilot-hybrid:128", 0), ("pilot-layer", 0), ("pilot-chunked", -1)):
            arms = deepcopy(self.traces[0]["scenarios"][0]["arms"])
            arms[name]["pieces"][index]["lru_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "pilot"):
                adaptive.compare(arms)
        for w in WINDOWS:
            arms = deepcopy(self.traces[0]["scenarios"][0]["arms"])
            arms["pilot-chunked"][w]["lookups"] += 1
            with self.subTest(window=w), self.assertRaisesRegex(ValueError, "pilot fallback"):
                adaptive.compare(arms)


if __name__ == "__main__":
    REPLAY, TOOL = (Path(p).resolve() for p in sys.argv[1:])
    unittest.main(argv=sys.argv[:1])
