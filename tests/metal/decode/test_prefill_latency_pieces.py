"""Real terminal and loopback clients, a CPU library and the host span planner."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prefill_latency as probe
import prefill_latency_evidence as evidence
import prefill_latency_pieces as pieces
import prefill_qualification as qualification
import test_prefill_qualification as fixture


class PiecePolicies(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.capture = self.root / "capture"

    def test_clients(self):
        # A 248-token request at 1011 history positions leaves a 267-token
        # last call. The engine plans short tails independently for every call.
        cmd = [sys.executable, "-B", probe.__file__, "--mock", "--mtp", "1", "--compare-pieces", "129",
               "--arm", "batch-swiglu+span-cap=256+short-tail=64", "--layer-bytes", "67108864",
               "--capture-dir", self.capture]
        tmp = self.root / "temporary"
        tmp.mkdir()
        output = subprocess.check_output(cmd, env=dict(os.environ, TMPDIR=str(tmp)), timeout=300)
        self.assertEqual(list(tmp.iterdir()), [])
        data = json.loads(output)
        self.assertTrue(data["completed"])
        self.assertFalse(data["qualification"])
        self.assertEqual(data["scenario"], "piece-experiment")
        self.assertEqual(data, json.loads((self.capture / "report.json").read_text()))
        self.assertNotIn(str(self.root), output.decode())
        with self.assertRaisesRegex(ValueError, "experimental"):
            evidence.official(dict(data, scenario="all"))
        runs = {r["name"]: r for r in data["runs"]}
        self.assertEqual(len(runs), 23)
        self.assertEqual(len(data["comparison"]), sum(len(r["turns"]) for r in runs.values()))
        self.assertTrue(all(row["observed_spans"] is None for row in data["comparison"]))
        comparison = {r["run"]: r for r in data["comparison"] if r["case"] == "fresh"}
        self.assertEqual(comparison["chat-span"]["unsplit_planned_spans"], comparison["chat-single"]["planned_spans"])
        self.assertGreater(comparison["chat-span"]["planned_spans"], comparison["chat-span"]["unsplit_planned_spans"])
        for name, run in runs.items():
            self.assertEqual(run["exit"], 0)
            self.assertTrue(run["draft"])
            capture = run["capture"]
            self.assertTrue(capture["complete"])
            folder = self.capture / name
            self.assertEqual({p.name for p in folder.iterdir()}, {"stderr", "trace.jsonl", "calls.jsonl"})
            self.assertEqual(capture["records"], len(run["turns"]) + 1)
            self.assertEqual(capture["stderr_sha256"], probe.sha256_file(folder / "stderr"))
            self.assertEqual(capture["trace_sha256"], probe.sha256_file(folder / "trace.jsonl"))
            self.assertEqual(capture["calls_sha256"], probe.sha256_file(folder / "calls.jsonl"))
            self.assertIn("mock stbl_close", (folder / "stderr").read_text())
            for turn in run["turns"]:
                self.assertTrue(all(c["metal"] is None for c in turn["calls"]))
                if turn["case"] != "cancel":
                    self.assertLessEqual(turn["ttft_s"], turn["first_text_s"])

        reference, = runs["run"]["turns"]
        for name in ("run", "http-json", "http-json-three", "chat-single", "http-stream-single"):
            row, = runs[name]["turns"]
            self.assertEqual([c["length"] for c in row["calls"]], [1011, 13])
            self.assertTrue(all(c["requested_tokens"] is None for c in row["calls"]))
        for frontend in ("chat", "http-stream"):
            for label, first in (("adaptive", 512), ("fixed", 129), ("span", 248)):
                row, = runs[f"{frontend}-{label}"]["turns"]
                probe.same(row, reference)
                self.assertEqual(row["calls"][0]["length"], first)
                self.assertEqual(row["calls"][-1]["offset"], 1011)
                self.assertEqual(row["calls"][-1]["segment"], "generation")
            span, = runs[f"{frontend}-span"]["turns"]
            tail = span["calls"][-2]
            self.assertEqual((tail["requested_tokens"], tail["length"], tail["planned_spans"]), (248, 267, 2))
            for key, value in (("requested_tokens", 267), ("length", 248), ("segment_end", 1024)):
                bad = deepcopy(span)
                bad["calls"][-2][key] = value
                with self.assertRaises(AssertionError):
                    pieces.check_calls(bad, dict(name="span", tokens=248), 1011, 0, interactive=frontend == "chat")
            missed = deepcopy(span)
            missed["polls"].pop(0)
            with self.assertRaisesRegex(AssertionError, "cancellation checks"):
                pieces.check_calls(missed, dict(name="span", tokens=248), 1011, 0, interactive=frontend == "chat")

        for label, pos in (("single", 1024), ("adaptive", 512), ("fixed", 129), ("span", 248)):
            session = runs[f"http-sessions-{label}"]
            self.assertTrue(session["continued_state_sha256"])
            start, live, replay, clean, new, hit, changed, again, changed_hit = session["turns"]
            self.assertEqual(start["position"], live["cached_tokens"])
            probe.same(live, replay)
            probe.same(clean, replay)
            self.assertEqual(new["calls"][0]["segment"], "prefix")
            self.assertIsNone(new["calls"][0]["requested_tokens"])
            self.assertEqual(new["calls"][0]["length"], hit["cached_tokens"])
            self.assertEqual(hit["new_tokens"], new["reported_prefill"])
            self.assertEqual(changed["cached_tokens"], 0)
            probe.same(new, again)
            probe.same(changed, changed_hit)
            for client in ("chat", "http"):
                run = runs[f"{client}-cancel-{label}"]
                cut, resumed, *more = run["turns"]
                self.assertEqual(cut["position"], pos)
                self.assertEqual(cut["polls"][-1]["phase"], "decode" if label == "single" else "prefill")
                self.assertFalse(cut["polls"][-1]["alive"])
                self.assertLessEqual(0, cut["cancel_observed_s"])
                self.assertLessEqual(cut["cancel_observed_s"], cut["cancel_engine_s"])
                self.assertLessEqual(cut["cancel_engine_s"], cut["cancel_ready_s"])
                self.assertEqual(resumed["calls"][0]["offset"], pos)
                self.assertEqual(resumed["pending_fed"], cut["pending"])
                self.assertEqual(resumed["repeated_tokens"], 0)
                if label != "single":
                    self.assertEqual(cut["pending"], 1024 - pos + 1)
                    self.assertIsNone(cut["ttft_s"])
                    self.assertIsNone(cut["first_text_s"])
                if client == "http":
                    restored, clean = more
                    self.assertTrue(run["continued_state_sha256"])
                    probe.same(resumed, restored)
                    probe.same(resumed, clean)

    def test_host_budget(self):
        args = SimpleNamespace(root=self.root, arm="layer", layer_bytes=64 << 20, compare_pieces=17)
        self.assertEqual(pieces.policies(args, 4096)[-1], dict(name="span", tokens=776))
        args.arm = "batch-swiglu"
        self.assertEqual(pieces.capacities(args, [8, 9, 4096]), {8: 0, 9: 9, 4096: 1080})
        args.arm = "batch-swiglu+short-tail=64"
        self.assertEqual(pieces.capacities(args, [4096]), {4096: 1016})
        args.layer_bytes = 1
        self.assertEqual(pieces.capacities(args, [4096]), {4096: 0})

    def test_bad_arguments_and_pending_input(self):
        for options in (["0"], ["-2"], ["1_2"], ["2147483648"], ["8", "--compare-pieces", "9"]):
            with (patch.object(sys, "argv", ["probe", "--mock", "--arm", "layer", "--layer-bytes", "1234",
                                             "--compare-pieces", *options]), redirect_stderr(StringIO()),
                  self.assertRaises(SystemExit) as error):
                probe.main()
            self.assertEqual(error.exception.code, 2)
        cut = dict(position=1, pending=2, pending_sha256=probe.digest([2, 3]),
                   prompt_tokens=2, prompt_sha256=probe.digest([1, 2]))
        for cached, tokens in ((0, [1, 2, 3]), (2, [1, 2, 3]), (1, [1, 2, 4]), (1, [0, 2, 3])):
            with self.assertRaises(AssertionError):
                probe.check_recovery(cut, dict(cached_tokens=cached, new_tokens=3), tokens)

    def test_partial_capture(self):
        def fail_after_turn(args, report):
            with probe.launch(args, report, "chat") as run:
                run.turn("fresh", [probe.user(args.prompt)])
                raise RuntimeError("injected failure")

        argv = ["probe", "--mock", "--scenario", "fresh", "--capture-dir", str(self.capture)]
        out = StringIO()
        with (patch.object(sys, "argv", argv), patch.object(probe.signal, "signal"),
              patch.object(probe, "fresh", fail_after_turn), redirect_stdout(out)):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                probe.main()
            report = json.loads(out.getvalue())
            self.assertFalse(report["completed"])
            self.assertFalse(report["runs"][0]["capture"]["complete"])
            self.assertEqual(report, json.loads((self.capture / "report.json").read_text()))
            trace = self.capture / "chat/trace.jsonl"
            self.assertEqual(len(trace.read_text().splitlines()), 2)
            self.assertTrue((self.capture / "chat/stderr").stat().st_size)
            before = trace.read_bytes()
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                probe.main()
            self.assertEqual(trace.read_bytes(), before)

    def test_child_fails_before_first_trace(self):
        # A failed interpreter launch can leave stderr as the only clue.
        argv = ["probe", "--mock", "--scenario", "fresh", "--capture-dir", str(self.capture)]
        out = StringIO()
        with (patch.object(sys, "argv", argv), patch.object(probe.signal, "signal"), redirect_stdout(out),
              patch.object(probe, "HERE", self.root / "missing"), self.assertRaises(AssertionError)):
            probe.main()
        report = json.loads(out.getvalue())
        self.assertFalse(report["completed"])
        self.assertNotEqual(report["runs"][0]["exit"], 0)
        self.assertTrue((self.capture / "run/stderr").stat().st_size)
        self.assertEqual((self.capture / "run/trace.jsonl").read_bytes(), b"")
        self.assertNotIn(str(self.root), out.getvalue())

    def failed_turn(self, fault, message):
        """Run the real clients with a child that fails in its third prefill call. Only chat makes three."""
        (self.root / "prefill_latency_child.py").write_text(f"""import os, sys
sys.path.insert(0, {str(probe.HERE)!r})
import prefill_latency_child as child
import server_http_mock as mock

real, calls = mock.Library.do_prefill, []

def do_prefill(self, m, tokens, n, logits):
    calls.append(n)
    if len(calls) == 3:
        {fault}
    return real(self, m, tokens, n, logits)

mock.Library.do_prefill = do_prefill
child.main()
""")
        argv = ["probe", "--mock", "--scenario", "fresh", "--capture-dir", str(self.capture)]
        out = StringIO()
        with (patch.object(sys, "argv", argv), patch.object(probe.signal, "signal"), redirect_stdout(out),
              patch.object(probe, "HERE", self.root), self.assertRaisesRegex(AssertionError, message)):
            probe.main()
        report = json.loads(out.getvalue())
        self.assertFalse(report["completed"])
        self.assertEqual([r["name"] for r in report["runs"]], ["run", "chat"])
        self.assertEqual([r["capture"]["complete"] for r in report["runs"]], [True, False])
        return [json.loads(line) for line in (self.capture / "chat/trace.jsonl").read_text().splitlines()]

    def test_engine_failure_in_chat(self):
        # The chat survives an engine error and prompts again, so only the
        # trace tells the runner that the turn has no result.
        _, failed = self.failed_turn("self.err = 'injected engine failure'; return -1", "engine failed")
        self.assertTrue(failed["incomplete"])
        self.assertEqual([c["length"] for c in failed["calls"]], [512, 499])
        self.assertIn("injected engine failure", (self.capture / "chat/stderr").read_text())

    def test_child_killed_during_a_turn(self):
        # The runner kills a stuck child the same way after --timeout. The turn
        # never reaches the trace, but its finished calls must survive.
        opened, = self.failed_turn("os.kill(os.getpid(), 9)", "chat exited")
        self.assertNotIn("calls", opened)
        calls = [json.loads(line) for line in (self.capture / "chat/calls.jsonl").read_text().splitlines()]
        self.assertEqual([(c["offset"], c["length"]) for c in calls], [(0, 512), (512, 499)])

    def test_ordinary_capture(self):
        out = subprocess.check_output([sys.executable, "-B", probe.__file__, "--mock", "--arm", "chunked",
                                       "--scenario", "sessions", "--capture-dir", self.capture], timeout=120)
        report = json.loads(out)
        rows = evidence.checked_runs(report, True, set(), set())
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(not t["stream"] for t in rows.values()))
        self.assertEqual(report, json.loads((self.capture / "report.json").read_text()))

    def test_official_evidence(self):
        # Start with a valid native-shaped ABBA fixture. No rejection here
        # should depend on a mock backend or a different scenario layout.
        first = self.root / "profile"
        fixture.session(first, "a")
        reports = fixture.app_reports(first)
        paths = [self.root / f"{i}.json" for i in range(4)]

        def check(rows):
            for report, path in zip(rows, paths, strict=True):
                path.write_text(json.dumps(report))
            return qualification.report(first, latency=[paths])

        self.assertIn("latency", check(reports))
        for report in reports:
            report["capture"] = True
            for run in report["runs"]:
                run["capture"] = dict(complete=True, records=len(run["turns"]) + 1, stderr_sha256="1" * 64,
                                      trace_sha256="2" * 64, calls_sha256="3" * 64)
        self.assertIn("latency", check(reports))
        # All four reports are individually valid, but only one arm pays for call logging.
        mixed = deepcopy(reports)
        for report in mixed[1:3]:
            del report["capture"]
            for run in report["runs"]:
                del run["capture"]
        with self.assertRaisesRegex(ValueError, "capture settings"):
            evidence.compare(mixed)
        self.assertEqual(check(mixed)["status"], "failed")
        for mutate in (lambda r: r.update(piece_experiment={}), lambda r: r.update(completed=False),
                       lambda r: r["runs"][0].update(piece_policy={"name": "single"}),
                       lambda r: r["runs"][0]["turns"][0]["calls"][0].update(requested_tokens=512),
                       lambda r: r["runs"][0].pop("capture"), lambda r: r["runs"][0]["capture"].update(complete=False),
                       lambda r: r["runs"][0]["capture"].update(records=1),
                       lambda r: r["runs"][0]["capture"].pop("trace_sha256"),
                       lambda r: r["runs"][0]["capture"].pop("calls_sha256"),
                       lambda r: r["runs"][0]["capture"].update(calls_sha256="invalid")):
            bad = deepcopy(reports)
            mutate(bad[0])
            with self.assertRaises(ValueError):
                evidence.compare(bad)
            self.assertEqual(check(bad)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
