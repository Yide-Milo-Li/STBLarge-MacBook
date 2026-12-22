"""The checkers of the replay's report and of the probe's, on edited copies of archived reports."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import check_phase3_probe
import check_replay_report

DOCS = Path(__file__).resolve().parents[3] / "docs/metal"


class SimulatorComparisonTest(unittest.TestCase):
    """Which runs of a racing look-ahead prefetch must have the simulator's counts."""

    def setUp(self):
        cells = json.loads((DOCS / "phase3-m5pro-replay-correct.json").read_text(encoding="utf-8"))["cells"]
        (self.report,) = [c["report"] for c in cells if c["name"] == "lookahead-8-racing"]
        # The archived run cancelled reads, so its counts are not the simulator's. Let every read land.
        cache = self.report["cache"]
        cache["cancelled_reads"] = 0
        cache["loads"] = cache["demand_misses"] + cache["prefetch_reads"]
        cache["read_bytes"] = cache["loads"] * self.report["config"]["slot_bytes"]

    def problems(self, revived, comparable):
        self.report["cache"]["revived_reads"] = revived
        self.report["simulator_comparable"] = comparable
        return check_replay_report.check_text(json.dumps(self.report), "correct", "selected")[0]

    def test_revived_read(self):
        # Its slot could not be evicted while the read was under way, so other counts are no fault.
        self.assertEqual(self.problems(1, False), [])
        self.assertIn("simulator_comparable disagrees with the counters", self.problems(1, True))

    def test_every_read_landed(self):
        self.assertIn("the cache's counts are not the simulator's", self.problems(0, True))
        self.assertIn("simulator_comparable disagrees with the counters", self.problems(0, False))


class ProbeRoundTripTest(unittest.TestCase):
    """The probe's third decision follows from its measurements."""

    def setUp(self):
        self.report = json.loads((DOCS / "phase3-m5pro-probe.json").read_text(encoding="utf-8"))
        self.decision = self.report["decisions"]["c_round_trip_mechanism"]

    def check(self, report):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.json"
            path.write_bytes(json.dumps(report).encode("utf-8"))
            check_phase3_probe.check_probe(path)

    def test_archived_decision(self):
        self.check(self.report)

    def test_edited_decision(self):
        edits = {
            "dispatcher_change_justified": False,
            "recommended_mechanism": "wait_until_completed",
            "idle_best_mechanism": "shared_event_sync",
            "queued_best_mechanism": "shared_event_sync",
            "idle_best_p50_us": {"forward": 90.0, "reverse": 98.25},
            "queued_speedup_p50": {"forward": 1.4283, "reverse": 9.0},
        }
        for field, value in edits.items():
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, "decision c"):
                report = copy.deepcopy(self.report)
                report["decisions"]["c_round_trip_mechanism"][field] = value
                self.check(report)
        with self.subTest("an unjustified change"), self.assertRaisesRegex(AssertionError, "decision c"):
            report = copy.deepcopy(self.report)
            report["decisions"]["c_round_trip_mechanism"].update(
                dispatcher_change_justified=False, recommended_mechanism="wait_until_completed")
            self.check(report)

    def test_slower_poll(self):
        # The poll 10% under the wait instead of 15%: still the best, no longer worth a change.
        runs = self.report["measurements"]["m3_host_round_trip"]
        for order, run in runs.items():
            cells = {(c["mechanism"], c["condition"]): c["round_trip_us"] for c in run["cells"]}
            wait, poll = cells["wait_until_completed", "idle"], cells["cpu_spin_poll", "idle"]
            poll["p50"] = 0.9 * wait["p50"]
            self.decision["idle_best_p50_us"][order] = poll["p50"]
            self.decision["idle_speedup_p50"][order] = wait["p50"] / poll["p50"]
        with self.assertRaisesRegex(AssertionError, "decision c"):
            self.check(self.report)
        self.decision.update(dispatcher_change_justified=False, recommended_mechanism="wait_until_completed")
        self.check(self.report)


if __name__ == "__main__":
    unittest.main()
