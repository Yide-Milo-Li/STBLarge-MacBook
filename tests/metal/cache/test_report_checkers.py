"""The checker of the replay's report on edited copies of an archived one."""

import json
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
