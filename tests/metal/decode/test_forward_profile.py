"""Offline contract tests using synthetic command buffers and timings."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from forward_profile import SHADERS, checksum, run_decode, schedule
from forward_profile_analysis import analyze, draft_price


def block(pos, width, wall, mock):
    def stage(n):
        return dict(encode_us=n, dispatches=n)

    # The split front contains PLE, the back contains the router. The
    # previous routed lease is read only by the head in this one-layer model.
    layer = dict(layer=0, body="qsa", entry=stage(2), ple=stage(1), attention=stage(2), exit=stage(2),
                 router_shared=stage(1), routed=stage(1), route_us=2, qsa_select_us=1, lookup_us=1,
                 slot_wait_us=1, row_wait_us=1, ready_us=1, hits=1, misses=0, late=0, pairs=width, unique=1)
    submits = [dict(layer=i, part=part, encode_us=n, dispatches=n, commit_us=2, wait_us=8,
                    done_us=done, gpu_us=None if mock else 6, batch_us=None if mock else 8)
               for i, part, n, done in ((0, 1, 3, 20), (0, 2, 3, 40), (1, 0, 2, 62))]
    cache = dict(hits=1, misses=0, late=0, evictions=0, read_bytes=0, read_ns=0, crc_ns=0,
                 bind_ns=0, row_bytes=4096, row_read_ns=1000000)
    return {"kind": "block", "pass": 1, "pos": pos, "width": width, "wall_us": wall, "head_us": 1,
            "encode_us": 9, "slot_wait_us": 1, "row_wait_us": 1, "select_us": 3, "lookup_us": 2,
            "dispatches": 8, "head": stage(1), "cache": cache, "layers": [layer], "submits": submits,
            "rows": [[i, i + 1, "ab"] for i in range(pos, pos + width)]}


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fixture()

    def fixture(self, mock=False):
        build = dict(binary="0" * 64, shaders={name: "1" * 64 for name in SHADERS})
        cfg = dict(version=1, tokens=3, context=8, capacity=16, readers=2, preload=True, passes=1,
                   mock=mock, pair="scalar")
        self.plan = dict(cfg, ids_sha256=sha256(b"0\n1\n2\n").hexdigest(), widths=[2], rounds=2,
                         builds={"a": build, "b": build})
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        self.completed = []
        for name in schedule(self.plan):
            _, arm, w = Path(name).stem.split("-")
            header = dict(cfg, kind="run", forward=int(w), device="fixture", model="aa", top_k=1,
                          experts=4, layers=1, ple_layer=0, vocab=8)
            width = int(w) or 1
            blocks = [block(i, min(3 - i, width), 100 if arm == "a" else 80, mock)
                      for i in range(0, 3, width)]
            self.save(name, [header, *blocks, {"kind": "end", "pass": 1, "final_commit_us": 10 if int(w) else 0}])
        self.raw = "1-b-2.jsonl"

    def save(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        if name not in [item["file"] for item in self.completed]:
            self.completed.append({"file": name})
        for item in self.completed:
            if item["file"] == name:
                item["sha256"] = checksum(path)
        (self.root / "completed.json").write_text(json.dumps(self.completed))

    def test_coverage_accounting_and_pairing(self):
        self.assertEqual(list(schedule(self.plan)),
                         ["1-a-0.jsonl", "1-b-0.jsonl", "1-a-2.jsonl", "1-b-2.jsonl",
                          "2-b-2.jsonl", "2-a-2.jsonl", "2-b-0.jsonl", "2-a-0.jsonl"])
        data = analyze(self.root)
        self.assertTrue(data["performance_valid"])
        row = data["runs"][2]
        self.assertEqual(row["actual_widths"], {"2": 1, "1": 1})
        self.assertEqual(row["total_us"], 210)
        self.assertEqual(sum(row["host_us"].values()), 210)
        self.assertEqual(row["host_us"]["commit_us"], 12)
        self.assertEqual(row["host_us"]["wait_us"], 48)
        self.assertEqual(row["gpu_us"], 36)
        self.assertEqual(row["batch_us"], 48)
        self.assertEqual(row["counters"]["row_read_ns"], 2000000)
        self.assertEqual(row["gpu_envelope_us"], dict(dense_hc=24, ple=12, qsa=24, router_shared=12, routed=12, head=12))
        self.assertEqual(row["encode_detail_us"], dict(dense_hc=4, ple=2, qsa=4, router_shared=2, routed=2, head=2))
        self.assertAlmostEqual(row["stage_speedup_limits"]["head"], 210 / (210 - 12 - 2))
        self.assertAlmostEqual(row["host_speedup_limits"]["wait_us"], 210 / 162)
        self.assertEqual(data["comparisons"][1]["a_over_b"], [210 / 170] * 2)
        self.assertAlmostEqual(row["draft_scenario"]["break_even_conditional_p"], 0.1)

    def test_clipped_draft(self):
        row = {"blocks": 2, "tail": 1, "total_us": 210}
        scenario = draft_price(row, 2, 0.1, 0.02, 0.4)
        self.assertAlmostEqual(scenario["break_even_tokens"], 1.15)
        self.assertAlmostEqual(scenario["break_even_conditional_p"], 0.3)
        self.assertAlmostEqual(scenario["tokens_per_round"], 1.2)
        impossible = draft_price(row, 2, 0.1, 1.0, 1.0)
        self.assertFalse(impossible["can_beat_serial"])
        self.assertIsNone(impossible["break_even_conditional_p"])
        self.assertIsNone(draft_price(dict(row, blocks=1), 8, 0.1, 0.0, 0.5)["break_even_conditional_p"])

    def test_mock_suppresses_performance(self):
        self.fixture(True)
        data = analyze(self.root)
        self.assertFalse(data["performance_valid"])
        self.assertNotIn("comparisons", data)
        self.assertNotIn("ms_per_token", data["runs"][0])
        self.reject_change(lambda r: r[1]["submits"][0].update(gpu_us=1))

    def reject_change(self, change):
        records = [json.loads(line) for line in (self.root / self.raw).read_text().splitlines()]
        modified = json.loads(json.dumps(records))
        change(modified)
        # Recompute the file checksum so each mutation reaches its semantic check.
        self.save(self.raw, modified)
        with self.assertRaises(ValueError):
            analyze(self.root)
        self.save(self.raw, records)

    def test_invalid_capture(self):
        for mutation in (
            lambda r: r.pop(),
            lambda r: r.pop(2),
            lambda r: r.append(r[-1]),
            lambda r: r[0].update(model="bb"),
            lambda r: r[0].update(forward=1),
            lambda r: r[0].update(device="mock-cpu"),
            lambda r: r[1].update(pos=1),
            lambda r: r[2].update(width=2),
            lambda r: r[2]["rows"][0].__setitem__(0, 0),
            lambda r: r[2]["rows"][0].__setitem__(1, 1),
            lambda r: r[2]["rows"][0].__setitem__(2, "ac"),
            lambda r: r[1].update(wall_us=float("nan")),
            lambda r: r[1].update(head_us=-1),
            lambda r: r[1].update(head_us=99),
            lambda r: r[1].update(encode_us=10),
            lambda r: r[1]["layers"][0].update(unique=2),
            lambda r: r[1]["layers"][0]["ple"].update(encode_us=3),
            lambda r: r[1]["cache"].update(misses=1),
            lambda r: r[1]["cache"].update(read_bytes=1234),
            lambda r: r[1]["submits"][0].update(gpu_us=0),
            lambda r: r[1]["submits"][0].update(gpu_us=9),
            lambda r: r[1]["submits"][0].update(batch_us=12),
            lambda r: r[1]["submits"][1].update(done_us=20),
            lambda r: r[1]["submits"][1].update(part=0),
            lambda r: r[1]["submits"][2].update(dispatches=1),
            lambda r: r[1]["submits"].pop(),
            lambda r: r[-1].update(final_commit_us=0),
        ):
            with self.subTest(line=mutation.__code__.co_firstlineno):
                self.reject_change(mutation)

    def test_manifest_and_prices(self):
        for changes in (dict(widths=[1, 1]), dict(widths=[9]), dict(rounds=1), dict(widths=[True])):
            with self.assertRaises(ValueError):
                list(schedule(dict(self.plan, **changes)))
        for price, p in ((-1, 1), (0, 1.1), (float("inf"), 0)):
            with self.assertRaises(ValueError):
                analyze(self.root, price, p)
        path = self.root / self.raw
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed raw"):
            analyze(self.root)
        (self.root / "completed.json").write_text(json.dumps(self.completed[::-1]))
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            analyze(self.root)

    def test_lock_refusals(self):
        def busy(command, stdout, **kwargs):
            stdout.write("Metal benchmark busy: another benchmark or checkpoint test holds the lock\n")
            stdout.flush()
            return subprocess.CompletedProcess(command, 75)

        with patch("forward_profile.time.sleep") as sleep, patch("forward_profile.subprocess.run") as run:
            run.side_effect = busy
            with self.assertRaisesRegex(ValueError, "exited 75"):
                run_decode([], self.root / "busy.jsonl", 0)
            with self.assertRaisesRegex(ValueError, "exited 75"):
                run_decode([], self.root / self.raw, 5)
            sleep.assert_not_called()
            run.side_effect = [subprocess.CompletedProcess([], 75)]
            with self.assertRaisesRegex(ValueError, "exited 75"):
                run_decode([], self.root / "lock-error.jsonl", 5)
            sleep.assert_not_called()
            run.side_effect = busy
            sleep.side_effect = lambda _: setattr(run, "side_effect", [subprocess.CompletedProcess([], 0)])
            run_decode([], self.root / "wait.jsonl", 5)
            sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
