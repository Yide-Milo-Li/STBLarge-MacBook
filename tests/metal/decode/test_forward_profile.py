"""Offline contract tests using synthetic command buffers and timings."""
from argparse import Namespace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from forward_profile import F11_OPTION, F11_SHADER, SHADERS, TILES_SHADER, capture, checksum, run_decode, schedule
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
            "dispatches": 8, "head": stage(1), "fold": dict(encode_us=0, dispatches=0), "cache": cache, "layers": [layer], "submits": submits,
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
                          experts=4, layers=1, ple_layer=0, vocab=8, f11_columns="")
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
        self.assertEqual(row["stage_host_us"], dict(qsa=2, ple=2, router_shared=4, head=2, routed=12))
        self.assertAlmostEqual(row["stage_speedup_limits"]["head"], 210 / (210 - 12 - 2 - 2))
        self.assertAlmostEqual(row["stage_speedup_limits"]["routed"], 210 / (210 - 12 - 2 - 12))
        self.assertAlmostEqual(row["host_speedup_limits"]["wait_us"], 210 / 162)
        self.assertEqual(data["comparisons"][1]["a_over_b"], [210 / 170] * 2)
        self.assertAlmostEqual(row["draft_scenario"]["break_even_conditional_p"], 0.1)

    def test_stage_limit_covers_its_host_work(self):
        # A logit scan is no part of encoding, but it goes away with the head.
        records = [json.loads(line) for line in (self.root / "1-a-2.jsonl").read_text().splitlines()]
        for b in records[1:-1]:
            b["head_us"] += 1000
            b["wall_us"] += 1000
        self.save("1-a-2.jsonl", records)
        row = analyze(self.root)["runs"][2]
        self.assertGreater(row["stage_speedup_limits"]["head"], row["host_speedup_limits"]["head_us"])

    def test_fold(self):
        # Put a GDN layer after the QSA one. The later block folds it in the first submission,
        # which holds no other GDN work.
        def extend(r, folded):
            r[0]["layers"] = 2
            for b in r[1:-1]:
                fold = 5 if folded and b["pos"] else 0
                stage = dict(encode_us=0, dispatches=1)
                b["layers"].append(dict(b["layers"][0], layer=1, body="gdn", qsa_select_us=0, route_us=0, lookup_us=0,
                                        slot_wait_us=0, row_wait_us=0, ready_us=0, entry=stage, attention=stage,
                                        exit=stage, router_shared=stage, routed=stage,
                                        ple=dict(encode_us=0, dispatches=0)))
                last = b["submits"][-1]
                b["submits"].append(dict(last, layer=2, encode_us=1, done_us=last["done_us"] + 11))
                last.update(encode_us=1, dispatches=4)
                b["submits"][0]["dispatches"] += fold
                b["fold"] = dict(encode_us=0, dispatches=fold)
                b["dispatches"] += 4 + fold
                b["cache"]["hits"] += 1
        for item in self.completed:
            records = [json.loads(line) for line in (self.root / item["file"]).read_text().splitlines()]
            extend(records, item["file"].endswith("-2.jsonl"))
            self.save(item["file"], records)
        row = analyze(self.root)["runs"][2]
        self.assertEqual(row["counters"]["fold_dispatches"], 5)
        # Layer 1 in both blocks and the fold in the second, then the final commit.
        self.assertEqual(row["gpu_envelope_us"]["gdn"], 18)
        self.assertEqual(row["stage_host_us"]["gdn"], 10)
        serial = analyze(self.root)["runs"][0]
        self.assertEqual(serial["gpu_envelope_us"]["gdn"], 18)
        self.assertEqual(serial["counters"]["fold_dispatches"], 0)

        def surplus(r):
            r[2]["submits"][0]["dispatches"] += 1
            r[2]["dispatches"] += 1

        def early(r):
            r[1]["fold"]["dispatches"] = 5
            r[1]["submits"][0]["dispatches"] += 5
            r[1]["dispatches"] += 5

        def missing(r):
            r[2]["fold"]["dispatches"] = 0
            r[2]["submits"][0]["dispatches"] -= 5
            r[2]["dispatches"] -= 5
        for change in (surplus, early, missing):
            with self.subTest(change=change.__name__):
                self.reject_change(change)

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

    def test_grouped_f11_record(self):
        # An explicit scalar pair excludes the grouped kernels, so leave the pair to the decoder.
        self.plan["pair"] = None
        # Only the forwards of build b hold the library, with the source the plan names.
        self.plan["builds"]["b"] = dict(self.plan["builds"]["b"], shaders={
            **{name: "1" * 64 for name in SHADERS}, F11_SHADER: "2" * 64})
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "grouped F11"):
            analyze(self.root)
        for item in self.completed:
            _, arm, width = Path(item["file"]).stem.split("-")
            if arm == "b" and width != "0":
                records = [json.loads(line) for line in (self.root / item["file"]).read_text().splitlines()]
                records[0]["f11_columns"] = "2" * 64
                self.save(item["file"], records)
        self.assertIn("comparisons", analyze(self.root))
        (self.root / "plan.json").write_text(json.dumps(dict(self.plan, pair="scalar")))
        with self.assertRaisesRegex(ValueError, "--pair scalar"):
            analyze(self.root)
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        self.reject_change(lambda r: r[0].update(f11_columns="3" * 64))
        self.raw = "1-a-2.jsonl"
        self.reject_change(lambda r: r[0].update(f11_columns="2" * 64))
        self.plan["builds"]["b"]["shaders"]["other"] = "2" * 64
        with self.assertRaisesRegex(ValueError, "shader set"):
            list(schedule(self.plan))

    def capture(self, out, f11_columns, supported=True, b=True, pair=None):
        """Run the real capture loop on a stand-in decoder that reports the library it would load."""
        checkout = self.root / "checkout"
        for name in (*SHADERS, F11_SHADER):
            path = checkout / "stbl" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        for name in ("decode-a", "decode-b", "ids"):
            (self.root / name).write_text("0\n1\n2\n")
        seen = []

        def decode(command, stdout, stderr, env):
            width = int(command[command.index("--forward") + 1]) if "--forward" in command else 0
            arm = Path(command[0]).name[-1]
            seen.append((arm, width, {k: v for k, v in env.items() if k.startswith("STBL_METAL_")}))
            loaded = supported and width and env.get(F11_OPTION) == "1"
            header = dict(kind="run", version=1, forward=width, tokens=3, passes=1, context=8, capacity=16, readers=2,
                          mock=True, preload=False, pair=pair or "gd", device="mock-cpu", model="aa", top_k=1, experts=4,
                          layers=1, ple_layer=0, vocab=8,
                          f11_columns=checksum(checkout / "stbl" / F11_SHADER) if loaded else "")
            command[command.index("--forward-profile") + 1].write_text(json.dumps(header) + "\n")
            return subprocess.CompletedProcess(command, 0)

        args = Namespace(a=self.root / "decode-a", b=self.root / "decode-b" if b else None, root_a=checkout,
                         root_b=checkout, ckpt=self.root, ids=self.root / "ids", out=self.root / out, widths=[2],
                         rounds=2, lock_wait=0, passes=1, tokens=None, context=8, capacity=16, readers=2, pair=pair,
                         preload=False, mock=True, f11_columns=f11_columns)
        with patch("forward_profile.subprocess.run", side_effect=decode), patch("builtins.print"):
            capture(args)
        return json.loads((self.root / out / "plan.json").read_text())["builds"], seen

    def test_tile_shader_of_the_checkout(self):
        builds, _ = self.capture("before", [])
        self.assertEqual(set(builds["a"]["shaders"]), set(SHADERS))
        tiles = self.root / "checkout/stbl" / TILES_SHADER
        tiles.write_text("tiles")
        builds, _ = self.capture("after", [])
        self.assertEqual(set(builds["a"]["shaders"]), {*SHADERS, TILES_SHADER})
        self.assertEqual(builds["a"]["shaders"][TILES_SHADER], checksum(tiles))

    def test_f11_option_per_build(self):
        with patch.dict(os.environ, {"STBL_METAL_OTHER": "1"}):
            os.environ.pop(F11_OPTION, None)
            builds, seen = self.capture("candidate", ["b"])
            self.assertEqual(set(builds["a"]["shaders"]), set(SHADERS))
            self.assertEqual(builds["b"]["shaders"][F11_SHADER], checksum(self.root / "checkout/stbl" / F11_SHADER))
            self.assertEqual(len(seen), 8)
            for arm, _, options in seen:
                self.assertEqual(options, {F11_OPTION: "1" if arm == "b" else "0"})
            builds, seen = self.capture("control", [])
            self.assertEqual(set(builds["b"]["shaders"]), set(SHADERS))
            self.assertTrue(all(options == {F11_OPTION: "0"} for *_, options in seen))
            # A binary without the option stops the capture at its first forward.
            with self.assertRaisesRegex(ValueError, "grouped F11"):
                self.capture("unsupported", ["a"], supported=False)
            self.assertFalse((self.root / "unsupported/completed.json").exists())
            self.assertFalse((self.root / "unsupported/1-b-2.jsonl").exists())
            with self.assertRaisesRegex(ValueError, "needs --b"):
                self.capture("single", ["b"], b=False)
            # Every forward of such a build would be refused, so nothing is captured at all.
            for arms in (["a"], ["b"], ["a", "b"]):
                with self.assertRaisesRegex(ValueError, "--pair scalar"):
                    self.capture("conflict", arms, pair="scalar")
            self.assertFalse((self.root / "conflict").exists())
            _, seen = self.capture("scalar", [], pair="scalar")
            self.assertTrue(all(options == {F11_OPTION: "0"} for *_, options in seen))
            for value in ("1", "0", ""):
                with patch.dict(os.environ, {F11_OPTION: value}), self.assertRaisesRegex(ValueError, "unset"):
                    self.capture("inherited", ["b"])
            self.assertFalse((self.root / "inherited").exists())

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
