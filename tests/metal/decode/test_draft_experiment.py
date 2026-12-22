"""Offline checks and an optional end-to-end run on test_host_decode's five-layer fixture."""
import argparse
from copy import deepcopy
import ctypes as ct
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from draft_experiment_analysis import acceptance, measured, report, scenarios


PRICES = dict(name="test", verify_ms=list(range(2, 10)), draft_ms=0.5, flush_ms=1)


def row(pos, proposed, kept):
    return dict(position=pos, proposed=proposed, kept=kept, draft_ms=1, verify_ms=2, rollback_ms=0.5)


class Offline(unittest.TestCase):
    def test_denominators(self):
        # Full success, rejection at depth 2, cost stop at 1, no proposal,
        # then a two-token tail. The tail gives no verdict at depth 2.
        rounds = [row(0, 7, 8), row(8, 7, 2), row(10, 1, 2), row(12, 0, 1), row(13, 7, 2)]
        curve = acceptance(rounds, 15)
        self.assertEqual(len(curve), 7)
        self.assertEqual(curve[0], dict(depth=1, eligible=5, offered=4, reached=4, accepted=4,
                                        conditional=1, cumulative=1, policy_yield=0.8))
        self.assertEqual(curve[1], dict(depth=2, eligible=4, offered=2, reached=2, accepted=1,
                                        conditional=0.5, cumulative=0.5, policy_yield=0.25))
        self.assertEqual(curve[2]["conditional"], 1)
        self.assertEqual(curve[2]["cumulative"], 0.5)
        self.assertEqual(curve[6]["cumulative"], 1)
        run = dict(mode="auto", norm=0, rounds=rounds, flush_ms=None, flush_ema_ms=0.25,
                   prefill_ms=6, counters=dict(main_hits=1, main_misses=9, draft_hits=2, draft_misses=7))
        r = measured(run, 0, 15, 12, 2)
        self.assertEqual(r["tail_clipped_proposals"], 7)
        self.assertEqual(r["zero_proposal_rounds"], 1)
        self.assertEqual(r["verified_positions"], 20)
        self.assertEqual(r["tokens_per_round"], 3)
        self.assertEqual(r["round_ms"], 3.5)
        self.assertEqual(r["break_even_tokens"], 1.75)
        self.assertEqual(r["speedup_vs_serial"], 6 / 3.5)

    def test_censored_and_rejected(self):
        curve = acceptance([row(0, 7, 1), row(1, 7, 1), row(2, 7, 1)], 3)
        self.assertEqual(curve[0]["conditional"], 0)
        self.assertIsNone(curve[1]["conditional"])
        self.assertEqual(curve[1]["cumulative"], 0)
        self.assertIsNone(curve[2]["cumulative"])
        self.assertIsNone(curve[2]["policy_yield"])
        for depth in range(1, 8):
            curve = acceptance([row(0, 7, depth)], 8)
            self.assertEqual(curve[depth - 1]["conditional"], 0)
            self.assertTrue(all(d["conditional"] is None for d in curve[depth:]))
            self.assertTrue(all(d["cumulative"] == 1 for d in curve[:depth - 1]))

    def test_scenarios(self):
        rounds = [row(0, 7, 8), row(8, 7, 1), row(9, 7, 2)]
        prices = [PRICES, dict(PRICES, name="prior", acceptance=[0.5, 0.25] + [0] * 5, serial_ms=4)]
        observed, assumed = scenarios(prices, rounds, 16, 2)
        self.assertEqual(observed["full_rounds"], 2)
        self.assertEqual(observed["depths"][7]["estimate"]["tokens_per_round"], 4.5)
        self.assertEqual(observed["depths"][7]["estimate"]["break_even_tokens"], 6.75)
        self.assertEqual(assumed["depths"][2]["estimate"]["tokens_per_round"], 1.625)
        self.assertEqual(assumed["depths"][2]["estimate"]["break_even_round_ms"], 6.5)
        self.assertIsNone(scenarios([PRICES], rounds[2:], 11, 2)[0]["depths"][1]["estimate"])
        for bad in (dict(draft_ms=-1), dict(flush_ms=math.nan), dict(serial_ms=0), dict(verify_ms=[1]),
                    dict(acceptance=[1] * 6), dict(acceptance=[1.2] * 7), dict(unknown=2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scenarios([dict(PRICES, **bad)], rounds, 16, 2)


def host(lib_path, ckpt):
    from draft_experiment import capture, library

    here = Path(__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        short, long = root / "short", root / "long"
        short.write_text("10 11 12")
        long.write_text(" ".join(map(str, range(10, 21))))
        raw, output, prices = root / "capture.json", root / "analysis.json", root / "prices.json"
        prices.write_text(json.dumps([PRICES]))
        cmd = [sys.executable, "-B", here / "draft_experiment.py", "--backend", "host", "--lib", lib_path,
               "--ckpt", ckpt, "--capacity", "32", "--ids", short, "--ids", long, "--steps", "10", "--out", raw]
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, "-B", here / "draft_experiment_analysis.py", raw,
                        "--scenarios", prices, "--out", output], check=True)
        data = json.loads(raw.read_text())
        summary = json.loads(output.read_text())
        assert summary["first_selection_rows"] == 12 and len(summary["cases"]) == 2
        for case in summary["cases"]:
            assert len(case["runs"]) == 9
            for run in case["runs"]:
                assert run["counters"]["compute_ms"] is None and run["flush_ms"] is None
                if run["mode"] == "fixed":
                    assert run["counters"]["draft_misses"] > 0 and run["scenarios"][0]["full_rounds"]
                    assert run["anchors_at_or_past_selection"] and run["tail_clipped_proposals"]
                elif run["mode"] == "zero":
                    assert run["zero_proposal_rounds"] == 10 and run["tokens_per_round"] == 1
                    assert run["counters"]["draft_misses"] == 0
        for index, path, value in [
            (1, ("token_sha256",), "0" * 64), (2, ("logit_sha256",), "1" * 64),
            (3, ("state", "main"), "2" * 64), (7, ("state", "mtp"), "3" * 64),
            (4, ("rounds", 0, "proposed"), 1), (2, ("rounds", 0, "kept"), 0),
            (3, ("rounds", 1, "position"), 100), (8, ("state", "layout"), 3),
            (2, ("counters", "main_misses"), -1), (3, ("rounds", 0, "verify_ms"), math.inf),
        ]:
            broken = deepcopy(data)
            target = broken["cases"][0]["runs"][index]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with unittest.TestCase().assertRaises(ValueError):
                report(broken)
        for flags in ([], ["--steps", "0"], ["--capacity", "-1"]):
            assert subprocess.run(cmd + flags, capture_output=True).returncode != 0
        assert json.loads(raw.read_text()) == data

    lib = library(lib_path)
    # Force both a complete success and a clipped success through the real
    # verifier. Untuned synthetic weights tend to reject the first proposal.
    step, draft = lib.stbl_step, lib.stbl_draft
    prompt = [10, 11, 12]
    args = argparse.Namespace(backend="host", ckpt=ckpt, capacity=32, steps=11)
    predictions = []

    def remember(model, token, logits):
        prediction = step(model, token, logits)
        if len(predictions) < args.steps:
            predictions.append(prediction)
        return prediction

    def match(model, token, drafts, conf):
        n = draft(model, token, drafts, conf)
        offset = lib.stbl_pos(model) - len(prompt)
        for i, proposal in enumerate(predictions[offset:offset + n]):
            drafts[i] = proposal
        return n

    with patch.object(lib, "stbl_step", remember), patch.object(lib, "stbl_draft", match):
        case = capture(lib, args, prompt)
        for run in case["runs"]:
            if run["mode"] == "fixed":
                assert [r["kept"] for r in run["rounds"]] == [8, 3]

    # Change a low logit bit in a retained row without touching the selected
    # token. This exercises the capture path as well as the offline checker.
    original = lib.stbl_step_n

    def flip(model, block, width, logits, choices):
        result = original(model, block, width, logits, choices)
        ct.c_uint32.from_address(logits).value ^= 1
        return result

    args.steps = 2
    with patch.object(lib, "stbl_step_n", flip), unittest.TestCase().assertRaisesRegex(ValueError, "logit_sha256"):
        capture(lib, args, prompt)
    print("PASS paired host capture, offline scenarios, bit changes and invalid inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path)
    p.add_argument("--ckpt", type=Path)
    a = p.parse_args()
    if bool(a.lib) != bool(a.ckpt):
        p.error("supply both --lib and --ckpt for the host test")
    if not unittest.main(argv=[sys.argv[0]], exit=False).result.wasSuccessful():
        sys.exit(1)
    if a.lib:
        host(a.lib, a.ckpt)
