"""Offline checks and an optional end-to-end run on test_host_decode's five-layer fixture."""
import argparse
from copy import deepcopy
import ctypes as ct
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from draft_experiment_analysis import TIMINGS, acceptance, measured, report, scenarios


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
        # Seven labels from the first block and one from the third. The other
        # proposals exceed the budget or do not exist.
        run = dict(mode="auto", norm=0, rounds=rounds, flush_ms=None, flush_ema_ms=0.25,
                   verify_prior_s=[0.1, 0.01], calibration_labels=8,
                   prefill_ms=6, counters=dict(main_hits=1, main_misses=9, draft_hits=2, draft_misses=7))
        r = measured(run, 0, 15, 12, 2)
        self.assertEqual(r["tail_clipped_proposals"], 7)
        self.assertEqual(r["zero_proposal_rounds"], 1)
        self.assertEqual(r["verified_positions"], 20)
        self.assertEqual((r["verified_drafts"], r["accepted_drafts"]), (15, 10))
        self.assertEqual(r["tokens_per_round"], 3)
        self.assertEqual(r["round_ms"], 3.5)
        self.assertEqual(r["break_even_tokens"], 1.75)
        self.assertEqual(r["speedup_vs_serial"], 6 / 3.5)
        self.assertEqual(measured(dict(run, verify_prior_s=[-0.1, 0]), 0, 15, 12, 2)["verify_prior_s"], [-0.1, 0])
        for bad in (dict(calibration_labels=9), dict(calibration_labels=None), dict(flush_ema_ms=0.5),
                    dict(flush_ema_ms=None), dict(flush_ms=1), dict(verify_prior_s=None),
                    dict(verify_prior_s=[0.1]), dict(verify_prior_s=[0.1, -1]), dict(verify_prior_s=[math.nan, 1])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                measured(dict(run, **bad), 0, 15, 12, 2)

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
    from draft_experiment import VerifyCost, capture, counters, library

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
        # Prefill reads must not enter the counters, whatever the prompt length.
        reads = [sum(case["runs"][0]["counters"][k] for k in ("main_hits", "main_misses")) for case in summary["cases"]]
        assert reads[0] == reads[1] > 0
        assert [case["runs"][0]["anchors_at_or_past_selection"] for case in summary["cases"]] == [1, 9]
        for raw_case, case in zip(data["cases"], summary["cases"]):
            assert len(case["runs"]) == 9
            for captured, run in zip(raw_case["runs"], case["runs"]):
                # Every comparison, serial MTP runs included, uses the MTP-disabled baseline.
                assert run["break_even_round_ms"] == run["tokens_per_round"] * case["runs"][0]["ms_per_token"]
                assert run["counters"]["compute_ms"] is None and run["flush_ms"] is None
                if run["mode"] == "fixed":
                    assert run["counters"]["draft_misses"] > 0 and run["scenarios"][0]["full_rounds"]
                    assert run["anchors_at_or_past_selection"] and run["tail_clipped_proposals"]
                elif run["mode"] == "zero":
                    assert run["zero_proposal_rounds"] == 10 and run["tokens_per_round"] == 1
                    assert run["counters"]["draft_misses"] == 0
                    # These draft calls do nothing but flush. The saved price
                    # must be close to the same average of their wall times.
                    ema = 0.0
                    for r in captured["rounds"]:
                        ema = 0.9 * ema + 0.1 * r["draft_ms"]
                    assert 0.5 * ema < run["flush_ema_ms"] <= ema
        for index, path, value in [
            (1, ("token_sha256",), "0" * 64), (2, ("logit_sha256",), "1" * 64),
            (3, ("state", "main"), "2" * 64), (7, ("state", "mtp"), "3" * 64),
            (4, ("rounds", 0, "proposed"), 1), (2, ("rounds", 0, "kept"), 0),
            (3, ("rounds", 1, "position"), 100), (8, ("state", "layout"), 3),
            (2, ("counters", "main_misses"), -1), (3, ("rounds", 0, "verify_ms"), math.inf),
            (4, ("counters", "draft_misses"), 1), (1, ("counters", "draft_hits"), 1),
            (0, ("counters", "compute_ms"), 1), (1, ("rounds", 0, "draft_ms"), 0),
            (0, ("state", "mtp"), "4" * 64), (2, ("flush_ema_ms",), 0), (7, ("flush_ema_ms",), 1e9),
            (2, ("calibration_labels",), 1), (0, ("calibration_labels",), 0), (4, ("verify_prior_s",), [1, 1]),
        ]:
            broken = deepcopy(data)
            target = broken["cases"][0]["runs"][index]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with unittest.TestCase().assertRaises(ValueError):
                report(broken)
        for change in (dict(cases=[]), dict(cases=[dict(data["cases"][0], runs=data["cases"][0]["runs"][::-1])])):
            with unittest.TestCase().assertRaises(ValueError):
                report(dict(data, **change))
        # Metal numbers its layouts one lower and always returns the five
        # timings. A lost measurement must not pass as an unavailable one.
        device = dict(deepcopy(data), backend="mock")
        for case in device["cases"]:
            for run in case["runs"]:
                run["state"]["layout"] -= 1
                run["counters"].update(dict.fromkeys(TIMINGS, 1.0))
        report(device)
        for lost in (None, -1, math.nan):
            device["cases"][1]["runs"][6]["counters"]["head_ms"] = lost
            with unittest.TestCase().assertRaises(ValueError):
                report(device)
        outside = root / "outside"
        outside.write_text("10 96")
        fresh = ["--out", root / "fresh.json"]
        for flags, code in (([], 2), (["--steps", "0"], 2), (["--capacity", "-1"], 2),
                            (["--out", root / "missing" / "capture.json"], 2), ([*fresh, "--ids", outside], 1)):
            assert subprocess.run(cmd + flags, capture_output=True).returncode == code
        wrong = subprocess.run([*cmd, *fresh, "--backend", "metal"], capture_output=True, text=True)
        assert wrong.returncode == 1 and "Metal-linked library" in wrong.stderr and not (root / "fresh.json").exists()
        assert json.loads(raw.read_text()) == data

    lib = library(lib_path)
    # Each slot has a distinct value in seconds. The capture reports milliseconds.
    def timings(model, values, count):
        values[:] = range(count)
        return count

    with patch.object(lib, "stbl_timing", timings), patch.object(lib, "stbl_stats"), patch.object(lib, "stbl_draft_stats"):
        sample = counters(lib, None)
        assert {k: v for k, v in sample.items() if k.endswith("_ms")} == dict(
            row_wait_ms=1000, router_ms=3000, expert_read_ms=4000, compute_ms=5000, head_ms=7000)

    # A cheap verifier and a confident prior force nonempty automatic blocks.
    # One step clips the block, so only the longer run may train the fit.
    given, draft_auto = [], lib.stbl_draft_auto

    def priced(model, token, drafts, conf, a, slope, draft):
        given.append((a, slope))
        return draft_auto(model, token, drafts, conf, a, slope, draft)

    with patch.dict(os.environ, STBL_QW_CAL_PRIOR="9,0", STBL_VPRIOR_AS="0.1,0.00001", STBL_VPRIOR_SCALE="1",
                    STBL_VPRIOR_HOLD="0"), patch.object(lib, "stbl_draft_auto", priced):
        for steps in (8, 1):
            given.clear()
            args = argparse.Namespace(backend="host", ckpt=ckpt, capacity=32, steps=steps)
            case = capture(lib, args, [10, 11, 12])
            autos = [run for run in case["runs"] if run["mode"] == "auto"]
            assert all(run["rounds"][0]["proposed"] for run in autos)
            assert all(bool(run["calibration_labels"]) == (steps == 8) for run in autos)
            # Replay the captured rounds. The library must have received
            # exactly the fit they produce, in seconds.
            actual = [p for p in given if p != (0.0, 1.0)]  # without the zero control
            for run in autos:
                cost, pos = VerifyCost(*run["verify_prior_s"], shape=True, carry=False, scale=True, hold=False), 3
                for r in run["rounds"]:
                    assert actual.pop(0) == cost.fit()
                    cost.add(min(1 + r["proposed"], 3 + steps - pos), r["verify_ms"] / 1000)
                    pos += r["kept"]
                measured(run, 3, steps, 12, 1)
            assert not actual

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

    # The second save of a session follows its reload.
    saves, save = [], lib.stbl_state_save

    def drift(model, data, size):
        result = save(model, data, size)
        saves.append(size)
        if len(saves) == 2:
            ct.c_uint8.from_address(ct.addressof(data) + size - 1).value ^= 1
        return result

    with patch.object(lib, "stbl_state_save", drift), \
            unittest.TestCase().assertRaisesRegex(ValueError, "changed on reload"):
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
