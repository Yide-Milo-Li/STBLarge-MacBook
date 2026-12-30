"""Host checks for kv_probe, optionally with a Linux simulator and a converted decode --write-kv-fixture."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kv_probe as probe


def counter(*values):
    def read(model, out, count):
        for i, value in enumerate(values[:count]):
            out[i] = value
        return len(values)
    return read


class ProbeTests(unittest.TestCase):
    def test_policy_and_window(self):
        for requested, hot, context, code, effective in (
            (None, 0, 65536, 0, 0), (None, 4, 32, 1, 4), ("tiered", 0, 65536, 1, 32768),
            ("resident", 0, 65536, 0, 0), ("auto", 0, 32768, 2, 0),
            ("auto", 0, 65536, 2, 32768), ("auto", 0, 131072, 2, 16384),
        ):
            with self.subTest(requested=requested, hot=hot, context=context):
                options = SimpleNamespace(kv_policy=requested, hot=hot, context=context, capacity=96)
                staging = 1024 if effective else 0
                lib = SimpleNamespace(stbl_metal_kv_policy=counter(code, effective, staging, 0, 0, 96, 96, 0))
                opened = dict(hot=effective, staging_bytes=0 if code == 2 else staging)
                self.assertEqual(probe.kv_policy(lib, 1, options, opened)["effective_hot"], effective)

    def test_refuse_ignored_or_mislabeled_auto(self):
        args = SimpleNamespace(kv_policy="auto", context=65536, hot=0, capacity=0)
        for read in (None, counter(2, 32768), counter(0, 0, 0, 0, 0, 0, 96, 96),
                     counter(2, 0, 0, 0, 0, 96, 96, 0), counter(2, 32768, 128, 100, 60, 92, 96, 5)):
            with self.subTest(read=read), self.assertRaises(ValueError):
                probe.kv_policy(SimpleNamespace(stbl_metal_kv_policy=read), 1, args, dict(hot=32768, staging_bytes=0))
        with self.assertRaisesRegex(ValueError, "before use"):
            lib = SimpleNamespace(stbl_metal_kv_policy=counter(2, 32768, 128, 100, 60, 92, 96, 4))
            probe.kv_policy(lib, 1, args, dict(hot=32768, staging_bytes=128))

    def test_expert_budget(self):
        lib = SimpleNamespace(stbl_metal_cache_budget=counter(1280, 64, 256, 0, 10, 96, 64, 0))
        plan = dict(resident_pending_bytes=100, selected_pending_bytes=60, resident_slots=92, selected_slots=96)
        self.assertEqual(probe.cache_policy(lib, 1, 96, True, plan)["budget"]["pending_bytes"], 64)
        with self.assertRaisesRegex(ValueError, "active expert cache"):
            probe.cache_policy(lib, 1, 96, True, dict(plan, selected_slots=95))
        with self.assertRaisesRegex(ValueError, "sizing policy"):
            probe.cache_policy(lib, 1, 96, False, plan)

    def test_automatic_fallback(self):
        args = SimpleNamespace(kv_policy="auto", context=65536, hot=0, capacity=0)
        opened = dict(hot=0, staging_bytes=0)
        for capacity, pending in ((0, 100), (96, 0)):
            args.capacity = capacity
            lib = SimpleNamespace(stbl_metal_kv_policy=counter(2, 0, 0, pending, pending, 96, 96, 0))
            self.assertEqual(probe.kv_policy(lib, 1, args, opened)["effective_hot"], 0)
        args.capacity = 0
        with self.assertRaisesRegex(ValueError, "unverified resident fallback"):
            probe.kv_policy(lib, 1, args, opened)
        with self.assertRaisesRegex(ValueError, "increase expert capacity"):
            lib = SimpleNamespace(stbl_metal_kv_policy=counter(2, 32768, 128, 100, 60, 96, 96, 0))
            probe.kv_policy(lib, 1, args, dict(hot=32768, staging_bytes=0))

    def test_staging_boundary(self):
        plan = dict(policy=2, planned_staging_bytes=1024, effective_hot=32768)
        staged = dict(staging_bytes=1024, read_groups=0)
        with self.assertRaisesRegex(ValueError, "before the first spill"):
            probe.check_staging(plan, staged, 32771)
        probe.check_staging(plan, staged, 32772)
        probe.check_staging(plan, dict(staged, read_groups=1), 32773)
        with self.assertRaisesRegex(ValueError, "unexpected KV staging"):
            probe.check_staging(plan, dict(staging_bytes=0, read_groups=1), 32773)

    def test_isolate_policy_from_shell(self):
        def capture(a, words):
            return [os.environ.get("STBL_METAL_KV_POLICY"), os.environ["STBL_METAL_KV_HOT"]]

        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "probe", capture):
            path = Path(tmp) / "ids"
            path.write_text("1")
            for i, flags in enumerate(([], ["--kv-policy", "auto"], ["--kv-policy", "resident", "--hot", "4"])):
                out = Path(tmp) / str(i)
                args = ["kv_probe", "--lib", tmp, "--ckpt", tmp, "--ids", str(path), "--out", str(out),
                        "--context", "32", "--prompt", "1", "--tokens", "1", *flags]
                with patch.object(sys, "argv", args), patch.object(sys, "path", sys.path.copy()), \
                        patch.dict(os.environ, STBL_METAL_KV_POLICY="tiered", STBL_METAL_KV_HOT="4"), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    if "--hot" in flags:
                        with self.assertRaises(SystemExit):
                            probe.main()
                        self.assertFalse(out.exists())
                    else:
                        probe.main()
                        self.assertEqual(json.loads(out.read_bytes()), ["auto" if flags else None, "0"])

    def test_trace_uses_native_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "qsa"
            trace.write_text("")
            options = SimpleNamespace(trace=trace, trace_decode=False, hot=0)
            words = dict(read_groups=5, write_groups=7, cold_groups=7)
            report = dict(hot=16384, kv_end=words)
            counters = dict(misses=5, write_groups=7, cold_groups=7)
            result = dict(queries=1, range=[0, 1], windows={"16384": dict(total=counters)})
            with patch.object(probe, "replay", return_value=result) as replay:
                probe.check_replay(options, report)
                self.assertEqual(replay.call_args.args[1], [16384])
                words["read_groups"] += 1
                with self.assertRaisesRegex(ValueError, "predicts"):
                    probe.check_replay(options, report)


def fixture(args):
    # Use an identical VM snapshot in both arms. On macOS the engine takes a real snapshot.
    probe.require(sys.platform == "linux", "slot comparison requires the Linux fixture's simulated VM snapshot")
    with tempfile.TemporaryDirectory() as tmp:
        def run(name, policy, *flags, context=65536, available=16 << 30, scratch=tmp):
            out = Path(tmp) / (name + ".json")
            env = dict(os.environ, STBL_METAL_TEST_AVAILABLE_BYTES=str(available),
                       STBL_METAL_KV_DIR=str(scratch), STBL_METAL_PREFILL_RETAIN="0", STBL_METAL_DECODE_SLRU="0")
            subprocess.run([sys.executable, "-B", str(Path(probe.__file__).resolve()), "--fixture",
                            "--lib", args.lib, "--ckpt", args.ckpt, "--ids", args.ids, "--out", out,
                            "--kv-policy", policy, "--context", str(context), "--prompt", "13", "--tokens", "4",
                            *flags], env=env, check=True)
            return json.loads(out.read_bytes())

        # Fit exactly the minimum plus one slot before reclaiming KV bytes.
        reserve = ("--reserve", "0.5")
        calibration = run("calibrate", "resident", *reserve)
        budget = calibration["cache_policy"]["budget"]
        available = (budget["headroom_bytes"] + budget["host_reserve_bytes"] + budget["pending_bytes"]
                     + (budget["minimum_slots"] + 1) * budget["slot_bytes"])
        base = run("base", "resident", *reserve, available=available)
        auto = run("auto", "auto", *reserve, available=available)
        plan = auto["kv_policy"]
        probe.require(plan["resident_slots"] == base["prefill"]["slots"] and plan["extra_slots"] > 0,
                      "tiered KV did not free expert slots at the same memory limit")
        probe.require(plan["planned_staging_bytes"] and not auto["kv_end"]["staging_bytes"],
                      "unused staging should count toward the budget without being allocated")
        # Removing the 0.5 GiB reserve and the same number of available bytes must cancel.
        default = run("default", "auto", available=available - (1 << 29))
        probe.require(default["kv_policy"] == plan, "default automatic sizing ignored the VM snapshot")
        saturated = run("saturated", "auto", *reserve)
        probe.require(not saturated["tiered"] and saturated["prefill"]["slots"] == budget["slots"],
                      "a saturated expert cache should keep resident KV")
        missing = Path(tmp) / "missing"
        fallback = run("fallback", "auto", *reserve, available=available, scratch=missing)
        probe.require(not fallback["tiered"] and fallback["prefill"]["slots"] == plan["resident_slots"],
                      "fallback did not use the resident slot budget")
        fixed = ("--capacity", str(plan["resident_slots"]))
        pinned = run("pinned", "auto", *fixed)
        probe.require(pinned["tiered"] and not pinned["kv_policy"]["extra_slots"], "wrong fixed capacity policy")
        pinned_fallback = run("pinned-fallback", "auto", *fixed, scratch=missing)
        probe.require(not pinned_fallback["tiered"], "fixed capacity did not fall back without scratch space")
        short = run("short", "auto", *fixed, context=32768)
        edge = run("edge", "auto", *reserve, context=32769, available=available)
        probe.require(not edge["tiered"] and not edge["hot"], "ring padding displaced an expert near the threshold")
        b = edge["cache_policy"]["budget"]
        tight = b["pending_bytes"] + b["headroom_bytes"] + b["host_reserve_bytes"] + b["minimum_slots"] * b["slot_bytes"] - 1
        rescue = run("rescue", "auto", *reserve, context=32769, available=tight)
        probe.require(rescue["hot"] == 16384 and rescue["kv_policy"]["resident_slots"] == b["minimum_slots"] - 1,
                      "smaller window not tried when the resident and 32K layouts both fail")
        cold = run("cold", "tiered", *fixed, "--hot", "4")
        probe.require(not short["tiered"] and not short["kv_end"]["staging_bytes"], "short context was tiered")
        probe.require(cold["kv_end"]["read_groups"] and cold["kv_end"]["write_groups"], "missing cold traffic")
        runs = (calibration, base, auto, default, saturated, fallback, pinned, pinned_fallback, short, edge, rescue, cold)
        probe.require(len({r["output_sha256"] for r in runs}) == 1, "output mismatch")
        print(f"PASS equal token IDs with {plan['resident_slots']} resident and {plan['selected_slots']} automatic slots")


if __name__ == "__main__":
    if "--lib" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("lib", "ckpt", "ids"):
            parser.add_argument("--" + key, required=True)
        fixture(parser.parse_args())
    else:
        unittest.main()
