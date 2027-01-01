"""Host checks for kv_probe, optionally with a Linux simulator and a converted decode --write-kv-fixture."""

import argparse
import contextlib
import ctypes as ct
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
    def test_protection_snapshots(self):
        values = iter((0, 72))
        lib = SimpleNamespace(stbl_metal_decode_protection_limit=lambda m: next(values))
        policy = probe.cache_policy(lib, 1, 96, False, None)
        probe.read_protection(lib, 1, policy, "protected_slots_end")
        self.assertEqual(policy, {"protected_slots": 0, "protected_slots_end": 72})
        legacy = {}
        probe.read_protection(SimpleNamespace(), 1, legacy, "protected_slots_end")
        self.assertFalse(legacy)

    def test_burst_across_sample_boundary(self):
        def draft(model, head, ids, *price):
            ids[:6] = range(head + 1, head + 7)
            return 6

        def step(model, tokens, width, logits, guesses):
            guesses[:width] = range(tokens[0] + 1, tokens[0] + width + 1)
            return 0

        lib = SimpleNamespace(stbl_step_n=step, stbl_draft_auto=draft, stbl_rollback=lambda m, n: 0)
        cost = SimpleNamespace(fit=lambda: (1, 1), add=lambda n, t: None)
        out, data = probe.decode(lib, 1, cost, 0, 256, True)
        self.assertEqual(out, list(range(257)))
        self.assertEqual(data["by_width"], [4, 0, 0, 0, 0, 0, 36, 0])
        self.assertEqual(data["by_width"], data["by_keep"])
        self.assertEqual(data["through_token_positions"],
                         {"128": {"retained": 133, "verified": 133}, "256": {"retained": 256, "verified": 256}})

        # The same two rejected proposals in reverse order change neither
        # the greedy tokens nor the total number of columns verified.
        def rejected(offers):
            lib.stbl_draft_auto = lambda *args: next(offers)
            return probe.decode(lib, 1, cost, 0, 9, True)

        a, first = rejected(iter([1, 2]))
        b, second = rejected(iter([2, 1]))
        self.assertEqual(a, b)
        self.assertEqual(first["by_width"], second["by_width"])
        self.assertEqual(first["by_keep"], [9, 0, 0, 0, 0, 0, 0, 0])
        self.assertNotEqual(first["schedule_sha256"], second["schedule_sha256"])

    def test_phase_counters(self):
        lib = SimpleNamespace()
        self.assertEqual(probe.work_counters(lib, 1), {})
        lib.stbl_timing = counter(0, 0.25, 0, 1, 3, 8, 0, 2, 0)
        lib.stbl_metal_expert_io = counter(1024, 0, 6144, 0, 0, 0)
        before = probe.work_counters(lib, 1)
        lib.stbl_timing = counter(0, 0.5, 0, 1.5, 4, 12, 0, 2, 0)
        lib.stbl_metal_expert_io = counter(1024, 0, 9216, 0, 0, 0)
        self.assertEqual(probe.delta(before, probe.work_counters(lib, 1)),
                         dict(row_wait_s=0.25, select_lookup_s=0.5, expert_wait_s=1, batch_encode_s=4,
                              head_s=0, expert_read_bytes=3072))
        lib.stbl_metal_expert_io = counter(1024, 0, 9216, 1, 0, 0)
        with self.assertRaisesRegex(ValueError, "failed expert reads"):
            probe.work_counters(lib, 1)
        with self.assertRaisesRegex(ValueError, "counter set"):
            probe.delta(before, {})
        lib.stbl_timing = counter(0, 0)
        with self.assertRaisesRegex(ValueError, "incomplete main"):
            probe.work_counters(lib, 1)

    def test_policy_and_window(self):
        for requested, hot, context, code, effective in (
            (None, 0, 65536, 0, 0), (None, 4, 32, 1, 4), ("tiered", 0, 65536, 1, 32768),
            ("resident", 0, 65536, 0, 0), ("auto", 0, 32768, 2, 0),
            ("auto", 0, 65536, 2, 32768), ("auto", 0, 131072, 2, 16384),
            ("auto", 0, 65536, 2, 8192), ("auto", 0, 262144, 2, 24576),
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


def retention_boundary(args):
    """Compare overlapping and disjoint rank storage on a full span and a short final span."""
    probe.require(sys.platform == "linux", "retention boundary needs a simulated VM snapshot")
    words = list(map(int, Path(args.ids).read_text().split()))
    probe.require(words, "empty fixture input")
    lib = probe.bind(Path(args.lib))
    controls = dict(STBL_METAL_LAYER_PREFILL="1",
                    STBL_METAL_PREFILL_RETAIN="1", STBL_METAL_PREFILL_PIPELINE="1",
                    STBL_METAL_PREFILL_BATCH_SWIGLU="0", STBL_METAL_DECODE_SLRU="0",
                    STBL_METAL_PREFETCH_FILL="0", STBL_METAL_ANY_SHAPE="1", STBL_DSPARK="1",
                    STBL_MTP_DRAFTS="7", STBL_METAL_KV_HOT="32768", STBL_METAL_TEST_AVAILABLE_BYTES=str(16 << 30))

    def run(n, mode, capacity, budget, retained):
        error = ct.create_string_buffer(2048)
        os.environ["STBL_METAL_KV_POLICY"] = mode
        os.environ["STBL_METAL_LAYER_PREFILL_BYTES"] = str(budget)
        model = lib.stbl_open(os.fsencode(args.ckpt), 65536, 96, error, len(error))
        probe.require(model, error.value.decode(errors="replace"))
        try:
            tokens = (ct.c_int * n)(*(words[i % len(words)] for i in range(n)))
            logits = (ct.c_float * lib.stbl_vocab(model))()
            result = lib.stbl_prefill(model, tokens, n, logits)
            probe.require(result >= 0 and lib.stbl_pos(model) == n, "invalid prefill result")
            spans = probe.prefill_stats(lib, model)
            probe.validate_prefill(spans, n, 96, budget)
            cache = probe.cache_policy(lib, model, 96, False, None)
            probe.require(spans["span_capacity"] == capacity and cache.get("retention_slots") == retained,
                          f"unexpected retention or span in {mode} at {n} positions")
            size = lib.stbl_state_size(model)
            image = ct.create_string_buffer(size)
            probe.require(size and lib.stbl_state_save(model, image, size) == size, "incomplete state")
            return (result, bytes(logits), bytes(image)), spans["span_bytes"]
        finally:
            lib.stbl_close(model)

    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, STBL_METAL_KV_DIR=tmp, **controls):
        # Exact unpacked limits without history. At capacity 200 the overlapping
        # output rows straddle two reduction submissions, as they do at 776.
        for n, capacity, budget in ((200, 200, 11501609), (520, 512, 29440361), (1024, 512, 29440361)):
            fixed, old = run(n, "tiered", capacity, budget, 0)
            auto, new = run(n, "auto", capacity, budget, 64)
            probe.require(old - new == 64 * 2048 * 2, "expected one block of shared rank storage")
            probe.require(fixed == auto, "automatic retention changed the prediction, logits or saved state")
            print(f"PASS {n} positions, {capacity} per span, 64 retained slots", flush=True)


def fixture(args):
    # Use an identical VM snapshot in both arms. On macOS the engine takes a real snapshot.
    probe.require(sys.platform == "linux", "slot comparison requires the Linux fixture's simulated VM snapshot")
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        def run(name, policy, *flags, context=65536, available=16 << 30, scratch=tmp):
            out = Path(tmp) / (name + ".json")
            env = dict(os.environ, STBL_METAL_TEST_AVAILABLE_BYTES=str(available),
                       STBL_METAL_KV_DIR=str(scratch), STBL_METAL_PREFILL_RETAIN="0", STBL_METAL_DECODE_SLRU="0")
            subprocess.run([sys.executable, "-B", str(Path(probe.__file__).resolve()), "--fixture",
                            "--lib", args.lib, "--ckpt", args.ckpt, "--ids", args.ids, "--out", out,
                            "--kv-policy", policy, "--context", str(context), "--prompt", "13", "--tokens", "4",
                            *flags], env=env, check=True)
            runs.append(json.loads(out.read_bytes()))
            return runs[-1]

        def snapshot(name, policy, *flags, context=65536, extra=0):
            """The available bytes that fit `extra` slots more than the minimum, and that minimum."""
            available = 16 << 30
            # When all experts fit, their exceptions share one list. The second run keeps them with the slots, as
            # every run with this snapshot does, and has those costs.
            for i, slots in enumerate((8, extra)):
                b = run(f"{name}-{i}", policy, *flags, context=context, available=available)["cache_policy"]["budget"]
                available = (b["headroom_bytes"] + b["host_reserve_bytes"] + b["pending_bytes"]
                             + (b["minimum_slots"] + slots) * b["slot_bytes"])
            return available, b["minimum_slots"]

        # Fit exactly the minimum plus one slot before reclaiming KV bytes. In the two-layer fixture a window buys
        # enough slots to pay for its cold reads at this context, and not at 65,536.
        reserve, wide = ("--reserve", "0.5"), 262144
        available, minimum = snapshot("wide", "resident", *reserve, context=wide, extra=1)
        base = run("base", "resident", *reserve, context=wide, available=available)
        auto = run("auto", "auto", *reserve, context=wide, available=available)
        plan = auto["kv_policy"]
        probe.require(plan["resident_slots"] == base["prefill"]["slots"] == minimum + 1 and plan["extra_slots"] > 0,
                      "tiered KV did not free expert slots at the same memory limit")
        probe.require(plan["planned_staging_bytes"] and not auto["kv_end"]["staging_bytes"],
                      "unused staging should count toward the budget without being allocated")
        # Removing the 0.5 GiB reserve and the same number of available bytes must cancel.
        default = run("default", "auto", context=wide, available=available - (1 << 29))
        probe.require(default["kv_policy"] == plan, "default automatic sizing ignored the VM snapshot")
        missing = Path(tmp) / "missing"
        fallback = run("fallback", "auto", *reserve, context=wide, available=available, scratch=missing)
        probe.require(not fallback["tiered"] and fallback["prefill"]["slots"] == plan["resident_slots"],
                      "fallback did not use the resident slot budget")
        available, _ = snapshot("narrow", "resident", *reserve, extra=1)
        few = run("few", "auto", *reserve, available=available)
        probe.require(not few["tiered"] and few["prefill"]["slots"] == minimum + 1,
                      "a window was used for fewer slots than one token routes to")
        saturated = run("saturated", "auto", *reserve)
        probe.require(not saturated["tiered"] and saturated["prefill"]["slots"] == runs[0]["prefill"]["slots"],
                      "a saturated expert cache should keep resident KV")
        fixed = ("--capacity", str(plan["resident_slots"]))
        pinned = run("pinned", "auto", *fixed)
        probe.require(pinned["tiered"] and not pinned["kv_policy"]["extra_slots"], "wrong fixed capacity policy")
        pinned_fallback = run("pinned-fallback", "auto", *fixed, scratch=missing)
        probe.require(not pinned_fallback["tiered"], "fixed capacity did not fall back without scratch space")
        short = run("short", "auto", *fixed, context=32768)
        edge = run("edge", "auto", *reserve, context=32769, available=available)
        probe.require(not edge["tiered"] and not edge["hot"], "ring padding displaced an expert near the threshold")
        tight = snapshot("tight", "resident", *reserve, context=32769)[0] - 1
        rescue = run("rescue", "auto", *reserve, context=32769, available=tight)
        probe.require(rescue["hot"] == 16384 and rescue["kv_policy"]["resident_slots"] == minimum - 1,
                      "smaller window not tried when the resident and 32K layouts both fail")
        # In the two-layer fixture, an additional 8K positions cost less than one expert slot.
        for hot in (24576, 8192):
            limit, _ = snapshot(f"manual-{hot}", "tiered", *reserve, "--hot", str(hot))
            active = run(f"minimum-{hot}", "auto", *reserve, available=limit)
            probe.require(active["prefill"]["slots"] == minimum and active["hot"] == hot,
                          f"wrong allocation at the {hot}-position window boundary")
        cold = run("cold", "tiered", *fixed, "--hot", "4")
        probe.require(not short["tiered"] and not short["kv_end"]["staging_bytes"], "short context was tiered")
        probe.require(cold["kv_end"]["read_groups"] and cold["kv_end"]["write_groups"], "missing cold traffic")
        probe.require(all(r["cache_policy"]["protected_slots_end"] == 0 for r in runs), "unexpected decode protection")
        probe.require(len({r["output_sha256"] for r in runs}) == 1, "output mismatch")
        print(f"PASS equal token IDs with {plan['resident_slots']} resident and {plan['selected_slots']} automatic slots")


if __name__ == "__main__":
    if "--lib" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("lib", "ckpt", "ids"):
            parser.add_argument("--" + key, required=True)
        parser.add_argument("--retention-boundary", action="store_true", help="longer span, logits and state comparison")
        options = parser.parse_args()
        (retention_boundary if options.retention_boundary else fixture)(options)
    else:
        unittest.main()
