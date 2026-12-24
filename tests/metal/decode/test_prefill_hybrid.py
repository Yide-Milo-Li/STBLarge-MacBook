"""Fast negative checks for the hybrid experiment. No checkpoint, GPU or dispatcher needed."""
import argparse
from contextlib import redirect_stderr
from copy import deepcopy
import ctypes as ct
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import prefill_hybrid
from prefill_hybrid import check_lookups, compare, decimal, environment, read_input, schedule, settings, validate

# Only the POSIX worker reads peak RSS. Keep the offline checks usable on Windows.
with patch.dict(sys.modules, {"resource": ModuleType("resource")} if sys.platform == "win32" else {}):
    from prefill_hybrid_worker import Hybrid, activity, selected


CONFIG = dict(context=44, window=2, prefix=3, pending=True, capacity=80, tails=[1, 8, 16],
              budget=64 << 20, span_cap=16, arm="layer", mtp=False, mode="both")
EMPTY = dict(slots=80, parallel_crc=0, spans=0, span_capacity=0, span_bytes=0)


class Planning(unittest.TestCase):
    def test_edges(self):
        for n in (1, 7, 8, 9, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 2051, 2052, 2053):
            tails = [1, 8, 9, 16, 32, 64, 128]
            arms, skipped = schedule(n, tails)
            self.assertEqual(len(arms) + len(skipped), 2 + len(tails) * 3)
            self.assertEqual("layer" in arms, n > 8)
            for t in tails:
                self.assertEqual(f"hybrid:{t}" in arms, n - t > 8)
                self.assertEqual(f"split-layer:{t}" in arms, n - t > 8 and t > 8)
                self.assertEqual(f"short-tail:{t}" in arms, n > 8 and t < n)
            for pieces in arms.values():
                self.assertEqual(sum(p["positions"] for p in pieces), n)
                if len(pieces) == 2:
                    self.assertEqual(pieces[0]["path"], "layer")
                    self.assertIn(pieces[-1]["positions"], tails)

    def test_preflight(self):
        ids = list(range(40))
        validate(ids, 40, CONFIG)
        for text in ("", "1 ", "+1", "-1", "0x10", "1_024"):
            with self.assertRaises(argparse.ArgumentTypeError):
                decimal(text)
        for bad in ([], ids + [-1], ids[:-1] + [40], ids[:-1] + [2**32], [True]):
            with self.assertRaisesRegex(ValueError, "ID stream"):
                validate(bad, 40, CONFIG)
        for key, value in (("context", 43), ("context", 2**31), ("capacity", -1), ("window", 0),
                           ("prefix", 2), ("prefix", 39), ("prefix", 40), ("tails", []), ("tails", [8, 8]),
                           ("tails", [0]), ("tails", [2**32]), ("budget", 0), ("budget", 2**64),
                           ("span_cap", 15), ("span_cap", 2**32), ("arm", "chunked"), ("arm", "short-tail=8")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(ids, 40, dict(CONFIG, **{key: value}))

    def test_windows_refusal(self):
        """The worker needs POSIX. Say so before creating an output directory for a run that cannot start."""
        argv = ["hybrid", "--source", "fixture", "--context", "44"]
        for name in ("ckpt", "lib", "ids", "out"):
            argv += ["--" + name, name]
        with (patch.object(sys, "argv", argv), patch.object(sys, "platform", "win32"),
              patch("prefill_hybrid.capture") as capture, redirect_stderr(StringIO()) as error):
            with self.assertRaises(SystemExit):
                prefill_hybrid.main()
        capture.assert_not_called()
        self.assertIn("WSL", error.getvalue())

    def test_input_source(self):
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            (ckpt / "ids.txt").write_bytes(b"1 2 3")
            path = ckpt / "in"
            path.write_bytes(b"1 2 3 1 2")
            self.assertEqual(read_input(ckpt, path, "fixture")[0], [1, 2, 3, 1, 2])
            for bad in (b"", b"1 2 3 1 1", b"1 2 3 -1", b"1 2 3 +1"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    read_input(ckpt, path, "fixture")

    def test_environment(self):
        config = dict(CONFIG, arm="batch-swiglu+pipeline+fused-reduce+direct-span+coalesce-reduce")
        a, b = settings(config, True, "layer"), settings(config, True)
        self.assertEqual({k for k in a if a[k] != b[k]}, {"STBL_METAL_LAYER_PREFILL"})
        bad = dict(STBL_DUMP="never", STBL_DUMP_ROUTES="never", STBL_METAL_PREFILL_TRACE_FILE="never",
                   STBL_METAL_PREFILL_SHORT_TAIL="bad", STBL_METAL_F11_COLUMNS="1", MOCK_OVERRIDE="1")
        with patch.dict(os.environ, bad):
            clean = environment(dict(case=CONFIG, arm="P"), None, True, None)
            self.assertFalse(set(clean) & bad.keys())
            original = dict(os.environ)
            with self.assertRaises(RuntimeError), selected(a):
                self.assertTrue(all(os.environ[k] == v for k, v in a.items()))
                raise RuntimeError("failed second call")
            self.assertEqual(os.environ, original)


class Calls(unittest.TestCase):
    def setUp(self):
        self.probe = probe = Hybrid.__new__(Hybrid)
        probe.lib, probe.model = Mock(), None
        probe.case, probe.vocab, probe.free, probe.opened = CONFIG, 40, 80, EMPTY
        probe.ids = (ct.c_int * 40)(*range(40))
        probe.logits = (ct.c_float * 40)()
        probe.lib.stbl_pos.side_effect = lambda _: self.pos
        probe.lib.stbl_rollback.return_value = -1
        probe.lib.stbl_error.return_value = b"cannot drop committed positions"
        self.pos, self.stats = 3, EMPTY

        def feed(_, ptr, n, logits):
            tokens = ct.cast(ptr, ct.POINTER(ct.c_int))[:n]
            self.assertEqual(tokens, list(range(self.pos, self.pos + n)))
            self.pos += n
            return 2

        probe.lib.stbl_prefill.side_effect = feed
        spans = patch("capacity_probe.prefill_stats", side_effect=lambda *_: self.stats)
        spans.start()
        self.addCleanup(spans.stop)

    def test_nonzero_offset_and_one_token_suffix(self):
        self.stats = dict(EMPTY, spans=3, span_capacity=16, span_bytes=1024)
        first, _, _ = self.probe.call(3, dict(path="layer", positions=36), False)
        self.assertEqual(first["spans"], [16, 16, 4])
        self.stats = EMPTY
        second, _, _ = self.probe.call(first["pos"], dict(path="chunked", positions=1), False)
        self.assertEqual((second["offset"], second["pos"], second["spans"]), (39, 40, [1]))

    def test_silent_fallback_stale_counters_and_wrong_cap(self):
        for path, stats in (("layer", EMPTY), ("chunked", dict(EMPTY, spans=1, span_capacity=37, span_bytes=1)),
                            ("layer", dict(EMPTY, spans=2, span_capacity=32, span_bytes=1)),
                            ("layer", dict(EMPTY, spans=3, span_capacity=16, span_bytes=1, parallel_crc=1))):
            self.pos, self.stats = 3, stats
            with self.assertRaises(ValueError):
                self.probe.call(3, dict(path=path, positions=37), False)

    def test_failed_suffix_stops_without_replay(self):
        self.probe.setup = Mock(return_value=[])
        self.probe.lib.stbl_prefill.side_effect = [1, -1]
        self.probe.lib.stbl_pos.side_effect = [3, 24, 24, 24]
        self.stats = dict(EMPTY, spans=2, span_capacity=16, span_bytes=1)
        self.probe.lib.stbl_error.side_effect = [b"cannot drop committed positions", b"suffix failed"]
        with self.assertRaisesRegex(ValueError, "suffix failed"):
            self.probe.feed(schedule(37, [16])[0]["hybrid:16"])
        self.assertEqual(self.probe.lib.stbl_prefill.call_count, 2)

    def test_counter_refusals(self):
        zero = dict(main=[0, 0], draft=[0, 0], seconds=[0.0] * 9)
        times = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        for main, draft in (([1, 2], [0, 0]), ([0, 0], [0, 0]), ([3, -1], [0, 0]), ([1, 2], [1, 0]), ([2, 0], [0, 0])):
            after = dict(main=main, draft=draft, seconds=times)
            row = dict(before=zero, after=after, delta=after, seconds=1.0)
            with self.subTest(main=main, draft=draft):
                if main == [1, 2] and not any(draft):
                    self.assertEqual(activity(row, None), after)
                    self.assertEqual((row["lookups"], row["draft_lookups"]), (3, 0))
                else:
                    with self.assertRaises(ValueError):
                        activity(row, None)

    def test_observed_counters(self):
        """Extra lookups between two calls and a stopped clock must not reach the report."""
        probe, lib = self.probe, self.probe.lib
        ordinary = lib.stbl_prefill.side_effect
        for fault in (None, "opened", "between calls", "before decode", "clock"):
            self.pos, self.main, self.clock = 0, [0, int(fault == "opened")], 0.0
            probe.case = dict(CONFIG, prefix=0, pending=False, context=45)

            def work():
                self.main = [self.main[0] + 8, self.main[1] + 8]
                self.clock += fault != "clock"

            def prefill(*args):
                layer = os.environ["STBL_METAL_LAYER_PREFILL"] == "1"
                self.stats = dict(EMPTY, spans=2, span_capacity=16, span_bytes=1) if layer else EMPTY
                work()
                return ordinary(*args)

            def step(*_):
                self.pos += 1
                work()
                return 2

            def stats(_, hits, misses):
                hits._obj.value, misses._obj.value = self.main

            def draft_stats(_, hits, misses):
                hits._obj.value = misses._obj.value = 0

            def timing(_, times, n):
                times[3] = times[5] = self.clock
                return n

            def position(_):
                # The worker reads the position before each call, outside the measured snapshots.
                if (fault, self.pos) in (("between calls", 24), ("before decode", 40)):
                    self.main[1] += 7
                return self.pos

            lib.stbl_prefill.side_effect, lib.stbl_step.side_effect = prefill, step
            lib.stbl_stats.side_effect, lib.stbl_draft_stats.side_effect = stats, draft_stats
            lib.stbl_timing.side_effect, lib.stbl_pos.side_effect = timing, position
            lib.stbl_draft.return_value = -1
            lib.stbl_error.return_value = b"no draft head"
            probe.proposals, probe.conf = (ct.c_int * 7)(), (ct.c_float * 7)()
            with self.subTest(fault=fault), patch.dict(os.environ):
                if fault:
                    with self.assertRaisesRegex(ValueError, "count|timing"):
                        probe.observe(schedule(40, [16])[0]["hybrid:16"])
                else:
                    row = probe.observe(schedule(40, [16])[0]["hybrid:16"])
                    self.assertEqual([c["lookups"] for c in row["calls"]], [16, 16])

    def test_bitwise_parity(self):
        probe = self.probe
        arms = dict(chunked=[], layer=[])
        probe.restore = Mock()
        for damage in ("token", "logit", "draft", "confidence", "continuation", "state", "reload"):
            def feed(pieces):
                self.iteration += 1
                # +0 and -0 compare equal as floats. Only a byte comparison notices the change.
                probe.logits[39] = -0.0 if self.iteration == 4 and damage == "logit" else 0.0
                token = int(self.iteration == 4 and damage == "token")
                return [], [dict(token=token, stats=EMPTY)], 0

            def advance(token):
                def corrupt(key):
                    return bytes([int(self.iteration == 4 and damage == key)])
                return list(corrupt("draft")), corrupt("confidence"), [(1, corrupt("continuation"))], corrupt("state")

            self.iteration, self.pos = 0, 40
            probe.feed, probe.advance = feed, advance
            probe.save = Mock(side_effect=lambda: ct.create_string_buffer(bytes([int(
                self.iteration == 4 and damage == "reload")])))
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                probe.same_open(arms)


class Comparisons(unittest.TestCase):
    model = dict(layers=4, experts=32, top_k=4)

    def test_lookup_bounds(self):
        # A one-position tail has no room to reuse or add experts within each layer.
        for n in (32, 144):
            check_lookups(dict(path="layer", offset=0, spans=[16, 1], lookups=n, delta=dict(main=[n - 16, 16])),
                          self.model)
        with self.assertRaisesRegex(ValueError, "lookup"):
            check_lookups(dict(path="layer", offset=0, spans=[16, 1], lookups=145, delta=dict(main=[0, 145])),
                          self.model)
        with self.assertRaisesRegex(ValueError, "cold"):
            check_lookups(dict(path="verify", offset=0, positions=5, lookups=16, delta=dict(main=[1, 15])),
                          self.model)

    def test_cache_and_split(self):
        config = dict(CONFIG, tails=[16])
        window = dict(tokens=[1, 2], next=3, pos=42, lookups=32, draft_lookups=0)
        history = dict(path="verify", offset=0, positions=5, kept=3, pos=3, lookups=66, draft_lookups=0,
                       delta=dict(main=[0, 66]))
        base = dict(mtp=False, opened=EMPTY, ready=0, free=80, backend="simulated", input="ids",
                    setup=[history], first=window, steady=dict(window, pos=44))
        rows = {}
        for i, (arm, pieces) in enumerate(schedule(37, [16])[0].items(), 1):
            offset, calls = 3, []
            for p in pieces:
                env = settings(config, False, p["path"], p.get("target", 0))
                width = config["span_cap"] if p["path"] == "layer" else 8
                lengths = [min(width, p["positions"] - j) for j in range(0, p["positions"], width)]
                calls.append(dict(**p, token=1, logits="same", offset=offset, pos=offset + p["positions"],
                                  settings=env, stats=EMPTY, spans=lengths, lookups=90, draft_lookups=0,
                                  delta=dict(main=[10, 80])))
                offset += p["positions"]
            rows[arm] = dict(base, arm=arm, calls=calls, prefill_seconds=i)
        pair, = compare(rows, None, config, self.model)
        self.assertEqual((pair["split_overhead_seconds"], pair["hybrid_minus_split_seconds"]), (2, 1))
        first, end = rows["hybrid:16"]["calls"]
        # The two chunked tiles each need 4..32 experts in each of four layers.
        for n in (1, 31, 257):
            bad = deepcopy(rows)
            bad["hybrid:16"]["calls"][-1].update(lookups=n, delta=dict(main=[0, n]))
            with self.subTest(lookups=n), self.assertRaisesRegex(ValueError, "lookup"):
                compare(bad, None, config, self.model)
        bad = deepcopy(rows)
        for row in bad.values():
            row["first"]["lookups"] = 31
        with self.assertRaisesRegex(ValueError, "single-step lookups"):
            compare(bad, None, config, self.model)
        with self.assertRaises(ValueError):
            compare({k: v for k, v in rows.items() if k != "hybrid:16"}, None, config, self.model)
        for key, value in (("ready", 1), ("free", 79), ("input", "other"), ("mtp", True),
                           ("calls", [dict(first, positions=22), end]), ("calls", [first, dict(end, logits="other")]),
                           ("calls", [first, dict(end, settings=first["settings"])]),
                           ("calls", [first, dict(end, offset=23)]),
                           ("first", dict(window, next=4)), ("steady", dict(window, pos=44, tokens=[2, 1])),
                           # Fewer counted lookups can look like fewer misses.
                           ("first", dict(window, lookups=29)), ("steady", dict(window, pos=44, draft_lookups=1)),
                           ("calls", [dict(first, lookups=89, delta=dict(main=[9, 80])), end]),
                           ("setup", []), ("setup", [dict(history, lookups=65)])):
            damaged = deepcopy(rows)
            damaged["hybrid:16"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(damaged, None, config, self.model)


if __name__ == "__main__":
    unittest.main()
