"""Adversarial controls and input checks for hybrid_screen.py, using the stock replay CLI."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import hybrid_screen as screen


def synth(path, n, d=256, *args):
    subprocess.run([TRACE_TOOL, "synth", "--out", path, "--shape", "40,256,8", "--prefill", str(n),
                    "--decode", str(d), "--seed", "49", *args], check=True, stdout=subprocess.DEVNULL)


def records(data):
    at = 48
    for _ in range(5):
        at += 4 + struct.unpack_from("<I", data, at)[0]
    return at + 40 * 256 * 4


def write(path, data):
    path.write_bytes(data + struct.pack("<I", screen.crc32c(0, data)))


def invoke(trace, out, *args, error=None):
    result = subprocess.run([sys.executable, "-B", screen.__file__, "--replay", REPLAY,
                             "--trace", f"synthetic={trace}", "--json", out, *args],
                            text=True, capture_output=True)
    if error is not None:
        if not result.returncode or error not in result.stderr or "Traceback" in result.stderr:
            raise AssertionError((args, result))
        return
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(out.read_bytes())


class HybridScreen(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.path = self.root / "routes.trace"
        self.out = self.root / "out.json"

    def test_splits(self):
        synth(self.path, 65, 257)
        args = ("--capacities", "3840", "--tails", "8,9,16,57,65", "--span-caps", "31")
        report = invoke(self.path, self.out, *args)
        repeat = self.root / "repeat.json"
        invoke(self.path, repeat, *args)
        self.assertEqual(self.out.read_bytes(), repeat.read_bytes())
        self.assertNotIn(str(self.root), self.out.read_text())
        self.assertFalse(report["default_qualified"])
        self.assertIsNone(report["recommendation"])
        self.assertEqual(report["missing_prompt_lengths"], list(screen.PROMPTS))
        trace, = report["traces"]
        self.assertEqual(trace["unused_decode_records"], 1)
        self.assertEqual(set(trace["skipped"]), {"split-layer:8", "hybrid:57", "split-layer:57",
                                                "short-tail:65", "hybrid:65", "split-layer:65"})
        self.assertEqual([s["pipeline"] for s in trace["scenarios"]], [False, True])
        for scenario in trace["scenarios"]:
            arms = scenario["arms"]
            self.assertEqual(arms["hybrid:9"]["chunked_split_control"], "aligned")
            self.assertNotIn("vs_split_layer", arms["hybrid:8"])
            self.assertEqual(arms["layer"]["pieces"][0]["span_capacity"], 24)
            self.assertEqual(arms["layer"]["pieces"][0]["last_span"], 17)
            self.assertEqual(arms["hybrid:16"]["pieces"][0], arms["split-layer:16"]["pieces"][0])
            self.assertEqual(arms["hybrid:16"]["pieces"][0]["pipeline"], scenario["pipeline"])
            self.assertFalse(arms["hybrid:16"]["pieces"][1]["pipeline"])
            self.assertFalse(arms["short-tail:8"]["target_met"])
            self.assertFalse(arms["short-tail:8"]["plan_changed"])
            self.assertEqual(arms["hybrid:8"]["chunked_split_control"], "split-chunked:8")
            for name, row in arms.items():
                for w in screen.WINDOWS:
                    self.assertEqual(row[w]["read_bytes"], row[w]["misses"] * 4374528)
                    if name != "chunked":
                        for metric in screen.METRICS:
                            self.assertEqual(row["vs_chunked"][w][metric], row[w][metric] - arms["chunked"][w][metric])
            for w in screen.WINDOWS:
                for key, control in (("vs_split_chunked", "split-chunked:16"), ("vs_layer", "layer"),
                                     ("vs_split_layer", "split-layer:16")):
                    diff = arms["hybrid:16"][w]["misses"] - arms[control][w]["misses"]
                    self.assertEqual(arms["hybrid:16"][key][w]["misses"], diff)

    def test_caps_and_duplicate_routes(self):
        synth(self.path, 33)
        args = ("--capacities", "4096", "--tails", "8", "--span-limit", "4294967295", "--pipeline", "off")
        report = invoke(self.path, self.out, *args, "--span-caps", "0,31,4294967295")
        full, limited, maximum = report["traces"][0]["scenarios"]
        self.assertEqual(full["arms"], maximum["arms"])
        self.assertEqual(full["arms"]["layer"]["pieces"][0]["span_capacity"], 33)
        self.assertEqual(limited["arms"]["layer"]["pieces"][0]["span_capacity"], 24)
        short = limited["arms"]["short-tail:8"]
        self.assertTrue(short["target_met"] and short["plan_changed"])
        self.assertEqual(short["pieces"][0]["last_span"], 1)
        self.assertEqual(short["pieces"][0]["span_capacity"], 16)
        # Appending an unused step changes the file and full ID CRC, but adds no independent evidence.
        raw = bytearray(self.path.read_bytes()[:-4])
        struct.pack_into("<Q", raw, 40, 257)
        raw += struct.pack("<II", 33 + 256, 1) + raw[-640:]
        extra = self.root / "extra.trace"
        write(extra, raw)
        out = self.root / "duplicate.json"
        invoke(self.path, out, *args, "--trace", f"synthetic={extra}", error="duplicate consumed routes")
        self.assertFalse(out.exists())

    def test_steady_only(self):
        # A hot first window never displaces the rest of the cache. Its different
        # membership at this cut is visible only when normal decoding resumes.
        synth(self.path, 4096)
        raw = bytearray(self.path.read_bytes()[:-4])
        start = records(raw) + 4096 * 648
        for i in range(128):
            at = start + i * 648
            raw[at + 8:at + 648] = raw[start - 640:start]
        write(self.path, raw)
        report = invoke(self.path, self.out, "--tails", "8", "--pipeline", "off")
        self.assertFalse(any(c["survives"] for c in report["candidates"]))
        self.assertIsNone(report["recommendation"])
        self.assertEqual(report["capacities"], [3840, 4096, 4608])
        for row in report["traces"][0]["scenarios"]:
            arms = row["arms"]
            self.assertEqual(arms["chunked"]["first_decode"]["misses"], 0)
            self.assertEqual(arms["hybrid:8"]["first_decode"]["misses"], 0)
            self.assertEqual(arms["hybrid:8"]["regressions"], ["steady_decode"])
            self.assertLess(arms["hybrid:8"]["prefill"]["misses"], arms["chunked"]["prefill"]["misses"])
        self.assertEqual(report["candidates"][0]["failures"],
                         [dict(trace=0, capacity=c, reasons=["steady_decode"]) for c in screen.SLOTS])

    def test_no_pooling(self):
        def costs(first, steady):
            return {w: dict(misses=m, read_bytes=m * 4374528, lookups=40960)
                    for w, m in zip(screen.WINDOWS, [0, first, steady])}

        def scenario(first, steady, slots):
            # A hybrid can beat both split controls while losing to forced full chunked.
            arms = {"chunked": costs(100, 100), "layer": costs(200, 200),
                    "split-chunked:9": costs(200, 200), "hybrid:9": costs(first, steady)}
            screen.compare(arms)
            return dict(arms=arms, capacity=slots, span_cap=0, pipeline=False)

        traces = [dict(scenarios=[scenario(0, 0, 3840), scenario(0, 0, 4096)])]
        self.assertTrue(screen.verdict(traces, [9])[0]["survives"])
        traces.append(dict(scenarios=[scenario(101, 0, 3840), scenario(0, 101, 4096)]))
        self.assertEqual(screen.verdict(traces, [9])[0]["failures"], [
            dict(trace=1, capacity=3840, reasons=["first_decode"]),
            dict(trace=1, capacity=4096, reasons=["steady_decode"])])

    def test_replay_identity(self):
        synth(self.path, 33)
        header = screen.prepare(self.path, "synthetic", None, self.root / "copy")["trace"]
        data = json.loads(subprocess.check_output([REPLAY, "--trace", self.path, "--schedule", "layer:33",
                                                   "--capacities", "4096", "--pipeline", "on", "--spans", "776"]))
        args = Namespace(capacities=[4096], span_limit=776, replay=REPLAY)
        calls = [dict(path="layer", positions=33)]

        def replay(payload):
            def substitute(cmd, stdout, **kwargs):
                stdout.write(payload)
                return subprocess.CompletedProcess(cmd, 0)
            with patch.object(screen.subprocess, "run", substitute):
                return screen.replay(args, self.path, header, calls, 0, [True])

        actual = replay(json.dumps(data).encode())[4096, True]
        self.assertEqual(actual["first_decode"]["misses"], data["runs"][0]["first_decode"]["misses"])
        # JSON true compares equal to a one-position final span in Python.
        one = deepcopy(data["runs"][0])
        one["pieces"][0].update(span_capacity=16, span_lengths=[16, 16, True])
        with self.assertRaisesRegex(ValueError, "noninteger span"):
            screen.reduce_run(one, calls, 16, 0, True, 33)
        for path, value in [
                (["version"], 3), (["trace", "ids_crc32c"], 0), (["trace", "prefill_records"], 34),
                (["assumptions", "mtp"], True), (["pinned_routes"], 1), (["slot_bytes"], 1),
                (["runs", 0, "capacity"], 3840), (["runs", 0, "pipeline_requested"], 1),
                (["runs", 0, "retention"], "boundary_recency"), (["runs", 0, "tail_positions"], 8),
                (["runs", 1, "production_retention"], True), (["runs", 0, "short_tail"], 8),
                (["runs", 0, "pieces", 0, "span_capacity"], 32),
                (["runs", 0, "pieces", 0, "pipeline"], False), (["runs", 0, "pieces", 0, "mode"], "chunked"),
                (["runs", 0, "pieces", 0, "span_lengths"], [32, 1]), (["runs", 0, "prefill", "misses"], -1),
                (["runs", 0, "first_decode", "start"], 161), (["runs", 0, "steady_decode", "tokens"], 127),
                (["runs", 0, "steady_decode", "read_bytes"], 2**64), (["runs", 0, "steady_decode", "misses"], False),
                (["runs"], data["runs"][:-1]), (["runs"], data["runs"] * 2)]:
            changed = deepcopy(data)
            obj = changed
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay(json.dumps(changed).encode())
        for payload in (b"{", b'{"version":2,"version":2}', b'{"version":NaN}', b" " * ((8 << 20) + 1)):
            with self.assertRaises(ValueError):
                replay(payload)

    def test_bad_files_and_cli(self):
        synth(self.path, 33)
        raw = self.path.read_bytes()
        for args in [("--tails", "8,8"), ("--tails", "8,,9"), ("--tails", "0"), ("--tails", "25,33"),
                     ("--tails", "+1"), ("--tails", " -1"), ("--tails", "4294967296"), ("--span-limit", "0"),
                     ("--span-caps", "15"), ("--span-caps", "4294967296"), ("--capacities", "4096,4096"),
                     ("--capacities", "5120"), ("--trace", "unknown=FILE"), ("--tails", "8", "--tails", "16")]:
            with self.subTest(args=args):
                invoke(self.path, self.out, *args, error="")
                self.assertFalse(self.out.exists())
        invoke(self.path, self.path, error="new --json")
        self.assertEqual(self.path.read_bytes(), raw)
        bad = self.root / "bad.trace"
        invoke(bad, self.out, error="regular file")
        for position, fmt, value, error in [
                (28, "I", 1, "complete prompt"), (32, "Q", 2**64 - 1, "complete prompt"),
                (40, "Q", 255, "256"), (40, "Q", 2**64 - 1, "256"), (20, "I", 64, "shape"),
                (12, "I", 0, "synthetic flag"), (48, "I", 4097, "string"),
                (records(raw) + 8, "H", 256, "not below"), (records(raw) + 4, "I", 1, "kind")]:
            data = bytearray(raw[:-4])
            struct.pack_into("<" + fmt, data, position, value)
            write(bad, data)
            invoke(bad, self.out, error=error)
            self.assertFalse(self.out.exists())
        bad.write_bytes(raw[:-1])
        invoke(bad, self.out, error="size")
        bad.write_bytes(raw[:-4] + bytes(4))
        invoke(bad, self.out, error="CRC32C")

    def test_compact_scores(self):
        synth(self.path, 17, 256, "--lookahead", "0.6")
        raw = self.path.read_bytes()
        trace = screen.prepare(self.path, "synthetic", None, self.root / "compact")["trace"]
        self.assertTrue(trace["lookahead1"])

        def replay(path):
            return json.loads(subprocess.check_output([REPLAY, "--trace", path, "--schedule", "layer:9,chunked:8",
                                                       "--capacities", "3840", "--pipeline", "off", "--spans", "776"]))

        before, after = replay(self.path), replay(self.root / "compact")
        self.assertEqual(before["runs"], after["runs"])
        self.assertEqual(before["trace"], trace)
        self.assertFalse(after["trace"]["lookahead1"])
        data = bytearray(raw[:-4])
        struct.pack_into("<f", data, records(raw) + 648 + 39 * 256 * 4, 1.0)
        write(self.path, data)
        with self.assertRaisesRegex(ValueError, "lookahead"):
            screen.prepare(self.path, "synthetic", None, self.root / "bad-score")
        self.path.write_bytes(raw[:-4] + bytes(4))
        with self.assertRaisesRegex(ValueError, "CRC32C"):
            screen.prepare(self.path, "synthetic", None, self.root / "bad-crc")

    def test_training_requires_tokens(self):
        synth(self.path, 17)
        raw = self.path.read_bytes()
        at = records(raw)
        data = bytearray(raw[:at - 40 * 256 * 4] + bytes(4 + 40 * 256 * 4))
        struct.pack_into("<II", data, 8, 2, 0)
        for i in range(17 + 256):
            pos = at + i * 648
            data += raw[pos:pos + 8] + struct.pack("<ii", i, i + 1) + raw[pos + 8:pos + 648]
        write(self.path, data)
        with self.assertRaisesRegex(ValueError, "requires RouteTrace v2 and --ckpt"):
            screen.prepare(self.path, "code", None, self.root / "no-tokenizer")
        # Use a stub for the checkpoint tokenizer. No training or suite capture is needed.
        with patch.object(screen, "training", return_value=(list(range(17)), dict(revision="synthetic"))):
            screen.prepare(self.path, "code", self.root, self.root / "accepted")
            bad = bytearray(data)
            struct.pack_into("<i", bad, at + 4 + 8, 1)
            write(self.path, bad)
            with self.assertRaisesRegex(ValueError, "ordered code"):
                screen.prepare(self.path, "code", self.root, self.root / "wrong")
            struct.pack_into("<i", data, at + 4 + 17 * 656 + 8, 18)
            write(self.path, data)
            args = Namespace(trace=[f"code={self.path}"], ckpt=self.root, replay=REPLAY, pipeline="off",
                             tails=[8], capacities=[3840], span_limit=776, span_caps=[0])
            with self.assertRaisesRegex(ValueError, "decode token chain"):
                screen.run(args)


if __name__ == "__main__":
    REPLAY, TRACE_TOOL = map(Path, sys.argv[1:])
    unittest.main(argv=sys.argv[:1])
