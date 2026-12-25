"""Adversarial controls and input checks for hybrid_screen.py, using the stock replay CLI."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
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


def capture(raw, labels, tokens):
    """Rebuild a synthetic v1 trace as an unflagged v2 capture. Return the offset of its records too."""
    at = records(raw)
    data = bytearray(raw[:48])
    struct.pack_into("<II", data, 8, 2, 0)
    for label in labels:
        data += struct.pack("<I", len(label)) + label
    data += bytes(40 * 256 * 4)
    start = len(data)
    for i in range(sum(struct.unpack_from("<2Q", raw, 32))):
        pos = at + i * 648
        data += raw[pos:pos + 8] + struct.pack("<ii", *tokens[i:i + 2]) + raw[pos + 8:pos + 648]
    return data, start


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
        self.assertEqual(report["missing_prompt_lengths"], dict.fromkeys(screen.SOURCES, list(screen.PROMPTS)))
        self.assertTrue(report["partial_matrix"])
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

        # An arm that never ran, or that repeats the layer plan, cannot survive on its miss counts.
        reasons = {(c["pipeline"], c["arm"]): [r for f in c["failures"] for r in f["reasons"] if "decode" not in r]
                   for c in report["candidates"]}
        for pipeline in (False, True):
            self.assertEqual(reasons[pipeline, "hybrid:57"], ["ineligible"])
            self.assertEqual(reasons[pipeline, "short-tail:8"], ["target_missed", "unchanged_span"])
            self.assertEqual(reasons[pipeline, "hybrid:16"], [])
        self.assertFalse(any(c["survives"] for c in report["candidates"] if reasons[c["pipeline"], c["arm"]]))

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
        # Move the run's totals with each call, so that only the call's own lease bounds can object.
        wide = self.root / "wide.trace"
        synth(wide, 137)
        split = [dict(path="layer", positions=128), dict(path="chunked", positions=9)]
        report = json.loads(subprocess.check_output([REPLAY, "--trace", wide, "--schedule", "layer:128,chunked:9",
                                                     "--capacities", "4096", "--pipeline", "on", "--spans", "776"]))
        mixed = report["runs"][0]
        screen.reduce_run(mixed, split, 776, 0, True, 137)
        layer, chunked = (piece["prefill"] for piece in mixed["pieces"])
        self.assertGreater(layer["lookups"], 40 * 64)
        for index, leases, ahead in [(0, 40, 0), (0, layer["lookups"], layer["lookups"] - 40),
                                     (1, chunked["leases"] + 1, 0)]:
            changed = deepcopy(mixed)
            piece = changed["pieces"][index]["prefill"]
            for key, value in (("leases", leases), ("ahead_leases", ahead)):
                changed["prefill"][key] += value - piece[key]
                piece[key] = value
            with self.subTest(index=index, leases=leases), self.assertRaisesRegex(ValueError, "inconsistent leases"):
                screen.reduce_run(changed, split, 776, 0, True, 137)
        for name in ("prefill", "first_decode"):
            changed = deepcopy(mixed)
            for w in [changed[name], changed["pieces"][0]["prefill"]][:1 + (name == "prefill")]:
                w["evictions"] -= 1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "evictions"):
                screen.reduce_run(changed, split, 776, 0, True, 137)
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
        for payload in (b"{", b'{"version":2,"version":2}', b'{"version":NaN}',
                        json.dumps(data).encode() + b" " * (8 << 20)):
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
                (12, "I", 0, "synthetic flag"), (52, "9s", b"c93e56b88", "synthetic workload"),
                (65, "9s", b"recording", "synthetic workload"), (48, "I", 4097, "string"),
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
        data, at = capture(self.path.read_bytes(), [b"revision", b"", b"", b"", b"", b""], range(17 + 256 + 1))
        write(self.path, data)
        with self.assertRaisesRegex(ValueError, "requires RouteTrace v2 and --ckpt"):
            screen.prepare(self.path, "code", None, self.root / "no-tokenizer")
        # Use a stub for the checkpoint tokenizer. No training or suite capture is needed.
        with patch.object(screen, "training", return_value=(list(range(17)), dict(revision="revision"))):
            screen.prepare(self.path, "code", self.root, self.root / "accepted")
            bad = bytearray(data)
            struct.pack_into("<i", bad, at + 8, 1)
            write(self.path, bad)
            with self.assertRaisesRegex(ValueError, "ordered code"):
                screen.prepare(self.path, "code", self.root, self.root / "wrong")
            struct.pack_into("<i", data, at + 17 * 656 + 8, 18)
            write(self.path, data)
            args = Namespace(trace=[f"code={self.path}"], ckpt=self.root, replay=REPLAY, pipeline="off",
                             tails=[8], capacities=[3840], span_limit=776, span_caps=[0])
            with self.assertRaisesRegex(ValueError, "decode token chain"):
                screen.run(args)

    def test_training_admission(self):
        # One token per byte stands in for the checkpoint tokenizer. The prompts and revision are the project's own.
        (self.root / "tokenizer.json").write_bytes(b"{}")
        fake = SimpleNamespace(encode=lambda text, add_special_tokens: SimpleNamespace(ids=list(text.encode())))
        module = SimpleNamespace(__version__="0", Tokenizer=SimpleNamespace(from_file=lambda path: fake))
        root = Path(screen.__file__).resolve().parents[3]
        prompts = json.loads((root / "scripts/prompts_train.json").read_bytes())
        revision = json.loads((root / "stbl/models/qwen4_moe/model.json").read_bytes())["revision"].encode()
        labels = [revision, b"prose", b"tests/metal/decode/decode.cpp, IDs prose.ids", b"0" * 40, b"prefetch=none",
                  b"prose"]
        synth(self.path, 17)
        raw = self.path.read_bytes()

        def prepare(name, labels, key):
            data, _ = capture(raw, labels, [*prompts[key].encode()[:17], *range(257)])
            write(self.path, data)
            return screen.prepare(self.path, name, self.root, Path(tempfile.mkdtemp(dir=self.root)) / "copy")

        with patch.dict(sys.modules, tokenizers=module):
            for name, key in ("prose", "math-1"), ("code", "code-c-1"):
                evidence = prepare(name, labels, key)
                self.assertEqual(evidence["revision"].encode(), revision)
                self.assertEqual(evidence["keys"][0], key)
                self.assertFalse(evidence["trace"]["synthetic"])
                self.assertFalse({"zh-essay-8", "en-story-6", "code-py-2", "code-swift-1"} & set(evidence["keys"]))
            for name, key in ("prose", "code-c-1"), ("code", "math-1"), ("prose", "zh-essay-8"), ("code", "code-py-2"):
                with self.subTest(name=name, key=key), self.assertRaisesRegex(ValueError, f"ordered {name}"):
                    prepare(name, labels, key)
            with self.assertRaisesRegex(ValueError, "model revision"):
                prepare("prose", [b"0" * 40, *labels[1:]], "math-1")
            for i, label in [(1, b"synthetic"), (1, b"Mock"), (2, b"stbl synthetic generator v1; seed 49"),
                             (4, b"backend=simulated"), (5, b"fixture"), (5, b"fake")]:
                changed = [*labels]
                changed[i] = label
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, "synthetic label"):
                    prepare("prose", changed, "math-1")

    def test_coverage_by_source(self):
        # Four lengths spread over two workloads leave gaps in both.
        binary = self.root / "replay"
        binary.write_bytes(b"first")

        def coverage(*inputs, slots=screen.SLOTS, result=lambda *_: dict(scenarios=[])):
            evidence = [dict(source=source, trace=dict(prefill_records=n), consumed_ids_sha256=str(i))
                        for i, (source, n) in enumerate(inputs)]
            args = Namespace(trace=[f"{source}=FILE" for source, _ in inputs], ckpt=None, replay=binary, pipeline="off",
                             tails=[8], capacities=slots, span_limit=776, span_caps=[0])
            with patch.object(screen, "prepare", side_effect=evidence), \
                    patch.object(screen, "screen", side_effect=result):
                report = screen.run(args)
            return report["missing_prompt_lengths"], report["partial_matrix"]

        every = list(screen.PROMPTS)
        self.assertEqual(coverage(("synthetic", 4096), ("prose", 8192), ("synthetic", 16384), ("prose", 32768)),
                         (dict(synthetic=[8192, 32768], prose=[4096, 16384], code=every), True))
        complete = [("prose", n) for n in every]
        self.assertEqual(coverage(*complete), (dict(synthetic=every, prose=[], code=every), False))
        self.assertTrue(coverage(*complete, slots=[4096])[1])

        def rebuild(*_):
            binary.write_bytes(b"second")
            return dict(scenarios=[])

        with self.assertRaisesRegex(ValueError, "changed during screen"):
            coverage(*complete, result=rebuild)


if __name__ == "__main__":
    REPLAY, TRACE_TOOL = map(Path, sys.argv[1:])
    unittest.main(argv=sys.argv[:1])
