"""Small offline cases and optional corruption checks on a real CPU fixture capture."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import check_mtp_cache as check


MK = Path(__file__).with_name("mtp_cache.mk").resolve()
SET = [0, 1, 2, 3]
# Uses per expert are 9 for 3 and 5, else 3. With SET resident, first-use order
# differs from UNION in both halves, and every key of that sort decides a place.
SPAN = [[8, 5, 3, 1]] * 3 + [[7, 5, 3, 0]] * 3 + [[6, 5, 3, 2]] * 3
UNION = [3, 0, 1, 2, 5, 6, 7, 8]


def packed(peak=1.0):
    return struct.pack("<128f", *(peak if i == 10 else 0.0 for i in range(128))).hex()


def example(layer=False):
    """Constant rank sets, no eviction. Optionally follow the prompt with a nine-position layer call."""
    ids = [1] + [2] * 9 * layer
    raw = "".join(f"{i}\n" for i in ids)
    plan = dict(schema=check.SCHEMA, settings=check.SETTINGS, history=check.HISTORY, model=check.MODEL,
                build=dict.fromkeys(("library", "config", "f11", "f11res"), "a" * 64),
                schedule="chunked:1" + ",layer:9" * layer, fixture=raw, ids_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                first=3, steady=2, context=len(ids) + 5, capacity=68)
    stats = dict(spans=0, span_capacity=0, span_bytes=0, slots=68, parallel_crc=0)
    records, rows, history, mru, slot = [], [], [], [], {}
    counts = [[0, 0], [0, 0]]
    seq = 0

    def emit(*data):
        nonlocal seq
        seq += 1
        rows.append([seq, *deepcopy(data)])

    def record(op, phase, index, **fields):
        after = dict(pos=len(history), main=counts[0], draft=counts[1], prefetch=[0] * 4,
                     ready_mru=mru, free=68 - len(mru))
        records.append(deepcopy(dict(op=op, phase=phase, index=index, events=rows, after=after, **fields)))
        rows.clear()

    def lease(layer, routes, order=SET):
        group = int(layer == 4)
        for row in routes:
            emit("route", row)
        if not mru:
            emit("cache", 68, 4, 1, 32, 32, 2, 4, 0, 8, 1, 0)
        keys = [(layer << 32) + j for j in order]
        hits = [int(k in mru) for k in keys]
        for hit in hits:
            counts[group][1 - hit] += 1
        mru[:] = keys[::-1] + [k for k in mru if k not in keys]
        at = [slot.setdefault(k, len(slot)) for k in keys]
        emit("acquire", [[group, layer % 4, j, i, 1, hit, 0] for j, i, hit in zip(order, at, hits)], [])
        emit("ready", len(keys), sorted([i, 1, layer * 32 + j, 1] for j, i in zip(order, at)), mru)
        emit("release", 0, [], mru)

    def main(inputs, choices):
        if len(inputs) == 1:
            emit("step", len(history), inputs[0])
        else:
            emit("forward", len(history), inputs)
        for layer in range(4):
            lease(layer, [SET] * len(inputs))
        history.extend(inputs)
        emit("next", len(history), choices, [SET * 4 for _ in inputs])

    record("open", "open", 0, stats=stats)
    main([1], [10])
    record("prefill", "prefill", 0, inputs=[1], token=10, logits=packed(), settings=check.settings("chunked"), stats=stats)
    pending = 1
    if layer:
        emit("flush", pending, history)
        for i in range(4):
            lease(i, SPAN, UNION)
        for n in (8, 1):
            history.extend([2] * n)
            emit("flush", n, history)
        pending = 0
        # The engine reported this size for nine positions in a real capture.
        record("prefill", "prefill", 1, inputs=[2] * 9, token=10, logits=packed(), settings=check.settings("layer"),
               stats=dict(stats, spans=1, span_capacity=9, span_bytes=516256))
    for phase, index, block, choices, keep in [
        ("first", 0, [10, 11, 12], [11, 30, 31], 2),
        ("first", 1, [30], [40], 1),
        ("steady", 0, [40, 11], [11, 50], 2),
    ]:
        proposals = list(range(11, 18))
        if pending:
            emit("flush", pending, history)
        emit("draft", history, block[0], 0)
        for _ in range(7):
            lease(4, [SET])
        emit("proposals", proposals)
        record("draft", phase, index, anchor=block[0], proposals=proposals)
        main(block, choices)
        record("verify", phase, index, inputs=block, choices=choices)
        if keep < len(block):
            history.pop()
            emit("rollback", keep, history)
        record("rollback", phase, index, keep=keep)
        pending = keep
    emit("flush", pending, history)
    record("save", "save", 0)
    return deepcopy(dict(plan=plan, records=records))


def changed(trace, path, value):
    dest = trace["records"]
    for part in path[:-1]:
        dest = dest[part]
    dest[path[-1]] = value
    return trace


class Offline(unittest.TestCase):
    def test_mixed_rounds_and_windows(self):
        result = check.replay(example())["windows"]
        self.assertEqual(result["prefill"]["main"], [0, 16])
        self.assertEqual(result["first"]["rounds"], [dict(verified=3, retained=2), dict(verified=1, retained=1)])
        self.assertEqual(result["first"]["draft"], [52, 4])
        self.assertEqual(result["first"]["main"], [32, 0])
        self.assertEqual(result["steady"]["start"], 4)
        self.assertEqual(result["steady"]["draft"], [28, 0])
        self.assertEqual(result["steady"]["rounds"], [dict(verified=2, retained=2)])

    def test_layer_call(self):
        result = check.replay(example(layer=True))["windows"]
        self.assertEqual(result["prefill"]["main"], [16, 32])
        self.assertEqual([k for k in result["prefill"]["resident_lru"] if k < 32], UNION)
        for path, value in [
            ((2, "events", 0, 2), 2), ((2, "events", 10, 2, 0, 2), 0), ((2, "events", 10, 2, 1, 5), 0),
            ((2, "events", -2, 2), 9), ((2, "events", -1, 3, -1), 1), ((2, "stats", "spans"), 0),
            ((2, "stats", "span_bytes"), 516240), ((2, "logits"), packed(float("inf"))), ((2, "token"), 9),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                check.replay(changed(example(layer=True), path, value))

    def test_pinned_hit_and_rejected_suffix(self):
        # A miss comes first, then the oldest resident. Both the later hit
        # and the earlier miss must survive admission of the rejected row.
        c = check.Lru(5)
        c.resident = {0: (0, 1), 128: (1, 2), 5: (2, 1), 6: (3, 1), 7: (4, 1)}
        slots, pins, victims = c.acquire(0, [[1, 0], [2, 0]], False, 1)
        self.assertEqual(victims, [128, 5])
        self.assertEqual(slots[0], [0, 0, 1, 1, 3, 0, 0])
        self.assertEqual(pins, [[0, 1, 0, 1], [1, 3, 1, 1], [2, 2, 2, 1]])
        self.assertEqual(list(c.resident), [6, 7, 1, 0, 2])
        self.assertEqual(c.rejected_only, [0, 1])
        self.assertEqual(c.acquire(4, [[0, 1]], False, 1)[2], [6, 7])

    def test_unknown_history_and_settings(self):
        p = example()["plan"]
        for change in (dict(history=dict(p["history"], resets=1)), dict(history=dict(p["history"], prefix=1)),
                       dict(history=dict(p["history"], draft="auto")), dict(history=dict(p["history"], preload=1)),
                       dict(capacity=67), dict(capacity=160), dict(settings=dict(p["settings"], STBL_METAL_PREFETCH_FILL="1")),
                       dict(context=7), dict(first=True), dict(steady=0), dict(schedule="layer:1"),
                       dict(schedule="chunked:+1"), dict(schedule="chunked:2"), dict(ids_sha256="a" * 64),
                       dict(model=dict(p["model"], num_experts=64)), dict(routes="main-only")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.validate_plan(dict(p, **change))

    def test_boundaries(self):
        # Leave final totals intact and bypass the file digest deliberately.
        for path, value in [
            ((0, "after", "free"), 67), ((1, "after", "prefetch", 1), 1), ((1, "stats", "parallel_crc"), 1),
            ((1, "logits"), "00" * 512), ((1, "logits"), packed(float("inf"))), ((1, "events", -1, 3, 0), 9),
            ((2, "proposals", 6), 0), ((3, "inputs", 2), 13), ((3, "choices", 1), 12),
            ((3, "events", -1, 2), 5), ((3, "after", "main", 0), 17), ((4, "keep"), 1), ((4, "after", "pos"), 4),
            ((4, "after", "ready_mru", 0), 1), ((5, "anchor"), 31), ((5, "events", 0, 2), 3),
            ((6, "index"), 2), ((8, "phase"), "first"), ((8, "after", "draft", 0), 0),
            ((-1, "events"), []), ((-1, "events", 0, 3, -1), 31),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                check.replay(changed(example(), path, value))

    def test_extra_or_incomplete(self):
        for mutate in (lambda r: r.append(None), lambda r: r.pop(), lambda r: r[0]["events"].extend([None, 1]),
                       lambda r: r[3]["events"].reverse(), lambda r: r[2]["events"].pop(2)):
            t = example()
            mutate(t["records"])
            with self.assertRaises(ValueError):
                check.replay(t)
        with self.assertRaises(ValueError):
            check.replay(dict(example(), note="unknown"))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            t = example()
            checksum = check.digest(t)
            path.write_text(json.dumps(dict(trace=t, sha256=checksum)), encoding="ascii")
            self.assertEqual(check.check(path, checksum)["status"], "cache_agreement")
            with self.assertRaises(ValueError):
                check.check(path, "0" * 64)
            t["plan"]["build"]["library"] = "1" * 64
            for raw in ('{"trace":{},"trace":{}}', '{', '[]', json.dumps(dict(trace=t, sha256=checksum))):
                path.write_text(raw, encoding="ascii")
                with self.assertRaises(ValueError):
                    check.check(path)

    def test_ordered_events(self):
        for kind, indices in (("acquire", [2, 0, 0]), ("acquire", [2, 1, 4]), ("acquire", [2, 0, 5]),
                              ("ready", [3, 0, 3]), ("ready", [3, 0, 2]), ("release", [4, 0]),
                              ("route", [2, 1]), ("draft", [4]), ("flush", [2]), ("proposals", [2, 0])):
            t = example()
            event = next(e for e in t["records"][2]["events"] if e[1] == kind)
            for i in indices[:-1]:
                event = event[i]
            event[indices[-1]] += 1
            with self.subTest(kind=kind, indices=indices), self.assertRaises(ValueError):
                check.replay(t)

    def test_same_union_different_column(self):
        t = example()
        rows = [e for e in t["records"][3]["events"] if e[1] == "route"]
        rows[2][2].reverse()  # Rejected row repeats four earlier hits.
        with self.assertRaisesRegex(ValueError, "columns"):
            check.replay(t)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("make"), "needs GNU make on Linux")
class Build(unittest.TestCase):
    def test_stale_objects(self):
        # Linking objects of replaced sources would certify a cache that is no longer in the checkout.
        with tempfile.TemporaryDirectory() as directory:
            obj, source = Path(directory) / "a.o", Path(directory) / "a.cpp"
            obj.touch()
            source.touch()

            def make(target, age):
                obj.with_suffix(".d").write_text(f"{target}: \\\n {source}\n", encoding="ascii")
                os.utime(source, (obj.stat().st_mtime + age,) * 2)
                return subprocess.run(["make", "-C", MK.parents[3] / "stbl/metal/engine", "-f", "Makefile", "-f", MK,
                                       f"O={directory}", f"MTP_CACHE_OBJS={obj}", f"{directory}/a.o"], capture_output=True, text=True)

            self.assertEqual(make(obj, -9).returncode, 0)
            for target, age, message in ((obj, 9, "older than its sources"), ("/old/a.o", -9, "needs the .d file")):
                with self.subTest(target=target, age=age):
                    result = make(target, age)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)


class Fixture(unittest.TestCase):
    capture = ckpt = lib = None

    def test_actual_evictions(self):
        if not self.capture:
            self.skipTest("pass --capture with the default CPU fixture recording")
        report = check.check(self.capture)
        t = json.loads(self.capture.read_bytes())["trace"]
        first = report["windows"]["first"]
        self.assertEqual(first["rounds"][0], dict(verified=8, retained=2))
        self.assertGreater(sum(first["rejected_only"]), 0)
        self.assertGreater(len(first["rounds"]), 1)
        self.assertTrue(any(key >= 128 for key in first["victims"]))
        # Even a permutation of the same actual victims with the same final
        # READY state and counts must fail the independent per-lease scan.
        for op in ("draft", "verify"):
            changed = deepcopy(t)
            batch = next(e for r in changed["records"] if r["op"] == op for e in r["events"]
                         if e[1] == "acquire" and len(e[3]) > 1)
            batch[3].reverse()
            with self.assertRaisesRegex(ValueError, "acquire"):
                check.replay(changed)

    def test_incomplete_capture(self):
        if not self.ckpt or not self.lib:
            self.skipTest("pass --ckpt and --lib to exercise ABI failures on Linux")
        import mtp_cache

        def invalid_anchor(probe, token):
            # Neither dropping the prompt nor sending an invalid anchor may
            # commit pending work or leave a usable partial recording.
            self.assertLess(probe.lib.stbl_rollback(probe.model, 0), 0)
            self.assertEqual(probe.lib.stbl_pos(probe.model), 1)
            self.assertEqual(mtp_cache.drain(probe.lib), [])
            return propose(probe, -1)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ):
            args = argparse.Namespace(ckpt=self.ckpt, lib=self.lib, schedule="chunked:1", first=1, steady=1,
                                      capacity=68, out=Path(directory) / "invalid.json")
            with patch.dict(os.environ, STBL_METAL_PREFETCH_FILL="1"), self.assertRaisesRegex(ValueError, "inherited"):
                mtp_cache.capture(args)
            propose = mtp_cache.Probe.drafts
            with patch.object(mtp_cache.Probe, "drafts", invalid_anchor), self.assertRaisesRegex(ValueError, "draft requires"):
                mtp_cache.capture(args)
            self.assertFalse(args.out.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("capture", "ckpt", "lib"):
        parser.add_argument("--" + name, type=Path)
    options = parser.parse_args()
    if bool(options.ckpt) != bool(options.lib):
        parser.error("supply both --ckpt and --lib")
    Fixture.capture, Fixture.ckpt, Fixture.lib = options.capture, options.ckpt, options.lib
    unittest.main(argv=[__file__])
