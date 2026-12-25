"""Hand-counted ABI observations, trace mutations and optional real cache_replay CLI checks."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import check_prefill_cache as check
import prefill_bf16 as bf16
from prefill_cache_replay import Cache, crc32c, ordered_trace, verify_trace
import run_suite_session as suite


REPLAY = None
SHA = "a" * 64
IDS = b"0\n" * 10
ROUTES = [(1, 0) * 3] * 10 + [(2, 0) * 3, (3, 2) * 3]
RAW = b"".join(struct.pack("<6i", *row) for row in ROUTES)


def plan():
    shaders = ("kernels kernels_dense kernels_columns kernels_f11_columns kernels_qwen4 kernels_qwen4_columns "
               "kernels_qwen4_gdn_columns kernels_qwen4_mtp").split()
    build = dict(library=SHA, shaders={name + ".metal": SHA for name in shaders}, f11=SHA, f11res=SHA,
                 tokenizer=SHA, makefile=SHA, dispatcher=SHA, checkpoint=dict(config_sha256=SHA, model_metadata_sha256=SHA))
    model = dict(layers=3, experts=4, top_k=2, vocab=32, qsa_layers=1, slot_bytes=4096, main_weights=1,
                 mtp_weights=1, exception_bytes=0)
    source = dict(source="fixture", count=10, cycle=1, sha256=suite.digest([0] * 10),
                  file_sha256=hashlib.sha256(IDS).hexdigest())
    return dict(schema=check.SCHEMA, build=build, model=model, input=source, ids=[0] * 10, context=12,
                first=1, steady=1, capacity=8, schedule="layer:9,chunked:1", arm="pipeline", budget=4096, span_limit=10)


def snap(pos, hits, misses, lru):
    keys = [(x // 4 << 32) | x % 4 for x in reversed(lru)]
    return dict(pos=pos, main=[hits, misses], draft=[0, 0], prefetch=[0] * 4, free=8 - len(keys), ready_mru=keys)


def observation(p, control):
    opened = dict(spans=0, span_capacity=0, span_bytes=0, slots=8, parallel_crc=0)
    # Rank order is descending. The layer tie-break sorts the same keys
    # ascending. A second chunked call brings both orders back together.
    chunked = [1, 0, 5, 4, 9, 8]
    hits = 6 if control else 0
    mode = "chunked" if control else "layer"
    a = snap(9, hits, 6, chunked if control else sorted(chunked))
    b = snap(10, hits + 6, 6, chunked)
    c = snap(11, hits + 9, 9, [5, 9, 2, 0, 6, 4, 10, 8])
    d = snap(12, hits + 12, 12, [4, 8, 3, 2, 7, 6, 11, 10])
    calls = [
        dict(mode=mode, positions=9, offset=0, settings=check.settings(p, mode), token=4, logits=SHA,
             before=snap(0, 0, 0, []), after=a, delta=[hits, 6], spans=[8, 1] if control else [9],
             stats=opened if control else dict(opened, spans=1, span_capacity=9, span_bytes=1024)),
        dict(mode="chunked", positions=1, offset=9, settings=check.settings(p, "chunked"), token=5, logits=SHA,
             before=a, after=b, delta=[6, 0], spans=[1], stats=opened),
    ]
    return dict(plan=suite.digest(p), history=check.HISTORY.copy(), backend="simulated", dump_routes=control,
                opened=opened, calls=calls, continued_state=SHA, **bf16.fields(p),
                first=dict(tokens=[5], next=6, logits=[SHA], before=b, after=c, delta=[3, 3]),
                steady=dict(tokens=[6], next=7, logits=[SHA], before=c, after=d, delta=[3, 3]))


class Offline(unittest.TestCase):
    def test_schedule_and_model(self):
        p = plan()
        check.validate_plan(p, IDS)
        for change in (dict(capacity=12), dict(capacity=7), dict(context=11), dict(steady=False), dict(prefix=1),
                       dict(schedule="layer:8,chunked:2"), dict(schedule="chunked:9"), dict(schedule="chunked:+10"),
                       dict(arm="unknown"), dict(model=dict(p["model"], top_k=5)), dict(ids=[True] * 10),
                       dict(build=dict(p["build"], library=""))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.validate_plan(dict(p, **change), IDS)

    def test_rank_protection(self):
        cache = Cache(plan(), ROUTES)
        cache.window(0, [9], layer=True, pipeline=True)
        self.assertEqual(list(cache.keys), [0, 1, 4, 5, 8, 9])
        cache.window(9, [1])
        self.assertEqual(cache.window(10, [1])["victims"], [1])
        self.assertEqual(cache.window(11, [1])["victims"], [5, 9, 0])
        self.assertEqual(list(cache.keys), [4, 8, 3, 2, 7, 6, 11, 10])
        # Rank zero misses while rank one is the oldest resident.
        cache = Cache(plan(), [(2, 0, 0, 1, 0, 1)])
        cache.keys.update(dict.fromkeys([0, 1, 4, 5, 6, 7, 8, 9], True))
        self.assertEqual(cache.window(0, [1])["victims"], [1])
        cache = Cache(plan(), [(0, 1, 0, 1, 0, 1), (2, 3, 2, 3, 2, 3)] * 5)
        self.assertEqual(cache.window(0, [9], True, True)["ahead_leases"], 3)

    def test_trace_provenance_and_rank_order(self):
        p = plan()
        control = observation(p, True)
        data, routes, crc = ordered_trace(p, control, RAW)
        self.assertEqual(routes, ROUTES)
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(crc, crc32c(b"".join(struct.pack("<6H", *row) for row in ROUTES)))
        for raw in (RAW[:-1], RAW + b"x", bytes(4) + RAW[4:], struct.pack("<i", 4) + RAW[4:]):
            with self.assertRaises(ValueError):
                ordered_trace(p, control, raw)
        for index, field in ((12, "header"), (60, "provenance"), (-32, "position"), (-28, "kind"),
                             (-24, "input"), (-20, "prediction"), (-16, "layer 0, rank 0"), (-1, "CRC")):
            bad = data.copy()
            bad[index] ^= 1
            if index != -1:
                struct.pack_into("<I", bad, len(bad) - 4, crc32c(bad[:-4]))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                verify_trace(bad, data, p["model"], 12)
        control["steady"]["tokens"][0] += 1
        with self.assertRaisesRegex(ValueError, "position 11"):
            ordered_trace(p, control, RAW)

    def test_training_trace_binds_revision_and_checkpoint(self):
        p = plan()
        for source in ("code", "prose"):
            with self.subTest(source=source):
                p["input"].update(source=source, revision="b" * 40)
                data, _, _ = ordered_trace(p, observation(p, True), RAW)
                offset = struct.calcsize("<8s6I2Q")
                size, = struct.unpack_from("<I", data, offset)
                self.assertEqual(data[offset + 4:offset + 4 + size], p["input"]["revision"].encode())
                self.assertIn(suite.digest(p).encode(), data)
                changed = deepcopy(p)
                changed["build"]["checkpoint"]["config_sha256"] = "c" * 64
                other, _, _ = ordered_trace(changed, observation(changed, True), RAW)
                with self.assertRaisesRegex(ValueError, "provenance"):
                    verify_trace(other, data, p["model"], len(ROUTES))

    def test_capture_refusals(self):
        script = str(Path(__file__).with_name("prefill_cache.py"))
        argv = [script, "--source", "prose", "--schedule", "layer:4096", "--capacity", "4608", "--context", "4352"]
        for name in ("lib", "ckpt", "ids", "out"):
            argv += ["--" + name, "missing"]
        with patch("prefill_profile.benchmark_lock", side_effect=suite.Refused("lock is held")):
            with patch.object(sys, "argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit) as refused:
                runpy.run_path(script, run_name="__main__")
            self.assertEqual(refused.exception.code, 2)
            with patch.object(sys, "argv", argv + ["--span-limit", "776"]), self.assertRaisesRegex(SystemExit, "lock is held"):
                runpy.run_path(script, run_name="__main__")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "the worker needs Linux or macOS")
    def test_worker_follows_supervisor(self):
        worker = Path(__file__).with_name("prefill_cache_worker.py")
        launch = ("import os, subprocess, sys; p = subprocess.Popen([sys.executable, '-B', *sys.argv[1:], str(os.getpid())]); "
                  "print(p.pid, flush=True); p.wait()")
        with tempfile.TemporaryDirectory() as tmp:
            # Opening a FIFO without a writer holds the worker before it needs a model.
            os.mkfifo(Path(tmp, "plan.json"))
            supervisor = subprocess.Popen([sys.executable, "-c", launch, worker, "ckpt", "lib", tmp, "control"],
                                          stdout=subprocess.PIPE, text=True)
            pid = int(supervisor.stdout.readline())
            try:
                time.sleep(2)
                os.kill(pid, 0)
                supervisor.kill()
                supervisor.wait()
                deadline = time.monotonic() + 20
                with self.assertRaises(ProcessLookupError):
                    while time.monotonic() < deadline:
                        os.kill(pid, 0)
                        time.sleep(0.1)
                pid = None
            finally:
                supervisor.kill()
                supervisor.wait()
                supervisor.stdout.close()
                if pid is not None:
                    os.kill(pid, signal.SIGKILL)

    def test_complete_bundle(self):
        if REPLAY is None:
            self.skipTest("pass --replay to exercise the compiled C++ tool")
        p = dict(plan(), bf16_tiles_requested=False)
        control, observed = (observation(p, role) for role in (True, False))
        self.assertEqual(control["calls"][0]["settings"]["STBL_METAL_BF16_TILES"], "0")
        data, _, _ = ordered_trace(p, control, RAW)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "input.ids").write_bytes(IDS)
            (out / "routes.bin").write_bytes(RAW)
            (out / "ordered.trace").write_bytes(data)
            suite.write(out / "plan.json", p)
            suite.write(out / "control.json", control)
            suite.write(out / "observed.json", observed)
            with self.assertRaises(FileNotFoundError):
                check.check(out, REPLAY)
            suite.write(out / "complete.json", dict(control=suite.digest(control), observed=suite.digest(observed),
                                                    trace=hashlib.sha256(data).hexdigest()))
            with patch("prefill_cache_replay.subprocess.run", wraps=subprocess.run) as invoke:
                self.assertEqual(check.check(out, REPLAY)["prefill"], [[0, 6], [6, 0]])
                command = invoke.call_args.args[0]
            report = json.loads(subprocess.check_output(command))
            self.mutations(p, suite.load(out / "observed.json"), control, report, out)

    def mutations(self, p, observed, control, report, out):
        for field, value in (("mtp", True), ("prefetch", True), ("preload", True), ("resets", 1), ("prefix", 1)):
            record = dict(observed, history=dict(observed["history"], **{field: value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                check.crosscheck(p, "observed", record, control, ROUTES, report["runs"][1])
        for path, value, reason in [
            (("calls", 0, "after", "ready_mru", 5), 1, r"resident_lru\[0\]"),
            (("calls", 0, "after", "ready_mru", 0), 4, "invalid READY"),
            (("calls", 0, "stats", "spans"), 0, "spans"),
            (("calls", 0, "stats", "span_bytes"), 1025, "span bytes"),
            (("calls", 0, "settings", "STBL_METAL_PREFILL_PIPELINE"), "0", "settings"),
            (("calls", 1, "stats", "parallel_crc"), 1, "parallel_crc"),
            (("calls", 1, "before", "pos"), 0, "before.pos"),
            (("first", "delta", 0), True, "hits_misses"),
            (("first", "after", "draft"), [0, 1], "draft"),
            (("steady", "before", "prefetch", 0), 1, "prefetch"),
            (("steady", "tokens"), [5], "input"),
            (("steady", "logits"), [], "incomplete"),
            (("steady", "after", "ready_mru"), [], "resident_lru"),
            (("continued_state",), "0" * 64, "continued_state"),
        ]:
            record = deepcopy(observed)
            row = record
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                check.crosscheck(p, "observed", record, control, ROUTES, report["runs"][1])
        # A real divergence moves counters and keys together. Report the key,
        # unless prefetch or MTP already explains both.
        record = deepcopy(observed)
        after = record["calls"][0]["after"]
        record["calls"][0]["delta"] = after["main"] = [1, 5]
        after["ready_mru"][0] = 1 << 33 | 3
        for reads, reason in ((0, r"prefill\[0\]@0.after.resident_lru\[5\]: expected 9, got 11"),
                              (1, r"prefill\[0\]@0.after.prefetch\[0\]")):
            after["prefetch"][0] = reads
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                check.crosscheck(p, "observed", record, control, ROUTES, report["runs"][1])
        for change, reason in [
            (lambda r: r["runs"][1]["pieces"][0].update(span_capacity=8), "--span-limit 10 gives"),
            (lambda r: r["trace"].update(ids_crc32c=1), "ids_crc32c"),
            (lambda r: r["assumptions"].update(mtp=True), "mtp"),
            (lambda r: r["runs"][1].update(capacity=9), "capacity"),
            (lambda r: r["runs"][1]["pieces"][0].update(pipeline=False), "pipeline"),
            (lambda r: r["runs"][1]["pieces"][0]["resident_lru"].reverse(), "resident_lru"),
            (lambda r: r["runs"][1]["policies"][0]["steady_decode"]["victims"].reverse(), "victims"),
        ]:
            bad = deepcopy(report)
            change(bad)
            done = subprocess.CompletedProcess([], 0, json.dumps(bad), "")
            with patch("prefill_cache_replay.subprocess.run", return_value=done), self.assertRaisesRegex(ValueError, reason):
                check.check(out, REPLAY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    REPLAY = parser.parse_args().replay
    unittest.main(argv=[__file__])
