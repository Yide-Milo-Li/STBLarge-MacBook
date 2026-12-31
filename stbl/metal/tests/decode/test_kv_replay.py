"""Host-only analytical checks and C++ trace round trip. Optionally pass the prebuilt test_kv_trace."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import kv_replay as kv


BINARY = None
HERE = Path(__file__).resolve().parent


def query(pos, phase="main", layer=3, col=0, width=1, winners=None):
    # Build the reference one token at a time, independently of replay's packed-mask arithmetic.
    groups, tail = divmod(pos + 1, 4)
    if winners is None:
        winners = range(min(groups, 2))
    tokens = [4 * g + i for g in winners for i in range(4)] + list(range(pos + 1 - tail, pos + 1))
    blocks = {pos // 128: [0] * 4}
    for token in tokens:
        block = blocks.setdefault(token // 128, [0] * 4)
        block[token % 128 // 32] |= 1 << (token % 32)
    words = [word for index in sorted(blocks) for word in (index, *blocks[index])]
    return ["q", phase, layer, pos, col, width, words]


def trace(*events, layers=1, mtp=0, budget=2, row_bytes=2048):
    queries = sum(row[0] == "q" for row in events)
    rows = [["kv1", 0, kv.LIMIT], ["shape", row_bytes, budget], ["layers", layers, mtp],
            *events, ["end", queries, 2 + len(events) - queries]]
    return [json.dumps(row) + "\n" for row in rows]


def four(*events, **kwargs):
    return kv.replay(trace(*events, **kwargs), [4])["windows"]["4"]


class ReplayTests(unittest.TestCase):
    def test_default_windows(self):
        for prefix in (4096, 8192, 16384, 32768, 65536):
            q = query(prefix, winners=range(512))
            windows = kv.replay(trace(["load", prefix, 0], q, budget=512))["windows"]
            for hot in (8192, 16384, 32768):
                total = windows[str(hot)]["total"]
                self.assertEqual(total["read_bytes"], 4194304 if prefix > hot else 0)
                self.assertEqual(total["hits"] + total["misses"], 512)
                self.assertEqual(total["supplied_tokens"], 1)
                self.assertEqual(total["eviction_write_bytes"], 0)

    def test_boundaries_and_nonstandard_row_bytes(self):
        for pos in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 126, 127, 128, 2050, 2051, 32767, 32768):
            total = four(["load", pos, 0], query(pos, winners=range(min((pos + 1) // 4, 512))),
                         ["commit", pos + 1, 1], budget=512, row_bytes=128)["total"]
            self.assertEqual(total["read_bytes"], min(512, max(0, (pos - 4) // 4)) * 512)
            self.assertEqual(total["eviction_write_bytes"], 512 if pos >= 7 and pos % 4 == 3 else 0)

    def test_column_unions_and_every_retained_width(self):
        for width in range(1, 9):
            for keep in range(width + 1):
                batch = [query(7 + col, "verify", col=col, width=width) for col in range(width)]
                end = [["rollback", 7 + keep, width - keep]]
                end += [["commit", 7 + keep, keep]] if keep else [query(7)]
                total = four(["load", 7, 0], *batch, *end)["total"]
                self.assertEqual(total["queries"], width + (not keep))
                self.assertEqual(total["main_write_groups"], (3 + keep) // 4)
                self.assertEqual(total["misses"], 0)

    def test_layer_major_prefill(self):
        batch = [query(pos, "layer_prefill", layer, pos % 8, 8, range((pos + 1) // 4))
                 for layer in (3, 7) for pos in range(16)]
        total = four(*batch, ["commit", 16, 16], layers=2, budget=4)["total"]
        # The second tile reads group zero from each layer before the global span commit.
        self.assertEqual((total["misses"], total["main_write_groups"]), (2, 6))
        self.assertEqual((total["committed_tokens"], total["supplied_tokens"]), (16, 32))
        self.assertEqual((total["history_groups"], total["supplied_groups"]), (4, 8))

    def test_partial_span_capture(self):
        batch = [query(pos, "layer_prefill", 3, pos % 8, 8) for pos in range(8, 16)]
        lines = trace(*batch, ["commit", 24, 24])
        lines[0] = '["kv1",1,10]\n'
        result = kv.replay(lines, [4])["windows"]["4"]
        self.assertEqual(result["total"]["main_write_groups"], 5)
        self.assertEqual(result["by_phase"]["uncaptured"]["main_write_groups"], 3)
        self.assertEqual(result["by_phase"]["layer_prefill"]["misses"], 1)
        self.assertFalse(kv.replay(lines, [4])["partial_prefill_stage"])
        lines[0] = '["kv2",1,10]\n'
        self.assertTrue(kv.replay(lines, [4])["partial_prefill_stage"])

    def test_prefill_reuse_is_per_layer_and_span(self):
        batch = [query(pos, "layer_prefill", layer, pos % 8, 8)
                 for layer in (3, 7) for pos in range(16, 40)]
        rows = trace(["load", 16, 0], *batch, ["commit", 40, 24], layers=2)
        self.assertEqual(kv.replay(rows, [4])["windows"]["4"]["total"]["misses"], 12)
        rows[0] = json.dumps(["kv2", 0, kv.LIMIT]) + "\n"
        full = kv.replay(rows, [4])
        self.assertFalse(full["partial_prefill_stage"])
        total = full["windows"]["4"]["total"]
        self.assertEqual((total["misses"], total["staged_hits"]), (4, 8))
        rows = trace(["load", 16, 0], *batch[:8], ["commit", 24, 8], *batch[8:16], ["commit", 32, 8])
        rows[0] = json.dumps(["kv2", 0, kv.LIMIT]) + "\n"
        self.assertEqual(kv.replay(rows, [4])["windows"]["4"]["total"]["misses"], 4)

    def test_pinned_groups_survive_replacement(self):
        stage = kv.PrefillStage(3)
        self.assertEqual(stage.read([0, 1, 2], 5), [0, 1, 2])
        self.assertEqual(stage.read([0, 3, 4], 5), [3, 4])
        self.assertEqual(stage.read([4, 3, 0], 5), [])
        self.assertEqual(stage.read([1, 0, 3], 5), [0, 1, 3])
        self.assertEqual(stage.read([2, 1, 3], 2), [])
        with self.assertRaisesRegex(ValueError, "staging capacity"):
            stage.read([1, 2, 3, 4], 5)

    def test_block_boundaries_and_gaps(self):
        total = four(["load", 148, 0], query(148, winners=[31, 32, 34]), budget=3)["total"]
        self.assertEqual((total["read_spans"], total["misses"]), (2, 3))
        # No block zero. The closing block is present even when both winners came from block one.
        q = query(383, winners=[32, 34])
        self.assertEqual(q[-1], [1, 0xf0f, 0, 0, 0, 2, 0, 0, 0, 0])
        self.assertEqual(four(["load", 383, 0], q)["total"]["read_spans"], 2)

    def test_mtp_extension_retains_empty_closing_mask(self):
        anchor = query(255, "mtp", 0)
        extension = query(256, "mtp_extend", 0)
        extension[-1] = anchor[-1] + [2, 1, 0, 0, 0]
        result = four(["load", 256, 0], anchor, extension, mtp=1)
        self.assertEqual(result["repeat_reads"], 0)
        self.assertEqual(result["by_phase"]["mtp_extend"]["staged_hits"], 2)
        self.assertEqual(result["by_phase"]["mtp_extend"]["misses"], 0)
        self.assertEqual(result["total"]["misses"], 2)
        self.assertEqual(result["total"]["eviction_write_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "changed MTP anchor"):
            four(["load", 256, 0], anchor, query(256, "mtp_extend", 0), mtp=1)

    def test_mtp_flush_then_hint(self):
        # Seven cache-only rows precede the hint. The global commit must not write them twice.
        batch = [query(pos, "prefill", 3, pos - 8, 8) for pos in range(8, 16)]
        result = four(["load", 8, 0], *batch, ["mtp_commit", 14, 7], query(14, "mtp_hint", 0),
                      ["mtp_commit", 15, 1], ["commit", 16, 8], mtp=1)
        self.assertEqual(result["by_phase"]["mtp_hint"]["misses"], 2)
        self.assertEqual(result["total"]["mtp_write_groups"], 2)
        self.assertEqual(result["total"]["main_write_groups"], 2)

    def test_bad_mtp_flush(self):
        load, main = ["load", 8, 0], query(8)
        commit, flush = ["commit", 9, 1], ["mtp_commit", 8, 1]
        four(load, main, query(7, "mtp_hint", 0), flush, commit, query(8, "mtp", 0), mtp=1)
        for events, message in (([main, commit], "without its MTP flush"),
                                ([main, flush, flush], "invalid MTP commit"),
                                ([main, flush], "unfinished span or flush"),
                                ([main, query(8, "mtp_hint", 0)], "wrong MTP anchor position"),
                                ([main, query(7, "mtp", 0)], "MTP anchor before its commit")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                four(load, *events, mtp=1)

    def test_reuse_is_scoped_to_generation_and_layer(self):
        seq = [["load", 16, 0], query(16), ["commit", 17, 1], query(17)]
        result = four(*seq, ["reset", 0, 0], *seq, ["load", 16, 0], query(16))
        self.assertEqual(result["total"]["misses"], 10)
        # Two repeated groups in each of the two runs. The final load starts a fresh generation.
        self.assertEqual(result["repeat_reads"], 4)
        self.assertEqual(result["reuse_distance_tiles"][99], 1)

    def test_bad_masks(self):
        for words in ([], [0], [0, -1, 0, 0, 0], [0, True, 0, 0, 0], [0, 1 << 32, 0, 0, 0],
                      [0, 0x0f, 0, 0, 0], [0, 0x1e, 0, 0, 0], [0, 0x3f, 0, 0, 0],
                      [1, 0, 0, 0, 0], [0, 0x1f, 0, 0, 0] * 2, [0, 0x10, 0, 0, 0]):
            with self.subTest(words=words), self.assertRaises(ValueError):
                four(["load", 4, 0], [*query(4)[:-1], words])
        for words in ([0, 0xff, 0, 0, 0], [0] * 5 + [1, 0xff, 0, 0, 0]):
            with self.assertRaises(ValueError):
                four(["load", 255, 0], [*query(255)[:-1], words])

    def test_bad_sequence(self):
        for events in ([query(0, width=2)], [query(0, width=2), query(1, layer=7, col=1, width=2)],
                       [query(0), query(0)], [query(0), ["commit", 1, 1], query(1, layer=7)],
                       [query(0), ["rollback", 1, 1]], [query(0), ["commit", 2, 2]],
                       [["commit", 8, 8], query(8)], [query(0), ["reset", 1, 0]],
                       [query(0, phase="unknown")], [query(0), ["unknown", 0, 0]],
                       [query(0, "mtp", 0)], [query(0, width=9)], [query(0), ["experts", 0, -1]]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                four(*events)
        with self.assertRaises(ValueError):
            four(query(0), layers=2)
        with self.assertRaises(ValueError):
            four(query(0, "mtp_extend", 0), mtp=1)

    def test_malformed_stream(self):
        lines = trace(query(0))
        for broken in ([], trace(), lines[:-1], lines + lines[-1:], lines[1:], lines[:3] + lines[-1:],
                       lines[:-1] + [lines[-1].rstrip()], lines[:-1] + ['["end",1,1]\n'],
                       ['["kv1",0,true]\n'] + lines[1:], lines[:3] + ["{\n"], lines[:3] + ["[]\n"]):
            with self.subTest(lines=broken), self.assertRaises(ValueError):
                kv.replay(broken)
        for windows in ([], [0], [-4], [3], [8, 8], [True]):
            with self.assertRaises(ValueError):
                kv.replay(lines, windows)


class RoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binary = BINARY or Path(temp.name) / "test_kv_trace"
        if not BINARY:
            subprocess.run(["c++", "-std=c++17", "-I", HERE.parents[2], HERE / "test_kv_trace.cpp",
                            "-o", cls.binary], check=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "trace.jsonl"

    def capture(self, begin=0, end=kv.LIMIT, success=True):
        env = dict(os.environ, STBL_METAL_KV_TRACE_BEGIN=str(begin), STBL_METAL_KV_TRACE_END=str(end))
        result = subprocess.run([self.binary, self.path], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)

    def test_cpp_to_cli(self):
        self.capture()
        self.assertFalse(self.path.stat().st_mode & 0o077)
        data = self.path.read_bytes()
        self.capture(success=False)
        self.assertEqual(self.path.read_bytes(), data)
        output = subprocess.check_output([sys.executable, "-B", HERE / "kv_replay.py",
                                          self.path, "--windows", "4", "8", "12", "--build", self.binary])
        report = json.loads(output)
        self.assertEqual(report["build_sha256"], hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertNotIn(str(self.binary), output.decode())
        self.assertEqual((report["committed"], report["mtp_committed"]), (13, 12))
        self.assertEqual(report["expert_bytes"], {"verify": 65536, "mtp": 4096})
        result = report["windows"]["4"]
        total = result["total"]
        self.assertEqual((total["column_groups"], total["groups"], total["history_groups"]), (21, 19, 14))
        self.assertEqual((total["hits"], total["misses"], total["read_spans"], total["staged_hits"]), (7, 7, 5, 1))
        self.assertEqual((total["read_bytes"], total["write_bytes"], total["traffic_bytes"]), (57344, 49152, 176128))
        self.assertEqual((total["cold_groups"], total["write_groups"]), (6, 6))
        self.assertEqual(total["restore_write_bytes"], 24576)
        self.assertEqual((total["loaded_groups"], total["main_write_groups"], total["mtp_write_groups"]), (3, 2, 1))
        self.assertEqual(result["by_layer"]["3"]["misses"], 3)
        self.assertEqual(result["by_phase"]["mtp_extend"]["uncommitted_tokens"], 1)
        self.assertEqual(sum(p["traffic_bytes"] for p in result["by_phase"].values()), total["traffic_bytes"])
        self.assertEqual(result["repeat_reads"], 2)
        self.assertEqual(result["tile_read_bytes"]["99"], 16384)
        self.assertEqual(report["windows"]["8"]["total"]["misses"], 2)
        self.assertEqual(report["windows"]["12"]["total"]["traffic_bytes"], 69632)

    def test_serial_probe_traffic_and_budget(self):
        self.capture()
        command = [sys.executable, "-B", HERE / "kv_replay.py", self.path, "--windows", "4",
                   "--io-dir", self.path.parent, "--scratch-mib", "1"]
        rejected = subprocess.run([*command, "--max-io-mib", "0"], capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("--max-io-mib exceeded", rejected.stderr)
        result = json.loads(subprocess.check_output(command))["windows"]["4"]
        probes = result["serial_probe"]["transfers"]
        for kind in ("resident_view", "memory_gather", "file_read"):
            self.assertEqual((probes[kind]["samples"], probes[kind]["bytes"]), (5, 57344))
            self.assertGreaterEqual(probes[kind]["p99_us"], probes[kind]["p95_us"])
        self.assertEqual(probes["expert_read"]["bytes"], 69632)
        self.assertEqual(probes["kv_write"]["bytes"], 24576)
        self.assertEqual(probes["restore_write"]["bytes"], 24576)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_sparse_words_and_automatic_close(self):
        env = dict(os.environ, STBL_METAL_KV_TRACE_BEGIN="0", STBL_METAL_KV_TRACE_END=str(kv.LIMIT))
        subprocess.run([self.binary, self.path, "--sparse"], env=env, check=True)
        lines = self.path.read_text().splitlines(keepends=True)
        self.assertEqual(json.loads(lines[-2]), query(383, layer=7, winners=(32, 63)))
        report = kv.replay(lines, [4])
        self.assertEqual(report["observed_pending_rows"], 1)
        self.assertEqual(report["expert_bytes"]["unattributed"], 256)
        self.assertEqual(report["expert_bytes"].total(), 256)
        self.assertEqual(report["windows"]["4"]["total"]["read_spans"], 2)

    def test_lost_record_leaves_no_trailer(self):
        env = dict(os.environ, STBL_METAL_KV_TRACE_BEGIN="0", STBL_METAL_KV_TRACE_END=str(kv.LIMIT))
        subprocess.run([self.binary, self.path, "--lost"], env=env, check=True)
        with self.path.open() as stream, self.assertRaisesRegex(ValueError, "missing KV trace trailer"):
            kv.replay(stream, [4])

    def test_range_preserves_columns_and_extensions(self):
        for begin, end in ((-1, 2), (1, 1), ("1x", 2), (1, kv.LIMIT + 1)):
            self.capture(begin, end, success=False)
            self.assertFalse(self.path.exists())
        self.capture(11, 12)
        with self.path.open() as stream:
            report = kv.replay(stream, [4])
        self.assertEqual(report["queries"], 6)
        self.assertEqual(report["committed"], 13)
        self.assertEqual(report["windows"]["4"]["total"]["misses"], 3)
        self.assertEqual(report["windows"]["4"]["total"]["staged_hits"], 1)


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop()).resolve()
    unittest.main()
