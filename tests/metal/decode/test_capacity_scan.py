"""Exercise the ABI probe, planner and macOS memory guard with no weights or device."""
import contextlib
from copy import deepcopy
import ctypes as ct
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import capacity_model as model
import capacity_probe as probe
import capacity_scan as scan
import run_decode_capacity as runner

QUIET = dict(swapins=3, swapouts=4, swap_used_mb=12.5, compressions=9, pressure_level=1)


def fixture(root):
    cfg = json.loads(Path(__file__).with_name("fixture").joinpath("config.json").read_text())
    cfg["text_config"]["mtp_num_hidden_layers"] = 1
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "ids").write_text("0 1 2 3")
    names = {"lm_head.weight": 22, "model.language_model.embed_tokens.weight": 1000,
             "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": 1024,
             "model.language_model.layers.0.mlp.shared_expert_gate.weight": 8,
             "mtp.pre_fc_norm_embedding.weight": 32, "mtp.layers.0.mlp.experts.down_proj": 500}
    header = json.dumps({k: dict(shape=[v], dtype="BF16") for k, v in names.items()}).encode()
    (root / "shard").write_bytes(len(header).to_bytes(8, "little") + header)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(names, "shard")}))
    store = Path(str(root) + ".f11")
    store.mkdir()
    (store / "exc.bin").write_bytes(bytes(12))
    (store / "f11.manifest").write_text(
        "stbl-f11 1\nexperts 256\nexpert_bytes 4374528\npattern 0 mtp.layers.{L}.mlp.experts.gate_up_proj from 40\n"
        + "".join(f"layer {i} L{i} 0 0\n" for i in range(41)) + "end\n")


class ScanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "ckpt"
        fixture(self.root)
        self.out = Path(tmp.name) / "runs.json"
        self.argv = ["--lib", __file__, "--ckpt", str(self.root), "--ids", str(self.root / "ids"), "--json", str(self.out)]

    def invoke(self, *options, counters=None, memory=64 << 30, error="", malformed=False, mismatch=False,
               backend="metal", exit_code=1, during=None):
        """Scan with fake workers. during(n) runs while the nth worker holds the model."""
        calls = []
        self.out.unlink(missing_ok=True)

        def launch(cmd, **kwargs):
            case = json.loads(cmd[-1])
            calls.append(case)
            enabled = int(case["mtp"])
            ready_mtp = max(enabled, case["capacity"] - case["layers"] * case["experts"])
            data = dict(positions=case["positions"], ready_main=case["capacity"] - ready_mtp, ready_mtp=ready_mtp,
                        main=dict(hits=2, misses=0), mtp=dict(hits=enabled, misses=0),
                        continuation_sha256=("1" if mismatch and enabled else "0") * 64,
                        draft_rounds=enabled, verified_proposals=7 * enabled, process_peak_rss_bytes=777,
                        backend=backend)
            proc = Mock(returncode=exit_code if error or exit_code < 0 else 0)

            def communicate(timeout=None):
                if during:
                    during(len(calls))
                return "{}" if malformed else json.dumps(data), error

            proc.communicate.side_effect = communicate
            proc.poll.return_value = proc.returncode
            return proc

        with (patch.object(runner, "output", return_value=str(memory)),
              patch.object(runner, "sample", return_value=QUIET, side_effect=counters),
              patch.object(subprocess, "Popen", side_effect=launch), contextlib.redirect_stdout(io.StringIO())):
            code = runner.main(self.argv + list(options))
        return code, calls, json.loads(self.out.read_text())

    def test_matrix(self):
        code, calls, report = self.invoke("--capacities", "257", "144", "144", "--prefetch-fill")
        self.assertEqual(code, 0)
        self.assertEqual([(c["capacity"], c["context"], c["mtp"]) for c in calls],
                         [(n, ctx, mtp) for n in (144, 257) for ctx in (4096, 8192, 16384, 32768) for mtp in (False, True)])
        self.assertTrue(all(c["prefetch_fill"] and c["positions"] == c["context"] for c in calls))
        self.assertEqual(report["largest_fit"]["32768"], {"mtp_off": 257, "mtp_on": 257})
        off, on, larger = report["runs"][:3]
        self.assertEqual((off["cache"]["minimum_slots"], on["cache"]["minimum_slots"]), (136, 144))
        self.assertEqual((off["cache"]["total_slots"], on["cache"]["total_slots"]), (10240, 10496))
        a, b = off["estimated_bytes"], on["estimated_bytes"]
        self.assertEqual(a["shared_slots"], 144 * 4374528)
        self.assertEqual(a["shared_slots"], b["shared_slots"])
        self.assertEqual((a["main_weights"], a["mtp_weights"], b["mtp_weights"]), (108, 0, 64))
        self.assertEqual(b["mtp_qsa"], 4102 * 2048 + 4 * 5 * 256 + (4102 // 4 + 1) * 256)
        self.assertEqual(a["main_gdn"], 30 * (3 * 8192 * 2 + 32 * 128 * 128 * 4))
        self.assertGreater(larger["estimated_bytes"]["main_qsa"], a["main_qsa"])
        # The state buffers Qwen4Decoder::lay_out reserves for this shape.
        for context, main, draft in ((4096, 151114240, 8832512), (32768, 756666880, 69387776)):
            c = next(r["estimated_bytes"] for r in report["runs"] if r["context"] == context and r["mtp"])
            ring = c["ple_rings"] // 2
            self.assertEqual((c["main_qsa"] + c["main_gdn"] + ring, c["mtp_qsa"] + ring), (main, draft))
        self.assertEqual(on["measured"]["process_peak_rss_bytes"], 777)
        self.assertTrue(all(row["fits"] for row in report["runs"]))

    def test_union_and_prefetch(self):
        small = dict(layers=4, experts=24, top_k=4)
        self.assertEqual(model.budget(small, False, False)["minimum_slots"], 48)
        self.assertEqual(model.budget(small, True, True)["minimum_slots"], 56)
        code, calls, report = self.invoke("--capacities", "127", "128", "136", "--contexts", "16")
        self.assertEqual(code, 1)
        self.assertEqual([(c["capacity"], c["mtp"]) for c in calls], [(128, False), (136, False), (136, True)])
        self.assertEqual(report["runs"][3]["status"], "below_minimum")

    def test_clamp_and_slot_limit(self):
        code, calls, report = self.invoke("--capacities", "10496", "10500", "--contexts", "16", "--most-slots", "10496")
        self.assertEqual(code, 0)
        self.assertEqual([r["status"] for r in report["runs"]], ["above_store", "fit", "above_limit", "above_limit"])
        self.assertEqual(len(calls), 1)
        code, calls, _ = self.invoke("--capacities", "144", "--most-slots", "80")
        self.assertEqual((code, calls), (1, []))

    def test_no_unmeasured_fit(self):
        for option, status in ((["--plan-only"], "planned"), (["--tokens", "16"], "short_probe")):
            code, calls, report = self.invoke("--capacities", "144", *option)
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), 0 if status == "planned" else 8)
            self.assertTrue(all(r["status"] == status and r["fits"] is None for r in report["runs"]))
            self.assertFalse(report["largest_fit"])
        self.assertFalse(report["runs"][0]["vm"]["growth_whole_run"]["swapouts"])

    def test_offline_pair(self):
        code, _, report = self.invoke("--contexts", "32768", "--capacities", "5120")
        self.assertEqual(code, 0)
        report["platform"] = "darwin"  # the fake worker above supplies macOS counters
        self.assertRegex(report["library_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(report["config_sha256"], r"^[0-9a-f]{64}$")
        scan.verify_pair(report, 32768, 5120, runner.growth)
        # A fit label alone must never turn a partial, simulated or noisy probe
        # into evidence. Mutate the saved JSON after the supervisor has exited.
        for change, reason in (
            (lambda r: r["runs"].pop(), "off/on pair"),
            (lambda r: r["runs"][1].update(positions=16), "full-context"),
            (lambda r: r["runs"][1]["measured"].update(backend="simulated"), "Metal measurements"),
            (lambda r: r["runs"][0]["measured"].update(ready_main=5119), "Metal measurements"),
            (lambda r: r["runs"][1]["measured"].update(verified_proposals=0), "Metal measurements"),
            (lambda r: r["runs"][1]["vm"].update(peak_pressure_level=2), "memory evidence"),
            (lambda r: r["runs"][0]["vm"]["end"].update(swapins=99), "memory evidence"),
            (lambda r: r["runs"][0]["vm"].update(warm=None), "memory evidence"),
            (lambda r: r["runs"][1]["measured"].update(continuation_sha256="1" * 64), "continuation"),
            (lambda r: r["largest_fit"]["32768"].update(mtp_on=6144), "largest_fit"),
        ):
            changed = deepcopy(report)
            change(changed)
            with self.assertRaisesRegex(ValueError, reason):
                scan.verify_pair(changed, 32768, 5120, runner.growth)

    def input_files(self):
        """Private copies of the files a scan identifies by hash, for tests that replace them."""
        library = self.root.parent / "libstbl.so"
        library.write_bytes(b"first build")
        self.argv[self.argv.index("--lib") + 1] = str(library)
        return {"library_sha256": library, "config_sha256": self.root / "config.json"}

    def invoke_with_edit(self, moment, edit):
        """Scan two capacities at one context and call edit() once, at the named moment."""
        save, read_model = scan.save, scan.read_model
        # The scan saves its report before the first case and after each one,
        # so the first two saves mark the gaps around the first launch.
        gaps = iter(("before first", "between"))

        def reached(now):
            if now == moment:
                edit()

        def saving(*args):
            save(*args)
            reached(next(gaps, None))

        def planning(*args):
            plan = read_model(*args)
            reached("planning")
            return plan

        with patch.object(scan, "save", saving), patch.object(scan, "read_model", planning):
            return self.invoke("--contexts", "4096", "--capacities", "144", "256", during=lambda n: reached(f"probe {n}"))

    def test_changed_inputs(self):
        # A report carries one pair of hashes, and run_suite_session relies on
        # them to tie both fits to its build. A file replaced after they were
        # taken, as make install does, must never yield a pair of fits.
        files = self.input_files()
        original = {key: path.read_bytes() for key, path in files.items()}
        launch_hashes = {key: hashlib.sha256(data).hexdigest() for key, data in original.items()}
        for moment, launches, fits in (("planning", 0, 0), ("before first", 0, 0), ("probe 1", 1, 0),
                                       ("between", 1, 1), ("probe 2", 2, 1)):
            for key, path in files.items():
                for content in (original[key] + b" ", None):
                    with self.subTest(moment=moment, key=key, removed=content is None):
                        for name, data in original.items():
                            files[name].write_bytes(data)
                        code, calls, report = self.invoke_with_edit(
                            moment, path.unlink if content is None else lambda: path.write_bytes(content))
                        self.assertEqual((code, len(calls)), (1, launches))
                        rows, changed = report["runs"], report["runs"][fits]
                        self.assertEqual([(r["status"], r["fits"]) for r in rows],
                                         [("fit", True)] * fits + [("inputs_changed", None)] +
                                         [("aborted", None)] * (3 - fits))
                        self.assertEqual({r["reason"] for r in rows[fits + 1:]}, {"inputs_changed"})
                        self.assertEqual(changed["changed_inputs"],
                                         {key: content and hashlib.sha256(content).hexdigest()})
                        # Only a case that was launched has a verdict of its own to keep.
                        self.assertEqual(changed.get("probe_status"), "fit" if launches > fits else None)
                        self.assertEqual({name: report[name] for name in files}, launch_hashes)
                        self.assertEqual(report["largest_fit"], {"4096": {"mtp_off": 144}} if fits else {})
                        report["platform"] = "darwin"
                        with self.assertRaisesRegex(ValueError, "no full-context fit"):
                            scan.verify_pair(report, 4096, 144, runner.growth)

    def test_changed_inputs_outrank_probe_failure(self):
        # A capacity failure on other files must not fail that capacity for
        # the recorded build. The report still keeps what the probe ran into.
        library = self.input_files()["library_sha256"]
        for status, params in (("swap", dict(counters=[QUIET, dict(QUIET, swapouts=5)])),
                               ("capacity_error", dict(error="what(): std::bad_alloc")),
                               ("probe_error", dict(error="cannot open shared object file"))):
            with self.subTest(status=status):
                library.write_bytes(b"first build")
                code, calls, report = self.invoke("--capacities", "144", during=lambda n: library.unlink(), **params)
                row = report["runs"][0]
                self.assertEqual((code, len(calls), row["status"], row["fits"]), (1, 1, "inputs_changed", None))
                self.assertEqual((row["probe_status"], row.get("error")), (status, params.get("error")))

    def test_unchanged_inputs(self):
        files = self.input_files()

        def reinstall(n):
            # Installing the same bytes again replaces the file but not the build.
            for path in files.values():
                copy = path.with_name("reinstalled")
                copy.write_bytes(path.read_bytes())
                copy.replace(path)

        for during in (None, reinstall):
            with self.subTest(reinstalled=during is not None):
                code, calls, report = self.invoke("--contexts", "4096", "--capacities", "144", during=during)
                self.assertEqual((code, len(calls)), (0, 2))
                self.assertFalse(any("changed_inputs" in row or "probe_status" in row for row in report["runs"]))
                report["platform"] = "darwin"
                scan.verify_pair(report, 4096, 144, runner.growth)
        # A plan never opens the library, so it needs none and claims no build.
        files["library_sha256"].unlink()
        code, calls, report = self.invoke("--capacities", "144", "--plan-only")
        self.assertEqual((code, calls), (0, []))
        self.assertFalse(files.keys() & report.keys())

    def test_default_pair(self):
        code, calls, report = self.invoke("--contexts", "32768", "--capacities", "4096", "--expect-default")
        self.assertEqual(code, 0)
        self.assertTrue(report["expect_default"])
        self.assertEqual([(c["capacity"], c["expect_default"]) for c in calls], [(4096, True)] * 2)
        report["platform"] = "darwin"
        scan.verify_pair(report, 32768, 4096, runner.growth)
        with self.assertRaisesRegex(ValueError, "off/on pair"):
            scan.verify_pair(report, 32768, 5120, runner.growth)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke("--capacities", "4096", "5120", "--expect-default")

    def test_simulated_backend_is_not_a_fit(self):
        code, calls, report = self.invoke("--capacities", "144", backend="simulated")
        self.assertEqual((code, len(calls), report["largest_fit"]), (0, 8, {}))
        self.assertTrue(all(r["status"] == "simulated" and r["fits"] is None for r in report["runs"]))
        code, calls, report = self.invoke("--capacities", "144", backend="simulated", mismatch=True)
        self.assertEqual((code, len(calls), report["runs"][1]["status"]), (1, 2, "continuation_mismatch"))
        code, calls, report = self.invoke("--capacities", "144", backend="unknown")
        self.assertEqual((code, report["runs"][0]["status"]), (1, "invalid_result"))

    def test_failure_cause(self):
        # A sample taken after the worker failed must not replace its cause,
        # and only a launched worker can show that a capacity does not fit.
        late = [QUIET, dict(QUIET, compressions=10)]
        gpu = "stage wait: [command_batch]: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
        for status, fits, params in (
                ("pressure", None, dict(counters=[dict(QUIET, pressure_level=2)])),
                ("probe_error", None, dict(error="missing MTP weights", counters=late)),
                ("invalid_result", None, dict(malformed=True, counters=late)),
                ("probe_error", None, dict(error="context full")),
                ("probe_error", None, dict(exit_code=-9)),
                ("compression", False, dict(exit_code=-9, counters=late)),
                ("compression", False, dict(counters=late)),
                ("capacity_error", False, dict(error="what(): std::bad_alloc", exit_code=-6, counters=late)),
                ("capacity_error", False, dict(error="the decoder's buffers: [alloc_shared]: newBufferWithLength failed")),
                ("capacity_error", False, dict(error=gpu, counters=late))):
            with self.subTest(params=params):
                code, _, report = self.invoke("--capacities", "144", **params)
                row = report["runs"][0]
                self.assertEqual((code, row["status"], row["fits"]), (1, status, fits))

    def test_no_escalation(self):
        for failure, params in (
                ("pressure", dict(counters=[dict(QUIET, pressure_level=2)])),
                ("missing_counters", dict(counters=[{}])),
                ("counter_reset", dict(counters=[QUIET, dict(QUIET, swapins=0)])),
                ("swap", dict(counters=[QUIET, dict(QUIET, swap_used_mb=13)])),
                ("swap", dict(counters=[QUIET, dict(QUIET, swapouts=5)])),
                ("compression", dict(counters=[QUIET, dict(QUIET, compressions=10)])),
                ("capacity_error", dict(memory=1024)), ("missing_memory_size", dict(memory="")),
                ("capacity_error", dict(error="stbl_open failed: cache buffer of 111 bytes")),
                ("probe_error", dict(error="missing MTP weights")), ("invalid_result", dict(malformed=True))):
            with self.subTest(failure=failure):
                code, calls, report = self.invoke("--capacities", "144", "256", **params)
                self.assertEqual(code, 1)
                self.assertLessEqual(len(calls), 1)
                self.assertEqual(report["runs"][0]["status"], failure)
                self.assertTrue(all(r["status"] == "aborted" for r in report["runs"][1:]))
                self.assertFalse(report["largest_fit"])
        code, calls, report = self.invoke("--capacities", "144", "--warm-seconds", "1")
        self.assertEqual((code, len(calls), report["runs"][0]["status"]), (1, 1, "warmup_incomplete"))
        code, calls, report = self.invoke("--capacities", "144", mismatch=True)
        self.assertEqual((code, len(calls), report["runs"][1]["status"]), (1, 2, "continuation_mismatch"))

    def test_live_guard(self):
        for reason, now in (("timeout", QUIET), ("swap", dict(QUIET, swapins=9)), ("pressure", dict(QUIET, pressure_level=4))):
            self.out.unlink(missing_ok=True)
            proc = Mock(returncode=-9)
            proc.poll.return_value = None
            proc.communicate.side_effect = [subprocess.TimeoutExpired("probe", 1), ("", "")]
            with (patch.object(runner, "output", return_value=str(64 << 30)),
                  patch.object(runner, "sample", side_effect=[QUIET, now, QUIET]),
                  patch.object(subprocess, "Popen", return_value=proc) as start,
                  patch.object(scan.time, "monotonic", side_effect=[0, 0, 2, 2]), contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(runner.main(self.argv + ["--capacities", "144", "--max-seconds", "2"]), 1)
            start.assert_called_once()
            proc.kill.assert_called_once()
            row = json.loads(self.out.read_text())["runs"][0]
            self.assertEqual((row["status"], row["exit"]), (reason, -9))
            self.assertEqual(row["vm"]["peak_pressure_level"], now["pressure_level"])

    def test_warm_window(self):
        # Allow compression before the first live warm sample. Preserve a
        # transient dip in free pages even when the process frees everything.
        first = dict(QUIET, free_pages=500)
        warm = dict(QUIET, free_pages=50, compressions=12)
        end = dict(warm, free_pages=501)
        data = dict(positions=16, main=dict(hits=9, misses=3), mtp=dict(hits=0, misses=0),
                    ready_main=128, ready_mtp=0, draft_rounds=0, verified_proposals=0, continuation_sha256="0" * 64,
                    backend="metal")
        proc = Mock(returncode=0)
        proc.poll.side_effect = [None, 0]
        proc.communicate.side_effect = [subprocess.TimeoutExpired("probe", 1), (json.dumps(data), "")]
        with (patch.object(runner, "output", return_value=str(64 << 30)),
              patch.object(runner, "sample", side_effect=[first, warm, end]),
              patch.object(subprocess, "Popen", return_value=proc),
              patch.object(scan.time, "monotonic", side_effect=[0, 0, 1, 1, 2]), contextlib.redirect_stdout(io.StringIO())):
            # Only the control meets the 128-slot floor.
            code = runner.main(self.argv + ["--contexts", "16", "--capacities", "128", "--warm-seconds", "1"])
        self.assertEqual(code, 1)
        row = json.loads(self.out.read_text())["runs"][0]
        self.assertTrue(row["fits"])
        self.assertEqual(row["vm"]["least_free_pages"], 50)
        self.assertEqual(row["vm"]["growth_after_warm"]["compressions"], 0)
        self.assertEqual(row["vm"]["growth_whole_run"]["compressions"], 3)

    def test_bad_inputs(self):
        for bad in (["--capacities", "0"], ["--capacities", "2147483648"], ["--tokens", "15"],
                    ["--contexts", "0"], ["--args=--draft"], ["--max-seconds", "nan"], ["--warm-seconds", "-1"]):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                self.invoke("--capacities", "144", *bad)
            self.assertEqual(exc.exception.code, 2)
        manifest = Path(str(self.root) + ".f11") / "f11.manifest"
        manifest.write_text(manifest.read_text().replace("from 40", "from 39"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            model.read_model(self.root)

    def test_vm_output(self):
        for swap in ("total = 200M  used =   12.50M  free = 187.50M", "total = 200,00M  used = 12,50M  free = 187,50M"):
            with patch.object(runner, "output", side_effect=[
                    "(page size of 16384 bytes)\nSwapins: 3.\nSwapouts: 4.\nCompressions: 9.\n", swap, "1\n"]):
                self.assertEqual(runner.sample(pressure=True), dict(QUIET, page_bytes=16384))


class ProbeTests(unittest.TestCase):
    def run_model(self, mtp, failure=None, resident=False, automatic=False):
        # Greedy predictions increment the input. Accept only the first draft
        # in each block so the probe must roll back the remaining columns.
        slots = 96 if resident else 72
        case = dict(vocab=128, positions=16, context=4096, capacity=slots, experts=32, layers=2,
                    total_slots=96 if mtp else 64, mtp=mtp, prefetch_fill=True, expect_default=automatic)
        if not mtp:
            case["capacity"] = slots = 64
            resident = True
        lib = Mock()
        pos = 0
        ready = slots if resident else 0
        # Four slots belong to cancelled prefetch reads. They are neither free
        # nor ready until those reads land, after the first warm call.
        warming = [(1, slots - 4), (0, slots - 4), (4, slots)]

        def warm(m, wanted, count):
            nonlocal ready
            self.assertEqual(len(set(wanted)), case["total_slots"])
            if failure == "never_full":
                return 0
            loaded, ready = warming.pop(0)
            return loaded

        def prefill(m, inputs, count, logits):
            nonlocal pos
            self.assertEqual(list(inputs), [0, 1] * 4)
            pos = count
            return 2

        def step(m, token, logits):
            nonlocal pos
            pos += 1
            return token + 1

        def draft(m, token, ids, conf):
            if not mtp and failure != "ignores_off":
                return -1
            ids[0] = token + 1
            return 0 if failure == "empty" else 7

        def verify(m, inputs, count, logits, choices):
            for i in range(count):
                choices[i] = inputs[i] + 1
            return 0

        def rollback(m, keep):
            nonlocal pos
            pos += keep
            return 0

        def keys(m, out, count):
            if out is None:
                return ready
            for index in range(count):
                out[index] = ((index // 32) << 32) | (index % 32)
            if failure == "duplicate":
                out[0] = out[1]
            return count - int(failure == "unfilled")

        def stats(m, hits, misses, preload=0):
            ct.cast(hits, ct.POINTER(ct.c_uint64))[0] = 22 if pos else 0
            ct.cast(misses, ct.POINTER(ct.c_uint64))[0] = preload + int(bool(pos) and failure == "resident_miss")

        lib.stbl_open.return_value = 123
        lib.stbl_vocab.return_value = 128
        lib.stbl_error.return_value = b"no draft head: open with STBL_DSPARK=1"
        lib.stbl_cache_free_slots.side_effect = [0, 0] if resident else [slots + int(failure == "wrong_slots"), 0]
        lib.stbl_cache_warm.side_effect = warm
        lib.stbl_cache_keys.side_effect = keys
        lib.stbl_stats.side_effect = stats
        if mtp and failure != "no_activity":
            lib.stbl_draft_stats.side_effect = lambda *args: stats(*args, preload=32 if resident else 0)
        lib.stbl_prefill.side_effect = prefill
        lib.stbl_pos.side_effect = lambda m: pos
        lib.stbl_draft.side_effect = draft
        lib.stbl_step.side_effect = step
        lib.stbl_step_n.side_effect = verify
        lib.stbl_rollback.side_effect = rollback
        holds = []
        with (patch.dict(os.environ, STBL_DSPARK=str(int(not mtp))), patch.object(ct, "CDLL", return_value=lib),
              patch.object(probe.time, "sleep", side_effect=lambda seconds: holds.append((seconds, pos)))):
            try:
                result = probe.probe("mock", "ckpt", [0, 1], case)
            finally:
                lib.stbl_close.assert_called_once_with(123)
            self.assertEqual(os.environ["STBL_DSPARK"], str(int(mtp)))
            self.assertEqual(os.environ["STBL_METAL_PREFETCH_FILL"], "1")
            self.assertEqual(lib.stbl_open.call_args.args[1:3], (4096, 0 if automatic else slots))
            self.assertEqual(lib.stbl_open.restype, ct.c_void_p)
            self.assertEqual(lib.stbl_step_n.call_count, 4 if mtp else 0)
            # The full context stays allocated for at least one live sample.
            self.assertEqual(holds[-1], (2.5 * probe.SAMPLE_SECONDS, 16))
            return result

    def test_paired(self):
        off, on = self.run_model(False), self.run_model(True)
        self.assertEqual(off["continuation_sha256"], on["continuation_sha256"])
        self.assertEqual((off["draft_rounds"], on["draft_rounds"], on["warmed_slots"]), (0, 4, 5))

    def test_default_observed_at_open(self):
        self.run_model(True, automatic=True)
        with self.assertRaisesRegex(ValueError, "unexpected cache size"):
            self.run_model(True, failure="wrong_slots", automatic=True)

    def test_preload_misses_are_not_decode_misses(self):
        full = self.run_model(True, resident=True)
        self.assertEqual(full["at_open"]["mtp"]["misses"], 32)
        self.assertEqual((full["mtp"]["misses"], full["ready_mtp"]), (0, 32))

    def test_incomplete_or_wrong_mode(self):
        for failure in ("ignores_off", "empty", "no_activity", "unfilled", "never_full", "duplicate", "resident_miss"):
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                self.run_model(failure != "ignores_off", failure, failure == "resident_miss")

    def test_backend(self):
        # Mock has every attribute, object() has no Metal symbol.
        for platform, lib, expected in (("darwin", Mock(), "metal"), ("darwin", object(), "simulated"),
                                        ("linux", Mock(), "simulated")):
            with patch.object(probe.sys, "platform", platform):
                self.assertEqual(probe.backend(lib), expected)

    def test_worker_ends_with_its_supervisor(self):
        with (patch.object(os, "getppid", side_effect=[7, 7, 1]), patch.object(probe.time, "sleep") as wait,
              patch.object(os, "_exit", side_effect=SystemExit) as end, self.assertRaises(SystemExit)):
            probe.follow(7)
        self.assertEqual(wait.call_count, 2)
        end.assert_called_once()


if __name__ == "__main__":
    unittest.main()
