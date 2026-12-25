"""Exercise the ABI probe, planner and macOS memory guard with no weights or device."""
import contextlib
from copy import deepcopy
import ctypes as ct
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import capacity_model as model
import capacity_probe as probe
import capacity_scan as scan
import prefill_bf16 as bf16
import run_decode_capacity as runner
import vm_quiet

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


def previous(report):
    old = deepcopy(report)
    old.pop(bf16.FIELD, None)
    for row in old["runs"]:
        row.get("measured", {}).pop(bf16.FIELD, None)
    old["schema_version"] = 3 if "arm" in report else 2
    for name in ("chip", "contexts", "capacities"):
        old.pop(name, None)
    return old


def legacy(report):
    """The schema 1 form of a scan: the same run by a probe that reported less of what it checked."""
    old = previous(report)
    old["schema_version"] = 1
    for row in old["runs"]:
        data = row["measured"]
        del data["slots_argument"], data["at_open"]["free_slots"], data["at_end"]
    return old


class ScanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "ckpt"
        fixture(self.root)
        self.out = Path(tmp.name) / "runs.json"
        self.argv = ["--lib", __file__, "--ckpt", str(self.root), "--ids", str(self.root / "ids"), "--json", str(self.out)]

    def invoke(self, *options, counters=None, memory=64 << 30, error="", malformed=False, mismatch=False,
               backend="metal", exit_code=1, during=None, alter=None, chip="Apple M5 Pro"):
        """Scan with fake workers. during(n) runs while the nth worker holds the model, alter(data) edits its report."""
        calls = []
        self.out.unlink(missing_ok=True)

        def launch(cmd, **kwargs):
            case = json.loads(cmd[-1])
            calls.append(case)
            enabled, slots = int(case["mtp"]), case["capacity"]
            ready_mtp = max(enabled, slots - case["layers"] * case["experts"])
            preloaded = slots if slots == case["total_slots"] else 0
            data = dict(positions=case["positions"], ready_main=slots - ready_mtp, ready_mtp=ready_mtp,
                        slots_argument=0 if case["expect_default"] else slots,
                        at_open=dict(ready_slots=preloaded, free_slots=slots - preloaded),
                        at_end=dict(ready_slots=slots, free_slots=0),
                        main=dict(hits=2, misses=0), mtp=dict(hits=enabled, misses=0),
                        continuation_sha256=("1" if mismatch == "continuation" and enabled else "0") * 64,
                        draft_rounds=enabled, verified_proposals=7 * enabled, process_peak_rss_bytes=777,
                        backend=backend, **bf16.fields(case))
            self.assertEqual(kwargs["env"].get(bf16.VARIABLE), bf16.settings(case).get(bf16.VARIABLE))
            if case["layer_prefill_bytes"]:
                data["prefill"] = dict(spans=8, span_capacity=4096, span_bytes=340000000,
                                       slots=slots, parallel_crc=enabled if mismatch == "crc" else 0)
            elif case["expect_default"] or memory == 48 << 30:
                data["prefill"] = dict(spans=0, span_capacity=0, span_bytes=0, slots=slots, parallel_crc=0)
            if alter:
                alter(data)
            proc = Mock(returncode=exit_code if error or exit_code < 0 else 0)

            def communicate(timeout=None):
                if during:
                    during(len(calls))
                return "{}" if malformed else json.dumps(data), error

            proc.communicate.side_effect = communicate
            proc.poll.return_value = proc.returncode
            return proc

        with (patch.object(runner, "output", side_effect=lambda cmd: str(memory) if cmd[-1] == "hw.memsize" else chip),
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

    def test_bf16_launch(self):
        lib = self.root / "library"
        lib.write_bytes(b"STBL_METAL_BF16_TILES")
        self.argv[1] = str(lib)
        with patch.dict(os.environ, STBL_METAL_BF16_TILES="1"):
            code, calls, report = self.invoke("--contexts", "4096", "--capacities", "4608", "--bf16-tiles", "0")
        self.assertEqual((code, len(calls)), (0, 2))
        self.assertIs(report[bf16.FIELD], False)
        for run in report["runs"]:
            self.assertIs(run["measured"][bf16.FIELD], False)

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
            (lambda r: r["runs"][1]["measured"].update(verified_proposals=1), "Metal measurements"),
            (lambda r: r["runs"][1]["measured"].update(draft_rounds=9, verified_proposals=28), "Metal measurements"),
            (lambda r: r["runs"][0]["measured"].update(draft_rounds=1, verified_proposals=7), "Metal measurements"),
            (lambda r: r.update(schema_version=3), "capacity scan"),
            (lambda r: r.update(expect_default=1), "selection mode"),
            (lambda r: r.pop("config_sha256"), "config hash"),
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

    def test_offline_cache_evidence(self):
        for option, wrong in (([], 0), (["--expect-default"], 5120)):
            _, _, report = self.invoke("--contexts", "32768", "--capacities", "5120", *option)
            report["platform"] = "darwin"
            scan.verify_pair(report, 32768, 5120, runner.growth)
            for index, change in itertools.product((0, 1), (
                    lambda data: data.update(slots_argument=wrong),
                    lambda data: data.update(slots_argument=4096),
                    lambda data: data["at_open"].update(ready_slots=5120),
                    lambda data: data["at_open"].update(ready_slots=5120, free_slots=0),
                    lambda data: data["at_open"].update(ready_slots=False),
                    lambda data: data["at_open"].update(free_slots=4096),
                    lambda data: data["at_end"].update(ready_slots=5119),
                    lambda data: data["at_end"].update(free_slots=1))):
                changed = deepcopy(report)
                change(changed["runs"][index]["measured"])
                with self.assertRaisesRegex(ValueError, "slots argument or cache inventory"):
                    scan.verify_pair(changed, 32768, 5120, runner.growth)
            for name in ("slots_argument", "at_open", "at_end"):
                changed = deepcopy(report)
                del changed["runs"][1]["measured"][name]
                with self.assertRaisesRegex(KeyError, name):
                    scan.verify_pair(changed, 32768, 5120, runner.growth)

    def test_preloaded_cache_evidence(self):
        # The capacity that holds every expert differs between the modes. Its
        # cache must already be full at open, for either selection mode. No
        # device selects this size yet, so give the default a stand-in policy.
        for option in ([], ["--expect-default"]):
            with patch.object(scan, "OTHER_SLOTS", 10496):
                code, _, report = self.invoke("--contexts", "16", "--capacities", "10496", *option)
            self.assertEqual(code, 0)
            self.assertEqual(report["runs"][1]["measured"]["at_open"], dict(ready_slots=10496, free_slots=0))
        code, _, report = self.invoke("--contexts", "16", "--capacities", "10496",
                                      alter=lambda data: data["at_open"].update(ready_slots=0, free_slots=10496))
        self.assertEqual((code, report["runs"][1]["status"]), (1, "invalid_result"))

    def test_legacy_report(self):
        _, _, report = self.invoke("--contexts", "32768", "--capacities", "5120")
        report["platform"] = "darwin"
        old = legacy(report)
        scan.verify_pair(old, 32768, 5120, runner.growth)
        # The first scans recorded neither a selection mode nor any hashes.
        for name in ("expect_default", "library_sha256", "config_sha256"):
            del old[name]
        scan.verify_pair(old, 32768, 5120, runner.growth)
        for change, reason in (
                (lambda r: r.update(expect_default=True), "automatic capacity is unverified"),
                (lambda r: r["runs"][0]["measured"]["at_open"].update(ready_slots=5120), "cache inventory"),
                (lambda r: r["runs"][1]["measured"].update(verified_proposals=1), "Metal measurements")):
            changed = deepcopy(old)
            change(changed)
            with self.assertRaisesRegex(ValueError, reason):
                scan.verify_pair(changed, 32768, 5120, runner.growth)

    def test_worker_evidence(self):
        # The supervisor applies the offline checks before it records a fit.
        for alter in (lambda data: data.update(slots_argument=144 - data["slots_argument"]),
                      lambda data: data.pop("slots_argument"),
                      lambda data: data["at_open"].update(ready_slots=144),
                      lambda data: data["at_open"].pop("free_slots"),
                      lambda data: data["at_end"].update(free_slots=1),
                      lambda data: data.pop("at_end"),
                      lambda data: data.update(draft_rounds=1, verified_proposals=1)):
            for option in ([], ["--expect-default"]):
                code, calls, report = self.invoke("--capacities", "144", *option, alter=alter)
                self.assertEqual((code, len(calls), report["runs"][0]["status"]), (1, 1, "invalid_result"))
                self.assertFalse(report["largest_fit"])

        def shorten(data):
            data["verified_proposals"] = min(data["verified_proposals"], 1)

        code, calls, report = self.invoke("--capacities", "144", alter=shorten)
        self.assertEqual((code, len(calls), report["runs"][1]["status"]), (1, 2, "invalid_result"))

    def test_draft_totals(self):
        # Enumerate every way to retain the last WIDTH positions, as the probe
        # does: verify what is left, then keep between one and all of it.
        possible = set()

        def retain(left, rounds, verified):
            if not left:
                possible.add((rounds, verified))
            for keep in range(1, left + 1):
                retain(left - keep, rounds + 1, verified + left - 1)

        retain(probe.WIDTH, 0, 0)
        accepted = {pair for pair in itertools.product(range(12), range(80)) if scan.check_drafts(*pair)}
        self.assertEqual(accepted, possible)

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
        code, calls, report = self.invoke("--contexts", "32768", "--capacities", "3840", "--expect-default", memory=48 << 30)
        self.assertEqual(code, 0)
        self.assertTrue(report["expect_default"])
        self.assertEqual([(c["capacity"], c["expect_default"]) for c in calls], [(3840, True)] * 2)
        report["platform"] = "darwin"
        scan.verify_pair(report, 32768, 3840, runner.growth)
        with self.assertRaisesRegex(ValueError, "off/on pair"):
            scan.verify_pair(report, 32768, 5120, runner.growth)
        # An explicit request for the default size gives the same cache, but
        # it says nothing about the policy that picks that size.
        _, _, explicit = self.invoke("--contexts", "32768", "--capacities", "3840", memory=48 << 30)
        explicit["platform"] = "darwin"
        scan.verify_pair(explicit, 32768, 3840, runner.growth)
        for changed in (dict(report, expect_default=False), dict(explicit, expect_default=True)):
            with self.assertRaisesRegex(ValueError, "slots argument"):
                scan.verify_pair(changed, 32768, 3840, runner.growth)
        with self.assertRaisesRegex(ValueError, "automatic capacity is unverified"):
            scan.verify_pair(legacy(report), 32768, 3840, runner.growth)
        with self.assertRaisesRegex(ValueError, "historical automatic"):
            scan.verify_pair(previous(report), 32768, 3840, runner.growth)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke("--contexts", "32768", "--capacities", "3840", "--expect-default", memory=48 << 30, chip="")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke("--capacities", "3840", "5120", "--expect-default")

    def test_layer_budget_and_actual_spans(self):
        args = ("--contexts", "32768", "--capacities", "4608")
        _, _, baseline = self.invoke(*args, "--plan-only")
        code, calls, report = self.invoke(*args, "--layer-prefill-bytes", str(384 << 20))
        self.assertEqual(code, 0)
        self.assertEqual([c["layer_prefill_bytes"] for c in calls], [384 << 20] * 2)
        for a, b in zip(baseline["runs"], report["runs"]):
            self.assertEqual(b["estimated_bytes"]["subtotal"] - a["estimated_bytes"]["subtotal"], 384 << 20)
        report["platform"] = "darwin"
        scan.verify_pair(report, 32768, 4608, runner.growth)
        for change in ({"spans": 0}, {"span_capacity": 4095}, {"span_bytes": 385 << 20},
                       {"slots": 4096}, {"parallel_crc": 1}):
            bad = deepcopy(report)
            bad["runs"][1]["measured"]["prefill"].update(change)
            with self.assertRaises(ValueError):
                scan.verify_pair(bad, 32768, 4608, runner.growth)
        for size in (0, -1, 1 << 64):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.invoke(*args, "--layer-prefill-bytes", str(size))
        bad = deepcopy(report)
        bad["runs"][0]["estimated_bytes"]["subtotal"] -= 384 << 20
        with self.assertRaisesRegex(ValueError, "inconsistent span budget"):
            scan.verify_pair(bad, 32768, 4608, runner.growth)
        code, _, mixed = self.invoke(*args, "--layer-prefill-bytes", str(384 << 20), mismatch="crc")
        self.assertEqual((code, mixed["runs"][1]["status"]), (1, "prefill_mismatch"))
        with self.assertRaisesRegex(ValueError, "missing Metal prefill statistics"):
            probe.validate_prefill(None, 4096, 4608, 384 << 20)
        self.assertEqual(self.invoke(*args, "--layer-prefill-bytes", "1")[2]["runs"][0]["status"], "invalid_result")

    def test_m5_default_policy(self):
        for context, slots in ((16384, 4608), (16385, 3840), (32768, 3840), (65536, 3840)):
            args = ("--contexts", str(context), "--capacities", str(slots), "--expect-default")
            code, calls, report = self.invoke(*args, memory=48 << 30)
            self.assertEqual(code, 0)
            self.assertEqual([(c["context"], c["mtp"]) for c in calls], [(context, False), (context, True)])
            self.assertEqual(report["schema_version"], 4)
            report["platform"] = "darwin"
            scan.verify_pair(report, context, slots, runner.growth)
            for change in (lambda d: d["prefill"].update(parallel_crc=1), lambda d: d.pop("prefill")):
                invalid = deepcopy(report)
                for row in invalid["runs"]:
                    change(row["measured"])
                with self.assertRaisesRegex(ValueError, "CRC policy"):
                    scan.verify_pair(invalid, context, slots, runner.growth)
                code, _, invalid = self.invoke(*args, memory=48 << 30, alter=change)
                self.assertEqual((code, invalid["runs"][0]["status"]), (1, "invalid_result"))
        # An older library may still open the old size for a zero argument.
        args = ("--contexts", "32768", "--capacities", "4096", "--expect-default")
        self.assertEqual(self.invoke(*args, memory=48 << 30)[0], 1)
        self.assertEqual(self.invoke(*args[:-1], memory=48 << 30)[0], 0)
        # Every other device keeps 5,120 slots, including an M5 Pro with more memory.
        for chip, memory in (("Other", 48 << 30), ("Apple M5 Pro", 64 << 30)):
            for slots, expected in ((5120, 0), (4608, 1), (3840, 1)):
                code, _, report = self.invoke("--contexts", "32768", "--capacities", str(slots), "--expect-default",
                                              memory=memory, chip=chip)
                status = "invalid_result" if expected else "fit"
                self.assertEqual((code, report["runs"][0]["status"]), (expected, status), (chip, slots))

    def test_edited_device_identity(self):
        # A changed chip or memory size must not turn a policy failure into an unchecked device.
        args = ("--contexts", "32768", "--capacities", "3840", "--expect-default")
        _, _, report = self.invoke(*args, memory=48 << 30)
        report["platform"] = "darwin"
        for change in (dict(chip="Other"), dict(chip="Apple M5 Pro "), dict(physical_bytes=64 << 30)):
            for edited in (dict(report, **change), dict(previous(report), physical_bytes=64 << 30)):
                with self.assertRaisesRegex(ValueError, "automatic capacity"):
                    scan.verify_pair(edited, 32768, 3840, runner.growth)

    def test_historical_policies(self):
        def recorded(context, slots, crc, memory=48 << 30):
            # The current policy refuses these sizes, so give the scan an explicit
            # request and then restore the zero argument of the older worker.
            _, _, report = self.invoke("--contexts", str(context), "--capacities", str(slots), memory=memory)
            report = previous(report)
            report.update(platform="darwin", expect_default=True)
            for row in report["runs"]:
                row["measured"]["slots_argument"] = 0
                row["measured"]["prefill"] = dict(spans=0, span_capacity=0, span_bytes=0, slots=slots, parallel_crc=crc)
            return report

        for context, slots, crc in ((16384, 5120, 1), (16384, 4608, 0), (16385, 4096, 0), (32768, 4096, 0)):
            scan.verify_pair(recorded(context, slots, crc), context, slots, runner.growth)
        for context, slots, crc in ((16384, 4608, 1), (16385, 4608, 0), (32768, 4096, 1), (32768, 3840, 0)):
            with self.assertRaisesRegex(ValueError, "historical automatic"):
                scan.verify_pair(recorded(context, slots, crc), context, slots, runner.growth)
        with self.assertRaisesRegex(ValueError, "historical automatic"):
            scan.verify_pair(recorded(32768, 4096, 0, 64 << 30), 32768, 4096, runner.growth)

    def test_long_sweep(self):
        code, calls, report = self.invoke("--contexts", "32768", "65536", "--capacities", "3840",
                                          "--expect-default", memory=48 << 30)
        self.assertEqual(code, 0)
        self.assertEqual([(c["positions"], c["context"], c["mtp"]) for c in calls],
                         [(n, n, mtp) for n in (32768, 65536) for mtp in (False, True)])
        self.assertEqual(report["largest_fit"]["65536"], {"mtp_off": 3840, "mtp_on": 3840})
        long = report["runs"][3]["estimated_bytes"]
        ring = long["ple_rings"] // 2
        self.assertEqual((long["main_qsa"] + long["main_gdn"] + ring, long["mtp_qsa"] + ring),
                         (1448727040, 138593792))
        report["platform"] = "darwin"
        for change in (lambda r: r["runs"].pop(), lambda r: r["contexts"].pop(),
                       lambda r: r["capacities"].append(4096), lambda r: r.update(schema_version=2),
                       lambda r: r["runs"][3].update(positions=32768),
                       lambda r: r["runs"][3]["measured"].update(slots_argument=3840),
                       lambda r: r["runs"][2]["measured"].update(positions=65535)):
            invalid = deepcopy(report)
            change(invalid)
            with self.assertRaises(ValueError):
                scan.verify_pair(invalid, 65536, 3840, runner.growth)

    def test_compare_prefill_scans(self):
        args = ("--contexts", "32768", "--capacities", "3840")
        budget = ("--layer-prefill-bytes", str(384 << 20))
        _, _, control = self.invoke(*args, "--expect-default", memory=48 << 30)
        _, _, layer = self.invoke(*args, "--expect-default", *budget, memory=48 << 30)
        control["platform"] = layer["platform"] = "darwin"
        baseline = self.out.with_name("control.json")
        baseline.write_text(json.dumps(control))
        self.out.write_text(json.dumps(layer))
        command = [sys.executable, "-B", Path(__file__).with_name("run_suite_session.py"), "check-capacity",
                   baseline, "--capacity", "3840", "--layer-report", self.out]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("8 spans", result.stdout)
        for key, value in (("library_sha256", "1" * 64), ("config_sha256", "2" * 64), ("ids_sha256", "3" * 64),
                           ("max_seconds", 3600)):
            with self.assertRaisesRegex(ValueError, key):
                scan.verify_comparison(control, {**layer, key: value}, 32768, 3840, runner.growth)
        # A mislabeled scan fails on its own. Two valid scans can still differ
        # in how they selected the same number of slots.
        with self.assertRaisesRegex(ValueError, "slots argument"):
            scan.verify_comparison(control, {**layer, "expect_default": False}, 32768, 3840, runner.growth)
        _, _, explicit = self.invoke(*args, *budget, memory=48 << 30)
        explicit["platform"] = "darwin"
        scan.verify_pair(explicit, 32768, 3840, runner.growth)
        with self.assertRaisesRegex(ValueError, "expect_default"):
            scan.verify_comparison(control, explicit, 32768, 3840, runner.growth)
        for row in layer["runs"]:
            row["measured"]["continuation_sha256"] = "4" * 64
        with self.assertRaisesRegex(ValueError, "continuations differ"):
            scan.verify_comparison(control, layer, 32768, 3840, runner.growth)
        for row in control["runs"]:
            row["measured"]["prefill"]["parallel_crc"] = 1
        with self.assertRaisesRegex(ValueError, "CRC policy"):
            scan.verify_comparison(control, layer, 32768, 3840, runner.growth)

    def test_simulated_backend_is_not_a_fit(self):
        code, calls, report = self.invoke("--capacities", "144", backend="simulated")
        self.assertEqual((code, len(calls), report["largest_fit"]), (0, 8, {}))
        self.assertTrue(all(r["status"] == "simulated" and r["fits"] is None for r in report["runs"]))
        code, calls, report = self.invoke("--capacities", "144", backend="simulated", mismatch="continuation")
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

    def test_open_notice_is_not_an_error(self):
        # The M5 Pro library writes this line at every open, also for a worker the supervisor then stops.
        notice = "stbl: uncached weight staging, 4096 expert slots, ctx 32768\n"
        for more, error in (("", "probe exit -9"), ("context full", "context full")):
            _, _, report = self.invoke("--capacities", "144", error=notice + more, exit_code=-9)
            self.assertEqual(report["runs"][0]["error"], error)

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
        code, calls, report = self.invoke("--capacities", "144", mismatch="continuation")
        self.assertEqual((code, len(calls), report["runs"][1]["status"]), (1, 2, "continuation_mismatch"))

    def test_vm_preflight_restarts(self):
        baseline = dict(QUIET, pageouts=7)
        for field in ("compressions", "swapins", "swapouts", "swap_used_mb", "pageouts", "pressure_level"):
            with self.subTest(field=field), patch.object(vm_quiet.time, "sleep"), \
                    patch.object(vm_quiet.time, "monotonic", side_effect=[0, *(t for t in (0, 5, 10, 15, 20) for _ in range(2))]):
                changed = {**baseline, field: baseline[field] + 1}
                read = Mock(side_effect=[baseline, changed, baseline, baseline, baseline])
                result = vm_quiet.wait_for_vm_quiet(read, 10)
                self.assertEqual((result["samples"], result["stable_seconds"], result["waited_seconds"]), (5, 10, 20))

    def test_vm_preflight_ignores_slow_samples(self):
        # The counters were read at 0 and 5. A sample that returns 12 seconds
        # later says nothing about those seconds.
        now, reads = [0], []

        def read(pressure):
            reads.append(now[0])
            now[0] += 12 if len(reads) == 2 else 0
            return dict(QUIET, pageouts=0)

        def sleep(seconds):
            now[0] += seconds

        with patch.object(vm_quiet.time, "sleep", side_effect=sleep), \
                patch.object(vm_quiet.time, "monotonic", side_effect=lambda: now[0]):
            result = vm_quiet.wait_for_vm_quiet(read, 15)
        self.assertEqual((reads, result["stable_seconds"], result["waited_seconds"]), ([0, 5, 22], 22, 22))

    def test_vm_preflight_refuses_launch(self):
        for counters in ([QUIET], [dict(QUIET, pageouts=0, pressure_level=2)] * 2):
            with patch.object(vm_quiet.time, "sleep"), patch.object(vm_quiet.time, "monotonic", side_effect=[0, 0, 0, 600, 600]):
                code, calls, report = self.invoke("--capacities", "144", "--vm-quiet-seconds", "5", counters=counters)
            first, second = report["runs"][:2]
            self.assertEqual((code, calls, first["status"], first["fits"], second["status"]),
                             (1, [], "vm_not_quiet", None, "aborted"))

    def test_vm_preflight_does_not_hide_swap(self):
        quiet = dict(QUIET, pageouts=0)
        with patch.object(vm_quiet.time, "sleep"), patch.object(vm_quiet.time, "monotonic", side_effect=[0, 0, 0, 5, 5, 6, 6, 7]):
            code, calls, report = self.invoke("--capacities", "144", "--vm-quiet-seconds", "5",
                                              counters=[quiet, quiet, quiet, dict(quiet, swapins=4)])
        first = report["runs"][0]
        self.assertEqual(first["vm_preflight"]["stable_seconds"], 5)
        self.assertEqual((code, len(calls), first["status"], first["fits"]), (1, 1, "swap", False))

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
                    bf16_tiles_requested=None, slots_argument=128, at_open=dict(ready_slots=0, free_slots=128),
                    at_end=dict(ready_slots=128, free_slots=0), ready_main=128, ready_mtp=0, draft_rounds=0,
                    verified_proposals=0, continuation_sha256="0" * 64, backend="metal")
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
                    ["--contexts", "0"], ["--contexts", "65537"], ["--args=--draft"], ["--max-seconds", "nan"],
                    ["--warm-seconds", "-1"]):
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
        lib.stbl_metal_prefill_stats = None  # old libraries support only the uninstrumented control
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
        experiments = tuple("STBL_METAL_PREFILL_" + name for name in (
            "BATCH_SWIGLU", "PIPELINE", "FUSED_REDUCE", "DIRECT_SPAN", "SPAN_CAP", "SHORT_TAIL",
            "COALESCE_REDUCE", "TRACE_FILE"))
        with (patch.dict(os.environ, dict.fromkeys(experiments, "1"), STBL_DSPARK=str(int(not mtp))),
              patch.object(ct, "CDLL", return_value=lib),
              patch.object(probe.time, "sleep", side_effect=lambda seconds: holds.append((seconds, pos)))):
            try:
                result = probe.probe("mock", "ckpt", [0, 1], case)
            finally:
                lib.stbl_close.assert_called_once_with(123)
            self.assertEqual(os.environ["STBL_DSPARK"], str(int(mtp)))
            self.assertEqual(os.environ["STBL_METAL_PREFETCH_FILL"], "1")
            for key in experiments:
                self.assertIsNone(os.environ.get(key), key)
            self.assertEqual(lib.stbl_open.call_args.args[1:3], (4096, 0 if automatic else slots))
            self.assertEqual(result["slots_argument"], lib.stbl_open.call_args.args[2])
            preloaded = slots if resident else 0
            opened = result["at_open"]
            self.assertEqual((opened["ready_slots"], opened["free_slots"]), (preloaded, slots - preloaded))
            self.assertEqual(result["at_end"], dict(ready_slots=slots, free_slots=0))
            # What the real worker reports must pass the supervisor's checks.
            row = dict(case, cache=dict(total_slots=case["total_slots"], main_slots=64, mtp_slots=32 * mtp))
            self.assertTrue(scan.check_cache(row, result, automatic))
            self.assertFalse(scan.check_cache(row, result, not automatic))
            self.assertTrue(scan.check_result(row, dict(result, backend="simulated")))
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
        self.run_model(True, resident=True, automatic=True)
        with self.assertRaisesRegex(ValueError, "unexpected cache size.*: 73 free and 0 ready, expected 72 slots"):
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
