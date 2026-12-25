"""Exercise cross-build evidence checks with synthetic data and no engine or device."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_prefill_cross_build as checker
import prefill_cross_build as runner
import run_suite_session as suite
from test_prefill_hybrid_abba import Archive, EMPTY, HASH, HOST, clocks, copy_samples, health, retime


def samples(row):
    return row["calls"][0], row["first"], row["steady"]


def rebase(row):
    """Rebuild the cumulative snapshots after a change to any interval's counters."""
    previous = row["calls"][0]["before"]
    for part in samples(row):
        part["before"] = previous
        previous = part["after"] = {k: [x + y for x, y in zip(previous[k], delta)] for k, delta in part["delta"].items()}


class Capture(Archive):
    """Reuse the hybrid test's counter snapshots, worker clocks and file seals, with one call per side."""

    def __init__(self, serial=1, fixture=False, mtp="off", context=8192, capacity=0, policies=(2, 2)):
        super().__init__(serial, fixture=fixture)
        if fixture:
            context, capacity = 22, 80
        cfg = runner.config(context, capacity, mtp, fixture)
        if capacity:
            policies = (None, None)
        self.m.pop("skipped")
        self.m.update(schema=runner.SCHEMA, config=cfg, policies=dict(zip("AB", policies)),
                      arms={side: [dict(path="chunked", positions=len(self.ids))] for side in "AB"})
        builds = {}
        for side in "AB":
            builds[side] = dict(deepcopy(self.m["build"]), revision=None if fixture else side.lower() * 40,
                                api=HASH, stream=HASH, cache=HASH, layer=HASH,
                                **{k: suite.digest(side + k) for k in ("root", "shader_root", "library_path", "library")})
        builds["B"]["shaders"]["kernels.metal"] = EMPTY
        self.m.update(build=builds, jobs=runner.schedule(builds, mtp))
        self.rows, self.attempts = [], []
        for i, job in enumerate(self.m["jobs"]):
            side, drafts = job["side"], job["mtp"]
            start = (serial * 1000 + i) * 302
            self.opened.update(slots=capacity or (4608 if context <= 16384 else 4096))
            row = dict(seq=i, job=job.copy(), pid=i + 10, arm=job["arm"], mtp=drafts, input=self.m["input"]["sha256"],
                       launch=runner.launch(cfg, drafts, fixture), backend="simulated" if fixture else "metal",
                       build=job["build"], shader_root=builds[side]["shader_root"], slots_argument=capacity,
                       opened=self.opened.copy(), ready=0, free=self.opened["slots"], peak_rss_bytes=1024,
                       open_start=start + 62, open_end=start + 64, open_seconds=2, **clocks(start + 61, start + 300))
            if not fixture:
                row["prefetch"] = dict(reads=0, early_hits=0, late_hits=0, cancelled=0)
            if job["arm"] == "parity":
                # A legitimate MTP price difference changes both images but no logit or confidence bit.
                image = suite.digest([serial, side]) if drafts else HASH
                calls = self.calls(side, drafts)
                more = dict(drafts=[1] * (7 * drafts), confidence=HASH if drafts else EMPTY,
                            continued=image, steps=[[1, HASH], [1, HASH]])
                passes = [dict(arm=side, calls=deepcopy(calls), restored=r, state=image if r else None,
                               **deepcopy(more)) for r in (False, True)]
                row.update(calls={side: calls}, passes=passes, fault=None,
                           output=dict(pos=len(self.ids), logits=HASH, state=image, token=1, **more))
            else:
                self.cold(row)
                for j, part in enumerate(samples(row)):
                    # Five timers advance on a device. Exact binary fractions keep them distinct and additive.
                    unit = ((serial * 1000 + i) * 3 + j) / 2**20
                    part["delta"]["seconds"] = [0, .125 + unit, 0, .25 + unit, .5 + unit, 1 + unit, 0, .0625 + unit, 0]
                rebase(row)
            self.rows.append(row)
            self.attempts.append(dict(seq=i, job=job.copy(), host_before=HOST.copy(), host_after=HOST.copy(),
                                      busy_after=0, health=dict(health(), waited_for_quiet_seconds=61, seconds=240),
                                      **clocks(start, start + 301)))
        del self.m["arms"]

    def rebind(self):
        """Carry a modified build through all worker references, even if it is the wrong one."""
        for job, row, attempt in zip(self.m["jobs"], self.rows, self.attempts):
            build = self.m["build"][job["side"]]
            job["build"] = suite.digest(build)
            row.update(build=job["build"], job=job.copy(), shader_root=build["shader_root"])
            attempt.update(job=job.copy())

    def cache(self, side, slots, crc):
        for row in self.rows:
            if row["job"]["side"] != side:
                continue
            row["free"] = slots
            row["opened"].update(slots=slots, parallel_crc=crc)
            if row["arm"] == "parity":
                records = [row["calls"][side], *(p["calls"] for p in row["passes"])]
            else:
                records = [row["calls"]]
            for calls in records:
                calls[0]["stats"] = row["opened"].copy()


class CrossBuild(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.first, self.repeat = (Path(temp.name) / name for name in ("first", "repeat"))

    def reject(self, archive, status="failed", reason=""):
        result = checker.report(archive.write(self.first))
        self.assertEqual(result["status"], status, result.get("reason"))
        self.assertEqual(result["groups"], [])
        self.assertIn(reason, result.get("reason", ""))

    def test_matched_arms_and_pins(self):
        a, b = Capture(mtp="both"), Capture(2, mtp="both")
        a.write(self.first)
        b.write(self.repeat)
        self.assertEqual(checker.check(self.first)["status"], "single")
        result = checker.check(self.first, self.repeat, require_timing=True, revision_a="a" * 40, revision_b="b" * 40,
                               library_b=a.m["build"]["B"]["library"], build_a=suite.digest(a.m["build"]["A"]),
                               input_sha256=a.m["input"]["file_sha256"])
        self.assertEqual(result["status"], "no_regression_detected")
        self.assertFalse(result["default_qualified"])
        self.assertEqual(len(result["coverage"]["native_cases"]), 2)
        self.assertEqual(len(result["coverage"]["missing_repeated_cases"]), 12)
        self.assertEqual([g["mtp"] for g in result["groups"]], [False, True])
        for group in result["groups"]:
            self.assertEqual("".join(r["arm"] for r in group["runs"]), "ABBAABBA")
            self.assertEqual(list(group["comparisons"]), ["first ABBA", "repeat ABBA", "pooled"])
            self.assertEqual(group["comparisons"]["pooled"]["steady"]["retained_tokens"], 128)
        for key in ("revision_a", "revision_b", "library_a", "library_b", "input_sha256", "build_a", "build_b"):
            with self.assertRaises(ValueError):
                checker.check(self.first, self.repeat, **{key: EMPTY})

    def test_distinct_builds_and_one_checkpoint(self):
        a = Capture()
        a.m["build"]["A"]["shaders"]["kernels_bf16_tiles.metal"] = HASH
        a.m["build"]["B"]["shaders"].pop("kernels_bf16_tiles.metal", None)
        a.rebind()
        self.reject(a, reason="BF16")
        for key in ("revision", "root", "shader_root", "library_path", "library"):
            a = Capture()
            a.m["build"]["B"][key] = a.m["build"]["A"][key]
            a.rebind()
            self.reject(a, reason="same")
        for key in ("checkpoint", "tokenizer", "f11", "f11res"):
            a = Capture()
            if key == "checkpoint":
                a.m["build"]["B"][key]["model_metadata_sha256"] = EMPTY
            else:
                a.m["build"]["B"][key] = EMPTY
            a.rebind()
            self.reject(a, reason="different")
        a = Capture()
        del a.m["build"]["A"]["shaders"]["kernels.metal"]
        a.rebind()
        self.reject(a, reason="shader")

    def test_relabelled_repeats_and_drift(self):
        a = Capture()
        a.write(self.first)
        with self.assertRaisesRegex(ValueError, "reused session"):
            checker.check(self.first, self.first)
        for change in (
            lambda b: b.m.update(compiler="changed"), lambda b: b.m["policies"].update(B=3),
            lambda b: b.m["build"]["A"].update(revision="c" * 40),
            lambda b: b.m["build"]["B"]["shaders"].update({"kernels.metal": HASH}),
            lambda b: b.m["build"]["B"].update(library=EMPTY), lambda b: b.m["input"].update(tokenizer_version="new"),
            lambda b: b.m["host"].update(machine="other"), lambda b: b.m["build"]["A"].update(root=EMPTY),
        ):
            b = Capture(2)
            change(b)
            b.rebind()
            for attempt in b.attempts:
                attempt.update(host_before=b.m["host"], host_after=b.m["host"])
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                checker.check(self.first, b.write(self.repeat))
        b = Capture()
        b.m["session"] = "e" * 32
        with self.assertRaisesRegex(ValueError, "duplicate timing"):
            checker.check(self.first, b.write(self.repeat))

    def test_cache_policies(self):
        for context, policy, slots, crc in (
            (16384, 1, 5120, 1), (16384, 3, 4608, 0), (16385, 3, 3840, 0), (32768, 2, 4096, 0),
        ):
            a = Capture(context=context, policies=(policy, policy))
            for side in "AB":
                a.cache(side, slots, crc)
            self.assertEqual(checker.check(a.write(self.first))["status"], "single")
        a = Capture(context=32768, policies=(2, 3))
        a.cache("B", 3840, 0)
        self.reject(a, "ineligible")
        self.assertEqual(checker.check(self.first)["cache"]["reasons"], ["different effective slots"])
        a = Capture()
        a.cache("B", 4608, 1)
        self.reject(a, "ineligible")
        cache = checker.check(self.first)["cache"]
        self.assertIn("different effective parallel_crc", cache["reasons"])
        self.assertEqual(cache["matching_versions"], dict(A=[2, 3], B=[]))
        a = Capture(capacity=3840, context=32768)
        b = Capture(2, capacity=3840, context=32768)
        result = checker.check(a.write(self.first), b.write(self.repeat))
        self.assertEqual((result["status"], result["cache"]["mode"]), ("no_regression_detected", "fixed"))
        # A fixed capacity leaves the default case of the same length and context open.
        a.m["input"]["count"] = 8192
        self.assertEqual(len(checker.coverage(a.m, result["groups"], True)["missing_repeated_cases"]), 12)
        a = Capture(capacity=3840, context=32768)
        a.cache("A", 4096, 0)
        self.reject(a, "ineligible")
        a.m["policies"]["B"] = 3
        self.reject(a)
        a = Capture(context=32768, policies=(3, 3))
        self.reject(a, "ineligible")  # Both opens are wrong even though their cache settings agree.

    def test_policies_that_open_the_same_cache(self):
        for context, policies, slots, matching in ((8192, (2, 3), 4608, [2, 3]), (32768, (1, 2), 4096, [1, 2]),
                                                   (32768, (3, 3), 3840, [3]), (8192, (1, 1), 5120, [1])):
            a = Capture(context=context, policies=policies)
            for side in "AB":
                a.cache(side, slots, int(slots == 5120))
            result = checker.check(a.write(self.first))
            self.assertEqual(result["status"], "single")
            self.assertEqual(result["cache"]["matching_versions"], dict(A=matching, B=matching))
        a = Capture(capacity=3840, context=32768)
        self.assertEqual(checker.check(a.write(self.first))["cache"]["matching_versions"], dict(A=[], B=[]))

    def test_other_devices_and_fixed_crc(self):
        for chip, parallel in (("Apple M5 Pro", 1), ("Apple M5 Max", 0)):
            host = dict(chip=chip, memory_bytes=64 << 30)
            for fixed in (0, 2048, 3840):
                with self.subTest(chip=chip, fixed=fixed):
                    manifest = dict(host=host, config=dict(context=32768, capacity=fixed),
                                    policies=dict.fromkeys("AB", None if fixed else 3))
                    stats = dict(slots=fixed or 5120, parallel_crc=0 if fixed == 3840 else parallel)
                    cache = checker.policy(manifest, dict.fromkeys("AB", stats))
                    self.assertEqual(cache["reasons"], [])
                    self.assertEqual(cache["matching_versions"], dict.fromkeys("AB", [] if fixed else [1, 2, 3]))

    def test_veto_by_window_by_session_and_pooled(self):
        for name, seconds, expected in (
            ("first", [10, 11, 11, 10, 24, 24, 24, 24], ["first ABBA first"]),
            ("steady", [24, 24, 24, 24, 10, 11, 11, 10], ["repeat ABBA steady"]),
            ("steady", [21, 14, 27, 11, 21, 29, 20, 10], ["pooled steady"]),
        ):
            a, b = Capture(mtp="both"), Capture(2, mtp="both")
            for row, t in zip(a.rows[8:] + b.rows[8:], seconds, strict=True):
                retime(row, name, t)
            result = checker.check(a.write(self.first), b.write(self.repeat))
            self.assertEqual(result["status"], "regression")
            self.assertEqual([g["decode_regressions"] for g in result["groups"]], [[], expected])
        a = Capture()
        for row in a.rows[3:5]:
            row.update(prefill_seconds=101, prefill_wall_seconds=101, open_to_token_seconds=105)
            row["calls"][0]["seconds"] += 1
            row["calls"][0]["end"] += 1
        result = checker.check(a.write(self.first.parent / "prefill"))
        self.assertEqual(result["status"], "regression")
        self.assertEqual(result["groups"][0]["prefill_regressions"], ["first ABBA"])

    def test_rebased_windows(self):
        for cross in (False, True):
            a, b = Capture(), Capture(2)
            source, row = (a if cross else b).rows[2], b.rows[3]
            row["first"]["delta"] = deepcopy(source["steady"]["delta"])
            rebase(row)
            retime(row, "first", 11)
            with self.assertRaisesRegex(ValueError, "duplicate decode window"):
                checker.check(a.write(self.first), b.write(self.repeat))

    def test_equal_to_noise_and_partial_coverage(self):
        a = Capture()
        # The paired median slowdown and the within-B range divided by the median are both 1/2.
        for row, t in zip(a.rows[2:], (8, 9, 15, 8), strict=True):
            retime(row, "first", t)
        result = checker.check(a.write(self.first))
        self.assertEqual(result["status"], "single")
        stats = result["groups"][0]["comparisons"]["first ABBA"]["first"]
        self.assertEqual(stats["median_slowdown"], stats["noise"])
        self.assertFalse(stats["regression"])
        a.m["input"]["count"] = 4096
        coverage = checker.coverage(a.m, result["groups"], True)
        self.assertEqual(len(coverage["missing_repeated_cases"]), 11)
        self.assertNotIn(coverage["native_cases"][0], coverage["missing_repeated_cases"])

    def test_reused_prefill_without_decode(self):
        a = Capture()
        source, row = a.rows[2:4]
        row["calls"] = deepcopy(source["calls"])
        shift = row["open_start"] - source["open_start"]
        for key in ("start", "end"):
            row["calls"][0][key] += shift
        rebase(row)
        self.reject(a, reason="prefill in worker 3 repeats prefill in worker 2")

    def test_edited_copies(self):
        def miss(delta):
            delta["main"][0] -= 1
            delta["main"][1] += 1

        def timers(delta):
            for i in (3, 5):
                delta["seconds"][i] += 1 / 1024

        for edit in (miss, timers):
            for name in ("calls", "first", "steady"):
                a = Capture()
                source, row = ((r["calls"][0] if name == "calls" else r[name])["delta"] for r in a.rows[2:4])
                row.update(deepcopy(source))
                edit(row)
                rebase(a.rows[3])
                with self.subTest(edit=edit.__name__, name=name):
                    self.reject(a, reason="duplicate measurement")
            # A new session ID, new clocks and one edit per interval do not make an independent repeat.
            a, b = Capture(mtp="both"), Capture(2, mtp="both")
            for source, row in zip(a.rows, b.rows):
                if row["arm"] != "parity":
                    copy_samples(source, row)
                    for part in samples(row):
                        edit(part["delta"])
                    rebase(row)
            self.assertEqual(checker.check(b.write(self.repeat))["status"], "single")
            with self.assertRaisesRegex(ValueError, "duplicate measurement, repeat prefill in worker 2"):
                checker.check(a.write(self.first), self.repeat)

    def test_counters_can_repeat(self):
        # Identical hits, misses and one coarse timer are plausible in honest runs.
        a = Capture()
        for part, source in zip(samples(a.rows[3]), samples(a.rows[2])):
            part["delta"].update(main=source["delta"]["main"].copy())
            part["delta"]["seconds"][1:4:2] = source["delta"]["seconds"][1:4:2]
        rebase(a.rows[3])
        self.assertEqual(checker.check(a.write(self.first))["status"], "single")

    def test_mtp_and_continuation(self):
        for key, value in (("steps", [[1, HASH], [1, EMPTY]]), ("drafts", [2] * 7), ("confidence", EMPTY)):
            a = Capture(mtp="on")
            # Both passes still agree locally. Only the cross-build comparison can detect the change.
            for record in [a.rows[1]["output"], *a.rows[1]["passes"]]:
                record[key] = value
            self.reject(a)
        for change in (
            lambda r: r["passes"].pop(), lambda r: r["passes"][0].update(continued=EMPTY),
            lambda r: r["passes"][1].update(state=EMPTY), lambda r: r["output"].update(token=2),
            lambda r: r["output"].update(logits=EMPTY), lambda r: r["calls"]["B"][0].update(offset=1),
        ):
            a = Capture(mtp="on")
            change(a.rows[1])
            self.reject(a)
        a = Capture(mtp="on")
        row = a.rows[2]["steady"]
        row["draft_lookups"] -= 1
        row["delta"]["draft"][0] -= 1
        row["after"]["draft"][0] -= 1
        self.reject(a, reason="fixed draft count")

    def test_corrupt_workers(self):
        for change in (
            lambda r: r.update(pid=11), lambda r: r.update(ready=1), lambda r: r.update(build=EMPTY),
            lambda r: r.update(shader_root=EMPTY), lambda r: r.update(backend="simulated"),
            lambda r: r.update(slots_argument=4608), lambda r: r["opened"].update(parallel_crc=1),
            lambda r: r["job"].update(side="A"), lambda r: r.update(mtp=0), lambda r: r.update(synthetic=True),
            lambda r: r["launch"].update(STBL_METAL_PREFILL_FAST_PLAN="1"),
            lambda r: r["launch"].pop("STBL_METAL_PREFILL_BATCH_LOOKUP"), lambda r: r["prefetch"].update(reads=1),
            lambda r: r["calls"][0].update(logits=EMPTY), lambda r: r["calls"][0].update(path="layer"),
            lambda r: r["calls"][0]["stats"].update(spans=1), lambda r: r["first"]["tokens"].pop(),
            lambda r: r["first"].update(next=2), lambda r: r["steady"]["tokens"].__setitem__(50, 2),
            lambda r: r["steady"].update(next=2), lambda r: r["steady"]["delta"]["seconds"].reverse(),
            lambda r: r["steady"].update(seconds=12), lambda r: r.update(open_to_token_seconds=0),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                a = Capture()
                change(a.rows[3])
                self.reject(a)

    def test_host_flags_and_partial_attempts(self):
        for change in (
            lambda r: r.update(refused="busy"), lambda r: r["host_after"].update(local_changes=True),
            lambda r: r["host_before"].update(processes_listed=False), lambda r: r.update(busy_after=1),
            lambda r: r["health"].update(power_at_end="battery"), lambda r: r["health"].update(thermal_warning=True),
            lambda r: r["health"]["vm_preflight"].update(stable_seconds=59),
            lambda r: r["health"]["memory"][-1].update(compressions=4),
            lambda r: r.update(finished_ns=r["finished_ns"] + 10**10),
        ):
            a = Capture()
            change(a.attempts[-1])
            self.reject(a, "contaminated")
        a = Capture()
        a.attempts[-1]["health"]["exit"] = 1
        self.reject(a)
        a.attempts[-1].pop("health")
        self.reject(a, "incomplete")
        a.attempts.pop()
        self.reject(a, "incomplete")

    def test_archive_integrity_and_fixture_boundary(self):
        a = Capture()
        for name in ("manifest.json", "000.log", "002.json", "ids.json", "input.ids", "attempts.json"):
            path = a.write(self.first) / name
            path.write_bytes(path.read_bytes() + b" ")
            self.assertEqual(checker.report(self.first)["groups"], [])
        a.write(self.first)
        (self.first / "complete.json").unlink()
        self.assertEqual(checker.report(self.first)["status"], "incomplete")
        a.m["jobs"].reverse()
        self.reject(a)
        fixture = Capture(fixture=True)
        self.reject(fixture, "diagnostic")
        self.assertEqual(checker.check(self.first)["coverage"]["native_cases"], [])
        self.assertEqual(checker.report(self.first, require_timing=True)["status"], "failed")
        with self.assertRaises(ValueError):
            checker.check(self.first, Capture(2).write(self.repeat))

    def test_environment_and_refusal(self):
        inherited = dict(STBL_DUMP="file", DYLD_INSERT_LIBRARIES="file", SUITE_NOSPEC="1", METAL_DEBUG="1",
                         LD_PRELOAD="file", PYTHONPATH="file", MOCK_KERNEL_SHA="1", MTL_DEBUG_LAYER="1")
        with patch.dict(os.environ, inherited):
            env = runner.environment(self.first, runner.config(8192, 0, "off", False), False, False)
        self.assertFalse(set(env).intersection(inherited))
        self.assertEqual(env["STBL_METAL_ROOT"], str(self.first / "stbl"))
        self.assertEqual(env["STBL_METAL_LAYER_PREFILL"], "0")
        self.assertEqual(env["STBL_METAL_PREFILL_BATCH_LOOKUP"], "0")
        a = Capture()
        args = unittest.mock.Mock(out=self.first, source="prose", paths={"A": (self.first, self.first / "lib")})
        with (patch.object(runner, "prepare", a.prepare), patch.object(suite, "measured", side_effect=suite.Refused("busy")),
              redirect_stdout(StringIO()), self.assertRaises(suite.Refused)):
            runner.capture(args, object())
        self.assertEqual(suite.load(self.first / "attempts.json")[0]["refused"], "busy")
        self.assertFalse((self.first / "complete.json").exists())
        self.assertEqual(checker.report(self.first)["status"], "contaminated")

    def test_fingerprint_uses_the_selected_tree(self):
        root = self.first.resolve()
        lib = root / suite.METAL
        ckpt = self.repeat
        files = [lib, *(ckpt / f for f in ("config.json", "tokenizer.json")),
                 Path(str(ckpt) + ".f11") / "f11.manifest", Path(str(ckpt) + ".f11res") / "res.manifest",
                 *(root / "stbl/metal" / f for f in ("engine/Makefile", "engine/stbl_api.cpp", "compute/dispatcher.mm",
                                                    "compute/kernels.metal", "cache/expert_cache.cpp")),
                 *(root / "stbl/models/qwen4_moe/metal" / f for f in ("expert_stream.h", "layer_prefill.cpp"))]
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"uint32_t readers = 8;" if path.name == "expert_stream.h" else b"")
        lib.write_bytes(b"STBL_METAL_LAYER_PREFILL")
        with (patch.object(suite, "output", return_value=str(root)), patch.object(suite, "revision", return_value="a" * 40),
              patch.object(suite, "local_changes", return_value=False) as dirty):
            build = runner.fingerprint(root, lib, ckpt, False)
            self.assertEqual(build["shaders"], {"kernels.metal": EMPTY})
            self.assertEqual(build["root"], suite.digest(str(root)))
            self.assertEqual(build["library"], suite.sha256_file(lib))
            with self.assertRaisesRegex(ValueError, "belong"):
                runner.fingerprint(root, ckpt / "config.json", ckpt, False)
            dirty.return_value = True
            with self.assertRaisesRegex(ValueError, "clean"):
                runner.fingerprint(root, lib, ckpt, False)
            dirty.return_value = False
            for marker in (b"STBL_METAL_PREFILL_TRACE_FILE", b"STBL_METAL_ANY_SHAPE"):
                lib.write_bytes(b"STBL_METAL_LAYER_PREFILL " + marker)
                with self.assertRaisesRegex(ValueError, "ordinary"):
                    runner.fingerprint(root, lib, ckpt, False)
            # The baseline has one prefill option and the candidate has two. Neither accepts the other's library.
            model = root / "stbl/models/qwen4_moe/metal"
            old, new = b"STBL_METAL_PREFILL_PIPELINE\0", b"STBL_METAL_PREFILL_FAST_PLAN\0"
            (model / "layer_prefill.cpp").write_bytes(b'getenv("STBL_METAL_PREFILL_PIPELINE")')
            (model / "prefill_trace.h").write_bytes(b'getenv("STBL_METAL_PREFILL_TRACE_FILE")')
            for names, header, good in ((old, b"", True), (old + new, b"", False), (b"", b"", False),
                                        (old + new, b'getenv("STBL_METAL_PREFILL_FAST_PLAN")', True),
                                        (old, b'getenv("STBL_METAL_PREFILL_FAST_PLAN")', False)):
                (model / "prefill_fast_plan.h").write_bytes(header)
                lib.write_bytes(b"STBL_METAL_LAYER_PREFILL\0" + names)
                if good:
                    self.assertEqual(runner.fingerprint(root, lib, ckpt, False)["library"], suite.sha256_file(lib))
                else:
                    with self.assertRaisesRegex(ValueError, "own checkout"):
                        runner.fingerprint(root, lib, ckpt, False)

    def test_native_supervision(self):
        self.supervise()
        self.assertEqual(checker.check(self.first)["status"], "single")

    def test_idle_build_drift_stops_capture(self):
        with self.assertRaisesRegex(ValueError, "wrong library for B"):
            self.supervise(drift=True)
        attempted, = suite.load(self.first / "attempts.json")
        self.assertEqual(attempted["health"]["exit"], 0)
        self.assertIn("wrong library for B", attempted["refused"])
        self.assertFalse((self.first / "complete.json").exists())

    def supervise(self, drift=False):
        a = Capture()
        ids = self.first.with_suffix(".ids")
        ids.write_bytes(a.raw)
        roots = {side: (self.first.parent / side).resolve() for side in "AB"}
        args = ["capture", "--source", "prose", "--ckpt", "ckpt", "--ids", str(ids), "--out", str(self.first),
                "--context", "8192", "--mtp", "off", "--compiler", "test", "--policy-a", "2", "--policy-b", "2"]
        for side, root in roots.items():
            build = a.m["build"][side]
            args.extend([f"--root-{side.lower()}", str(root), f"--revision-{side.lower()}", build["revision"],
                         f"--library-{side.lower()}", build["library"]])
        launched = []

        def fingerprint(root, lib, ckpt, fixture):
            self.assertFalse(fixture)
            self.assertEqual(lib, root / suite.METAL)
            entry = a.m["build"][root.name]
            return dict(entry, library=EMPTY) if drift and launched and root.name == "B" else entry

        def measure(options, cmd, env, log, ready, lock):
            self.assertIs(lock, shared.return_value.__enter__.return_value)
            self.assertEqual((options.quiet_seconds, options.vm_quiet_seconds), (600, 60))
            self.assertFalse(options.allow_busy or options.allow_changes or options.allow_battery)
            ready()
            i = int(cmd[-2])
            job = suite.load(options.out / "attempts.json")[-1]
            self.assertEqual(job["job"], a.m["jobs"][i])
            side = job["job"]["side"]
            root = roots[side]
            self.assertEqual((Path(cmd[-6]), Path(cmd[-5])), (root, root / suite.METAL))
            self.assertEqual(env["STBL_METAL_ROOT"], str(root / "stbl"))
            launched.append(side)
            log.write_bytes(b"")
            self.assertNotIn("STBL_METAL_BF16_TILES", env)
            suite.write(log.with_suffix(".json"), dict(a.rows[i], manifest=job["manifest"], bf16_tiles_requested=None))
            return a.attempts[i]["health"], ""

        wall, clock = ([x[k] for x in a.attempts for k in keys]
                       for keys in (("started_ns", "finished_ns"), ("start", "end")))
        with (patch.object(sys, "argv", args), patch.object(sys, "platform", "darwin"), redirect_stdout(StringIO()),
              patch.object(runner.capacity_model, "read_model", return_value=(a.m["model"], None)),
              patch.object(runner.hybrid, "read_input", return_value=(a.ids, a.m["input"])),
              patch.object(runner, "fingerprint", side_effect=fingerprint),
              patch.object(runner, "benchmark_lock") as shared, patch.object(runner, "time_ns", side_effect=wall),
              patch.object(runner, "perf_counter", side_effect=clock), patch.object(suite, "busy", return_value=[]),
              patch.object(suite, "measured", side_effect=measure), patch.object(suite, "host", return_value=HOST)):
            runner.main()
            self.assertEqual(launched, list("AB") + list("ABBA"))
            shared.assert_called_once_with()
            with self.assertRaises(FileExistsError):
                runner.main()


if __name__ == "__main__":
    unittest.main()
