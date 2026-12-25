"""Synthetic captures for the strict hybrid checker. No engine or checkpoint needed."""
from copy import deepcopy
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_prefill_hybrid as checker
import prefill_bf16 as bf16
import prefill_cases as cases
import prefill_hybrid as hybrid
import prefill_hybrid_abba as runner
import run_suite_session as suite
from test_prefill_profile import HASH, health


HOST = dict(chip="Apple M5 Pro", memory_bytes=48 << 30, machine="model", os="os", kernel="kernel",
            python="3.12", page_size=16384, revision="a" * 40, power="AC", thermal_warning=False,
            processes_listed=True, local_changes=False)
MODEL = dict(layers=40, experts=256, top_k=8, vocab=248320, slot_bytes=4096, qsa_layers=10,
             main_weights=1, mtp_weights=1, exception_bytes=0)
EMPTY = hashlib.sha256(b"").hexdigest()


def config(**options):
    defaults = dict(mode="abba", context=8192, window=128, capacity=0, tails=[16], arm="layer", span_cap=0,
                    budget=64 << 20, prefix=0, pending=False, mtp="off")
    return defaults | options


SNAPSHOTS = 1 / 64  # between a decode loop and its outer interval, exact in binary


def clocks(start, end, ahead=0):
    return dict(start=start, end=end, started_ns=(start + ahead) * 10**9, finished_ns=(end + ahead) * 10**9)


def retime(row, name, seconds):
    """Change one decode loop and move every later boundary with it, as a slower worker would."""
    change = seconds - row[name]["seconds"]
    row[name]["seconds"] = seconds
    row[name]["end"] += change
    if name == "first":
        for side in ("start", "end"):
            row["steady"][side] += change
    row["through_decode_seconds"] += change


def copy_samples(source, row):
    """Relabel another worker's measurements with this worker's own clock."""
    shift = row["open_start"] - source["open_start"]
    for key in ("calls", "first", "steady"):
        row[key] = deepcopy(source[key])
    for part in (*row["calls"], row["first"], row["steady"]):
        part["start"] += shift
        part["end"] += shift


class Archive:
    def __init__(self, serial=1, fixture=False, pause=0, ahead=0, slots=4608, crc=0, **options):
        """Optionally pause before the fourth worker, or set the wall clock ahead from there on."""
        self.serial = serial
        self.fixture = fixture
        self.ids = [1] * (18 if fixture else 41)
        self.raw = b"1\n" * len(self.ids)
        self.opened = dict(slots=80 if fixture else slots, parallel_crc=crc, spans=0, span_capacity=0, span_bytes=0)
        source = dict(source="fixture" if fixture else "prose", sha256=suite.digest(self.ids), cycle=1,
                      count=len(self.ids), file_sha256=hashlib.sha256(self.raw).hexdigest())
        model = MODEL.copy()
        if fixture:
            model.update(layers=4, experts=32, top_k=4, vocab=128, qsa_layers=1)
            options.update(tails=[9], window=2, capacity=80, context=22)
        else:
            source.update(training_sha256=suite.sha256_lf(cases.TRAIN), keys=cases.MIXES["prose"], tokenizer_version="v",
                          revision=suite.load(cases.MODEL / "model.json")["revision"])
        cfg = config(**options)
        shaders = {p.name: HASH for base in (cases.ROOT / "stbl/metal/compute", cases.MODEL / "metal")
                   for p in base.glob("*.metal")}
        build = dict(library=HASH, f11=HASH, f11res=HASH, makefile=HASH, dispatcher=HASH, tokenizer=HASH,
                     shaders=shaders, checkpoint=dict(config_sha256=HASH, model_metadata_sha256=HASH))
        self.m = dict(schema=runner.SCHEMA, session=f"{serial:032x}", config=cfg, model=model, host=HOST.copy(),
                      input=source, build=build, readers=8, compiler="test", timing_fields=list(cases.TIMING),
                      os_file_cache="uncontrolled", **runner.plan(self.ids, model, cfg, fixture))
        self.rows, self.attempts = [], []
        for i, job in enumerate(self.m["jobs"]):
            mtp, arm = job["mtp"], job["arm"]
            start = (serial * 1000 + i) * 302 + pause * (i > 2)
            wall = ahead * (i > 2)
            row = dict(seq=i, job=job.copy(), pid=i + 10, arm=arm, mtp=mtp, input=source["sha256"],
                       launch=runner.expected_launch(cfg, mtp, fixture), backend="simulated" if fixture else "metal",
                       opened=self.opened.copy(), ready=0, free=self.opened["slots"], peak_rss_bytes=1024,
                       slots_argument=cfg["capacity"], open_start=start + 62, open_end=start + 64, open_seconds=2,
                       **bf16.fields(cfg), **clocks(start + 61, start + 300, wall))
            if not fixture:
                row["prefetch"] = dict(reads=0, early_hits=0, late_hits=0, cancelled=0)
            if arm == "parity":
                self.parity(row)
            else:
                self.cold(row)
            self.rows.append(row)
            self.attempts.append(dict(seq=i, job=job.copy(), host_before=HOST.copy(), host_after=HOST.copy(),
                                      busy_after=0, health=dict(health(), waited_for_quiet_seconds=61, seconds=240),
                                      **clocks(start, start + 301, wall)))

    def calls(self, arm, mtp):
        calls, offset = [], 0
        for piece in self.m["arms"][arm]:
            n, layer = piece["positions"], piece["path"] == "layer"
            stats = self.opened.copy()
            if layer:
                stats.update(spans=1, span_capacity=n, span_bytes=4096)
            spans = [n] if layer else [min(8, n - i) for i in range(0, n, 8)]
            calls.append(dict(**piece, offset=offset, pos=offset + n, stats=stats, spans=spans, token=1, logits=HASH,
                              settings=hybrid.settings(self.m["config"], mtp, piece["path"])))
            offset += n
        return calls

    def parity(self, row):
        mtp = row["mtp"]
        calls = {arm: self.calls(arm, mtp) for arm in self.m["arms"]}
        more = dict(drafts=[1] * (7 * mtp), confidence=HASH if mtp else EMPTY, continued=HASH, steps=[[1, HASH]] * 2)
        passes = [dict(arm=arm, calls=deepcopy(records), restored=r, state=HASH if r else None, **deepcopy(more))
                  for arm, records in calls.items() for r in (False, True)]
        tail = self.m["config"]["tails"][0]
        row.update(calls=calls, passes=passes, fault=dict(refused="token out of range", committed=len(self.ids) - tail),
                   output=dict(pos=len(self.ids), logits=HASH, state=HASH, token=1, **more))

    def cold(self, row):
        model, cfg = self.m["model"], self.m["config"]
        k, width = model["top_k"] * model["layers"], cfg["window"]
        before = dict(main=[0, 0], draft=[0, 0], seconds=[0] * 9)

        def record(part, lookups, drafts=0, window=0):
            nonlocal before
            # Distinct router readings separate independent samples even when durations tie.
            times = [0, 0, 0, (self.serial * 1000 + row["seq"]) / 65536, 0, .25, 0, window / 128, 0]
            delta = dict(main=[lookups - k, k], draft=[drafts, 0], seconds=times)
            after = {key: [a + b for a, b in zip(before[key], delta[key])] for key in before}
            part.update(before=deepcopy(before), after=after, delta=delta, lookups=lookups, draft_lookups=drafts)
            before = after

        calls = self.calls(row["arm"], row["mtp"])
        seconds = 40 if len(calls) == 2 else 100
        first = cursor = row["open_end"] + 2
        for part in calls:
            part.update(start=cursor, seconds=seconds, end=cursor + seconds)
            record(part, k * len(part["spans"]))
            cursor += seconds + 25
        end = calls[-1]["end"]
        row.update(calls=calls, setup=[], prefill_seconds=seconds * len(calls), between_calls_seconds=25 * (len(calls) - 1),
                   prefill_wall_seconds=end - first, open_to_token_seconds=end - row["open_start"],
                   context_refusal=self.fixture)
        for j, name in enumerate(("first", "steady"), 1):
            row[name] = dict(tokens=[1] * width, next=1, pos=len(self.ids) + width * j,
                             start=cursor, seconds=10, end=cursor + 10 + SNAPSHOTS)
            record(row[name], width * k, 7 * model["top_k"] * width * row["mtp"], window=j)
            cursor += 11
        row["through_decode_seconds"] = row["steady"]["end"] - first

    def prepare(self, options, fixture):
        assert self.fixture == fixture
        suite.write(options.out / "manifest.json", self.m)
        suite.write(options.out / "ids.json", self.ids)
        (options.out / "input.ids").write_bytes(self.raw)
        return self.m

    def write(self, out):
        # Recompute file hashes even for corrupted records to exercise the semantic checks.
        out.mkdir(exist_ok=True)

        def save(path, data):
            path.write_text(json.dumps(data), encoding="utf-8")

        save(out / "manifest.json", self.m)
        save(out / "ids.json", self.ids)
        (out / "input.ids").write_bytes(self.raw)
        for i, (row, attempt) in enumerate(zip(self.rows, self.attempts)):
            row["manifest"] = attempt["manifest"] = suite.digest(self.m)
            attempt["verified_build"] = suite.digest(self.m["build"])
            path = out / f"{i:03}.json"
            save(path, row)
            (out / f"{i:03}.log").write_bytes(b"")
            attempt.update(json=suite.sha256_file(path), log=EMPTY)
        save(out / "attempts.json", self.attempts)
        save(out / "complete.json", checker.seal(out))
        return out


class HybridABBA(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.first, self.repeat = (Path(tmp.name) / name for name in ("first", "repeat"))

    def test_schedule(self):
        plan = runner.plan([1] * 137, MODEL, config(tails=list(runner.TAILS), mtp="both"), False)
        self.assertEqual(list(plan["skipped"]), ["split-layer:8"])
        for mtp in (False, True):
            jobs = [j for j in plan["jobs"] if j["mtp"] == mtp]
            self.assertEqual(jobs.pop(0)["arm"], "parity")
            for tail in runner.TAILS:
                h, s = f"hybrid:{tail}", f"split-layer:{tail}"
                controls = [("chunked", h)] + ([("layer", h)] if tail == 8 else [("layer", s), (s, h)])
                for a, b in controls:
                    self.assertEqual([jobs.pop(0)["arm"] for _ in range(4)], [a, b, b, a])
            self.assertFalse(jobs)
        for change in (dict(tails=[16, 16]), dict(tails=[9]), dict(tails=[128]), dict(window=2),
                       dict(capacity=80), dict(pending=True), dict(prefix=1), dict(arm="short-tail=16")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.plan([1] * 41, MODEL, config(**change), False)

    def test_bf16_is_fixed_across_opens(self):
        a = Archive(1, bf16_tiles_requested=True)
        b = Archive(2, bf16_tiles_requested=False)
        self.assertTrue(all(row["launch"]["STBL_METAL_BF16_TILES"] == "1" for row in a.rows))
        checker.check(a.write(self.first))
        with self.assertRaisesRegex(ValueError, "config"):
            checker.check(self.first, b.write(self.repeat))
        b.rows[0]["launch"].pop("STBL_METAL_BF16_TILES")
        with self.assertRaisesRegex(ValueError, "launch settings"):
            checker.check(b.write(self.repeat))

    def test_independent_groups(self):
        a, b = (Archive(i, tails=[8, 16, 32], mtp="both", arm="pipeline") for i in (1, 2))
        result = checker.check(a.write(self.first), b.write(self.repeat), require_timing=True)
        self.assertEqual(result["status"], "no_decode_regression_detected")
        self.assertFalse(result["default_qualified"])
        self.assertEqual(len(result["groups"]), 16)
        for group in result["groups"]:
            self.assertEqual(len(group["runs"]), 8)
            self.assertEqual(list(group["comparisons"]), ["first ABBA", "repeat ABBA", "pooled"])
            self.assertEqual(len(group["comparisons"]["pooled"]["steady"]["paired_slowdowns"]), 4)
        first = result["groups"][0]["comparisons"]["first ABBA"]
        self.assertTrue(first["prefill_seconds"]["meets_15_percent"])
        self.assertFalse(first["prefill_wall_seconds"]["faster_both"])
        self.assertAlmostEqual(first["prefill_wall_seconds"]["median_gain"], -.05)
        self.assertTrue(first["open_to_token_seconds"]["regression"])
        self.assertTrue(first["through_decode_seconds"]["regression"])
        self.assertIsNone(result["groups"][1]["comparisons"]["pooled"]["prefill_seconds"]["meets_15_percent"])

    def test_cache_policy_versions(self):
        old = "stbl-metal-prefill-hybrid-abba-1"
        for context, slots, schema in ((16384, 4608, runner.SCHEMA), (16385, 3840, runner.SCHEMA),
                                       (32768, 4096, old)):
            archive = Archive(context=context, slots=slots, mtp="both")
            archive.m["schema"] = schema
            result = checker.check(archive.write(self.first))
            self.assertEqual((result["opened"]["slots"], result["profile_schema"]), (slots, schema))
            archive.m["schema"] = "unknown" if context == 16384 else old if schema == runner.SCHEMA else runner.SCHEMA
            self.reject(archive)
        self.reject(Archive(context=32768, slots=3840, crc=1, mtp="both"))
        override = Archive(context=32768, slots=3840, mtp="both")
        override.rows[-1]["slots_argument"] = 3840
        self.reject(override)
        # Other devices open 5,120 slots, so a changed chip cannot hide another size.
        for slots, status in ((3840, "failed"), (5120, "single")):
            other = Archive(context=32768, slots=slots, mtp="both")
            for host in (other.m["host"], *(a[k] for a in other.attempts for k in ("host_before", "host_after"))):
                host["chip"] = "Other"
            result = checker.report(other.write(self.first))
            self.assertEqual(result["status"], status, result.get("reason"))
            self.assertIn("default slots", result.get("reason", "default slots"))
        # Even at a short context with identical settings, a repeat must use the same schema.
        first, second = Archive(mtp="both"), Archive(2, mtp="both")
        first.m["schema"] = old
        with self.assertRaisesRegex(ValueError, "changed schema"):
            checker.check(first.write(self.first), second.write(self.repeat))

    def test_each_window_and_session_can_veto(self):
        for name, seconds, expected in (
            ("first", [10, 11, 11, 10, 24, 24, 24, 24], ["first ABBA first"]),
            ("steady", [24, 24, 24, 24, 10, 11, 11, 10], ["repeat ABBA steady"]),
            ("steady", [21, 14, 27, 11, 21, 29, 20, 10], ["pooled steady"]),
        ):
            a, b = Archive(), Archive(2)
            for r, t in zip(a.rows[1:5] + b.rows[1:5], seconds):
                retime(r, name, t)
            result = checker.check(a.write(self.first), b.write(self.repeat))
            self.assertEqual(result["status"], "regression")
            self.assertEqual([g["decode_regressions"] for g in result["groups"]], [expected, [], []])

    def test_fixture_only(self):
        a, b = Archive(fixture=True), Archive(2, fixture=True)
        result = checker.check(a.write(self.first), b.write(self.repeat))
        self.assertEqual(result["status"], "diagnostic")
        self.assertTrue(all(set(g) == {"A", "B", "mtp", "tail"} for g in result["groups"]))
        with self.assertRaisesRegex(ValueError, "simulated"):
            checker.check(self.first, require_timing=True)

    def reject(self, archive, status=None, reason=""):
        result = checker.report(archive.write(self.first))
        self.assertEqual(result["groups"], [], result.get("reason"))
        self.assertEqual(result["status"], status or "failed", result)
        self.assertIn(reason, result["reason"])

    def test_corrupted_measurements(self):
        for mutate in (
            lambda r: r.update(backend="simulated"), lambda r: r.update(mtp=0), lambda r: r.update(pid=10),
            lambda r: r.update(ready=1), lambda r: r.update(input=EMPTY), lambda r: r.update(arm="layer"),
            lambda r: r["launch"].update(STBL_DUMP="1"), lambda r: r["job"].update(index=True),
            lambda r: r["prefetch"].update(reads=1), lambda r: r.pop("prefetch"),
            lambda r: r.update(setup=[{}]), lambda r: r["opened"].update(parallel_crc=1),
            lambda r: r["calls"][0]["stats"].update(spans=0), lambda r: r["calls"][1].update(offset=23),
            lambda r: r["calls"][0].update(spans=[8, 8, 9]), lambda r: r["calls"][1].update(logits=EMPTY),
            lambda r: r["calls"][1]["settings"].update(STBL_METAL_LAYER_PREFILL="1"),
            lambda r: r["calls"][1]["before"]["main"].reverse(), lambda r: r["first"].update(lookups=1),
            lambda r: r["steady"]["tokens"].pop(), lambda r: r["first"].update(next=3),
            lambda r: r["steady"]["delta"]["seconds"].reverse(), lambda r: r.update(open_to_token_seconds=1),
            lambda r: r.update(prefill_wall_seconds=80), lambda r: r.update(between_calls_seconds=0),
            lambda r: r.update(through_decode_seconds=105), lambda r: r["steady"].update(seconds=33),
            lambda r: r["calls"][1].update(start=43), lambda r: r.update(prefill_seconds=90),
            lambda r: r["first"].update(seconds=float("nan")),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno):
                a = Archive()
                mutate(a.rows[2])
                self.reject(a)

    def test_parity_and_lookups(self):
        for mutate in (
            lambda p: p["passes"].pop(), lambda p: p["passes"][1].update(state=EMPTY),
            lambda p: p["passes"][-1].update(confidence=EMPTY), lambda p: p["passes"][0].update(drafts=[]),
            lambda p: p["passes"][1].update(continued=EMPTY), lambda p: p["fault"].update(committed=1),
            lambda p: p["calls"]["hybrid:16"][0]["stats"].update(span_bytes=0),
        ):
            a = Archive(mtp="on")
            mutate(a.rows[0])
            self.reject(a)
        a = Archive(mtp="on")
        window = a.rows[1]["steady"]
        window["draft_lookups"] -= 1
        window["delta"]["draft"][0] -= 1
        window["after"]["draft"][0] -= 1
        self.reject(a)
        a = Archive()
        # Keep the deltas internally consistent while changing the route counts of a repeated prefix.
        part = a.rows[2]["calls"][0]
        part["lookups"] += 1
        part["delta"]["main"][0] += 1
        part["after"]["main"][0] += 1
        for part in (a.rows[2]["calls"][1], a.rows[2]["first"], a.rows[2]["steady"]):
            for side in ("before", "after"):
                part[side]["main"][0] += 1
        self.reject(a)

    def test_contaminated_or_incomplete(self):
        for mutate in (
            lambda x: x.update(refused="busy"), lambda x: x.update(flags=["warning"]),
            lambda x: x["host_after"].update(local_changes=True), lambda x: x["host_before"].update(processes_listed=False),
            lambda x: x["health"].update(thermal_warning_at_end=True), lambda x: x["health"].update(power="battery"),
            lambda x: x["health"].update(busy=["benchmark"]), lambda x: x["health"]["memory"][0].update(compressions=2),
            lambda x: x["health"]["vm_preflight"].update(stable_seconds=59),
            lambda x: x["health"]["memory"][-1].update(pressure_level=2), lambda x: x.update(busy_after=1),
        ):
            a = Archive()
            mutate(a.attempts[0])
            self.reject(a, "contaminated")
        a = Archive()
        a.attempts[-1]["health"]["exit"] = 1
        self.reject(a)
        a.attempts[-1].pop("health")
        self.reject(a, "incomplete")
        a.attempts.pop()
        self.reject(a, "incomplete")

    def test_independence_and_pins(self):
        a = Archive()
        a.write(self.first)
        self.assertEqual(checker.check(self.first)["status"], "single")
        for kwargs in (dict(repeat=self.first), dict(library=EMPTY), dict(revision="0" * 40), dict(input_sha256=EMPTY)):
            with self.assertRaises(ValueError):
                checker.check(self.first, **kwargs)
        for mutate in (lambda m: m.update(compiler="other"), lambda m: m["host"].update(kernel="changed"),
                       lambda m: m["build"].update(f11=EMPTY), lambda m: m["input"].update(tokenizer_version="other"),
                       lambda m: m.update(session=a.m["session"])):
            b = Archive(2)
            mutate(b.m)
            for attempt in b.attempts:
                attempt.update(host_before=b.m["host"], host_after=b.m["host"])
            with self.assertRaises(ValueError):
                checker.check(self.first, b.write(self.repeat))
        b = Archive(2)
        copy_samples(a.rows[1], b.rows[1])
        with self.assertRaisesRegex(ValueError, "duplicate timing"):
            checker.check(self.first, b.write(self.repeat))
        b = Archive(2)
        copy_samples(b.rows[2], b.rows[3])
        self.reject(b, reason="duplicate timing")
        # A parity worker has no timing samples. Its clocks still belong to the session that ran it.
        b = Archive(2)
        b.rows[0] = dict(a.rows[0], **{k: b.rows[0][k] for k in ("started_ns", "finished_ns")})
        self.reject(b, reason="out-of-order")

    def test_rebased_decode_windows(self):
        def rebase(row):
            previous = row["calls"][-1]["after"]
            for name in ("first", "steady"):
                window = row[name]
                window["before"] = previous
                window["after"] = {k: [x + y for x, y in zip(previous[k], delta, strict=True)]
                                   for k, delta in window["delta"].items()}
                previous = window["after"]

        original = Archive()
        for cross_session in (True, False):
            with self.subTest(cross_session=cross_session):
                repeat = Archive(2)
                source = original if cross_session else repeat
                row = repeat.rows[2]
                row["first"]["delta"] = deepcopy(source.rows[1]["first"]["delta"])
                rebase(row)
                retime(row, "first", 9.875)
                with self.assertRaisesRegex(ValueError, "duplicate decode window"):
                    checker.check(original.write(self.first), repeat.write(self.repeat))

        bad = Archive()
        row = bad.rows[2]
        # Each slot fits alone. The recorded host intervals cannot fit in the same 10 s loop.
        row["first"]["delta"]["seconds"][4:6] = [6, 7]
        rebase(row)
        self.reject(bad, reason="slots exceed")

    def test_reconciled_clocks(self):
        def update(*records, **fields):
            for record in records:
                record.update(fields)

        def slept(a):
            update(a.rows[2], a.attempts[2], finished_ns=a.rows[3]["started_ns"] - 61 * 10**9 - 1)

        for mutate, status, reason, options in (
            # The engine counted .25 s of compute inside both B windows.
            (lambda a: [retime(r, "first", .01) for r in a.rows[2:4]], None, "engine clock", {}),
            (lambda a: update(a.rows[2]["calls"][0], seconds=.01), None, "engine clock", {}),
            # The outer intervals show B taking twice as long while both arms claim the same loop time.
            (lambda a: [retime(r, "steady", 20) or r["steady"].update(seconds=10) for r in a.rows[2:4]],
             None, "outer interval", {}),
            (lambda a: update(a.rows[2], finished_ns=a.rows[2]["started_ns"] + 1), "contaminated", "wall clock", {}),
            (lambda a: update(a.attempts[2], started_ns=a.rows[2]["started_ns"] - 1), "contaminated", "wall clock", {}),
            (lambda a: update(a.attempts[2], start=a.rows[2]["start"] - 1), "contaminated", "wall clock", {}),
            (slept, "contaminated", "wall clock", dict(ahead=3600)),
            (lambda a: None, "contaminated", "wall clock", dict(ahead=3600)),
            (lambda a: None, None, "out-of-order wall", dict(ahead=-2)),
            (lambda a: None, "contaminated", "pause", dict(pause=3 * 3600)),
            # Move both clocks together so that only the recorded durations disagree.
            (lambda a: update(a.attempts[2], **clocks(a.rows[2]["start"] - 60, a.attempts[2]["end"])),
             None, "wait ended", {}),
            (lambda a: update(a.attempts[2]["health"], seconds=238.9), None, "process lifetime", {}),
            (lambda a: update(a.attempts[2]["health"], seconds=240.2), None, "shorter", {}),
            (lambda a: update(a.rows[0], open_start=a.rows[0]["start"] - 1), None, "outside the worker", {}),
            (lambda a: update(a.rows[2], **clocks(a.rows[2]["start"], int(a.rows[2]["steady"]["end"]) - 1)),
             None, "outside the worker", {}),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno, reason=reason):
                a = Archive(**options)
                mutate(a)
                self.reject(a, status, reason)
        # Rounding to a tenth and small clock corrections must not reject an honest session.
        a = Archive(ahead=1)
        update(a.attempts[2]["health"], seconds=240.05, waited_for_quiet_seconds=61.05)
        update(a.attempts[3]["health"], seconds=238.95)
        self.assertEqual(checker.check(a.write(self.first))["status"], "single")

    def test_fixture_wall_clock_can_step(self):
        """WSL can set its wall clock back during every run. Only the monotonic clock orders these workers."""
        a = Archive(fixture=True, ahead=-10)
        self.assertLess(a.attempts[3]["started_ns"], a.attempts[2]["finished_ns"])
        self.assertEqual(checker.check(a.write(self.first))["status"], "diagnostic")
        a.attempts[3]["start"] = a.attempts[2]["end"]
        self.reject(a, reason="out-of-order worker")

    def test_synthetic_markers(self):
        for mutate in (
            lambda a: a.rows[2].update(synthetic=True), lambda a: a.attempts[2].update(is_synthetic=1),
            lambda a: a.rows[2]["first"].update(mock="yes"), lambda a: a.attempts[2]["health"].update(simulated=True),
            lambda a: a.rows[0]["passes"][1].update(Fixture=dict(ids=1)), lambda a: a.m.update(origin="Synthetic"),
            lambda a: a.m["host"].update(simulated=True),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno):
                a = Archive()
                mutate(a)
                self.reject(a, reason="synthetic")
        a = Archive()
        a.rows[2].update(synthetic=False)
        self.assertEqual(checker.check(a.write(self.first))["status"], "single")

    def test_local_files(self):
        a = Archive()
        (a.write(self.first) / ".DS_Store").write_bytes(b"")
        self.assertEqual(checker.check(self.first)["status"], "single")
        (self.first / "001.json").unlink()
        result = checker.report(self.first)
        self.assertEqual((result["status"], result["reason"]), ("incomplete", "No such file or directory: 001.json"))

    def test_files_inputs_and_order(self):
        a = Archive()
        for name in ("manifest.json", "000.log", "002.json", "ids.json", "input.ids", "attempts.json"):
            path = a.write(self.first) / name
            path.write_bytes(path.read_bytes() + b" ")
            self.assertEqual(checker.report(self.first)["groups"], [])
        a.write(self.first)
        (self.first / "001.jsonl").write_bytes(b"")
        self.assertEqual(checker.report(self.first)["status"], "failed")
        (self.first / "001.jsonl").unlink()
        a.m["jobs"][1:3] = reversed(a.m["jobs"][1:3])
        self.reject(a)
        a = Archive()
        a.raw = b"2\n" + a.raw[2:]
        a.m["input"]["file_sha256"] = hashlib.sha256(a.raw).hexdigest()
        self.reject(a)

    def test_refused_launch_is_retained(self):
        a = Archive()
        with (patch.object(runner, "manifest", a.prepare), redirect_stdout(StringIO()),
              patch.object(suite, "measured", side_effect=suite.Refused("busy"))):
            args = unittest.mock.Mock(out=self.first, source="prose")
            with self.assertRaises(suite.Refused):
                runner.capture(args, object())
        attempted, = suite.load(self.first / "attempts.json")
        self.assertEqual(attempted["refused"], "busy")
        self.assertFalse((self.first / "complete.json").exists())
        self.assertEqual(checker.report(self.first)["status"], "contaminated")

    def test_strict_supervisor(self):
        # Exercise the CLI, journal and exact launch order without invoking the library or a host command.
        self.supervise([[]] * 13)
        self.assertEqual(checker.check(self.first)["status"], "single")

    def test_competitor_during_worker(self):
        with self.assertRaisesRegex(ValueError, "competing"):
            self.supervise([[], ["python3 stbl/run.py private"]])
        attempts = suite.load(self.first / "attempts.json")
        self.assertEqual([x["busy_after"] for x in attempts], [0, 1])
        self.assertNotIn("private", (self.first / "attempts.json").read_text())
        self.assertEqual(checker.report(self.first)["status"], "contaminated")

    def supervise(self, competitors):
        a = Archive()
        ids = self.first.with_suffix(".ids")
        ids.write_bytes(a.raw)
        args = ["abba", "--source", "prose", "--ckpt", "checkpoint", "--lib", "library", "--ids", str(ids),
                "--context", "8192", "--mtp", "off", "--tails", "16", "--compiler", "test", "--out", str(self.first)]

        def measure(options, cmd, env, log, ready, lock):
            self.assertIs(lock, shared.return_value.__enter__.return_value)
            self.assertEqual((options.quiet_seconds, options.vm_quiet_seconds), (600, 60))
            self.assertFalse(options.allow_busy or options.allow_changes or options.allow_battery)
            ready()
            i = int(cmd[-2])
            job = suite.load(options.out / "attempts.json")[-1]
            self.assertEqual(job["job"], a.m["jobs"][i])
            self.assertEqual(runner.launch_settings(env), a.rows[i]["launch"])
            log.write_bytes(b"")
            suite.write(log.with_suffix(".json"), dict(a.rows[i], manifest=job["manifest"]))
            return a.attempts[i]["health"], ""

        wall, clock = ([x[k] for x in a.attempts for k in keys]
                       for keys in (("started_ns", "finished_ns"), ("start", "end")))
        with (patch.object(sys, "argv", args), patch.object(sys, "platform", "darwin"), redirect_stdout(StringIO()),
              patch.dict(os.environ, {"STBL_DUMP": "1", "STBL_METAL_PREFILL_TRACE_FILE": "unused", "MOCK_BAD": "1"}),
              patch.object(runner, "manifest", a.prepare), patch.object(cases, "fingerprint", return_value=a.m["build"]),
              patch.object(runner, "benchmark_lock") as shared, patch.object(runner, "time_ns", side_effect=wall),
              patch.object(runner, "perf_counter", side_effect=clock),
              patch.object(suite, "busy", side_effect=competitors),
              patch.object(suite, "measured", side_effect=measure), patch.object(suite, "host", return_value=HOST)):
            runner.main()
            shared.assert_called_once_with()
            with self.assertRaises(FileExistsError):
                runner.main()


if __name__ == "__main__":
    unittest.main()
