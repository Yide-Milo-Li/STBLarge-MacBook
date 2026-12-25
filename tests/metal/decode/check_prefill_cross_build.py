"""Verify raw Qwen4 cross-build sessions offline and veto regressions independently in each window."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import capacity_model
import capacity_probe
import prefill_bf16 as bf16
from cache_policy import OTHER_SLOTS, m5_defaults, m5_pro_48g
import check_prefill_hybrid as abba
from check_prefill_hybrid import MAX_NS, explain, same
import check_prefill_profile as profile
from check_prefill_profile import WINDOWS, require
from draft_experiment_analysis import count, digest, number
from prefill_arms import Once
import prefill_cases as cases
import prefill_cross_build as runner
from prefill_evidence import Contaminated, Incomplete, clean, read
import prefill_hybrid as hybrid
from prefill_qualification import comparison
import run_suite_session as suite


def copied(a, b):
    """Whether two intervals share most of their engine timers to the nanosecond.

    Lookups and misses can repeat in separate runs. Three independent timers cannot, so an edited
    counter, wall time or single timer does not turn a copy into a new measurement. A small tolerance
    absorbs the rounding of rebased cumulative snapshots."""
    shared = sum(i in b and math.isclose(t, b[i], rel_tol=0, abs_tol=1e-9) for i, t in a.items())
    return shared >= min(3, len(a), len(b))


def validate_builds(m, fixture):
    require(set(m["build"]) == set(m["policies"]) == {"A", "B"}, "need two builds and policies")
    for side, build in m["build"].items():
        profile.validate_build(build, "chunked")
        for key in ("root", "shader_root", "library_path", "api", "stream", "cache", "layer", "tokenizer"):
            digest(build[key])
        if fixture:
            require(build["revision"] is None, "fixture snapshots have no verified git revision")
        else:
            require(re.fullmatch("[0-9a-f]{40}", build["revision"]), "expected full build revision")
        policy = m["policies"][side]
        if m["config"]["capacity"]:
            require(policy is None, "fixed slots cannot establish a default policy")
        else:
            require(count(policy) in runner.POLICIES, "missing default policy")
    a, b = m["build"]["A"], m["build"]["B"]
    require(("kernels_bf16_tiles.metal" in a["shaders"]) == ("kernels_bf16_tiles.metal" in b["shaders"]),
            "BF16 tile support differs across builds")
    for key in ("root", "shader_root", "library_path", "library"):
        require(a[key] != b[key], f"same {key} on both sides")
    require(fixture or a["revision"] != b["revision"], "same git revision on both sides")
    for key in ("checkpoint", "f11", "f11res", "tokenizer"):
        same(a[key], b[key], f"different {key} across builds")


def manifest(out):
    if (out / "refused.json").exists():
        raise Contaminated("supervisor refused the session before launch")
    m = read(out / "manifest.json")
    clean(m, "manifest")
    cfg, source, model = m["config"], m["input"], m["model"]
    fixture = source["source"] == "fixture"
    require(set(m) == {"schema", "session", "config", "input", "model", "build", "jobs", "host", "compiler",
                       "policies", "readers", "os_file_cache", "timing_fields"} and m["schema"] == runner.SCHEMA
            and re.fullmatch("[a-f0-9]{32}", m["session"]) and m["compiler"].strip() and count(m["readers"]) == 8
            and m["timing_fields"] == list(cases.TIMING) and m["os_file_cache"] == "uncontrolled",
            "invalid cross-build manifest")
    if not fixture:
        abba.reject_synthetic(m)
        require(source["keys"] == cases.MIXES[source["source"]] and
                source["training_sha256"] == suite.sha256_lf(cases.TRAIN) and source["tokenizer_version"].strip()
                and source["revision"] == suite.load(cases.MODEL / "model.json")["revision"],
                "changed training mix or tokenizer revision")
    for key in ("layers", "experts", "top_k", "vocab", "slot_bytes", "main_weights", "mtp_weights"):
        count(model[key], 1, MAX_NS)
    shape = tuple(model[k] for k in ("layers", "experts", "top_k", "vocab"))
    require(shape == ((4, 32, 4, 128) if fixture else (40, 256, 8, 248320))
            and model["slot_bytes"] % 4096 == 0, "wrong backend or checkpoint shape")
    count(model["qsa_layers"], 0, model["layers"])
    count(model["exception_bytes"], 0, MAX_NS)
    capacity = count(cfg["capacity"])
    same(cfg, runner.config(count(cfg["context"], 1), 80 if fixture else capacity, cfg["mtp"], fixture) | bf16.fields(cfg),
         "unexpected capture settings")
    if capacity:
        for mtp in runner.MODES[cfg["mtp"]]:
            limits = capacity_model.budget(model, mtp, False)
            require(limits["minimum_slots"] <= capacity < limits["total_slots"],
                    "fixed capacity must support the leases and leave a cold cache")
    validate_builds(m, fixture)
    same(m["jobs"], runner.schedule(m["build"], cfg["mtp"]), "wrong build, MTP or ABBA order")

    ids, raw = read(out / "ids.json"), (out / "input.ids").read_bytes()
    words = raw.split()
    cycle = count(source["cycle"], 1)
    require(isinstance(ids, list) and len(ids) == count(source["count"], 1) and
            all(type(t) is int and 0 <= t < model["vocab"] for t in ids) and
            suite.digest(ids) == source["sha256"] and hashlib.sha256(raw).hexdigest() == source["file_sha256"]
            and all(w.isdigit() for w in words) and [int(w) for w in words] == ids
            and ids[cycle:] == ids[:max(0, len(ids) - cycle)], "changed or invalid input")
    require(len(ids) + 2 * cfg["window"] <= cfg["context"], "context too short for both retained windows")
    return m


class Session(abba.Session):
    """Share the hybrid supervisor's journal, health, clock, counter and cold continuation checks."""

    def __init__(self, out):
        self.out = out
        self.m = m = manifest(out)
        self.identity = suite.digest(m)
        self.fixture = m["input"]["source"] == "fixture"
        self.n, self.model, self.config = m["input"]["count"], m["model"], m["config"]
        self.pids, self.measurements, self.decode_windows = set(), set(), set()
        self.intervals = []
        self.parity, self.routes, self.rows = {}, {}, []
        self.last, self.opened = None, {}
        if not self.fixture:
            self.match_host(m["host"])

    def check_open(self, row):
        bf16.match(self.config, row)
        mtp, side = row["mtp"], row["job"]["side"]
        build = self.m["build"][side]
        require(row["build"] == suite.digest(build) and row["shader_root"] == build["shader_root"],
                "worker bound to the wrong library or shader tree")
        same(row["launch"], runner.launch(self.config, mtp, self.fixture), "unexpected worker settings")
        require(row["backend"] == ("simulated" if self.fixture else "metal") and count(row["ready"]) == 0
                and count(row["slots_argument"]) == self.config["capacity"], "wrong backend or open arguments")
        slots = count(row["free"], 1)
        bounds = capacity_model.budget(self.model, mtp, False)
        require(bounds["minimum_slots"] <= slots < bounds["total_slots"], "unexpected initial cache")
        opened = row["opened"]
        require(opened, "missing effective cache counters")
        capacity_probe.validate_prefill(opened, self.n, slots, 0)
        same(self.opened.setdefault(side, opened), opened, f"changed effective settings for {side}")
        require(number(row["open_seconds"], positive=True) == number(row["open_end"]) - number(row["open_start"]),
                "wrong open interval")
        count(row["peak_rss_bytes"], 1, MAX_NS)

    def check_parity(self, row):
        mtp, side, output = row["mtp"], row["job"]["side"], row["output"]
        require(row["fault"] is None and isinstance(output["drafts"], list)
                and len(output["drafts"]) == 7 * mtp and len(output["steps"]) == 2
                and count(output["pos"]) == self.n, "incomplete chunked parity or continuation")
        for key in ("state", "confidence", "continued", "logits"):
            digest(output[key])
        require((output["confidence"] == hashlib.sha256(b"").hexdigest()) == (not mtp), "wrong draft confidence")
        for t in [output["token"], *output["drafts"]]:
            count(t, 0, self.model["vocab"] - 1)
        for token, logits in output["steps"]:
            count(token, 0, self.model["vocab"] - 1)
            digest(logits)
        call = dict(path="chunked", offset=0, positions=self.n, pos=self.n, stats=row["opened"],
                    spans=[min(capacity_probe.WIDTH, self.n - i) for i in range(0, self.n, capacity_probe.WIDTH)],
                    settings=hybrid.settings(self.config, mtp), token=output["token"], logits=output["logits"])
        same(row["calls"], {side: [call]}, "wrong chunked path, slice, settings or prediction")
        continuation = {key: output[key] for key in ("drafts", "confidence", "steps", "continued")}
        passes = [dict(arm=side, restored=r, calls=[call], state=output["state"] if r else None, **continuation)
                  for r in (False, True)]
        same(row["passes"], passes, "same-open live or restored evidence differs")
        # MTP serializes a price measured at open. Only the predictions and continuation carry across opens.
        portable = {k: v for k, v in output.items() if not mtp or k not in ("state", "continued")}
        self.stable((mtp, "parity"), portable)
        reference = self.parity.setdefault(mtp, dict(output=portable, calls={}))
        reference["calls"][side] = [call]

    def check_cold(self, row):
        super().check_cold(row)
        if not self.fixture:
            for name, part in (("prefill", row["calls"][0]), *((w, row[w]) for w in WINDOWS)):
                timers = {i: t for i, t in enumerate(part["delta"]["seconds"]) if t}
                self.independent(f"{name} in worker {row['seq']}", timers)

    def independent(self, where, timers):
        for other, seen in self.intervals:
            require(not copied(timers, seen), f"duplicate measurement, {where} repeats {other}")
        self.intervals.append((where, timers))


def policy(m, opened):
    """Keep the historical defaults explicit even when the current checkout changes its policy."""
    host, cfg = m["host"], m["config"]
    m5 = host["chip"] == "Apple M5 Pro"
    defaults = {v: m5_defaults(cfg["context"], v) if m5_pro_48g(host) else (OTHER_SLOTS, int(m5))
                for v in runner.POLICIES}
    expected, matching, reasons = {}, {}, []
    for side, version in m["policies"].items():
        actual = opened[side]["slots"], opened[side]["parallel_crc"]
        if cfg["capacity"]:
            slots = cfg["capacity"]
            parallel = int(m5 and slots in (2048, 5120))
            matching[side] = []
        else:
            slots, parallel = defaults[version]
            # Several versions can select the same settings at this context.
            matching[side] = [v for v, pair in defaults.items() if pair == actual]
        expected[side] = dict(slots=slots, parallel_crc=parallel)
        if actual != (slots, parallel):
            reasons.append(f"{side} effective slots or CRC differ from the requested policy")
    for key in ("slots", "parallel_crc"):
        if opened["A"][key] != opened["B"][key]:
            reasons.append(f"different effective {key}")
    return dict(mode="fixed" if cfg["capacity"] else "default", versions=m["policies"], matching_versions=matching,
                expected=expected, observed=opened, reasons=reasons)


def assess(batch, n, mtp):
    runs = []
    for row in batch:
        sample = abba.sample(row)
        call = sample["calls"][0]
        runs.append(dict(seq=row["seq"], arm=sample["arm"], seconds=call["seconds"], lookups=call["lookups"],
                         misses=call["misses"], open_s=row["open_seconds"], open_to_token_s=row["open_to_token_seconds"],
                         peak_rss_bytes=row["peak_rss_bytes"], first=sample["first"], steady=sample["steady"]))
    groups = {label: comparison(group, n, "chunked") for label, group in profile.timing_groups(runs)}
    return dict(mtp=mtp, runs=runs, comparisons=groups,
                prefill_regressions=[label for label, g in groups.items() if g["prefill"]["regression"]],
                decode_regressions=[f"{label} {w}" for label, g in groups.items() for w in WINDOWS if g[w]["regression"]])


def coverage(m, groups, repeated):
    def case(mix, n, context, mtp, capacity=0):
        # The matrix confirms default opens. A fixed capacity never exercises one, even with the same slots.
        return dict(mix=mix, n=n, context=context, mtp=mtp, capacity=capacity)

    cfg = m["config"]
    observed = [case(m["input"]["source"], m["input"]["count"], cfg["context"], g["mtp"], cfg["capacity"]) for g in groups]
    matrix = [case(r["mix"], r["n"], r["context"], r["mtp"]) for r in cases.cases("confirm", 64)]
    return dict(native_cases=observed, missing_repeated_cases=[r for r in matrix if not repeated or r not in observed],
                capacity_qualified=False, application_latency_measured=False, project_checks_verified=False)


def check(out, repeat=None, input_sha256=None, require_timing=False, **pins):
    first = Session(out).verify()
    m = first.m
    require(not require_timing or not first.fixture, "simulated evidence cannot supply native timing")
    require(input_sha256 is None or input_sha256 == m["input"]["file_sha256"], "wrong input file")
    for key, value in pins.items():
        field, side = key.rsplit("_", 1)
        build = m["build"][side.upper()]
        actual = suite.digest(build) if field == "build" else build[field]
        require(value is None or value == actual, f"wrong {field} for {side.upper()}")
    sessions = [first]
    if repeat is not None:
        other = Session(repeat).verify()
        abba.match(first, other)
        same(m["policies"], other.m["policies"], "changed policy between sessions")
        for where, timers in other.intervals:
            first.independent(f"repeat {where}", timers)
        sessions.append(other)
    cache = policy(m, first.opened)
    eligible = not first.fixture and not cache["reasons"]
    groups = []
    if eligible:
        for i in range(0, len(first.rows), 4):
            batch = [row for session in sessions for row in session.rows[i:i + 4]]
            groups.append(assess(batch, first.n, batch[0]["mtp"]))
    failed = any(g["decode_regressions"] or g["prefill_regressions"] for g in groups)
    status = ("ineligible" if cache["reasons"] else "diagnostic" if first.fixture else "regression" if failed
              else "single" if repeat is None else "no_regression_detected")
    return dict(status=status, cache=cache, groups=groups, config=m["config"], input=m["input"],
                coverage=coverage(m, groups, repeat is not None),
                builds={s: dict(b, digest=suite.digest(b)) for s, b in m["build"].items()},
                harness_host={k: m["host"][k] for k in abba.HOST}, compiler=m["compiler"],
                sessions=[dict(id=s.m["session"], manifest=s.identity, attempts=abba.seal(s.out)["attempts.json"])
                          for s in sessions], os_file_cache=m["os_file_cache"], default_qualified=False)


def report(out, **options):
    try:
        result = check(out, **options)
        suite.digest(result)
        return result
    except Contaminated as exc:
        status, reason = "contaminated", explain(exc)
    except (FileNotFoundError, Incomplete) as exc:
        status, reason = "incomplete", explain(exc)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError, RecursionError,
            suite.Refused) as exc:
        status, reason = "failed", explain(exc)
    return dict(status=status, reason=reason, groups=[], default_qualified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--repeat", type=Path, action=Once)
    runner.add_pins(p)
    for side in "ab":
        p.add_argument("--build-" + side, action=Once, help="full build identity digest, including checkpoint and shaders")
    p.add_argument("--input-sha256", action=Once, help="SHA-256 of the exact original ID file")
    p.add_argument("--require-timing", action="store_true")
    result = report(**vars(p.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] not in ("diagnostic", "no_regression_detected"):
        sys.exit(1)


if __name__ == "__main__":
    main()
