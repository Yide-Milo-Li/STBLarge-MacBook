"""Phase 4.2.1: the cache configurations worth measuring on the device, from the simulator's
replays of the captured route traces (stbl/metal/cache/cache_sim.h, docs/metal/cache-sim.md).

  sim_candidates.py run   --sim CACHE_SIM --archive DECODE.json --work DIR --out SUMMARY.json
                          --trace NAME=FILE [--trace NAME=FILE ...] [options]
  sim_candidates.py check --archive DECODE.json [--work DIR] SUMMARY.json
  sim_candidates.py table SUMMARY.json

DECODE.json is the decode archive (docs/metal/phase4-m5pro-decode.json): the device runs the
traces came from, with their lookup counts and times. NAME is a trace's key in it.

`run` does four things for every trace:
  1. Checks the file's SHA-256 against the archive's.
  2. Replays it as its capture ran (the archive's capacity, LRU, no prefetch, every record from an
     empty cache) and compares the simulator's misses and evictions with the device's. They must
     be equal: the candidates below are only as good as that agreement.
  3. Sweeps every policy, prefetch mode and capacity over three windows: "steady", the decode
     records after the prompt and a warm-up; "prompt", the prompt from an empty cache; and
     "cold", the first decode tokens after it. A benchmark sample in its own process runs the
     last two.
  4. Replays the BF16 question: fewer slots of 6,291,456 bytes in the memory of an F11 capacity.
Per-layer counts stay in the sweep reports under DIR; the summary holds one row a run and the
SHA-256 of each report. It names no local path.

The simulator models what the cache holds, not time. Two measured costs turn its counts into
milliseconds a token, both taken from the archive's runs without prefetch:
  wait_ms_per_demand_miss  the mean wait for slots divided by the demand misses, a token
  gpu_ms_per_read          how much the GPU time of a token grows with one more read, from runs
                           of the same positions with different miss counts
A run's cost is wait x demand misses + gpu x (demand misses + prefetch reads), a token. For a
prefetch mode this takes every prefetched read to land before its layer, so its gain over the
baseline is an upper bound. A run of another slot size scales both costs by the bytes of a read.
The prompt has counts and no cost: the simulator and the captures feed it one position at a time,
and the engine library feeds up to 8 in one forward, whose layers wait once for all their reads.

Candidates are single changes to the baseline (the archive's capacity, LRU, no prefetch): another
policy, a prefetch mode, another capacity up to --max-capacity. A change is a candidate when its
gain, averaged over the traces, reaches the noise of a timing session in the steady or the cold
window; of each kind the one with the largest gain over both is kept, so there are at most three.
Belady, the oracle and capacities above --max-capacity are reported apart, never chosen. Belady is
a bound for the policies' demand misses only in counts that start from an empty cache: the
prompt's, and those of the prompt and the cold window together.

`check` recomputes everything derived (costs, noise, candidates) from the summary's rows and the
archive and compares, and checks that the rows add up. With the sweep reports of the run (--work)
it also checks their SHA-256 and that the rows are theirs. `table` prints the summary as Markdown.

Exit status: 0 done, 1 refused or a check failed (the message names why), 2 bad usage.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys

SCHEMA = "stbl-cache-sim-candidates"
COLUMNS = ["policy", "prefetch", "prefetch_n", "capacity", "slot_bytes", "tokens", "hits", "prefetch_hits", "demand_misses",
           "stalled_layers", "prefetch_reads", "wasted_prefetches", "evictions"]
POLICIES = ["lru", "tail", "belady"]
BOUND_POLICIES = {"belady"}   # needs the future
BOUND_PREFETCH = {"oracle"}   # needs the routes before they are computed
BF16_SLOT_BYTES = 6291456     # a Qwen4-35B-A3B expert as three BF16 matrices
WINDOWS = ["steady", "cold"]  # the windows with a cost, on which the candidates rest
PROMPT_LIMIT = ("The prompt's counts are for one position a forward, as the captures fed it. The engine library feeds up to 8 "
                "positions in one forward, so they have no cost and no candidate rests on them.")


class Refused(Exception):
    pass


def sha256_lf(path):
    """The file's SHA-256 with CRLF read as LF, so a checkout's line endings do not change it."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---- what the archive's device runs say a read costs ----

def spread(values):
    return {"value": statistics.median(values), "min": min(values), "max": max(values), "points": len(values)}


def calibrate(archive):
    """The two costs and the session noise, each with the runs it came from."""
    positions = archive["check1"]["prompt_tokens"] + archive["check1"]["tokens"]  # what the timing runs decode
    wait, gpu = [], []
    for capture in (t["capture"] for t in archive["traces"].values()):
        wait.append((capture["read_wait_us"]["mean"], capture["misses"] / capture["positions"]))
    finals = {}
    for run in archive["timing"]:
        if run["positions"] != positions:
            raise Refused(f"a timing run of {run['positions']} positions, not check 1's {positions}")
        passes = [run[p] for p in ("pass1", "pass2", "pass3")]
        for p in passes:
            wait.append((p["read_wait_us"]["mean"], p["misses"] / positions))
        # The first and the last pass feed the same positions and differ in their misses.
        first, last = passes[0], passes[-1]
        gpu.append(((first["gpu_us"]["mean"] - last["gpu_us"]["mean"]), (first["misses"] - last["misses"]) / positions))
        finals.setdefault((run["revision"], run["pair"]), []).append(last["wall_us"]["median"])
    quiet = sorted(archive["quiet_session"]["first_pass"], key=lambda f: f["capacity"])
    for f in quiet:
        wait.append((f["read_wait_us"]["mean"], f["misses"] / positions))
    for small, large in zip(quiet, quiet[1:]):
        gpu.append((small["gpu_us"]["mean"] - large["gpu_us"]["mean"], (small["misses"] - large["misses"]) / positions))
    if any(m <= 0 for _, m in wait + gpu):
        raise Refused("a device run of the archive has no misses to divide its times by")
    repeats = [max(v) - min(v) for v in finals.values() if len(v) > 1]
    if not repeats:
        raise Refused("the archive holds no two timing runs of one revision and pair to take the noise from")
    return {
        "wait_ms_per_demand_miss": spread([us / 1e3 / m for us, m in wait]),
        "gpu_ms_per_read": spread([us / 1e3 / m for us, m in gpu]),
        # The closest two runs of one configuration in one session: a gain below it cannot be shown.
        "noise_ms": min(repeats) / 1e3,
    }


# ---- the derived figures: costs, gains, candidates ----

def key_of(row):
    return tuple(row[:4])


def prompt_rows(whole, cold):
    """The prompt's rows: a sweep that counts the prompt and the cold window, less the cold window."""
    first = COLUMNS.index("tokens")
    return [w[:first] + [x - y for x, y in zip(w[first:], c[first:])] for w, c in zip(whole, cold)]


def label(key):
    policy, prefetch, n, capacity = key
    return f"{policy}, {prefetch}{':' + str(n) if prefetch == 'lookahead' else ''}, {capacity}"


def cost_ms(row, calibration, base_slot_bytes):
    r = dict(zip(COLUMNS, row))
    scale = r["slot_bytes"] / base_slot_bytes
    demand, reads = r["demand_misses"] / r["tokens"], (r["demand_misses"] + r["prefetch_reads"]) / r["tokens"]
    return scale * (calibration["wait_ms_per_demand_miss"]["value"] * demand + calibration["gpu_ms_per_read"]["value"] * reads)


def gains(summary, window, key):
    """The cost a token the configuration saves against the baseline, per trace and on average."""
    base = tuple(summary["baseline"][c] for c in COLUMNS[:4])
    out = {}
    for name, trace in summary["traces"].items():
        rows = {key_of(r): r for r in trace["windows"][window]}
        slot = rows[base][COLUMNS.index("slot_bytes")]
        out[name] = cost_ms(rows[base], summary["calibration"], slot) - cost_ms(rows[key], summary["calibration"], slot)
    out["mean"] = statistics.fmean(out.values())
    return out


def bf16_gains(summary):
    """Per budget: what BF16 slots in the memory of that many F11 slots save in reads, a token,
    against the F11 capacity itself (LRU, no prefetch, steady window). The kernels' side of the
    question is not the simulator's. None for a budget the sweep did not run as a capacity."""
    out = []
    for i, budget in enumerate(summary["options"]["bf16_budgets"]):
        g = {}
        for name, trace in summary["traces"].items():
            f11 = {key_of(r): r for r in trace["windows"]["steady"]}.get(("lru", "none", 0, budget))
            if f11 is None:
                break
            slot = f11[COLUMNS.index("slot_bytes")]
            g[name] = cost_ms(f11, summary["calibration"], slot) - cost_ms(trace["windows"]["bf16"][i], summary["calibration"], slot)
        else:
            g["mean"] = statistics.fmean(g.values())
            out.append(g)
            continue
        out.append(None)
    return out


def choose(summary):
    """At most one candidate a kind, the bounds, and the BF16 question's read costs."""
    b = summary["baseline"]
    base = (b["policy"], b["prefetch"], b["prefetch_n"], b["capacity"])
    keys = [key_of(r) for r in next(iter(summary["traces"].values()))["windows"][WINDOWS[0]]]
    kinds = {
        "policy": [k for k in keys if k[0] != base[0] and k[1:] == base[1:]],
        "prefetch": [k for k in keys if k[1:3] != base[1:3] and k[0] == base[0] and k[3] == base[3]],
        "capacity": [k for k in keys if k[3] != base[3] and k[:3] == base[:3]],
    }
    max_capacity, noise = summary["options"]["max_capacity"], summary["calibration"]["noise_ms"]

    def entry(kind, key):
        e = dict(zip(COLUMNS[:4], key), kind=kind, gain_ms={w: gains(summary, w, key) for w in WINDOWS})
        e["upper_bound"] = key[1] != "none"
        return e

    candidates, bounds = [], []
    for kind, options in kinds.items():
        real = [k for k in options if k[0] not in BOUND_POLICIES and k[1] not in BOUND_PREFETCH and k[3] <= max_capacity]
        bounds += [entry(kind, k) for k in options if k not in real]
        scored = [(sum(gains(summary, w, k)["mean"] for w in WINDOWS), k) for k in real]
        scored = [(s, k) for s, k in scored if max(gains(summary, w, k)["mean"] for w in WINDOWS) >= noise]
        if scored:
            # The largest gain; of equal gains the first in the sweep's order (fewer guesses, fewer slots).
            best = max(scored, key=lambda sk: sk[0])
            candidates.append(entry(kind, best[1]))
    combined = None
    if len(candidates) > 1:
        key = list(base)
        for c in candidates:
            if c["kind"] == "policy":
                key[0] = c["policy"]
            elif c["kind"] == "prefetch":
                key[1], key[2] = c["prefetch"], c["prefetch_n"]
            else:
                key[3] = c["capacity"]
        combined = entry("combined", tuple(key))
    return {"candidates": candidates, "bounds": bounds, "combined": combined, "bf16_gain_ms": bf16_gains(summary)}


# ---- run ----

def reduce_report(path):
    """One row a run, in the sweep's order."""
    report = load_json(path)
    if report.get("schema") != "stbl-cache-sim" or report.get("schema_version") != 1:
        raise Refused(f"{os.path.basename(path)} is not a cache_sim report")
    rows = []
    for run in report["runs"]:
        row = [run[c] for c in COLUMNS]
        row[2] = run["prefetch_n"] if run["prefetch"] == "lookahead" else 0  # the count is a choice only there
        rows.append(row)
    return report["trace"], rows


def simulate(sim, args, out):
    done = subprocess.run([sim, *args, "--json", out], capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused(f"cache_sim {args[0]} failed: {done.stderr.strip()}")
    return reduce_report(out)


def run(a):
    archive = load_json(a.archive)
    switches = archive["switches"]
    if switches["prefetch"] != "none":
        raise Refused("the archive's captures ran with a prefetch mode; the baseline must be the plain cache")
    baseline = {"policy": "lru", "prefetch": "none", "prefetch_n": 0, "capacity": switches["capacity"]}
    capacities = sorted(set(a.capacities) | {baseline["capacity"]})
    modes = ["none", "previous"] + [f"lookahead:{n}" for n in a.lookahead] + ["oracle"]
    summary = {
        "schema": SCHEMA,
        "schema_version": 1,
        "prompt_limit": PROMPT_LIMIT,
        "decode_archive_sha256": sha256_lf(a.archive),
        "options": {"capacities": capacities, "max_capacity": a.max_capacity, "warmup_tokens": a.warmup, "cold_tokens": a.cold_tokens,
                    "lookahead": a.lookahead, "bf16_budgets": a.bf16_budgets, "bf16_slot_bytes": BF16_SLOT_BYTES},
        "calibration": calibrate(archive),
        "baseline": baseline,
        "columns": COLUMNS,
        "traces": {},
    }
    os.makedirs(a.work, exist_ok=True)
    matrix = ["--policies", ",".join(POLICIES), "--prefetch", ",".join(modes), "--capacities", ",".join(map(str, capacities)),
              "--jobs", str(a.jobs)]
    mismatches = []
    for spec in a.trace:
        name, _, path = spec.partition("=")
        if not path or name not in archive["traces"]:
            raise Refused(f"--trace takes NAME=FILE with NAME one of {', '.join(archive['traces'])}, not {spec}")
        if name in summary["traces"]:
            raise Refused(f"duplicate --trace {name}")
        known = archive["traces"][name]
        digest = sha256_file(path)
        if digest != known["sha256"]:
            raise Refused(f"the trace {name} is not the archive's: SHA-256 {digest}")
        def work(part):
            return os.path.join(a.work, f"{name}-{part}.json")

        # As the capture ran: every record from an empty cache.
        header, rows = simulate(a.sim, ["run", "--trace", path, "--capacity", str(baseline["capacity"]), "--policy", "lru",
                                        "--prefill", "count", "--warmup", "0"], work("capture"))
        got = dict(zip(COLUMNS, rows[0]))
        capture = known["capture"]
        validation = {"capacity": baseline["capacity"], "positions": capture["positions"], "simulated_positions": got["tokens"],
                      "device_misses": capture["misses"], "simulated_misses": got["demand_misses"],
                      "device_evictions": capture["evictions"], "simulated_evictions": got["evictions"]}
        validation["match"] = (validation["positions"], validation["device_misses"], validation["device_evictions"]) == \
            (validation["simulated_positions"], validation["simulated_misses"], validation["simulated_evictions"])
        if not validation["match"]:
            mismatches.append(name)
        if a.cold_tokens > header["decode_records"] or a.warmup >= header["decode_records"]:
            raise Refused(f"the trace {name} has {header['decode_records']} decode records: too few for the windows")

        windows, reports = {}, {"capture": sha256_file(work("capture"))}
        runs = {
            "steady": ["--prefill", "warm", "--warmup", str(a.warmup)],
            "cold": ["--prefill", "warm", "--warmup", "0", "--limit", str(a.cold_tokens)],
            "prompt": ["--prefill", "count", "--warmup", "0", "--limit", str(a.cold_tokens)],  # and the cold window
        }
        for window, options in runs.items():
            _, windows[window] = simulate(a.sim, ["sweep", "--trace", path, *matrix, *options], work(window))
            reports[window] = sha256_file(work(window))
        windows["prompt"] = prompt_rows(windows["prompt"], windows["cold"])
        # The memory of an F11 capacity holds this many BF16 slots.
        slot_bytes = windows["steady"][0][COLUMNS.index("slot_bytes")]
        bf16 = [budget * slot_bytes // BF16_SLOT_BYTES for budget in a.bf16_budgets]
        _, windows["bf16"] = simulate(a.sim, ["sweep", "--trace", path, "--policies", "lru", "--prefetch", "none", "--capacities",
                                              ",".join(map(str, bf16)), "--slot-bytes", str(BF16_SLOT_BYTES), *runs["steady"],
                                              "--jobs", str(a.jobs)], work("bf16"))
        reports["bf16"] = sha256_file(work("bf16"))
        summary["traces"][name] = {
            "sha256": digest, "workload": header["workload"], "sample": header.get("sample", ""),
            "layers": header["layers"], "experts": header["experts"], "top_k": header["top_k"],
            "prefill_records": header["prefill_records"], "decode_records": header["decode_records"],
            "validation": validation, "reports_sha256": reports, "windows": windows,
        }
    if not summary["traces"]:
        raise Refused("no --trace given")
    summary.update(choose(summary))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(dump(summary))
    print(table(summary))
    if mismatches:
        raise Refused("the simulator does not reproduce the device's counts on " + ", ".join(mismatches))


def dump(summary):
    """JSON with one row a line, so the file diffs and stays small."""
    def rows_inline(o, indent):
        if isinstance(o, dict):
            pad = " " * (indent + 2)
            return "{\n" + ",\n".join(f"{pad}{json.dumps(k)}: {rows_inline(v, indent + 2)}" for k, v in o.items()) + "\n" + " " * indent + "}"
        if isinstance(o, list) and o and all(isinstance(x, (list, dict)) for x in o):
            pad = " " * (indent + 2)
            return "[\n" + ",\n".join(pad + json.dumps(x) for x in o) + "\n" + " " * indent + "]"
        return json.dumps(o)
    return rows_inline(summary, 0) + "\n"


# ---- check ----

def close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def same(a, b):
    """Equal, with floats compared to rounding."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and close(a, b)
    return a == b


def need(ok, why):
    if not ok:
        raise Refused(why)


def check(a):
    need(os.path.exists(a.summary), f"{os.path.basename(a.summary)} is pending: `run` has not been archived under that name yet")
    archive, s = load_json(a.archive), load_json(a.summary)
    need(s.get("schema") == SCHEMA and s.get("schema_version") == 1, "not a cache-sim-candidates summary")
    need(s["decode_archive_sha256"] == sha256_lf(a.archive), "the summary was made from another decode archive")
    need(s["columns"] == COLUMNS, "the summary's columns are not this script's")
    need(s["prompt_limit"] == PROMPT_LIMIT, "the summary does not say what the prompt's counts leave out")
    need(same(s["calibration"], calibrate(archive)), "the calibration is not what the archive's runs give")
    o, b = s["options"], s["baseline"]
    need(b == {"policy": "lru", "prefetch": "none", "prefetch_n": 0, "capacity": archive["switches"]["capacity"]},
         "the baseline is not the archive's configuration")
    modes = [("none", 0), ("previous", 0)] + [("lookahead", n) for n in o["lookahead"]] + [("oracle", 0)]
    matrix = [(p, m, n, c) for p in POLICIES for m, n in modes for c in o["capacities"]]
    need(b["capacity"] in o["capacities"] and s["traces"], "the sweep leaves out the baseline or every trace")
    for name, t in s["traces"].items():
        known = archive["traces"].get(name)
        need(known is not None and t["sha256"] == known["sha256"], f"{name}: not a trace of the archive")
        v, capture = t["validation"], known["capture"]
        need((v["capacity"], v["positions"], v["device_misses"], v["device_evictions"]) ==
             (b["capacity"], capture["positions"], capture["misses"], capture["evictions"]), f"{name}: the device counts are not the archive's")
        need(v["match"] and (v["simulated_positions"], v["simulated_misses"], v["simulated_evictions"]) ==
             (v["positions"], v["device_misses"], v["device_evictions"]), f"{name}: the simulator did not reproduce the device's counts")
        need(v["positions"] == t["prefill_records"] + t["decode_records"], f"{name}: the capture ran other positions than the trace holds")
        per_token = t["layers"] * t["top_k"]
        tokens = {"steady": t["decode_records"] - o["warmup_tokens"], "cold": o["cold_tokens"], "prompt": t["prefill_records"]}
        tokens["bf16"] = tokens["steady"]
        need(list(t["windows"]) == WINDOWS + ["prompt", "bf16"], f"{name}: not the windows steady, cold, prompt and bf16")
        slot_bytes = set()
        for window, rows in t["windows"].items():
            runs = {}
            for row in rows:
                r = dict(zip(COLUMNS, row))
                where = f"{name} {window} {label(key_of(row))}"
                need(len(row) == len(COLUMNS) and key_of(row) not in runs, f"{where}: a malformed or repeated row")
                runs[key_of(row)] = r
                need(r["tokens"] == tokens[window], f"{where}: {r['tokens']} tokens counted, not {tokens[window]}")
                need(r["hits"] + r["prefetch_hits"] + r["demand_misses"] == r["tokens"] * per_token, f"{where}: the lookups do not add up")
                need(r["prefetch_reads"] == r["prefetch_hits"] + r["wasted_prefetches"], f"{where}: the prefetch reads do not add up")
                need(r["stalled_layers"] <= r["demand_misses"] and (r["stalled_layers"] > 0) == (r["demand_misses"] > 0),
                     f"{where}: the stalled layers do not go with the misses")
                need(r["prefetch"] != "none" or r["prefetch_reads"] == 0, f"{where}: reads without a prefetch mode")
                need(r["prefetch"] != "oracle" or r["wasted_prefetches"] == 0, f"{where}: the oracle wasted a read")
                need(r["evictions"] <= r["demand_misses"] + r["prefetch_reads"], f"{where}: more evictions than reads")
            if window == "bf16":
                want = [("lru", "none", 0, budget * min(slot_bytes) // BF16_SLOT_BYTES) for budget in o["bf16_budgets"]]
                need(list(runs) == want and all(r["slot_bytes"] == o["bf16_slot_bytes"] == BF16_SLOT_BYTES for r in runs.values()),
                     f"{name}: the BF16 runs are not the budgets' slot counts")
                continue
            need(list(runs) == matrix, f"{name} {window}: not the whole sweep in its order")
            slot_bytes |= {r["slot_bytes"] for r in runs.values()}
            need(len(slot_bytes) == 1, f"{name}: runs of more than one slot size")
        if a.work:
            for part, digest in t["reports_sha256"].items():
                path = os.path.join(a.work, f"{name}-{part}.json")
                need(os.path.exists(path) and sha256_file(path) == digest, f"{name}: the {part} report is not the one the summary was made from")
                if part != "capture":
                    rows = reduce_report(path)[1]
                    if part == "prompt":
                        rows = prompt_rows(rows, t["windows"]["cold"])
                    need(rows == t["windows"][part], f"{name}: the {part} rows are not the report's")
        need(sorted(t["reports_sha256"]) == sorted(["capture", *t["windows"]]), f"{name}: not one report a replay")
        # The prompt and the cold window are one replay from an empty cache.
        misses = COLUMNS.index("demand_misses")
        first = {key_of(p): p[misses] + r[misses] for p, r in zip(t["windows"]["prompt"], t["windows"]["cold"])}
        # The capture's replay is its baseline run, longer.
        need(first[tuple(b[c] for c in COLUMNS[:4])] <= v["simulated_misses"], f"{name}: the first windows miss more than the whole capture")
        # Belady's pick is optimal for demand reads alone and for counts that start with the cache
        # empty. After a warm-up another policy can miss less: it paid for that during the warm-up.
        for c in o["capacities"]:
            need(all(first[("belady", "none", 0, c)] <= first[(p, "none", 0, c)] for p in POLICIES),
                 f"{name}: belady misses more than another policy from an empty cache at {c}")
    need(len({(t["layers"], t["experts"], t["top_k"]) for t in s["traces"].values()}) == 1, "the traces are of different shapes")
    chosen = choose(s)
    for part in ("candidates", "bounds", "combined", "bf16_gain_ms"):
        need(same(s[part], chosen[part]), f"the {part} are not what the rows give")
    print(f"{a.summary}: {len(s['traces'])} traces, {sum(len(r) for t in s['traces'].values() for r in t['windows'].values())} runs "
          f"add up; {len(s['candidates'])} candidates")


# ---- table ----

def table(s):
    names = list(s["traces"])
    c = s["calibration"]
    out = ["Calibration from the decode archive's runs without prefetch:", ""]
    for field, unit in (("wait_ms_per_demand_miss", "ms of slot wait a demand miss"), ("gpu_ms_per_read", "ms of GPU time a read")):
        v = c[field]
        out.append(f"- {v['value']:.3f} {unit} (median of {v['points']} runs, {v['min']:.3f} to {v['max']:.3f})")
    out += [f"- {c['noise_ms']:.2f} ms: the closest two timing runs of one configuration", "", "Simulator against the device's capture runs:", "",
            "| Trace | Positions | Misses: device, simulator | Evictions: device, simulator |", "|---|---:|---:|---:|"]
    for name in names:
        v = s["traces"][name]["validation"]
        out.append(f"| {name} | {v['positions']:,} | {v['device_misses']:,}, {v['simulated_misses']:,} | "
                   f"{v['device_evictions']:,}, {v['simulated_evictions']:,} |")
    col = {name: i for i, name in enumerate(COLUMNS)}
    base = tuple(s["baseline"][k] for k in COLUMNS[:4])
    for window in WINDOWS:
        out += ["", f"Window {window}: demand misses, reads and expected gain in ms, a token ({', '.join(names)}; mean gain):", "",
                "| Policy, prefetch, capacity | Demand misses | Reads | Gain | Mean |", "|---|---:|---:|---:|---:|"]
        first = s["traces"][names[0]]["windows"][window]
        rows = {name: {key_of(r): r for r in s["traces"][name]["windows"][window]} for name in names}
        for row in first:
            key = key_of(row)
            def per(f):
                return ", ".join("%.1f" % (f(rows[name][key]) / rows[name][key][col["tokens"]]) for name in names)
            g = gains(s, window, key)
            name_gains = ", ".join("%+.2f" % g[name] for name in names)
            out.append(f"| {label(key)}{' (baseline)' if key == base else ''} | {per(lambda r: r[col['demand_misses']])} | "
                       f"{per(lambda r: r[col['demand_misses']] + r[col['prefetch_reads']])} | {name_gains} | {g['mean']:+.2f} |")
    out += ["", f"Window prompt: demand misses and reads of the whole prompt ({', '.join(names)}). {s['prompt_limit']}", "",
            "| Policy, prefetch, capacity | Demand misses | Reads |", "|---|---:|---:|"]
    for rows in zip(*(s["traces"][name]["windows"]["prompt"] for name in names)):
        demand = ", ".join(f"{r[col['demand_misses']]:,}" for r in rows)
        reads = ", ".join(f"{r[col['demand_misses']] + r[col['prefetch_reads']]:,}" for r in rows)
        out.append(f"| {label(key_of(rows[0]))}{' (baseline)' if key_of(rows[0]) == base else ''} | {demand} | {reads} |")
    out += ["", "BF16 slots in the memory of an F11 capacity, window steady (LRU, no prefetch): demand misses and MB read a token, "
            "and the gain in read cost against the F11 capacity:", "",
            "| F11 slots | BF16 slots | Demand misses | MB read | Gain | Mean |", "|---:|---:|---:|---:|---:|---:|"]
    for i, (budget, g) in enumerate(zip(s["options"]["bf16_budgets"], s["bf16_gain_ms"])):
        cells = [s["traces"][name]["windows"]["bf16"][i] for name in names]
        misses = ", ".join("%.1f" % (r[col["demand_misses"]] / r[col["tokens"]]) for r in cells)
        mb = ", ".join("%.0f" % (r[col["demand_misses"]] * r[col["slot_bytes"]] / r[col["tokens"]] / 1e6) for r in cells)
        gain = ", ".join("%+.2f" % g[name] for name in names) if g else "not swept"
        mean = "%+.2f" % g["mean"] if g else ""
        out.append(f"| {budget:,} | {cells[0][col['capacity']]:,} | {misses} | {mb} | {gain} | {mean} |")
    for part in ("candidates", "bounds"):
        out += ["", f"{part.capitalize()} (gain in ms a token: steady mean, cold mean):", ""]
        entries = s[part] + ([s["combined"]] if part == "candidates" and s["combined"] else [])
        for e in entries:
            key = tuple(e[k] for k in COLUMNS[:4])
            out.append(f"- {e['kind']}: {label(key)}: {e['gain_ms']['steady']['mean']:+.2f}, {e['gain_ms']['cold']['mean']:+.2f}"
                       f"{' (upper bound)' if e['upper_bound'] else ''}")
        if not entries:
            out.append("- none")
    return "\n".join(out)


def numbers(text):
    return [int(x) for x in text.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sim", required=True)
    r.add_argument("--archive", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--trace", action="append", default=[])
    r.add_argument("--capacities", type=numbers, default=[2048, 3072, 4096, 5120, 6144, 6857])
    r.add_argument("--max-capacity", type=int, default=6144, help="the most slots a candidate may take")
    r.add_argument("--warmup", type=int, default=200, help="decode tokens before the steady window")
    r.add_argument("--cold-tokens", type=int, default=512, help="decode tokens after the prompt in the cold window")
    r.add_argument("--lookahead", type=numbers, default=[8, 16, 28])
    r.add_argument("--bf16-budgets", type=numbers, default=[5120, 6144, 6857], help="F11 capacities whose memory BF16 slots get")
    r.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    c = sub.add_parser("check")
    c.add_argument("--archive", required=True)
    c.add_argument("--work", help="the directory of the run's sweep reports")
    c.add_argument("summary")
    t = sub.add_parser("table")
    t.add_argument("summary")
    a = p.parse_args()
    try:
        if a.command == "run":
            run(a)
        elif a.command == "check":
            check(a)
        else:
            print(table(load_json(a.summary)))
    except Refused as e:
        print(f"sim_candidates {a.command}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
