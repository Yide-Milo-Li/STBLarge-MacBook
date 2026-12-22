"""Host test of sim_candidates.py: three synthetic traces stand in for the captured ones, and a
decode archive is written around them whose device counts are the simulator's own, so the run
must find them reproduced. Then the summary is checked, tampered with, and each tampering must
be refused for its reason.

Usage: test_sim_candidates.py --sim CACHE_SIM --trace-tool TRACE_TOOL --tmp DIR
"""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "sim_candidates.py")
CAPACITY = 60
failures = 0
checks = 0


def expect(ok, what):
    global failures, checks
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


def call(*args):
    return subprocess.run([sys.executable, "-B", SCRIPT, *args], capture_output=True, text=True)


def refused(done, fragment, what):
    expect(done.returncode == 1 and fragment in done.stderr, f"{what}: expected a refusal naming '{fragment}', got status "
           f"{done.returncode}: {done.stderr.strip()}")


def times(wait_us, gpu_us, wall_us=50000.0):
    return {"read_wait_us": {"mean": wait_us}, "gpu_us": {"mean": gpu_us}, "wall_us": {"median": wall_us}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", required=True)
    p.add_argument("--trace-tool", required=True)
    p.add_argument("--tmp", required=True)
    a = p.parse_args()
    tmp = os.path.join(a.tmp, "candidates")
    os.makedirs(tmp, exist_ok=True)

    # Three traces of one shape, with look-ahead scores and prompts of different lengths.
    traces = {}
    archive = {
        "switches": {"capacity": CAPACITY, "readers": 8, "prefetch": "none"},
        "check1": {"prompt_tokens": 10, "tokens": 20},
        "traces": {},
        # 30 positions a pass. Each miss costs 0.5 ms of wait in every pass; the first pass of 300
        # misses against the last of 90 has 7 more misses a token and 1.4, 0.7 and 2.1 ms more
        # GPU time: 0.2, 0.1 and 0.3 ms a read. The two gd runs end 0.2 ms apart, the scalar ones 5.
        "timing": [
            {"revision": "a", "pair": "gd", "positions": 30,
             "pass1": {"misses": 300, **times(5000, 31400)}, "pass2": {"misses": 90, **times(1500, 30000)},
             "pass3": {"misses": 90, **times(1500, 30000, 44000)}},
            {"revision": "a", "pair": "gd", "positions": 30,
             "pass1": {"misses": 300, **times(5000, 30700)}, "pass2": {"misses": 90, **times(1500, 30000)},
             "pass3": {"misses": 90, **times(1500, 30000, 44200)}},
            {"revision": "a", "pair": "scalar", "positions": 30,
             "pass1": {"misses": 300, **times(5000, 32100)}, "pass2": {"misses": 90, **times(1500, 30000)},
             "pass3": {"misses": 90, **times(1500, 30000, 50000)}},
            {"revision": "a", "pair": "scalar", "positions": 30,
             "pass1": {"misses": 300, **times(5000, 32100)}, "pass2": {"misses": 90, **times(1500, 30000)},
             "pass3": {"misses": 90, **times(1500, 30000, 55000)}},
            {"revision": "b", "pair": "gd", "positions": 30,
             "pass1": {"misses": 300, **times(5000, 32100)}, "pass2": {"misses": 90, **times(1500, 30000)},
             "pass3": {"misses": 90, **times(1500, 30000, 40000)}},
        ],
        # 20 misses a token against 10: 0.6 ms a miss in the first, 0.5 in the second, 3 ms of GPU apart.
        "quiet_session": {"first_pass": [{"capacity": 30, "misses": 600, **times(12000, 33000)},
                                         {"capacity": 60, "misses": 300, **times(5000, 30000)}]},
    }
    for name, prefill, seed in (("chat", 3, 11), ("code", 5, 12), ("long", 40, 13)):
        path = os.path.join(tmp, f"{name}.trace")
        subprocess.run([a.trace_tool, "synth", "--out", path, "--shape", "4,32,4", "--prefill", str(prefill), "--decode", "300",
                        "--seed", str(seed), "--lookahead", "0.6"], check=True, capture_output=True)
        counts = os.path.join(tmp, f"{name}-device.json")
        subprocess.run([a.sim, "run", "--trace", path, "--capacity", str(CAPACITY), "--prefill", "count", "--warmup", "0", "--json", counts],
                       check=True, capture_output=True)
        with open(counts, encoding="utf-8") as f:
            device = json.load(f)["runs"][0]
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        traces[name] = path
        archive["traces"][name] = {"sha256": digest, "capture": {
            "positions": prefill + 300, "misses": device["demand_misses"], "evictions": device["evictions"],
            **times(500.0 * device["demand_misses"] / (prefill + 300), 30000)}}
    archive_path = os.path.join(tmp, "decode.json")

    def write(path, value):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, indent=1)

    write(archive_path, archive)
    work, out = os.path.join(tmp, "work"), os.path.join(tmp, "summary.json")
    options = ["--capacities", "40,80,90,100", "--max-capacity", "90", "--warmup", "50", "--cold-tokens", "100", "--lookahead", "4,8",
               "--bf16-budgets", "60,80,95", "--jobs", "2"]
    run_args = ["run", "--sim", a.sim, "--archive", archive_path, "--work", work, "--out", out,
                *[x for name, path in traces.items() for x in ("--trace", f"{name}={path}")], *options]
    done = call(*run_args)
    expect(done.returncode == 0, f"run failed: {done.stderr.strip()}")
    if done.returncode != 0:
        return 1
    with open(out, encoding="utf-8") as f:
        text = f.read()
    summary = json.loads(text)
    expect("\\" not in text and "/" not in text, "the summary names a path")

    # The calibration, worked out above: the medians of 20 waits and 6 GPU differences.
    c = summary["calibration"]
    expect(abs(c["wait_ms_per_demand_miss"]["value"] - 0.5) < 1e-12 and c["wait_ms_per_demand_miss"]["points"] == 20, "the wait a miss")
    expect(abs(c["wait_ms_per_demand_miss"]["max"] - 0.6) < 1e-12 and abs(c["wait_ms_per_demand_miss"]["min"] - 0.5) < 1e-12,
           "the smallest and the largest wait a miss")
    expect(abs(c["gpu_ms_per_read"]["value"] - 0.3) < 1e-12 and c["gpu_ms_per_read"]["points"] == 6, "the GPU time a read")
    expect(abs(c["gpu_ms_per_read"]["min"] - 0.1) < 1e-12, "the smallest GPU time a read")
    expect(abs(c["noise_ms"] - 0.2) < 1e-9, "the noise is the closest pair of one revision and pair")

    expect(summary["baseline"] == {"policy": "lru", "prefetch": "none", "prefetch_n": 0, "capacity": CAPACITY}, "the baseline")
    expect(summary["options"]["capacities"] == [40, 60, 80, 90, 100], "the baseline's capacity joins the sweep")
    for name, t in summary["traces"].items():
        expect(t["validation"]["match"] and t["validation"]["simulated_misses"] == archive["traces"][name]["capture"]["misses"],
               f"{name}: the capture counts")
        expect([len(t["windows"][w]) for w in ("steady", "cold", "prompt", "bf16")] == [3 * 5 * 5] * 3 + [3], f"{name}: the sweep's size")
        slots = [row[3] for row in t["windows"]["bf16"]]
        expect(slots == [41, 55, 66], f"{name}: the BF16 slot counts")  # 60, 80 and 95 x 4,374,528 / 6,291,456, rounded down
        expect([t["windows"][w][0][5] for w in ("steady", "cold", "prompt")] == [250, 100, t["prefill_records"]], f"{name}: the windows' tokens")
    expect("one position a forward" in summary["prompt_limit"], "the summary says what the prompt's counts leave out")
    kinds = [e["kind"] for e in summary["candidates"]]
    expect(len(kinds) == len(set(kinds)) <= 3 and set(kinds) <= {"policy", "prefetch", "capacity"}, "at most one candidate a kind")
    for e in summary["candidates"]:
        expect(e["policy"] != "belady" and e["prefetch"] != "oracle" and e["capacity"] <= 90, "a bound among the candidates")
        expect(max(e["gain_ms"][w]["mean"] for w in ("steady", "cold")) >= c["noise_ms"], "a candidate below the noise")
        expect(e["upper_bound"] == (e["prefetch"] != "none"), "a prefetch gain is an upper bound")
    bound_keys = {(e["policy"], e["prefetch"], e["capacity"]) for e in summary["bounds"]}
    expect(bound_keys == {("belady", "none", CAPACITY), ("lru", "oracle", CAPACITY), ("lru", "none", 100)}, "the bounds")
    # More slots never cost the plain cache a read here, so the largest capacity allowed gains most.
    capacity = [e for e in summary["candidates"] if e["kind"] == "capacity"]
    expect(len(capacity) == 1 and capacity[0]["capacity"] == 90, "the capacity candidate")
    expect((summary["combined"] is None) == (len(kinds) < 2), "the combined run")

    # The gains, from the rows: 0.5 ms a demand miss and 0.3 ms a read, a token, against the
    # baseline's row (lru, none, 60) of the same trace and window.
    def cost(row, scale=1.0):
        tokens, demand, reads = row[5], row[8], row[8] + row[10]
        return scale * (0.5 * demand + 0.3 * reads) / tokens

    def row_of(name, window, key):
        return next(r for r in summary["traces"][name]["windows"][window] if tuple(r[:4]) == key)

    base_key = ("lru", "none", 0, CAPACITY)
    for e in summary["candidates"] + summary["bounds"]:
        key = (e["policy"], e["prefetch"], e["prefetch_n"], e["capacity"])
        for window in ("steady", "cold"):
            want = [cost(row_of(name, window, base_key)) - cost(row_of(name, window, key)) for name in traces]
            got = e["gain_ms"][window]
            expect(all(abs(got[name] - w) < 1e-9 for name, w in zip(traces, want)) and abs(got["mean"] - sum(want) / 3) < 1e-9,
                   f"the gain of {key} in the {window} window")
    oracle = next(e for e in summary["bounds"] if e["prefetch"] == "oracle")
    expect(row_of("chat", "steady", ("lru", "oracle", 0, CAPACITY))[10] > 0 and oracle["upper_bound"], "the oracle's reads are counted")
    # A BF16 read is 6,291,456 / 4,374,528 of an F11 read in both costs; 95 slots were not swept.
    bf16 = summary["bf16_gain_ms"]
    expect(len(bf16) == 3 and bf16[2] is None, "the BF16 budgets")
    for i, budget in enumerate((60, 80)):
        want = [cost(row_of(name, "steady", ("lru", "none", 0, budget))) -
                cost(summary["traces"][name]["windows"]["bf16"][i], 6291456 / 4374528) for name in traces]
        expect(all(abs(bf16[i][name] - w) < 1e-9 for name, w in zip(traces, want)) and bf16[i]["mean"] < 0, f"the BF16 gain at {budget}")

    # The steady window replays the prompt before its warm-up. The long trace's 40 prompt records
    # change what the tail policy's use counts hold afterwards, so its row tells the two apart.
    def tail_hits(prefill):
        report = os.path.join(tmp, f"tail-{prefill}.json")
        subprocess.run([a.sim, "run", "--trace", traces["long"], "--capacity", str(CAPACITY), "--policy", "tail", "--prefill", prefill,
                        "--warmup", "50", "--json", report], check=True, capture_output=True)
        with open(report, encoding="utf-8") as f:
            return json.load(f)["runs"][0]["hits"]

    # The cold window counts what follows the prompt, the prompt window the prompt: the two together
    # are the replay of both from an empty cache, whatever the policy and the prefetch mode.
    def counted(prefill, policy, prefetch):
        report = os.path.join(tmp, f"first-{prefill}.json")
        subprocess.run([a.sim, "run", "--trace", traces["long"], "--capacity", str(CAPACITY), "--policy", policy, "--prefetch", prefetch,
                        "--prefill", prefill, "--warmup", "0", "--limit", "100", "--json", report], check=True, capture_output=True)
        with open(report, encoding="utf-8") as f:
            counts = json.load(f)["runs"][0]
        return [counts[c] for c in summary["columns"][5:]]

    for policy, prefetch, key in (("lru", "none", base_key), ("tail", "lookahead:4", ("tail", "lookahead", 4, CAPACITY))):
        cold, prompt = row_of("long", "cold", key)[5:], row_of("long", "prompt", key)[5:]
        expect(cold == counted("warm", policy, prefetch), f"{policy}, {prefetch}: the cold window counts the decode tokens alone")
        expect([p + c for p, c in zip(prompt, cold)] == counted("count", policy, prefetch) and prompt[3] > 0,
               f"{policy}, {prefetch}: the prompt's counts")

    expect(tail_hits("warm") != tail_hits("skip"), "the long trace's prompt changes nothing: the test cannot tell the modes apart")
    expect(row_of("long", "steady", ("tail", "none", 0, CAPACITY))[6] == tail_hits("warm"), "the steady window replays the prompt")

    done = call("check", "--archive", archive_path, "--work", work, out)
    expect(done.returncode == 0 and "add up" in done.stdout, f"check failed: {done.stderr.strip()}")
    # The archive's digest does not depend on a checkout's line endings.
    crlf_path = os.path.join(tmp, "decode-crlf.json")
    with open(archive_path, "rb") as f, open(crlf_path, "wb") as g:
        g.write(f.read().replace(b"\n", b"\r\n"))
    expect(call("check", "--archive", crlf_path, out).returncode == 0, "the check against the archive with CRLF line ends")
    done = call("check", "--archive", archive_path, out)
    expect(done.returncode == 0, f"check without the reports failed: {done.stderr.strip()}")
    done = call("table", out)
    expect(done.returncode == 0 and "| lru, none, 60 (baseline) |" in done.stdout and "| 80 | 55 |" in done.stdout and
           "| 95 | 66 |" in done.stdout and "not swept" in done.stdout and summary["prompt_limit"] in done.stdout, "the table")
    refused(call("check", "--archive", archive_path, os.path.join(tmp, "never-archived.json")), "never-archived.json is pending",
            "the check of a summary that does not exist")

    # Tamperings of the summary, each refused for its reason.
    def tampered(edit, fragment, what, with_work=False):
        bad = copy.deepcopy(summary)
        edit(bad)
        path = os.path.join(tmp, "tampered.json")
        write(path, bad)
        refused(call("check", "--archive", archive_path, *(["--work", work] if with_work else []), path), fragment, what)

    def chat(s):
        return s["traces"]["chat"]

    def row_edit(window, index, column, delta):
        def edit(s):
            chat(s)["windows"][window][index][column] += delta
        return edit

    tampered(row_edit("steady", 0, 6, 1), "do not add up", "a hit added")
    # Row 1 is the baseline (lru, none, 60); row 35 is tail, lookahead:4, 40, which nothing derived reads.
    tampered(lambda s: (row_edit("steady", 1, 6, -1)(s), row_edit("steady", 1, 8, 1)(s)), "are not what the rows give",
             "a hit of the baseline's row turned into a miss")
    tampered(lambda s: (row_edit("steady", 35, 6, -1)(s), row_edit("steady", 35, 8, 1)(s)), "rows are not the report's",
             "a hit turned into a miss in a row no candidate reads", with_work=True)
    tampered(row_edit("cold", 3, 5, 1), "tokens counted", "a token added")
    tampered(row_edit("steady", 0, 10, 1), "prefetch reads do not add up", "a prefetch read no count explains")
    # Row 20 is lru, oracle, 40.
    tampered(lambda s: (row_edit("steady", 20, 10, 1)(s), row_edit("steady", 20, 11, 1)(s)), "the oracle wasted a read", "a wasted oracle read")
    tampered(row_edit("steady", 0, 9, 100000), "stalled layers do not go with the misses", "more stalled layers than misses")
    tampered(row_edit("steady", 0, 12, 100000), "more evictions than reads", "more evictions than reads")

    # Row 50 is belady, none, 40, set to one miss more than lru's row 0. The prompt starts from an
    # empty cache, where belady is a bound. The steady window follows a warm-up, where it is not.
    def belady_worse(window):
        def edit(s):
            rows, cold = chat(s)["windows"][window], chat(s)["windows"]["cold"]
            extra = rows[0][8] + 1 - rows[50][8] + (cold[0][8] - cold[50][8] if window == "prompt" else 0)
            rows[50][8] += extra
            rows[50][6] -= extra
        return edit
    tampered(belady_worse("prompt"), "belady misses more", "belady above lru from an empty cache")
    after_warmup = copy.deepcopy(summary)
    belady_worse("steady")(after_warmup)
    write(os.path.join(tmp, "after-warmup.json"), after_warmup)
    done = call("check", "--archive", archive_path, os.path.join(tmp, "after-warmup.json"))
    expect(done.returncode == 0, f"belady above lru after a warm-up: {done.stderr.strip()}")
    tampered(lambda s: s.update(prompt_limit=""), "what the prompt's counts leave out", "the prompt's limit dropped")
    tampered(lambda s: chat(s)["windows"].pop("bf16"), "not the windows", "a window dropped")
    tampered(lambda s: s["columns"].reverse(), "columns", "other columns")
    tampered(lambda s: s["traces"]["code"].update(top_k=2), "do not add up", "another shape")
    tampered(lambda s: s["bf16_gain_ms"].pop(), "bf16_gain_ms are not", "a BF16 gain dropped")
    tampered(lambda s: s["options"]["capacities"].remove(CAPACITY), "leaves out the baseline", "a sweep without the baseline's capacity")
    tampered(lambda s: chat(s).update(decode_records=chat(s)["decode_records"] + 1), "capture ran other positions", "another record count")

    def repeated(s):
        chat(s)["windows"]["steady"][3] = list(chat(s)["windows"]["steady"][2])
    tampered(repeated, "a malformed or repeated row", "a row twice")
    tampered(lambda s: (row_edit("steady", 0, 6, -1)(s), row_edit("steady", 0, 7, 1)(s), row_edit("steady", 0, 10, 1)(s)),
             "reads without a prefetch mode", "a prefetch hit without a prefetch mode")
    tampered(row_edit("steady", 3, 4, 1), "more than one slot size", "another slot size in the sweep")
    tampered(lambda s: chat(s)["reports_sha256"].pop("cold"), "not one report a replay", "a report's digest dropped")
    tampered(lambda s: (row_edit("prompt", 1, 8, 100000)(s), row_edit("prompt", 1, 6, -100000)(s)), "first windows miss more",
             "more misses in the first windows than the capture has")
    tampered(lambda s: (row_edit("prompt", 35, 6, -1)(s), row_edit("prompt", 35, 8, 1)(s)), "the prompt rows are not the report's",
             "a hit turned into a miss in the prompt", with_work=True)
    tampered(lambda s: s["traces"]["code"].update(experts=64), "different shapes", "a trace of another shape")
    tampered(lambda s: chat(s)["windows"]["steady"].pop(), "not the whole sweep", "a run dropped")
    tampered(lambda s: chat(s)["windows"]["steady"].reverse(), "not the whole sweep", "the sweep reordered")
    tampered(row_edit("bf16", 1, 3, 1), "budgets' slot counts", "another BF16 slot count")
    tampered(lambda s: chat(s)["validation"].update(simulated_misses=chat(s)["validation"]["simulated_misses"] + 1), "did not reproduce",
             "a simulated count that is not the device's")
    tampered(lambda s: chat(s)["validation"].update(device_misses=1), "device counts are not the archive's", "another device count")
    tampered(lambda s: chat(s).update(sha256="0" * 64), "not a trace of the archive", "another trace")
    tampered(lambda s: s["calibration"]["gpu_ms_per_read"].update(value=0.05), "calibration", "another calibration")
    tampered(lambda s: s["calibration"].update(noise_ms=0.0), "calibration", "another noise")
    tampered(lambda s: s["baseline"].update(capacity=80), "baseline", "another baseline")
    tampered(lambda s: s["candidates"].pop(), "candidates are not", "a candidate dropped")
    tampered(lambda s: s["candidates"][0]["gain_ms"]["steady"].update(mean=99.0), "candidates are not", "another gain")
    tampered(lambda s: s["bounds"].clear(), "bounds are not", "the bounds dropped")
    tampered(lambda s: s.update(decode_archive_sha256="0" * 64), "another decode archive", "another archive")
    tampered(lambda s: chat(s)["reports_sha256"].update(steady="0" * 64), "is not the one the summary was made from", "another report",
             with_work=True)
    tampered(lambda s: s.update(schema="other"), "not a cache-sim-candidates summary", "another schema")

    # A run against device counts the simulator does not give, another trace file and a bad name.
    wrong_path, wrong_out = os.path.join(tmp, "decode-wrong.json"), os.path.join(tmp, "summary-wrong.json")
    bad_run = [wrong_path if x == archive_path else wrong_out if x == out else x for x in run_args]
    for count in ("misses", "evictions", "positions"):
        wrong = copy.deepcopy(archive)
        wrong["traces"]["code"]["capture"][count] += 1
        write(wrong_path, wrong)
        refused(call(*bad_run), "does not reproduce the device's counts on code", f"a run against other device {count}")
        with open(wrong_out, encoding="utf-8") as f:
            expect(not json.load(f)["traces"]["code"]["validation"]["match"], f"the mismatch in the {count} is recorded")
        refused(call("check", "--archive", wrong_path, wrong_out), "did not reproduce", f"the summary of a mismatch in the {count}")

    prefetching = copy.deepcopy(archive)
    prefetching["switches"]["prefetch"] = "oracle"
    write(wrong_path, prefetching)
    refused(call(*bad_run), "ran with a prefetch mode", "an archive whose captures prefetched")

    # Reads that cost the GPU nothing: the first and the last pass take the same GPU time, and so do
    # the quiet runs. A look-ahead prefetch then gains what its fewer demand misses save, which makes
    # a second candidate, and the two together are reported as the combined run.
    free = copy.deepcopy(archive)
    for run in free["timing"]:
        run["pass1"]["gpu_us"]["mean"] = run["pass3"]["gpu_us"]["mean"]
    free["quiet_session"]["first_pass"][0]["gpu_us"]["mean"] = free["quiet_session"]["first_pass"][1]["gpu_us"]["mean"]
    write(wrong_path, free)
    done = call(*bad_run)
    expect(done.returncode == 0, f"a run with free reads failed: {done.stderr.strip()}")
    with open(wrong_out, encoding="utf-8") as f:
        both = json.load(f)
    expect(both["calibration"]["gpu_ms_per_read"]["value"] == 0.0, "reads that cost no GPU time")
    by_kind = {e["kind"]: e for e in both["candidates"]}
    expect(set(by_kind) >= {"prefetch", "capacity"} and by_kind["prefetch"]["prefetch"] == "lookahead", "a prefetch candidate beside the capacity")
    combined = both["combined"]
    expect(combined is not None and combined["kind"] == "combined" and combined["upper_bound"] and
           (combined["prefetch"], combined["prefetch_n"], combined["capacity"]) ==
           (by_kind["prefetch"]["prefetch"], by_kind["prefetch"]["prefetch_n"], by_kind["capacity"]["capacity"]) and
           combined["policy"] == by_kind.get("policy", {"policy": "lru"})["policy"], "the combined run takes each candidate's change")
    if combined:
        rows = {tuple(r[:4]): r for r in both["traces"]["chat"]["windows"]["steady"]}
        key = (combined["policy"], combined["prefetch"], combined["prefetch_n"], combined["capacity"])
        want = 0.5 * (rows[base_key][8] / rows[base_key][5] - rows[key][8] / rows[key][5])
        expect(abs(combined["gain_ms"]["steady"]["chat"] - want) < 1e-9 and
               combined["gain_ms"]["steady"]["mean"] > by_kind["capacity"]["gain_ms"]["steady"]["mean"], "the combined run's gain")
    expect(call("check", "--archive", wrong_path, wrong_out).returncode == 0, "the check of a summary with a combined run")

    # A session whose closest two runs are 10 ms apart: no change the simulator expects can be shown.
    noisy = copy.deepcopy(archive)
    noisy["timing"][1]["pass3"]["wall_us"]["median"] = 54000.0
    noisy["timing"][3]["pass3"]["wall_us"]["median"] = 60000.0
    write(wrong_path, noisy)
    done = call(*bad_run)
    expect(done.returncode == 0 and "Candidates (gain in ms a token: steady mean, cold mean):\n\n- none" in done.stdout, "a noisy session's run")
    with open(wrong_out, encoding="utf-8") as f:
        quiet = json.load(f)
    expect(abs(quiet["calibration"]["noise_ms"] - 10.0) < 1e-9 and quiet["candidates"] == [] and quiet["combined"] is None and
           len(quiet["bounds"]) == 3, "no candidate below the noise")
    expect(call("check", "--archive", wrong_path, wrong_out).returncode == 0, "the check of a summary without candidates")
    swapped = [x.replace(f"chat={traces['chat']}", f"chat={traces['code']}") for x in run_args]
    refused(call(*swapped), "the trace chat is not the archive's", "another file under a trace's name")
    refused(call(*[x.replace("chat=", "story=") for x in run_args]), "--trace takes NAME=FILE", "a name the archive does not have")
    refused(call(*run_args, "--trace", f"chat={traces['chat']}"), "duplicate --trace chat", "a trace named twice")
    refused(call(*run_args[:run_args.index("--trace")], *options), "no --trace given", "no trace")
    short = [x if x != "100" or run_args[i - 1] != "--cold-tokens" else "301" for i, x in enumerate(run_args)]
    refused(call(*short), "too few for the windows", "a cold window past the trace")

    if failures:
        print(f"{failures} of {checks} checks failed", file=sys.stderr)
        return 1
    print(f"sim_candidates tests passed ({checks} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
