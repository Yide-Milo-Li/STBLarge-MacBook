"""Checks 1 and 2 of CONTRIBUTING.md on the Metal engine, as one recorded session.

  run_suite_session.py check1 --out DIR --model CKPT [--tokens 256] [--prompt TEXT]
  run_suite_session.py run --out DIR --bench BENCH --model CKPT [--samples NAME ...] [--tokens 512]
                           [--rounds 2] [--set NAME=VALUE ...] [--lib stbl/libstbl.so] [--pause 20]
                           [--quiet-seconds 600] [--busy REGEX] [--allow-busy] [--allow-battery]
                           [--allow-changes]
  run_suite_session.py parity DIR [--cuda CUDA_OUT]
  run_suite_session.py check DIR
  run_suite_session.py archive DIR DEST

`check1` runs stbl/run.py twice and scripts/compare.py over the two files, and writes
DIR/check1.json with the comparison's last line and the SHA-256 of each file.

`run` is the short speed check: every sample of scripts/bench_suite.py once a round, each in its
own process and so from an empty cache, into DIR/run-1, DIR/run-2, ... The rounds alternate their
order, so a drift of the machine does not fall on one sample. BENCH is the sample directory that
`bench_suite.py fetch` and `build` prepared for this model. By default every run sets
SUITE_NOSPEC=1 (one token a forward). DIR/session.json says so in its label,
beside the revision, the machine, its power source and the settings, and for each sample the
tok/s of every round, their spread, and whether the rounds gave the same tokens. A rate of this
session does not compare with the suite as upstream measures it (drafts, batched prefill).

With --compare-drafts, check1 compares the second run (--spec) to the first down to the
logit bits. The short check pairs draft-off and draft-on runs, reversing their order on
alternate rounds. A rule that always declines to draft is recorded as zero verified drafts.

`parity` compares the tokens of round 1 with a CUDA host's `NAME.ids.json` (the `run` output
directory of the same samples and --tokens there), copies those files to DIR/cuda and writes
DIR/cuda-parity.json: the same tokens, or the first one that differs. A sample without a CUDA
file is "pending", and so is every sample until this ran; `check` prints that.

`check` reads a session directory again: the files against their recorded hashes, the order of
the runs, and the summary and the parity recomputed from the runs. `archive` copies what a
report cites (the manifests, each run's NAME.json and NAME.ids.json, the CUDA files) to DEST
and checks the copy.

Before a run the script waits until no other benchmark or test of this repository runs, and it
refuses to start on battery power or from a checkout with local changes, whose revision would
not say what ran.

Exit status: 0 done, 1 a run failed, the machine was not quiet, or a check failed, 2 bad usage.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from run_decode_capacity import growth, output, sample  # noqa: E402
from run_decode_session import BUSY, Refused, busy, environment  # noqa: E402

SCHEMA = "stbl-suite-session"
SAMPLES = ("c-hashtable", "en-story")  # check 2 of CONTRIBUTING.md
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."  # check 1
# What a run of this session leaves out against the suite as upstream measures it.
LABEL = {"drafts": False, "prefill": "one position a forward", "cache": "empty at the start of every run"}
PAIRED = {"drafts": "off and on", "prefill": "engine default", "cache": LABEL["cache"]}
RUN_FIELDS = ("decode_tok_s", "prefill_tok_s", "prefill_tokens", "gen_tokens", "misses_per_token")


def sha256_lf(path):
    """Of the file with LF line ends, so that a checkout with CRLF gives the committed hash."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write(path, data):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")


def public(value):
    """A setting's value without the directories of this machine."""
    return os.path.basename(value.rstrip("/\\")) if "/" in value or os.sep in value else value


def host(a):
    """The revision, the machine and its state. Refuses what makes a session worthless."""
    def git(*args):
        return output(["git", "-C", a.root, *args]).strip()
    env = environment()
    env["revision"] = git("rev-parse", "--verify", "HEAD") or None
    env["local_changes"] = bool(git("--no-optional-locks", "status", "--porcelain", "--untracked-files=no")) if env["revision"] else None
    env["chip"] = output(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or None
    memory = output(["sysctl", "-n", "hw.memsize"]).strip()
    env["memory_bytes"] = int(memory) if memory.isdigit() else None
    env["python"] = platform.python_version()
    if env["power"] == "battery" and not a.allow_battery:
        raise Refused("the machine is on battery power")
    if env["local_changes"] is not False and not a.allow_changes:
        raise Refused("the checkout has local changes or is not a git checkout, so the session would have no revision")
    return env


def library(a):
    """The engine library's path from the checkout's root, which is what the suite records."""
    path = os.path.abspath(os.path.join(a.root, a.lib))
    relative = os.path.relpath(path, a.root).replace(os.sep, "/")
    if relative.startswith(".."):
        raise Refused(f"the library {a.lib} is outside the checkout, and its path would go into the reports")
    if not os.path.isfile(path):
        raise Refused(f"no engine library at {relative}: make -C stbl/metal/engine install")
    return relative, sha256_file(path)


def measured(a, cmd, env, log):
    """One command, started once the machine is quiet, with the memory counters sampled."""
    waited = time.monotonic()
    others = busy(a.busy)
    while others and time.monotonic() - waited < a.quiet_seconds:
        time.sleep(5.0)
        others = busy(a.busy)
    if others and not a.allow_busy:
        raise Refused(f"the machine is not quiet after {a.quiet_seconds} s: {others[0]}")
    samples, stop = [], threading.Event()

    def watch():
        while not stop.is_set():
            samples.append(sample())
            stop.wait(5.0)

    before = environment()
    start = time.monotonic()
    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        with open(log, "w", encoding="utf-8") as f:
            done = subprocess.run(cmd, cwd=a.root, env=env, stdout=f, stderr=subprocess.STDOUT)
    finally:
        stop.set()
        watcher.join()
    samples.append(sample())
    record = {"exit": done.returncode, "seconds": round(time.monotonic() - start, 1), "waited_for_quiet_seconds": round(start - waited, 1),
              "busy": others, "load_average": before["load_average"], "thermal_warning": before["thermal_warning"], "power": before["power"],
              "memory_growth": growth(samples[0], samples[-1]),
              "most_swap_used_mb": max((s.get("swap_used_mb", 0.0) for s in samples), default=0.0)}
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return record, text


# ---- check 2 ----

def read_run(directory, name, paired=False):
    """What one run of a sample left: the suite's figures and the hashes of its two files."""
    stats_path, ids_path = os.path.join(directory, name + ".json"), os.path.join(directory, name + ".ids.json")
    if not os.path.isfile(stats_path) or not os.path.isfile(ids_path):
        raise Refused(f"no {name}.json and {name}.ids.json in {os.path.basename(directory)}")
    stats, ids = load(stats_path), load(ids_path)
    extra = {}
    if paired:
        turns, hist = stats.get("turns", []), stats.get("verify_n_hist", [])
        passes = sum(t["passes"] for t in turns)
        if (not passes or len(hist) != 8 or any(type(x) is not int or x < 0 for x in hist) or sum(hist) != passes or
                any(type(t["passes"]) is not int or t["passes"] < 0 for t in turns) or
                (stats.get("nospec") and any(hist[1:])) or len(turns) != len(ids["gen_ids"]) or
                len(ids["fed_ids"]) != len(turns) or stats["name"] != name or ids["name"] != name or
                stats["gen_tokens"] != sum(map(len, ids["gen_ids"]))):
            raise Refused(f"{name}: inconsistent draft counters or token counts")
        extra = {"passes": passes, "tokens_per_pass": stats["tokens_per_pass"], "verified_drafts": sum(i * n for i, n in enumerate(hist))}
        if extra["tokens_per_pass"] != round((stats["gen_tokens"] - len(turns)) / passes, 3):
            raise Refused(f"{name}: wrong tokens per pass")
        for key in ("draft_ms", "verify_ms", "draft_misses_per_pass"):
            extra[key] = round(sum(t[key] * t["passes"] for t in turns) / passes, 4)
        if any(not math.isfinite(x) or x < 0 for x in extra.values()):
            raise Refused(f"{name}: invalid draft measurements")
    tokens = json.dumps([ids["fed_ids"], ids["gen_ids"]], separators=(",", ":")).encode()
    return {**extra, **{k: stats[k] for k in RUN_FIELDS}, "nospec": stats.get("nospec") is True, "library": stats["lib"],
            "stats_sha256": sha256_lf(stats_path), "ids_sha256": sha256_lf(ids_path), "tokens_sha256": hashlib.sha256(tokens).hexdigest()}


def order(samples, rounds, paired=False):
    modes = (False, True) if paired else (False,)
    pairs = [(s, draft) for s in samples for draft in modes]
    return [(r + 1, s, draft) for r in range(rounds) for s, draft in (pairs if r % 2 == 0 else pairs[::-1])]


def run_dir(r, draft):
    return f"run-{r}" + ("-draft" if draft else "")


def summarize(report):
    if report["schema_version"] == 2:
        modes = {key: summarize({**report, "schema_version": 1, "runs": [r for r in report["runs"] if r["drafts"] == draft]})
                 for key, draft in (("off", False), ("on", True))}
        same = all(len({r["ids_sha256"] for r in report["runs"] if r["sample"] == name}) == 1 for name in report["samples"])
        return {**modes, "same_tokens": same, "verified_drafts": sum(r["verified_drafts"] for r in report["runs"]),
                "delta_tok_s": round(modes["on"]["mean_tok_s"] - modes["off"]["mean_tok_s"], 3)}
    per = {}
    for name in report["samples"]:
        runs = sorted((r for r in report["runs"] if r["sample"] == name), key=lambda r: r["round"])
        rates = [r["decode_tok_s"] for r in runs]
        mean, spread = statistics.fmean(rates), max(rates) - min(rates)
        per[name] = {"decode_tok_s": rates, "mean": round(mean, 3), "spread": round(spread, 3), "spread_percent": round(100.0 * spread / mean, 2),
                     "gen_tokens": [r["gen_tokens"] for r in runs], "misses_per_token": [r["misses_per_token"] for r in runs],
                     "same_tokens": len({r["tokens_sha256"] for r in runs}) == 1}
    rounds = [round(statistics.fmean(r["decode_tok_s"] for r in report["runs"] if r["round"] == i + 1), 3) for i in range(report["rounds"])]
    return {"samples": per, "round_mean_tok_s": rounds, "mean_tok_s": round(statistics.fmean(v["mean"] for v in per.values()), 3),
            "noise_percent": max(v["spread_percent"] for v in per.values()), "same_tokens": all(v["same_tokens"] for v in per.values())}


def run(a):
    a.root, a.model, out = os.path.abspath(a.root), os.path.abspath(os.path.expanduser(a.model)), os.path.abspath(a.out)
    if os.path.exists(os.path.join(out, "session.json")):
        raise Refused(f"{a.out} already holds a session")
    samples = list(dict.fromkeys(a.samples))
    if a.rounds < 2 or not samples or a.tokens < 2:
        raise Refused("a session needs at least one sample, two rounds and two tokens")
    settings = {k: v for k, v in os.environ.items() if k.startswith(("STBL_", "SUITE_"))}
    for spec in a.set:
        name, eq, value = spec.partition("=")
        if not eq or not re.fullmatch(r"(STBL|SUITE)_[A-Z0-9_]+", name):
            raise Refused(f"--set takes STBL_NAME=VALUE or SUITE_NAME=VALUE, not {spec}")
        settings[name] = value
    paired = a.compare_drafts
    if paired:
        # The schedule owns both switches, even if the parent shell was used
        # for an earlier no-draft benchmark.
        for key in ("SUITE_NOSPEC", "STBL_DSPARK"):
            settings.pop(key, None)
    if settings.get("SUITE_NOSPEC", "1") in ("", "0") or settings.get("SUITE_REPLAY") or settings.get("SUITE_WARM"):
        raise Refused("the Metal engine decodes without drafts from an empty cache: SUITE_NOSPEC stays 1, no SUITE_REPLAY, no SUITE_WARM")
    if not paired:
        settings["SUITE_NOSPEC"] = "1"
    relative, library_sha256 = library(a)
    env = host(a)
    inputs = {}
    for name in samples:
        path = os.path.join(a.bench, "inputs", name + ".json")
        if not os.path.isfile(path):
            raise Refused(f"no inputs/{name}.json in the sample directory: scripts/bench_suite.py fetch and build first")
        inputs[name] = sha256_file(path)
    os.makedirs(out, exist_ok=True)
    label = PAIRED if paired else LABEL
    report = {"schema": SCHEMA, "schema_version": 2 if paired else 1, "label": {**label, "tokens": a.tokens}, "environment": env,
              "library": relative, "library_sha256": library_sha256, "settings": {k: public(v) for k, v in sorted(settings.items())},
              "samples": samples, "rounds": a.rounds, "tokens": a.tokens, "inputs_sha256": inputs, "runs": []}
    try:
        for at, (r, name, draft) in enumerate(order(samples, a.rounds, paired)):
            if at:
                time.sleep(a.pause)
            directory = os.path.join(out, run_dir(r, draft))
            os.makedirs(directory, exist_ok=True)
            if any(os.path.exists(os.path.join(directory, name + suffix)) for suffix in (".json", ".ids.json")):
                raise Refused(f"stale results for {name} in {directory}")
            cmd = [sys.executable, "-B", a.suite, "run", directory, name, "--tokens", str(a.tokens), "--bench", os.path.abspath(a.bench),
                   "--model", a.model, "--lib", relative]
            mode = {"SUITE_NOSPEC": str(int(not draft)), "STBL_DSPARK": str(int(draft))}
            record, text = measured(a, cmd, {**os.environ, **settings, **mode}, os.path.join(directory, name + ".log"))
            record = {"round": r, "order": at, "sample": name, **record}
            if paired:
                record.update(drafts=draft, mode=mode)
            report["runs"].append(record)
            if record["exit"] != 0:
                raise Refused(f"the run of {name} in round {r} failed: {text.strip()[-400:]}")
            record.update(read_run(directory, name, paired))
            if record["nospec"] == draft:
                raise Refused(f"{name} ran without drafts" if draft else f"{name} ran with drafts")
            if not valid_rate(record) or record["library"] != relative:
                raise Refused(f"the run of {name} in round {r} has no valid decode rate or used another library")
            suffix = (" drafts on" if draft else " drafts off") if paired else ""
            print(f"round {r} {name}{suffix}: {record['decode_tok_s']} tok/s over {record['gen_tokens']} tokens, {record['seconds']} s", flush=True)
        report["environment"]["power_at_end"] = environment()["power"]
        report["summary"] = summarize(report)
    finally:
        if report["runs"]:  # a session that never started leaves its directory free
            write(os.path.join(out, "session.json"), report)
    show(report)
    if not report["summary"]["same_tokens"]:
        raise Refused("two rounds of a sample gave different tokens")


def valid_rate(record):
    rate = record["decode_tok_s"]
    return isinstance(rate, (float, int)) and math.isfinite(rate) and rate > 0


def show(report):
    if report["schema_version"] == 2:
        for mode in ("off", "on"):
            summary = report["summary"][mode]
            print(f"drafts {mode}: mean {summary['mean_tok_s']} tok/s, noise {summary['noise_percent']}%")
        print(f"verified drafts: {report['summary']['verified_drafts']}, delta {report['summary']['delta_tok_s']} tok/s")
        return
    for name, v in report["summary"]["samples"].items():
        rates = ", ".join(f"{x:.2f}" for x in v["decode_tok_s"])
        print(f"{name}: {rates} tok/s, spread {v['spread_percent']}%, {'same' if v['same_tokens'] else 'DIFFERENT'} tokens")
    print(f"mean {report['summary']['mean_tok_s']} tok/s, noise {report['summary']['noise_percent']}% "
          f"(no drafts, {report['label']['prefill']}, cache {report['label']['cache']})")


# ---- CUDA parity ----

def compare_ids(ours, theirs):
    """The first generated token that differs, by turn. Later turns are fed earlier output, so
    the comparison ends there."""
    if ours["fed_ids"][0] != theirs["fed_ids"][0]:
        return {"state": "inputs differ"}
    before = 0
    for turn, (x, y) in enumerate(zip(ours["gen_ids"], theirs["gen_ids"])):
        n = min(len(x), len(y))
        k = next((i for i in range(n) if x[i] != y[i]), None if len(x) == len(y) else n)
        if k is not None:
            return {"state": "differs", "turn": turn, "token": k, "same_before": before + k,
                    "ours": x[k] if k < len(x) else None, "cuda": y[k] if k < len(y) else None}
        before += n
    if len(ours["gen_ids"]) != len(theirs["gen_ids"]):
        return {"state": "differs", "turn": min(len(ours["gen_ids"]), len(theirs["gen_ids"])), "token": 0, "same_before": before, "ours": None, "cuda": None}
    return {"state": "same", "tokens": before}


def parity_of(directory, report):
    samples = {}
    for name in report["samples"]:
        theirs = os.path.join(directory, "cuda", name + ".ids.json")
        if not os.path.isfile(theirs):
            samples[name] = {"state": "pending"}
            continue
        samples[name] = {**compare_ids(load(os.path.join(directory, "run-1", name + ".ids.json")), load(theirs)), "cuda_ids_sha256": sha256_lf(theirs)}
    return {"schema": "stbl-suite-cuda-parity", "schema_version": 1, "tokens": report["tokens"], "samples": samples}


def show_parity(parity):
    for name, v in parity["samples"].items():
        detail = {"same": lambda: f"the same {v['tokens']} tokens",
                  "differs": lambda: f"first difference at token {v['token']} of turn {v['turn']} (ours {v['ours']}, CUDA {v['cuda']}), {v['same_before']} the same before it",
                  "inputs differ": lambda: "the prompts are not the same token IDs", "pending": lambda: "pending (no CUDA run supplied)"}[v["state"]]()
        print(f"CUDA parity {name}: {detail}")


def parity(a):
    directory = os.path.abspath(a.session)
    report = load(os.path.join(directory, "session.json"))
    if a.cuda:
        os.makedirs(os.path.join(directory, "cuda"), exist_ok=True)
        for name in report["samples"]:
            source = os.path.join(a.cuda, name + ".ids.json")
            if os.path.isfile(source):
                shutil.copyfile(source, os.path.join(directory, "cuda", name + ".ids.json"))
    result = parity_of(directory, report)
    write(os.path.join(directory, "cuda-parity.json"), result)
    show_parity(result)


# ---- check 1 ----

def check_arrays(path, tokens):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        ids, logits = data["ids"], data["logits"]
        if (data["prompt_ids"].ndim != 1 or not data["prompt_ids"].size or ids.shape != (tokens,)
                or logits.ndim != 2 or logits.shape[0] != tokens or not logits.shape[1]
                or not np.isfinite(logits).all()):
            raise Refused("invalid token or logit rows in check 1")
        # The .npz also stores draft decisions. Only the model inputs and outputs must match.
        return {key: {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
                for key, a in (("prompt_ids", data["prompt_ids"]), ("ids", ids), ("logits", logits))}


def check1(a):
    a.root, a.model, out = os.path.abspath(a.root), os.path.abspath(os.path.expanduser(a.model)), os.path.abspath(a.out)
    if os.path.exists(os.path.join(out, "check1.json")):
        raise Refused(f"{a.out} already holds check 1")
    relative, library_sha256 = library(a)
    if relative != "stbl/libstbl.so":
        raise Refused("check 1 uses stbl/libstbl.so through run.py")
    env = host(a)
    os.makedirs(out, exist_ok=True)
    report = {"schema": "stbl-check1", "schema_version": 1, "environment": env, "library": relative, "library_sha256": library_sha256,
              "prompt": a.prompt, "tokens": a.tokens, "runs": [], "same_tokens": False}
    files = [os.path.join(out, f"check1-{i}.npz") for i in (1, 2)]
    if any(os.path.exists(f) for f in files):
        raise Refused("check 1 needs fresh output files")
    if a.compare_drafts:
        report.update(schema_version=2, same_arrays=False)
    try:
        for i, path in enumerate(files):
            if i:
                time.sleep(a.pause)
            cmd = [sys.executable, "-B", a.run_script, path, "--model", a.model, "--tokens", str(a.tokens), "--prompt", a.prompt]
            draft = bool(i and a.compare_drafts)
            if draft:
                cmd.append("--spec")
            record, text = measured(a, cmd, {**os.environ, "STBL_DSPARK": str(int(draft))}, os.path.join(out, f"check1-{i + 1}.log"))
            report["runs"].append(record)
            if record["exit"] != 0 or not os.path.isfile(path):
                raise Refused(f"run {i + 1} of check 1 failed: {text.strip()[-400:]}")
            record["npz_sha256"] = sha256_file(path)
            if a.compare_drafts:
                record.update(drafts=draft, arrays=check_arrays(path, a.tokens))
        if a.compare_drafts:
            report["same_arrays"] = report["runs"][0]["arrays"] == report["runs"][1]["arrays"]
            if not report["same_arrays"]:
                raise Refused("check 1 with drafts changed prompt IDs, generated IDs or full logits")
        done = subprocess.run([sys.executable, "-B", a.compare_script, *files], cwd=a.root, capture_output=True, text=True)
        lines = (done.stdout.strip() or done.stderr.strip() or "no output").splitlines()
        report["compare"] = [line.rstrip() for line in lines]
        report["same_tokens"] = done.returncode == 0 and lines[-1].startswith(f"same {a.tokens} tokens")
        report["same_bytes"] = report["runs"][0]["npz_sha256"] == report["runs"][1]["npz_sha256"]
    finally:
        if report["runs"]:
            write(os.path.join(out, "check1.json"), report)
    print(f"check 1: {report['compare'][-1]}" + ("; the two files are the same bytes" if report["same_bytes"] else ""))
    if not report["same_tokens"]:
        raise Refused(f"the two runs of check 1 did not give the same {a.tokens} tokens")


def verify_check1(directory):
    path = os.path.join(directory, "check1.json")
    if not os.path.isfile(path):
        print("check 1: not in this session")
        return
    report = load(path)
    runs = report.get("runs", [])
    if (report.get("schema") != "stbl-check1" or report.get("schema_version") not in (1, 2)
            or len(runs) != 2 or any(r["exit"] != 0 for r in runs)):
        raise Refused("check1.json is not two finished runs")
    paired = report.get("schema_version") == 2
    if not paired and ("same_arrays" in report or any("drafts" in r for r in runs)):
        raise Refused("check 1 draft evidence in an unpaired report")
    if paired and ([r.get("drafts") for r in runs] != [False, True] or report.get("same_arrays") is not True or
                   set(runs[0].get("arrays", {})) != {"prompt_ids", "ids", "logits"} or runs[0]["arrays"] != runs[1].get("arrays")):
        raise Refused("check 1 does not show equal prompt IDs, generated IDs and full logits")
    if report["same_tokens"] is not True or not report["compare"][-1].startswith(f"same {report['tokens']} tokens"):
        raise Refused("check 1 did not give the same tokens twice")
    if report["same_bytes"] != (runs[0]["npz_sha256"] == runs[1]["npz_sha256"]):
        raise Refused("check 1's same_bytes is not what its hashes give")
    for i, r in enumerate(runs):  # the files are large and stay where they were written
        npz = os.path.join(directory, f"check1-{i + 1}.npz")
        if os.path.isfile(npz) and sha256_file(npz) != r["npz_sha256"]:
            raise Refused(f"check1-{i + 1}.npz is not the file check 1 recorded")
        if paired and os.path.isfile(npz) and check_arrays(npz, report["tokens"]) != r["arrays"]:
            raise Refused("check 1 array hashes disagree with the saved output")
    print(f"check 1: {report['compare'][-1]}")


# ---- check and archive ----

def check(a):
    directory = os.path.abspath(a.session)
    verify_check1(directory)
    report = load(os.path.join(directory, "session.json"))
    if report.get("schema") != SCHEMA or report.get("schema_version") not in (1, 2):
        raise Refused("not a suite session report")
    paired = report["schema_version"] == 2
    label = PAIRED if paired else LABEL
    if report["label"] != {**label, "tokens": report["tokens"]} or report["settings"].get("SUITE_NOSPEC") != (None if paired else "1"):
        raise Refused("the session label disagrees with the draft settings")
    want = order(report["samples"], report["rounds"], paired)
    actual = [(r["round"], r["sample"], r.get("drafts", False)) for r in report["runs"]]
    if report["rounds"] < 2 or actual != want or [r["order"] for r in report["runs"]] != list(range(len(want))):
        raise Refused("the runs are not every sample once a round in alternating order")
    for r in report["runs"]:
        if r["exit"] != 0:
            raise Refused(f"the run of {r['sample']} in round {r['round']} failed")
        draft = r.get("drafts", False)
        if paired and r.get("mode") != {"SUITE_NOSPEC": str(int(not draft)), "STBL_DSPARK": str(int(draft))}:
            raise Refused("the run's draft settings disagree with the schedule")
        on_disk = read_run(os.path.join(directory, run_dir(r["round"], draft)), r["sample"], paired)
        differing = [k for k, v in on_disk.items() if r.get(k) != v]
        if differing:
            raise Refused(f"the run of {r['sample']} in round {r['round']} is not what its files hold: {', '.join(differing)}")
        if r["nospec"] == draft or r["library"] != report["library"] or not valid_rate(r):
            mode = "with" if draft else "without"
            raise Refused(f"the run of {r['sample']} in round {r['round']} is not a run of this library {mode} drafts")
    if json.loads(json.dumps(summarize(report))) != report.get("summary"):
        raise Refused("the summary is not what the runs give")
    if not report["summary"]["same_tokens"]:
        raise Refused("two rounds of a sample gave different tokens")
    show(report)
    parity_path = os.path.join(directory, "cuda-parity.json")
    derived = parity_of(directory, report)
    if os.path.isfile(parity_path) and load(parity_path) != json.loads(json.dumps(derived)):
        raise Refused("cuda-parity.json is not what the CUDA files give")
    show_parity(derived)
    print(f"{a.session}: {len(report['runs'])} runs at {report['environment']['revision']}")


def archive(a):
    source, dest = os.path.abspath(a.session), os.path.abspath(a.dest)
    if os.path.exists(dest) and os.listdir(dest):
        raise Refused(f"{a.dest} is not empty")
    report = load(os.path.join(source, "session.json"))
    kept = ["session.json"] + [n for n in ("check1.json", "cuda-parity.json") if os.path.isfile(os.path.join(source, n))]
    kept += [f"{run_dir(r['round'], r.get('drafts', False))}/{r['sample']}{suffix}" for r in report["runs"] for suffix in (".json", ".ids.json")]
    kept += [os.path.relpath(p, source).replace(os.sep, "/") for p in sorted(glob.glob(os.path.join(source, "cuda", "*.ids.json")))]
    for name in kept:
        os.makedirs(os.path.dirname(os.path.join(dest, name)), exist_ok=True)
        shutil.copyfile(os.path.join(source, name), os.path.join(dest, name))
    a.session = a.dest
    check(a)
    print(f"archived {len(kept)} files")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bench", required=True)
    r.add_argument("--samples", nargs="+", default=list(SAMPLES))
    r.add_argument("--tokens", type=int, default=512)
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--suite", default=os.path.join("scripts", "bench_suite.py"), help="from the checkout's root")
    c1 = sub.add_parser("check1")
    c1.add_argument("--tokens", type=int, default=256)
    c1.add_argument("--prompt", default=PROMPT)
    c1.add_argument("--run-script", default=os.path.join("stbl", "run.py"), help="from the checkout's root")
    c1.add_argument("--compare-script", default=os.path.join("scripts", "compare.py"), help="from the checkout's root")
    for s in (r, c1):
        s.add_argument("--compare-drafts", action="store_true", help="compare drafts on against the no-draft baseline")
        s.add_argument("--out", required=True)
        s.add_argument("--model", required=True)
        s.add_argument("--lib", default=os.path.join("stbl", "libstbl.so"), help="from the checkout's root")
        s.add_argument("--root", default=REPO, help="the checkout (the default is this script's)")
        s.add_argument("--pause", type=float, default=20.0, help="seconds between two runs")
        s.add_argument("--quiet-seconds", type=float, default=600.0)
        s.add_argument("--busy", default=BUSY)
        s.add_argument("--allow-busy", action="store_true")
        s.add_argument("--allow-battery", action="store_true")
        s.add_argument("--allow-changes", action="store_true")
    q = sub.add_parser("parity")
    q.add_argument("session")
    q.add_argument("--cuda")
    c = sub.add_parser("check")
    c.add_argument("session")
    v = sub.add_parser("archive")
    v.add_argument("session")
    v.add_argument("dest")
    a = p.parse_args()
    try:
        {"run": run, "check1": check1, "parity": parity, "check": check, "archive": archive}[a.action](a)
    except (Refused, KeyError, TypeError, ValueError, OSError) as e:
        print(f"run_suite_session {a.action}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
