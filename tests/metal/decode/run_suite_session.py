"""Checks 1, 2 and 3 of CONTRIBUTING.md on the Metal engine.

  run_suite_session.py check1 --out DIR --model CKPT [--tokens 256] [--prompt TEXT]
  run_suite_session.py run --out DIR --bench BENCH --model CKPT [--samples NAME ...] [--tokens 512]
                           [--rounds 2] [--set NAME=VALUE ...] [--lib FILE] [--pause 20]
                           [--quiet-seconds 600] [--busy REGEX] [--allow-busy] [--allow-battery]
                           [--allow-changes] [--compare-drafts] [--resume]
  run_suite_session.py check3 --out DIR --bench BENCH --model CKPT [--resume]
  run_suite_session.py parity DIR [--cuda CUDA_OUT]
  run_suite_session.py check DIR [--require-valid-timing] [--require-cuda]
  run_suite_session.py check-capacity CONTROL --capacity N [--context 32768] [--layer-report FILE]
  run_suite_session.py check-phase5 SHORT FULL [--capacity-report FILE] [--require-valid-timing] [--require-cuda]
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

Check 3 pairs both modes once for every sample in suite1. Only the suite sets the cap.
Resume rechecks the completed prefix before starting another cold process.

`parity` compares the tokens of round 1 with a CUDA host's `NAME.ids.json` (the `run` output
directory of the same samples and --tokens there), copies those files to DIR/cuda and writes
DIR/cuda-parity.json: the same tokens, or the first one that differs. A sample without a CUDA
file is "pending", and so is every sample until this ran; `check` prints that.

`check` reads a session directory again: the files against their recorded hashes, the order of
the runs, and the summary and the parity recomputed from the runs. `archive` copies what a
report cites, including the suite's logs and top logits in version 3, to DEST and checks
the copy. Check 1's .npz files are too large to copy, so it checks those still in DIR against
their record first. --require-valid-timing also rejects flagged or unverified measurements.
--require-cuda requires matching inputs and outputs for every turn of every sample.
`check-phase5` also checks that the paired short and full sessions describe the same
build, checkpoint and host configuration, and agree on the overlapping samples.

Before a run the script waits until no other benchmark or test of this repository runs, and it
refuses to start on battery power or from a checkout with local changes, whose revision would
not say what ran.

Exit status: 0 done, 1 a run failed, the machine was not quiet, or a check failed, 2 bad usage.
"""
import argparse
import contextlib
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
import tempfile
import threading
import time
import zipfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from run_decode_capacity import growth, output, sample  # noqa: E402
from run_decode_session import BUSY, Refused, busy, environment  # noqa: E402
from vm_quiet import wait_for_vm_quiet  # noqa: E402

SCHEMA = "stbl-suite-session"
SAMPLES = ("c-hashtable", "en-story")  # check 2 of CONTRIBUTING.md
# Pin suite1 independently of the prepared inputs. bench_suite.py takes its length
# from each input file, even when the caller supplies no --tokens option.
SUITE = {
    **dict.fromkeys(("c-hashtable", "py-lru", "en-story", "zh-essay", "chat"), ("orig", 1024)),
    **dict.fromkeys(("bfcl-simple_python_0", "bfcl-multiple_0", "bfcl-parallel_0"), ("tool", 512)),
    "tau-airline-113": ("agent", 512),
    "lbv2-66f39aa7": ("long-in", 512),
    "lbv2-66fcf2f2": ("long-in", 512),
    "lbw-en-98": ("long-out", 8192),
    "lbw-zh-95": ("long-out", 8192),
}
BENCH_SUITE = "scripts/bench_suite.py"
ARTIFACTS = (".json", ".ids.json", ".log", ".top.npz")
METAL = "stbl/libstbl-metal.dylib"
LEGACY = "stbl/libstbl.so"
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."  # check 1
# Keep the original no-draft label for archived sessions and custom stand-ins.
LABEL = {"drafts": False, "prefill": "one position a forward", "cache": "empty at the start of every run"}
PAIRED = {"drafts": "off and on", "prefill": "engine default", "cache": LABEL["cache"]}
RUN_FIELDS = ("decode_tok_s", "prefill_tok_s", "prefill_tokens", "gen_tokens", "misses_per_token")
# The library takes a prompt in blocks. The text above stands in the sessions recorded before it did.
OLD_LABEL, LABEL = LABEL, {**LABEL, "prefill": "blocks of up to eight positions"}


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


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=os.path.dirname(path), delete=False) as f:
        f.write(text)
        # Without this a crash of the machine can leave the new name on an empty file.
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def write(path, data):
    atomic_text(path, json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def public(key, value):
    """Keep credentials and the directories of this machine out of the report."""
    if re.search(r"_(KEY|SECRET|TOKEN|PASSWORD)(_|$)", key):
        return "[redacted]"
    return os.path.basename(value.rstrip("/\\")) if "/" in value or os.sep in value else value


def revision(root):
    return output(["git", "-C", root, "rev-parse", "--verify", "HEAD"]).strip() or None


def local_changes(root):
    """Whether a tracked file differs from the revision, or None when git cannot tell."""
    try:
        done = subprocess.run(["git", "-C", root, "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True)
    except OSError:
        return None
    return bool(done.stdout.strip()) if done.returncode == 0 else None


def host(a):
    """The revision, the machine and its state. Refuses what makes a session worthless."""
    env = environment()
    env["revision"] = revision(a.root)
    env["local_changes"] = local_changes(a.root) if env["revision"] else None
    env["chip"] = output(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or None
    memory = output(["sysctl", "-n", "hw.memsize"]).strip()
    env["memory_bytes"] = int(memory) if memory.isdigit() else None
    env["python"] = platform.python_version()
    env["kernel"] = platform.release()
    env["page_size"] = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else None
    if env["power"] == "battery" and not a.allow_battery:
        raise Refused("the machine is on battery power")
    if env["local_changes"] is not False and not a.allow_changes:
        raise Refused("the checkout has local changes or is not a git checkout, so the session would have no revision")
    return env


def default_lib(root):
    # Match backends.Pick.path on Darwin, including pre-registry Metal installs.
    if platform.system() == "Darwin" and os.path.isfile(os.path.join(root, METAL)):
        return METAL
    return LEGACY


def library(a):
    """The engine library's path from the checkout's root, which is what the suite records."""
    path = os.path.abspath(os.path.join(a.root, a.lib or default_lib(a.root)))
    relative = os.path.relpath(path, a.root).replace(os.sep, "/")
    if not Path(path).resolve().is_relative_to(Path(a.root).resolve()) or relative.startswith(".."):
        raise Refused(f"the library {a.lib} is outside the checkout, and its path would go into the reports")
    if not os.path.isfile(path):
        raise Refused(f"no engine library at {relative}: make -C stbl/metal/engine install")
    return relative, sha256_file(path)


def measured(a, cmd, env, log, ready=None, lock=None):
    """One command, started once the machine is quiet, with the memory counters sampled."""
    waited = time.monotonic()
    others = busy(a.busy)
    while others and time.monotonic() - waited < a.quiet_seconds:
        time.sleep(5.0)
        others = busy(a.busy)
    preflight = None
    if a.vm_quiet_seconds and (not others or a.allow_busy):
        preflight = wait_for_vm_quiet(sample, a.vm_quiet_seconds)
        others = busy(a.busy)
    # A competing command may contain private paths and arguments.
    others = [match[0] if (match := re.search(a.busy, line)) else "matching process" for line in others]
    if others and not a.allow_busy:
        raise Refused(f"the machine is not quiet after {a.quiet_seconds} s: {others[0]}")
    before = environment()
    if before["power"] == "battery" and not a.allow_battery:
        raise Refused("the machine is on battery power")
    if ready:
        ready()
    samples, stop = [sample()], threading.Event()

    def watch():
        while not stop.wait(5.0):
            samples.append(sample())

    start = time.monotonic()
    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        with open(log, "w", encoding="utf-8") as f:
            # On macOS a child outliving the runner must still exclude a retry.
            inherited = (lock.fileno(),) if lock is not None and os.name == "posix" else ()
            done = subprocess.run(cmd, cwd=a.root, env=env, stdout=f, stderr=subprocess.STDOUT, pass_fds=inherited)
    finally:
        stop.set()
        watcher.join()
    samples.append(sample())
    after = environment()
    record = {"exit": done.returncode, "seconds": round(time.monotonic() - start, 1), "waited_for_quiet_seconds": round(start - waited, 1),
              "busy": others, "load_average": before["load_average"], "thermal_warning": before["thermal_warning"], "power": before["power"],
              "power_at_end": after["power"], "thermal_warning_at_end": after["thermal_warning"], "memory": samples,
              "memory_growth": growth(samples[0], samples[-1]),
              "most_swap_used_mb": max((s.get("swap_used_mb", 0.0) for s in samples), default=0.0)}
    if preflight:
        record["vm_preflight"] = preflight
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return record, text


# ---- checks 2 and 3 ----

def valid_number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def valid_ids(row):
    return isinstance(row, list) and bool(row) and all(type(x) is int and x >= 0 for x in row)


def check_turns(name, stats, ids, spec):
    """Validate the suite's per-turn cap, prompt and decode interval, including EOS on prefill."""
    turns, fed, gen = stats["turns"], ids["fed_ids"], ids["gen_ids"]
    if (stats["cat"] != spec["cat"] or len(turns) != len(spec["prompts"]) or
            stats["prefill_tokens"] != sum(map(len, fed)) or len(ids["text"]) != len(gen) or
            ids["top"] not in ("top1", "top2") or any(not isinstance(x, str) for x in ids["text"])):
        raise Refused(f"{name}: wrong category, turns or prefill count")
    for i, (t, feed, out) in enumerate(zip(turns, fed, gen)):
        # After a capped turn the suite feeds the pending token and a closing EOS.
        prefix = 0 if not i else 1 if turns[i - 1]["eos"] else 2
        if ((i and feed[0] != gen[i - 1][-1]) or digest(feed[prefix:]) != spec["prompts"][i] or
                t["turn"] != i or t["prefill_tokens"] != len(feed) or t["gen_tokens"] != len(out) or
                type(t["eos"]) is not bool or len(out) > spec["cap"] or (not t["eos"] and len(out) != spec["cap"])):
            raise Refused(f"{name}: turn {i} disagrees with the prompt, generation cap or EOS")
        steps, passes, hist = len(out) - 1, t["passes"], t["verify_n_hist"]
        if len(hist) != 8 or any(type(x) is not int or x < 0 for x in hist) or sum(hist) != passes:
            raise Refused(f"{name}: inconsistent draft histogram in turn {i}")
        verified = sum(k * n for k, n in enumerate(hist))
        if (not passes <= steps <= passes + verified or t["drafts_verified_per_pass"] != round(verified / max(passes, 1), 3)
                or t["tokens_per_pass"] != round(steps / max(passes, 1), 3)):
            raise Refused(f"{name}: inconsistent draft counters in turn {i}")
        if (any(not valid_number(t[k]) for k in ("decode_s", "prefill_s", "draft_ms", "verify_ms", "draft_misses_per_pass")) or
                (steps and (not valid_number(t["decode_tok_s"]) or not t["decode_tok_s"]))):
            raise Refused(f"{name}: invalid timing in turn {i}")
    steps = sum(len(row) - 1 for row in gen)
    dec, pre = (sum(t[key] for t in turns) for key in ("decode_s", "prefill_s"))
    if ([sum(col) for col in zip(*(t["verify_n_hist"] for t in turns))] != stats["verify_n_hist"] or
            stats["decode_s"] != round(dec, 1) or stats["prefill_s"] != round(pre, 1) or
            stats["decode_tok_s"] != (round(steps / dec, 3) if dec and steps else None) or
            stats["prefill_tok_s"] != (round(stats["prefill_tokens"] / pre, 2) if pre else None)):
        raise Refused(f"{name}: totals or timing disagree with the turns")


def read_run(directory, name, paired=False, *, spec=None, raw=False):
    """Read the suite's figures and hash its outputs. Older archives only have JSON."""
    stats_path, ids_path = os.path.join(directory, name + ".json"), os.path.join(directory, name + ".ids.json")
    if not os.path.isfile(stats_path) or not os.path.isfile(ids_path):
        raise Refused(f"no {name}.json and {name}.ids.json in {os.path.basename(directory)}")
    stats, ids = load(stats_path), load(ids_path)
    extra = {}
    if raw and (stats["name"] != name or ids["name"] != name or
                not ids["gen_ids"] or len(ids["fed_ids"]) != len(ids["gen_ids"]) or
                any(not valid_ids(row) for row in ids["gen_ids"] + ids["fed_ids"]) or
                stats["gen_tokens"] != sum(map(len, ids["gen_ids"])) or
                stats["prefill_tokens"] != sum(map(len, ids["fed_ids"])) or
                not valid_number(stats["misses_per_token"]) or
                ("nospec" in stats and type(stats["nospec"]) is not bool)):
        raise Refused(f"{name}: inconsistent sample, IDs or counts")
    if paired or spec:
        turns, hist = stats.get("turns", []), stats.get("verify_n_hist", [])
        passes = sum(t["passes"] for t in turns)
        if (not turns or (not spec and not passes) or len(hist) != 8 or any(type(x) is not int or x < 0 for x in hist) or sum(hist) != passes or
                any(type(t["passes"]) is not int or t["passes"] < 0 for t in turns) or
                (stats.get("nospec") and any(hist[1:])) or len(turns) != len(ids["gen_ids"]) or
                len(ids["fed_ids"]) != len(turns) or stats["name"] != name or ids["name"] != name or
                stats["gen_tokens"] != sum(map(len, ids["gen_ids"]))):
            raise Refused(f"{name}: inconsistent draft counters or token counts")
        extra = {"passes": passes, "tokens_per_pass": stats["tokens_per_pass"], "verified_drafts": sum(i * n for i, n in enumerate(hist))}
        if extra["tokens_per_pass"] != round((stats["gen_tokens"] - len(turns)) / max(passes, 1), 3):
            raise Refused(f"{name}: wrong tokens per pass")
        for key in ("draft_ms", "verify_ms", "draft_misses_per_pass"):
            extra[key] = round(sum(t[key] * t["passes"] for t in turns) / max(passes, 1), 4)
        if any(not valid_number(x) for x in extra.values()):
            raise Refused(f"{name}: invalid draft measurements")
    if spec:
        check_turns(name, stats, ids, spec)
        extra.update(turns=len(stats["turns"]), prefill_s=stats["prefill_s"], decode_s=stats["decode_s"])
    if raw:
        log, top = (Path(directory) / (name + ext) for ext in (".log", ".top.npz"))
        if not top.stat().st_size:
            raise Refused(f"{name}: empty top logits file")
        text = log.read_text(encoding="utf-8", errors="replace")
        if spec:
            with zipfile.ZipFile(top) as arrays:
                if arrays.namelist() != [f"arr_{i}.npy" for i in range(len(ids["gen_ids"]))] or arrays.testzip():
                    raise Refused(f"{name}: incomplete top logits archive")
            if (not re.search(rf"^suite: {re.escape(name)} loaded in .* turns, cap {spec['cap']}$", text, re.M)
                    or "suite: cache warmed" in text):
                raise Refused(f"{name}: missing cold start or incorrect cap in the log")
            lines = [line for line in text.splitlines() if line.startswith(f"suite: {name} decode ")]
            timed = stats["gen_tokens"] - len(stats["turns"])
            expected = f"suite: {name} decode {stats['decode_tok_s']} tok/s over {timed} tokens; prefill {stats['prefill_tokens']} tokens "
            if len(lines) != 1 or not lines[0].startswith(expected):
                raise Refused(f"{name}: log disagrees with the suite result")
            extra["suite_line"] = lines[0]
        extra.update(log_sha256=sha256_file(log), top_sha256=sha256_file(top))
    tokens = json.dumps([ids["fed_ids"], ids["gen_ids"]], separators=(",", ":")).encode()
    return {**extra, **{k: stats[k] for k in RUN_FIELDS}, "nospec": stats.get("nospec") is True, "library": stats["lib"],
            "stats_sha256": sha256_lf(stats_path), "ids_sha256": (sha256_file if raw else sha256_lf)(ids_path),
            "tokens_sha256": hashlib.sha256(tokens).hexdigest()}


def order(samples, rounds, paired=False):
    modes = (False, True) if paired else (False,)
    pairs = [(s, draft) for s in samples for draft in modes]
    return [(r + 1, s, draft) for r in range(rounds) for s, draft in (pairs if r % 2 == 0 else pairs[::-1])]


def run_dir(r, draft):
    return f"run-{r}" + ("-draft" if draft else "")


def is_paired(report):
    return report["paired"] if report["schema_version"] == 3 else report["schema_version"] == 2


def session_label(paired, tokens, official):
    label = PAIRED if paired else LABEL
    if official:
        label = {**label, "prefill": "engine default"}
    return {**label, "tokens": tokens}


def differing_ids(report):
    return [name for name in report["samples"] if len({r["ids_sha256"] for r in report["runs"] if r["sample"] == name}) != 1]


def summarize(report):
    if is_paired(report):
        modes = {key: summarize({**report, "schema_version": 1, "runs": [r for r in report["runs"] if r["drafts"] == draft]})
                 for key, draft in (("off", False), ("on", True))}
        same = not differing_ids(report)
        delta = None if any(m["mean_tok_s"] is None for m in modes.values()) else round(modes["on"]["mean_tok_s"] - modes["off"]["mean_tok_s"], 3)
        return {**modes, "same_tokens": same, "verified_drafts": sum(r["verified_drafts"] for r in report["runs"]), "delta_tok_s": delta}
    if report.get("check") == 3:
        rates = [r["decode_tok_s"] for r in report["runs"] if r["decode_tok_s"] is not None]
        return {"rated_samples": len(rates), "mean_tok_s": sum(rates) / len(rates) if rates else None}
    per = {}
    for name in report["samples"]:
        runs = sorted((r for r in report["runs"] if r["sample"] == name), key=lambda r: r["round"])
        rates = [r["decode_tok_s"] for r in runs]
        mean, spread = statistics.fmean(rates), max(rates) - min(rates)
        per[name] = {"decode_tok_s": rates, "mean": round(mean, 3), "spread": round(spread, 3), "spread_percent": round(100.0 * spread / mean, 2),
                     "gen_tokens": [r["gen_tokens"] for r in runs], "misses_per_token": [r["misses_per_token"] for r in runs],
                     "same_tokens": len({r["ids_sha256" if "check" in report else "tokens_sha256"] for r in runs}) == 1}
    rounds = [round(statistics.fmean(r["decode_tok_s"] for r in report["runs"] if r["round"] == i + 1), 3) for i in range(report["rounds"])]
    return {"samples": per, "round_mean_tok_s": rounds, "mean_tok_s": round(statistics.fmean(v["mean"] for v in per.values()), 3),
            "noise_percent": max(v["spread_percent"] for v in per.values()), "same_tokens": all(v["same_tokens"] for v in per.values())}


def mode_settings(draft):
    return {"SUITE_NOSPEC": str(int(not draft)), "STBL_DSPARK": str(int(draft))}


def checked_settings(a):
    # Metal's own variables turn on validation, capture and the HUD, which change the timing.
    settings = {k: v for k, v in os.environ.items() if k.startswith(("STBL_", "SUITE_", "MTL_", "METAL_"))}
    for option in a.set:
        key, eq, value = option.partition("=")
        if not eq or not re.fullmatch(r"(STBL|SUITE)_[A-Z0-9_]+", key):
            raise Refused("--set takes STBL_NAME=VALUE or SUITE_NAME=VALUE")
        settings[key] = value
    if not a.compare_drafts and settings.get("SUITE_NOSPEC", "1") in ("", "0"):
        raise Refused("SUITE_NOSPEC stays 1 without --compare-drafts")
    # The schedule owns both switches, including on shells used for earlier ablations.
    for key in mode_settings(False):
        settings.pop(key, None)
    if not a.compare_drafts:
        settings["SUITE_NOSPEC"] = "1"
    if settings.get("SUITE_REPLAY") or settings.get("SUITE_WARM") or settings.get("STBL_CONF_FORCE"):
        raise Refused("cold runs require no SUITE_REPLAY, no SUITE_WARM and no STBL_CONF_FORCE")
    if platform.system() == "Darwin":
        if settings.get("STBL_BACKEND") not in (None, "", "metal"):
            raise Refused("Metal sessions need STBL_BACKEND=metal")
        settings["STBL_BACKEND"] = "metal"
    if a.action == "check3":
        # An empty value still overrides: the suite reads STBL_PREFILL_LAYERWISE= as off.
        for key in settings:
            if key not in ("STBL_BACKEND", "STBL_BENCH", "STBL_OFFICIAL"):
                raise Refused(f"unset {key} for the default Check 3 protocol")
    return settings


def model_identity(model):
    # Bind restarts to the same local checkpoint without reading the weights into
    # the file cache. Include the converted stores used by the Metal loader.
    files = []
    root = Path(model)
    for directory in (root, root / "tokenizer-compat", Path(model + ".f11"), Path(model + ".f11res")):
        paths = directory.iterdir() if directory.is_dir() else [directory]
        for path in paths:
            # Finder writes .DS_Store into a directory it shows. The engine reads no hidden file.
            if path.is_file() and not path.name.startswith("."):
                info = path.stat()
                files.append((str(path.resolve()), info.st_size, info.st_mtime_ns))
    return digest([str(root.resolve()), sorted(files)])


def checkpoint_evidence(model):
    config = Path(model) / "config.json"
    return {"model_metadata_sha256": model_identity(model),
            "config_sha256": sha256_file(config) if config.is_file() else None}


def suite_inputs(root):
    # Read only the benchmark's definitions. The subprocess keeps its imports
    # and model registry isolated from the session runner and its --root.
    code = ("import json,sys; sys.path.insert(0, 'scripts'); "
            "from bench_suite import SUITE; print(json.dumps(SUITE))")
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, capture_output=True, text=True)
    if done.returncode:
        raise Refused(f"cannot load {BENCH_SUITE}: {done.stderr.strip()[-400:]}")
    definitions = json.loads(done.stdout)
    if [(s["name"], (s["cat"], s["tokens"])) for s in definitions] != list(SUITE.items()):
        raise Refused("bench_suite.py no longer defines the 13 suite1 samples and lengths")
    return {s["name"]: s["src"] for s in definitions}


def configuration(a, settings):
    samples = list(dict.fromkeys(a.samples))
    full = a.action == "check3"
    if not full and (a.rounds < 2 or not samples or a.tokens < 2):
        raise Refused("a session needs at least one sample, two rounds and two tokens")
    relative, library_sha256 = library(a)
    env = host(a)
    inputs, specs = {}, {}
    upstream = Path(a.root, a.suite).resolve() == Path(a.root, BENCH_SUITE).resolve()
    # Only the committed suite and engine sources make an official check.
    short = upstream and samples == list(SAMPLES) and a.tokens == 512 and a.rounds == 2 and env["local_changes"] is False
    check = 3 if full else 2 if short else None
    sources = suite_inputs(a.root) if check else {}
    for name in samples:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise Refused("invalid sample name")
        path = Path(a.bench) / "inputs" / (name + ".json")
        if not path.is_file():
            raise Refused(f"no inputs/{name}.json in the sample directory: scripts/bench_suite.py fetch and build first")
        inputs[name] = sha256_file(path)
        if upstream:
            data = load(path)
            if (data["name"] != name or type(data["tokens"]) is not int or data["tokens"] < 1 or not data["turns"] or
                    any(not valid_ids(t["ids"]) for t in data["turns"])):
                raise Refused(f"{name}: invalid input name, cap or prompts")
            if check and (data.get("src") != sources[name] or (data["cat"], data["tokens"]) != SUITE[name] or
                          (data["cat"] == "agent") != (len(data["turns"]) > 1)):
                raise Refused(f"{name}: rebuild the suite1 input with the official category, source, turns and cap")
            specs[name] = {"cat": data["cat"], "cap": data["tokens"] if full else min(a.tokens, data["tokens"]),
                           "prompts": [digest(t["ids"]) for t in data["turns"]]}
    return {"schema": SCHEMA, "schema_version": 3, "check": check, "paired": a.compare_drafts,
            "label": session_label(a.compare_drafts, a.tokens, upstream), "environment": env, "library": relative, "library_sha256": library_sha256,
            "model": Path(a.model).name, **checkpoint_evidence(a.model),
            "suite_sha256": sha256_file(os.path.join(a.root, a.suite)), "settings_sha256": digest(settings),
            "settings": {k: public(k, v) for k, v in sorted(settings.items())},
            "samples": samples, "rounds": a.rounds, "tokens": a.tokens, "inputs_sha256": inputs, "specs": specs}


def timing_flags(record):
    samples = record["memory"]
    counters = growth(samples[0], samples[-1])
    peak = max(s.get("swap_used_mb", 0.0) for s in samples)
    if len(samples) < 2 or counters != record["memory_growth"] or peak != record["most_swap_used_mb"]:
        raise Refused("memory counters disagree with the recorded samples")
    flags = []
    required = {"swap_used_mb", "swapouts", "swapins", "compressions", "pageouts"}
    if any(not required <= s.keys() for s in samples):
        flags.append("memory counters unavailable")
    if (counters.get("swapouts") or counters.get("swapins") or peak > samples[0].get("swap_used_mb", peak)):
        flags.append("swap activity")
    if counters.get("compressions") or counters.get("pageouts"):
        flags.append("memory pressure")
    if record["busy"]:
        flags.append("busy")
    if "battery" in (record["power"], record["power_at_end"]):
        flags.append("battery")
    if {record["power"], record["power_at_end"]} - {"AC", "battery"}:
        flags.append("power source unavailable")
    if record["thermal_warning"] or record["thermal_warning_at_end"]:
        flags.append("thermal warning")
    if None in (record["thermal_warning"], record["thermal_warning_at_end"]):
        flags.append("thermal state unavailable")
    if record.get("decode_tok_s") is None:
        flags.append("no decode rate")
    if not record.get("prefill_tok_s"):
        flags.append("no prefill rate")
    return flags


def raw_run(directory, report, name):
    return read_run(directory, name, is_paired(report), spec=report.get("specs", {}).get(name),
                    raw=report["schema_version"] == 3)


def valid_rate(record, report):
    rate = record["decode_tok_s"]
    if rate is None and report.get("check") == 3:
        # A first-token EOS on every turn leaves no timed decode interval.
        return record["passes"] == 0 and record["gen_tokens"] == record["turns"]
    return valid_number(rate) and rate > 0


def verify_runs(out, report, *, resume=False):
    paired = is_paired(report)
    want = order(report["samples"], report["rounds"], paired)
    runs = report["runs"]
    actual = [(r["round"], r["sample"], r.get("drafts", False)) for r in runs]
    if (actual != (want[:len(runs)] if resume else want) or
            [r["order"] for r in runs] != list(range(len(runs)))):
        raise Refused("the runs are not every sample once a round in alternating order")
    if report["schema_version"] == 3:
        expected = {out / run_dir(r, draft) / (name + suffix) for r, name, draft in actual for suffix in ARTIFACTS}
        for directory in out.glob("run-*"):
            if directory.is_symlink() or not directory.is_dir():
                raise Refused(f"invalid run directory {directory.name}")
            for path in directory.iterdir():
                if path.is_symlink() or (path.name.endswith(ARTIFACTS) and path not in expected):
                    raise Refused(f"unexpected suite artifact {directory.name}/{path.name}")
    for i, r in enumerate(runs):
        draft = r.get("drafts", False)
        if paired and (type(draft) is not bool or r.get("mode") != mode_settings(draft)):
            raise Refused("the run's draft settings disagree with the schedule")
        if resume and i == len(runs) - 1 and r.get("pending") is True:
            continue
        if r.get("pending") or r["exit"] != 0:
            raise Refused(f"the run of {r['sample']} in round {r['round']} failed")
        on_disk = raw_run(out / run_dir(r["round"], draft), report, r["sample"])
        differing = [k for k, v in on_disk.items() if r.get(k) != v]
        if differing:
            raise Refused(f"the run of {r['sample']} in round {r['round']} is not what its files hold: {', '.join(differing)}")
        if r["nospec"] == draft or r["library"] != report["library"] or not valid_rate(r, report):
            mode = "with" if draft else "without"
            raise Refused(f"the run of {r['sample']} in round {r['round']} is not a run of this library {mode} drafts")
        if report["schema_version"] == 3 and r["timing_flags"] != timing_flags(r):
            raise Refused("invalid timing flags")


def tables(a, out, settings):
    results = {}
    for draft, key in ((False, "off"), (True, "on")):
        cmd = [sys.executable, "-B", BENCH_SUITE, "summary", str(out / run_dir(1, draft))]
        done = subprocess.run(cmd, cwd=a.root, env={**os.environ, **settings, **mode_settings(draft)}, capture_output=True, text=True)
        if done.returncode:
            raise Refused(f"drafts {key} summary failed: {done.stderr.strip()[-400:]}")
        results[key] = done.stdout
    return results


def verify_tables(report):
    for draft, key in ((False, "off"), (True, "on")):
        lines = report["tables"][key].splitlines()
        rows = []
        rates = []
        for r in report["runs"]:
            if r["drafts"] != draft:
                continue
            rate = r["decode_tok_s"]
            if rate is not None:
                rates.append(rate)
            cells = (r["sample"], SUITE[r["sample"]][0], r["turns"], r["prefill_tokens"], r["prefill_s"],
                     r["prefill_tok_s"], r["gen_tokens"], "—" if rate is None else f"{rate:.2f}",
                     r["tokens_per_pass"], r["misses_per_token"])
            rows.append("| " + " | ".join(map(str, cells)) + " |")
        mean = sum(rates) / max(len(rates), 1)
        combined = f"Combined mean ({len(rates)}/{len(SUITE)} samples, one vote each): {mean:.2f} tok/s"
        if ([line for line in lines if line.startswith("| ")][1:] != rows or
                [line for line in lines if line.startswith("Combined mean")] != [combined]):
            raise Refused(f"drafts {key} upstream summary disagrees with the runs")


def markdown(report):
    title = f"Check {report['check']}" if report["check"] else "Custom short run"
    env = report["environment"]
    changed = "" if env["local_changes"] is False else " with local changes"
    lines = [f"# Metal suite · {title}", "", f"Revision `{env['revision']}`{changed} · {report['model']} · `{report['library']}`",
             f"Host {env['machine']} · {env['chip']} · OS {env['os']} · kernel {env['kernel']} · page size {env['page_size']} bytes",
             "", "Settings " + (", ".join(f"`{k}={v}`" for k, v in report["settings"].items()) or "none") + ".",
             "", "Each row starts a new process. The suite times decode after the first token of each turn.", ""]
    if report["failures"]:
        lines += [f"Failed or interrupted attempts run again: {len(report['failures'])}. `session.json` lists them.", ""]
    summary = report.get("summary")
    if summary:
        lines.append("All token ID files match byte for byte." if summary["same_tokens"] else
                     "**FAIL** Different token ID files for " + ", ".join(differing_ids(report)) + ".")
        if is_paired(report):
            lines.append(f"Verified drafts {summary['verified_drafts']}.")
            if summary["delta_tok_s"] is not None:
                lines.append(f"Drafts on minus off {summary['delta_tok_s']:+.3f} tok/s.")
        if report["timing_valid"]:
            lines.append("No timing flags.")
        else:
            lines.append("**Invalid timing.** Treat the rates as diagnostics. See the flags below.")
        if report["check"] != 3:
            for key in (("off", "on") if is_paired(report) else ("off",)):
                mode = summary[key] if is_paired(report) else summary
                lines.extend(["", f"Drafts {key} mean {mode['mean_tok_s']} tok/s, maximum spread {mode['noise_percent']}%."])
                if report["check"] == 2:
                    lines += ["", "~~~text", *(r["suite_line"] for r in report["runs"] if r.get("drafts", False) == (key == "on")), "~~~"]
    else:
        lines.append("**Incomplete session.**")
    lines += ["", "| Round | Sample | Drafts | Generated | Decode tok/s | Peak swap MiB | Timing flags |",
              "|---|---|---|---:|---:|---:|---|"]
    for r in report["runs"]:
        flags = ", ".join(r.get("timing_flags", [])) if not r.get("pending") else "incomplete"
        swap = r.get("most_swap_used_mb") if r.get("memory") and "swap_used_mb" in r["memory"][0] else None
        lines.append(f"| {r['round']} | {r['sample']} | {'on' if r.get('drafts') else 'off'} | "
                     f"{r.get('gen_tokens')} | {r.get('decode_tok_s')} | {swap} | {flags or '—'} |")
    for mode, table in report.get("tables", {}).items():
        lines += ["", f"## Upstream summary with drafts {mode}", "", table.rstrip()]
    return "\n".join(lines) + "\n"


def save(out, report):
    report.pop("state_sha256", None)
    report["state_sha256"] = digest(report)
    atomic_text(out / "session.md", markdown(report))
    # The manifest is the commit point. A killed child leaves only its own slot pending.
    write(out / "session.json", report)


def verify_state(report):
    if report["state_sha256"] != digest({k: v for k, v in report.items() if k != "state_sha256"}):
        raise Refused("session manifest checksum mismatch")


def resume_session(out, config):
    report = load(out / "session.json")
    if report.get("schema_version") != 3 or "summary" in report:
        raise Refused("--resume requires an incomplete version 3 session")
    verify_state(report)
    for key, value in config.items():
        if key == "environment":
            continue
        if value != report[key]:
            raise Refused(f"cannot resume with changed {key}")
    env = config["environment"]
    if (not env["revision"] or env["local_changes"] or
            any(report["environment"][k] != env[k] for k in
                ("revision", "local_changes", "machine", "chip", "kernel", "os", "memory_bytes", "page_size", "python"))):
        raise Refused("resume requires the same clean revision and machine")
    verify_runs(out, report, resume=True)
    if report["runs"] and report["runs"][-1].get("pending"):
        old = report["runs"].pop()
        directory = out / run_dir(old["round"], old.get("drafts", False))
        backup = Path(tempfile.mkdtemp(dir=out, prefix="failed-"))
        for ext in ARTIFACTS:
            src = directory / (old["sample"] + ext)
            if src.exists():
                src.rename(backup / src.name)
        report["failures"].append({"order": old["order"], "exit": old.get("exit"), "directory": backup.name})
        save(out, report)
    return report


@contextlib.contextmanager
def session_lock(out):
    # Keep one writer per session. OS locks are released even after an interruption.
    with (out / ".suite.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise Refused("another writer holds this session") from e
        yield lock


def run_sample(a, out, report, settings, lock, at, r, name, draft):
    directory = out / run_dir(r, draft)
    directory.mkdir(exist_ok=True)
    if directory.is_symlink() or any(os.path.lexists(directory / (name + ext)) for ext in ARTIFACTS):
        raise Refused(f"stale results for {name} in {directory}")
    cmd = [sys.executable, "-B", a.suite, "run", str(directory), name]
    if a.tokens is not None:
        cmd += ["--tokens", str(a.tokens)]
    cmd += ["--bench", os.path.abspath(a.bench), "--model", a.model, "--lib", report["library"]]
    mode = mode_settings(draft)
    record = {"round": r, "order": at, "sample": name, "pending": True}
    if a.compare_drafts:
        record.update(drafts=draft, mode=mode)

    def verify_inputs():
        # The engine compiles its kernels from the checkout at every start, so an edit there
        # changes a run without changing the library or the revision.
        if (revision(a.root) != report["environment"]["revision"]
                or local_changes(a.root) != report["environment"]["local_changes"]
                or sha256_file(Path(a.bench) / "inputs" / (name + ".json")) != report["inputs_sha256"][name]
                or sha256_file(Path(a.root) / a.suite) != report["suite_sha256"]
                or library(a) != (report["library"], report["library_sha256"])
                or any(report[k] != v for k, v in checkpoint_evidence(a.model).items())):
            raise Refused("the revision, tracked files, inputs, benchmark, model or library changed during the session")

    def ready():
        verify_inputs()
        report["runs"].append(record)
        save(out, report)

    measured_run, text = measured(a, cmd, {**os.environ, **settings, **mode}, directory / (name + ".log"), ready, lock)
    record.update(measured_run)
    if record["exit"] != 0:
        raise Refused(f"the run of {name} in round {r} failed: {text.strip()[-400:]}")
    verify_inputs()
    fields = raw_run(directory, report, name)
    if fields["nospec"] == draft:
        raise Refused(f"{name} ran without drafts" if draft else f"{name} ran with drafts")
    if not valid_rate(fields, report) or fields["library"] != report["library"]:
        raise Refused(f"the run of {name} in round {r} has no valid decode rate or used another library")
    record.update(fields)
    record["timing_flags"] = timing_flags(record)
    del record["pending"]
    save(out, report)
    print(f"round {r} {name} drafts {'on' if draft else 'off'}: {record['decode_tok_s']} tok/s over "
          f"{record['gen_tokens']} tokens, {record['seconds']} s", flush=True)


def run(a):
    a.root, a.model = os.path.abspath(a.root), os.path.abspath(os.path.expanduser(a.model))
    out = Path(a.out).absolute()
    out.mkdir(parents=True, exist_ok=True)
    with session_lock(out) as lock:
        if (out / "session.json").exists() and not a.resume:
            raise Refused(f"{a.out} already holds a session")
        settings = checked_settings(a)
        config = configuration(a, settings)
        report = resume_session(out, config) if a.resume else {**config, "runs": [], "failures": []}
        if not a.resume:
            verify_runs(out, report, resume=True)
        schedule = order(report["samples"], a.rounds, a.compare_drafts)
        try:
            for at in range(len(report["runs"]), len(schedule)):
                if at:
                    time.sleep(a.pause)
                run_sample(a, out, report, settings, lock, at, *schedule[at])
            verify_runs(out, report)
            if report["check"] == 3:
                report["tables"] = tables(a, out, settings)
                verify_tables(report)
            final = host(a)
            if final["revision"] != report["environment"]["revision"]:
                raise Refused("the revision changed during the session")
            report["environment"]["power_at_end"] = final["power"]
            report["timing_valid"] = not any(r["timing_flags"] for r in report["runs"])
            report["summary"] = summarize(report)
        finally:
            if report["runs"]:
                save(out, report)
    show(report)
    if not report["summary"]["same_tokens"]:
        raise Refused("different tokens or different ids.json bytes for " + ", ".join(differing_ids(report)))


def show(report):
    if report.get("timing_valid") is False:
        print("INVALID TIMING:", ", ".join(sorted({f for r in report["runs"] for f in r["timing_flags"]})))
    if report.get("check") == 3:
        for key in ("off", "on"):
            print(f"drafts {key}\n{report['tables'][key]}")
        print("all ids.json files match" if report["summary"]["same_tokens"] else "DIFFERENT ids.json files")
        return
    if is_paired(report):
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
    before = 0
    for turn, (x, y) in enumerate(zip(ours["gen_ids"], theirs["gen_ids"])):
        if ours["fed_ids"][turn] != theirs["fed_ids"][turn]:
            return {"state": "inputs differ", **({"turn": turn} if turn else {})}
        n = min(len(x), len(y))
        k = next((i for i in range(n) if x[i] != y[i]), None if len(x) == len(y) else n)
        if k is not None:
            return {"state": "differs", "turn": turn, "token": k, "same_before": before + k,
                    "ours": x[k] if k < len(x) else None, "cuda": y[k] if k < len(y) else None}
        before += n
    if len(ours["gen_ids"]) != len(theirs["gen_ids"]):
        return {"state": "differs", "turn": min(len(ours["gen_ids"]), len(theirs["gen_ids"])), "token": 0, "same_before": before, "ours": None, "cuda": None}
    return {"state": "same", "tokens": before}


def cuda_ids(path, name):
    ids = load(path)
    if (not isinstance(ids, dict) or ids.get("name", name) != name or
            any(not isinstance(ids.get(key), list) or not ids[key] or not all(map(valid_ids, ids[key]))
                for key in ("fed_ids", "gen_ids")) or len(ids["fed_ids"]) != len(ids["gen_ids"])):
        raise Refused(f"{name}: invalid CUDA sample, turns or token IDs")
    return ids


def parity_of(directory, report):
    samples = {}
    for name in report["samples"]:
        theirs = os.path.join(directory, "cuda", name + ".ids.json")
        if not os.path.isfile(theirs):
            samples[name] = {"state": "pending"}
            continue
        ours = load(os.path.join(directory, "run-1", name + ".ids.json"))
        samples[name] = {**compare_ids(ours, cuda_ids(theirs, name)), "cuda_ids_sha256": sha256_lf(theirs)}
    return {"schema": "stbl-suite-cuda-parity", "schema_version": 1, "tokens": report["tokens"], "samples": samples}


def show_parity(parity):
    for name, v in parity["samples"].items():
        detail = {"same": lambda: f"the same {v['tokens']} tokens",
                  "differs": lambda: f"first difference at token {v['token']} of turn {v['turn']} (ours {v['ours']}, CUDA {v['cuda']}), {v['same_before']} the same before it",
                  "inputs differ": lambda: f"the prompts are not the same token IDs at turn {v.get('turn', 0)}",
                  "pending": lambda: "pending (no CUDA run supplied)"}[v["state"]]()
        print(f"CUDA parity {name}: {detail}")


def parity(a):
    directory = os.path.abspath(a.session)
    report = verify_session(directory)
    if a.cuda:
        # Validate the whole incoming batch before replacing any archived sample.
        sources = {name: Path(a.cuda, name + ".ids.json") for name in report["samples"]}
        imports = {name: path for name, path in sources.items() if path.is_file()}
        if not imports:
            raise Refused("no matching CUDA samples in the supplied directory")
        for name, path in imports.items():
            cuda_ids(path, name)
        os.makedirs(os.path.join(directory, "cuda"), exist_ok=True)
        for path in imports.values():
            shutil.copyfile(path, Path(directory, "cuda", path.name))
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
    selected = default_lib(a.root)
    if not os.path.samefile(Path(a.root) / relative, Path(a.root) / selected):
        raise Refused(f"check 1 uses {selected} through run.py")
    # An explicit legacy name can be a symlink to the backend selected by run.py.
    a.lib = None
    relative = selected
    backend = {}
    if platform.system() == "Darwin":
        if os.environ.get("STBL_BACKEND") not in (None, "", "metal"):
            raise Refused("Metal sessions need STBL_BACKEND=metal")
        backend = {"STBL_BACKEND": "metal"}
    env = host(a)
    os.makedirs(out, exist_ok=True)
    report = {"schema": "stbl-check1", "schema_version": 1, "environment": env, "library": relative, "library_sha256": library_sha256,
              **checkpoint_evidence(a.model),
              "prompt": a.prompt, "tokens": a.tokens, "runs": [], "same_tokens": False}

    def verify_inputs():
        if (revision(a.root) != env["revision"] or local_changes(a.root) != env["local_changes"]
                or library(a) != (relative, library_sha256)
                or any(report[k] != v for k, v in checkpoint_evidence(a.model).items())):
            raise Refused("the checkout, library or checkpoint changed during check 1")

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
            record, text = measured(a, cmd, {**os.environ, **backend, "STBL_DSPARK": str(int(draft))},
                                    os.path.join(out, f"check1-{i + 1}.log"), ready=verify_inputs)
            report["runs"].append(record)
            if record["exit"] != 0 or not os.path.isfile(path):
                raise Refused(f"run {i + 1} of check 1 failed: {text.strip()[-400:]}")
            verify_inputs()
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
        return None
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
    if paired:
        # The large arrays stay on the measuring machine. A pair of identical
        # but incomplete descriptors cannot establish parity in a portable archive.
        arrays = runs[0]["arrays"]
        for name, desc in arrays.items():
            shape = desc["shape"]
            if (not re.fullmatch("[0-9a-f]{64}", desc["sha256"]) or
                    not re.fullmatch(r"[<>=]f[248]" if name == "logits" else r"[<>=][iu][248]", desc["dtype"]) or
                    len(shape) != (2 if name == "logits" else 1) or any(type(n) is not int or n <= 0 for n in shape) or
                    (name != "prompt_ids" and shape[0] != report["tokens"])):
                raise Refused(f"check 1: invalid {name} array evidence")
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
    return report


# ---- check and archive ----

def verify_session(directory):
    out = Path(directory)
    report = load(out / "session.json")
    version = report.get("schema_version")
    if (report.get("schema") != SCHEMA or version not in (1, 2, 3) or
            (version != 3 and any(k in report for k in ("check", "paired", "state_sha256")))):
        raise Refused("not a suite session report")
    paired = is_paired(report)
    label = session_label(paired, report["tokens"], bool(report.get("specs")))
    settings = report["settings"]
    labels = [label] + ([{**label, "prefill": OLD_LABEL["prefill"]}] if label["prefill"] == LABEL["prefill"] else [])
    if (report["label"] not in labels or
            settings.get("SUITE_NOSPEC") != (None if paired else "1") or
            settings.get("SUITE_REPLAY") or settings.get("SUITE_WARM") or (paired and "STBL_DSPARK" in settings)):
        raise Refused("the session label disagrees with the draft settings")
    names = report["samples"]
    if (not names or len(set(names)) != len(names) or set(report["inputs_sha256"]) != set(names) or
            any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names)):
        raise Refused("invalid suite sample list")
    if report.get("check") == 3:
        if not paired or names != list(SUITE) or report["rounds"] != 1 or report["tokens"] is not None:
            raise Refused("Check 3 requires all 13 samples at suite1 lengths in both modes")
    elif report["rounds"] < 2 or report["tokens"] < 2:
        raise Refused("the short check needs two rounds and two tokens")
    if version == 3:
        if type(paired) is not bool or report["check"] not in (2, 3, None):
            raise Refused("invalid suite protocol")
        if report["check"] == 2 and (names != list(SAMPLES) or report["tokens"] != 512 or report["rounds"] != 2):
            raise Refused("Check 2 requires two rounds at 512 tokens")
        if report["check"] in (2, 3):
            if report["environment"]["local_changes"] is not False:
                raise Refused(f"Check {report['check']} requires a clean checkout")
            for name in names:
                spec = report["specs"][name]
                if spec["cap"] != (SUITE[name][1] if report["check"] == 3 else 512) or spec["cat"] != SUITE[name][0]:
                    raise Refused(f"{name}: unofficial generation cap or category")
    verify_runs(out, report)
    if summarize(report) != report.get("summary"):
        raise Refused("the summary is not what the runs give")
    if not report["summary"]["same_tokens"]:
        raise Refused("different tokens or different ids.json bytes for " + ", ".join(differing_ids(report)))
    if version == 3:
        if report["check"] == 3:
            verify_tables(report)
        if report["timing_valid"] != (not any(r["timing_flags"] for r in report["runs"])):
            raise Refused("invalid timing verdict")
        verify_state(report)
        if (out / "session.md").read_text(encoding="utf-8") != markdown(report):
            raise Refused("session.md disagrees with session.json")
    return report


def check_directory(path, *, require_cuda=False, require_valid_timing=False):
    directory = os.path.abspath(path)
    check1_report = verify_check1(directory)
    report = verify_session(directory)
    if check1_report and report["schema_version"] == 3:
        # The checks share a directory, which may still hold check 1 of an earlier build.
        build = [(r["environment"]["revision"], r["environment"]["local_changes"], r["library_sha256"]) for r in (check1_report, report)]
        if build[0] != build[1]:
            raise Refused("check 1 ran another revision or library than this session")
        # Older Check 1 reports contain neither field.
        keys = ("model_metadata_sha256", "config_sha256")
        if any(k in check1_report for k in keys) and any(
                k not in check1_report or check1_report[k] != report[k] for k in keys):
            raise Refused("check 1 used another checkpoint than this session")
    show(report)
    parity_path = os.path.join(directory, "cuda-parity.json")
    derived = parity_of(directory, report)
    if os.path.isfile(parity_path) and load(parity_path) != json.loads(json.dumps(derived)):
        raise Refused("cuda-parity.json is not what the CUDA files give")
    show_parity(derived)
    if require_cuda:
        for name, sample in derived["samples"].items():
            if sample["state"] != "same":
                raise Refused(f"CUDA parity {name}: {sample['state']}")
    if require_valid_timing and report.get("timing_valid") is not True:
        raise Refused("timing is invalid or unverified")
    print(f"{path}: {len(report['runs'])} runs at {report['environment']['revision']}")
    return check1_report, report


def check(a):
    check_directory(a.session, require_cuda=a.require_cuda, require_valid_timing=a.require_valid_timing)


def check_capacity(a):
    from capacity_scan import verify_comparison, verify_pair
    control = load(a.control)
    if a.layer_report:
        stats = verify_comparison(control, load(a.layer_report), a.context, a.capacity, growth)
        print(f"Layer-wise and chunked continuations match at {stats['spans']} spans, {stats['span_bytes']} buffer bytes.")
    else:
        verify_pair(control, a.context, a.capacity, growth)
    selection = "automatic" if control.get("expect_default") else "explicit"
    print(f"Verified MTP off/on fit at {a.context} positions and {a.capacity} slots "
          f"({selection}, scan schema {control['schema_version']}).")


def check_phase5(a):
    """Read the original sessions or their archived copies without opening the model."""
    options = dict(require_cuda=a.require_cuda, require_valid_timing=a.require_valid_timing)
    first, short = check_directory(a.short, **options)
    if (not first or first["schema_version"] != 2 or first["tokens"] != 256 or first["prompt"] != PROMPT):
        raise Refused("expected paired Check 1 on the official prompt at 256 tokens")
    if short.get("check") != 2 or not is_paired(short):
        raise Refused("expected paired Check 2 in the short directory")
    _, full = check_directory(a.full, **options)
    if full.get("check") != 3:
        raise Refused("expected Check 3 in the full directory")

    # Power, load and wall time vary between invocations. Compare the stable fields
    # that the Mac reports without collecting a machine serial number.
    for key in ("revision", "machine", "chip", "memory_bytes", "os", "kernel", "page_size", "python"):
        value = first["environment"].get(key)
        if not value or any(r["environment"].get(key) != value for r in (short, full)):
            raise Refused(f"missing or mismatched host field: {key}")
    for key in ("library_sha256", "model_metadata_sha256", "config_sha256", "suite_sha256", "settings_sha256"):
        value = short[key]
        reports = (full,) if key in ("suite_sha256", "settings_sha256") else (first, full)
        if not re.fullmatch("[0-9a-f]{64}", value) or any(r.get(key) != value for r in reports):
            raise Refused(f"missing or mismatched {key}")
    for report in (short, full):
        if report["settings"].get("STBL_BACKEND") != "metal":
            raise Refused("expected the Metal backend for both speed checks")
        if report["settings"].keys() - {"STBL_BACKEND", "STBL_BENCH", "STBL_OFFICIAL"}:
            raise Refused("unexpected engine overrides in the speed checks")

    # Both samples have one turn. Check 2 caps the same input at 512, while
    # Check 3 can keep generating to 1024. EOS can stop either run early.
    for name in SAMPLES:
        if short["inputs_sha256"][name] != full["inputs_sha256"][name]:
            raise Refused(f"{name}: the prepared inputs differ across Checks 2 and 3")
        left, right = [load(path / "run-1" / (name + ".ids.json")) for path in (a.short, a.full)]
        if (len(left["gen_ids"]) != 1 or left["fed_ids"] != right["fed_ids"] or
                left["gen_ids"][0] != right["gen_ids"][0][:short["tokens"]]):
            raise Refused(f"{name}: generated prefix or prompt differs across Checks 2 and 3")
    if a.capacity_report:
        from cache_policy import CURRENT_POLICY, m5_defaults, m5_pro_48g
        from capacity_scan import MAX_CONTEXT, SCAN_SCHEMA, verify_pair
        scan = load(a.capacity_report)
        if scan.get("layer_prefill_bytes"):
            raise Refused("check the optional layer prefill scan separately from default capacity")
        # Keep the explicit 5,120-slot baseline distinct from a test of the
        # new M5 Pro default. Never infer a pass at a higher slot count.
        default = scan.get("expect_default", False)
        if type(default) is not bool:
            raise Refused("invalid capacity selection mode")
        if default and scan["schema_version"] == 1:
            raise Refused("schema 1 automatic capacity is unverified")
        host = short["environment"]
        if scan["physical_bytes"] != host["memory_bytes"] or scan["prefetch_fill"]:
            raise Refused("expected the same memory size and default prefetch setting for the capacity scan")
        if scan.get("chip", host["chip"]) != host["chip"]:
            raise Refused("the capacity scan used a different chip")
        # The two earlier policies shared the same long-context cache. Never
        # decide which policy ran from the number of slots under test.
        current = scan["schema_version"] == SCAN_SCHEMA
        slots, selection = 5120, "explicit"
        if default:
            selection = "automatic" if current else "historical automatic"
            if m5_pro_48g(host):
                slots, _ = m5_defaults(32768, CURRENT_POLICY if current else 2)
        contexts = {32768}
        for row in scan["runs"]:
            context = row["context"]
            if type(context) is not int or not 16 <= context <= MAX_CONTEXT:
                raise Refused("invalid scan context")
            if context >= 32768:
                contexts.add(context)
                # An explicit scan can try other sizes next to the baseline.
                if default and row["capacity"] != slots:
                    raise Refused(f"expected {selection} capacity of {slots} at {context} positions")
        for context in sorted(contexts):
            verify_pair(scan, context, slots, growth)
        label = (" and ".join(f"{context / 1024:g}K" for context in sorted(contexts)) +
                 f" at {slots} slots ({selection})")
        hashes = ("library_sha256", "config_sha256")
        if not any(key in scan for key in hashes):
            if default:
                raise Refused("missing library and config hashes for automatic capacity")
            print(f"Capacity: {label} passed separately. Legacy scan has no library or config hashes.")
        elif any(scan.get(key) != short[key] for key in hashes):
            raise Refused("the capacity scan used another library or model config")
        else:
            print(f"Capacity: {label} passed with matching library and config hashes.")
    print("Paired Checks 1-3 agree on the build, checkpoint, host configuration and shared samples.")
    for report in (short, full):
        print(f"Check {report['check']}: {report['summary']['verified_drafts']} verified drafts, "
              f"timing {'valid' if report['timing_valid'] else 'flagged'}")


def archive(a):
    source, dest = os.path.abspath(a.session), os.path.abspath(a.dest)
    if os.path.exists(dest) and os.listdir(dest):
        raise Refused(f"{a.dest} is not empty")
    report = verify_session(source)
    # The copy leaves out check 1's .npz files, so only here can they still contradict their record.
    verify_check1(source)
    kept = ["session.json"] + [n for n in ("check1.json", "cuda-parity.json") if os.path.isfile(os.path.join(source, n))]
    artifacts = (".json", ".ids.json")
    if report["schema_version"] == 3:
        kept.append("session.md")
        artifacts = ARTIFACTS
    kept += [f"{run_dir(r['round'], r.get('drafts', False))}/{r['sample']}{suffix}" for r in report["runs"] for suffix in artifacts]
    kept += [os.path.relpath(p, source).replace(os.sep, "/") for p in sorted(glob.glob(os.path.join(source, "cuda", "*.ids.json")))]
    for name in kept:
        os.makedirs(os.path.dirname(os.path.join(dest, name)), exist_ok=True)
        shutil.copyfile(os.path.join(source, name), os.path.join(dest, name))
    check_directory(dest)
    print(f"archived {len(kept)} files")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    full = sub.add_parser("check3", help="suite1 at official lengths, paired drafts off and on")
    full.set_defaults(samples=list(SUITE), rounds=1, tokens=None, set=[], suite=BENCH_SUITE, compare_drafts=True, allow_changes=False)
    for s in (r, full):
        s.add_argument("--bench", required=True)
        s.add_argument("--resume", action="store_true", help="revalidate and continue an incomplete session")
    r.add_argument("--samples", nargs="+", default=list(SAMPLES))
    r.add_argument("--tokens", type=int, default=512)
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--suite", default=BENCH_SUITE, help="from the checkout's root")
    c1 = sub.add_parser("check1")
    c1.add_argument("--tokens", type=int, default=256)
    c1.add_argument("--prompt", default=PROMPT)
    c1.add_argument("--run-script", default=os.path.join("stbl", "run.py"), help="from the checkout's root")
    c1.add_argument("--compare-script", default=os.path.join("scripts", "compare.py"), help="from the checkout's root")
    for s in (r, c1):
        s.add_argument("--compare-drafts", action="store_true", help="compare drafts on against the no-draft baseline")
    for s in (r, c1, full):
        s.add_argument("--out", required=True)
        s.add_argument("--model", required=True)
        s.add_argument("--lib", help="relative to the checkout, defaults to the installed backend")
        s.add_argument("--root", default=REPO, help="the checkout (the default is this script's)")
        s.add_argument("--pause", type=float, default=20.0, help="seconds between two runs")
        s.add_argument("--quiet-seconds", type=float, default=600.0)
        s.add_argument("--vm-quiet-seconds", type=int, default=0,
                       help="wait for stable VM counters before each cold process (0 disables)")
        s.add_argument("--busy", default=BUSY)
        s.add_argument("--allow-busy", action="store_true")
        s.add_argument("--allow-battery", action="store_true")
    for s in (r, c1):
        s.add_argument("--allow-changes", action="store_true")
    q = sub.add_parser("parity")
    q.add_argument("session")
    q.add_argument("--cuda")
    c = sub.add_parser("check")
    c.add_argument("session")
    capacity = sub.add_parser("check-capacity", help="verify an MTP pair and optionally compare a layer-wise scan")
    capacity.add_argument("control", type=Path)
    capacity.add_argument("--capacity", type=int, required=True)
    capacity.add_argument("--context", type=int, default=32768)
    capacity.add_argument("--layer-report", type=Path)
    phase5 = sub.add_parser("check-phase5", help="cross-check the paired archives of checks 1, 2 and 3")
    phase5.add_argument("short", type=Path)
    phase5.add_argument("full", type=Path)
    phase5.add_argument("--capacity-report", type=Path, help="also verify the M5 Pro 32K default or explicit baseline")
    for s in (c, phase5):
        s.add_argument("--require-valid-timing", action="store_true", help="also fail on flagged or unverified timing")
        s.add_argument("--require-cuda", action="store_true", help="require equal CUDA tokens on every sample")
    v = sub.add_parser("archive")
    v.add_argument("session")
    v.add_argument("dest")
    a = p.parse_args()
    if not 0 <= getattr(a, "vm_quiet_seconds", 0) <= 600:
        p.error("--vm-quiet-seconds accepts 0 to 600 seconds")
    try:
        {"run": run, "check3": run, "check1": check1, "parity": parity, "check": check,
         "check-capacity": check_capacity, "check-phase5": check_phase5, "archive": archive}[a.action](a)
    except (Refused, KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError, OSError, zipfile.BadZipFile) as e:
        print(f"run_suite_session {a.action}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
