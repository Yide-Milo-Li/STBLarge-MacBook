"""Compare Qwen4 layer prefixes and chunked tails without changing the engine or the suite."""
import argparse
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import sys

import capacity_model
import prefill_bf16 as bf16
from capacity_probe import WIDTH
from check_prefill_profile import health, require
from prefill_arms import COALESCE, LIMITS, add_arm, arm_settings, check_library, switches
import prefill_cases as cases
from prefill_profile import benchmark_lock, environment
import run_suite_session as suite


def schedule(n, tails):
    """A short-tail target is a request to the planner. A split fixes the exact cut."""
    require(n > 0 and tails and len(set(tails)) == len(tails) and all(0 < t < 2**32 for t in tails),
            "need a nonempty prompt and distinct positive uint32 tails")
    arms, skipped = {}, {}

    def add(name, *pieces):
        if any(size <= 0 for _, size in pieces):
            skipped[name] = "split needs a nonempty prefix and suffix"
        elif any(path == "layer" and size <= WIDTH for path, size in pieces):
            skipped[name] = "each layer call needs more than eight positions"
        else:
            arms[name] = [dict(path=path, positions=size) for path, size in pieces]

    add("chunked", ("chunked", n))
    add("layer", ("layer", n))
    for tail in tails:
        short = f"short-tail:{tail}"
        if tail >= n:
            skipped[short] = "target covers the whole prompt"
        else:
            add(short, ("layer", n))
            if short in arms:
                arms[short][0]["target"] = tail
        add(f"split-layer:{tail}", ("layer", n - tail), ("layer", tail))
        add(f"hybrid:{tail}", ("layer", n - tail), ("chunked", tail))
    return arms, skipped


def settings(config, mtp, path="chunked", target=0):
    # Keep even the inactive budget and switches identical on a forced chunked call.
    env = arm_settings(config["arm"], config["budget"])
    env.update(bf16.settings(config))
    env.setdefault(COALESCE, "0")
    env.update(STBL_DSPARK=str(int(mtp)), STBL_MTP_DRAFTS="7", STBL_METAL_PREFETCH_FILL="0",
               STBL_METAL_LAYER_PREFILL=str(int(path == "layer")),
               STBL_METAL_PREFILL_SPAN_CAP=str(config["span_cap"]), STBL_METAL_PREFILL_SHORT_TAIL=str(target))
    return env


def validate(ids, vocab, config):
    # A later C call cannot reject a bad suffix on behalf of an earlier one.
    require(0 < len(ids) <= 1 << 30 and all(type(t) is int and 0 <= t < vocab for t in ids),
            "empty, oversized or out-of-vocabulary ID stream")
    prefix = config["prefix"]
    require(0 <= prefix < len(ids), "prefix must leave at least one new position")
    require(not config["pending"] or (prefix >= 3 and len(ids) - prefix >= 2),
            "pending verification needs three kept IDs and two more to discard")
    window = config["window"]
    extra = 2 if config["mode"] == "parity" else 2 * window
    require(window > 0 and len(ids) + extra <= config["context"] < 2**31,
            "context must fit the prefix, prompt and continuation or both decode windows")
    require(0 <= config["capacity"] < 2**31, "invalid cache capacity")
    require(0 < config["budget"] < 2**64 and
            (config["span_cap"] == 0 or WIDTH < config["span_cap"] < 2**32),
            "need a positive uint64 budget and a disabled or greater-than-eight uint32 span cap")
    require(not (0 < config["span_cap"] < min(2 * WIDTH, len(ids) - prefix)),
            "a split span cap must fit at least two tiles")
    require(config["arm"] != "chunked" and all(s.partition("=")[0] not in LIMITS for s in switches(config["arm"])),
            "select a common layer layout with --arm, and set limits with --span-cap and --tails")
    return schedule(len(ids) - prefix, config["tails"])


def read_input(ckpt, path, source):
    raw = path.read_bytes()
    words = raw.split()
    require(words and all(w.isdigit() for w in words), "expected whitespace-separated decimal IDs")
    ids = [int(w) for w in words]
    info = dict(source=source, count=len(ids), sha256=suite.digest(ids))
    if source == "fixture":
        cycle = [int(w) for w in (ckpt / "ids.txt").read_bytes().split()]
    else:
        import tokenizers
        tokenizer = tokenizers.Tokenizer.from_file(str(cases.tokenizer_path(ckpt)))
        cycle = cases.training_cycle(lambda text: tokenizer.encode(text, add_special_tokens=False).ids, source)
        info.update(keys=cases.MIXES[source], training_sha256=suite.sha256_lf(cases.TRAIN),
                    tokenizer_version=tokenizers.__version__, revision=suite.load(cases.MODEL / "model.json")["revision"])
    require(cycle and all(t == cycle[i % len(cycle)] for i, t in enumerate(ids)),
            "IDs differ from the specified fixture or training mix")
    return ids, dict(info, cycle=len(cycle), file_sha256=hashlib.sha256(raw).hexdigest())


def outcome(row):
    """Drop what may vary between processes. Total lookups follow from the routes, unlike hits and misses."""
    return {k: v for k, v in row.items() if k not in ("before", "after", "delta", "seconds")}


def check_lookups(call, model):
    """Bound the union of ranked experts separately for each span or chunk."""
    layers, k, experts = model["layers"], model["top_k"], model["experts"]
    # The pending verification block routes all five positions before rollback.
    spans = [call["positions"]] if call["path"] == "verify" else call["spans"]
    lower = layers * k * len(spans)
    upper = layers * sum(min(experts, n * k) for n in spans)
    hits, misses = call["delta"]["main"]
    require(lower <= hits + misses <= upper and hits + misses == call["lookups"],
            f"invalid main lookup count at offset {call['offset']}, expected {lower}..{upper}")
    require(call["offset"] or misses >= layers * k, "too few misses for a cold model")


def compare(rows, parity, config, model):
    """Compare only matched cold observations. Never use same-open counters here."""
    control = rows["chunked"]
    count = control["calls"][-1]["pos"]
    arms, _ = schedule(count - config["prefix"], config["tails"])
    require(rows.keys() == arms.keys(), "incomplete set of cold observations")
    for arm, row in rows.items():
        require(row["ready"] == 0 and row["free"] == row["opened"]["slots"], f"{arm}: expected empty cache")
        require(row["arm"] == arm and row["mtp"] == control["mtp"] and row["opened"] == control["opened"]
                and row["backend"] == control["backend"] and row["input"] == control["input"],
                f"{arm}: unmatched model, input or cache policy")
        require(list(map(outcome, row["setup"])) == list(map(outcome, control["setup"])),
                f"{arm}: different history before the prompt")
        for call in (*row["setup"], *row["calls"]):
            check_lookups(call, model)
        offset = config["prefix"]
        for call, piece in zip(row["calls"], arms[arm], strict=True):
            env = settings(config, row["mtp"], piece["path"], piece.get("target", 0))
            require(call["offset"] == offset and call["pos"] == offset + piece["positions"] and
                    call["settings"] == env and all(call[k] == v for k, v in piece.items()),
                    f"{arm}: different call settings or slice")
            offset = call["pos"]
        last = row["calls"][-1]
        for key in ("token", "logits", "pos"):
            require(last[key] == control["calls"][-1][key], f"{arm}: cold prefill {key} differs")
        if parity:
            require(all(last[k] == parity["output"][k] for k in ("token", "logits", "pos")) and
                    row["opened"] == parity["opened"] and row["backend"] == parity["backend"] and
                    all(all(c[k] == v for k, v in p.items())
                        for c, p in zip(row["calls"], parity["calls"][arm], strict=True)),
                    f"{arm}: cold prefill differs from parity")
        for window in ("first", "steady"):
            require(outcome(row[window]) == outcome(control[window]), f"{arm}: mismatched {window} decode window")
            if not row["mtp"]:
                require(row[window]["lookups"] == config["window"] * model["layers"] * model["top_k"],
                        f"{arm}: wrong number of single-step lookups in {window}")
    pairs = []
    for tail in config["tails"]:
        split, hybrid = rows.get(f"split-layer:{tail}"), rows.get(f"hybrid:{tail}")
        if not hybrid:
            continue
        if split:
            require(outcome(split["calls"][0]) == outcome(hybrid["calls"][0]), "different first calls at the same split")
        full = rows["layer"]["prefill_seconds"]
        pairs.append(dict(mtp=control["mtp"], tail=tail,
                          split_overhead_seconds=split["prefill_seconds"] - full if split else None,
                          hybrid_minus_split_seconds=hybrid["prefill_seconds"] - split["prefill_seconds"] if split else None,
                          hybrid_minus_layer_seconds=hybrid["prefill_seconds"] - full))
    return pairs


def capture(a, config, lock):
    model, _ = capacity_model.read_model(a.ckpt)
    ids, source = read_input(a.ckpt, a.ids, a.source)
    arms, skipped = validate(ids, model["vocab"], config)
    for name, reason in skipped.items():
        print(f"SKIP {name}: {reason}")
    fixture = a.source == "fixture"
    check_library(a.lib, config["arm"])
    bf16.check_library(config, a.lib)
    check_library(a.lib, "short-tail=1+span-cap=16")
    host = suite.host(a)
    if not fixture:
        require(host["power"] == "AC" and host["thermal_warning"] is False and host["processes_listed"],
                "need AC, a visible process list and no thermal warning")
    build = cases.fingerprint(a.ckpt, a.lib, fixture)
    manifest = dict(schema="stbl-metal-prefill-hybrid-1", config=config, input=source, model=model,
                    arms=arms, skipped=skipped, build=build, host=host, compiler=a.compiler,
                    os_file_cache="uncontrolled", diagnostic_only=True, timing_fields=cases.TIMING,
                    hybrid_eligible=any(name.startswith("hybrid:") for name in arms))
    a.out.mkdir(parents=True, exist_ok=False)
    suite.write(a.out / "manifest.json", manifest)
    suite.write(a.out / "ids.json", ids)
    attempts, parity, observations, comparisons = [], [], [], []

    def run(mtp, arm):
        index = len(attempts)
        job = dict(mtp=mtp, arm=arm)
        attempts.append(job)
        suite.write(a.out / "attempts.json", attempts)
        print(f"{index:03} mtp={mtp} {arm}", flush=True)
        env = environment(dict(case=dict(config, mtp=mtp), arm="P"), None, fixture, None)
        env.update(settings(config, mtp))
        worker = Path(__file__).with_name("prefill_hybrid_worker.py")
        cmd = [sys.executable, "-B", str(worker), str(a.ckpt), str(a.lib), str(a.out), str(index), str(os.getpid())]
        log = a.out / f"{index:03}.log"
        try:
            job["health"], _ = suite.measured(a, cmd, env, log, lock=lock)
        except (suite.Refused, ValueError) as exc:
            job["refused"] = str(exc)
            raise
        finally:
            suite.write(a.out / "attempts.json", attempts)
        require(job["health"]["exit"] == 0, f"{arm} failed, see {log.name}")
        data = suite.load(a.out / f"{index:03}.json")
        bf16.match(config, data)
        require(data["arm"] == arm and data["mtp"] == mtp and data["manifest"] == suite.digest(manifest) and
                data["input"] == source["sha256"] and cases.fingerprint(a.ckpt, a.lib, fixture) == build,
                "worker, input or build changed during capture")
        if not fixture:
            require(suite.revision(a.root) == host["revision"] and suite.local_changes(a.root) is False,
                    "checkout changed during capture")
            sample = dict(parity=True) if arm == "parity" else dict(
                prefill=dict(pos=len(ids) - config["prefix"], seconds=data["prefill_seconds"]), first=data["first"])
            health(job["health"], sample)
        return data

    for mtp in {"off": [False], "on": [True], "both": [False, True]}[a.mtp]:
        same = None
        if a.mode != "observe":
            same = run(mtp, "parity")
            parity.append(same)
        if a.mode != "parity":
            rows = {arm: run(mtp, arm) for arm in arms}
            comparisons.extend(compare(rows, same, config, model))
            observations.extend(rows.values())
    suite.write(a.out / "report.json", dict(manifest, parity=parity, observations=observations, comparisons=comparisons))
    print(f"PASS {len(parity)} same-open checks, {len(observations)} cold observations, "
          f"{len(skipped)} ineligible arms per mode. Diagnostic only.")


def decimal(value):
    if not value.isascii() or not value.isdigit():
        raise argparse.ArgumentTypeError("expected an unsigned decimal integer")
    return int(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "lib", "ids", "out"):
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--source", choices=("fixture", *cases.MIXES), required=True)
    p.add_argument("--context", type=decimal, required=True)
    p.add_argument("--window", type=decimal, default=128)
    p.add_argument("--capacity", type=decimal, default=0)
    p.add_argument("--prefix", type=decimal, default=0)
    p.add_argument("--pending", action="store_true", help="keep three of five verified positions at the end of the prefix")
    p.add_argument("--tails", type=decimal, nargs="+", default=[8, 16, 32, 64, 128])
    p.add_argument("--budget", type=decimal, default=64 << 20)
    p.add_argument("--span-cap", type=decimal, default=0)
    add_arm(p)
    p.add_argument("--mtp", choices=("off", "on", "both"), default="both")
    p.add_argument("--mode", choices=("parity", "observe", "both"), default="both")
    p.add_argument("--compiler", help="compiler and build flags, without local paths")
    a = bf16.parse_args(p)
    fixture = a.source == "fixture"
    if not fixture and (sys.platform != "darwin" or not a.compiler):
        p.error("production training inputs require macOS and --compiler")
    if sys.platform == "win32":
        p.error("the worker needs Linux or macOS. On Windows run the fixture under WSL")
    a.arm = a.arm or "layer"
    config = {k: v for k, v in vars(a).items() if k not in ("ckpt", "lib", "ids", "out", "source", "compiler")}
    a.root, a.busy = str(cases.ROOT), suite.BUSY
    a.allow_battery = a.allow_changes = a.allow_busy = fixture
    a.quiet_seconds, a.vm_quiet_seconds = (0, 0) if fixture else (600, 60)
    with (nullcontext() if fixture else benchmark_lock()) as lock:
        capture(a, config, lock)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, suite.Refused) as exc:
        sys.exit(str(exc))
