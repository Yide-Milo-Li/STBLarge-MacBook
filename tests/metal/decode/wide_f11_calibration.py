"""Measure isolated Wide F11 dispatches on Metal or verify a saved calibration without issuing prices."""

import argparse
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
import uuid

import run_suite_session as suite
from wide_f11_replay import integer, read_costs, require, unique


ROOT = Path(__file__).resolve().parents[3]
SHADERS = (ROOT / "stbl/metal/compute/kernels.metal",
           ROOT / "stbl/metal/compute/kernels_f11_columns.metal",
           ROOT / "stbl/models/qwen4_moe/metal/wide_f11/kernels_qwen4_wide_f11.metal")
SCHEMA = "wide-f11-v1"
ROUNDS, REPEATS = 3, 8
LIMIT = 2**31 - 1
# Pin the actual exception counts from Expert(id=0, replayed=true). A change of
# fixture, even one that keeps the average near 2.6%, needs a new calibration.
SHAPES = {"gate_up": (1024, 2048, 54385), "down": (2048, 512, 27226)}
BINDINGS = {"global": "global_list", "window": "bounded_window"}
WIDTHS = (16, 32, 64)
MAX_NOISE = Fraction(1, 10)


def lines(raw):
    require(len(raw) <= 8 << 20 and raw.endswith(b"\n"), "oversized or truncated capture")
    for line in raw[:-1].split(b"\n"):
        require(len(line) <= 1024, "oversized capture row")
        yield line.decode("ascii").split("\t")


def matrix(records, session, *, simulation=False):
    """Consume exactly one schedule. Each record follows a completed, bit-checked submission."""
    rounds, slots, repeats = (1, "AB", 1) if simulation else (ROUNDS, "ABBA", REPEATS)
    for projection, shape in SHAPES.items():
        for binding, mode in BINDINGS.items():
            for jobs in range(1, 65):
                samples = []
                for r in range(rounds):
                    for slot, arm in enumerate(slots):
                        wide = arm == "B" and jobs > 8
                        tile = next(w for w in WIDTHS if w >= jobs) if wide else 0
                        dispatches = 1 if wide else (jobs + 7) // 8
                        totals = [0, 0, 0]
                        for rep in range(repeats):
                            expected = [session, projection, mode, *shape, jobs, r, slot, arm, rep, dispatches, tile]
                            fields = next(records, [])
                            where = f"{projection}/{binding}/{jobs} round {r} slot {slot} repeat {rep}"
                            require(fields[:13] == list(map(str, expected)) and len(fields) == (13 if simulation else 16),
                                    f"missing or mismatched dispatch at {where}")
                            if simulation:
                                continue
                            require(all(re.fullmatch("[1-9][0-9]{0,9}", x) for x in fields[13:]),
                                    f"invalid nanoseconds at {where}")
                            encode, gpu, wall = [integer(int(x), LIMIT) for x in fields[13:]]
                            require(encode + gpu <= wall + 1, f"timing outside submission at {where}")
                            for i, ns in enumerate((encode, gpu, wall)):
                                totals[i] += ns
                        samples.append(totals)
                yield projection, binding, jobs, samples
    require(next(records, []) == ["complete", session] and next(records, None) is None,
            "incomplete or concatenated capture")


def verify_simulation(raw):
    records = lines(raw)
    require(next(records, []) == [SCHEMA, "simulation", "no-timing"], "expected host simulation")
    return sum(1 for _ in matrix(records, "simulation", simulation=True))


def compare(values, control):
    # One slot is the mean of consecutive submissions. Keep rational values
    # through comparisons and rounding, including equality at the noise limit.
    a = [v for i, v in enumerate(values) if i % 4 in (0, 3)]
    b = [v for i, v in enumerate(values) if i % 4 in (1, 2)]
    gains = [1 - Fraction(y, x) for x, y in zip(a, b, strict=True)]

    def stats(v):
        return dict(median_ns=float(median(v)), min_ns=float(min(v)), max_ns=float(max(v)))

    noise = max((max(v) - min(v)) / median(v) for v in ([values] if control else [a, b]))
    return dict(A=stats(a), B=stats(b), gains=list(map(float, gains)), median_gain=float(median(gains)),
                noise=float(noise), noisy=noise > MAX_NOISE,
                clears_noise=min(gains) > 0 and median(gains) > noise)


def summarize(samples, jobs):
    encode, gpu, wall = ([Fraction(t[i], REPEATS) for t in samples] for i in range(3))
    # Only single-dispatch measurements can enter the additive replay model.
    # Round control down and wide up so rounding cannot turn a tie into a win.
    control = jobs <= 8
    elapsed = median(gpu if control else gpu[1::4] + gpu[2::4])
    price = math.floor(elapsed) if control else math.ceil(elapsed)
    return dict(jobs=jobs, gpu_ns=integer(price, LIMIT), encode=compare(encode, control),
                gpu=compare(gpu, control), wall=compare(wall, control))


def price(cells):
    def noisy(cell):
        return cell["gpu"]["noisy"] or cell["wall"]["noisy"]

    if any(noisy(cell) for cell in cells[:8]):
        return None, {"control": "noisy control row"}
    control = [c["gpu_ns"] for c in cells[:8]]
    entry, withheld = {"control": control}, {}
    for width in WIDTHS:
        # One replay price covers every reachable occupancy of this kernel.
        # Check each tail the price could win against the original split.
        # Always check the full tile. The planner can place it ahead of a
        # cheaper tail even where the tile alone would not beat its split.
        group = cells[width // 2:width]
        cost = max(c["gpu_ns"] for c in group)
        for cell in group:
            n = cell["jobs"]
            split = (n // 8) * control[-1] + (control[n % 8 - 1] if n % 8 else 0)
            if noisy(cell):
                withheld[str(width)] = f"noisy at {n} jobs"
                break
            if (n == width or cost < split) and not all(cell[k]["clears_noise"] for k in ("gpu", "wall")):
                withheld[str(width)] = f"gain did not clear repeat noise at {n} jobs"
                break
        else:
            entry[str(width)] = cost
    return entry, withheld


def analyze(raw, manifest):
    require(manifest["schema"] == SCHEMA and manifest["backend"] == "metal" and
            (manifest["rounds"], manifest["order"], manifest["repeats"]) == (ROUNDS, "ABBA", REPEATS) and
            manifest["output"] == "bf16" and manifest["expert"] == 0, "wrong native capture protocol")
    records = lines(raw)
    tag = suite.digest(manifest)
    header = next(records, [])
    host = manifest["host"]
    expected = [SCHEMA, "metal", tag, host["revision"], host["chip"], "MTLLanguageVersion3_2"]
    require(len(header) == 12 and header[:6] == expected and
            header[6:8] in (["MTLMathModeSafe", "MTLMathFloatingPointFunctionsPrecise"],
                            ["legacy_fastMathEnabled_NO", "legacy_default"]) and
            header[8:11] == manifest["build"]["shaders"] and header[11].strip(),
            "expected matching native device, revision, compiler and shaders")
    rows = {}
    for projection, binding, jobs, samples in matrix(records, tag):
        rows.setdefault((projection, binding), []).append(summarize(samples, jobs))

    costs, results = {}, []
    for (projection, binding), cells in rows.items():
        entry, withheld = price(cells)
        if entry is not None:
            costs.setdefault(projection, {})[binding] = entry
        results.append(dict(projection=projection, binding=binding, cells=cells, withheld=withheld))
    return costs, dict(manifest=tag, device=header[4], language=header[5], math=header[6:8], compiler=header[11],
                       units="GPU nanoseconds per dispatch", results=results)


def identity(args, session):
    host = suite.host(args)
    require(host["power"] == "AC" and host["thermal_warning"] is False and host["processes_listed"] is True and
            host["local_changes"] is False and re.fullmatch("[0-9a-f]{40}", host["revision"]) and
            host["chip"].startswith("Apple ") and host["machine"] and host["os"] and host["memory_bytes"],
            "need a clean Apple Silicon checkout, AC power, process list and thermal status")
    host.pop("load_average")
    runner, *shaders = args.runner
    require(tuple(shaders) == SHADERS, "use this checkout's base, grouped and wide shaders in order")
    build = dict(runner=suite.sha256_file(runner), shaders=[suite.sha256_file(p) for p in shaders], flags=args.flags)
    require(re.fullmatch("[0-9a-f]{32}", session) and args.flags and len(set(build["shaders"])) == 3,
            "invalid calibration identity")
    return dict(schema=SCHEMA, session=session, backend="metal", host=host, build=build, rounds=ROUNDS,
                repeats=REPEATS, order="ABBA", output="bf16", expert=0, os_file_cache="uncontrolled")


def validate_health(record):
    require(type(record["exit"]) is int and record["exit"] == 0 and record["busy"] == [] and
            record["thermal_warning"] is False and record["thermal_warning_at_end"] is False and
            not record.get("flags") and not record.get("flagged"), "failed or flagged measurement")
    pre = record["vm_preflight"]
    require(pre["requested_seconds"] == 60 and pre["waited_seconds"] >= pre["stable_seconds"] >= 60 and
            integer(pre["samples"], LIMIT, 2) and integer(pre["end"]["pressure_level"], 1) and
            len(record["memory"]) >= 2,
            "invalid quiet preflight")
    for snap in [pre["end"], *record["memory"]]:
        integer(snap.get("pressure_level", 1), 1)
        for k in ("compressions", "pageouts", "swapins", "swapouts", "swap_used_mb"):
            types = (int, float) if k == "swap_used_mb" else (int,)
            require(type(snap[k]) in types and math.isfinite(snap[k]) and 0 <= snap[k] == pre["end"][k],
                    "VM activity during capture")
    # The projection microbenchmark has no token rates.
    flags = set(suite.timing_flags(record)) - {"no prefill rate", "no decode rate"}
    require(not flags, f"flagged measurement {sorted(flags)}")


def read(path, limit):
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, f"oversized {path.name}")
    return raw


def load(path):
    value = json.loads(read(path, 2 << 20), object_pairs_hook=unique)
    suite.digest(value)  # Reject nonfinite JSON numbers even in auxiliary fields.
    return value


def results(out, manifest, attempt):
    require(attempt.keys() == {"manifest", "health", "raw_sha256"} and attempt["manifest"] == suite.digest(manifest),
            "missing or mismatched attempt")
    validate_health(attempt["health"])
    raw = read(out / "raw.tsv", 8 << 20)
    require(hashlib.sha256(raw).hexdigest() == attempt["raw_sha256"], "changed raw capture")
    costs, summary = analyze(raw, manifest)
    summary.update(attempt=suite.digest(attempt), costs=suite.digest(costs))
    return costs, summary


def measure(args):
    out = args.out
    manifest = identity(args, uuid.uuid4().hex)
    out.mkdir(parents=True, exist_ok=False)
    tag = suite.digest(manifest)
    suite.write(out / "manifest.json", manifest)
    attempt = {"manifest": tag}
    suite.write(out / "attempt.json", attempt)
    raw = out / "raw.tsv"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("STBL_", "P5_", "MOCK_", "DYLD_", "METAL_", "MTL_", "SUITE_"))}
    try:
        # The harness holds the exclusive BenchmarkLock for its entire Metal run.
        attempt["health"], _ = suite.measured(args, [*args.runner, "--calibrate", tag], env, raw)
    except (suite.Refused, OSError, ValueError) as exc:
        attempt["refused"] = str(exc)
        raise
    finally:
        if raw.exists():
            attempt["raw_sha256"] = suite.sha256_file(raw)
        suite.write(out / "attempt.json", attempt)

    # Never promote a prior directory or accept an edited manifest as the live session.
    require(suite.digest(identity(args, manifest["session"])) == tag and suite.digest(load(out / "manifest.json")) == tag
            and suite.digest(load(out / "attempt.json")) == suite.digest(attempt),
            "checkout, build, host or attempt changed")
    costs, report = results(out, manifest, attempt)
    suite.write(out / "summary.json", report)
    # The existing replay parser is the final authority. Publish its input last.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        candidate = Path(tmp) / "costs.json"
        suite.write(candidate, costs)
        read_costs(candidate, io.StringIO())
        candidate.replace(out / "costs.json")
    return costs


def check(args):
    """Recompute against this build and host. A check cannot create or repair costs."""
    out = args.out
    manifest = load(out / "manifest.json")
    require(suite.digest(identity(args, manifest["session"])) == suite.digest(manifest),
            "stale calibration identity")
    costs, report = results(out, manifest, load(out / "attempt.json"))
    require(suite.digest(load(out / "summary.json")) == suite.digest(report), "changed calibration report")
    read_costs(out / "costs.json", io.StringIO())
    require(suite.digest(load(out / "costs.json")) == suite.digest(costs), "changed replay costs")
    return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "check"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--flags", required=True)
    parser.add_argument("runner", nargs=4, type=Path, metavar="RUNNER_OR_SHADER")
    args = parser.parse_args()
    if sys.platform != "darwin" or not args.out.is_absolute():
        parser.error("native calibration requires macOS and an absolute output directory")
    args.runner = [p.resolve(strict=True) for p in args.runner]
    args.root, args.busy = str(ROOT), suite.BUSY
    args.allow_changes = args.allow_busy = args.allow_battery = False
    args.quiet_seconds, args.vm_quiet_seconds = 600, 60
    costs = measure(args) if args.action == "measure" else check(args)
    count = sum(len(entry) - 1 for shape in costs.values() for entry in shape.values())
    print(f"Verified {count}/12 wide prices. See summary.json for withheld rows and widths.")


if __name__ == "__main__":
    try:
        main()
    except (suite.Refused, KeyError, ValueError, OSError, TypeError, AttributeError, OverflowError,
            IndexError, RecursionError) as exc:
        sys.exit(f"Wide F11 calibration failed: {exc}")
