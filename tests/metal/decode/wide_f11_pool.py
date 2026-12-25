"""Replay ordered route IDs or a layer trace against a bounded synthetic F11 weight pool."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from wide_f11_replay import extract, integer, read_costs, require, unique


def layer_trace(path, output):
    attributed = None
    jobs = batches = 0

    def metadata(row, spool):
        nonlocal attributed, jobs, batches
        jobs += row["expert_jobs"]
        batches += 1
        require(jobs <= 2**23 and batches <= 2**19, "pool trace too large")
        present = "job_positions" in row
        require(attributed is None or present == attributed, "partial position capture")
        attributed = present
        if present:
            positions = row["job_positions"]
            require(type(positions) is list and len(positions) == row["expert_jobs"], "wrong position count")
            print(integer(row["layer"], 1023, 0), integer(row["span_start"], 2**32 - 1, 0),
                  integer(row["span_rows"], 1024), *(integer(p, 2**32 - 1, 0) for p in positions), file=spool)

    with tempfile.TemporaryFile("w+", encoding="ascii") as spool, path.open("rb") as stream:
        summary, digest = extract(stream, spool, batch_metadata=metadata)
        require(attributed == ("attribution" in summary), "incomplete attribution")
        start = capacity = 0
        if attributed:
            # Reuse the full call/sequence, span, stage and per-position checks.
            from prefill_attribution import analyze
            report = analyze(path)
            require(report["trace_sha256"] == digest, "trace changed during validation")
            start = report["attribution"]["start"]
            capacity = report["attribution"]["span_capacity"]
        print(summary["positions"], summary["expert_layers"], summary["expert_top_k"],
              int("batch_swiglu" in summary["stages"]), start, capacity, file=output)
        spool.seek(0)
        shutil.copyfileobj(spool, output)
    return digest


def snapshot_routes(path, target):
    # Hash the exact bytes that the shared STBLRTRC reader will validate.
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream, target.open("xb") as copy:
        while chunk := stream.read(1 << 20):
            size += len(chunk)
            require(size <= 64 << 20, "route file exceeds 64 MiB")
            digest.update(chunk)
            copy.write(chunk)
    print(f"routes_sha256={digest.hexdigest()}", flush=True)
    return digest.hexdigest()


def check_output(text, native):
    """Refuse a partial run, changed workload, or a simulation passed off as a measurement."""
    def parse(line):
        return unique([pair.split("=") for pair in line.split()])

    header, *sections = text.split("projection=")
    require(len(sections) == 4 and text.endswith("complete pool replay\n"), "incomplete pool replay")
    require(("native Metal projection replay" in header) == native and
            ("host simulation" in header) != native, "wrong pool backend")
    require(native or "_us=" not in text, "simulation reported timing")
    summary, = [line for line in header.splitlines() if line.startswith("source=")]
    fields = parse(summary)
    pool = integer(int(fields["pool"]), 256)
    runs_total = integer(int(fields["runs"]), 2**23)
    integer(int(fields["submissions"]), min(runs_total, 2**19))
    integer(int(fields["jobs"]), 2**23, runs_total)
    crc = None
    reuse = None
    for section, name in zip(sections, ("gate_up binding=global_list", "gate_up binding=bounded_window",
                                        "down binding=global_list", "down binding=bounded_window")):
        require(section.startswith(name + " "), "wrong projection or binding")
        rows = section.splitlines()
        config = parse(rows[0].split(" ", 1)[1])
        distances = [integer(int(x), runs_total, 0) for x in config["reuse_distance"].split(",")]
        counts = config["exceptions_by_slot"].split(",")
        cold = integer(int(config["cold_slots"]), pool)
        require(len(distances) == len(counts) == pool and counts.count("-") == pool - cold and
                sum(distances) + cold == runs_total, "wrong pool reuse totals")
        if crc is None:
            crc = config["workload_crc32c"]
            reuse = distances
        require(config["workload_crc32c"] == crc and reuse == distances, "changed pool workload")
        runs = jobs = control = candidate = tiles = 0
        order = []
        for row in rows[1:]:
            if row.startswith("jobs="):
                plan = parse(row)
                n = integer(int(plan["jobs"]), 64)
                count = integer(int(plan["runs"]), 2**23)
                runs += count
                jobs += n * count
                control += ((n + 7) // 8) * count
                for piece in plan["plan"].split("+"):
                    active, width = piece.split("/")
                    size = integer(int(active), n)
                    n -= size
                    if width == "control":
                        candidate += ((size + 7) // 8) * count
                    else:
                        require(width in ("16", "32", "64") and int(width) // 2 < size <= int(width),
                                "wrong tile width")
                        candidate += count
                        tiles += count
                require(not n, "missing pool tail")
            if not row.startswith("verified="):
                continue
            result = parse(row)
            order.append(result["verified"])
            wide = order[-1] == "B"
            require(result["observed_crc32c"] == crc and int(result["verified_tiles"]) == (tiles if wide else 0)
                    and int(result["dispatches"]) == (candidate if wide else control), "wrong observed pool plan")
            if native:
                for field in ("encode_us", "gpu_us", "wall_us"):
                    value = float(result[field])
                    require(math.isfinite(value) and value > 0, "invalid device timing")
        require(jobs == int(fields["jobs"]) and runs == runs_total and
                order == list("ABBA" if native else "AB"), "wrong pool totals or pass order")


def check_identity(text, host, shaders):
    """Tie a native run to this device, this revision and the shader bytes it loaded."""
    line, = [line for line in text.splitlines() if line.startswith("device=")]
    kernels, grouped, wide = shaders
    if "\nwide unavailable: " in text:
        wide = ""  # B kept the control split throughout.
    require(line.startswith(f"device={host['chip']} math=") and
            line.endswith(f" kernels={kernels} grouped={grouped} wide={wide} revision={host['revision']}"),
            "expected matching native device, revision and shaders")


def measure(args, command, config, digest):
    from wide_f11_calibration import ROOT, SHADERS, suite, validate_health

    out = args.bench
    require(sys.platform == "darwin" and platform.machine() == "arm64" and out.is_absolute(),
            "pool timing requires native Apple Silicon and a fresh absolute output directory")
    require(tuple(args.runner[1:]) == SHADERS, "expected the checkout's shaders in order")
    args.root, args.busy = str(ROOT), suite.BUSY
    args.allow_changes = args.allow_busy = args.allow_battery = False
    args.quiet_seconds, args.vm_quiet_seconds = 600, 60
    out.mkdir(parents=True, exist_ok=False)
    attempt = dict(source="routes" if args.routes else "trace", sha256=digest, pool=args.pool, seed=args.seed,
                   workload=suite.sha256_file(config), build=[suite.sha256_file(p) for p in args.runner])
    raw = out / "raw.txt"
    try:
        host = suite.host(args)
        require(host["power"] == "AC" and host["processes_listed"] and (host["chip"] or "").startswith("Apple "),
                "need Apple Silicon on AC with process checks")
        attempt.update(revision=host["revision"], chip=host["chip"])
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("STBL_", "P5_", "MOCK_", "DYLD_", "METAL_", "MTL_", "SUITE_"))}
        attempt["health"], text = suite.measured(args, command, env, raw)
        validate_health(attempt["health"])
        check_output(text, True)
        check_identity(text, host, attempt["build"][1:])
        require(suite.sha256_file(config) == attempt["workload"] and
                (not args.routes or suite.sha256_file(command[-1]) == digest), "changed pool input")
        require(suite.host(args)["revision"] == host["revision"] and
                [suite.sha256_file(p) for p in args.runner] == attempt["build"], "changed pool build")
        print(text, end="")
    except (suite.Refused, OSError, ValueError, KeyError) as exc:
        attempt["refused"] = str(exc)
        raise ValueError(f"pool timing refused: {exc}") from exc
    finally:
        if raw.exists():
            attempt["raw_sha256"] = suite.sha256_file(raw)
        suite.write(out / "attempt.json", attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    source.add_argument("--routes", type=Path)
    parser.add_argument("--pool", required=True, type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--span", type=int, help="positions per modeled route span (default 776)")
    parser.add_argument("--costs", type=Path)
    parser.add_argument("--bench", type=Path, metavar="OUT", help="require native Metal timing")
    parser.add_argument("runner", nargs=4, metavar="RUNNER_OR_SHADER")
    args = parser.parse_args()
    try:
        args.runner = [Path(p).resolve(strict=True) for p in args.runner]
        require(args.routes or args.span is None, "a layer trace fixes submission boundaries")
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "workload"
            routes = Path(tmp) / "routes"
            command = [*args.runner, "--bench" if args.bench else "--verify", config]
            with config.open("x", encoding="ascii") as output:
                span = integer(776 if args.span is None else args.span, 1024) if args.routes else 0
                print(integer(args.pool, 256), integer(args.seed, 2**32 - 1, 0), span, file=output)
                read_costs(args.costs, output)
                if args.routes:
                    digest = snapshot_routes(args.routes, routes)
                    command.append(routes)
                else:
                    digest = layer_trace(args.trace, output)
            if args.bench:
                measure(args, command, config, digest)
            else:
                done = subprocess.run(command, stdout=subprocess.PIPE, text=True)
                if done.returncode:
                    return done.returncode
                check_output(done.stdout, False)
                print(done.stdout, end="")
            return 0
    except (KeyError, OSError, RecursionError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
