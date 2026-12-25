"""Replay ordered route IDs or a layer trace against a bounded synthetic F11 weight pool."""

import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import wide_f11_order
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


def check_output(text, native, expected=None, prices=None, schedule_only=False):
    """Refuse a partial run, changed workload, or a simulation passed off as a measurement."""
    def parse(line):
        return unique([pair.split("=") for pair in line.split()])

    header, *sections = text.split("projection=")
    require(native or "_us=" not in text, "simulation reported timing")
    summary, = [line for line in header.splitlines() if line.startswith("source=")]
    fields = parse(summary)
    orders = [line for line in header.splitlines() if line.startswith("order=")]
    crc = None
    if expected:
        shape, model, histogram = expected
        require(fields == {k: str(v) for k, v in shape.items()} and len(orders) == 1 and
                parse(orders[0]) == {k: str(v) for k, v in model.items()}, "wrong production order or input")
        crc = str(model["schedule_crc32c"])
        if schedule_only:
            require(not native and text == "host schedule only, no dispatch or timing\n" + summary + "\n" +
                    orders[0] + "\ncomplete pool schedule\n", "invalid schedule-only output")
            return
    else:
        require(not orders and not schedule_only, "unexpected production order")
    require(len(sections) == 4 and text.endswith("complete pool replay\n"), "incomplete pool replay")
    require(("native Metal projection replay" in header) == native and
            ("host simulation" in header) != native, "wrong pool backend")
    loaded = "\nwide unavailable: " not in header
    pool = integer(int(fields["pool"]), 256)
    runs_total = integer(int(fields["runs"]), 2**23)
    integer(int(fields["submissions"]), min(runs_total, 2**19))
    integer(int(fields["jobs"]), 2**23, runs_total)
    reuse = None
    names = ("gate_up binding=global_list", "gate_up binding=bounded_window",
             "down binding=global_list", "down binding=bounded_window")
    for index, (section, name) in enumerate(zip(sections, names)):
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
        if reuse is None:
            reuse = distances
        require(config["workload_crc32c"] == crc and reuse == distances, "changed pool workload")
        if expected:
            require(len(rows) >= 2, "missing pool plans")
            planned = wide_f11_order.plans(rows[1], prices[index], histogram, loaded)
            require(rows[2:2 + len(planned)] == planned, "wrong production plans")
            results = rows[2 + len(planned):]
            if index == 3:
                results = results[:-1]  # The final section also contains the completion line.
            require(all(r.startswith("verified=") for r in results), "unexpected production output")
            for count in counts:
                if count != "-":
                    integer(int(count), 2048 * (1024 if index < 2 else 512), 0)
            if index % 2 == 0:
                global_counts = counts  # The bounded window that follows reads the same matrices.
            require(counts == global_counts, "binding changed weights")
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
        require(loaded or not tiles, "wide tiles without a library")


def check_identity(text, host, shaders):
    """Tie a native run to this device, this revision and the shader bytes it loaded."""
    line, = [line for line in text.splitlines() if line.startswith("device=")]
    kernels, grouped, wide = shaders
    if "\nwide unavailable: " in text:
        wide = ""  # B kept the control split throughout.
    require(line.startswith(f"device={host['chip']} math=") and
            line.endswith(f" kernels={kernels} grouped={grouped} wide={wide} revision={host['revision']}"),
            "expected matching native device, revision and shaders")


def check_run(text, args, command, digest, native):
    if args.order == "production":
        expected = wide_f11_order.model(command[-1], digest, args)
        check_output(text, native, expected, args.prices, args.schedule_only)
    else:
        check_output(text, native)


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
    if args.order == "production":
        attempt["production_order"] = dict(capacity=args.capacity, span=args.span, pinned_routes=args.pinned_routes,
                                           lease_pool=args.lease_pool, pipeline=args.pipeline or "off",
                                           layout=args.layout or "rank", prices=args.prices)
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
        check_run(text, args, command, digest, True)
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
    parser.add_argument("--span", type=int, help="positions per modeled route span (default 776, 1080 for --layout batch)")
    parser.add_argument("--order", choices=("cold", "production"), help="route scheduling model (default cold)")
    parser.add_argument("--capacity", type=int, help="logical main-model cache slots, required for production order")
    parser.add_argument("--lease-pool", type=int, help="LayerPrefill pool limit (default all experts in a layer)")
    parser.add_argument("--pinned-routes", type=int, help="reserved route sets (default 2)")
    parser.add_argument("--pipeline", choices=("off", "on"), help="request an ahead lease (default off)")
    parser.add_argument("--layout", choices=("rank", "batch"), help="production scratch layout (default rank)")
    parser.add_argument("--costs", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bench", type=Path, metavar="OUT", help="require native Metal timing")
    mode.add_argument("--schedule-only", action="store_true", help="check production order without projections")
    parser.add_argument("runner", nargs=4, metavar="RUNNER_OR_SHADER")
    args = parser.parse_args()
    try:
        args.runner = [Path(p).resolve(strict=True) for p in args.runner]
        require(args.routes or (args.span is None and args.order is None), "a layer trace fixes submission boundaries")
        production = args.order == "production"
        if production:
            require(args.capacity is not None, "production order needs --capacity")
            integer(args.capacity, 1024 * 256)
            if args.lease_pool is not None:
                integer(args.lease_pool, 256)
            args.pinned_routes = integer(2 if args.pinned_routes is None else args.pinned_routes, 1024 * 256)
            require(not (args.schedule_only and args.costs), "schedule only takes no prices")
        else:
            require(not args.schedule_only and all(v is None for v in (args.capacity, args.lease_pool,
                    args.pinned_routes, args.pipeline, args.layout)), "cache options require --order production")
        if args.span is None:
            # Production spans of the Qwen4 shape under the default 64 MiB budget.
            args.span = 1080 if args.layout == "batch" else 776
        args.span = integer(args.span, 2048 if production else 1024) if args.routes else 0
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "workload"
            routes = Path(tmp) / "routes"
            action = "--schedule-only" if args.schedule_only else "--bench" if args.bench else "--verify"
            command = [*args.runner, action, config]
            costs = io.StringIO()
            read_costs(args.costs, costs)
            args.prices = [list(map(int, line.split())) for line in costs.getvalue().splitlines()]
            if args.routes:
                digest = snapshot_routes(args.routes, routes)
                command.append(routes)
            with config.open("x", encoding="ascii") as output:
                if production:
                    with routes.open("rb") as f:
                        f.seek(-4, os.SEEK_END)
                        crc = int.from_bytes(f.read(), "little")
                    print("production-v1", args.capacity, args.lease_pool or 0, args.pinned_routes,
                          int(args.pipeline == "on"), int(args.layout == "batch"), crc, file=output)
                print(integer(args.pool, 256), integer(args.seed, 2**32 - 1, 0), args.span, file=output)
                output.write(costs.getvalue())
                if not args.routes:
                    digest = layer_trace(args.trace, output)
            if args.bench:
                measure(args, command, config, digest)
            else:
                done = subprocess.run(command, stdout=subprocess.PIPE, text=True)
                if done.returncode:
                    return done.returncode
                check_run(done.stdout, args, command, digest, False)
                print(done.stdout, end="")
            return 0
    except (KeyError, OSError, RecursionError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
