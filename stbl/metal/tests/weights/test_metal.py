"""Run the disk-to-Metal consumer and check full coverage independently."""

import argparse
import csv
import json
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import fixture


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def metadata(args, tmp):
    report = tmp / "metadata.json"
    subprocess.run(
        [
            args.build_dir / "verify",
            "--mode",
            "metadata",
            "--spec",
            "production",
            "--ckpt",
            args.ckpt,
            "--f11",
            args.f11,
            "--f11res",
            args.f11res,
            "--json",
            report,
        ],
        check=True,
    )
    info = json.loads(report.read_text())
    require(
        info["source_revision"] == info["expected_revision"],
        "unconfirmed production revision",
    )
    require(info["all_shards_sha256_verified"], "missing shard identity evidence")
    require(
        info["total_resident_skips"] == 0, "production requires all resident matrices"
    )
    return info


def expected_slices(suite, ckpt, f11):
    """Build the comparison set from registry patterns, source headers and the binary index."""
    layers, experts = {
        "small": (2, 2),
        "qwen-shapes": (1, 2),
        "production": (40, 256),
    }[suite]
    shapes = ((16, 512), (12, 544)) if suite == "small" else ((1024, 2048), (2048, 512))
    sizes = [fixture.f11_expert_block_bytes(*shape) for shape in shapes]
    registry = fixture.load_qwen4_registry()
    headers = fixture.parse_safetensors_headers(ckpt)
    index = (f11 / "index.bin").read_bytes()
    require(len(index) == (layers + 1) * experts * 2 * 16, "unexpected index size")
    exc_size = (f11 / "exc.bin").stat().st_size
    expected = {}
    cursor = 0
    for ordinal in range(layers + 1):
        mtp = ordinal == layers
        layer = 0 if mtp else ordinal
        patterns = (
            registry["expert_patterns"][2:] if mtp else registry["expert_patterns"][:2]
        )
        for expert in range(experts):
            packed_offset = expert * sum(sizes)
            for projection, pattern in enumerate(patterns):
                name = pattern.replace("{L}", str(layer))
                shard, dtype, shape, offset, length = headers[name]
                rows, k = shapes[projection]
                size = rows * k * 2
                require(
                    dtype == "BF16"
                    and shape == [experts, rows, k]
                    and length == experts * size,
                    f"unexpected source shape or dtype for {name}",
                )
                idx = (ordinal * experts + expert) * 2 + projection
                _, _, n, base = struct.unpack_from("<4I", index, idx * 16)
                require(
                    base == cursor and base + n <= exc_size,
                    f"invalid exception window {idx}",
                )
                cursor += n
                expected[name, expert] = {
                    "group": "mtp" if mtp else "main",
                    "layer": layer,
                    "projection": projection,
                    "layout": "K",
                    "rows": rows,
                    "k": k,
                    "shard": shard,
                    "source_offset": offset + expert * size,
                    "source_bytes": size,
                    "packed_offset": packed_offset,
                    "packed": sizes[projection],
                    "base": base,
                    "exceptions": n,
                    "last": int(n > 0 and cursor == exc_size),
                }
                packed_offset += sizes[projection]
    require(cursor == exc_size, "incomplete index coverage")
    for pattern in registry["resident_patterns"]:
        for layer in range(layers if "{L}" in pattern else 1):
            name = pattern.replace("{L}", str(layer))
            if "{L}" in pattern and name not in headers:
                continue
            shard, dtype, (rows, k), offset, length = headers[name]
            require(
                dtype == "BF16" and length == rows * k * 2,
                f"invalid resident source {name}",
            )
            expected[name, -1] = {
                "group": "resident",
                "layer": -1,
                "projection": -1,
                "layout": "K" if k % 512 else "W",
                "rows": rows,
                "k": k,
                "shard": shard,
                "source_offset": offset,
                "source_bytes": length,
                "base": 0,
                "last": 0,
            }
    return expected


def check_coverage(stdout, suite, ckpt, f11, f11res, info=None):
    device, slack_text, *lines = stdout.splitlines()
    slack = int(slack_text)
    require(slack == 8, "unexpected F11 exception slack")
    remaining = expected_slices(suite, ckpt, f11)
    shapes = {}
    totals = Counter()
    counts = Counter()
    resident_ranges = []
    peak_stage = peak_gpu = peak_window = 0
    for row in csv.DictReader(lines, delimiter=" "):
        for field in (
            "layer",
            "expert",
            "projection",
            "rows",
            "k",
            "packed",
            "base",
            "exceptions",
            "last",
            "source_offset",
            "source_bytes",
            "packed_offset",
        ):
            row[field] = int(row[field])
        identity = (row["tensor"], row["expert"])
        reference = remaining.pop(identity, None)
        require(reference is not None, f"duplicate or unexpected matrix {identity}")
        for field, value in reference.items():
            if row[field] != value:
                raise AssertionError(
                    f"{identity} {field}: got {row[field]}, expected {value}"
                )
        path, group, layout = row["path"], row["group"], row["layout"]
        projection, rows, k = row["projection"], row["rows"], row["k"]
        packed, base, n = row["packed"], row["base"], row["exceptions"]
        size = rows * k * 2
        gpu = path == "metal"
        resident = group == "resident"
        expected_path = "metal" if layout == "K" and k % 512 == 0 else "cpu_stage"
        require(path == expected_path, f"wrong decode path: {identity}")
        label = "resident" if resident else ("gate_up_proj", "down_proj")[projection]
        key = (path, group, layout, label, rows, k)
        if key not in shapes:
            shapes[key] = {
                "path": path,
                "group": group,
                "layout": layout,
                "projection": label,
                "rows": rows,
                "k": k,
                "blocks": 0,
                "bf16_bytes": 0,
            }
        shapes[key]["blocks"] += 1
        shapes[key]["bf16_bytes"] += size
        counts[group, label if not resident else layout] += 1
        totals[path + "_blocks"] += 1
        totals[path + "_bf16_bytes"] += size
        if resident:
            resident_ranges.append((row["packed_offset"], packed))
        else:
            totals["slot_bytes"] += packed
            totals["exception_bytes"] += n
            totals["slots"] += projection == 0
        if gpu:
            peak_window = max(peak_window, n + slack)
            peak_gpu = max(peak_gpu, packed + n + slack + size)
            totals["metal_nonzero_base_blocks"] += base > 0
            totals["metal_empty_windows"] += n == 0
            totals["metal_final_exception_blocks"] += row["last"]
        else:
            peak_stage = max(peak_stage, size)

    if remaining:
        raise AssertionError(
            f"missing matrices: {len(remaining)}, first: {next(iter(remaining))}"
        )
    cursor = 0
    for offset, length in sorted(resident_ranges):
        require(
            offset == cursor and length > 0 and length % 4096 == 0,
            "invalid resident packed range",
        )
        cursor += length
    require(
        cursor == (f11res / "res.bin").stat().st_size,
        "incomplete resident file coverage",
    )

    main, mtp, res_k, res_w = {
        "small": (4, 2, 4, 5),
        "qwen-shapes": (2, 2, 2, 2),
        "production": (10240, 256, 81, 483),
    }[suite]
    expected = {("resident", "K"): res_k, ("resident", "W"): res_w}
    for group, slots in (("main", main), ("mtp", mtp)):
        for projection in ("gate_up_proj", "down_proj"):
            expected[group, projection] = slots
    require(counts == expected, f"incomplete coverage: {counts}")
    require(totals["metal_nonzero_base_blocks"] > 0, "no global exception offsets")
    if suite == "small":
        require(totals["metal_empty_windows"] > 0, "missing zero-exception Metal block")
        require(
            totals["metal_blocks"] == 6 and totals["cpu_stage_blocks"] == 15,
            "missing K tail",
        )
    else:
        require(totals["metal_blocks"] == 2 * (main + mtp), "missing Metal projection")
        require(totals["metal_final_exception_blocks"] == 1, "missing final exception")
        require(
            totals["slot_bytes"] == 4374528 * (main + mtp), "unexpected Qwen slot size"
        )
    if info:
        groups = info["expert_blocks_by_group"].values()
        layouts = info["resident_matrices_by_layout"].values()
        require(
            totals["metal_bf16_bytes"] == sum(g["raw_bytes"] for g in groups),
            "expert size",
        )
        require(
            totals["exception_bytes"] == sum(g["exception_count"] for g in groups),
            "exc.bin size",
        )
        require(
            totals["cpu_stage_bf16_bytes"] == sum(g["raw_bytes"] for g in layouts),
            "resident size",
        )
    return {
        "device": device,
        "mismatches": 0,
        "unique_matrices": sum(counts.values()),
        "totals": dict(totals),
        "coverage": list(shapes.values()),
        "peak_cpu_bf16_stage_bytes": peak_stage,
        "peak_metal_exception_buffer_bytes": peak_window,
        "peak_metal_decode_buffer_bytes": peak_gpu,
        "exception_slack_bytes": slack,
        "scope": "Metal K decode compared with CPU and source. K tails and W staged on CPU only.",
    }


def scan(args, suite, ckpt, f11, f11res, info=None):
    start = time.monotonic()
    run = subprocess.run(
        [args.build_dir / "test_metal", suite, ckpt, f11, f11res, args.kernels],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    result = check_coverage(run.stdout, suite, ckpt, f11, f11res, info)
    result["elapsed_seconds"] = round(time.monotonic() - start, 3)
    return result


def run_suite(args, suite):
    with tempfile.TemporaryDirectory(prefix="f11-metal-") as temp:
        tmp = Path(temp)
        if args.ckpt:
            info = metadata(args, tmp)
            result = scan(args, suite, args.ckpt, args.f11, args.f11res, info)
            for key in (
                "source_revision",
                "source_revision_evidence",
                "expert_tag",
                "resident_tag",
            ):
                result[key] = info[key]
        else:
            ckpt = tmp / "model"
            fixture.build_fixture(ckpt, suite)
            for proc in fixture.run_converters(args.build_dir, ckpt):
                if proc.returncode:
                    print(proc.stdout + proc.stderr, file=sys.stderr)
                    proc.check_returncode()
            before = fixture.hash_dir(tmp)
            result = scan(args, suite, ckpt, tmp / "model.f11", tmp / "model.f11res")
            require(
                before == fixture.hash_dir(tmp),
                "consumer modified checkpoint or store",
            )
            result["fixture_hashes_unchanged"] = True
        return result


def write_report(path, record):
    # Readers see a complete JSON document even if a scan is interrupted.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)


def failure_message(error):
    # Keep local paths and command arguments out of saved reports.
    if isinstance(error, subprocess.CalledProcessError):
        return f"{Path(error.cmd[0]).name} exited with code {error.returncode}"
    if isinstance(error, OSError):
        return f"{type(error).__name__}: {error.strerror}"
    if isinstance(error, AssertionError):
        return str(error)
    return type(error).__name__


def run_with_reports(args, suites):
    history = args.build_dir / "weights-7-runs"
    history.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-")
    run = Path(tempfile.mkdtemp(prefix=stamp, dir=history))

    def publish(suite, status, **fields):
        latest = args.build_dir / f"weights-7-{suite}.json"
        record = {
            "suite": suite,
            "run_id": run.name,
            "status": status,
            "passed": status == "passed",
        }
        record.update(fields)
        write_report(run / latest.name, record)
        write_report(latest, record)
        return latest

    for suite in suites:
        latest = args.build_dir / f"weights-7-{suite}.json"
        # Preserve the original, unversioned report on the first upgrade.
        if latest.exists() and not any(history.glob(f"*/{latest.name}")):
            legacy = history / "legacy"
            legacy.mkdir(exist_ok=True)
            (legacy / latest.name).write_bytes(latest.read_bytes())
        publish(suite, "pending")

    for i, suite in enumerate(suites):
        evidence = {"started_utc": datetime.now(UTC).isoformat()}
        publish(suite, "running", **evidence)
        try:
            evidence["runner_sha256"] = fixture.sha256_file(Path(__file__))
            evidence["fixture_sha256"] = fixture.sha256_file(Path(fixture.__file__))
            evidence["binary_sha256"] = fixture.sha256_file(
                args.build_dir / "test_metal"
            )
            evidence["kernel_sha256"] = fixture.sha256_file(args.kernels)
            result = run_suite(args, suite)
        except BaseException as error:
            publish(suite, "failed", error=failure_message(error), **evidence)
            for skipped in suites[i + 1 :]:
                publish(skipped, "skipped", error=f"{suite} failed")
            raise
        report = publish(suite, "passed", **evidence, **result)
        print(f"PASS {suite} {result['totals']} -> {report} (run {run.name})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--f11", type=Path)
    parser.add_argument("--f11res", type=Path)
    args = parser.parse_args()
    if any((args.ckpt, args.f11, args.f11res)) and not all(
        (args.ckpt, args.f11, args.f11res)
    ):
        parser.error("production requires --ckpt, --f11 and --f11res")
    run_with_reports(args, ["production"] if args.ckpt else ["small", "qwen-shapes"])


if __name__ == "__main__":
    main()
