"""Regression checks for the disk-to-Metal test and its saved evidence."""

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

import fixture
import test_metal


def check_comparisons(args, root, case):
    ckpt = root / "model"
    fixture.build_fixture(ckpt, "qwen-shapes")
    for proc in fixture.run_converters(args.build_dir, ckpt):
        proc.check_returncode()
    f11, res = root / "model.f11", root / "model.f11res"
    cmd = [args.build_dir / "test_metal", "qwen-shapes", ckpt, f11, res, args.kernels]
    output = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    device, slack, header, *rows = output.splitlines()

    def replay(records):
        text = "\n".join([device, slack, header, *records])
        return test_metal.check_coverage(text, "qwen-shapes", ckpt, f11, res)

    case.assertEqual(replay(rows)["unique_matrices"], 12)
    for prefix in ("metal main K 0 ", "cpu_stage resident K "):
        first, second = [i for i, row in enumerate(rows) if row.startswith(prefix)]
        duplicate = rows.copy()
        duplicate[second] = rows[first]
        with case.assertRaisesRegex(AssertionError, "duplicate"):
            replay(duplicate)
    with case.assertRaisesRegex(AssertionError, "missing matrices: 1"):
        replay(rows[:-1])
    # Preserve aggregate counts while assigning each shape the other label.
    swapped = [row.split() for row in rows]
    projection = header.split().index("projection")
    swapped[0][projection], swapped[1][projection] = (
        swapped[1][projection],
        swapped[0][projection],
    )
    with case.assertRaisesRegex(AssertionError, "projection"):
        replay([" ".join(row) for row in swapped])
    for field in ("layer", "source_offset", "source_bytes", "packed_offset", "base"):
        altered = rows[0].split()
        index = header.split().index(field)
        altered[index] = str(int(altered[index]) + 1)
        with case.assertRaisesRegex(AssertionError, field):
            replay([" ".join(altered), *rows[1:]])

    # Read the actual RecK counts, including the implicit eighth thread.
    with (f11 / "L00.f11").open("rb") as layer:
        layer.seek(1024 * 4 * 704)
        records = layer.read(1024 * 16)
    case.assertEqual(len(records), 1024 * 16)
    concentrated = 0
    for *counts, total in struct.iter_unpack("<5x7BH2x", records):
        counts.append(total - sum(counts))
        if max(counts) == 24:
            case.assertEqual(sorted(counts), [0] * 7 + [24])
            concentrated += 1
        else:
            case.assertEqual(counts, [3] * 8)
    case.assertEqual(concentrated, 256)


def check_swapped_shapes(args, root, case):
    # Both projections live in the same shard. Swapping the names preserves
    # the index, header length and combined slot size.
    ckpt = root / "swapped"
    fixture.build_fixture(ckpt, "qwen-shapes")
    for shard in fixture.SHARDS:
        with (ckpt / shard).open("r+b") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = stream.read(length)
            gate, down = b"experts.gate_up_proj", b"experts.down_proj"
            swapped = (
                header.replace(gate, b"TEMP").replace(down, gate).replace(b"TEMP", down)
            )
            case.assertEqual(len(swapped), length)
            stream.seek(8)
            stream.write(swapped)
    for proc in fixture.run_converters(args.build_dir, ckpt):
        proc.check_returncode()
    f11, res = root / "swapped.f11", root / "swapped.f11res"
    with case.assertRaisesRegex(AssertionError, "unexpected source shape"):
        test_metal.expected_slices("qwen-shapes", ckpt, f11)
    result = subprocess.run(
        [args.build_dir / "test_metal", "qwen-shapes", ckpt, f11, res, args.kernels],
        check=False,
        capture_output=True,
        text=True,
    )
    case.assertEqual(result.returncode, 1)
    case.assertIn("shape does not match expected production shape", result.stderr)


def check_failed_rerun(args, root, case):
    build = root / "reports"
    build.mkdir()
    for binary in ("test_metal", "f12conv", "f12resconv"):
        (build / binary).symlink_to((args.build_dir / binary).resolve())
    latest = build / "weights-7-small.json"
    legacy = b'{"passed":true}\n'
    latest.write_bytes(legacy)
    cmd = [sys.executable, "-B", test_metal.__file__, "--build-dir", build, "--kernels"]
    subprocess.run([*cmd, args.kernels], capture_output=True, check=True)
    success = json.loads(latest.read_bytes())
    case.assertTrue(success["passed"])
    history = build / "weights-7-runs"
    case.assertEqual((history / "legacy" / latest.name).read_bytes(), legacy)
    failed = subprocess.run(
        [*cmd, root / "missing.metal"], check=False, capture_output=True
    )
    case.assertNotEqual(failed.returncode, 0)
    failure = json.loads(latest.read_bytes())
    case.assertFalse(failure["passed"])
    case.assertEqual(failure["status"], "failed")
    case.assertIn("FileNotFoundError", failure["error"])
    case.assertNotEqual(success["run_id"], failure["run_id"])
    for record in (success, failure):
        archived = history / record["run_id"] / latest.name
        case.assertEqual(json.loads(archived.read_bytes()), record)
    skipped = json.loads((build / "weights-7-qwen-shapes.json").read_bytes())
    case.assertEqual(skipped["status"], "skipped")
    case.assertFalse(skipped["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="metal-checks-") as tmp:
        for check in (check_comparisons, check_swapped_shapes, check_failed_rerun):
            check(args, Path(tmp), TestCase())
            print(f"{check.__name__}: PASS")
