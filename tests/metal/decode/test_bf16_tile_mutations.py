"""Run a built test_bf16_tiles with one changed kernel source at a time and expect it to fail."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
COMPUTE = ROOT / "stbl/metal/compute"
TILES = COMPUTE / "kernels_bf16_tiles.metal"
KERNELS = (COMPUTE / "kernels.metal", COMPUTE / "kernels_dense.metal",
           ROOT / "stbl/models/qwen4_moe/metal/kernels_qwen4.metal", COMPUTE / "kernels_columns.metal")

# Name, source text, its replacement and a part of the failure it must cause. A compile error,
# a timeout or another failure does not count.
CASES = (
    ("tile reduction order", "fold<2>(sums, lane);\n    fold<1>(sums, lane);",
     "fold<1>(sums, lane);\n    fold<2>(sums, lane);", "tile8 cancelling"),
    ("tile chain order", "const uint at = t * 32u", "const uint at = (tiles - 1u - t) * 32u", "tile8 cancelling"),
    ("tile input column", "x[column * pitch + at + b * 8u]", "x[at + b * 8u]", "differs in column 1"),
    ("tile rows past the end", "if (first + i < p.rows) y[", "y[", "tile8 "),
    ("lanes reduction order", "v += simd_shuffle_xor(v, 4);\n        v += simd_shuffle_xor(v, 2);",
     "v += simd_shuffle_xor(v, 2);\n        v += simd_shuffle_xor(v, 4);", "lanes cancelling"),
    ("lanes input column", "x[c * pitch + i]", "x[i]", "differs in column 1"),
    ("lanes rows past the end", "if (j == 0u && out < p.rows)", "if (j == 0u)", "lanes "),
    ("rounding of ties", "+ ((u >> 16) & 1u)", "+ 1u", "lanes ties"),
)
# A missing barrier is a race. The CPU simulator always shows it, a device may not.
RACES = (
    ("tile without its first barrier", "        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        #pragma unroll",
     "        }\n        #pragma unroll", "tile8 "),
    ("tile without its second barrier", "        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n",
     "        }\n    }\n", "tile8 "),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", nargs="+", help="test_bf16_tiles or a simulator that takes the same arguments")
    parser.add_argument("--races", action="store_true", help="add the changes that only cause a data race")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    source = TILES.read_text(encoding="utf-8")

    def run(case):
        label, old, new, expected = case
        if source.count(old) != 1:
            raise RuntimeError(f"{label} needs exactly one mutation site")
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / TILES.name
            changed.write_text(source.replace(old, new), encoding="utf-8")
            result = subprocess.run([*args.runner, *KERNELS, changed], text=True, capture_output=True, timeout=300)
        failure = next((line for line in result.stderr.splitlines() if line.startswith("FAILED ")), "")
        if result.returncode != 1 or expected not in failure:
            raise RuntimeError(f"{label} expected {expected!r}, exit {result.returncode}: {result.stderr[-800:]}")
        return f"caught {label}: {failure}"

    with ThreadPoolExecutor(args.jobs) as pool:
        for line in pool.map(run, CASES + (RACES if args.races else ())):
            print(line, flush=True)


if __name__ == "__main__":
    main()
