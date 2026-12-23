"""Run a clean routing check, then require a specific mismatch for each shader edit.

Pass the Metal test executable or a runner that rebuilds from the supplied
shader. It receives the base and routing shader paths as its last arguments.
"""

from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "stbl/metal/compute/kernels.metal"
ROUTING = ROOT / "stbl/models/qwen4_moe/metal/kernels_qwen4_routing.metal"

CASES = (
    ("exp-ulp", "scores[e] = route_exp(table, largest - x);",
     "scores[e] = as_type<float>(as_type<uint>(route_exp(table, largest - x)) - (e & 1u));", "fp32_bits"),
    ("truncate-division", "q += uint(a > b || (a == b && (q & 1u)));", "", "fp32_bits"),
    ("span-limit", "kMinExpArg = -80.0f;", "kMinExpArg = -80.5f;", "count_or_status"),
    ("span-scan", "if (x < smallest) smallest = x;", "smallest = x;", "count_or_status"),
    ("tie-membership", "value == best && other < id", "value == best && other > id", "union"),
    ("torch-order", "scores[a] > scores[b]", "scores[a] >= scores[b]", "union"),
    ("rank-tree", "selected += simd_shuffle_xor(selected, h)",
     "selected += simd_shuffle_xor(selected, padded / (2u * h))", "fp32_bits"),
    ("one-bit", "routes[2u * i + 1u] = rows[2u * i + 1u];",
     "routes[2u * i + 1u] = rows[2u * i + 1u] ^ 1u;", "fp32_bits"),
    ("slot", "routes[2u * i] = slot;", "routes[2u * i] = 0;", "rank_slot"),
    ("forget-earlier-row", "uint slot = 0;", "uint slot = count > p.k ? count - p.k : 0u;", "count_or_status"),
    ("bad-column", "| (i / p.k);", ";", "count_or_status"),
)


def check(runner, shader, name, field=None):
    result = subprocess.run([*runner, BASE, shader], capture_output=True, text=True, timeout=180)
    summary = next((line for line in result.stdout.splitlines() if " mismatches " in line), "")
    expected = 1 if field else 0
    if (result.returncode != expected or not summary or
            (field and not re.search(rf"\b{field}=[1-9]\d*\b", summary))):
        raise RuntimeError(f"{name} expected exit {expected}, field {field}, got {result.returncode}\n"
                           + (result.stdout + result.stderr)[-1600:])
    print(f"{name} {summary}", flush=True)


def main(runner):
    if not runner:
        raise SystemExit("usage: test_qwen4_gpu_routing_mutations.py RUNNER [ARGS...]")
    check(runner, ROUTING, "baseline")
    source = ROUTING.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as folder:
        for name, old, new, field in CASES:
            if source.count(old) != 1:
                raise RuntimeError(f"{name} needs one mutation site")
            shader = Path(folder) / f"{name}.metal"
            shader.write_text(source.replace(old, new), encoding="utf-8")
            check(runner, shader, name, field)


if __name__ == "__main__":
    main(sys.argv[1:])
