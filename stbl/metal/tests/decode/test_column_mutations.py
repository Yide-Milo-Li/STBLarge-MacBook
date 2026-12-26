"""Run a built test_dense with one changed shader at a time, leaving the single kernels intact."""

import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]
COMPUTE = ROOT / "stbl/metal/compute"
MODEL = ROOT / "stbl/models/qwen4_moe/metal"
GEMV = COMPUTE / "kernels_columns.metal"
RESIDUAL = MODEL / "kernels_qwen4_columns.metal"

# A compile error, timeout or unrelated failure does not count as a detected mutation.
CASES = (
    ("projection input", GEMV, "x[c * p.k + i]", "x[i]", "synthetic differs at width 2 column 1"),
    ("projection order", GEMV, "for (ushort mask = 16; mask; mask >>= 1)", "for (ushort mask = 1; mask <= 16; mask <<= 1)",
     "synthetic differs at width 1 column 0"),
    ("norm order", RESIDUAL, "p.order == 0u", "p.order != 0u", "norm trace"),
    ("norm weight", RESIDUAL, "normalized(x[base + c], r, w[weight + c])", "normalized(x[base + c], r, w[c])", " norm word"),
    ("gate input", RESIDUAL, "gate[pos * all + j]", "gate[j]", " sigmoid word"),
    ("sigmoid trace", RESIDUAL, "sig[trace + j] = s;", "sig[trace + j] = rounded(s);", " sigmoid word"),
    ("mix rounding", RESIDUAL, "rounded(s) * unpack(n[", "s * unpack(n[", " mix word"),
    ("inject position", RESIDUAL, "unpack(inject[j])", "unpack(inject[c])", " sigmoid word"),
    ("write-back input", RESIDUAL, "o[j], unpack(inj[group])", "o[i % hidden], unpack(inj[group])", " write-back word"),
    ("fused scale", RESIDUAL, "scale = unpack(inj[group])", "scale = unpack(inj[group % kStreams])", " fused write-back word"),
    ("fused weight", RESIDUAL, "normalized(word, r, w[weight + c])", "normalized(word, r, w[c])", " fused norm word"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", nargs="+", help="test_dense executable or a mock runner with the same arguments")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for label, shader, old, new, expected in CASES:
            source = shader.read_text()
            if source.count(old) != 1:
                raise RuntimeError(f"{label} needs exactly one mutation site")
            changed = Path(tmp) / shader.name
            changed.write_text(source.replace(old, new))
            cmd = [
                *args.runner, COMPUTE / "kernels.metal", COMPUTE / "kernels_dense.metal", MODEL / "kernels_qwen4.metal",
                "--columns", "2", "--column-library", changed if shader == GEMV else GEMV,
                "--qwen4-columns", changed if shader == RESIDUAL else RESIDUAL,
            ]
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
            failure = next((line for line in result.stderr.splitlines() if line.startswith("FAILED ")), "")
            if result.returncode != 1 or expected not in failure:
                raise RuntimeError(f"{label} expected {expected!r}, exit {result.returncode}: {result.stderr[-800:]}")
            print(f"caught {label}: {failure}", flush=True)


if __name__ == "__main__":
    main()
