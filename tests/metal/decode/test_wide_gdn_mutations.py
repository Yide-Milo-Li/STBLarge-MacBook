"""Build the wide GDN host test with one changed source at a time. Every change must be caught.

The sanitizers stay on: a read outside a declared range changes no output word.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
TEST = ROOT / "tests/metal/decode"
MODEL = Path("models/qwen4_moe/metal")
SHADER = MODEL / "kernels_qwen4_wide_gdn.metal"
ENCODER = MODEL / "wide_gdn_projection.cpp"
SHARED = [ROOT / "stbl" / p for p in (
    MODEL / "model_shape.cpp", "metal/compute/validate.cpp", "metal/compute/dense.cpp", "metal/compute/reference.cpp",
    "metal/weights/catalog.cpp", "metal/weights/store.cpp", "safetensors.cpp")] + [TEST / "test_wide_gdn.cpp"]
FLAGS = ["-std=c++17", "-O1", "-g", "-pthread", "-ffp-contract=off", "-fsanitize=address,undefined",
         "-fno-sanitize-recover=all", "-DSTBL_WIDE_GDN_SIM", "-Wno-attributes", "-Wno-unknown-pragmas"]

# Label, file, original, replacement, expected failure. A compile error or another failure does not count.
OVERRUN = "AddressSanitizer: heap-buffer-overflow"
REFUSAL = "FAIL wide GDN: !encode_wide_gdn("
CASES = (
    ("input past the active positions", SHADER, "            if (c < p.positions) {\n                const float v",
     "            {\n                const float v", OVERRUN),
    ("input past its declared range", SHADER, "    float a[N] = {}, b[N] = {};",
     "    float a[N] = {}, b[N] = {};\n    if (x[p.positions * p.k] == 1) a[0] = 1;", OVERRUN),
    ("weights past their declared range", SHADER, "    float a[N] = {}, b[N] = {};",
     "    float a[N] = {}, b[N] = {};\n    if (w[p.rows * p.k] == 1) a[0] = 1;", OVERRUN),
    ("first row unfused", SHADER, "a[c] = fma(v, w0, a[c]);", "a[c] = v * w0 + a[c];", "BF16 mismatch at position 0 byte 12"),
    ("second row unfused", SHADER, "b[c] = fma(v, w1, b[c]);", "b[c] = v * w1 + b[c];", "BF16 mismatch at position 0 byte 14"),
    ("chains start at -0", SHADER, "    float a[N] = {}, b[N] = {};",
     "    float a[N], b[N];\n    for (uint c = 0; c < N; ++c) a[c] = b[c] = -0.0f;", "BF16 mismatch at position 1 byte 17"),
    ("any SIMD width", ENCODER, "d.device_caps().thread_execution_width != 32 || ", "", REFUSAL),
    ("fast math", ENCODER, " || d.compiler_settings().fast_math_enabled", "", REFUSAL),
    ("weight alignment", ENCODER, '* v.k * 2, 16, "weights"', '* v.k * 2, 4, "weights"', REFUSAL),
    ("scratch alignment", ENCODER, 'plan.scratch_bytes, 16, "scratch"', 'plan.scratch_bytes, 4, "scratch"', REFUSAL),
    ("input alignment", ENCODER, 'size * v.k * 2, 16, "input"', 'size * v.k * 2, 4, "input"', "batch.dispatches()"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    def compile(output, *inputs, root=None):
        # A mutated tree comes first, so its shader wins over the original.
        roots = [f"-I{p}" for p in (root, ROOT / "stbl", TEST.parent / "compute", TEST / "wide_gdn_sim") if p]
        subprocess.run([args.cxx, *FLAGS, *roots, *inputs, "-o", output], check=True)
        return output

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        tmp = Path(tmp)
        objects = list(pool.map(lambda p: compile(tmp / (p.stem + ".o"), "-c", p), SHARED))

        def check(item):
            index, (label, file, old, new, expected) = item
            root = tmp / str(index)
            (root / MODEL).mkdir(parents=True)
            for path in (SHADER, ENCODER):
                source = (ROOT / "stbl" / path).read_text()
                if path == file:
                    if source.count(old) != 1:
                        raise RuntimeError(f"{label} needs exactly one mutation site")
                    source = source.replace(old, new)
                (root / path).write_text(source)
            runner = compile(root / "test", root / ENCODER, TEST / "wide_gdn_sim/dispatcher.cpp", *objects, root=root)
            cmd = [runner, ROOT / "stbl/metal/compute/kernels.metal", root / SHADER, TEST / "fixture"]
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=600)
            failure = next((line for line in result.stderr.splitlines() if expected in line), "")
            if not result.returncode or not failure:
                raise RuntimeError(f"{label} expected {expected!r}, exit {result.returncode}: {result.stderr[-800:]}")
            return f"caught {label}: {expected}"

        for line in pool.map(check, enumerate(CASES)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
