"""Compile changed copies in isolation. Only the expected runtime rejection counts.

A read outside a declared range changes no output, so its case runs under AddressSanitizer.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]
STBL = ROOT / "stbl"
TEST = ROOT / "tests/metal/decode"
SIM = TEST / "wide_f11_sim"
MODEL = Path("models/qwen4_moe/metal")
SHADER = MODEL / "wide_f11/kernels_qwen4_wide_f11.metal"
PLAN = MODEL / "wide_f11/wide_f11_projection.cpp"
REPLAY = MODEL / "wide_f11/wide_f11_replay.h"
TRACE = MODEL / "prefill_trace.h"
FLAGS = ["-std=c++17", "-O2", "-pthread", "-ffp-contract=off", "-Wno-attributes", "-Wno-unknown-pragmas",
         "-DSTBL_WIDE_F11_EXPERIMENT", "-DSTBL_WIDE_F11_SIM"]
COMMON = [TEST / "test_wide_f11.cpp", STBL / MODEL / "model_shape.cpp", STBL / "metal/compute/validate.cpp",
          STBL / "metal/compute/reference.cpp", STBL / "metal/weights/catalog.cpp", STBL / "metal/weights/store.cpp",
          STBL / "safetensors.cpp"]

CASES = (
    ("stale attempt", TRACE, "pending_jobs = pending_runs = 0;", "", "invalid routed trace batch"),
    ("invalid rank", TRACE, "jobs[j].pair.rank >= top_k", "false", "invalid job count or rank was accepted"),
    ("post-split counts", TRACE, "if (!j || jobs[j].slot", "if (!(j % 8) || jobs[j].slot", "retry or flush miscount"),
    ("wrong submission total", TRACE, "run_batches != routed_batches", "false", "wrong batch total was accepted"),
    ("replay scalar tail", REPLAY, "plans[n - used]", "plans[n == 33 ? 0 : n - used]", "priced scalar tail"),
    ("replay tie", REPLAY, "cost >= best.cost", "cost > best.cost", "sparse group or tie changed"),
    ("missing cost", REPLAY, "std::all_of", "std::any_of", "unqualified fallback"),
    ("exception cursor", SHADER, "cursor += used;", "cursor += (used & 3u);", "F11 unpack bits"),
    ("exception payload", SHADER, "byte & 127u", "byte & 126u", "F11 unpack bits"),
    ("decode twice", SHADER, "if (sg == 0u)", "if (sg <= 1u)", "wrong weight decode count"),
    ("missing barrier", SHADER, "threadgroup_barrier(mem_flags::mem_threadgroup);", "", "wrong barrier"),
    ("shuffle order", SHADER, "simd_shuffle_xor(v, 4)", "simd_shuffle_xor(v, 2)", "wrong SIMD reduction"),
    ("chain order", SHADER, "(v[0] + v[2]) + (v[1] + v[3])", "(v[0] + v[1]) + (v[2] + v[3])", "FP32 mismatch"),
    ("unfused chain", SHADER, "acc[t] = fma(widen4(x[block * 8u + j]), weight, acc[t]);",
     """{
                float4 v = widen4(x[block * 8u + j]);
                for (uint m = 0; m < 4; ++m) v[m] = v[m] * weight.v[m] + acc[t][m];
                acc[t] = v;
                ++products;
            }""", "BF16 mismatch"),
    ("chains start at -0", SHADER, "float4 acc[8] = {};",
     "float4 acc[8];\n    for (uint t = 0; t < 8; ++t) for (uint m = 0; m < 4; ++m) acc[t][m] = -0.0f;", "BF16 mismatch"),
    ("BF16 rounding", SHADER, "0x7fffu +", "0u +", "BF16 rounding boundary"),
    ("tail read", SHADER, "if (col >= p.count) continue;\n            device", "if (col > p.count) continue;\n            device",
     "wrong barrier, tail or FMA count"),
    ("tail store", SHADER, "if (col >= p.count) continue;\n        float4", "if (col > p.count) continue;\n        float4",
     "wrong barrier, tail or FMA count"),
    ("input past its range", SHADER, "float4 acc[8] = {};",
     "float4 acc[8] = {};\n    if (((device const ushort *)(inputs + p.offsets[first].input))[p.k] == 1) acc[0][0] = 1;",
     "AddressSanitizer: use-after-poison"),
    ("wrong entry width", SHADER, "*selected = groups * 8u", "*selected = groups * 4u", "wrong kernel selection"),
    ("input permutation", PLAN, "{c.input.offset_bytes,", "{v.input.offset_bytes,", "BF16 mismatch"),
    ("rank destination", PLAN, "c.output_f32.offset_bytes};", "v.output_f32.offset_bytes};", "FP32 mismatch"),
    *((f"{name} identity", PLAN, check, "", "expected refusal in jobs") for name, check in (
        ("slot", "c.physical_slot != v.physical_slot || "),
        ("expert", "c.expert_id != v.expert_id || "),
        ("rows", "c.rows != v.rows || "),
        ("output", " || c.output_flags != v.output_flags"),
        ("weight offset", "c.weights.offset_bytes != v.weights.offset_bytes || "),
        ("exception mode", "c.exception_mode != v.exception_mode || "),
        ("exception base", " || c.exception_base != v.exception_base"),
        ("exception length", "c.exception_length != v.exception_length || "),
        ("exception offset", " || c.exceptions.offset_bytes != v.exceptions.offset_bytes"),
        ("exception slice", " ||\n            c.exceptions.length_bytes != v.exceptions.length_bytes"))),
    *((f"{name} shape", PLAN, check, "", "expected refusal in shape") for name, check in (
        ("layout", "v.layout != WeightLayout::kF11K || "), ("expert", "v.expert_id >= shape.num_experts ||"),
        ("rows", "v.rows == 2 * shape.inter && "))),
    ("threadgroup memory", PLAN, "caps.max_threadgroup_memory_bytes < 16384", "false", "expected refusal in device"),
    ("thread limit", PLAN, "< tile * 4", "< tile * 2", "expected refusal in device"),
    ("control groups", PLAN, "std::min<uint32_t>(8, count - start)", "std::min<uint32_t>(4, count - start)", "BF16 mismatch"),
    ("control remainder", PLAN, "F11DecodeKind::kDec4Bytes : F11DecodeKind::kDec4Words", "F11DecodeKind::kDec4Words : F11DecodeKind::kDec4Bytes",
     "wrong control decoder"),
    ("unguarded input", PLAN, "plan.uses[plan.used++] = {c.input, false};",
     "if (i) plan.uses[plan.used++] = {c.input, false};", "missing in-flight reservation"),
    ("BF16 write as a read", PLAN, "{c.output_bf16, true}", "{c.output_bf16, false}", "output not reserved as a write"),
    ("FP32 write as a read", PLAN, "{c.output_f32, true}", "{c.output_f32, false}", "output not reserved as a write"),
    ("fast math", PLAN, " || d.compiler_settings().fast_math_enabled", "", "expected refusal in device"),
    ("selection alias", PLAN, "if (slices_overlap(selected.slice,", "if (false && slices_overlap(selected.slice,",
     "invalid marker accepted"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
        tmp = Path(tmp)

        def build(output, *inputs, overlay=tmp):
            includes = [f"-I{p}" for p in (overlay, STBL, TEST.parent / "compute", SIM)]
            subprocess.run([args.cxx, *FLAGS, *includes, *inputs, "-o", output], check=True)
            return output

        objects = list(pool.map(lambda p: build(tmp / (p.stem + ".o"), "-c", p), COMMON))
        dispatcher = build(tmp / "dispatcher.o", "-c", SIM / "dispatcher.cpp")
        planner = build(tmp / "planner.o", "-c", STBL / PLAN)

        def check(item):
            index, (label, file, old, new, expected) = item
            root = tmp / str(index)
            (root / SHADER.parent).mkdir(parents=True)
            original = (STBL / file).read_text()
            if original.count(old) != 1:
                raise RuntimeError(f"{label} needs one mutation site")
            (root / file).write_text(original.replace(old, new))
            if file in (TRACE, REPLAY):
                runner = build(root / "run", "-DSTBL_METAL_PREFILL_TRACE", TEST / "test_wide_f11_trace.cpp", overlay=root)
                result = subprocess.run([runner, root / "trace"], capture_output=True, text=True, timeout=30)
                if result.returncode != 1 or expected not in result.stderr:
                    raise RuntimeError(f"{label} expected {expected!r}, exit {result.returncode}: {result.stderr[-500:]}")
                return f"caught {label}"
            sources = [SIM / "dispatcher.cpp", planner] if file == SHADER else [dispatcher, root / PLAN]
            sanitize = ["-fsanitize=address"] if expected.startswith("AddressSanitizer") else []
            failure = expected if sanitize else f"FAIL wide F11: {expected}"
            runner = build(root / "run", *sanitize, *sources, *objects, overlay=root)
            result = subprocess.run([runner, "base", "grouped", "wide"], capture_output=True, text=True, timeout=180)
            if result.returncode != 1 or failure not in result.stderr:
                raise RuntimeError(f"{label} expected {expected!r}, exit {result.returncode}: {result.stderr[-500:]}")
            return f"caught {label}"

        for message in pool.map(check, enumerate(CASES)):
            print(message, flush=True)


if __name__ == "__main__":
    main()
