#!/usr/bin/env python3
"""A stand-in for phase0_bench in the host test of the session tooling. It measures nothing.

It takes the benchmark's arguments and writes a result in the benchmark's layout, built from the
archived first baseline (docs/metal/phase0-m5pro-results.json) with every number moved by up to
1%, the same way for the same file name. test_phase0_session.py runs sessions against it, so the
runner, the manifest and the summary are tested on a host without Metal.

Environment variables make a run go wrong. Each holds a piece of a result file's name, such as
`gemv-run2`, and applies to the run that writes that file:

    FAKE_PHASE0_FAIL          the correctness gate fails: a result with status "failed", exit 1
    FAKE_PHASE0_CRASH         exit 3 without a result
    FAKE_PHASE0_BAD_EXIT      a complete result, then exit 4
    FAKE_PHASE0_HOT           the result reports a thermal state of "serious" at its end
    FAKE_PHASE0_OTHER_DEVICE  the result names another device
    FAKE_PHASE0_SLEEP         sleep for a minute first, for the test of an interrupted session
"""

import copy
import json
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "..", "..", "..", "docs", "metal", "phase0-m5pro-results.json")
SUITES = ("memory", "gemv", "ssd", "contention", "overhead", "model")
VALUE_OPTIONS = ("--json", "--only", "--gemv-order", "--gemv-warmup-ms", "--math-mode", "--io-file-gb", "--io-dir",
                 "--probe-shapes")


def applies(variable, name):
    piece = os.environ.get(variable, "")
    return bool(piece) and piece in name


def scaled(node, factor):
    """Every measured number times `factor`; counts and sizes (integers) stay."""
    if isinstance(node, dict):
        return {key: scaled(value, factor) for key, value in node.items()}
    if isinstance(node, list):
        return [scaled(value, factor) for value in node]
    if isinstance(node, float):
        return round(node * factor, 4)
    return node


def probe_cells(factor):
    cells = []
    for shape in ("lm_head", "gate_up"):
        points = [("warmup", "%gms" % ms, 128, 1.5, ms) for ms in (0, 10, 50, 250)]
        points += [("threadgroup", str(threads), threads, 1.5, 250) for threads in (32, 64, 128, 256)]
        points += [("density", "%gpct" % pct, 128, pct, 250) for pct in (1.5, 10)]
        for axis, point, threads, exc_pct, warmup in points:
            bf16 = 100.0 * factor
            f11 = (110.0 + 4.0 * exc_pct) * factor
            cell = {
                "id": "%s/%s/%s" % (axis, shape, point),
                "axis": axis,
                "shape": shape,
                "kernels": "probe" if axis == "threadgroup" else "phase0",
                "threads_per_threadgroup": threads,
                "f11_exc_pct": exc_pct,
                "direct_group_pct": 0.0,
                "warmup_ms_requested": float(warmup),
                "timed": True,
                "warmup_gpu_ms": float(warmup),
                "bf16_p50_us": round(bf16, 2),
                "f11_p50_us": round(f11, 2),
                "speedup_vs_bf16": round(bf16 / f11, 3),
                "bf16_run_us": [round(bf16, 2)] * 9,
                "f11_run_us": [round(f11, 2)] * 9,
            }
            if axis == "threadgroup":
                cell["outputs_match"] = True
            cells.append(cell)
    return cells


def main(argv):
    options = {}
    i = 0
    while i < len(argv):
        if argv[i] in VALUE_OPTIONS and i + 1 < len(argv):
            options[argv[i]] = argv[i + 1]
            i += 2
        else:
            print("Unknown argument: %s" % argv[i], file=sys.stderr)
            return 2
    path = options.get("--json")
    if not path:
        print("the stand-in needs --json PATH", file=sys.stderr)
        return 2
    name = os.path.basename(path)
    # The benchmark's line about its scratch directory, which holds the path of --io-dir.
    print("Scratch     : %s (removed when the run ends)" % os.path.join(options.get("--io-dir", "/tmp"), "stbl-phase0-stand-in"))
    if os.path.exists(path):
        print("FATAL: result file: %s exists and is not overwritten." % path, file=sys.stderr)
        return 1
    if applies("FAKE_PHASE0_SLEEP", name):
        print("sleeping", flush=True)
        time.sleep(60)
    if applies("FAKE_PHASE0_CRASH", name):
        print("FATAL: the stand-in was told to crash", file=sys.stderr)
        return 3

    with open(TEMPLATE, encoding="utf-8") as handle:
        template = json.load(handle)
    factor = 1.0 + (zlib.crc32(name.encode()) % 21 - 10) / 1000.0
    only = options.get("--only", "")
    wanted = only.split(",") if only else list(SUITES)
    failed = applies("FAKE_PHASE0_FAIL", name)

    result = {
        "io_file_gb": int(options.get("--io-file-gb", "8")),
        "status": "failed" if failed else "ok",
    }
    if failed:
        result["failure"] = "the F11 correctness gate failed; see gemv.correctness"
    result["run"] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": only or "all",
        "injected_fault": "none",
        "thermal_state_start": "nominal",
        "thermal_state_end": "serious" if applies("FAKE_PHASE0_HOT", name) else "nominal",
        "low_power_mode": False,
    }
    math_mode = options.get("--math-mode", "default")
    result["build"] = {
        "host_compiler": "stand-in",
        "math_mode_requested": math_mode,
        "math_mode": "MTLMathModeSafe" if math_mode == "safe" else "MTLMathModeFast",
        "math_floating_point_functions": "MTLMathFloatingPointFunctionsPrecise" if math_mode == "safe"
                                         else "MTLMathFloatingPointFunctionsFast",
        "kernel_file": "phase0_kernels.metal",
        "kernel_sha256": "0" * 64,
        "qualifies_dispatcher_kernels": False,
    }
    result["device"] = copy.deepcopy(template["device"])
    if applies("FAKE_PHASE0_OTHER_DEVICE", name):
        result["device"]["gpu_name"] = "Stand-in GPU"

    for suite in SUITES:
        if suite not in wanted:
            continue
        if failed and suite != "gemv":
            continue
        result[suite] = scaled(template[suite], factor)
    if "gemv" in result:
        gemv = result["gemv"]
        if failed:
            result["gemv"] = {"correctness_gate": "FAIL"}
        else:
            warmup = options.get("--gemv-warmup-ms")
            gemv["order"] = options.get("--gemv-order", "bf16-first")
            gemv["warmup_ms_requested"] = float(warmup) if warmup is not None else None
            for bench in gemv["benchmarks"]:
                bench["bf16_run_us"] = [bench["bf16_p50_us"]] * 5
                bench["f11_run_us"] = [bench["f11_p50_us"]] * 5
                bench["bf16_warmup_gpu_ms"] = float(warmup) if warmup is not None else 34.0
    if "ssd" in result:
        result["ssd"]["scratch_data"] = "fresh"
        result["ssd"]["pread_file"] = "scratch"
    if "gemv_probe" in wanted and not failed:
        result["gemv_probe"] = {
            "status": "ok",
            "kernel_file": "phase0_probe_kernels.metal",
            "kernel_sha256": "1" * 64,
            "shapes": options.get("--probe-shapes", "all"),
            "cells": probe_cells(factor),
        }

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print("Saved structured JSON results to %s" % path)
    if applies("FAKE_PHASE0_BAD_EXIT", name):
        return 4
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
