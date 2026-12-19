#!/usr/bin/env python3
"""Runs the Phase 0 benchmark the ways that used to lose data, and checks that they no longer do.

Needs a Mac with Metal: it starts the real binary. Each case is a short run (one or two suites,
small files); the whole script takes a few minutes and about 30 GiB of free space under --work
for the one case that interrupts the default 8 GiB write.

    python3 tests/metal/bench/run_phase0_runs.py --bench metal/build/phase0_bench \
        --tracked docs/metal/phase0-m5pro-results.json

What it checks:
  - two default runs leave two results, and neither run touches the tracked baseline;
  - --json refuses an existing file, the tracked baseline included, unless --overwrite is given;
  - a finished run, a run that fails, and a run interrupted by SIGINT or SIGTERM (while it writes
    scratch data and while it reads) leave no scratch file, and never remove a file they did not
    create;
  - the result records the correctness cases with their tolerances, the math mode, the kernel
    hash, the passes behind each median, the shuffled pass and the bounded cache budget;
  - a failed correctness gate is written as a failed result, not lost;
  - the GEMV suite records the order of its kernels, its warm-up and the thermal state, and
    --gemv-order and --gemv-warmup-ms change what they say they change;
  - the GEMV probe runs only when it is named, times nothing whose output differs from the
    original kernels', and reports a kernel that differs as a failed result.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

FAILURES = []
CHECKS = 0
THERMAL_STATES = ("nominal", "fair", "serious", "critical")


def check(cond, what):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(what)
        print(f"  FAIL: {what}")
    return bool(cond)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_signals():
    # A shell that started this script in the background leaves SIGINT ignored, and the benchmark
    # keeps an ignored signal ignored. The cases here are about the default disposition.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)


class Bench:
    def __init__(self, binary, work):
        self.binary = os.path.abspath(binary)
        self.work = work
        self.count = 0

    def case_dir(self, name):
        d = os.path.join(self.work, name)
        os.makedirs(os.path.join(d, "io"), exist_ok=True)
        os.makedirs(os.path.join(d, "runs"), exist_ok=True)
        return d

    def args(self, d, extra, out_dir=True):
        a = [self.binary, "--io-dir", os.path.join(d, "io")]
        if out_dir:
            a += ["--out-dir", os.path.join(d, "runs")]
        return a + extra

    def run(self, d, extra, out_dir=True, timeout=600):
        """Runs to the end. Returns (exit code, output)."""
        self.count += 1
        log = os.path.join(d, f"run{self.count}.log")
        with open(log, "w") as out:
            proc = subprocess.run(self.args(d, extra, out_dir), stdout=out, stderr=subprocess.STDOUT, cwd=d,
                                  timeout=timeout, preexec_fn=restore_signals)
        with open(log) as f:
            return proc.returncode, f.read()

    def start(self, d, extra):
        """Starts a run in the background. Returns (process, log path)."""
        self.count += 1
        log = os.path.join(d, f"run{self.count}.log")
        out = open(log, "w")
        proc = subprocess.Popen(self.args(d, extra), stdout=out, stderr=subprocess.STDOUT, cwd=d,
                                preexec_fn=restore_signals)
        out.close()
        return proc, log


def results(d):
    return sorted(glob.glob(os.path.join(d, "runs", "*.json")))


def scratch_left(d):
    return sorted(glob.glob(os.path.join(d, "io", "stbl-phase0-*")))


def refuse_constant(name):
    raise ValueError(f"{name} is not JSON")


def load(path):
    with open(path) as f:
        return json.load(f, parse_constant=refuse_constant)


def plant_bystander(d):
    """Scratch of some other run under the fixed name of earlier versions. No run may remove it."""
    path = os.path.join(d, "io", "stbl_phase0_pread.bin")
    with open(path, "w") as f:
        f.write("another run's scratch\n")
    return path


def bystander_ok(path):
    return os.path.exists(path) and open(path).read() == "another run's scratch\n"


def wait_for(predicate, proc, seconds):
    """Polls until predicate() holds. False when the process ended or the time ran out first."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if predicate():
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.005)
    return False


# ---------------------------------------------------------------------------------------------


def case_two_default_runs(bench, tracked):
    print("two default runs keep both results and the tracked baseline")
    d = bench.case_dir("default-runs")
    before = sha256(tracked)
    for _ in range(2):
        code, out = bench.run(d, ["--only", "model"])
        check(code == 0, f"a default run exits 0 (got {code}): {out[-400:]}")
    found = results(d)
    check(len(found) == 2, f"two runs left two result files, found {found}")
    for path in found:
        r = load(path)
        check(r.get("status") == "ok", f"{path} has status ok")
        slug = "".join(c if c.isalnum() else "-" for c in r["device"]["gpu_name"].lower())
        check(os.path.basename(path).startswith("phase0-" + slug + "-"), f"{path} is named after its device ({slug})")
    check(sha256(tracked) == before, "the tracked baseline is unchanged")

    # Without --out-dir the result still gets a file of its own, under the working directory.
    code, out = bench.run(d, ["--only", "model"], out_dir=False)
    check(code == 0, f"a run without --out-dir exits 0 (got {code})")
    check(len(glob.glob(os.path.join(d, "phase0-runs", "*.json"))) == 1, "it wrote one file under ./phase0-runs")
    check(not scratch_left(d), "a run without a file suite makes no scratch directory")


def case_json_never_overwrites(bench, tracked):
    print("--json refuses an existing file")
    d = bench.case_dir("json")
    before = sha256(tracked)
    code, out = bench.run(d, ["--only", "model", "--json", os.path.abspath(tracked)])
    check(code == 1, f"--json on the tracked baseline exits 1 (got {code})")
    check("is not overwritten" in out, "the refusal says so")
    check(sha256(tracked) == before, "the tracked baseline is unchanged after the refusal")

    mine = os.path.join(d, "mine.json")
    code, out = bench.run(d, ["--only", "model", "--json", mine])
    check(code == 0 and load(mine).get("status") == "ok", "--json to a new path writes the result")
    first = sha256(mine)
    code, out = bench.run(d, ["--only", "model", "--json", mine])
    check(code == 1 and sha256(mine) == first, "a second run to the same path is refused and changes nothing")

    # A failing run with --overwrite must not have emptied the file it would have replaced.
    code, out = bench.run(d, ["--only", "model", "--json", mine, "--overwrite", "--budget-headroom-gib", "100000"])
    check(code == 1 and sha256(mine) == first, "a failed run with --overwrite leaves the old result")
    code, out = bench.run(d, ["--only", "model", "--json", mine, "--overwrite", "--budget-headroom-gib", "1"])
    check(code == 0, f"--overwrite replaces the file (exit {code})")
    check(load(mine)["model"]["budget"]["headroom_bytes"] == 1 << 30, "the replaced file holds the new run")
    check(not glob.glob(os.path.join(d, ".phase0-*.tmp")), "overwrite leaves no staging files")
    code, out = bench.run(d, ["--only", "device", "--kernels", "missing.metal"])
    check(code == 1 and "missing.metal" in out, "an explicit missing kernel never falls back to another file")
    for args in (["--only", "gemvv"], ["--only", "ssd,"], ["--io-file-gb", "1G"],
                 ["--io-file-gb", "0"], ["--io-file-gb", "2147483648"], ["--io-dir", ""]):
        code, _ = bench.run(d, args)
        check(code == 2, f"invalid arguments rejected: {args}")
    check(not results(d), "--json writes nothing under --out-dir")


def check_ssd_result(r, external):
    ssd = r["ssd"]
    check(ssd["pread_file"] == ("external" if external else "scratch"), "ssd.pread_file names the source")
    check(ssd["scratch_data"] == "fresh", "scratch data is fresh by default")
    check((ssd["write_nocache_gbps"] is None) == external, "the write speed is null only when no file was written")
    sh = ssd["pread_shuffled"]
    check(sh["blocks"] == sh["span_bytes"] // sh["block_bytes"] > 0, "all whole blocks including the tail were read")
    check(sh["pass1_gbps"] > 0 and sh["pass2_same_blocks_gbps"] > 0, "both shuffled passes were timed")
    check("external_delta_mib" in sh["pass1_vm"] and "external_delta_mib" in sh["pass2_vm"],
          "each shuffled pass has its cache counters")
    check(sh["random_sweep_overlapping_reads"] == 234 and sh["random_sweep_reads"] == 256,
          "the 1 GiB random sweep counts both reads of each overlap")
    for row in ssd["pread_random_417mib_qd"] + ssd["pread_random_2mib_qd"] + ssd["pread_expert_sizes_qd16"]:
        ok = len(row["passes_gbps"]) == 3 and sorted(row["passes_gbps"])[1] == row["gbps"]
        check(ok, f"a pread row keeps its three passes and reports their median: {row}")
    check(len(ssd["calib_d_passes_gbps"]) == 5, "the calib protocol keeps its five passes")
    mtlio = ssd["mtlio"]
    if r["device"]["mtlio_supported"]:
        ms = mtlio["shuffled"]
        check(ms["blocks"] == ms["span_bytes"] // ms["block_bytes"] == 245, "MTLIO reads all 245 whole blocks")
        check(mtlio["slices_wrapped"] and ms["start_bytes"] == 3 << 30,
              "the short run reports slice reuse and reserves the last GiB for the shuffled pass")
        check("external_delta_mib" in mtlio["ubc_pass1_vm"] and "external_delta_mib" in mtlio["ubc_pass2_vm"],
              "the MTLIO cache check has counters for both passes")
        check(mtlio["shuffled"]["pass1_gbps"] > 0 and mtlio["shuffled"]["pass2_same_blocks_gbps"] > 0,
              "the MTLIO shuffled pass was timed twice")


def case_success_removes_scratch(bench):
    print("a finished run removes its scratch and nothing else")
    d = bench.case_dir("success")
    by = plant_bystander(d)
    code, out = bench.run(d, ["--only", "ssd", "--io-file-gb", "1"])
    check(code == 0, f"the run exits 0 (got {code}): {out[-600:]}")
    check(not scratch_left(d), f"no scratch directory is left: {scratch_left(d)}")
    check(bystander_ok(by), "the other run's scratch file is untouched")
    check("is left alone" in out and by in out, "the run says it found and left the other scratch")
    found = results(d)
    if check(len(found) == 1, "one result"):
        r = load(found[0])
        check(r["status"] == "ok" and r["run"]["suites"] == "ssd", "the result is ok and names its suites")
        check_ssd_result(r, external=False)

    # --keep-file keeps the pread file, and only that.
    d = bench.case_dir("keep")
    code, out = bench.run(d, ["--only", "ssd", "--io-file-gb", "1", "--keep-file", "--scratch-data", "repeat"])
    left = [os.path.relpath(p, os.path.join(d, "io")) for p in glob.glob(os.path.join(d, "io", "stbl-phase0-*", "*"))]
    check(code == 0 and len(left) == 1 and left[0].endswith("pread.bin"), f"--keep-file keeps pread.bin only: {left}")
    if results(d):
        check(load(results(d)[0])["ssd"]["scratch_data"] == "repeat", "--scratch-data repeat is recorded")


def case_io_file(bench):
    print("--io-file reads an existing file and leaves it as it was")
    d = bench.case_dir("io-file")
    data = os.path.join(d, "store.bin")
    with open(data, "wb") as f:
        for _ in range(64):
            f.write(os.urandom(16 << 20))  # 1 GiB
    before = (sha256(data), os.stat(data).st_mtime_ns)
    alias = os.path.join(d, "alias.json")
    os.link(data, alias)
    for path in (data, alias):
        code, out = bench.run(d, ["--only", "device", "--io-file", data, "--json", path, "--overwrite"])
        check(code == 1 and "--io-file" in out and os.path.samefile(data, path), "overwrite refuses the input file")
    code, out = bench.run(d, ["--only", "ssd", "--io-file", data, "--io-file-gb", "1", "--shuffle-gib", "0.5",
                              "--shuffle-seed", "0x1234"])
    check(code == 0, f"the run exits 0 (got {code}): {out[-600:]}")
    check(os.path.exists(data) and (sha256(data), os.stat(data).st_mtime_ns) == before, "the file is unchanged")
    check(not scratch_left(d), "no scratch directory is left")
    found = results(d)
    if check(len(found) == 1, "one result"):
        r = load(found[0])
        check_ssd_result(r, external=True)
        sh = r["ssd"]["pread_shuffled"]
        check(sh["span_bytes"] == 1 << 29 and sh["seed"] == 0x1234, "--shuffle-gib and --shuffle-seed are applied")
    small = os.path.join(d, "small.bin")
    with open(small, "wb") as f:
        f.write(b"x" * 4096)
    code, out = bench.run(d, ["--only", "ssd", "--io-file", small])
    check(code == 1 and "at least 1 GiB" in out, "a file too small to read from is refused")
    check(os.path.getsize(small) == 4096, "and is left as it was")


def case_failure_removes_scratch(bench):
    print("a run that fails removes its scratch and its unwritten result")
    d = bench.case_dir("failure")
    by = plant_bystander(d)
    code, out = bench.run(d, ["--only", "ssd", "--io-file-gb", "1", "--inject-fault", "after-scratch"])
    check(code == 1 and "injected fault" in out, f"the injected fault ends the run with 1 (got {code})")
    check(not scratch_left(d), f"no scratch directory is left: {scratch_left(d)}")
    check(bystander_ok(by), "the other run's scratch file is untouched")
    check(not results(d), f"no empty result is left: {results(d)}")

    code, out = bench.run(d, ["--only", "ssd", "--io-file-gb", "1000000"])
    check(code == 1 and "free" in out, "a scratch size the disk cannot hold is refused before anything is written")
    check(not scratch_left(d) and not results(d), "and leaves nothing")


def interrupt(bench, name, extra, sig, when, wait_s):
    d = bench.case_dir(name)
    by = plant_bystander(d)
    proc, log = bench.start(d, extra)
    io = os.path.join(d, "io")
    reached = wait_for(lambda: when(io, log), proc, wait_s)
    if not check(reached, f"{name}: the run reached the point to interrupt (exit {proc.poll()})"):
        proc.kill()
        proc.wait()
        return
    proc.send_signal(sig)
    try:
        code = proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        code = None
    check(code == -sig, f"{name}: the run died of signal {sig} (got {code})")
    check(not scratch_left(d), f"{name}: no scratch directory is left: {scratch_left(d)}")
    check(bystander_ok(by), f"{name}: the other run's scratch file is untouched")
    check(not results(d), f"{name}: no empty result is left")


def case_signals_remove_scratch(bench):
    print("an interrupted run removes its scratch")

    def file_growing(name, size):
        def when(io, log):
            found = glob.glob(os.path.join(io, "stbl-phase0-*", name))
            return bool(found) and os.path.getsize(found[0]) >= size
        return when

    def log_has(text, settle):
        def when(io, log):
            if text not in open(log).read():
                return False
            time.sleep(settle)
            return True
        return when

    # Ctrl-C while the default 8 GiB pread file is being written.
    interrupt(bench, "sigint-write", ["--only", "ssd", "--io-file-gb", "8"], signal.SIGINT,
              file_growing("pread.bin", 256 << 20), 120)
    # Ctrl-C in the middle of the read passes.
    interrupt(bench, "sigint-read", ["--only", "ssd", "--io-file-gb", "1"], signal.SIGINT,
              log_has("Suite 4", 1.0), 120)
    # SIGTERM while the second scratch file, the MTLIO one, is being written.
    interrupt(bench, "sigterm-mtlio", ["--only", "ssd", "--io-file-gb", "1"], signal.SIGTERM,
              file_growing("mtlio.bin", 64 << 20), 300)
    # SIGHUP (a closed terminal) in the contention suite, which has a scratch file of its own.
    interrupt(bench, "sighup-contention", ["--only", "contention", "--io-file-gb", "1"], signal.SIGHUP,
              log_has("Suite 5", 2.0), 120)


def case_correctness_and_math_mode(bench, kernels):
    print("the result records correctness, tolerances and the math mode")
    d = bench.case_dir("gemv")
    code, out = bench.run(d, ["--only", "gemv"])
    check(code == 0, f"the gemv suite exits 0 (got {code}): {out[-600:]}")
    found = results(d)
    default_mode = None
    if check(len(found) == 1, "one result"):
        r = load(found[0])
        build = r["build"]
        default_mode = build["math_mode"]
        check(build["math_mode_requested"] == "default" and default_mode not in ("", "unknown"),
              f"the compiler's own math mode is recorded: {default_mode}")
        check(build["kernel_sha256"] == sha256(kernels), "the kernel file's SHA-256 is recorded")
        check(build["qualifies_dispatcher_kernels"] is False, "the result says it does not qualify the dispatcher")
        g = r["gemv"]
        check(g["correctness_gate"] == "PASS", "the gate passed")
        tol = g["correctness"]["tolerances"]
        check(tol == {"bit_mismatches": 0, "max_ulp_bf16_vs_f11": 1, "max_rel_vs_fp64": 0.001}, f"the tolerances: {tol}")
        cases = g["correctness"]["cases"]
        check(len(cases) == 4 and all(c["pass"] and c["bit_mismatches"] == 0 for c in cases), "four cases, all passed")
        check(all(c["nonfinite_rows"] == 0 and "max_ulp_bf16_vs_f11" in c and "max_rel_vs_fp64" in c for c in cases[1:]),
              "the GEMV cases record their largest differences")
        for b in g["benchmarks"]:
            check(len(b["f11_run_us"]) == 5, f"{b['label']}: five F11 runs kept")
            mid = sorted(b["f11_run_us"])[2]
            check(abs(mid - b["f11_p50_us"]) <= 0.011, f"{b['label']}: the reported p50 is the median of the kept runs")
            check(b["f11_warmup_dispatches"] >= b["dispatches_per_timed_run"] > 0 and b["f11_warmup_gpu_ms"] > 0,
                  f"{b['label']}: the F11 warm-up is recorded")
            check((b["bf16_warmup_dispatches"] > 0) == bool(b["bf16_run_us"]),
                  f"{b['label']}: a BF16 warm-up is recorded exactly where BF16 was timed")
        check(g["order"] == "bf16-first" and g["warmup_ms_requested"] is None, "the default order and warm-up are recorded")
        check(g["thermal_state_start"] in THERMAL_STATES and g["thermal_state_end"] in THERMAL_STATES,
              f"the suite records the thermal state: {g['thermal_state_start']} to {g['thermal_state_end']}")
        run = r["run"]
        check(run["thermal_state_start"] in THERMAL_STATES and run["thermal_state_end"] in THERMAL_STATES
              and isinstance(run["low_power_mode"], bool), "the run records the thermal state and the power mode")
        check("gemv_probe" not in r, "a run that does not name the probe does not run it")

    # The dispatcher's math mode. Whether the gate holds under it is a result, not a requirement:
    # either way the run must leave a file that says which.
    d = bench.case_dir("gemv-safe")
    code, out = bench.run(d, ["--only", "gemv", "--math-mode", "safe"])
    found = results(d)
    if check(len(found) == 1, f"a safe-math run leaves a result (exit {code})"):
        r = load(found[0])
        check(r["build"]["math_mode"] == "MTLMathModeSafe" and r["build"]["fast_math_enabled"] is False,
              f"safe math is recorded: {r['build']}")
        passed = r["gemv"]["correctness_gate"] == "PASS"
        check((code == 0) == passed and (r["status"] == "ok") == passed, "exit code, status and gate agree")
        print(f"  note: default math mode is {default_mode}; under MTLMathModeSafe the gate "
              f"{'passed' if passed else 'FAILED'}: "
              + ", ".join(f"{c['name']}: ulp {c.get('max_ulp_bf16_vs_f11', '-')}" for c in r["gemv"]["correctness"]["cases"]))

    print("a failed correctness gate is kept as a failed result")
    d = bench.case_dir("gate")
    code, out = bench.run(d, ["--only", "gemv,model", "--inject-fault", "gate"])
    check(code == 1, f"the run exits 1 (got {code})")
    found = results(d)
    if check(len(found) == 1, "the failed run left its result"):
        r = load(found[0])
        check(r["status"] == "failed" and "gate" in r["failure"], "status failed, with the reason")
        check(r["run"]["injected_fault"] == "gate", "the injected fault is recorded")
        check(r["gemv"]["correctness_gate"] == "FAIL", "the gate reads FAIL")
        cases = r["gemv"]["correctness"]["cases"]
        check(len(cases) == 4 and not cases[0]["pass"] and cases[0]["bit_mismatches"] == 1, "the failing case is recorded")
        check(all(c["pass"] for c in cases[1:]), "the other cases still ran")
        check("benchmarks" not in r["gemv"] and "model" not in r, "no timing follows a failed gate")

    # Identical NaNs would pass both a bitwise comparison and a maximum that ignores NaN.
    d = bench.case_dir("gate-nan")
    with open(kernels) as f:
        source = f.read()
    store = "y[ulong(e_local) * ulong(p.y_stride) + r] = out;"
    if not check(source.count(store) == 2, "found both GEMV output stores"):
        return
    modified = os.path.join(d, "nan.metal")
    with open(modified, "w") as f:
        f.write(source.replace(store, store.replace("= out;", "= as_type<float>(0x7fc00000u);")))
    code, out = bench.run(d, ["--only", "gemv", "--math-mode", "safe", "--kernels", modified])
    if check(code == 1 and len(results(d)) == 1, f"matching NaNs fail the gate: {out[-400:]}"):
        r = load(results(d)[0])
        cases = r["gemv"]["correctness"]["cases"]
        check(r["status"] == "failed" and r["build"]["kernel_sha256"] == sha256(modified),
              "the failed result identifies the modified kernel")
        check(len(cases) == 4 and all(not c["pass"] and c["nonfinite_rows"] == c["rows"] for c in cases[1:]),
              "every nonfinite row is counted")


def case_gemv_controls(bench):
    print("--gemv-order and --gemv-warmup-ms change the order and the warm-up")
    d = bench.case_dir("gemv-controls")
    code, out = bench.run(d, ["--only", "gemv", "--gemv-order", "f11-first", "--gemv-warmup-ms", "120"])
    check(code == 0, f"the run exits 0 (got {code}): {out[-600:]}")
    found = results(d)
    if check(len(found) == 1, "one result"):
        g = load(found[0])["gemv"]
        check(g["order"] == "f11-first" and g["warmup_ms_requested"] == 120.0, "the order and the warm-up asked for are recorded")
        for b in g["benchmarks"]:
            check(b["f11_warmup_gpu_ms"] >= 120.0, f"{b['label']}: F11 warmed up for {b['f11_warmup_gpu_ms']} ms")
            check(b["f11_warmup_dispatches"] >= b["dispatches_per_timed_run"],
                  f"{b['label']}: the warm-up's dispatches are counted")
            if b["bf16_run_us"]:
                check(b["bf16_warmup_gpu_ms"] >= 120.0, f"{b['label']}: BF16 warmed up for {b['bf16_warmup_gpu_ms']} ms")
            check(len(b["f11_run_us"]) == 5 and b["speedup_vs_bf16"] > 0, f"{b['label']}: timed as before")
        # The first F11 case of an F11-first run is the first GEMV work of the process.
        lines = [line for line in out.splitlines() if line.startswith(("lm_head", "8x ", "dense"))]
        check(len(lines) == 5, "five cases were printed")

    for extra in (["--gemv-order", "both"], ["--gemv-warmup-ms", "-1"], ["--gemv-warmup-ms", "soon"],
                  ["--gemv-warmup-ms", "1e9"], ["--probe-shapes", "nothing"], ["--probe-shapes", ""]):
        d = bench.case_dir("gemv-bad-" + "".join(c for c in "".join(extra) if c.isalnum()))
        code, out = bench.run(d, ["--only", "gemv"] + extra)
        check(code == 2, f"{' '.join(extra)!r} is refused with status 2 (got {code})")
        check(not results(d) and not scratch_left(d), f"{' '.join(extra)!r} leaves no file")


def case_probe(bench, probe_kernels):
    print("the GEMV probe varies one thing at a time and times only kernels that agree")
    d = bench.case_dir("probe")
    code, out = bench.run(d, ["--only", "gemv_probe", "--probe-shapes", "gate_up"])
    check(code == 0, f"the probe exits 0 (got {code}): {out[-800:]}")
    found = results(d)
    if check(len(found) == 1, "one result"):
        r = load(found[0])
        check(r["status"] == "ok", "status ok")
        check(r["gemv"]["correctness_gate"] == "PASS" and "benchmarks" not in r["gemv"],
              "the correctness gate ran before the probe, the GEMV suite did not")
        p = r["gemv_probe"]
        check(p["status"] == "ok" and p["kernel_sha256"] == sha256(probe_kernels), "the probe's kernel file is recorded by hash")
        check(p["rounds"] == 9 and p["shapes"] == "gate_up", "the rounds and the shapes are recorded")
        skipped = {str(s["threads_per_threadgroup"]) for s in p["skipped_threadgroup_sizes"]}
        cells = {c["id"]: c for c in p["cells"]}
        expected = {f"warmup/gate_up/{w}ms" for w in ("0", "10", "50", "250")}
        expected |= {f"threadgroup/gate_up/{t}" for t in ("32", "64", "128", "256")}
        expected |= {f"density/gate_up/{e}pct" for e in ("0", "0.5", "1.5", "5", "10", "16")}
        check(set(cells) == expected and len(p["cells"]) == len(expected), f"the cells: {sorted(cells)}")
        check("128" not in skipped, "the original threadgroup size can run")
        for cid, c in sorted(cells.items()):
            if c["axis"] == "threadgroup" and str(c["threads_per_threadgroup"]) in skipped:
                check(c["timed"] is False, f"{cid}: a size the device cannot run is not timed")
                continue
            if not check(c["timed"] is True, f"{cid}: timed"):
                continue
            check(len(c["bf16_run_us"]) == 9 and len(c["f11_run_us"]) == 9, f"{cid}: nine runs of each kernel kept")
            check(abs(sorted(c["f11_run_us"])[4] - c["f11_p50_us"]) <= 0.011
                  and abs(sorted(c["bf16_run_us"])[4] - c["bf16_p50_us"]) <= 0.011, f"{cid}: the p50s are the medians")
            check(abs(c["bf16_p50_us"] / c["f11_p50_us"] - c["speedup_vs_bf16"]) <= 0.002, f"{cid}: the ratio is BF16 over F11")
            if c["warmup_ms_requested"] == 0:
                check(c["warmup_buffers"] == 0 and c["warmup_gpu_ms"] == 0, f"{cid}: no warm-up")
            else:
                check(c["warmup_gpu_ms"] >= c["warmup_ms_requested"], f"{cid}: warmed up for {c['warmup_gpu_ms']} ms")
            if c["axis"] == "threadgroup":
                check(c["kernels"] == "probe" and c["outputs_match"] is True
                      and cid.endswith("/" + str(c["threads_per_threadgroup"])),
                      f"{cid}: the probe's kernel of that size, with the original's output")
            else:
                check(c["kernels"] == "phase0" and c["threads_per_threadgroup"] == 128 and "outputs_match" not in c,
                      f"{cid}: the suite's kernels")
        density = [cells[f"density/gate_up/{e}pct"] for e in ("0", "0.5", "1.5", "5", "10", "16")]
        exc = [c["f11_exc_pct"] for c in density]
        check(exc[0] == 0 and exc == sorted(exc) and len(set(exc)) == 6, f"the exception share rises with the density: {exc}")
        check(density[0]["direct_group_pct"] == 0 and density[-1]["direct_group_pct"] > 0,
              "no group reads directly without exceptions, some do at 16%")
        print("  note: gate_up BF16/F11 by warm-up: "
              + ", ".join(f"{w} ms {cells[f'warmup/gate_up/{w}ms']['speedup_vs_bf16']}" for w in ("0", "10", "50", "250")))
        print("  note: gate_up BF16/F11 by threads: "
              + ", ".join(f"{t} {cells[f'threadgroup/gate_up/{t}'].get('speedup_vs_bf16', 'skipped')}" for t in ("32", "64", "128", "256")))
        print("  note: gate_up BF16/F11 by density: "
              + ", ".join(f"{c['f11_exc_pct']}% {c['speedup_vs_bf16']}" for c in density))

    print("a probe kernel whose output differs is a failed result")
    d = bench.case_dir("probe-fault")
    code, out = bench.run(d, ["--only", "gemv_probe", "--probe-shapes", "gate_up", "--inject-fault", "probe"])
    check(code == 1, f"the run exits 1 (got {code})")
    found = results(d)
    if check(len(found) == 1, "the failed run left its result"):
        r = load(found[0])
        check(r["status"] == "failed" and "probe" in r["failure"], "status failed, with the reason")
        p = r["gemv_probe"]
        check(p["status"] == "failed", "the probe reads failed")
        sizes = [c for c in p["cells"] if c["axis"] == "threadgroup" and "outputs_match" in c]
        check(len(sizes) >= 1 and sizes[0]["outputs_match"] is False and sizes[0]["timed"] is False,
              "the kernel that differs is reported and not timed")
        check(all(c["outputs_match"] and c["timed"] for c in sizes[1:]), "the other sizes still ran")
    check(not scratch_left(d), "no scratch is left")


def case_budget(bench):
    print("the cache budget is bounded and fails clearly")
    d = bench.case_dir("budget")
    code, out = bench.run(d, ["--only", "model"])
    r = load(results(d)[0]) if results(d) else None
    if not check(code == 0 and r is not None, f"the model suite runs (exit {code})"):
        return
    m, b = r["model"], r["model"]["budget"]
    dev = r["device"]
    check(b["working_set_bytes"] == dev["recommended_max_working_set_bytes"], "the budget starts from this device's working set")
    check(b["max_buffer_bytes"] == dev["max_buffer_length_bytes"], "and its largest buffer")
    reserve = b["resident_bytes"] + b["kv_state_bytes"] + b["staging_bytes"] + b["headroom_bytes"]
    check(b["memory_bytes"] == b["working_set_bytes"] - reserve, "memory is the working set less the reserves")
    check(b["nominal_slots"] == b["memory_bytes"] // b["slot_bytes"], "nominal slots are what the memory holds")
    check(b["buffer_slots"] == b["max_buffer_bytes"] // b["slot_bytes"], "buffer slots are what one buffer holds")
    usable = min(b["nominal_slots"], b["buffer_slots"], b["total_experts"])
    check(b["usable_slots"] == usable and b["usable_slots"] <= b["total_experts"], "usable slots are the smallest bound")
    check(b["usable_pct"] <= 100.0, "the usable share never exceeds 100%")
    check(m["budget_f11_expert_slots"] == usable and m["budget_f11_cache_pct"] <= 100.0, "the first baseline's keys hold the bounded values")
    check(b["min_slots"] == 16 and b["limit"] in ("experts", "max_buffer_length", "memory"), "minimum and limit are named")
    ram_gib = round(dev["ram_bytes"] / (1 << 30))
    check(f"Grounded {ram_gib} GiB Budget on {dev['gpu_name']}" in out, "the budget's heading is this device's")
    check(f"Calib Comparison ({dev['gpu_name']} vs" in out, "the calib heading is this device's")

    # 8 GiB of headroom lowers the nominal slots by what 8 GiB holds.
    d2 = bench.case_dir("budget-headroom")
    code, out = bench.run(d2, ["--only", "model", "--budget-headroom-gib", "8"])
    if check(code == 0 and results(d2), "a run with headroom"):
        b2 = load(results(d2)[0])["model"]["budget"]
        check(b2["headroom_bytes"] == 8 << 30, "the headroom is recorded")
        check(b2["nominal_slots"] == (b["memory_bytes"] - (8 << 30)) // b["slot_bytes"], "and comes out of the cache")

    # A reserve that leaves less than the cache's minimum is an error, with the numbers.
    d3 = bench.case_dir("budget-minimum")
    code, out = bench.run(d3, ["--only", "model", "--budget-headroom-gib", str(b["memory_bytes"] / (1 << 30))])
    check(code == 1, f"a budget below the minimum exits 1 (got {code})")
    check("slots fit" in out and "at least 16" in out and "--budget-headroom-gib" in out, "the message names the minimum and the options")
    check(not results(d3), "and leaves no result")
    code, out = bench.run(d3, ["--only", "model", "--budget-headroom-gib", "many"])
    check(code == 2, "a size that is not a number is a usage error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="the phase0_bench binary")
    ap.add_argument("--tracked", required=True, help="the archived baseline no run may change")
    ap.add_argument("--kernels", help="phase0_kernels.metal (default: next to the benchmark's source)")
    ap.add_argument("--work", help="parent of the temporary test directory")
    ap.add_argument("--keep", action="store_true", help="keep the work directory")
    ap.add_argument("--only", help="comma-separated case names")
    args = ap.parse_args()

    if sys.platform != "darwin":
        print("run_phase0_runs.py needs a Mac: it runs the Metal benchmark itself")
        return 2
    if not os.access(args.bench, os.X_OK):
        print(f"{args.bench} is not an executable; build it with `make -C metal`")
        return 2
    here = os.path.dirname(os.path.abspath(__file__))
    kernels = args.kernels or os.path.join(here, "..", "..", "..", "metal", "bench", "phase0_kernels.metal")
    probe_kernels = os.path.join(os.path.dirname(os.path.abspath(kernels)), "phase0_probe_kernels.metal")
    tracked = os.path.abspath(args.tracked)
    tracked_before = sha256(tracked)

    cases = [
        ("default", lambda: case_two_default_runs(bench, tracked)),
        ("json", lambda: case_json_never_overwrites(bench, tracked)),
        ("budget", lambda: case_budget(bench)),
        ("gemv", lambda: case_correctness_and_math_mode(bench, kernels)),
        ("gemv-controls", lambda: case_gemv_controls(bench)),
        ("probe", lambda: case_probe(bench, probe_kernels)),
        ("success", lambda: case_success_removes_scratch(bench)),
        ("io-file", lambda: case_io_file(bench)),
        ("failure", lambda: case_failure_removes_scratch(bench)),
        ("signals", lambda: case_signals_remove_scratch(bench)),
    ]
    wanted = set(args.only.split(",")) if args.only is not None else None
    if wanted and wanted.difference(name for name, _ in cases):
        ap.error(f"unknown case in --only {args.only!r}")
    if args.work:
        os.makedirs(args.work, exist_ok=True)
    work = tempfile.mkdtemp(prefix="phase0-runs-test-", dir=args.work)
    bench = Bench(args.bench, os.path.abspath(work))
    for name, fn in cases:
        if wanted is not None and name not in wanted:
            continue
        before = len(FAILURES)
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # a case that cannot even read its result has failed
            check(False, f"{name}: {type(e).__name__}: {e}")
        print(f"{'PASS' if len(FAILURES) == before else 'FAIL'} {name} ({time.time() - t0:.0f} s)")
    check(sha256(tracked) == tracked_before, "the tracked baseline is unchanged after every case")

    print(f"{CHECKS} checks, {len(FAILURES)} failed")
    if FAILURES or args.keep:
        print(f"work directory kept: {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
