"""Measure one fixed-length greedy continuation or record its QSA selections.

Use a separate process for each arm. Trace runs check file traffic against
the selection replay. Their timings include instrumentation and disk writes.
timing_excluded_by lists why a report cannot support a speed claim. An empty
list still needs paired runs of both arms on an otherwise idle machine.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import struct
import subprocess
import sys
from time import perf_counter

from check_forward import bind
from kv_replay import WINDOWS, replay
from test_layer_prefill import prefill_stats, validate_prefill

KV_POLICIES = ("resident", "tiered", "auto")

# Only report numerical controls that can affect this decoder. Other STBL_*
# values can include paths or credentials for unrelated server processes.
SWITCHES = (
    "STBL_CONF_DYN_VER", "STBL_CONF_MARGIN", "STBL_DRAFT_ALT", "STBL_DRAFT_CAL", "STBL_DRAFT_LAZY",
    "STBL_DRAFT_RETRY", "STBL_DSPARK", "STBL_METAL_ANY_SHAPE", "STBL_METAL_BF16_TILES", "STBL_METAL_F11_COLUMNS",
    "STBL_METAL_KV_HOT", "STBL_METAL_KV_TRACE_BEGIN", "STBL_METAL_KV_TRACE_END", "STBL_METAL_LAYER_PREFILL",
    "STBL_METAL_LAYER_PREFILL_BYTES", "STBL_METAL_PREFETCH_FILL", "STBL_METAL_PREFILL_BATCH_SWIGLU",
    "STBL_METAL_PREFILL_PIPELINE", "STBL_METAL_PREFILL_RETAIN", "STBL_METAL_DECODE_SLRU",
    "STBL_METAL_SLOT_EXCEPTIONS", "STBL_METAL_F11_HEAD", "STBL_METAL_PREFETCH_DECODE", "STBL_METAL_KEEP_WARM",
    "STBL_METAL_COMPACT_QSA", "STBL_METAL_DRAFT_Q4", "STBL_METAL_EARLY_EXPERTS",
    "STBL_MTP_DRAFTS", "STBL_QW_CAL_PRIOR", "STBL_QW_DRAFT_ROWS",
    "STBL_QW_MTP_HNORM", "STBL_VCOST_CARRY", "STBL_VPRIOR_AS", "STBL_VPRIOR_HOLD", "STBL_VPRIOR_SCALE",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vm():
    if sys.platform != "darwin":
        return {}
    output = subprocess.check_output(["/usr/bin/vm_stat"], text=True, close_fds=False)
    fields = dict(line.split(":", 1) for line in output.splitlines() if ":" in line)
    return {k: int(fields[k].strip().removesuffix(".")) for k in
            ("Compressions", "Pageouts", "Swapins", "Swapouts", "Pages free")}


def process_usage():
    if sys.platform != "darwin":
        return None
    # Darwin's fixed RUSAGE_INFO_V4 layout (sys/resource.h). Keep the unused
    # fields too: proc_pid_rusage writes the entire structure. The disk counters
    # cover this process, including the expert store and any diagnostic files.
    class Usage(ct.Structure):
        _fields_ = [("uuid", ct.c_ubyte * 16), ("cpu", ct.c_uint64 * 4), ("pageins", ct.c_uint64),
                    ("wired", ct.c_uint64), ("resident", ct.c_uint64), ("footprint", ct.c_uint64),
                    ("lifetime_and_children", ct.c_uint64 * 8), ("disk_read", ct.c_uint64), ("disk_write", ct.c_uint64),
                    ("qos_and_accounting", ct.c_uint64 * 10), ("peak", ct.c_uint64), ("other", ct.c_uint64 * 6)]

    usage = Usage()
    get = ct.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    get.argtypes, get.restype = [ct.c_int, ct.c_int, ct.POINTER(Usage)], ct.c_int
    if get(os.getpid(), 4, ct.byref(usage)):
        raise OSError(ct.get_errno(), "proc_pid_rusage(RUSAGE_INFO_V4)")
    return dict(footprint_bytes=usage.footprint, peak_footprint_bytes=usage.peak, resident_bytes=usage.resident,
                disk_read_bytes=usage.disk_read, disk_write_bytes=usage.disk_write, pageins=usage.pageins)


def kv_words(lib, model):
    if not hasattr(lib, "stbl_metal_kv_stats"):
        return None
    out = (ct.c_uint64 * 8)()
    require(lib.stbl_metal_kv_stats(model, out, len(out)) == 0, "KV statistics unavailable")
    return dict(zip(("hot", "cold_groups", "read_groups", "write_groups", "kv_bytes", "staging_bytes",
                     "read_ns", "write_ns"), out, strict=True))


def experts(lib, model):
    hits, misses, dh, dm = (ct.c_uint64() for _ in range(4))
    lib.stbl_stats(model, ct.byref(hits), ct.byref(misses))
    lib.stbl_draft_stats(model, ct.byref(dh), ct.byref(dm))
    return dict(hits=hits.value, misses=misses.value, mtp_hits=dh.value, mtp_misses=dm.value)


def work_counters(lib, model):
    """Main forward clocks and shared expert traffic. Older libraries can omit either interface."""
    counters = {}
    timing = getattr(lib, "stbl_timing", None)
    if timing is not None:
        timing.argtypes, timing.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
        seconds = (ct.c_double * 9)()
        require(timing(model, seconds, len(seconds)) == len(seconds), "incomplete main forward times")
        counters.update(row_wait_s=seconds[1], select_lookup_s=seconds[3], expert_wait_s=seconds[4],
                        batch_encode_s=seconds[5], head_s=seconds[7])
    io = getattr(lib, "stbl_metal_expert_io", None)
    if io is not None:
        io.argtypes, io.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
        words = (ct.c_uint64 * 6)()
        require(io(model, words, len(words)) == len(words) and not words[3], "missing or failed expert reads")
        counters["expert_read_bytes"] = words[2]
    return counters


def delta(before, after):
    require(before.keys() == after.keys(), "counter set changed between samples")
    return {k: after[k] - v for k, v in before.items()}


def kv_policy(lib, model, a, opened):
    """Check the startup decision before timing any of the prompt."""
    get = getattr(lib, "stbl_metal_kv_policy", None)
    if get is None:
        require(a.kv_policy is None, "this library cannot report a KV policy")
        return None
    fields = ("policy", "effective_hot", "planned_staging_bytes", "resident_pending_bytes",
              "selected_pending_bytes", "resident_slots", "selected_slots", "extra_slots")
    get.argtypes, get.restype = [ct.c_void_p, ct.c_void_p, ct.c_size_t], ct.c_int
    values = (ct.c_uint64 * len(fields))()
    require(get(model, values, len(fields)) >= len(fields), "incomplete KV policy")
    policy = dict(zip(fields, values, strict=True))
    mode = a.kv_policy or ("tiered" if a.hot else "resident")
    hot = policy["effective_hot"]
    require(policy["policy"] == KV_POLICIES.index(mode), "wrong KV policy")
    require(opened and opened["hot"] == hot, "KV statistics disagree with the selected window")
    if mode == "auto":
        require(hot in ((0, 8192, 16384, 24576, 32768) if a.context > 32768 else (0,)), "invalid automatic window")
        if hot and not a.capacity:
            require(policy["extra_slots"] and policy["selected_pending_bytes"] < policy["resident_pending_bytes"],
                    "automatic tiering did not increase expert capacity")
        elif not hot and a.context > 32768:
            require(policy["resident_pending_bytes"] == policy["selected_pending_bytes"]
                    and policy["resident_slots"] == policy["selected_slots"]
                    and (policy["resident_pending_bytes"] or a.capacity), "unverified resident fallback")
        require(not opened["staging_bytes"], "automatic KV staging allocated before use")
    else:
        expected = (a.hot or 32768) if mode == "tiered" else 0
        require(hot == expected, "wrong fixed KV window")
    # A final commit can spill four rows that no subsequent query can read.
    require(bool(policy["planned_staging_bytes"]) == bool(hot and a.context > hot + 4),
            "unexpected KV staging plan")
    selected, resident = policy["selected_slots"], policy["resident_slots"]
    require(selected and policy["extra_slots"] == max(0, selected - resident), "inconsistent extra slot count")
    return policy


def check_staging(plan, stats, positions):
    planned, allocated = plan["planned_staging_bytes"], stats["staging_bytes"]
    require(allocated in (0, planned) and (not stats["read_groups"] or allocated), "unexpected KV staging allocation")
    # A forward crossing the first complete cold group may reserve staging before committing it.
    if plan["policy"] == KV_POLICIES.index("auto") and positions < plan["effective_hot"] + 4:
        require(not allocated, "automatic KV staging allocated before the first spill")


def read_protection(lib, model, policy, field):
    protection = getattr(lib, "stbl_metal_decode_protection_limit", None)
    if protection is not None:
        protection.argtypes, protection.restype = [ct.c_void_p], ct.c_uint32
        policy[field] = protection(model)


def elastic_slots(lib, model):
    """What an elastic expert cache has done so far, or None if the slots are fixed."""
    get = getattr(lib, "stbl_metal_elastic_slots", None)
    if get is None:
        return None
    get.argtypes, get.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
    fields = ("opened", "now", "most", "segments_added", "segments_returned", "experts_dropped", "segments_refused", "settle_ns")
    values = (ct.c_uint64 * len(fields))()
    return dict(zip(fields, values, strict=True)) if get(model, values, len(fields)) else None


def cache_policy(lib, model, slots, limited, kv):
    """Capture the policy after prefill, before a restore or reset can clear it."""
    policy = {}
    budget = getattr(lib, "stbl_metal_cache_budget", None)
    if limited or kv is not None:
        require(budget is not None, "this library cannot verify automatic sizing")
    if budget is not None:
        budget.argtypes, budget.restype = [ct.c_void_p, ct.c_void_p, ct.c_size_t], ct.c_int
        words = (ct.c_uint64 * 8)()
        require(budget(model, words, len(words)) == len(words), "incomplete cache budget")
        elastic = elastic_slots(lib, model)
        # The comparisons below are about the slots at open.
        slots = elastic["opened"] if elastic else slots
        require((words[5] == slots or elastic and slots <= words[5] <= elastic["most"]) and bool(words[0]) == limited,
                "unexpected cache sizing policy")
        if kv is not None:
            require(kv["selected_slots"] == slots, "KV policy disagrees with the active expert cache")
            if limited:
                require(kv["resident_pending_bytes"] and 0 < kv["selected_pending_bytes"] <= words[1],
                        "inconsistent pending memory budget")
            else:
                require(kv["resident_slots"] == slots and not kv["resident_pending_bytes"]
                        and not kv["selected_pending_bytes"], "unexpected unbudgeted slot comparison")
        policy["budget"] = dict(zip(("available_bytes", "pending_bytes", "headroom_bytes", "host_reserve_bytes",
                                     "slot_bytes", "slots", "minimum_slots", "cache_max_bytes"), words, strict=True))
    io = getattr(lib, "stbl_metal_expert_io", None)
    if io is not None:
        io.argtypes, io.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
        words = (ct.c_uint64 * 6)()
        require(io(model, words, len(words)) == len(words) and not words[3], "missing or failed expert reads")
        policy.update(retention_slots=words[4], handoff_gaps=words[5])
    read_protection(lib, model, policy, "protected_slots")
    return policy


def fingerprint(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}i", *words)).hexdigest()


def decode(lib, model, cost, first, remaining, drafts):
    ids, conf = (ct.c_int * 7)(), (ct.c_float * 7)()
    guesses, accepted = (ct.c_int * 8)(), [first]
    draft_s = 0.022
    rounds = []

    def check(result):
        if result < 0:
            raise ValueError(lib.stbl_error(model).decode(errors="replace"))
        return result

    start = perf_counter()
    while remaining:
        tick = perf_counter()
        n = 0
        if drafts and remaining >= 8:
            n = check(lib.stbl_draft_auto(model, accepted[-1], ids, conf, *cost.fit(), draft_s))
            require(n <= 7, "invalid draft count")
            draft_s = 0.9 * draft_s + 0.1 * (perf_counter() - tick)
        width = 1 + n
        block = (ct.c_int * width)(accepted[-1], *ids[:n])
        before = perf_counter()
        check(lib.stbl_step_n(model, block, width, None, guesses))
        if drafts:
            cost.add(width, perf_counter() - before)
        keep = 1
        while keep < width and block[keep] == guesses[keep - 1]:
            keep += 1
        if drafts:
            check(lib.stbl_rollback(model, keep))
        accepted.extend(guesses[:keep])
        remaining -= keep
        rounds.append((keep, width, perf_counter() - tick))
    elapsed = perf_counter() - start
    waits = sorted(dt for _, _, dt in rounds)
    # A verification round can return a burst of tokens. Report whole-round
    # latencies and use the round that produced the boundary token as its time.
    windows, positions = {}, {}
    by_width, by_keep, schedule = [0] * 8, [0] * 8, bytearray()
    emitted, previous, verified, seconds = 0, 0, 0, 0.0
    for keep, width, dt in rounds:
        by_width[width - 1] += 1
        by_keep[keep - 1] += 1
        schedule.extend((width, keep))
        emitted += keep
        verified += width
        seconds += dt
        for boundary in (128, 256):
            if previous < boundary <= emitted:
                windows[str(boundary)] = seconds
                positions[str(boundary)] = dict(retained=emitted, verified=verified)
        previous = emitted
    return accepted, dict(seconds=elapsed, tokens_per_s=(len(accepted) - 1) / elapsed, rounds=len(rounds),
                          verified=verified, through_token_s=windows, through_token_positions=positions,
                          by_width=by_width, by_keep=by_keep, schedule_sha256=hashlib.sha256(schedule).hexdigest(),
                          p95_round_s=waits[(95 * len(waits) - 1) // 100],
                          p99_round_s=waits[(99 * len(waits) - 1) // 100], max_round_s=waits[-1])


def check_replay(a, report):
    hot = report["hot"]
    windows = [hot] if hot else list(WINDOWS)
    with a.trace.open(encoding="ascii") as stream:
        captured = replay(stream, windows)
    report["trace_queries"] = captured["queries"]
    report["trace_range"] = captured["range"]
    report["partial_prefill_stage"] = captured.get("partial_prefill_stage", False)
    require(a.trace_decode or not report["partial_prefill_stage"], "cannot verify KV reads from a partial prefill span")
    if not hot:
        return
    window, actual = captured["windows"][str(hot)], report["kv_end"]
    reads, live = window["total"]["misses"], actual["read_groups"]
    if a.trace_decode:
        # The last prompt tile can start at the first draft's anchor, inside the captured range.
        reads -= sum(window["by_phase"].get(phase, {}).get("misses", 0) for phase in ("prefill", "layer_prefill"))
        live -= report["kv_prefill"]["read_groups"]
    for name, predicted, measured in (("reads", reads, live),
                                      ("cold groups", window["total"]["cold_groups"], actual["cold_groups"]),
                                      ("writes", window["total"]["write_groups"], actual["write_groups"])):
        require(predicted == measured, f"replay predicts {predicted} {name}, the decoder counted {measured}")


def probe(a, prompt):
    # Match run.py's adaptive draft rule, with no tokenizer or stop token in
    # this fixed-length engine probe. Each process opens exactly one model.
    from run import VerifyCost, apply_reserve

    lib = bind(a.lib)
    require(not a.kv_policy or hasattr(lib, "stbl_metal_kv_policy"), "this library cannot report a KV policy")
    open_model = lib.stbl_open
    if a.reserve:
        open_model = getattr(lib, "stbl_metal_open_with_limits", None)
        require(open_model is not None, "this library has no Metal cache limits")
        open_model.argtypes, open_model.restype = lib.stbl_open.argtypes, lib.stbl_open.restype
        apply_reserve(a.reserve, a.context)
    ptr, size, num = ct.c_void_p, ct.c_size_t, ct.c_int
    if hasattr(lib, "stbl_metal_kv_stats"):
        lib.stbl_metal_kv_stats.argtypes, lib.stbl_metal_kv_stats.restype = [ptr, ptr, size], num
    else:
        # An older library ignores both options and would pass for the arm that was asked for.
        require(not a.kv_policy and not a.hot and not a.trace, "this library has no tiered KV cache")
    lib.stbl_draft_auto.argtypes = [ptr, num, ptr, ptr, ct.c_double, ct.c_double, ct.c_double]
    lib.stbl_draft_auto.restype = num
    for f in (lib.stbl_stats, lib.stbl_draft_stats):
        f.argtypes, f.restype = [ptr, ptr, ptr], None
    error = ct.create_string_buffer(2048)
    tokens = (num * len(prompt))(*prompt)
    report = dict(input_sha256=fingerprint(prompt), prompt=len(prompt), context=a.context, decode=a.tokens,
                  requested_kv_policy=a.kv_policy, requested_hot=a.hot, drafts=a.drafts, capacity=a.capacity,
                  layer_prefill_bytes=a.layer_prefill, reserve_gib=a.reserve, traced=bool(a.trace),
                  switches={k: os.environ[k] for k in SWITCHES if k in os.environ},
                  library_sha256=hashlib.sha256(a.lib.read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256((a.ckpt / "config.json").read_bytes()).hexdigest(),
                  platform=platform.system(), arch=platform.machine(), os=platform.release(), fixture=a.fixture)
    report["vm_before"] = vm()
    report["process_before"] = process_usage()
    start = perf_counter()
    m = open_model(os.fsencode(a.ckpt), a.context, a.capacity, error, len(error))
    require(m, error.value.decode(errors="replace"))
    try:
        report["open_s"] = perf_counter() - start
        report["process_open"] = process_usage()
        report["kv_open"] = kv_words(lib, m)
        selected = report["kv_policy"] = kv_policy(lib, m, a, report["kv_open"])
        hot = report["hot"] = selected["effective_hot"] if selected else a.hot
        report["tiered"] = 0 < hot < a.context
        limited = bool(a.reserve or (a.kv_policy == "auto" and a.context > 32768 and not a.capacity))
        cost = VerifyCost() if a.drafts else None
        report["verify_prior_s"] = cost.fit() if cost else None
        opened = work_counters(lib, m)
        begin = perf_counter()
        head = lib.stbl_prefill(m, tokens, len(prompt), None)
        report["prefill_s"] = perf_counter() - begin
        report["process_prefill"] = process_usage()
        if head < 0:
            raise ValueError(lib.stbl_error(m).decode(errors="replace"))
        require(lib.stbl_pos(m) == len(prompt), "incorrect prefill position")
        report["prefill"] = prefill_stats(lib, m)
        require(report["prefill"] and (not a.capacity or report["prefill"]["slots"] == a.capacity),
                "unexpected effective slot count")
        validate_prefill(report["prefill"], len(prompt), report["prefill"]["slots"], a.layer_prefill)
        report["cache_policy"] = cache_policy(lib, m, report["prefill"]["slots"], limited, selected)
        report["kv_prefill"] = kv_words(lib, m)
        report["experts_prefill"] = experts(lib, m)
        report["elastic_prefill"] = elastic_slots(lib, m)
        after_prefill = work_counters(lib, m)
        report["prefill_work"] = delta(opened, after_prefill)
        decode_vm = vm()
        report["process_decode_start"] = process_usage()
        out, report["generation"] = decode(lib, m, cost, head, a.tokens, a.drafts)
        report["process_decode"] = process_usage()
        report["vm_decode_delta"] = delta(decode_vm, vm())
        work = report["decode_work"] = delta(after_prefill, work_counters(lib, m))
        if report["process_decode"]:
            work["disk_read_bytes"] = (report["process_decode"]["disk_read_bytes"] -
                                       report["process_decode_start"]["disk_read_bytes"])
        require(lib.stbl_pos(m) == len(prompt) + a.tokens, "incorrect final position")
        report["output_sha256"] = fingerprint(out)
        report["kv_end"] = kv_words(lib, m)
        report["experts_end"] = experts(lib, m)
        report["elastic_end"] = elastic_slots(lib, m)
        read_protection(lib, m, report["cache_policy"], "protected_slots_end")
        kv = report["kv_end"]
        for stats, positions in ((report["kv_open"], 0), (report["kv_prefill"], len(prompt)), (kv, len(prompt) + a.tokens)):
            require(not stats or stats["hot"] == hot, "wrong effective hot window")
            if selected is not None:
                check_staging(selected, stats, positions)
        # A library that fills only the first six words succeeds too, and its zeros would read as free I/O.
        require(not kv or all(bool(kv[f"{op}_ns"]) == bool(a.trace and kv[f"{op}_groups"]) for op in ("read", "write")),
                "KV store times do not match a run " + ("with" if a.trace else "without") + " a trace: rebuild the library")
        report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    finally:
        lib.stbl_close(m)
    report["process_closed"] = process_usage()
    report["vm_after"] = vm()
    report["vm_delta"] = {k: v - report["vm_before"][k] for k, v in report["vm_after"].items()}
    # None means unmeasured, which must not read as a run without memory pressure.
    report["vm_flagged"] = (any(v for k, v in report["vm_delta"].items() if k != "Pages free")
                            if report["vm_delta"] else None)
    report["timing_excluded_by"] = [reason for reason, applies in (
        ("selection trace", a.trace), ("synthetic fixture", a.fixture), ("no native Metal device", sys.platform != "darwin"),
        ("memory pressure", report["vm_flagged"])) if applies]
    if a.trace:
        check_replay(a, report)
    return report


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from run import reserve_arg

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lib", "ckpt", "ids", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--trace", type=Path, help="exclusive output for an untimed selection capture")
    p.add_argument("--trace-decode", action="store_true", help="with --trace, leave the selections of the prompt out")
    p.add_argument("--fixture", action="store_true", help="use a test build and converted synthetic checkpoint")
    p.add_argument("--kv-policy", choices=KV_POLICIES, help="select a KV policy, ignoring the shell's setting")
    p.add_argument("--hot", type=int, default=0, help="fixed window, defaults to 32768 with --kv-policy tiered")
    p.add_argument("--capacity", type=int, default=0)
    p.add_argument("--reserve", type=reserve_arg, default=0, metavar="GIB", help="size slots with extra headroom")
    p.add_argument("--drafts", type=int, choices=(0, 1), default=0)
    p.add_argument("--layer-prefill", type=int, default=0, metavar="BYTES", help="span budget, 0 for chunked prefill")
    p.add_argument("--prompt", type=int, required=True)
    p.add_argument("--tokens", type=int, default=256, help="retained decode positions after prefill")
    p.add_argument("--context", type=int, required=True)
    a = p.parse_args()
    if a.reserve and a.capacity:
        p.error("use either a fixed --capacity or a positive --reserve")
    if a.hot and a.kv_policy in ("resident", "auto"):
        p.error("--hot requires a fixed tiered policy")
    require(0 < a.tokens and 0 < a.prompt and a.prompt + a.tokens <= a.context <= 1 << 30, "invalid lengths")
    require(0 <= a.hot <= 1 << 30 and a.hot % 4 == 0 and 0 <= a.capacity < 1 << 31 and
            0 <= a.layer_prefill < 1 << 63, "invalid cache options")
    require(a.trace or not a.trace_decode, "--trace-decode needs --trace")
    require(not a.out.exists() and (not a.trace or a.trace.resolve() != a.out.resolve()), "use fresh output paths")
    words = [int(t) for t in a.ids.read_text().split()[:a.prompt]]
    require(len(words) == a.prompt and all(0 <= t < 1 << 31 for t in words), "expected enough nonnegative token IDs")
    # Keep instrumentation and sizing under the probe's control. A shell's server headroom
    # would otherwise change the meaning of the same --reserve across runs.
    for name in ("STBL_METAL_KV_POLICY", "STBL_METAL_KV_TRACE", "STBL_METAL_KV_TRACE_BEGIN", "STBL_METAL_KV_TRACE_END",
                 "STBL_METAL_PREFILL_TRACE_FILE", "STBL_DUMP", "STBL_DUMP_ROUTES",
                 "STBL_CACHE_HEADROOM_GIB", "STBL_CACHE_RESERVE_GIB", "STBL_CACHE_MAX_GIB"):
        os.environ.pop(name, None)
    if a.kv_policy:
        os.environ["STBL_METAL_KV_POLICY"] = a.kv_policy
    if a.trace:
        os.environ["STBL_METAL_KV_TRACE"] = str(a.trace)
    if a.trace_decode:
        # The first draft is anchored on the last prompt position.
        os.environ["STBL_METAL_KV_TRACE_BEGIN"] = str(a.prompt - 1)
    os.environ.update(STBL_DSPARK=str(a.drafts), STBL_METAL_KV_HOT=str(a.hot), STBL_METAL_ANY_SHAPE=str(int(a.fixture)),
                      STBL_DRAFT_LAZY="1", STBL_DRAFT_ALT="0", STBL_METAL_PREFETCH_FILL="0",
                      STBL_METAL_LAYER_PREFILL=str(int(a.layer_prefill > 0)),
                      STBL_METAL_LAYER_PREFILL_BYTES=str(a.layer_prefill))
    report = probe(a, words)
    with a.out.open("x", encoding="ascii") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(f"wrote {a.out} ({'trace' if a.trace else 'engine probe'})")


if __name__ == "__main__":
    main()
