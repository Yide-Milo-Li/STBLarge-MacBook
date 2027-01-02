"""One prompt through a library, timed, with its output digest. With a trace library also where the time goes.

trace_run.py run LIB CKPT IDS COUNT SLOTS OUT [NAME=VALUE ...]   OUT.jsonl for a trace library, OUT.json always
trace_run.py report OUT...                                       tables of finished runs
Switches come as NAME=VALUE. Every other STBL_ variable is dropped, so the library uses its defaults.
"""
import ctypes as ct
import hashlib
import json
import os
import sys
import time
from collections import defaultdict


def run(lib_path, ckpt, ids, count, slots, out, *switches):
    for name in [n for n in os.environ if n.startswith("STBL_") and n not in ("STBL_METAL_ROOT", "STBL_METAL_ANY_SHAPE")]:
        del os.environ[name]
    os.environ.update(STBL_DSPARK="1", STBL_METAL_KV_POLICY="resident", STBL_METAL_PREFILL_TRACE_FILE=out + ".jsonl")
    os.environ.update(s.split("=", 1) for s in switches)
    lib = ct.CDLL(lib_path)
    V, I = ct.c_void_p, ct.c_int
    lib.stbl_open.argtypes, lib.stbl_open.restype = [ct.c_char_p, I, I, ct.c_char_p, I], V
    lib.stbl_prefill.argtypes, lib.stbl_prefill.restype = [V, V, I, V], I
    lib.stbl_step.argtypes, lib.stbl_step.restype = [V, I, V], I
    lib.stbl_error.argtypes, lib.stbl_error.restype = [V], ct.c_char_p
    lib.stbl_vocab.argtypes, lib.stbl_close.argtypes, lib.stbl_close.restype = [V], [V], None
    lib.stbl_stats.argtypes, lib.stbl_stats.restype = [V, V, V], None
    lib.stbl_state_size.argtypes, lib.stbl_state_size.restype = [V], ct.c_size_t
    lib.stbl_state_save.argtypes, lib.stbl_state_save.restype = [V, V, ct.c_size_t], ct.c_int64
    lib.stbl_metal_prefill_stats.argtypes = [V, V, I]
    count, why = int(count), ct.create_string_buffer(2048)
    words = list(map(int, open(ids).read().split()))
    words = [words[i % len(words)] for i in range(count)]
    model = lib.stbl_open(os.fsencode(ckpt), max(8192, count + 64) if count > 64 else count + 8, int(slots), why, len(why))
    if not model:
        raise SystemExit("open: " + why.value.decode())
    logits, digest, state = (ct.c_float * lib.stbl_vocab(model))(), hashlib.sha256(), hashlib.sha256()
    hits, misses, spans = ct.c_uint64(), ct.c_uint64(), (ct.c_uint64 * 5)()
    start = time.monotonic()
    token = lib.stbl_prefill(model, (I * count)(*words), count, logits)
    seconds = time.monotonic() - start
    if token < 0:
        raise SystemExit("prefill: " + lib.stbl_error(model).decode())
    lib.stbl_stats(model, ct.byref(hits), ct.byref(misses))
    lib.stbl_metal_prefill_stats(model, spans, 5)
    digest.update(bytes(logits))
    size = lib.stbl_state_size(model)
    image = ct.create_string_buffer(size)
    if lib.stbl_state_save(model, image, size) != size:
        raise SystemExit("state")
    state.update(image.raw)  # with drafts it holds measured times, so two runs differ
    del image
    begin = time.monotonic()
    for _ in range(4 if count <= 64 else 32):
        token = lib.stbl_step(model, token, logits)
        if token < 0:
            raise SystemExit("step: " + lib.stbl_error(model).decode())
        digest.update(bytes(logits))
    row = dict(seconds=seconds, steps_s=time.monotonic() - begin, misses=misses.value, hits=hits.value, spans=list(spans),
               positions=count, slots=int(slots), switches=switches, sha256=digest.hexdigest(), state=state.hexdigest())
    lib.stbl_close(model)
    json.dump(row, open(out + ".json", "x"))
    print(os.path.basename(out), round(seconds, 3), "s, misses", misses.value, "spans", list(spans)[:3], "steps", round(row["steps_s"], 3), "logits", row["sha256"][:12], "state", row["state"][:12], flush=True)


def stage(row):
    names = set(row["stages"].split("+"))
    for name in ("mtp", "qsa", "gdn", "routed", "reduce"):
        if name in names:
            return name
    return "head" if names & {"head", "vocabulary"} else row["stages"] or "empty"


def report(*outs):
    for out in outs:
        row, path = json.load(open(out + ".json")), out + ".jsonl"
        print("RUN", os.path.basename(out), round(row["seconds"], 3), "s", "misses", row["misses"], row["sha256"][:16], *row["switches"])
        if not os.path.exists(path):
            continue
        *batches, call = map(json.loads, open(path))
        table, busy, previous = defaultdict(lambda: [0] * 7), 0.0, 0.0
        idle = defaultdict(float)
        # On one queue the batches run in the order of their commits. A gap is charged to the batch after it.
        for b in sorted(batches, key=lambda b: b["gpu_to_us"]):
            t = table[stage(b)]
            begin, end = max(b["gpu_from_us"], previous), b["gpu_to_us"]
            busy += max(end - begin, 0)
            idle[stage(b)] += max(b["gpu_from_us"] - previous, 0)
            previous = max(previous, end)
            for i, v in enumerate((1, b["dispatches"], b["encode_us"], b["commit_us"], b["wait_us"], b["gpu_us"])):
                t[i] += v
        print("TRACE,stage,batches,dispatches,encode_s,commit_s,wait_s,gpu_s,gpu_idle_before_s")
        for name, t in sorted(table.items(), key=lambda kv: -kv[1][5]):
            print("TRACE", name, t[0], t[1], *(round(v / 1e6, 3) for v in (*t[2:6], idle[name])), sep=",")
        total = call["call_us"]
        print(f"TRACE total {total / 1e6:.3f} s, GPU busy {busy / 1e6:.3f}, idle {(total - busy) / 1e6:.3f},",
              ", ".join(f"{k} {call[k + '_us'] / 1e6:.3f}" for k in ("slot_wait", "row_wait", "lookup", "route", "qsa_select", "head_scan", "mtp_flush")),
              f"| tiles {call['tiles']} routed {call['routed_batches']} ahead {call['ahead_leases']} deferred {call['deferred_leases']}")
        jobs = {int(k): v for k, v in call["jobs_per_expert"].items()}
        n = sum(jobs.values())
        print("TRACE experts of a span and layer:", n, "groups, mean positions", round(sum(k * v for k, v in jobs.items()) / n, 2),
              "| passes of 8:", sum(-(-k // 8) * v for k, v in jobs.items()), "of 16:", sum(-(-k // 16) * v for k, v in jobs.items()))


if __name__ == "__main__":
    dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
