"""The load's page cache drop (core/engine_load.cu): by default the shards' page cache is dropped only once the expert cache is
allocated, so the reclaim that allocation wakes takes that clean page cache before anonymous pages; STBL_LOAD_DROPCACHE=1 drops it
before the allocation (the earlier default) and 0 keeps it (real model; run alone on the machine).

usage: test_load_dropcache.py [CHECKPOINT_DIR]   (default STBL_OFFICIAL or ~/models/DeepSeek-V4.1-Flash-1214)
Each case is a fresh process (the variable is read at the load) that opens the model at a small context and closes it.
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each applies a check to a case it must not pass):
  default    STBL_LOAD_DROPCACHE unset: the load prints "stbl: load: the shards' page cache dropped after the expert cache was
             allocated" once, after the "stbl: expert cache" line
  2          STBL_LOAD_DROPCACHE=2: the same
  1, 0       STBL_LOAD_DROPCACHE=1 and =0: no such line
  counter    the default check on the =1 case, and the "no line" check on the default case, both fail
Exit status 0 only when every check passes and every counter-example is caught."""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = "stbl: load: the shards' page cache dropped after the expert cache was allocated"
R = {"fail": 0, "uncaught": 0}


def child(ckpt):
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    V, I = ctypes.c_void_p, ctypes.c_int
    lib.stbl_open.argtypes, lib.stbl_open.restype = [ctypes.c_char_p, I, I, ctypes.c_char_p, I], V
    lib.stbl_close.argtypes, lib.stbl_close.restype = [V], None
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(ckpt.encode(), 4096, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    lib.stbl_close(m)
    return 0


def run(ckpt, value):
    env = {k: v for k, v in os.environ.items() if k != "STBL_LOAD_DROPCACHE"}
    if value is not None:
        env["STBL_LOAD_DROPCACHE"] = value
    r = subprocess.run([sys.executable, os.path.abspath(__file__), ckpt, "--child"], env=env, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).splitlines()


def dropped_late(rc, lines):
    """rc 0, the line once, after the expert cache line"""
    at = [i for i, x in enumerate(lines) if x.startswith(LINE)]
    cache = [i for i, x in enumerate(lines) if x.startswith("stbl: expert cache ")]
    return rc == 0 and len(at) == 1 and bool(cache) and cache[0] < at[0]


def no_line(rc, lines):
    return rc == 0 and not any(x.startswith(LINE) for x in lines)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    R["fail"] += not ok


def caught(name, ok):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}", flush=True)
    R["uncaught"] += not ok


def main():
    a = sys.argv[1:]
    if "--child" in a:
        return child(a[0])
    ckpt = os.path.expanduser(a[0] if a else os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1214"))
    res = {v: run(ckpt, v) for v in (None, "2", "1", "0")}
    for v, (rc, lines) in res.items():
        tail = next((x for x in lines if x.startswith(LINE)), "") or (lines[-1] if lines else "")
        if v in (None, "2"):
            check(f"STBL_LOAD_DROPCACHE={v or 'unset'}", dropped_late(rc, lines), f"rc {rc}: {tail[:160]}")
        else:
            check(f"STBL_LOAD_DROPCACHE={v}", no_line(rc, lines), f"rc {rc}: {tail[:160]}")
    caught("default check on STBL_LOAD_DROPCACHE=1", not dropped_late(*res["1"]))
    caught("no-line check on the default", not no_line(*res[None]))
    ok = not R["fail"] and not R["uncaught"]
    print(f"test_load_dropcache: RESULT {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
