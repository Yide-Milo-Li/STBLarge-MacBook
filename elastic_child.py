"""kv_probe.py with a second thread that writes down the slots of an elastic expert cache, four times a second.

elastic_child.py STATE PROBE_DIR ARGS...   ARGS go to kv_probe.py. A line of STATE: time, phase, slots now, most, segments added, returned.
Slots are 0 if the cache has a fixed number. The query takes only the lock of the elastic slots, so it may run beside the model.
"""
import ctypes as ct
import os
import signal
import sys
import threading
import time

signal.alarm(int(os.environ["CHILD_LIMIT"]))  # ends this process even if its parent is gone
state, probe, *args = sys.argv[1:]
sys.path.insert(0, probe)
sys.argv = ["kv_probe.py", *args]
import kv_probe  # noqa: E402

lock, model, phase, ended = threading.Lock(), None, "open", threading.Event()
real = kv_probe.bind


def bind(path):
    lib = real(path)
    opening, prompt, closing, query = lib.stbl_open, lib.stbl_prefill, lib.stbl_close, lib.stbl_metal_elastic_slots
    query.argtypes, query.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int

    def watch():
        words = (ct.c_uint64 * 8)()
        with open(state, "w", buffering=1) as f:
            while not ended.wait(0.25):
                with lock:  # the model stays open during the query
                    there = query(model, words, 8) if model else 0
                now = (words[1], words[2], words[3], words[4]) if there else (0, 0, 0, 0)
                print(round(time.time(), 2), phase, *now, file=f)

    def opened(*a):
        global model, phase
        m = opening(*a)
        with lock:
            model, phase = m, "prompt"
        return m

    def prefill(*a):
        global phase
        token = prompt(*a)
        phase = "decode"
        return token

    def close(m):
        global model, phase
        with lock:
            model, phase = None, "close"
        closing(m)

    lib.stbl_open, lib.stbl_prefill, lib.stbl_close = opened, prefill, close
    threading.Thread(target=watch, daemon=True).start()
    return lib


kv_probe.bind = bind
try:
    kv_probe.main()
finally:
    ended.set()
