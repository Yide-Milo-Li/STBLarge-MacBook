"""How long opening the model takes, and where: open_try.py LIB CKPT LABEL SLOTS DRAFTS [NAME=VALUE ...]. OPEN_SAMPLE=FILE takes stacks with sample(1)."""
import ctypes as ct
import os
import resource
import subprocess as sp
import sys
import time

path, ckpt, label, slots, drafts, *more = sys.argv[1:]
os.environ.update(s.split("=", 1) for s in more)
os.environ["STBL_DSPARK"] = drafts
lib, why = ct.CDLL(path), ct.create_string_buffer(2048)
V, I = ct.c_void_p, ct.c_int
lib.stbl_open.argtypes, lib.stbl_open.restype = [ct.c_char_p, I, I, ct.c_char_p, I], V
lib.stbl_close.argtypes, lib.stbl_close.restype = [V], None
out = os.environ.get("OPEN_SAMPLE")
watch = out and sp.Popen(["sample", str(os.getpid()), "14", "2", "-file", out], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
if watch:
    time.sleep(1)
before, start = resource.getrusage(resource.RUSAGE_SELF), time.monotonic()
model = lib.stbl_open(os.fsencode(ckpt), 16384, int(slots), why, len(why))
took, after = time.monotonic() - start, resource.getrusage(resource.RUSAGE_SELF)
if not model:
    raise SystemExit(why.value.decode())
print("OPEN", label, "slots", slots, "drafts", drafts, *more, "s", round(took, 2), "cpu user", round(after.ru_utime - before.ru_utime, 2), "system", round(after.ru_stime - before.ru_stime, 2), flush=True)
start = time.monotonic()
lib.stbl_close(model)
print("CLOSE s", round(time.monotonic() - start, 2), flush=True)
if watch:
    watch.wait()
