"""Another program that takes memory, 8 GiB at most: hog.py GIB SECONDS_TO_FILL SECONDS_TO_HOLD

Random pages, so that compressing them gains nothing. Prints when it starts, when it holds all and when it lets go. It ends by itself:
at the end, 15 s after it should have ended, and as soon as its parent is gone.
"""
import mmap
import os
import signal
import sys
import threading
import time

gib, fill, hold = map(float, sys.argv[1:4])
if not 0 < gib <= 8 or not 0 < fill + hold <= 60:
    raise SystemExit("hog.py takes 8 GiB and 60 seconds at most")
parent = os.getppid()
signal.alarm(int(fill + hold) + 15)  # kills the process, whatever it waits for


def orphan():
    while os.getppid() == parent:
        time.sleep(0.2)
    os._exit(1)


threading.Thread(target=orphan, daemon=True).start()
step = 64 << 20
count, block, held = int(gib * 2**30 / step), os.urandom(step), []
say = lambda what: print(round(time.time(), 2), what, flush=True)
say("takes")
begin = time.monotonic()
for i in range(count):
    m = mmap.mmap(-1, step)
    m[:] = block
    held.append(m)
    time.sleep(max(0.0, begin + (i + 1) * fill / count - time.monotonic()))
say("holds")
time.sleep(hold)
held.clear()
say("lets go")
