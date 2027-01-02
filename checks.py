"""Checks 1 to 3 of CONTRIBUTING.md on the Metal engine, with drafts and without: checks.py chain | report
Every step is a fresh process on an idle Mac on AC power. A step that the user, the power or the memory disturbed
runs again, at most twice. Its output is kept in any case."""
import fcntl
import json
import os
import re
import shutil
import subprocess as sp
import sys
import threading
import time
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
SRC, KV, OLD = E / "pfo9.noindex/src", E / "kv-suite5-ce3e5427-u43vy9l9.noindex", E / "reserve-suite-izgox0bx"
BENCH, CKPT = E / "accept-50986fd8-e7kgnfVc/bench", os.environ.get("CKPT", "")
SAMPLES = ("c-hashtable py-lru en-story zh-essay chat bfcl-simple_python_0 bfcl-multiple_0 bfcl-parallel_0 tau-airline-113 "
           "lbv2-66f39aa7 lbv2-66fcf2f2 lbw-en-98 lbw-zh-95").split()
STORY = "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
LAST = time.time() + 14 * 3600
# matrix5 checks the lock file of a finished campaign by its inode. The daily /tmp cleanup of macOS removed that file.
# evict() only reads the checkpoint path from matrix5, so it gets the path alone. free_lock() checks the live lock.
EVICT = """import os, sys, types
sys.modules["matrix5"] = types.SimpleNamespace(CKPT=os.environ["CKPT"])
import native11 as e, native10 as n
e.evict()
print(n.free_gib())"""
STEPS = [("1", "lighthouse", m, 1) for m in ("off", "on")]
STEPS += [("2", s, m, i) for m in ("on", "off") for i in (1, 2) for s in ("c-hashtable", "en-story")]
STEPS += [("3", s, m, 1) for s in SAMPLES for m in ("on", "off")]


def out(*argv):
    return sp.run(argv, capture_output=True, text=True).stdout


def idle():
    return min(map(int, re.findall(r'"HIDIdleTime"\s*=\s*(\d+)', out("ioreg", "-l", "-c", "IOHIDSystem", "-d", "1", "-r")))) / 1e9


def ac():
    return "AC Power" in out("pmset", "-g", "batt")


def vm():
    text = out("vm_stat")
    return {k: int(re.search(rf"^{k}:\s+(\d+)", text, re.M)[1]) for k in ("Compressions", "Pageouts", "Swapins", "Swapouts")}


def free_lock():
    """False while another Metal benchmark or checkpoint test holds the lock of benchmark_lock.h."""
    try:
        fd = os.open(f"/tmp/stbl-metal-benchmark-{os.getuid()}.lock", os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def quiet():
    told = 0
    while not (ac() and idle() >= 600 and free_lock()):
        if time.time() > LAST:
            raise SystemExit("STOP no idle time on AC power")
        if time.time() - told > 1200:
            told = time.time()
            print("WAIT idle", round(idle()), "ac", ac(), time.strftime("%T", time.gmtime()), flush=True)
        time.sleep(20)


def attempt(check, name, mode, i, k):
    label = f"{check}-{name}-{mode}-{i}-{k}"
    d = H / "runs" / label
    d.mkdir(parents=True, exist_ok=True)
    free = sp.run([sys.executable, "-B", "-c", EVICT], cwd=KV, capture_output=True, text=True)
    if free.returncode:
        raise SystemExit("STOP evict " + free.stderr[-400:])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STBL_", "SUITE_"))}
    env.update(STBL_METAL_ROOT=str(SRC / "stbl"), PYTHONDONTWRITEBYTECODE="1")
    if check == "1":
        argv = [SRC / "stbl/run.py", d / "out.npz", "--model", CKPT, "--tokens", 256, "--prompt", STORY, *(["--spec"] if mode == "on" else [])]
    else:
        argv = [SRC / "scripts/bench_suite.py", "run", d, name, "--bench", BENCH, "--model", CKPT, *(["--tokens", 512] if check == "2" else [])]
        if mode == "off":
            env["SUITE_NOSPEC"] = "1"
    lost, stop = [], threading.Event()
    watch = threading.Thread(target=lambda: [lost.append(1) for _ in iter(lambda: stop.wait(5), True) if not ac()])
    before, start = vm(), time.time()
    watch.start()
    with open(d / "run.log", "wb") as log:
        code = sp.run([sys.executable, "-B", *map(str, argv)], env=env, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT, timeout=3600).returncode
    took = time.time() - start
    stop.set()
    watch.join()
    grown = {k: v - before[k] for k, v in vm().items() if v != before[k]}
    why = [w for w, bad in (("user", idle() < took), ("power", lost), ("memory", grown)) if bad]
    (d / "record.json").write_text(json.dumps(dict(check=check, name=name, mode=mode, i=i, attempt=k, code=code, seconds=round(took, 1),
                                                   free_gib=round(float(free.stdout), 2), vm=grown, why=why, start=start)))
    print(label, "exit", code, round(took), "s, free", round(float(free.stdout), 1), "GiB", "disturbed by " + ",".join(why) if why else "ok", grown or "", flush=True)
    if code:
        raise SystemExit("STOP " + label + "\n" + (d / "run.log").read_text(errors="replace")[-1500:])
    return not why


def chain():
    for step in STEPS:
        for k in (1, 2, 3):
            done = H / "runs" / "-".join(map(str, (*step, k))) / "record.json"
            if done.exists():
                if json.loads(done.read_text())["why"]:
                    continue
                break
            quiet()
            if attempt(*step, k):
                break
    print("DONE", time.strftime("%FT%TZ", time.gmtime()), flush=True)


def best(check, name, mode, i):
    """The first undisturbed attempt of a step, or its last one."""
    got = [json.loads((p / "record.json").read_text()) | {"dir": p} for p in sorted((H / "runs").glob(f"{check}-{name}-{mode}-{i}-*")) if (p / "record.json").exists()]
    return next((g for g in got if not g["why"]), got[-1] if got else None)


def report():
    import numpy as np
    py = lambda *a: sp.run([sys.executable, "-B", *map(str, a)], capture_output=True, text=True).stdout.strip()
    npz = {m: best("1", "lighthouse", m, 1) for m in ("off", "on")}
    if all(npz.values()):
        new = {m: g["dir"] / "out.npz" for m, g in npz.items()}
        print("CHECK1 off against on:", py(SRC / "scripts/compare.py", new["off"], new["on"]).splitlines()[-1])
        for m in new:
            for o in OLD.glob(f"1-lighthouse-{m}-new-1-1/*.npz"):
                print("CHECK1", m, "2becebb8 against now:", py(SRC / "scripts/compare.py", o, new[m]).splitlines()[-1])
    for m in ("on", "off"):
        for i in (1, 2):
            for s in ("c-hashtable", "en-story"):
                g = best("2", s, m, i)
                if g:
                    print("CHECK2", m, i, *re.findall(r"^suite: .*decode.*$", (g["dir"] / "run.log").read_text(errors="replace"), re.M), g["why"] or "")
    for m in ("on", "off"):
        d = H / ("out-" + m)
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        same, rows = [], []
        for s in SAMPLES:
            g = best("3", s, m, 1)
            if not g:
                continue
            for p in g["dir"].glob(s + ".*"):
                shutil.copy(p, d)
            o = OLD / f"3-{s}-{m}-new-1-1"
            a, b = np.load(d / f"{s}.top.npz"), np.load(o / f"{s}.top.npz")
            ids = (d / f"{s}.ids.json").read_bytes() == (o / f"{s}.ids.json").read_bytes()
            top = a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
            same.append(ids and top)
            was, now = (json.loads((x / f"{s}.json").read_text())["decode_tok_s"] for x in (o, d))
            rows.append(f"CHECK3 {m} {s} decode {was} -> {now} ({now / was - 1:+.0%}) ids {ids} top logits {top} attempts {g['attempt']} {g['why'] or ''}")
        print("\n".join(rows))
        print("CHECK3", m, sum(same), "of", len(same), "samples with the output of 2becebb8")
        print(py(SRC / "scripts/bench_suite.py", "summary", d))
    same = []
    for s in SAMPLES:
        x, y = H / "out-on", H / "out-off"
        if not all((d / f"{s}.ids.json").exists() for d in (x, y)):
            continue
        a, b = np.load(x / f"{s}.top.npz"), np.load(y / f"{s}.top.npz")
        ids = (x / f"{s}.ids.json").read_bytes() == (y / f"{s}.ids.json").read_bytes()
        top = a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
        same.append(ids and top)
        print("DRAFTS on against off", s, "ids", ids, "top logits", top)
    print("DRAFTS", sum(same), "of", len(same), "samples with the same output with drafts on and off")
    left = [r["dir"].name for s in STEPS if (r := best(*s)) and r["why"]]
    print("DISTURBED in every attempt:", left or "none")


if __name__ == "__main__":
    {"chain": chain, "report": report}[sys.argv[1]]()
