"""An elastic expert cache against the default slots, on one build with the present defaults. A fresh process for every run.

elastic_try.py SRC OUT TEXT ARM...   SRC the `stbl` folder of the build, TEXT code or prose (4,096 tokens) or chat (400), TOKENS (1024) generated
  B   the default slots      E   elastic, up to 5,120
Wanted order: B E E B. Runs in the suite folder with CKPT set. Before each run a pause of PAUSE (60) seconds and free.py.
Nothing here puts the Mac under memory pressure on purpose: see elastic_pressure.py for that.

ELASTIC is the line of a run, SLOTS its slots over time as seconds:slots, counted from the start of the decode, and FREE the free GiB at
the same times. Every sample, one a second, is in NAME.vm.json, the log of the engine with its [metal-elastic] line in NAME.log.
"""
import json
import os
import re
import signal
import subprocess as sp
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {"B": {}, "E": {"STBL_METAL_ELASTIC_SLOTS": "1"}}
GIB = 2**30


def load():
    """native10 of the suite folder, without the lock file that matrix5 looks for and macOS has removed (as free.py does it)."""
    sys.path[:0] = [os.getcwd(), str(HERE)]
    sys.modules["matrix5"] = types.SimpleNamespace(CKPT=os.environ["CKPT"])
    import native10
    return native10


def vm():
    text = sp.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", text)[1])
    get = lambda name: int(re.search(rf'"?{name}"?:\s+(\d+)\.', text)[1])
    row = {k: get(v) * page / GIB for k, v in dict(free="Pages free", file="File-backed pages", wired="Pages wired down",
                                                   compressor="Pages occupied by compressor").items()}
    row.update({k: get(v) for k, v in dict(compressions="Compressions", pageouts="Pageouts", swapouts="Swapouts").items()}, page=page)
    return row


def state(path):
    """The last line that elastic_child.py wrote: time, phase, slots now."""
    try:
        lines = path.read_text().splitlines()
        when, phase, now = lines[-1].split()[:3]
        return phase, int(now)
    except (OSError, IndexError, ValueError):
        return "open", 0


def end(process):
    """The process and whatever it started."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):  # it has ended
        pass
    process.wait()


def free():
    got = sp.run([sys.executable, "-B", HERE / "free.py"], capture_output=True, text=True)
    if got.returncode:
        raise SystemExit("STOP free.py " + got.stderr[-300:])


def run(native, src, out, name, text, env, tokens, limit, watch=lambda row, before: None, prepare=free):
    """One run. `watch` sees every sample and may name a reason to stop it. Returns the row of the table, the samples and the reason."""
    time.sleep(float(os.environ.get("PAUSE", 60)))
    prepare()
    name = out / name
    ids = native.HOME / (text + ".txt")
    if text == "chat":
        import capture
        ids = out / "chat.txt"
        if not ids.exists():
            capture.chat_ids(src, out)
    count = int(os.environ.get("PROMPT", len(ids.read_text().split())))
    clean = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
    clean.update(STBL_METAL_ROOT=str(src), STBL_METAL_WAIT_STATS="1", CHILD_LIMIT=str(limit + 15), **env)
    argv = [sys.executable, "-B", HERE / "elastic_child.py", f"{name}.state", src / "metal/tests/decode", "--lib", src / "libstbl-metal-qwen4.dylib",
            "--ckpt", os.environ["CKPT"], "--ids", ids, "--drafts", 1, "--layer-prefill", native.SPAN, "--out", f"{name}.json", "--context", 8192,
            "--prompt", count, "--tokens", tokens, "--kv-policy", "resident", *os.environ.get("PROBE_ARGS", "").split()]
    before, rows, why, begin = vm(), [], "", time.time()
    with open(f"{name}.log", "w") as log:
        process = sp.Popen(list(map(str, argv)), env=clean, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT, start_new_session=True)
        try:
            due = time.monotonic()
            while process.poll() is None and not why:
                due = max(due + 1, time.monotonic())
                try:
                    process.wait(max(0.0, due - time.monotonic()))
                    break
                except sp.TimeoutExpired:
                    pass
                phase, slots = state(Path(f"{name}.state"))
                rows.append({"time": round(time.time(), 2), "phase": phase, "slots": slots, **vm()})
                why = watch(rows[-1], before) or ("no end after " + str(limit) + " s" if time.time() - begin > limit else "")
        finally:
            end(process)
    after = vm()
    Path(f"{name}.vm.json").write_text(json.dumps(dict(before=before, rows=rows, after=after, stopped=why)))
    log = Path(f"{name}.log").read_text(errors="replace")
    engine = "\n".join(line for line in log.splitlines() if "elastic" in line)
    if why or process.returncode:
        print("ELASTIC", name.name, "STOPPED " + why if why else f"exit {process.returncode}: " + log[-400:].replace("\n", " | "), engine, flush=True)
        return None, rows, why
    x = json.loads(Path(f"{name}.json").read_text())
    a, z, g, e = x["experts_prefill"], x["experts_end"], x["generation"], x["elastic_end"] or {}
    s, p = g["through_token_s"], g["through_token_positions"]
    n1, n2 = p["128"]["retained"], p["256"]["retained"]
    row = dict(prefill=round(x["prefill_s"], 2), first128=round(n1 / s["128"], 2), next128=round((n2 - n1) / (s["256"] - s["128"]), 2),
               tok_s=round(g["tokens_per_s"], 2), misses=z["misses"] - a["misses"], wait_s=round(x["decode_work"]["expert_wait_s"], 2),
               free_before=round(before["free"], 2), least_free=round(min((r["free"] for r in rows), default=0), 2),
               compressions=after["compressions"] - before["compressions"], pageouts=after["pageouts"] - before["pageouts"],
               swapouts=after["swapouts"] - before["swapouts"],
               slots="/".join(str(e.get(k, "-")) for k in ("opened", "most", "now")), after_prompt=(x["elastic_prefill"] or {}).get("now", "-"),
               returned=e.get("segments_returned", "-"), refused=e.get("segments_refused", "-"), settle_ms=round(e.get("settle_ns", 0) / 1e6, 1),
               output=x["output_sha256"][:8])
    print("ELASTIC", time.strftime("%H:%M:%S"), name.name, *(f"{k} {v}" for k, v in row.items()), flush=True)
    print(engine, flush=True)
    return row, rows, ""


def series(rows, every=2):
    """Slots and free memory over time. 0 is the first sample of the decode."""
    start = next((r["time"] for r in rows if r["phase"] == "decode"), rows[0]["time"] if rows else 0)
    print("  SLOTS", *(f"{r['time'] - start:.0f}:{r['slots']}" for r in rows[::every]))
    print("  FREE", *(f"{r['time'] - start:.0f}:{r['free']:.1f}" for r in rows[::every]), flush=True)


def main(src, out, text, *arms):
    native, src, out = load(), Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    want = None
    for i, arm in enumerate(arms):
        row, rows, _ = run(native, src, out, f"{text}{i}-{arm}", text, ARMS[arm], int(os.environ.get("TOKENS", 1024)), 600)
        if not row:
            continue
        series(rows)
        want = want or row["output"]
        if row["output"] != want:
            print("OTHER OUTPUT", row["output"], "not", want, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
