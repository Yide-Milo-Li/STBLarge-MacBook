"""Prefill and decode with the new switches on or off, on one build where they are the default. Fresh process for every run.

final_run.py SRC OUT TEXT SLOTS ARM...   TEXT code, prose, chat or r64. SLOTS 0: the default. ARM: letters of
    N  nothing set, the defaults      O  everything new off: the state of PR 39 before
    W  tiles of 16 positions          8  tiles of 8 positions
    P, D  only the prefill part or only the decode part off
READS_PAUSE: seconds before each run, because the Mac gets slower after some minutes of load
"""
import glob
import json
import os
import re
import subprocess as sp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = "STBL_METAL_PREFILL_"
PREFILL = {P + "DENSE_AHEAD": "0", P + "EXPERTS_AHEAD": "0", P + "READS_AHEAD": "0"}
DECODE = {"STBL_METAL_DECODE_FADE": "0", "STBL_METAL_GUESS_GATE": "0"}
SWITCH = {"N": {}, "O": {**PREFILL, **DECODE}, "P": PREFILL, "D": DECODE, "W": {P + "WIDE": "1"}, "8": {P + "WIDE": "0"}}


def main(src, out, text, slots, *arms):
    import matrix5 as m
    import native10 as n
    import capture
    src, out = Path(src), Path(out)
    probe, script = src / "metal/tests/decode", []
    if text == "r64":
        ids = out / "r64.txt"
        if not ids.exists():
            words = (n.HOME / "prose.txt").read_text().split()
            ids.write_text("\n".join((words * (65280 // len(words) + 1))[:65280]))
        seed, = glob.glob(str(Path.home() / "STBLarge-Evidence/kv-deliver5-ce3e5427-*/runs/seed64/seed"))
        script, shape = [HERE / "long_probe.py", seed, probe], ["--context", 65536, "--prompt", 65280, "--tokens", 256, "--layer-prefill", 0]
    else:
        ids = n.HOME / (text + ".txt")
        if text == "chat":
            ids = out / "chat.txt"
            if not ids.exists():
                capture.chat_ids(src, out)
        count = len(ids.read_text().split())
        script, shape = [probe / "kv_probe.py"], ["--context", 8192, "--prompt", count, "--tokens", 512, "--layer-prefill", n.SPAN]
    want = None
    for i, arm in enumerate(arms):
        time.sleep(float(os.environ.get("READS_PAUSE", 0)))
        env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
        env.update({"STBL_METAL_ROOT": str(src), "STBL_METAL_WAIT_STATS": "1"})
        for c in arm:
            env.update(SWITCH[c])
        name = out / f"{text}{slots}-{i:02d}{arm}"
        argv = [sys.executable, "-B", *script, "--lib", src / "libstbl-metal-qwen4.dylib", "--ckpt", m.CKPT, "--ids", ids, "--drafts", 1,
                "--out", f"{name}.json", "--kv-policy", "resident", "--capacity", slots, *shape]
        with open(f"{name}.log", "w") as log:
            code = sp.run(list(map(str, argv)), env=env, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT).returncode
        log = Path(f"{name}.log").read_text(errors="replace")
        if code:
            print("FINAL", time.strftime("%H:%M:%S"), text, slots, arm, "exit", code, log[-300:].replace("\n", " | "), flush=True)
            continue
        x = json.loads(Path(f"{name}.json").read_text())
        a, z, g = x["experts_prefill"], x["experts_end"], x["generation"]
        want = want or x["output_sha256"]
        s, p = g["through_token_s"], g["through_token_positions"]
        stats = re.findall(r"^\[metal-(?:guess|fade)\] (.*)$", log, re.M)
        print("FINAL", time.strftime("%H:%M:%S"), text, slots, arm, "prefill", round(x["prefill_s"], 3), "tok/s", round(g["tokens_per_s"], 2), "first128", round(p["128"]["retained"] / s["128"], 2), "next128", round((p["256"]["retained"] - p["128"]["retained"]) / (s["256"] - s["128"]), 2),
              "misses", z["misses"] - a["misses"], "wait", round(x["decode_work"]["expert_wait_s"], 2), "s", round(g["seconds"], 2), "rounds", g["rounds"], "verified", g["verified"],
              "GB", round(x["decode_work"]["expert_read_bytes"] / 1e9, 1), "peak", round((x["process_decode"] or {}).get("peak_footprint_bytes", 0) / 2**30, 2),
              "" if x["output_sha256"] == want else "OTHER OUTPUT", x["timing_excluded_by"] or "", "|", "; ".join(stats), flush=True)


main(*sys.argv[1:])
