"""Records decode of four texts with the recorder build, then packs the records.

capture.py run SRC OUT TEXT...   code, prose (4,096 tokens from native10's inputs), chat (short prompts), r64 (the saved 64K session)
capture.py pack OUT              OUT/TEXT.rec -> TEXT.rec.xz, four at a time, and a summary of each
"""
import glob
import json
import os
import subprocess as sp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAT = ("code-c-1",)  # and the next prompts of the file until there are 400 tokens


def chat_ids(src, out):
    import matrix5 as m
    sys.path.insert(0, str(src))
    from run import Tok
    prompts = json.loads((src.parent / "scripts/prompts_train.json").read_text(encoding="utf-8"))
    names = list(prompts)
    words, tok = [], Tok(str(m.CKPT))
    for name in names[names.index(CHAT[0])::2]:
        words += tok.encode("User: " + str(prompts[name]) + "\n\nAssistant:", add_special_tokens=False)
        if len(words) >= 400:
            break
    (out / "chat.txt").write_text("\n".join(map(str, words[:400])))
    return out / "chat.txt"


def run(src, out, *texts):
    import matrix5 as m
    import native10 as n
    src, out = Path(src), Path(out)
    probe = src / "metal/tests/decode"
    for text in texts:
        if text == "r64":
            words = (n.HOME / "prose.txt").read_text().split()
            ids = out / "r64.txt"
            ids.write_text("\n".join((words * (65280 // len(words) + 1))[:65280]))
            seed, = glob.glob(str(Path.home() / "STBLarge-Evidence/kv-deliver5-ce3e5427-*/runs/seed64/seed"))
            script, shape = [HERE / "long_probe.py", seed, probe], ["--context", 65536, "--prompt", 65280, "--tokens", 256, "--layer-prefill", 0, "--capacity", 2778]
        else:
            ids = chat_ids(src, out) if text == "chat" else n.HOME / (text + ".txt")
            script = [probe / "kv_probe.py"]
            count = len(ids.read_text().split()) if text == "chat" else 4096
            shape = ["--context", 8192, "--prompt", count, "--tokens", 1024, "--layer-prefill", n.SPAN, "--capacity", 3600]
        env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
        env.update(STBL_METAL_ROOT=str(src), STBL_METAL_ROUTE_RECORD=str(out / (text + ".rec")), STBL_METAL_WAIT_STATS="1")
        argv = [sys.executable, "-B", *script, "--lib", src / "libstbl-metal-qwen4.dylib", "--ckpt", m.CKPT, "--ids", ids, "--drafts", 1,
                "--out", out / (text + ".json"), "--kv-policy", "resident", *shape]
        with (out / (text + ".log")).open("w") as log:
            code = sp.run(list(map(str, argv)), env=env, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT).returncode
        if code:
            print("RECORD", text, "exit", code, (out / (text + ".log")).read_text(errors="replace")[-400:])
            continue
        x = json.loads((out / (text + ".json")).read_text())
        a, z = x["experts_prefill"], x["experts_end"]
        print("RECORD", text, "tok/s", round(x["generation"]["tokens_per_s"], 2), "misses", z["misses"] - a["misses"], "hits", z["hits"] - a["hits"],
              "wait", round(x["decode_work"]["expert_wait_s"], 2), x["output_sha256"][:16], "excluded", x["timing_excluded_by"], flush=True)


def pack_one(path):
    import lzma
    data = Path(path).read_bytes()
    packed = lzma.compress(data, preset=3)
    Path(path + ".xz").write_bytes(packed)
    text = sp.run([sys.executable, "-B", str(HERE / "route_record.py"), path], capture_output=True, text=True)
    return f"PACK {Path(path).name} {len(data) / 1e6:.1f} -> {len(packed) / 1e6:.1f} MB\n{text.stdout}{text.stderr[-300:]}"


def pack(out):
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(pack_one, sorted(glob.glob(out + "/*.rec"))):
            print(line, flush=True)


if __name__ == "__main__":
    dict(run=run, pack=pack)[sys.argv[1]](*sys.argv[2:])
