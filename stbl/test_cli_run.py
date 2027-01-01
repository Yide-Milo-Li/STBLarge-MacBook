"""stblarge run / serve end to end on stand-ins (no GPU, no weights, no network): the engine library is test_serve.py's FakeLib
(its tokens come from a hash of the whole sequence), the Hugging Face Hub a stand-in package serving a small repo from a local
directory (it logs every request and byte), the copies a stand-in converter of a test model (fakeconv: two steps, an
intermediate one), each command a real `stblarge` process (this file's --child mode puts the stand-ins in and runs cli.py).

usage: test_cli_run.py [CKPT_DIR] [--only GROUP,...] [--list] [--base TREE]
  CKPT_DIR: config.json (model_type qwen4_exp) and the checkpoint's chat_template.jinja (default STBL_QWEN or
            testdata/Qwen3.8-Flash-Next).
  --list prints the groups; --only fetch runs every fetch.*
  pins   every model.json pins the Hugging Face revision the engine was checked with
  fetch  .hub: where a model is found, fetched and converted (A-F); .copies: the free space and a directory that cannot be written:
         the run without the copies and its notice (H-H3), serve while it prepares and without the copies (G)
  chat   the chat in a pseudo-terminal. .keys: line editing, history, several lines, Ctrl+C (P1-P5); .commands: the / commands,
         thinking, /save and /load (P6-P8); .prompts: a long prompt in one piece or several, Ctrl+C while it is read (P12, P13);
         .load: the load's progress, a full context, the setup time (P9-P11)
  pipe   a prompt from stdin, alone and before PROMPT words
  trace  with --base: one prompt (-p) gives the same library calls and output as the tree TREE's cli.py
Each check prints PASS / FAIL, each counter-example caught / NOT CAUGHT; exit 0 only when all pass and all are caught. One
process at a time; each child is single-threaded but for stblarge's progress line.
"""

import argparse
import ctypes
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import pty
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import time
import unittest.mock
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
PY = sys.executable
RESULTS = {"fail": 0, "uncaught": 0}
PIN = "a" * 40          # the revision fakeconv's model.json pins
NEWER = "b" * 40        # a later revision of the stand-in repo
REPO = "test-org/FakeConv"


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    RESULTS["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {detail}", flush=True)
    RESULTS["uncaught"] += not ok


# ---------------------------------------------------------------- the child: stblarge with its stand-ins
class Tracer:
    """Every library call after it returns: its name, integer arguments, token arrays in and out ("addr" for a buffer)."""

    def __init__(self, lib, log):
        self._lib, self._log, self._made = lib, log, {}

    @staticmethod
    def enc(x):
        if isinstance(x, ctypes.Array):
            if x._type_ is ctypes.c_char:
                return "chars"
            return [None if v != v else v for v in x] if x._type_ in (ctypes.c_float, ctypes.c_double) else list(x)
        if hasattr(x, "_obj"):
            return x._obj.value
        if isinstance(x, bool) or x is None:
            return x
        if isinstance(x, int):
            return x if abs(x) < 2 ** 31 else "addr"
        return "f" if isinstance(x, float) else type(x).__name__

    def __getattr__(self, name):
        """One wrapper a function (the engine sets its argtypes on it): an argument its argtypes take as a pointer is "addr",
        whatever its value (an address differs from run to run, and on Linux is often below 2^31)."""
        if name in self._made:
            return self._made[name]
        f = getattr(self._lib, name)

        def call(*a):
            r = f(*a)
            at = getattr(call, "argtypes", None) or ()
            self._log.append([name] + ["addr" if i < len(at) and at[i] is ctypes.c_void_p and isinstance(x, int) else self.enc(x)
                                       for i, x in enumerate(a)] + ["->", self.enc(r)])
            return r
        self._made[name] = call
        return call


def child(tree, argv):
    """`stblarge ARGV` with TREE's cli.py, the engine library and the tokenizer replaced by test_serve.py's stand-ins (this file's
    directory), FAKE_* from the environment: STEP_DELAY / OPEN_DELAY (seconds), SCRIPT (the model's answer), LEAF_EVERY, TRACE
    (a file for the library calls), FREE_GB (what statvfs reports), PREFILL_C (whole seconds each prefill spends in one C call first,
    as the real library's prefill: Python runs no signal handler meanwhile), TOK_DELAY (seconds a tokenizer call takes),
    STDERR_LINE (a line the library writes to file descriptor 2 itself at its third verify forward, as the real one does), OPEN_FAIL (stbl_open writes a line to descriptor 2,
    then fails with this text)."""
    off = time.time() - time.monotonic()
    time.time = lambda: off + time.monotonic()  # serve's seconds: a system clock set meanwhile (a virtual machine's) is not in them
    sys.path.insert(0, os.path.join(tree, "stbl"))
    import serve  # noqa: F401  (TREE's, before test_serve puts its own directory first)
    import cli
    import chat_cli  # noqa: F401  (TREE's too)
    if hasattr(cli, "backends"):  # (a --base tree can be older) the stand-in is a CUDA library: on macOS --lib would pick Metal
        cli.backends.SYSTEM = "Linux"
    spec = importlib.util.spec_from_file_location("test_serve", os.path.join(HERE, "test_serve.py"))
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    model = ts.Model()
    if os.environ.get("FAKE_SCRIPT"):
        model.script = ts.FakeTok().encode(os.environ["FAKE_SCRIPT"]) + [ts.EOS]
    lib = ts.FakeLib(model)
    lib.step_delay = float(os.environ.get("FAKE_STEP_DELAY") or 0)
    lib.leaf_every = int(os.environ.get("FAKE_LEAF_EVERY") or 2)
    if os.environ.get("FAKE_PREFILL_C"):
        secs, real_prefill, libc = int(os.environ["FAKE_PREFILL_C"]), lib.stbl_prefill, ctypes.CDLL(None)

        def prefill_c(*a):
            """One C call of secs seconds that no signal cuts short, whatever the machine's load: pthread_join on a thread that
            sleep()s (SIGINT blocked in that thread, so the key reaches this one, which keeps waiting in C). FAKE_PREFILL_MARK: a
            line appended to that file as the call starts (the test sends its key into the call, not before it)."""
            if os.environ.get("FAKE_PREFILL_MARK"):
                with open(os.environ["FAKE_PREFILL_MARK"], "a") as f:
                    f.write("call\n")
            tid = ctypes.c_void_p()
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
            try:
                libc.pthread_create(ctypes.byref(tid), None, ctypes.cast(libc.sleep, ctypes.c_void_p), ctypes.c_void_p(secs))
            finally:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
            libc.pthread_join(tid, None)
            return real_prefill(*a)
        lib.stbl_prefill = prefill_c
    if os.environ.get("FAKE_STDERR_LINE"):
        real_step, k = lib.stbl_step_n, [0]

        def step(*a):
            k[0] += 1
            if k[0] == 3:
                os.write(2, (os.environ["FAKE_STDERR_LINE"] + "\n").encode())
            return real_step(*a)
        lib.stbl_step_n = step
    if os.environ.get("FAKE_OPEN_FAIL"):
        def bad_open(path, ctx, x, err, n):
            os.write(2, b"stbl: reading the checkpoint's index\n")
            err.value = os.environ["FAKE_OPEN_FAIL"].encode()
            return 0
        lib.stbl_open = bad_open
    if os.environ.get("FAKE_ENV_OUT"):  # the copies' switches as the library opens (a JSON object in that file)
        env_open = lib.stbl_open

        def open_env(*a):
            json.dump({k: v for k, v in os.environ.items() if k.startswith("STBL_FAKE")}, open(os.environ["FAKE_ENV_OUT"], "w"))
            return env_open(*a)
        lib.stbl_open = open_env
    if os.environ.get("FAKE_OPEN_DELAY"):
        real_open = lib.stbl_open
        lib.stbl_open = lambda *a: (time.sleep(float(os.environ["FAKE_OPEN_DELAY"])), real_open(*a))[1]
    log = []
    proxy = ts.LibProxy(lib)
    work = tempfile.mkdtemp(prefix="stbl-fake-lib-")
    so = os.path.join(work, "libstbl.so")
    open(so, "wb").write(b"fake")
    real = ctypes.CDLL
    if os.environ.get("FAKE_MEMLOCK_SOFT"):  # a locked-memory soft limit below the hard one (FAKE_MEMLOCK_HARD_TOO: the hard one too)
        import resource
        v = int(os.environ["FAKE_MEMLOCK_SOFT"])
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (v, v if os.environ.get("FAKE_MEMLOCK_HARD_TOO") else resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]))

    def cdll(name, *a, **k):
        if name != so:
            return real(name, *a, **k)
        if os.environ.get("FAKE_MEMLOCK_OUT"):  # the limits as the engine library opens (each time it is opened)
            import resource
            with open(os.environ["FAKE_MEMLOCK_OUT"], "a") as f:
                f.write(json.dumps(resource.getrlimit(resource.RLIMIT_MEMLOCK)) + "\n")
        return Tracer(proxy, log) if os.environ.get("FAKE_TRACE") else proxy
    ctypes.CDLL = cdll
    serve.Tok = lambda ck: ts.FakeTok()
    if os.environ.get("FAKE_TOK_DELAY"):
        real_encode = ts.FakeTok.encode
        ts.FakeTok.encode = lambda *a, **k: (time.sleep(float(os.environ["FAKE_TOK_DELAY"])), real_encode(*a, **k))[1]
    if os.environ.get("FAKE_FREE_GB"):
        st = os.statvfs
        gb = float(os.environ["FAKE_FREE_GB"])
        os.statvfs = lambda p: type("SV", (), {"f_bavail": int(gb * 1e9 / 4096), "f_frsize": 4096, "f_bsize": 4096})() if os.path.exists(p) else st(p)
    if os.environ.get("FAKE_TRACE"):
        import atexit
        atexit.register(lambda: json.dump(log, open(os.environ["FAKE_TRACE"], "w")))
    broken = os.environ.get("FAKE_BROKEN", "")  # counter-examples: one rule of cli.py / chat_cli.py turned off
    import chat_cli
    if broken == "copy_state":  # a copy counts as made once its directory is there (no manifest needed)
        cli.copy_state = lambda step, ck: ("done", "") if os.path.isdir(ck + step["copy"]) else ("to do", "")
    elif broken == "older":  # a copy's older copies (model.json "older") not looked for
        cli.older_copy = lambda step, ck: None
    elif broken == "missing_files":  # a checkpoint counts as whole whatever it lacks
        cli.missing_files = lambda d: []
    elif broken == "blocked":  # copies made whatever the free space and the directory
        cli.blocked = lambda *a, **k: None
    elif broken == "no_switch_off":  # a copy not to be read left on for the load
        cli.switch_off = lambda steps: None
    elif broken == "lock":  # another process's lock not looked at
        cli.try_lock = lambda ck: os.open(ck, os.O_RDONLY)
    elif broken == "locate":  # nothing is looked for where it already is
        cli.locate = lambda m, r: (None, [cli.repo_cache(m)], [])
    elif broken == "stop":  # Ctrl+C stops the display only
        chat_cli.Stop.alive = lambda self: True
    elif broken == "name":  # the chat names the model by its directory
        real_run = chat_cli.run
        chat_cli.run = lambda srv, eng, ck, *a: (setattr(srv, "MODEL", os.path.basename(ck.rstrip("/"))), real_run(srv, eng, ck, *a))[1]
    elif broken == "memlock":  # the locked-memory limit left as it was
        import run
        run.raise_memlock = lambda: None
    elif broken == "stop_key":  # the key's time taken when Python's handler runs, not when the signal arrives
        chat_cli.Stop.watch = lambda self: None
    elif broken == "quiet":  # the engine's descriptor 2 left on the terminal
        chat_cli.Quiet.start = lambda self: False
    elif broken == "extra_call":  # one library call more (the position asked as a prompt is rendered)
        real_enc = serve.Engine.enc
        serve.Engine.enc = lambda self, msgs, think: (self.lib.stbl_pos(self.m), real_enc(self, msgs, think))[1]
    elif broken == "chunk_default":  # a prompt in pieces where --prefill-chunk-s is not given
        argv = [*argv, "--prefill-chunk-s", "3"]
    elif broken == "waits":  # nothing said while the prompt is read
        chat_cli.Stop.waits = property(lambda self: lambda: False, lambda self, v: None)
    elif broken == "load":  # /load keeps the messages, not the engine state
        real_load = chat_cli.Chat.load
        chat_cli.Chat.load = lambda self, name: (real_load(self, name), self.eng.drop(self.sid))[0]
    elif broken == "load_again":  # the load's seconds after every answer
        chat_cli.Chat.load_s = property(lambda self: self.a.load_s, lambda self, v: None)
    elif broken == "setup_note":  # words after the setup time
        real_stats = chat_cli.Chat.stats
        chat_cli.Chat.stats = lambda self, *a: real_stats(self, *a).replace(" s; ", " s (not counted in the speeds); ", 1)
    elif broken in ("load_counted", "setup_left_out", "setup_twice"):  # the load's seconds in the prefill's; the request's own left out / twice
        real_stats = chat_cli.Chat.stats
        bad = {"load_counted": lambda self, st: {"prefill_s": st["prefill_s"] + self.a.load_s}, "setup_left_out": lambda self, st: {"setup_s": 0.0},
               "setup_twice": lambda self, st: {"setup_s": 2 * st["setup_s"]}}[broken]
        chat_cli.Chat.stats = lambda self, st, *a: real_stats(self, {**st, **bad(self, st)}, *a)
    if argv and argv[0] in ("run", "serve") and "--lib" not in argv:
        argv = [*argv, "--lib", so]
    sys.argv = ["stblarge", *argv]
    cli.main()


# ---------------------------------------------------------------- stand-in Hub, stand-in converter, test model
STUB_HUB = r'''
"""A stand-in huggingface_hub: the repo in STUB_REMOTE (a directory of files, its revision STUB_REMOTE_REV) downloaded into
the cache layout (blobs, snapshots, refs) in chunks, a stopped one resumed from its .incomplete part; STUB_LOG gets a JSON line
per request (kind, repo, bytes sent)."""
import hashlib, json, os, time
from . import errors

def _cache():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    return os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")

def _log(kind, repo, n=0):
    with open(os.environ["STUB_LOG"], "a") as f:
        f.write(json.dumps({"kind": kind, "repo": repo, "bytes": n}) + "\n")

def _offline():
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("HF_ENDPOINT", "").endswith(":9"):
        raise errors.LocalEntryNotFoundError("offline or unreachable")

def _remote(repo):
    if repo != os.environ.get("STUB_REPO"):
        raise errors.RepositoryNotFoundError(repo)
    return os.environ["STUB_REMOTE"]

def _fetch(repo, name, rev):
    src = os.path.join(_remote(repo), name)
    data_len = os.path.getsize(src)
    base = os.path.join(_cache(), "models--" + repo.replace("/", "--"))
    blob = os.path.join(base, "blobs", hashlib.sha256(open(src, "rb").read()).hexdigest())
    snap = os.path.join(base, "snapshots", rev, name)
    os.makedirs(os.path.dirname(blob), exist_ok=True)
    os.makedirs(os.path.dirname(snap), exist_ok=True)
    sent = 0
    if not os.path.isfile(blob):
        part = blob + ".incomplete"
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        with open(src, "rb") as s, open(part, "ab") as d:
            s.seek(have)
            while True:
                chunk = s.read(int(os.environ.get("STUB_CHUNK", "65536")))
                if not chunk:
                    break
                d.write(chunk)
                d.flush()
                sent += len(chunk)
                time.sleep(float(os.environ.get("STUB_CHUNK_DELAY", "0")))
        os.replace(part, blob)
    if not os.path.lexists(snap):
        os.symlink(os.path.relpath(blob, os.path.dirname(snap)), snap)
    return snap, sent

def snapshot_download(repo_id, revision=None, local_files_only=False, **kw):
    _offline()
    rev = revision or os.environ["STUB_REMOTE_REV"]
    _remote(repo_id)
    if revision and revision not in (os.environ["STUB_REMOTE_REV"], os.environ.get("STUB_PIN", "")):
        raise errors.RevisionNotFoundError(revision)
    base = os.path.join(_cache(), "models--" + repo_id.replace("/", "--"))
    total = 0
    try:
        for root, _, files in os.walk(_remote(repo_id)):
            for f in sorted(files):
                name = os.path.relpath(os.path.join(root, f), _remote(repo_id))
                _, n = _fetch(repo_id, name, rev)
                total += n
    finally:
        _log("snapshot_download", repo_id, total)
    os.makedirs(os.path.join(base, "refs"), exist_ok=True)
    if not revision:
        open(os.path.join(base, "refs", "main"), "w").write(rev)
    return os.path.join(base, "snapshots", rev)

def hf_hub_download(repo_id, filename, revision=None, **kw):
    _offline()
    snap, n = _fetch(repo_id, filename, revision or os.environ["STUB_REMOTE_REV"])
    _log("hf_hub_download", repo_id, n)
    return snap

class _S:
    def __init__(self, size):
        self.size = size

class _Info:
    def __init__(self, sizes, sha):
        self.siblings, self.sha = [_S(n) for n in sizes], sha

class HfApi:
    def model_info(self, repo_id, revision=None, files_metadata=False, **kw):
        _offline()
        r = _remote(repo_id)
        _log("model_info", repo_id)
        sizes = [os.path.getsize(os.path.join(root, f)) for root, _, fs in os.walk(r) for f in fs]
        return _Info(sizes, os.environ["STUB_REMOTE_REV"])
'''
STUB_ERRORS = '''
class HfHubHTTPError(OSError): pass
class RepositoryNotFoundError(HfHubHTTPError): pass
class GatedRepoError(RepositoryNotFoundError): pass
class RevisionNotFoundError(HfHubHTTPError): pass
class EntryNotFoundError(Exception): pass
class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError): pass
class HFValidationError(ValueError): pass
'''
FAKE_CONVERT = r'''
"""fake_convert.py KIND SRC OUT: a stand-in converter with the real ones' contract (convert_common.h, f12conv.cpp): each "layer"
(a file of SRC: the checkpoint's shards, or the intermediate copy's layers) written as Lnn.part, renamed, recorded in
progress.tsv; a rerun goes on after progress.tsv's last layer; the manifest last (its format line and the checkpoint's shard
sizes). FAKE_CONV_LOG gets a line per run (kind, layers skipped, layers made); FAKE_CONV_DELAY seconds between layers."""
import hashlib, json, os, sys, time
kind, src, out = sys.argv[1:4]
ckpt = src if kind == "mid" else src[:-len(".mid")]
os.makedirs(out, exist_ok=True)
idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(idx.values()))
inputs = [os.path.join(ckpt, s) for s in shards] if kind == "mid" else [os.path.join(src, f"L{i:02d}") for i in range(len(shards))]
prog = os.path.join(out, "progress.tsv")
done = len(open(prog).read().splitlines()) if os.path.isfile(prog) else 0
made = 0
for i, p in enumerate(inputs):
    if i < done:
        continue
    data = open(p, "rb").read()
    body = hashlib.sha256(kind.encode() + data).digest() * (len(data) // 32 + 1)
    part = os.path.join(out, f"L{i:02d}.part")
    with open(part, "wb") as f:
        f.write(body[:len(data)])
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, os.path.join(out, f"L{i:02d}"))
    with open(prog, "a") as f:
        f.write(f"{i}\n")
    made += 1
    time.sleep(float(os.environ.get("FAKE_CONV_DELAY", "0")))
with open(os.environ["FAKE_CONV_LOG"], "a") as f:
    f.write(json.dumps({"kind": kind, "skipped": done, "made": made}) + "\n")
with open(os.path.join(out, kind + ".manifest.part"), "w") as f:
    f.write(f"fake-{kind} 1\n" + "".join(f"shard {s} {os.path.getsize(os.path.join(ckpt, s))}\n" for s in shards))
os.replace(os.path.join(out, kind + ".manifest.part"), os.path.join(out, kind + ".manifest"))
'''


def fake_model_json(gb):
    return {"architecture": "FakeConvForCausalLM", "dir": "~/models/FakeConv", "repo": REPO, "revision": PIN, "download": "about 0 GB",
            "convert": [
                {"name": "mid", "copy": ".mid", "done": "mid.manifest", "format": "fake-mid 1", "until": "fin", "gb": gb, "need_gb": 2 * gb,
                 "run": ["{python}", "-B", "{stbl}/fake_convert.py", "mid", "{ckpt}", "{ckpt}.mid"]},
                {"name": "fin", "copy": ".fin", "done": "fin.manifest", "format": "fake-fin 1", "switch": "STBL_FAKE_FIN", "gb": gb,
                 "need_gb": 2 * gb, "run": ["{python}", "-B", "{stbl}/fake_convert.py", "fin", "{ckpt}.mid", "{ckpt}.fin"],
                 "older": [{"name": "old", "copy": ".old", "done": "old.manifest"}]}]}


class World:
    """One test's world: a tree (this tree's Python, plus the test model), a HOME, a stand-in Hub serving the repo, logs."""

    def __init__(self, root, ckpt, name, shard_kb=192, seed=None):
        self.root = os.path.join(root, name)
        self.tree, self.home = os.path.join(self.root, "tree"), os.path.join(self.root, "home")
        src = os.path.dirname(HERE)
        stbl = os.path.join(self.tree, "stbl")
        os.makedirs(stbl)
        for f in os.listdir(HERE):
            if f.endswith(".py"):
                shutil.copy(os.path.join(HERE, f), stbl)
        for t in os.listdir(os.path.join(HERE, "models")):
            d = os.path.join(HERE, "models", t)
            if os.path.isfile(os.path.join(d, "model.json")):
                os.makedirs(os.path.join(stbl, "models", t))
                for f in ("model.json", "chat.py", "tools.py"):
                    shutil.copy(os.path.join(d, f), os.path.join(stbl, "models", t))
        fk = os.path.join(stbl, "models", "fakeconv")
        os.makedirs(fk)
        for f in ("chat.py", "tools.py"):
            shutil.copy(os.path.join(HERE, "models", "qwen4_exp", f), fk)
        self.shard = shard_kb * 1024
        json.dump(fake_model_json(3 * self.shard / 1e9), open(os.path.join(fk, "model.json"), "w"))
        open(os.path.join(stbl, "fake_convert.py"), "w").write(FAKE_CONVERT)
        hub = os.path.join(self.root, "stub", "huggingface_hub")
        os.makedirs(hub)
        open(os.path.join(hub, "__init__.py"), "w").write(STUB_HUB)
        open(os.path.join(hub, "errors.py"), "w").write(STUB_ERRORS)
        self.remote = os.path.join(self.root, "remote")
        os.makedirs(self.remote)
        rng = __import__("random").Random(seed or name)
        json.dump({"model_type": "fakeconv"}, open(os.path.join(self.remote, "config.json"), "w"))
        shutil.copy(os.path.join(ckpt, "chat_template.jinja"), self.remote)
        open(os.path.join(self.remote, "tokenizer.json"), "w").write("{}")
        shards = [f"model-0000{i + 1}-of-00003.safetensors" for i in range(3)]
        json.dump({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}, open(os.path.join(self.remote, "model.safetensors.index.json"), "w"))
        for s in shards:
            open(os.path.join(self.remote, s), "wb").write(bytes(rng.getrandbits(8) for _ in range(self.shard)))
        self.logs = os.path.join(self.root, "logs")
        os.makedirs(self.logs)
        self.n = 0

    def env(self, **kw):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "STUB_", "FAKE_", "XDG_"))}
        e.update({"HOME": self.home, "PYTHONPATH": os.path.join(self.root, "stub"),
                  "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "STUB_REMOTE": self.remote, "STUB_REPO": REPO,
                  "STUB_REMOTE_REV": PIN, "STUB_PIN": PIN, "STUB_LOG": os.path.join(self.logs, "hub.jsonl"),
                  "FAKE_CONV_LOG": os.path.join(self.logs, "conv.jsonl"), "TERM": "xterm"})
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def counts(self):
        """(download requests, bytes downloaded, converter runs, metadata requests) so far; reset()."""
        def lines(f):
            p = os.path.join(self.logs, f)
            return [json.loads(x) for x in open(p).read().splitlines()] if os.path.isfile(p) else []
        hub, conv = lines("hub.jsonl"), lines("conv.jsonl")
        dl = [x for x in hub if x["kind"] in ("snapshot_download", "hf_hub_download")]
        return len(dl), sum(x["bytes"] for x in dl), len(conv), sum(x["kind"] == "model_info" for x in hub), conv

    def reset(self):
        for f in ("hub.jsonl", "conv.jsonl"):
            p = os.path.join(self.logs, f)
            if os.path.isfile(p):
                os.replace(p, p + f".{time.monotonic_ns()}")  # kept, out of the way

    def run(self, args, timeout=120, stdin=b"", interrupt=None, **env):
        """A child stblarge (pipes); interrupt: a function, SIGINT to its PID once it is true."""
        p = subprocess.Popen(["nice", "-n", "15", PY, THIS, "--child", self.tree, *args], env=self.env(**env), cwd=self.root,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if interrupt:
            os.set_blocking(p.stderr.fileno(), False)
            p.stdin.close()
            p.stdin = None  # (communicate() flushes a stdin it still has: Python before 3.13 raises on a closed one)
            err, t0 = b"", time.monotonic()
            while time.monotonic() - t0 < timeout and not interrupt() and p.poll() is None:
                select.select([p.stderr], [], [], 0.05)
                err += p.stderr.read() or b""
            p.send_signal(signal.SIGINT)  # its own PID (nice execs python in place)
            out, e2 = p.communicate(timeout=timeout)
            return p.returncode, out.decode(), (err + e2).decode()
        try:
            out, err = p.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            err += b"\n(timed out)"
        return p.returncode, out.decode(), err.decode()


def tree_bytes(d):
    """{relative path: sha256} of the files under d (links followed)."""
    res = {}
    for root, _, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            if not f.endswith((".log", ".part", ".incomplete")):
                res[os.path.relpath(p, d)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return res


def check_fetch_hub(ckpt, root):
    cache = lambda w: os.path.join(w.home, ".cache", "huggingface", "hub")  # noqa: E731
    snap = lambda w, rev=PIN: os.path.join(cache(w), "models--test-org--FakeConv", "snapshots", rev)  # noqa: E731
    P = ["-p", "hi", "-n", "12"]

    # A1: nothing here: one download, both copies, an answer; the same command again: no download, no conversion, no request
    w = World(root, ckpt, "a1")
    rc, out, err = w.run(["run", REPO, *P])
    dl, nb, cv, mi, _ = w.counts()
    total = sum(os.path.getsize(os.path.join(w.remote, f)) for f in os.listdir(w.remote))
    say("A1.first_run", rc == 0 and dl == 1 and nb == total and cv == 2 and out.strip() != "",
        f"rc {rc}, downloads {dl}, bytes {nb} of {total}, converter runs {cv}, answer {out.strip()[:20]!r}; {err.strip().splitlines()[-1:]}")
    say("A1.says_size_and_place", re.search(r"fetching test-org/FakeConv .* into .*hub, revision aaaaaaa", err) is not None
        and "making its copies now" in err, "")
    ref_fin = tree_bytes(snap(w) + ".fin")
    w.reset()
    rc, out2, err = w.run(["run", REPO, *P])
    dl, nb, cv, mi, _ = w.counts()
    say("A1.again_nothing_redone", rc == 0 and (dl, nb, cv, mi) == (0, 0, 0, 0) and out2 == out
        and "nothing to download" in err and "its copies are made" in err, f"rc {rc}, downloads {dl}, bytes {nb}, converter runs {cv}, metadata {mi}")
    w.reset()
    w.run(["run", REPO, *P], FAKE_BROKEN="locate")
    dl, nb, cv, mi, _ = w.counts()
    caught("A1.without_the_lookup", dl + mi > 0, f"downloads {dl}, metadata requests {mi}")
    # A1: the chat names the model by its repo; /show info gives the snapshot directory (named by its revision) on its path line
    for broken in ("", "name"):
        t = Term(w.tree, ["run", REPO, "-n", "12"], w.env(FAKE_BROKEN=broken))
        m = t.expect(r"stblarge: (\S+): send a message", 30)
        named = m is not None and m[1] == REPO
        t.send("/show info\r")
        m = t.expect(r"model +(\S+) \([^)]*\)\s+path +(\S+)\s", 10)
        info = m is not None and m.groups() == (REPO, snap(w))
        t.send("/bye\r")
        rc = t.wait()
        if broken:
            caught("A1.chat_named_by_directory", not (named and info), f"named {named}, /info {info}")
        else:
            say("A1.chat_named_by_repo", named and info and rc == 0, f"named {named}, /info {info}, rc {rc}")
    # A2: the intermediate copy moved away (deleted, as README allows): still nothing redone
    os.replace(snap(w) + ".mid", os.path.join(w.root, "mid-moved-away"))
    w.reset()
    rc, out3, err = w.run(["run", REPO, *P])
    dl, nb, cv, mi, _ = w.counts()
    say("A2.intermediate_gone_nothing_redone", rc == 0 and (dl, nb, cv, mi) == (0, 0, 0, 0) and out3 == out, f"rc {rc}, {dl} {nb} {cv} {mi}")
    w.reset()
    rc, o, err = w.run(["list"])
    say("A2.list_ready", rc == 0 and "ready   yes" in o and "fin " in o, o.strip().replace("\n", " | ")[:200])

    # A3: in a terminal: the download and each copy on one line rewritten in place (GB so far of all, rate, time left); the
    # converters' own output into a log beside the copy
    w = World(root, ckpt, "a3", shard_kb=384)
    t = Term(w.tree, ["run", REPO, *P], w.env(STUB_CHUNK="16384", STUB_CHUNK_DELAY="0.05", FAKE_CONV_DELAY="1.2"))
    seen = [t.expect(r"downloading test-org/FakeConv: [\d.]+ of [\d.]+ GB, \d+ MB/s, about \d+ s left", 30) is not None,
            t.expect(r"copy 1 of 2 \(mid\): [\d.]+ of [\d.]+ GB", 30) is not None, t.expect(r"mid made: [\d.]+ GB in ", 30) is not None,
            t.expect(r"copy 2 of 2 \(fin\)", 30) is not None, t.expect(r"fin made", 30) is not None]
    rc = t.wait(60)
    logs = [os.path.isfile(snap(w) + c + ".log") for c in (".mid", ".fin")]
    say("A3.terminal_progress", all(seen) and all(logs) and rc == 0 and t.raw.count("\n") < 20,
        f"lines seen {seen}, converter logs {logs}, rc {rc}, {t.raw.count(chr(10))} lines on the screen")

    # B: downloaded by hand to a directory: given as such, nothing fetched; as the model's own directory: found by repo id
    w = World(root, ckpt, "b")
    mine = os.path.join(w.root, "my-download", "FakeConv")
    shutil.copytree(w.remote, mine)
    rc, out_b, err = w.run(["run", mine, *P])
    dl, nb, cv, mi, _ = w.counts()
    say("B.local_dir", rc == 0 and dl == 0 and mi == 0 and cv == 2 and out_b == out, f"rc {rc}, downloads {dl}, converter runs {cv}")
    own = os.path.join(w.home, "models", "FakeConv")
    shutil.copytree(w.remote, own)
    w.reset()
    rc, o, err = w.run(["run", REPO, *P])
    dl, nb, cv, mi, _ = w.counts()
    say("B.models_dir_by_repo_id", rc == 0 and (dl, mi) == (0, 0) and cv == 2 and f"at {own} (the model's directory" in err,
        f"rc {rc}, downloads {dl}, converter runs {cv}; {[x for x in err.splitlines() if 'local copy' in x][:1]}")
    w.reset()
    rc, o, err = w.run(["run", REPO, *P], HF_HUB_CACHE=os.path.join(w.root, "empty-hub"), HF_HUB_OFFLINE="1")
    dl, nb, cv, mi, _ = w.counts()
    say("B.offline_finds_it", rc == 0 and (dl, nb, cv, mi) == (0, 0, 0, 0), f"rc {rc}")

    # C: the cache under another HF_HOME (another user, a service): found there and said
    w = World(root, ckpt, "c")
    other = os.path.join(w.root, "service-hf-home")
    rc, o, err = w.run(["run", REPO, *P], HF_HOME=other)
    w.reset()
    rc, o, err = w.run(["run", REPO, *P], HF_HOME=other)
    dl, nb, cv, mi, _ = w.counts()
    say("C.hf_home_elsewhere", rc == 0 and (dl, nb, cv, mi) == (0, 0, 0, 0) and os.path.join(other, "hub") in err,
        [x for x in err.splitlines() if "local copy" in x][:1])
    w.reset()
    rc, o, err = w.run(["run", REPO, *P], HF_HUB_OFFLINE="1")  # the default HOME cache: not there
    say("C.not_there_says_where_looked", rc != 0 and re.search(r"is not here \(\S*FakeConv, \S*models--test-org--FakeConv\), and "
                                                            r"HF_HUB_OFFLINE is set", err) is not None and "give that directory" in err
        and w.counts()[0] == 0, err.strip().splitlines()[-1][:200])

    # D: a newer upstream revision: nothing pulled while the pinned one is here; a download says it; only another revision
    # here (not the pinned one): used, said, not downloaded again
    w = World(root, ckpt, "d")
    rc, o, err = w.run(["run", REPO, *P])
    w.reset()
    rc, o, err = w.run(["run", REPO, *P], STUB_REMOTE_REV=NEWER)
    dl, nb, cv, mi, _ = w.counts()
    say("D.newer_upstream_not_pulled", rc == 0 and (dl, nb, cv, mi) == (0, 0, 0, 0), f"rc {rc}, {dl} {nb} {cv} {mi}")
    w2 = World(root, ckpt, "d2")
    rc, o, err = w2.run(["run", REPO, *P], STUB_REMOTE_REV=NEWER)
    say("D.download_says_newer", rc == 0 and "the Hub has a newer revision (bbbbbbb)" in err and os.path.isdir(snap(w2)),
        [x for x in err.splitlines() if "newer" in x][:1])
    w3 = World(root, ckpt, "d3")
    rc, o, err = w3.run(["run", REPO, "--revision", NEWER, *P], STUB_REMOTE_REV=NEWER)  # only the newer revision here
    w3.reset()
    rc, o, err = w3.run(["run", REPO, *P], STUB_REMOTE_REV=NEWER)
    dl, nb, cv, mi, _ = w3.counts()
    say("D.other_revision_here_used", rc == 0 and (dl, nb, mi) == (0, 0, 0) and "not the aaaaaaa this engine was checked with" in err,
        f"rc {rc}, downloads {dl}, converter runs {cv}")

    # E: a download stopped part of the way: the rerun fetches the rest only, the files are the source's bytes; a half copy is
    # not taken as made; a stopped conversion goes on with the layers it had not made; the copies equal a run in one go
    w = World(root, ckpt, "e", shard_kb=384)
    blobs = os.path.join(cache(w), "models--test-org--FakeConv", "blobs")  # (with 4 files: the second shard has begun)
    rc, o, err = w.run(["run", REPO, *P], interrupt=lambda: os.path.isdir(blobs) and len(os.listdir(blobs)) > 3, STUB_CHUNK="16384", STUB_CHUNK_DELAY="0.05")
    part = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(cache(w)) for f in fs if not os.path.islink(os.path.join(r, f)))
    say("E.download_stopped", rc == 130 and "fetch the rest" in err and 0 < part < total * 2, f"rc {rc}, {part} bytes kept")
    rc, o, err = w.run(["run", REPO, *P], HF_HUB_OFFLINE="1")
    say("E.part_not_taken_as_whole", rc != 0 and "is only partly here" in err, err.strip().splitlines()[-1][:120] if err.strip() else "")
    rc, o, err = w.run(["run", REPO, *P], FAKE_BROKEN="missing_files", HF_HUB_OFFLINE="1", FAKE_FREE_GB="0.0000001")  # (no room: no copy)
    caught("E.part_taken_as_whole_without_the_check", "is only partly here" not in err, f"rc {rc}")
    w.reset()
    made = os.path.join(snap(w) + ".mid", "progress.tsv")  # (a line for each layer)
    rc, o, err = w.run(["run", REPO, *P], interrupt=lambda: os.path.isfile(made) and os.path.getsize(made) > 0, FAKE_CONV_DELAY="1")
    dl, nb, cv, mi, conv = w.counts()
    total_e = sum(os.path.getsize(os.path.join(w.remote, f)) for f in os.listdir(w.remote))
    say("E.download_resumed", dl == 1 and 0 < nb < total_e and nb + part >= total_e and tree_bytes(snap(w)) == tree_bytes(w.remote),
        f"second download {nb} bytes (of {total_e}; {part} kept before), snapshot equals the source {tree_bytes(snap(w)) == tree_bytes(w.remote)}")
    half = os.path.isdir(snap(w) + ".mid") and not os.path.isfile(os.path.join(snap(w) + ".mid", "mid.manifest"))
    say("E.conversion_stopped_half_copy_not_made", rc == 130 and half, f"rc {rc}, a half copy without its manifest {half}")
    w.reset()
    w.run(["run", REPO, *P], FAKE_BROKEN="copy_state", STBL_FAKE_FIN="0", HF_HUB_OFFLINE="1")  # fin pointed elsewhere: mid alone
    caught("E.half_copy_taken_as_made_without_the_manifest_rule", w.counts()[2] == 0, f"converter runs {w.counts()[2]}")
    w.reset()
    rc, o, err = w.run(["run", REPO, *P])
    dl, nb, cv, mi, conv = w.counts()
    skipped = conv[0]["skipped"] if conv else -1
    ref = World(root, ckpt, "e-ref", shard_kb=384, seed="e")  # the same repo, made in one go
    rc2, o2, _ = ref.run(["run", REPO, *P])
    same = tree_bytes(snap(w) + ".fin") == tree_bytes(snap(ref) + ".fin") and tree_bytes(snap(w) + ".mid") == tree_bytes(snap(ref) + ".mid")
    say("E.conversion_resumed_same_bytes", rc == 0 and dl == 0 and skipped > 0 and same and o == o2,
        f"rc {rc}, downloads {dl}, layers skipped by the rerun {skipped}, copies equal a run in one go {same}")

    # F: offline with every file here: no request at all
    w = World(root, ckpt, "f")
    rc, o, err = w.run(["run", REPO, *P])
    w.reset()
    for env, name in (({"HF_HUB_OFFLINE": "1"}, "HF_HUB_OFFLINE"), ({"HF_ENDPOINT": "http://127.0.0.1:9"}, "unreachable")):
        rc, o, err = w.run(["run", REPO, *P], **env)
        dl, nb, cv, mi, _ = w.counts()
        say(f"F.offline_{name}", rc == 0 and (dl, nb, cv, mi) == (0, 0, 0, 0), f"rc {rc}, requests {dl + mi}")


def check_fetch_copies(ckpt, root):
    P = ["-p", "hi", "-n", "12"]

    # H: not enough free space: said before any download or conversion, with how much is short
    w = World(root, ckpt, "h")
    rc, o, err = w.run(["run", REPO, *P], FAKE_FREE_GB="0.0000001")
    dl, nb, cv, mi, _ = w.counts()
    say("H.space_before_download", rc != 0 and dl == 0 and cv == 0 and re.search(r"GB short", err) is not None, err.strip().splitlines()[-1][:160])
    mine = os.path.join(w.root, "dl", "FakeConv")
    shutil.copytree(w.remote, mine)
    notice = "this run is slower than with the converted copies"
    for k in (1, 2):  # the notice at each start
        rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="0.0000001")
        say(f"H.space_short_runs_without_copies_{k}", rc == 0 and o.strip() != "" and w.counts()[2] == 0 and notice in err
            and "these are not read this time" in err and "GB short" in err and "free about 1 GB there, then run the same command again" in err,
            f"rc {rc}; {[x for x in err.splitlines() if 'short' in x][:1]}")
    # an older copy made in the final copy's place (model.json "older"): both messages name it as what the load reads meanwhile;
    # one that does not fit this checkpoint is not named
    old = os.path.join(mine + ".old", "old.manifest")
    os.makedirs(os.path.dirname(old))
    shards = sorted(s for s in os.listdir(mine) if s.endswith(".safetensors"))
    fits, other = ("fake-old 1\n" + "".join(f"shard {s} {os.path.getsize(os.path.join(mine, s)) + d}\n" for s in shards) for d in (0, 1))
    open(old, "w").write(fits)
    meanwhile = r"runs from the older copy \S*FakeConv\.old"
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="0.0000001")
    say("H.short_names_the_older_copy", rc == 0 and re.search("It " + meanwhile + " instead", err) is not None, f"rc {rc}")
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="0.0000001", FAKE_BROKEN="older")
    caught("H.older_copy_not_looked_for", "It runs from the checkpoint's own weights instead" in err, f"rc {rc}")
    open(old, "w").write(other)
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="0.0000001")
    say("H.older_copy_not_fitting_not_named", rc == 0 and "It runs from the checkpoint's own weights instead" in err, f"rc {rc}")
    open(old, "w").write(fits)
    # once the copy is made, the older one is said to be deletable: by the conversion and by stblarge list (not before)
    rc, o, err = w.run(["list"], STBL_OFFICIAL=mine)
    before = "can be deleted" in o
    rc, o, err = w.run(["run", mine, *P])
    gone = re.search(r"\S*FakeConv\.old \(old, [0-9.]+ GB\) is no longer read \(the engine reads \S*FakeConv\.fin\): it can be deleted", err)
    rc2, o2, _ = w.run(["list"], STBL_OFFICIAL=mine)
    say("H.older_copy_deletable_once_made", rc == 0 and gone is not None and rc2 == 0 and re.search(r"can be deleted: .*FakeConv\.old \(", o2) is not None
        and not before, f"rc {rc}; before the copy, list says deletable {before}; the conversion's line {gone is not None}; list rc {rc2}")

    # H2: a recipe whose copies take 50 GB each (fakeconv's model.json; statvfs says the free space): the notice's numbers; a
    # directory that cannot be written; all made (no notice); one of the two made
    w = World(root, ckpt, "h2")
    json.dump(fake_model_json(50), open(os.path.join(w.tree, "stbl", "models", "fakeconv", "model.json"), "w"))
    mine = os.path.join(w.root, "dl", "FakeConv")
    shutil.copytree(w.remote, mine)
    short = r"needs about (\d+) GB free in (\S+), with the 100 GB the converters keep free, and (\d+) GB is: about (\d+) GB short"
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="30")  # mid then fin: 50 + 100 GB needed while fin is made
    m = re.search(short, err)
    say("H2.notice_numbers", rc == 0 and w.counts()[2] == 0 and notice in err and m is not None
        and m.groups() == ("150", os.path.dirname(mine), "30", "120") and "free about 120 GB there, then run the same command again" in err,
        f"rc {rc}; {m.groups() if m else None}")
    rc, o, err = w.run(["list"], STBL_OFFICIAL=mine, FAKE_FREE_GB="30")
    say("H2.list_says_slower", rc == 0 and "ready   yes, more slowly than with the converted copies: the mid, fin copies not read (making "
        "the mid, fin copies needs about 150 GB" in o and "120 GB short" in o, [x for x in o.splitlines() if "ready" in x])
    os.chmod(os.path.dirname(mine), 0o555)  # (as a directory mounted read-only)
    try:
        rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200")
        rc2, o2, err2 = w.run(["run", mine, *P], FAKE_FREE_GB="200", FAKE_BROKEN="blocked")
    finally:
        os.chmod(os.path.dirname(mine), 0o755)
    say("H2.read_only_runs_without_copies", rc == 0 and o.strip() != "" and w.counts()[2] == 0 and notice in err
        and f"  - {os.path.dirname(mine)} cannot be written here. To run with them, make it writable and run the same command again" in err
        and "make them where it can be written" in err,
        f"rc {rc}; {[x for x in err.splitlines() if 'written' in x][:1]}")
    caught("H2.read_only_tried_without_the_check", rc2 != 0, f"rc {rc2}; {err2.strip().splitlines()[-1:]}")
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200")
    rc2, o2, err2 = w.run(["run", mine, *P], FAKE_FREE_GB="200")
    say("H2.room_all_made_no_notice", rc == 0 and w.counts()[2] == 2 and rc2 == 0 and "its copies are made" in err2
        and notice not in err + err2, f"rc {rc} {rc2}, converter runs {w.counts()[2]}")
    os.replace(mine + ".fin", os.path.join(w.root, "fin-moved-away"))  # mid made, fin not
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="30")
    m = re.search(short, err)
    say("H2.one_of_two_made", rc == 0 and w.counts()[2] == 2 and notice in err and re.search(r"FakeConv\.fin \(fin\)\n", err) is not None
        and "FakeConv.mid (mid)" not in err and m is not None and m.groups() == ("100", os.path.dirname(mine), "30", "70"),
        f"rc {rc}; {m.groups() if m else None}")
    h2 = (w, mine)

    # H3: the other reasons, each on its own line with its own way back to the copies: a stale copy (not opened: its switch 0 for
    # the load), another process making them (its lock held here; what it has written; those copies not opened), a switch set to 0,
    # a conversion stopped part of the way (with a switch set to 0; with too little room)
    w = World(root, ckpt, "h3")
    json.dump(fake_model_json(50), open(os.path.join(w.tree, "stbl", "models", "fakeconv", "model.json"), "w"))
    mine = os.path.join(w.root, "dl", "FakeConv")
    shutil.copytree(w.remote, mine)
    envf = os.path.join(w.root, "env-at-open.json")

    def at_open():
        try:
            return json.load(open(envf))
        except (OSError, ValueError):
            return None

    def reasons(err):
        return [x for x in err.splitlines() if x.startswith("  - ")]

    def partial_fin():  # 64 MiB of the fin copy written (0.1 of its 50 GB), its conversion stopped
        os.makedirs(mine + ".fin")
        with open(os.path.join(mine + ".fin", "L00.part"), "wb") as f:
            for _ in range(4):
                f.write(os.urandom(16 << 20))
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200")  # both made
    fin = os.path.join(mine + ".fin", "fin.manifest")
    good = open(fin).read()
    open(fin, "w").write("fake-fin 0\n" + good.split("\n", 1)[1])
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200", FAKE_ENV_OUT=envf)
    say("H3.stale_runs_without_it", rc == 0 and w.counts()[2] == 2 and notice in err and reasons(err) == [
        f"  - {mine}.fin (fin) does not fit this checkpoint or this version: made in another format ('fake-fin 0'; this version writes "
        f"'fake-fin 1'). To run with them, move that directory away or delete it (stblarge leaves it as it is), then run the same "
        f"command again: it makes it again (stblarge convert {mine} makes them ahead of time)."]
        and (at_open() or {}).get("STBL_FAKE_FIN") == "0" and open(fin).read().startswith("fake-fin 0"), f"rc {rc}; {reasons(err)}; {at_open()}")
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200", FAKE_ENV_OUT=envf, FAKE_BROKEN="no_switch_off")
    caught("H3.stale_opened_without_its_switch_off", rc == 0 and (at_open() or {}).get("STBL_FAKE_FIN") != "0", f"{at_open()}")
    rc, o, err = w.run(["list"], STBL_OFFICIAL=mine, FAKE_FREE_GB="200")
    say("H3.list_stale", "ready   yes, more slowly than with the converted copies: the fin copy not read (" in o and "does not fit" in o,
        [x for x in o.splitlines() if "ready" in x])
    open(fin, "w").write(good)
    os.replace(mine + ".fin", os.path.join(w.root, "fin-made-1"))  # fin not made, mid made
    partial_fin()
    held = os.open(mine, os.O_RDONLY)
    fcntl.flock(held, fcntl.LOCK_EX)  # (as another stblarge making them)
    try:
        rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200", FAKE_ENV_OUT=envf)
        seen, cv = at_open(), w.counts()[2]
        rc2, o2, err2 = w.run(["run", mine, *P], FAKE_FREE_GB="200", FAKE_BROKEN="lock")
    finally:
        os.close(held)
    say("H3.busy_runs_without_them", rc == 0 and cv == 2 and reasons(err) == [
        "  - another stblarge is making them now (fin about 0.1 of 50.0 GB written). To run with them, when it has finished, run the "
        "same command again."] and (seen or {}).get("STBL_FAKE_FIN") == "0", f"rc {rc}; {reasons(err)}; {seen}")
    caught("H3.busy_converted_without_the_lock", "making its copies now" in err2, f"rc {rc2}")
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200", STBL_FAKE_FIN="0")  # fin made (by the counter-example), switched off
    say("H3.switch_off_says_which", rc == 0 and w.counts()[2] == 3 and notice in err and reasons(err) == [
        "  - STBL_FAKE_FIN=0 is set here, which turns off the fin copy. To run with them, leave out STBL_FAKE_FIN."], f"rc {rc}; {reasons(err)}")
    os.replace(mine + ".fin", os.path.join(w.root, "fin-made-2"))
    partial_fin()
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="200", STBL_FAKE_FIN="0")
    say("H3.partial_with_switch_off_two_lines", rc == 0 and w.counts()[2] == 3 and reasons(err) == [
        "  - STBL_FAKE_FIN=0 is set here, which turns off the fin copy. To run with them, leave out STBL_FAKE_FIN and run the same "
        "command again: it makes it first.",
        "  - fin is partly made (about 0.1 of 50.0 GB): its conversion stopped. To run with them, without STBL_FAKE_FIN, the same "
        "command goes on from there."], f"rc {rc}; {reasons(err)}")
    rc, o, err = w.run(["run", mine, *P], FAKE_FREE_GB="30")
    got = reasons(err)
    m = re.search(short, got[0]) if got else None
    say("H3.partial_with_too_little_room_two_lines", rc == 0 and w.counts()[2] == 3 and len(got) == 2 and m is not None
        and m.groups() == ("100", os.path.dirname(mine), "30", "70") and got[1] == "  - fin is partly made (about 0.1 of 50.0 GB): its "
        "conversion stopped. To run with them, once the above is dealt with, the same command goes on from there."
        and got[0].startswith("  - making the fin copy needs"), f"rc {rc}; {got}")
    h3 = (w, mine)

    # G: serve: the port answers 503 while the model is fetched and converted, then the model answers
    w = World(root, ckpt, "g", shard_kb=384)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    p = subprocess.Popen(["nice", "-n", "15", PY, THIS, "--child", w.tree, "serve", REPO, "--port", str(port), "--no-warm"],
                         env=w.env(STUB_CHUNK="16384", STUB_CHUNK_DELAY="0.01", FAKE_CONV_DELAY="0.3"), cwd=w.root,
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    codes, t0, body, health = [], time.monotonic(), None, None
    while time.monotonic() - t0 < 120 and p.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                codes.append(r.status)
                health = json.loads(r.read())
                break
        except urllib.error.HTTPError as e:
            codes.append(e.code)
        except OSError:
            codes.append(0)
        time.sleep(0.2)
    if codes and codes[-1] == 200:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 12}).encode(), {"Content-Type": "application/json"})
        body = json.loads(urllib.request.urlopen(req, timeout=60).read())
    p.send_signal(signal.SIGTERM)  # its PID
    log = p.communicate(timeout=60)[0].decode()
    dl, nb, cv, mi, _ = w.counts()
    say("G.serve_503_while_preparing", codes.count(503) >= 3 and codes[-1] == 200 and dl == 1 and cv == 2 and body is not None
        and health == {"status": "ok", "ok": True},
        f"health {codes.count(503)} x 503 then {codes[-1] if codes else None} {health}; downloads {dl}, converter runs {cv}; "
        f"answer {((body or {}).get('choices') or [{}])[0].get('message', {}).get('content', '')[:16]!r}")
    ok = "fetching test-org/FakeConv" in log and "making its copies now" in log and "listening on" in log
    say("G.serve_log_progress", ok, "" if ok else log.strip().splitlines()[-4:])
    w2 = World(root, ckpt, "g2")
    r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", w2.tree, "serve", REPO, "--port", str(port)],
                       env=w2.env(HF_HUB_OFFLINE="1"), cwd=w2.root, capture_output=True, text=True, timeout=60)
    say("G.serve_offline_not_here_exits", r.returncode != 0 and "HF_HUB_OFFLINE is set" in r.stderr and w2.counts()[0] == 0,
        f"rc {r.returncode}; {r.stderr.strip().splitlines()[-1:]}")
    # G3: serve without the copies (H2's checkpoint, fin not made, too little room): the notice in the log, on /health and in the
    # "listening on" line
    w3, mine3 = h2
    p = subprocess.Popen(["nice", "-n", "15", PY, THIS, "--child", w3.tree, "serve", mine3, "--port", str(port), "--no-warm"],
                         env=w3.env(FAKE_FREE_GB="30"), cwd=w3.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t0, health = time.monotonic(), None
    while time.monotonic() - t0 < 60 and p.poll() is None and health is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                health = json.loads(r.read())
        except OSError:  # (urllib's HTTPError is one: the 503 while it loads)
            time.sleep(0.2)
    p.send_signal(signal.SIGTERM)  # its PID
    log = p.communicate(timeout=60)[0].decode()
    warn = (health or {}).get("warning", "")
    listen = next((x for x in log.splitlines() if "listening on" in x), "")
    say("G3.serve_without_copies_says_so", notice in log and warn.startswith("slower than with the converted copies: its copies fin are not read (")
        and "about 70 GB short" in warn and warn in listen and w3.counts()[2] == 2, f"health {health}; {listen[:200]!r}")
    # G4: two reasons at once (H3's checkpoint: fin partly made, its switch 0): both, apart, on /health and in "listening on"
    w4, mine4 = h3
    p = subprocess.Popen(["nice", "-n", "15", PY, THIS, "--child", w4.tree, "serve", mine4, "--port", str(port), "--no-warm"],
                         env=w4.env(FAKE_FREE_GB="200", STBL_FAKE_FIN="0"), cwd=w4.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    t0, health = time.monotonic(), None
    while time.monotonic() - t0 < 60 and p.poll() is None and health is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                health = json.loads(r.read())
        except OSError:
            time.sleep(0.2)
    p.send_signal(signal.SIGTERM)  # its PID
    log = p.communicate(timeout=60)[0].decode()
    warn = (health or {}).get("warning", "")
    listen = next((x for x in log.splitlines() if "listening on" in x), "")
    say("G4.serve_two_reasons_apart", warn == "slower than with the converted copies: its copies fin are not read (STBL_FAKE_FIN=0 is set "
        "here, which turns off the fin copy; fin is partly made (about 0.1 of 50.0 GB): its conversion stopped); it reads the "
        "checkpoint's own weights in their place" and warn in listen, f"health {health}; {listen[-200:]!r}")


# ---------------------------------------------------------------- the chat in a pseudo-terminal
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Z0-9]|\x1b[=>]|\r|\x07")


class Term:
    """A child stblarge on a pseudo-terminal (its controlling terminal: Ctrl+C is a SIGINT from the line discipline)."""

    def __init__(self, tree, args, env):
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                os.execve(PY, [PY, THIS, "--child", tree, *args], env)
            finally:
                os._exit(127)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 200, 0, 0))
        self.raw, self.mark, self.rc = "", 0, None

    def pump(self, t):
        r, _, _ = select.select([self.fd], [], [], t)
        if r:
            try:
                data = os.read(self.fd, 65536)
            except OSError as e:
                if e.errno != errno.EIO:
                    raise
                data = b""
            self.raw += data.decode("utf-8", "replace")
            return bool(data)
        return False

    @property
    def text(self):
        return ANSI.sub("", self.raw)

    def expect(self, rx, timeout=20):
        """The match of rx in the screen text after the last match (None on timeout)."""
        t0 = time.monotonic()
        while True:
            m = re.compile(rx, re.S).search(self.text, self.mark)
            if m:
                self.mark = m.end()
                return m
            if time.monotonic() - t0 > timeout or (not self.pump(0.1) and self.done()):
                return None

    def ready(self):
        """Read the screen until the line editor has taken the terminal (at most 10 s). The prompt can show before that (editline), and
        what is typed then is lost."""
        t0 = time.monotonic()
        while termios.tcgetattr(self.fd)[3] & termios.ICANON and time.monotonic() - t0 < 10 and not self.done():
            self.pump(0.05)

    def wait_quiet(self, s):
        """Read the screen for s seconds."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < s:
            self.pump(0.05)

    def send(self, s):
        os.write(self.fd, s.encode())

    def done(self):
        if self.rc is None:
            pid, st = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.rc = os.waitstatus_to_exitcode(st)
        return self.rc is not None

    def wait(self, timeout=20):
        t0 = time.monotonic()
        while not self.done():
            self.pump(0.1)
            if time.monotonic() - t0 > timeout:
                os.kill(self.pid, signal.SIGKILL)  # its PID
                os.waitpid(self.pid, 0)
                self.rc = "killed"
        while self.pump(0.05):
            pass
        return self.rc


class Expect:
    """The answers the chat must give: the same requests on an engine of the same stand-ins, in this process."""

    def __init__(self, ckpt):
        sys.path.insert(0, HERE)
        spec = importlib.util.spec_from_file_location("test_serve_x", os.path.join(HERE, "test_serve.py"))
        self.ts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ts)
        self.ckpt = ckpt

    def conv(self, turns, n=40, think="chat", system=None, script=None, **extra):
        """The answer texts to the user messages `turns` in one conversation."""
        import contextlib
        with contextlib.redirect_stderr(open(os.devnull, "w")):
            eng = self.ts.make_engine(self.ckpt)
            eng.fake.leaf_every = 2
            if script:
                eng.model.script = self.ts.FakeTok().encode(script) + [self.ts.EOS]
            msgs, res, self.ntok = ([{"role": "system", "content": system}] if system else []), [], []
            for t in turns:
                msgs.append({"role": "user", "content": t})
                out, st = eng.chat({"messages": msgs, "max_tokens": n, "thinking_mode": think, **extra}, "cli", None)
                self.ntok.append(len(out))
                m = eng.parse(out, think)
                res.append(m.get("content") or "")
                msgs.append({"role": "assistant", "content": m.get("content") or "", **({"reasoning_content": m["reasoning_content"]}
                                                                                          if m.get("reasoning_content") else {})})
        return res


def chat_setup(ckpt, root):
    """What the chat's parts use: the answers to expect, a home and a state directory in root, term() and answered()."""
    X = Expect(ckpt)
    home = os.path.join(root, "chat-home")
    os.makedirs(home, exist_ok=True)
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "FAKE_", "XDG_"))}
    base_env.update({"HOME": home, "TERM": "xterm", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    tree = os.path.dirname(HERE)
    run = ["run", ckpt, "-n", "40", "--state-dir", os.path.join(root, "chat-state")]

    def term(*args, **env):
        return Term(tree, [*run, *args], {**base_env, **{k: str(v) for k, v in env.items()}})

    def answered(t, text, what):
        """The answer text shown (its first line at least) and the prompt back."""
        first = text.split("\n")[0][:30]
        return t.expect(re.escape(first), 30) is not None and t.expect(r">>> ", 30) is not None
    return X, home, base_env, tree, run, term, answered


def check_chat_keys(ckpt, root):
    X, home, _, _, _, term, answered = chat_setup(ckpt, root)

    # P1: one message, Ctrl+D; the history file
    a_hello = X.conv(["hello"])[0]
    t = term()
    ok = t.expect(r"send a message \(/\? for help") and t.expect(r">>> ")
    t.send("hello\r")
    ok = ok and answered(t, a_hello, "hello")
    t.send("\x04")
    rc = t.wait()
    hist = os.path.join(home, ".local", "state", "stblarge", "history")
    say("P1.message_and_ctrl_d", bool(ok) and rc == 0, f"rc {rc}, answer shown {bool(ok)}")
    say("P1.history_file", os.path.isfile(hist) and "hello" in open(hist, errors="replace").read(), hist)

    # P2: Up brings the line back; Ctrl+A edits it ("ello" -> "hello")
    a2 = X.conv(["hello", "hello"])
    t = term()
    t.expect(r">>> ")
    t.send("\x1b[A")
    time.sleep(0.3)
    t.send("\r")
    ok1 = answered(t, a2[0], "up")
    t.send("ello")
    time.sleep(0.2)
    t.send("\x01h\r")
    ok2 = answered(t, a2[1], "ctrl-a")
    t.send("/bye\r")
    rc = t.wait()
    say("P2.history_up", ok1, "")
    say("P2.line_editing_ctrl_a", ok2 and rc == 0, f"rc {rc}")

    # P3: several lines between triple quotes
    a3 = X.conv(["line one\nline two"])[0]
    t = term()
    t.expect(r">>> ")
    t.send('"""\r')
    ok = t.expect(r"\.\.\. ") is not None
    t.send("line one\r")
    t.send('line two"""\r')
    ok = ok and answered(t, a3, "multi")
    t.send("/bye\r")
    say("P3.multiline", ok and t.wait() == 0, "")

    # P4: Ctrl+C stops the answer (the engine stops: no forward after it), back at the prompt; the chat goes on; Ctrl+C on an
    # empty line ends it
    trace = os.path.join(root, "p4-trace.json")
    t = term("--verbose", "-n", "400", FAKE_STEP_DELAY="0.1", FAKE_TRACE=trace)
    t.expect(r">>> ")
    long_a = X.conv(["tell me"], n=400)[0]
    n_full = X.ntok[0]
    t.send("tell me\r")
    t.expect(re.escape(long_a[:6]), 30)
    t0 = time.monotonic()
    t.send("\x03")
    m = t.expect(r"stopped \(Ctrl\+C\) (\d+) ms after the key", 10)
    back = t.expect(r">>> ", 10)
    dt = time.monotonic() - t0
    stats1 = re.findall(r"generation (\d+) tokens .*?\((\d+) forwards\)", t.text)
    t.send("go on\r")
    ok_next = t.expect(r"generation \d+ tokens", 60) is not None and t.expect(r">>> ", 30) is not None
    stats = re.findall(r"generation (\d+) tokens .*?\((\d+) forwards\)", t.text)
    t.wait_quiet(0.3)  # Python sees a Ctrl+C that comes between its prompt and its wait for a key only at the next key
    t.send("\x03")  # after an answer that ran to its end: a hint, then the second one exits
    hint = t.expect(r"Use Ctrl \+ c again, Ctrl \+ d or /bye to exit", 10) is not None and t.expect(r">>> ", 10) is not None
    t.wait_quiet(0.3)
    t.send("\x03")
    rc = t.wait()
    ok_next = ok_next and hint
    calls = json.load(open(trace)) if os.path.isfile(trace) else []
    fwd = sum(c[0] == "stbl_step_n" for c in calls)
    n1 = int(stats1[0][0]) if stats1 else -1
    say("P4.ctrl_c_stops_answer", m is not None and back is not None and 0 < n1 < n_full and dt < 3,
        f"{n1} of the answer's {n_full} tokens, prompt back after {dt * 1000:.0f} ms (the engine {m.group(1) if m else '?'} ms after the key)")
    say("P4.engine_stopped", len(stats) == 2 and fwd == sum(int(f) for _, f in stats), f"verify forwards {fwd} = the turns' {[f for _, f in stats]}")
    say("P4.chat_goes_on_then_ctrl_c_exits", ok_next and rc == 0 and "Traceback" not in t.text, f"rc {rc}")
    t = term("-n", "400", FAKE_STEP_DELAY="0.1")
    t.expect(r">>> ")
    t.send("tell me\r")
    t.expect(re.escape(long_a[:6]), 30)
    t.send("\x03")
    t.expect(r"stopped \(Ctrl\+C\)", 10)
    t.expect(r">>> ", 10)
    t.wait_quiet(0.3)
    t.send("\x03")  # the prompt right after a stopped answer: this one exits
    rc = t.wait()
    say("P4.stop_then_ctrl_c_on_the_empty_prompt_exits", rc == 0 and "Use Ctrl + c again" not in t.text, f"rc {rc}")
    t = term("--verbose", "-n", "400", FAKE_STEP_DELAY="0.02", FAKE_BROKEN="stop")
    t.expect(r">>> ")
    t.send("tell me\r")
    t.expect(re.escape(long_a[:6]), 30)
    t.send("\x03")
    m = t.expect(r"generation (\d+) tokens", 60)
    t.send("/bye\r")
    t.wait()
    caught("P4.display_only_stop", m is not None and int(m.group(1)) == n_full,
           f"{m.group(1) if m else '?'} tokens (the whole answer: {n_full}) after Ctrl+C when only the display stops")

    # P4b: Ctrl+C during a prefill (one C call of 2 s here, as the real library's): the time shown is from the key, though
    # Python's handler runs only after the call returns
    def ctrl_c_in_prefill(**env):
        mark = os.path.join(root, "p4b-prefill-calls-" + (env.get("FAKE_BROKEN") or "as-is"))  # in the run's directory
        t = term("--verbose", "-n", "400", FAKE_PREFILL_C="2", FAKE_PREFILL_MARK=mark, **env)
        t.expect(r">>> ")
        t.ready()
        calls = lambda: open(mark).read().count("\n") if os.path.isfile(mark) else 0  # noqa: E731
        n0 = calls()
        t.send("tell me\r")
        t.expect(r"tell me", 10)
        t1 = time.monotonic()
        while calls() == n0 and time.monotonic() - t1 < 60:  # the turn's prefill call has begun (a loaded machine: later)
            t.pump(0.05)
        time.sleep(0.5)
        t0 = time.monotonic()
        t.send("\x03")
        m = t.expect(r"stopped \(Ctrl\+C\) (\d+) ms after the key", 30)
        wall = (time.monotonic() - t0) * 1000
        t.expect(r">>> ", 10)
        t.send("/bye\r")
        rc = t.wait()
        return (int(m.group(1)) if m else None), wall, rc
    shown, wall, rc = ctrl_c_in_prefill()
    say("P4b.ctrl_c_time_from_the_key", shown is not None and abs(shown - wall) <= 150 and rc == 0,
        f"shown {shown} ms, the key to the line {wall:.0f} ms (the key 0.5 s into a 2 s prefill call)")
    shown, wall, rc = ctrl_c_in_prefill(FAKE_BROKEN="stop_key")
    caught("P4b.key_time_at_the_handler", shown is not None and shown < wall - 500, f"shown {shown} ms, the key to the line {wall:.0f} ms")

    # P4c: the engine's own lines (the library writes descriptor 2 itself) go to run.log, not between the words of an answer;
    # --log shows them; an error that ends the run shows its text, the log's path and last lines
    line, logf = "stbl: a line the library writes mid-answer", os.path.join(os.path.dirname(hist), "run.log")  # beside the history
    ans = X.conv(["tell me"])[0]

    def one_answer(*args, **env):
        t = term(*args, FAKE_STDERR_LINE=line, **env)
        t.expect(r">>> ")
        t.ready()
        t.send("tell me\r")
        t.expect(r">>> ", 30)
        t.send("/bye\r")
        rc = t.wait()
        return t.text, rc, open(logf, errors="replace").read() if os.path.isfile(logf) else ""
    text, rc, log = one_answer()
    say("P4c.engine_lines_to_the_log", rc == 0 and ans in text and line not in text and line in log,
        f"rc {rc}; answer whole on the screen {ans in text}; the line on the screen {line in text}, in {logf} {line in log}")
    text, rc, log = one_answer("--log")
    say("P4c.log_shows_them", rc == 0 and line in text, f"rc {rc}; the line on the screen {line in text}")
    text, rc, log = one_answer(FAKE_BROKEN="quiet")
    caught("P4c.descriptor_2_left_on_the_terminal", line in text and ans not in text, f"the line on the screen {line in text}")
    t = term(FAKE_OPEN_FAIL="fake: no memory for the model")
    rc = t.wait()
    say("P4c.error_shows_text_and_log", rc == 1 and "stbl: fake: no memory for the model" in t.text and f"the engine's log: {logf}" in t.text
        and "stbl: reading the checkpoint's index" in t.text and "Traceback" not in t.text, f"rc {rc}; {t.text[-400:]!r}")

    # P5: Ctrl+C drops a typed line and a block of several lines, without ending the chat
    t = term()
    t.expect(r">>> ")
    t.send("abc")
    time.sleep(0.3)
    t.send("\x03")
    ok = t.expect(r">>> ", 5) is not None
    t.send('"""\r')
    t.expect(r"\.\.\. ")
    t.send("half\r")
    time.sleep(0.2)
    t.send("\x03")
    ok = ok and t.expect(r">>> ", 5) is not None and not t.done()
    t.send("/bye\r")
    say("P5.ctrl_c_drops_line", ok and t.wait() == 0, "")


def check_chat_commands(ckpt, root):
    X, _, _, _, _, term, answered = chat_setup(ckpt, root)

    # P6: the / commands
    t = term()
    t.expect(r">>> ")
    seq = [("/?\r", r"Available Commands.*?/save <name>"), ("/? set\r", r"/set temperature"), ("/set temperature 0.7\r", r"Set parameter 'temperature' to '0.7'"),
           ("/set top_k 5\r", r"to '5'"), ("/set top_p 0.9\r", r"to '0.9'"), ("/set seed 3\r", r"to '3'"),
           ("/set temperature -1\r", r"Couldn't set parameter: temperature must be non-negative"),
           ("/show parameters\r", r"temperature  0\.7.*?top_k        5.*?seed         3")]
    res = []
    for cmd, rx in seq:
        t.send(cmd)
        res.append(t.expect(rx, 10) is not None)
        t.expect(r">>> ", 10)
    a_s = X.conv(["sample"], temperature=0.7, top_k=5, top_p=0.9, seed=3)[0]
    t.send("sample\r")
    res.append(answered(t, a_s, "sample"))
    for cmd, rx in [("/set accept 2\r", r"Couldn't set parameter: draft_accept_ratio must be"), ("/set accept 0.5\r", r"to '0.5'"),
                    ("/set verbose\r", r"Set 'verbose' mode"), ("go\r", r"accepted leniently \(accept 0\.5\)"),
                    ("/set quiet\r", r"Set 'quiet' mode"), ("/set accept none\r", r"to 'none'"),
                    ("/set temperature none\r", r"to 'none'"), ("/set format json\r", r"Set format to 'json' mode"),
                    ("json please\r", r"json please\s*\n(.*?)\n>>> "), ("/set noformat\r", r"Set 'noformat' mode"),
                    ("/set think nonsense!\r", r"Couldn't set think"), ("/set think low\r", r"Set 'think' mode to 'low'"),
                    ("/set nothink\r", r"Set 'nothink' mode"),
                    ("/set system You are terse.\r", r"Set system message"), ("/show system\r", r"You are terse\."),
                    ("/show info\r", r"qwen4_exp.*?context     32768"), ("/show context\r", r"\d+ of 32760 tokens"),
                    ("/clear\r", r"Cleared session context"), ("/show context\r", r"0 of 32760 tokens"),
                    ("/foo\r", r"Unknown command '/foo'"), ("/set foo 1\r", r"Unknown command '/set foo'")]:
        t.send(cmd)
        m = t.expect(rx, 30)
        res.append(m is not None)
        if cmd.startswith("json"):
            try:
                json.loads(m.group(1))
            except (ValueError, AttributeError):
                res[-1] = False
            continue  # its match took the prompt
        t.expect(r">>> ", 30)
    a_c = X.conv(["after clear"], system="You are terse.")[0]
    t.send("after clear\r")
    res.append(answered(t, a_c, "clear"))
    t.send("/bye\r")
    rc = t.wait()
    say("P6.commands", all(res) and rc == 0, f"{sum(res)} of {len(res)} steps as expected (first failing: {res.index(False) if False in res else '-'}), rc {rc}")

    # P7: thinking shown between Thinking... and ...done thinking.; --hidethinking hides it; --thinking=low, and --think=low as before
    script = "plan it</think>\n\nThe answer."
    for args, want, lacks in ((["--thinking"], r"Thinking\.\.\.\nplan it\n\.\.\.done thinking\.\n\nThe answer\.", None),
                              (["--thinking", "--hidethinking"], r"The answer\.", r"Thinking"),
                              (["--thinking=low"], r"Thinking\.\.\.", None),
                              (["--think=low"], r"Thinking\.\.\.", None)):
        t = term(*args, FAKE_SCRIPT=script)
        t.expect(r">>> ")
        t.send("think\r")
        ok = t.expect(want, 30) is not None and t.expect(r">>> ", 10) is not None
        t.send("/bye\r")
        rc = t.wait()
        ok = ok and rc == 0 and not (lacks and re.search(lacks, t.text))
        say(f"P7.thinking {' '.join(args)}", ok, f"rc {rc}")

    # P8: /save, exit, /load in a new process: only the new turn is prefilled, the answer is the one of a conversation kept open
    a8 = X.conv(["q one", "q two"])
    t = term()
    t.expect(r">>> ")
    t.send("q one\r")
    answered(t, a8[0], "q1")
    t.send("/save t1\r")
    ok = t.expect(r"Saved session 't1' \(\d+ messages, (\d+) tokens\)", 10)
    t.send("/bye\r")
    t.wait()
    t = term("--verbose")
    t.expect(r">>> ")
    t.send("/load\r")
    lst = t.expect(r"Saved sessions: t1", 10) is not None
    t.send("/load t1\r")
    ld = t.expect(r"Loaded session 't1' \(2 messages, \d+ tokens\): it goes on from its saved state", 10) is not None
    t.send("q two\r")
    ok2 = answered(t, a8[1], "q2")
    m = re.search(r"prefill (\d+) tokens in [\d.]+ s \([\d.]+ tok/s, resumed\)", t.text)
    t.send("/load nosuch\r")
    nos = t.expect(r"Couldn't load session 'nosuch'", 10) is not None
    t.send("/bye\r")
    rc = t.wait()
    say("P8.save_load_resumes", bool(ok) and lst and ld and ok2 and m is not None and nos and rc == 0,
        f"saved {ok.group(1) if ok else '?'} tokens; after /load the turn prefilled {m.group(1) if m else '?'} tokens (resumed)")
    t = term("--verbose", FAKE_BROKEN="load")
    t.expect(r">>> ")
    t.send("/load t1\r")
    t.expect(r"Loaded session", 10)
    t.send("q two\r")
    t.expect(r">>> ", 30)
    t.send("/bye\r")
    t.wait()
    m2 = re.search(r"prefill (\d+) tokens in [\d.]+ s \([\d.]+ tok/s, (\w[^)]*)\)", t.text)
    caught("P8.load_without_the_state", m2 is not None and m2.group(2) != "resumed",
           f"prefilled {m2.group(1) if m2 else '?'} tokens ({m2.group(2) if m2 else '?'})")


def check_chat_prompts(ckpt, root):
    X, _, base_env, tree, _, _, _ = chat_setup(ckpt, root)

    # P12: a long prompt goes in one piece where --prefill-chunk-s is not given, on each model and with a second machine; a value
    # given is taken. (The history's last tokens are a call of their own: the checkpoint.)
    ds = X.ts.standin_ckpt(root, "deepseek_v41", X.ts.DS_ENCODING)
    with open(os.path.join(ds, "config.json"), "w") as f:
        json.dump({"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fp8"}}, f)
    long = [f"row {i}: the keeper logs the tide." for i in range(60)]

    def pieces(ck, *args, **env):
        """The tokens of each prefill call of the first message (one of more than 1,500 tokens)."""
        tr = os.path.join(root, f"p12-{len(os.listdir(root))}.json")
        t = Term(tree, ["run", ck, "-n", "8", "--state-dir", os.path.join(root, "chat-state"), *args], {**base_env, "FAKE_TRACE": tr, **env})
        t.expect(r">>> ")
        t.ready()
        t.send('"""\r')
        for x in long:
            t.expect(r"\.\.\. ", 10)
            t.send(x + "\r")
        t.expect(r"\.\.\. ", 10)
        t.send('"""\r')
        t.expect(r">>> ", 60)
        t.send("/bye\r")
        rc = t.wait()
        calls = [c[3] for c in json.load(open(tr)) if c[0] == "stbl_prefill"] if os.path.isfile(tr) else []
        return (rc, sum(calls) > 1500, sum(n >= 64 for n in calls))
    two, s3 = {"STBL_CLUSTER_WORKER": "worker:18700"}, ("--prefill-chunk-s", "3")
    got = {"DeepSeek-V4.1": pieces(ds), "two machines": pieces(ds, **two), "Qwen": pieces(ckpt)}
    say("P12.one_piece", set(got.values()) == {(0, True, 1)}, f"(exit code, the whole prompt, calls of 64 tokens or more): {got}")
    got = {"DeepSeek-V4.1": pieces(ds, *s3), "two machines": pieces(ds, *s3, **two), "Qwen": pieces(ckpt, *s3)}
    say("P12.in_pieces_when_asked", all(g[:2] == (0, True) and g[2] > 1 for g in got.values()), f"--prefill-chunk-s 3: {got}")
    g = pieces(ds, FAKE_BROKEN="chunk_default")
    caught("P12.pieces_by_default", g[2] > 1, g)

    # P13: Ctrl+C while such a prompt is read (each prefill one C call of 2 s): said at once, a second one changes nothing, the turn
    # ends when the prompt is read, with the prefill's own token and no verify forward; the next message goes on from it
    def ctrl_c_whole(ck, *args, n_keys=1, **env):
        mark = os.path.join(root, f"p13-{len(os.listdir(root))}")
        t = Term(tree, ["run", ck, "-n", "40", "--verbose", "--state-dir", os.path.join(root, "chat-state"), *args],
                 {**base_env, "FAKE_PREFILL_C": "2", "FAKE_PREFILL_MARK": mark, **env})
        t.expect(r">>> ")
        t.ready()
        calls = lambda: open(mark).read().count("\n") if os.path.isfile(mark) else 0  # noqa: E731
        n0 = calls()
        t.send("tell me\r")
        t.expect(r"tell me", 10)
        t1 = time.monotonic()
        while calls() == n0 and time.monotonic() - t1 < 60:
            t.pump(0.05)
        t0 = time.monotonic()
        for _ in range(n_keys):
            t.wait_quiet(0.3)  # (read meanwhile: a key flushes what the terminal has not given yet)
            t.send("\x03")
        said = t.expect(r"stopping once the whole prompt is read \(Ctrl\+C\)", 1.2) is not None
        dt = time.monotonic() - t0
        m = t.expect(r"generation (\d+) tokens .*?\((\d+) forwards\).*?stopped \(Ctrl\+C\)", 30)
        t.expect(r">>> ", 10)
        t.send("go on\r")
        ok = t.expect(r"prefill (\d+) tokens in [\d.]+ s \([\d.]+ tok/s, ([^)]*)\)", 60)
        after = (int(ok[1]), ok[2]) if ok and ok[2].startswith("resumed") else None
        t.expect(r">>> ", 10)
        t.send("/bye\r")
        rc = t.wait()
        return {"said": said, "after_s": round(dt, 1), "tokens, forwards": m and (int(m[1]), int(m[2])), "next": after, "rc": rc,
                "times": t.text.count("stopping once"), "trace": "Traceback" in t.text}
    r = ctrl_c_whole(ds)  # (the stand-in encoding ends no answer with its end token: its next message is fed whole)
    say("P13.said_at_once_and_stops_when_read", r["said"] and r["after_s"] < 1.5 and r["tokens, forwards"] == (1, 0) and r["rc"] == 0 and r["times"] == 1
        and not r["trace"], r)
    r = ctrl_c_whole(ckpt, n_keys=3)
    say("P13.three_keys_as_one", r["said"] and r["tokens, forwards"] == (1, 0) and r["next"] is not None and r["rc"] == 0 and r["times"] == 1 and not r["trace"], r)
    r = ctrl_c_whole(ckpt, *s3)
    say("P13.in_pieces_nothing_said", not r["said"] and r["times"] == 0 and r["next"] is not None and r["rc"] == 0, r)
    r = ctrl_c_whole(ds, FAKE_BROKEN="waits")
    caught("P13.nothing_said", not r["said"], r)


def check_chat_load(ckpt, root):
    _, _, base_env, tree, run, term, _ = chat_setup(ckpt, root)

    # P9: the load's progress line (in place, one line) and Ctrl+C while loading
    t = Term(tree, [*run, "hi"], {**base_env, "FAKE_OPEN_DELAY": "2.5"})
    ok = t.expect(r"loading the model \.\.\. [12] s", 10) is not None and t.expect(r"loaded in \d+ s", 10) is not None
    rc = t.wait(30)
    say("P9.load_progress", ok and rc == 0 and t.raw.count("\n") < 12, f"rc {rc}, {t.raw.count(chr(10))} lines")
    t = term(FAKE_OPEN_DELAY="5")
    t.expect(r"loading the model", 10)
    t.send("\x03")
    rc = t.wait(15)
    say("P9.ctrl_c_while_loading", rc == 130 and "Traceback" not in t.text, f"rc {rc}")

    # P10: the context almost full is said; a turn that does not fit is said and the chat goes on; /clear starts over
    t = Term(tree, ["run", ckpt, "-n", "60", "--ctx", "330", "--state-dir", os.path.join(root, "chat-state")], base_env)
    t.expect(r">>> ")
    warned = full = False
    for i in range(8):
        t.send(f"message number {i}\r")
        m = t.expect(r"(uses \d+ of the 322 tokens of context)|(maximum context length is 322)|(>>> )", 30)
        if m and m.group(1):
            warned = True
            t.expect(r">>> ", 10)
        if m and m.group(2):
            full = True
            t.expect(r">>> ", 10)
            break
    t.send("/clear\r")
    t.expect(r"Cleared", 10)
    t.send("again\r")
    ok = t.expect(r">>> ", 30) is not None and "Traceback" not in t.text
    t.send("/bye\r")
    rc = t.wait()
    say("P10.context_full", warned and full and ok and rc == 0, f"warned {warned}, did not fit {full}, rc {rc}")

    # P11: --verbose: every answer's line starts with the setup time: what the request took besides feeding tokens, with the
    # seconds of "loaded in" on the first answer and on no later one, nor on one after /set verbose in a conversation that has an
    # answer already. Without the load it and the prefill's seconds are the time to the first token
    def lines(before, *args, **env):
        """The verbose lines of two messages (`before`: commands sent before the first and before the second), the screen."""
        t = term(*args, **env)
        t.expect(r">>> ")
        for text, cmd in zip(("hello", "go on"), before):
            for c in (*cmd, text):
                t.send(c + "\r")
                t.expect(r">>> ", 30)
        t.send("/bye\r")
        t.wait()
        return re.findall(r"^stblarge: ((?:setup .*?; )?first token after .*)$", t.text.replace("\r", ""), re.M), t.text

    def secs(line):
        """The setup, first token and prefill seconds of a verbose line."""
        m = re.match(r"setup (\d+\.\d) s; first token after ([\d.]+) s; prefill \d+ tokens in ([\d.]+) s ", line)
        return [float(x) for x in m.groups()] if m else [-1.0] * 3
    up = re.compile(r"setup (\d+\.\d) s; first token after ")
    got, text = lines(((), ()), "--verbose", FAKE_OPEN_DELAY="1.5")
    m, ld = up.match(got[0]) if got else None, re.search(r"loaded in (\d+) s", text)
    say("P11.load_on_the_first_answer_only", len(got) == 2 and m is not None and ld is not None and float(m[1]) >= 1.5
        and abs(float(m[1]) - int(ld[1])) <= 0.7 and 0 <= secs(got[1])[0] < 1, f"loaded in {ld and ld[1]} s; {got}")
    got, _ = lines((("/set verbose",), ()))
    say("P11.set_before_the_first_answer", len(got) == 2 and up.match(got[0]) is not None and up.match(got[1]) is not None, got)
    got, _ = lines(((), ("/set verbose",)), FAKE_OPEN_DELAY="1.5")
    say("P11.set_after_the_first_answer", len(got) == 1 and 0 <= secs(got[0])[0] < 1, got)
    got, _ = lines(((), ()), "--verbose", FAKE_BROKEN="load_again", FAKE_OPEN_DELAY="1.5")
    caught("P11.load_after_every_answer", len(got) == 2 and secs(got[1])[0] >= 1.5, got)
    got, _ = lines(((), ()), "--verbose", FAKE_BROKEN="setup_note")
    caught("P11.setup_with_a_note", len(got) == 2 and up.match(got[0]) is None and secs(got[1])[0] < 0, got)
    slow = {"FAKE_TOK_DELAY": "0.4", "FAKE_PREFILL_C": "1"}
    adds_up = lambda x: x[0] >= 0.4 and x[2] >= 1 and abs(x[0] + x[2] - x[1]) <= 0.25  # noqa: E731
    got, _ = lines(((), ()), "--verbose", **slow)
    say("P11.the_parts_add_up", len(got) == 2 and adds_up(secs(got[1])), got)
    for broken in ("setup_left_out", "setup_twice"):
        got, _ = lines(((), ()), "--verbose", FAKE_BROKEN=broken, **slow)
        caught(f"P11.{broken}", len(got) == 2 and not adds_up(secs(got[1])), got)


def check_pipe(ckpt, root):
    X = Expect(ckpt)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "FAKE_", "XDG_"))}
    env.update({"HOME": os.path.join(root, "pipe-home"), "OMP_NUM_THREADS": "1"})
    tree = os.path.dirname(HERE)
    for stdin, words, want in ((b"hello", [], "hello"), (b"some data", ["sum", "it", "up"], "some data sum it up"),
                               (b"", ["hello"], "hello")):
        r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", tree, "run", ckpt, *words, "-n", "40"], input=stdin,
                           capture_output=True, env=env, timeout=120)
        a = X.conv([want])[0]
        say(f"pipe {stdin[:9]!r} + {words}", r.returncode == 0 and r.stdout.decode() == a + "\n", f"rc {r.returncode}")
    r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", tree, "run", ckpt, "-p", "hello", "-n", "40"], input=b"ignored",
                       capture_output=True, env=env, timeout=120)
    say("pipe: -p does not read stdin", r.returncode == 0 and r.stdout.decode() == X.conv(["hello"])[0] + "\n", "")

    def timed(delay, *args, **extra):
        """One prompt with a load of `delay` seconds and a second in each prefill call: its lines on stderr, and --verbose's
        setup, first token and prefill seconds and prefill speed."""
        r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", tree, "run", ckpt, "-p", "hello", "-n", "40", *args], stdin=subprocess.DEVNULL,
                           capture_output=True, env={**env, "FAKE_OPEN_DELAY": str(delay), "FAKE_PREFILL_C": "1", **extra}, timeout=120)
        err = r.stderr.decode().splitlines()
        m = re.search(r"^stblarge: setup ([\d.]+) s; first token after ([\d.]+) s; prefill \d+ tokens in ([\d.]+) s "
                      r"\(([\d.]+) tok/s, fresh\)", "\n".join(err), re.M)
        return err, [float(x) for x in m.groups()] if m else [0.0] * 4
    (_, a), (err, b), (plain, _), (_, c) = timed(0, "--verbose"), timed(4, "--verbose"), timed(4), timed(4, "--verbose", FAKE_BROKEN="load_counted")
    near = lambda x: abs(x[1] - a[1]) < 1 and abs(x[2] - a[2]) < 1 and abs(x[3] - a[3]) < 0.4 * a[3]  # noqa: E731
    say("pipe: a slow load is in the setup time, not in the speeds", a[2] >= 1 and b[0] >= 4 > a[0] + 1 and near(b),
        f"setup, first token, prefill seconds and tok/s: {a} with no delay, {b} with 4 s")
    caught("pipe: the load counted in the prefill", b[0] >= 4 and c[0] >= 4 and not near(c), c)
    script = [[x for x in e if re.fullmatch(r"stblarge: \d+ tokens, [\d.]+ tok/s, prefill \d+ tokens [\d.]+ s", x)] for e in (err, plain)]
    say("pipe: the line scripts read, with --verbose and without", [len(x) for x in script] == [1, 1] and "setup" not in "\n".join(plain), script)
    two = [re.search(r"prefill (\d+) tokens (?:in )?([\d.]+) s", "\n".join(x for x in err if ("; prefill" in x) == v)) for v in (False, True)]
    say("pipe: one prefill in both lines", all(two) and two[0][1] == two[1][1] and abs(float(two[0][2]) - float(two[1][2])) < 0.006, [m and m[0] for m in two])


def check_memlock(ckpt, root):
    """The locked-memory soft limit is raised to the hard one before the engine library opens; equal limits are left as they
    are, without an error."""
    import resource
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "FAKE_", "XDG_"))}
    env.update({"HOME": os.path.join(root, "memlock-home"), "OMP_NUM_THREADS": "1"})
    tree, hard = os.path.dirname(HERE), resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
    low = 8 << 20

    def go(tag, **extra):
        out = os.path.join(root, f"memlock-{tag}.txt")
        r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", tree, "run", ckpt, "-p", "hello", "-n", "8"], capture_output=True,
                           env={**env, "FAKE_MEMLOCK_OUT": out, **extra}, timeout=120, stdin=subprocess.DEVNULL)
        seen = [json.loads(ln) for ln in open(out)] if os.path.isfile(out) else []
        return r.returncode, seen, r.stderr.decode()
    rc, seen, err = go("raised", FAKE_MEMLOCK_SOFT=str(low))
    say("memlock.raised_before_the_library", rc == 0 and seen and all(x == [hard, hard] for x in seen),
        f"rc {rc}; soft {low} with hard {hard} before; as the library opens {seen}")
    rc, seen, err = go("equal", FAKE_MEMLOCK_SOFT=str(64 << 20), FAKE_MEMLOCK_HARD_TOO="1")
    say("memlock.equal_left_alone", rc == 0 and seen and all(x == [64 << 20, 64 << 20] for x in seen) and "Traceback" not in err,
        f"rc {rc}; {seen}")
    rc, seen, err = go("broken", FAKE_MEMLOCK_SOFT=str(low), FAKE_BROKEN="memlock")
    caught("memlock.not_raised", not (seen and all(x == [hard, hard] for x in seen)), f"as the library opens {seen}")


def check_trace(ckpt, root, base):
    """-p: the base tree's cli.py and this one's, each in its own process: the same library calls and the same stdout."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "FAKE_", "XDG_"))}
    env.update({"HOME": os.path.join(root, "trace-home"), "OMP_NUM_THREADS": "1"})
    res = {}
    cases = {"plain": ["-p", "trace this"], "system": ["-p", "trace this", "--system", "You answer in one word."],
             "thinking": ["-p", "think about it", "--think"], "json": ["-p", "trace this", "--format", "json"]}
    for tree_name, tree in (("base", base), ("new", os.path.dirname(HERE))):
        for c, args in cases.items():
            if tree_name == "base" and c == "json":
                continue
            tr = os.path.join(root, f"trace-{tree_name}-{c}.json")
            r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", tree, "run", ckpt, *args, "-n", "60"],
                               capture_output=True, env={**env, "FAKE_TRACE": tr}, timeout=120, stdin=subprocess.DEVNULL)
            res[tree_name, c] = (r.returncode, r.stdout.decode(), json.load(open(tr)) if os.path.isfile(tr) else None, r.stderr.decode())
    for c in ("plain", "system", "thinking"):
        b, n = res["base", c], res["new", c]
        same_calls = b[2] is not None and b[2] == n[2]
        same_out = b[1] == n[1] or c == "thinking"  # thinking: the labels around the reasoning changed, the tokens did not
        say(f"trace.{c}", b[0] == 0 and n[0] == 0 and same_calls and same_out,
            f"{len(n[2] or [])} library calls, equal {same_calls}; stdout equal {b[1] == n[1]}")
    tr = os.path.join(root, "trace-new-extra.json")  # counter-example: one library call more is a difference
    r = subprocess.run(["nice", "-n", "15", PY, THIS, "--child", os.path.dirname(HERE), "run", ckpt, *cases["thinking"], "-n", "60"],
                       capture_output=True, env={**env, "FAKE_TRACE": tr, "FAKE_BROKEN": "extra_call"}, timeout=120, stdin=subprocess.DEVNULL)
    extra = json.load(open(tr)) if os.path.isfile(tr) else None
    caught("trace.extra_call", extra is not None and extra != res["base", "thinking"][2], f"{len(extra or [])} calls")

    class Lib:  # a pointer argument's value is not compared: two addresses, one record
        def f(self, *a):
            return 0
    log = []
    t = Tracer(Lib(), log)
    t.f.argtypes = [ctypes.c_void_p, ctypes.c_int]
    t.f(626909984, 88)
    t.f(52084192, 88)
    say("trace.addresses_not_kept", log[0] == log[1] == ["f", "addr", 88, "->", 0], f"{log}")
    caught("trace.addresses_kept", [Tracer.enc(626909984)] != [Tracer.enc(52084192)], "the value alone kept below 2^31")
    j = res["new", "json"]
    caught("trace.json_differs", j[2] is not None and j[2] != res["base", "plain"][2],
           f"{len(j[2] or [])} calls, {sum(1 for x in j[2] or [] if x[0] == 'stbl_step_n' and x[4] == 'addr')} forwards with full logits")
    return res


MODEL_PINS = {  # each checkpoint's revision on Hugging Face that the engine was checked with (model.json "revision")
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "1589ebaad349c28fa53ee02584ff0b48c1728522",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "1bae0e1088993b9b82de08f59de5be5a34e42170",
    "tencent/Hy4-flash": "d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959",
    "zai-org/GLM-5.3-Flash": "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    "local-inference-lab/Qwen3.8-Flash-Next-NVFP4": "7c4f1bc1a2d6847e0cbc01ac6b823f00251de8dd",
    "huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated": "93a1b466ce773185f21a49d1649b7933ce0fc910",
    "Qwen/Qwen3.8-Flash-Next": "812d96e10a0dd82b69d749e68693698cf6c36daa",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    "mistralai/NemoChonk-Nano-95B-A7B-Preview": "734979ee6f2e51b194a223139ce58b00f7a6dde2",
    "thinkingmachines/Inkling-2-Small": "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
}


def model_pins(models):
    """{repo: revision} of every model.json entry and variant (None where it pins none)."""
    return {x["repo"]: x.get("revision") for v in models.values() for x in v.get("variants", [v])}


def check_pins():
    import model_registry
    got = model_pins(model_registry.MODELS)
    say("pins: every model pins the revision it was checked with", got == MODEL_PINS,
        "; ".join(f"{r} {str(got.get(r))[:7]} (want {p[:7]})" for r, p in MODEL_PINS.items() if got.get(r) != p) or f"{len(got)} models")
    unpin = lambda v: {**v, "variants": [{**x, "revision": None} for x in v["variants"]]} if "variants" in v else {**v, "revision": None}  # noqa: E731
    bad = {k: unpin(v) if k == "deepseek_v41" else v for k, v in model_registry.MODELS.items()}
    caught("pins: a model.json without its revision", model_pins(bad) != MODEL_PINS, "deepseek_v41 unpinned")


def check_resume(ckpt, root):
    """The chat's turns (chat_cli.Chat on test_serve's stand-in engine, in this process): when each answer starts the engine holds
    the tokens of a new request of the chat's messages, after Ctrl+C in a prefill and in an answer, a new system message, thinking
    on and off, /clear, /save and /load; an answer nothing stopped is the new request's answer."""
    import contextlib
    import io
    X = Expect(ckpt)
    ts = X.ts
    import chat_cli
    import serve

    class Key:  # Ctrl+C before the n-th call of alive()
        def __init__(self, n):
            self.n, self.t, self.key = n, None, None

        def alive(self):
            self.n -= 1
            if self.n < 0 and self.t is None:
                self.t = self.key = time.monotonic()
            return self.t is None
    long = " ".join(f"row {i}: the keeper logs the tide." for i in range(60))
    steps = [("hello", None), (long, 2), ("go on", 3), ("/set system You are terse.", None), ("and now?", None), ("/set think on", None),
             ("think about it", 4), ("more", None), ("/set nothink", None), ("plain again", None), ("/save t1", None), ("/clear", None),
             ("after clear", None), ("/load t1", None), ("after load", None)]

    def run(steps=steps, chunk=1e-9):
        with contextlib.redirect_stderr(io.StringIO()):
            eng = ts.make_engine(ckpt, ctx=16384)
        eng.fake.leaf_every, eng.chunk_s = 2, chunk  # (1e-9: the prefill in pieces of PF_PROBE tokens, Ctrl+C checked between them; 0: one piece)
        eng.held, real = [], eng.lib.stbl_prefill
        eng.lib.stbl_prefill = lambda m, arr, n, lg: (real(m, arr, n, lg), eng.held.append(list(eng.fake.seq)))[0]
        reqs, sts, real_chat = [], [], eng.chat

        def seen(req, *a):
            reqs.append(json.loads(json.dumps(req)))
            r = real_chat(req, *a)
            sts.append(r[1])
            return r
        eng.chat = seen
        a = argparse.Namespace(system=None, format=None, verbose=False, hidethinking=False, max_tokens=40, state_dir=os.path.join(root, "resume-state"))
        c = chat_cli.Chat(serve, eng, ckpt, a, "chat")
        res = []
        for text, n in steps:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                if text.startswith("/"):
                    c.command(text)
                    continue
                n0, k0 = len(eng.held), len(reqs)
                c.answer(text, Key(n) if n is not None else Key(10 ** 9))
                held, req, st = (eng.held[-1] if len(eng.held) > n0 else None), reqs[k0], sts[k0]
                f = ts.make_engine(ckpt, ctx=16384)
                f.fake.leaf_every = 2
                fh, freal = [], f.lib.stbl_prefill
                f.lib.stbl_prefill = lambda m, arr, n_, lg: (freal(m, arr, n_, lg), fh.append(list(f.fake.seq)))[0]
                fo, _ = f.chat(req, "new", None, True)
            ans = c.msgs[-1]
            stopped_in_prefill = ("prefill_stopped" in st and held is not None and len(held) < len(fh[-1])
                                  and fh[-1][:len(held)] == held)  # only a turn its prefill stopped holds a part
            same = held == fh[-1] or stopped_in_prefill
            if n is None:
                same = same and ans.get("content", "") == (f.parse(fo, req["thinking_mode"]).get("content") or "")
            res.append((text[:12], same))
        return res
    res = run()
    say("resume.chat_turns_hold_a_new_request", all(ok for _, ok in res), ", ".join(f"{t!r} {'=' if ok else '!='}" for t, ok in res))
    res = run([(long, 0), ("go on", None), ("more", 0), ("and now?", None)], 0)  # 0: Ctrl+C while the prompt was read, seen before the first verify forward
    say("resume.after_a_prompt_in_one_piece", all(ok for _, ok in res), ", ".join(f"{t!r} {'=' if ok else '!='}" for t, ok in res))
    real = serve.Engine.chat
    serve.Engine.chat = ts.text_after_history(real)  # counter-example: a named conversation fed as before
    try:
        res = run()
    finally:
        serve.Engine.chat = real
    caught("resume.text_after_history", not all(ok for _, ok in res), ", ".join(f"{t!r} {'=' if ok else '!='}" for t, ok in res))


def check_load_part(ckpt, root):
    """/load with memory for the checkpoint alone (session_files.load), then /save: before the next answer nothing is written, under
    any name, and the message says what to do (nor when the state was not read at all: another build's, longer than the context, ...); after it, also one stopped in its prefill, the file has a state and goes on from it. A
    conversation not loaded is saved as ever: with nothing said, with its first message stopped."""
    import contextlib
    import inspect
    import io
    ts = Expect(ckpt).ts
    import chat_cli
    import serve

    class Key:  # Ctrl+C before the n-th call of alive()
        def __init__(self, n):
            self.n, self.t, self.key = n, None, None

        def alive(self):
            self.n -= 1
            if self.n < 0 and self.t is None:
                self.t = self.key = time.monotonic()
            return self.t is None

    def new(d, left=None):
        with contextlib.redirect_stderr(io.StringIO()):
            e = ts.make_engine(ckpt, ctx=16384, prefix_min=10 ** 6)
        e.fake.leaf_every, e.chunk_s, e.mem_left = 2, 1e-9, lambda: left
        return chat_cli.Chat(serve, e, ckpt, argparse.Namespace(system=None, format=None, verbose=False, hidethinking=False, max_tokens=40, state_dir=d), "thinking")

    def do(c, line, key=10 ** 9):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            c.command(line) if line.startswith("/") else c.answer(line, Key(key))
        return out.getvalue()

    def files(d):
        d = os.path.join(d, "chats")
        return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}

    def saved():
        d = tempfile.mkdtemp(prefix="load-part-", dir=root)
        c = new(d)
        do(c, "first question")
        do(c, "/save a")
        return d, files(d)

    def at_once():
        bad = []
        for name, before in (("a", None), ("b", None), ("a", "word " * 9000)):  # (the last: a message that does not fit, not sent)
            d, old = saved()
            c = new(d, 1)
            do(c, "/load a")
            if before:
                do(c, before)
            said = do(c, f"/save {name}")
            if files(d) != old or "Send a message" not in said:
                bad.append((name, bool(before), said[:80]))
        return bad
    bad = at_once()
    say("load_part.nothing_written", not bad, f"3 cases; {bad}")
    src = inspect.getsource(chat_cli.Chat.save).replace("not sess.turns and", "False and")
    names = dict(vars(chat_cli))
    exec("class Before(Chat):\n" + src, names)
    real = chat_cli.Chat.save
    chat_cli.Chat.save = names["Before"].save
    try:
        bad = at_once()
        caught("load_part.saved_without_a_state", len(bad) == 3, f"{bad[:1]}")
    finally:
        chat_cli.Chat.save = real
    # a state that is not read at all: the save it came from stays as it is until the next answer, or /clear
    def edit(d, **kw):
        p = os.path.join(d, "chats", "a.json")
        js = json.load(open(p))
        js.update({k: v for k, v in kw.items() if k != "session"})
        js["session"].update(kw.get("session", {}))
        json.dump(js, open(p, "w"))
    spoil = {"another_build": lambda d: edit(d, lib_md5="0" * 32), "other_weights": lambda d: edit(d, fp="other"), "bad_checksum": lambda d: edit(d, session={"state_sha256": "0" * 64}),
             "cut_short": lambda d: os.truncate(os.path.join(d, "chats", "a.state"), 8), "longer_than_the_context": None}

    def not_read():
        bad = []
        for what, how in spoil.items():
            for name, then in (("a", None), ("b", None), ("a", "word " * 9000), ("a", "next question"), ("a", "/clear")):
                d, _ = saved()
                (how or (lambda d: None))(d)
                old, c = files(d), new(d)
                if how is None:
                    c.eng.max_len = lambda: 8
                do(c, "/load a")
                if how is None:
                    del c.eng.max_len
                if then:
                    do(c, then)
                said, now = do(c, f"/save {name}"), files(d)
                want = "Saved session" in said and now != old if then in ("next question", "/clear") else now == old and "Send a message" in said and "not read" in said
                if not want or then == "next question" and "it goes on from its saved state" not in do(new(d), "/load a"):
                    bad.append((what, name, (then or "")[:9], said[:90]))
        return bad
    bad = not_read()
    say("load_part.state_not_read", not bad, f"{len(spoil)} reasons, 5 cases each; {len(bad)} {bad[:2]}")
    # a save whose .json has a value of another type, at every place: /load says why, and the conversation goes on as it was; or it is
    # loaded, and the next message is answered
    d, old = saved()
    p, js, tried, bad = os.path.join(d, "chats", "a.json"), json.loads(old["a.json"]), {}, []
    for where, v, wrong in ts.wrong_types(js):
        if where == "settings.temperature" and v == 7:  # one that is taken (so hot that the stand-in model writes tokens its tokenizer has not)
            continue
        json.dump(wrong, open(p, "w"))
        c = new(d)
        do(c, "first question")
        had = c.sid, list(c.msgs), dict(c.s), list(c.eng.store.get(c.sid).hist), sorted(c.eng.sessions)
        try:
            said = do(c, "/load a")
            same = had == (c.sid, c.msgs, c.s, list(c.eng.store.get(c.sid).hist), sorted(c.eng.sessions)) if "Couldn't load" in said else "Loaded session" in said
            n = len(c.msgs)
            do(c, "next")
            ok = same and len(c.msgs) == n + 2
        except Exception as e:  # noqa: BLE001
            said, ok = repr(e), False
        tried[said[:8]] = tried.get(said[:8], 0) + 1
        if not ok:
            bad.append((where, v, said[:120]))
    say("load_part.another_type", not bad and tried.get("Couldn't", 0) > 100, f"{tried}; {len(bad)} {bad[:3]}")
    d = tempfile.mkdtemp(prefix="load-part-", dir=root)
    do(new(d), "/save a")  # a save without a state, loaded and saved again
    c = new(d)
    do(c, "/load a")
    said = [do(c, "/save a"), do(c, "/save b")]
    say("load_part.no_state_to_lose", all("Saved session" in x for x in said) and list(files(d)) == ["a.json", "b.json"], f"{said}")
    rows = {}
    for what, text, key in (("answered", "next question", 10 ** 9), ("stopped_in_the_prefill", "word " * 400, 1), ("stopped_at_once", "next", 0)):
        d, _ = saved()
        c = new(d, 1)
        do(c, "/load a")
        do(c, text, key)
        do(c, "/save a")
        c2 = new(d)
        do(c2, "/load a")
        s = c2.eng.store.get(c2.sid)
        held = s is not None and s.state is not None and s.hist == c.eng.store.get(c.sid).hist and c2.msgs == c.msgs
        do(c, "more"), do(c2, "more")
        ref = new(d)
        with contextlib.redirect_stderr(io.StringIO()):
            out, _ = ref.eng.chat({**c2.request(40), "messages": c2.msgs[:-1]}, "n", None)
        rows[what] = held and c2.msgs == c.msgs and c2.msgs[-1]["content"] == (ref.eng.parse(out, "thinking").get("content") or "")
    say("load_part.then_saved", all(rows.values()), f"{rows}")
    rows = {}
    for what, text, key in (("nothing_said", None, 0), ("first_stopped_in_the_prefill", "word " * 400, 1), ("first_stopped_at_once", "hi", 0), ("first_stopped_in_the_answer", "hi", 3)):
        d = tempfile.mkdtemp(prefix="load-part-", dir=root)
        c = new(d)
        if text:
            do(c, text, key)
        said = do(c, "/save a")
        rows[what] = "Saved session 'a'" in said and list(files(d)) == (["a.json", "a.state"] if text else ["a.json"])
    say("load_part.others_saved", all(rows.values()), f"{rows}")

    # a save that fails: the reason said, the earlier save of that name as it was and loadable, the conversation goes on
    import session_files

    def full(at):  # the disk full at the sync of the at-th file written (1: the state, 2: the .json)
        n, real = [0], os.fsync

        def fsync(fd):
            n[0] += 1
            if n[0] == at:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            return real(fd)
        return lambda c: unittest.mock.patch.object(session_files.os, "fsync", fsync)

    def gone(c):  # its state on disk (--session-disk-gib), and the file is not there
        s = c.eng.store.get(c.sid)
        c.eng.cur, s.state, s.disk = None, None, (os.path.join(root, "no-such-file"), 1)
        return contextlib.nullcontext()

    def refused(c):  # the engine does not give its state
        return unittest.mock.patch.object(c.eng, "save_state", unittest.mock.Mock(side_effect=RuntimeError("state save: refused")))

    def failing():
        rows = {}
        for what, how, why in (("full_at_the_state", full(1), "No space left"), ("full_at_the_json", full(2), "No space left"),
                               ("state_file_gone", gone, "state on disk is missing"), ("engine_refuses", refused, "state save: refused")):
            d, old = saved()
            c = new(d)
            do(c, "/load a")
            do(c, "second question")
            with how(c):
                try:
                    said = do(c, "/save a")
                except Exception as e:  # noqa: BLE001  (it ends the chat)
                    rows[what] = repr(e)
                    continue
            kept = files(d) == old and "it goes on from its saved state" in do(new(d), "/load a")
            c.eng.sessions[c.sid].disk = None
            n = len(c.msgs)
            do(c, "more")
            ok = "Couldn't save session 'a'" in said and why in said and kept and len(c.msgs) == n + 2 and "Saved session" in do(c, "/save a")
            rows[what] = ok or said[:120]
        return rows
    rows = failing()
    say("save_fails.said", all(v is True for v in rows.values()), f"{rows}")
    src = inspect.getsource(chat_cli.Chat.save).replace("except (OSError, ValueError, RuntimeError, MemoryError) as e", "except () as e")
    names = dict(vars(chat_cli))
    exec("class Before(Chat):\n" + src, names)
    chat_cli.Chat.save = names["Before"].save
    try:
        rows = failing()
        caught("save_fails.ends_the_chat", all(isinstance(v, str) and "Error" in v for v in rows.values()), f"{rows}")
    finally:
        chat_cli.Chat.save = real

    # the state /load read is lost to an engine error before the first answer: the save it came from stays until the next answer, or /clear

    def broken(c, text="next question"):
        with unittest.mock.patch.object(c.eng, "chat", side_effect=RuntimeError("engine step failed")):
            return do(c, text)

    def lost():
        bad = []
        for part in (None, 1):  # (1: memory for the checkpoint alone)
            for name, then in (("a", None), ("b", None), ("a", "error"), ("a", "next question"), ("a", "/clear")):
                d, old = saved()
                c = new(d, part)
                do(c, "/load a")
                broken(c)
                if then:
                    broken(c) if then == "error" else do(c, then)
                said, now = do(c, f"/save {name}"), files(d)
                want = "Saved session" in said and now != old if then in ("next question", "/clear") else now == old and "Send a message" in said and "was lost (engine step failed)" in said
                if not want or then == "next question" and "it goes on from its saved state" not in do(new(d), "/load a"):
                    bad.append((part, name, then, said[:120]))
        return bad
    bad = lost()
    say("load_lost.kept", not bad, f"10 cases; {len(bad)} {bad[:2]}")
    src = inspect.getsource(chat_cli.Chat.answer).replace("if self.loaded:", "if False:")
    names = dict(vars(chat_cli))
    exec("class Before(Chat):\n" + src, names)
    real_answer, chat_cli.Chat.answer = chat_cli.Chat.answer, names["Before"].answer
    try:
        bad = lost()
        caught("load_lost.saved_without_a_state", len(bad) == 6 and all("Saved session" in x[3] for x in bad), f"{len(bad)} {bad[:1]}")
    finally:
        chat_cli.Chat.answer = real_answer
    rows = {}
    for what in ("not_loaded", "loaded_and_answered", "loaded_without_a_state"):
        d = saved()[0] if what == "loaded_and_answered" else tempfile.mkdtemp(prefix="load-part-", dir=root)
        c = new(d)
        if what == "loaded_without_a_state":
            do(c, "/save a")
        if what != "not_loaded":
            do(c, "/load a")
        if what != "loaded_without_a_state":
            do(c, "a question")
        broken(c)
        rows[what] = "Saved session 'a'" in do(c, "/save a")
    say("load_lost.others_saved", all(rows.values()), f"{rows}")


GROUPS = ("pins", "fetch.hub", "fetch.copies", "chat.keys", "chat.commands", "chat.prompts", "chat.load", "pipe", "memlock", "trace", "resume")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        # Background launchers can leave SIGINT ignored across exec, even
        # in the pseudo-terminal used for the Ctrl+C tests.
        if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        return child(sys.argv[2], sys.argv[3:])
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next"))))
    ap.add_argument("--only", default=",".join(GROUPS), help="the groups to run, separated by commas (chat: every chat.*)")
    ap.add_argument("--list", action="store_true", help="print the groups' names and exit")
    ap.add_argument("--base", help="the tree whose cli.py -p is compared with (trace)")
    a = ap.parse_args()
    if a.list:
        return print("\n".join(g for g in GROUPS if g != "trace" or a.base))  # (trace without --base runs nothing)
    only = []
    for name in a.only.split(","):
        some = [g for g in GROUPS if g == name or g.startswith(name + ".")]
        if not some:
            ap.error(f"--only: no group {name!r} (--list names them)")
        only += some
    ckpt = os.path.join(tempfile.mkdtemp(prefix="stbl-cli-run-"), "Qwen-test")
    os.makedirs(ckpt)
    json.dump({"model_type": "qwen4_exp", "quantization_config": {"quant_method": "modelopt"}}, open(os.path.join(ckpt, "config.json"), "w"))
    shutil.copy(os.path.join(a.ckpt, "chat_template.jinja"), ckpt)
    root = os.path.dirname(ckpt)
    print(f"work: {root}", flush=True)
    os.environ.pop("PYTHONDONTWRITEBYTECODE", None)  # a child reads the modules that one before it compiled, in this directory
    os.environ["PYTHONPYCACHEPREFIX"] = os.path.join(root, "pycache")
    if "pins" in only:
        check_pins()
    if "fetch.hub" in only:
        check_fetch_hub(ckpt, root)
    if "fetch.copies" in only:
        check_fetch_copies(ckpt, root)
    if "chat.keys" in only:
        check_chat_keys(ckpt, root)
    if "chat.commands" in only:
        check_chat_commands(ckpt, root)
    if "chat.prompts" in only:
        check_chat_prompts(ckpt, root)
    if "chat.load" in only:
        check_chat_load(ckpt, root)
    if "pipe" in only:
        check_pipe(ckpt, root)
    if "memlock" in only:
        check_memlock(ckpt, root)
    if "trace" in only and a.base:
        check_trace(ckpt, root, a.base)
    if "resume" in only:
        check_resume(ckpt, root)
        check_load_part(ckpt, root)
    print(f"test_cli_run: {RESULTS['fail']} failed, {RESULTS['uncaught']} counter-examples not caught")
    sys.exit(1 if RESULTS["fail"] or RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
