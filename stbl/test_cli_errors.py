"""The stblarge command's error paths and messages, without a GPU, the engine or a network (python3 stbl/test_cli_errors.py).

Each case runs `python stbl/cli.py ...` (what the stblarge entry point runs) in a fresh process, in a temporary directory, with
HF_HUB_CACHE pointing at an empty or a small fake Hugging Face cache. An error must exit non-zero with one readable line on
stderr and no Python traceback. huggingface_hub's offline paths use the installed package when there is one (HF_HUB_OFFLINE=1,
or an endpoint on a closed local port); the answers only the Hub gives (a repo that does not exist, a gated repo, a missing
revision) and a download come from a stand-in package put first on PYTHONPATH (STUB_HF says what it does).
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLI = os.path.join(HERE, "cli.py")
DS, HY, GLM = "deepseek-ai/DeepSeek-V4.1-Flash-1214", "tencent/Hy4-flash", "zai-org/GLM-5.3-Flash"
TMP = os.path.realpath(tempfile.mkdtemp(prefix="stbl-cli-"))  # left in place
FAILED = []

STUB = '''
import os, time
from . import errors
XET_AT_IMPORT = os.environ.get("HF_HUB_DISABLE_XET")  # read when the package is imported, as huggingface_hub's constants are
def snapshot_download(repo_id, revision=None, local_files_only=False, **kw):
    if os.environ.get("STUB_XET_OUT"):
        open(os.environ["STUB_XET_OUT"], "w").write(str(XET_AT_IMPORT))
    mode = os.environ.get("STUB_HF", "")
    if local_files_only:
        raise errors.LocalEntryNotFoundError("not cached")
    if mode == "files":  # the whole repo asked for (STUB_WHOLE: a line per request), then refused
        open(os.environ["STUB_WHOLE"], "a").write(repo_id + "\\n")
        raise errors.RepositoryNotFoundError("from the stand-in Hub")
    if mode == "sleep":
        time.sleep(60)
    if mode == "threads":  # as huggingface_hub does: the files in a pool of threads, whose exit waits for them
        from concurrent.futures import ThreadPoolExecutor
        blobs = os.path.join(os.environ["HF_HUB_CACHE"], "models--" + repo_id.replace("/", "--"), "blobs")
        os.makedirs(blobs)
        parts = [open(os.path.join(blobs, n + ".incomplete"), "w") for n in ("a.0123abcd", "b", "c.4567cdef")]
        parts.pop().close()  # c: another process's
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(time.sleep, [60, 60]))
    if mode == "download":
        d = os.environ["STUB_HF_DIR"]
        os.makedirs(d, exist_ok=True)
        return d
    raise {"notfound": errors.RepositoryNotFoundError, "gated": errors.GatedRepoError,
           "revision": errors.RevisionNotFoundError}[mode]("from the stand-in Hub")
def hf_hub_download(repo_id, filename, revision=None, **kw):
    mode = os.environ.get("STUB_HF", "")
    if mode == "download":
        return os.path.join(os.environ["STUB_HF_DIR"], filename)
    if mode == "files":  # one file, as huggingface_hub lays it out: in local_dir, else a blob and its link in the snapshot
        if kw.get("local_dir"):
            path = os.path.join(kw["local_dir"], filename)
        else:
            base = os.path.join(kw["cache_dir"], "models--" + repo_id.replace("/", "--"))
            blob = os.path.join(base, "blobs", "stub-" + filename.replace("/", "-"))
            path = os.path.join(base, "snapshots", revision, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if kw.get("local_dir"):
            open(path, "w").write("# fetched\\n")
        else:
            os.makedirs(os.path.dirname(blob), exist_ok=True)
            open(blob, "w").write("# fetched\\n")
            os.symlink(os.path.relpath(blob, os.path.dirname(path)), path)
        return path
    raise {"notfound": errors.RepositoryNotFoundError, "gated": errors.GatedRepoError,
           "revision": errors.RevisionNotFoundError}[mode]("from the stand-in Hub")
class _Info:
    def __init__(self, size):
        self.siblings, self.sha = [type("S", (), {"size": size})()], "f" * 40
class HfApi:
    def model_info(self, repo_id, revision=None, files_metadata=False, **kw):
        mode = os.environ.get("STUB_HF", "")
        if mode in ("download", "sleep", "threads", "files"):
            return _Info(int(os.environ.get("STUB_HF_SIZE", "1000")))
        raise {"notfound": errors.RepositoryNotFoundError, "gated": errors.GatedRepoError,
               "revision": errors.RevisionNotFoundError}[mode]("from the stand-in Hub")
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


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def model_files(d, model_type):
    """The files besides the weights that model_type's chat format reads (its model.json "files"), as small stand-ins."""
    import model_registry
    for f in model_registry.MODELS.get(model_type, {}).get("files", []):
        write(os.path.join(d, f), "# a stand-in\n")


def config(model_type):
    """a stand-in config.json: the model_type (DeepSeek-V4.1: with its checkpoints' quantization_config, which picks the variant)"""
    return json.dumps({"model_type": model_type, **({"quantization_config": {"quant_method": "fp8"}} if model_type == "deepseek_v41" else {})})


def model_dir(name, model_type, files=True):
    d = os.path.join(TMP, "models", name)
    write(os.path.join(d, "config.json"), config(model_type))
    if files:
        model_files(d, model_type)
    return d


def fake_cache(root, repo, model_type, files=True):
    """A Hugging Face cache holding repo's whole snapshot (config.json, tokenizer.json, model.safetensors: small stand-ins), as
    snapshot_download leaves it."""
    rev = "0123456789abcdef0123456789abcdef01234567"
    base = os.path.join(root, "models--" + repo.replace("/", "--"))
    write(os.path.join(base, "refs", "main"), rev)
    for f, text in (("config.json", config(model_type)), ("tokenizer.json", "{}"), ("model.safetensors", "x")):
        write(os.path.join(base, "snapshots", rev, f), text)
    if files:
        model_files(os.path.join(base, "snapshots", rev), model_type)
    return os.path.join(base, "snapshots", rev)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def busy_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s, s.getsockname()[1]


RUNNER = '''
"""cli.py ARGS with, when STUB_LIB is 1 and the engine library it would open (--lib, else the CUDA one stbl/backends.py would
pick) is not there, a stand-in that loads but holds no engine (the load then fails, saying why): without --lib, an empty file
in a directory of its own stands for a CUDA library built on a Linux machine. STUB_BROKEN turns one rule off (counter-examples)."""
import ctypes, os, signal, sys
# A background test runner can pass SIG_IGN through exec. The download case
# sends this child the same interrupt it would receive at a terminal.
if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)
cli_py = sys.argv[1]
sys.argv = [cli_py, *sys.argv[2:]]
sys.path.insert(0, os.path.dirname(cli_py))
args = sys.argv[1:]
import backends
lib = next((args[i + 1] for i, x in enumerate(args[:-1]) if x == "--lib"), os.path.join(backends.HERE, backends.BACKENDS[0]["lib"]))
elsewhere = backends.SYSTEM != "Linux"
# The cases are about CUDA's models and library. On macOS even --lib picks Metal, which refuses those models before a download.
backends.SYSTEM = backends.BACKENDS[0]["system"]
if os.environ.get("STUB_LIB") == "1" and (not os.path.isfile(lib) or ("--lib" not in args and elsewhere)):
    if "--lib" not in args:
        backends.HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stub-lib")
        os.makedirs(backends.HERE, exist_ok=True)
        lib = os.path.join(backends.HERE, backends.BACKENDS[0]["lib"])
        open(lib, "w").close()
    class NoEngine:
        def __getattr__(self, name):
            raise AttributeError(f"{name}: a stand-in library without the engine")
    real = ctypes.CDLL
    ctypes.CDLL = lambda name, *a, **k: NoEngine() if name == lib else real(name, *a, **k)
import cli
import model_registry
import run
broken = os.environ.get("STUB_BROKEN", "")
if broken == "lib_check":
    run.check_lib = lambda lib, backend=None: None
elif broken == "model_files":
    model_registry.missing_files = lambda d: []
elif broken == "interrupt":  # Ctrl+C left to Python during a download
    cli.signal.signal = lambda *a: None
elif broken == "xet":
    cli.setup = lambda cmd: None
elif broken == "files_alone":  # a copy that lacks only model.json "files" counts as not here
    real_locate = cli.locate
    cli.locate = lambda m, r: (lambda f: (None, [], [f[0]]) if f[0] and f[3] else f)(real_locate(m, r))
cli.main()
'''


def stblarge(args, env=None, stub=None, timeout=120, interrupt_after=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "STUB_HF"))}
    e.update({"HF_HUB_CACHE": os.path.join(TMP, "hub-empty"), "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1",
              "STUB_LIB": "1", "HOME": os.path.join(TMP, "home-default"),  # (an empty home unless the case gives one: not the
              **(env or {})})                                              # machine's ~/models, its cache or its disk's free space)
    if stub:
        e["PYTHONPATH"] = os.path.join(TMP, "stub")
        e["STUB_HF"] = stub
    p = subprocess.Popen([sys.executable, os.path.join(TMP, "runner.py"), CLI, *args], cwd=TMP, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         stdin=subprocess.DEVNULL)
    if interrupt_after:
        time.sleep(interrupt_after)
        p.send_signal(signal.SIGINT)  # this child's own PID
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()  # by its PID
        out, err = p.communicate()
        err += "\n(timed out)"
    return p.returncode, out, err


def case(name, args, want_rc="nonzero", has=(), lacks=(), **kw):
    rc, out, err = stblarge(args, **kw)
    both = out + err
    problems = []
    if want_rc == "nonzero" and rc == 0 or want_rc != "nonzero" and rc != want_rc:
        problems.append(f"exit {rc} (want {want_rc})")
    if "Traceback" in both:
        problems.append("a traceback")
    lines = [ln for ln in err.splitlines() if ln.strip()]
    if want_rc == "nonzero" and not lines:
        problems.append("nothing on stderr")
    for s in has:
        if not re.search(s, both):
            problems.append(f"no {s!r}")
    for s in lacks:
        if re.search(s, both):
            problems.append(f"has {s!r}")
    print(f"{'ok  ' if not problems else 'FAIL'} {name}: exit {rc}; {lines[-1] if lines else ''}")
    if problems:
        FAILED.append(name)
        print("     " + "; ".join(problems) + "\n     stdout: " + out[-600:] + "\n     stderr: " + err[-1500:])


def counter(name, args, has=(), lacks=(), **kw):
    """A counter-example: one rule turned off (STUB_BROKEN), so the case's own expectations must not all hold."""
    n = len(FAILED)
    case(name, args, has=has, lacks=lacks, **kw)
    if len(FAILED) > n:
        FAILED.pop()
        print("     (caught: the counter-example breaks it)")
    else:
        FAILED.append(name + " (not caught)")


def main():
    sys.path.insert(0, HERE)
    write(os.path.join(TMP, "stub", "huggingface_hub", "__init__.py"), STUB)
    write(os.path.join(TMP, "stub", "huggingface_hub", "errors.py"), STUB_ERRORS)
    write(os.path.join(TMP, "runner.py"), RUNNER)
    try:
        import huggingface_hub  # noqa: F401
        real_hub = True
    except ImportError:
        real_hub = False
    print(f"{TMP}; huggingface_hub installed: {real_hub}")
    missing = os.path.join(TMP, "no-such", "Hy4-flash")
    off = {"HF_HUB_OFFLINE": "1"}
    closed = {"HF_ENDPOINT": f"http://127.0.0.1:{free_port()}"}  # a port nothing listens on: the Hub cannot be reached
    hub = None if real_hub else "notfound"  # without the package the offline cases cannot run as they would
    ds_dir = model_dir("DeepSeek-V4.1-Flash-1214", "deepseek_v41")
    sock, port = busy_port()

    # 1, 4: a directory that is not there (named like Hy4's: the hint names Hy4's repo, not DeepSeek's)
    hint = dict(has=[r'no model in .*Hy4-flash', r'README, "Use it"', HY], lacks=[r"Quick start", r"--model", DS, r"hf download"])
    case("1 convert DIR (missing)", ["convert", missing], **hint)
    case("4 run DIR (missing)", ["run", missing], **hint)
    case("4 serve DIR (missing)", ["serve", missing], **hint)
    case("4 run ./other (missing, unknown name: the three repos)", ["run", "./other"], has=[DS, HY, GLM], lacks=[r"Quick start", r"--model"])
    case("1 f12-convert DIR (missing)", ["f12-convert", missing], has=[r"no model in"])

    # 2: a repo id that is not cached, offline or with the Hub unreachable (the installed huggingface_hub)
    if real_hub:
        for sub in ("run", "serve", "convert"):
            case(f"2 {sub} misspelled repo, HF_HUB_OFFLINE=1", [sub, "tencent/Hy4-flsh"], env=off,
                 has=[r"HF_HUB_OFFLINE is set", r"not one of the models here", r"check the name"], lacks=[r"fetching"])
        case("2 run known repo, HF_HUB_OFFLINE=1, not cached", ["run", HY], env=off,
             has=[r"is not here \(.*\), and HF_HUB_OFFLINE is set: without it, it is downloaded"], lacks=[r"not one of the models"])
        case("2 run known repo, Hub unreachable, not cached", ["run", HY], env=closed,
             has=[r"Hugging Face cannot be reached"], timeout=180)
    # 2: what only the Hub answers (the stand-in package)
    case("2 run repo that does not exist (Hub)", ["run", "tencent/Hy4-flsh"], stub="notfound", has=[r"is not a repo on Hugging Face"])
    case("2 convert repo that does not exist (Hub)", ["convert", "tencent/Hy4-flsh"], stub="notfound", has=[r"is not a repo on Hugging Face"])
    case("2 serve gated repo (Hub)", ["serve", "someone/gated", "--port", str(free_port())], stub="gated", has=[r"gated repo"])
    case("2 run --revision that does not exist (Hub)", ["run", HY, "--revision", "v9"], stub="revision", has=[r"has no revision 'v9'"])
    case("2 run Ctrl+C during a download", ["run", HY, "-p", "x"], stub="sleep", interrupt_after=3, want_rc=130,
         has=[r"stopped \(Ctrl\+C\)"], timeout=60)
    hub1 = os.path.join(TMP, "hub-stop")
    case("2 run Ctrl+C during a download in threads: stops at once", ["run", HY, "-p", "x"], stub="threads", interrupt_after=3, want_rc=130,
         env={"HF_HUB_CACHE": hub1}, has=[r"stopped \(Ctrl\+C\)"], timeout=10)
    left = sorted(f for _, _, fs in os.walk(hub1) for f in fs)
    good = left == ["b.incomplete", "c.4567cdef.incomplete"]  # its own part gone; one to go on from and another process's stay
    print(f"{'ok  ' if good else 'FAIL'} 2 ... and leaves no part of its own that a rerun cannot use: {left}")
    if not good:
        FAILED.append("2 parts left after Ctrl+C")
    counter("2 counter-example, Ctrl+C left to Python (it waits for the files)", ["run", HY, "-p", "x"], stub="threads", interrupt_after=3,
            env={"STUB_BROKEN": "interrupt", "HF_HUB_CACHE": os.path.join(TMP, "hub-stop2")}, has=[r"stopped \(Ctrl\+C\)"], timeout=10)

    # 3: a port in use: said before the model is looked for or fetched
    case("3 serve DIR on a port in use", ["serve", ds_dir, "--port", str(port)], has=[rf"cannot listen on 127.0.0.1:{port}: the port is in use",
                                                                                     r"--port N"])
    case("3 serve REPO on a port in use: no download", ["serve", DS, "--port", str(port)], stub="download", env={"STUB_HF_DIR": ds_dir},
         has=[r"port is in use"], lacks=[r"fetching", r"local copy"])

    # 6: a repo already in the cache: no "fetching", no network (online, offline, or a Hub that cannot be reached); one that is
    # not: "fetching". serve finds or fetches it after its port opens; here the engine library is not there, so the load fails.
    nolib = ["--lib", os.path.join(TMP, "no-libstbl.so")]
    cache = os.path.join(TMP, "hub-ds")
    snap = fake_cache(cache, DS, "deepseek_v41")
    for extra, name in (({}, "online"), (off, "HF_HUB_OFFLINE=1"), (closed, "Hub unreachable")):
        case(f"6 serve cached repo ({name}): local copy, no fetching", ["serve", DS, "--port", str(free_port()), *nolib],
             env={"HF_HUB_CACHE": cache, **extra}, stub="notfound",
             has=[re.escape(f"using the local copy of {DS} at {snap}"), r"nothing to download"], lacks=[r"fetching", r"not a repo"], timeout=180)
    case("6 serve repo not cached: fetching", ["serve", DS, "--port", str(free_port()), *nolib], stub="download",
         env={"STUB_HF_DIR": ds_dir}, has=[r"fetching .* from Hugging Face \(about 510 GB", r"load failed"], lacks=[r"local copy"])
    case("6 run repo not cached, not enough free space: said before any download", ["run", HY, "-p", "x"], stub="download",
         env={"STUB_HF_DIR": ds_dir, "STUB_HF_SIZE": str(10 ** 16)}, has=[r"needs about \d+ GB free in .* GB short", r"HF_HUB_CACHE",
                                                                           r"its copies, which make it faster, need about \d+ GB more"],
         lacks=[r"fetching"])
    case("6 run repo not here, HF_HUB_OFFLINE=1: no download, the places looked", ["run", HY, "-p", "x"], stub="notfound", env=off,
         has=[r"is not here \(\S+, \S+\), and HF_HUB_OFFLINE is set", r"give that directory"], lacks=[r"fetching", r"not a repo"])
    case("6 serve repo not here, HF_HUB_OFFLINE=1", ["serve", HY, "--port", str(free_port()), *nolib], stub="notfound", env=off,
         has=[r"HF_HUB_OFFLINE is set"], lacks=[r"fetching", r"not a repo"])

    # 10: --help of a repo that is not cached: no download, no error
    case("10 serve REPO --help (not cached, offline)", ["serve", HY, "--help"], want_rc=0, env=off, stub=hub,
         has=[r"usage: stblarge serve", r"--port"], lacks=[r"fetching", r"local copy", r"not in the local"])
    case("10 run REPO --help", ["run", HY, "--help"], want_rc=0, env=off, stub=hub, has=[r"usage: stblarge run"], lacks=[r"fetching"])
    case("10 convert REPO --help", ["convert", HY, "--help"], want_rc=0, env=off, stub=hub, has=[r"usage: stblarge convert"],
         lacks=[r"fetching"])

    # others: a model this engine does not run, --reserve -1, an unknown command
    other = model_dir("Llama", "llama")
    case("other: run DIR of an unsupported model", ["run", other], has=[r"has no chat format here; supported"])
    case("other: convert DIR of an unsupported model", ["convert", other], has=[r"has no chat format here; supported"])
    case("other: run REPO of an unsupported model: said before its weights are fetched", ["run", "someone/llama"], stub="download",
         env={"STUB_HF_DIR": other}, has=[r"has no chat format here; supported"], lacks=[r"fetching"])
    case("other: serve REPO of a supported model under another name: fetched", ["serve", "someone/ds-copy", "--port", str(free_port()),
                                                                                  *nolib],
         stub="download", env={"STUB_HF_DIR": ds_dir}, has=[r"fetching someone/ds-copy from Hugging Face \(all of its weights", r"load failed"])
    case("other: run --reserve -1", ["run", ds_dir, "--reserve", "-1"], has=[r"is not a number of GiB >= 0"])
    case("other: serve --parallel 0", ["serve", ds_dir, "--parallel", "0", "--port", str(free_port())], has=[r"--parallel N: 1 <= N <= 64"])
    case("other: serve --parallel 65", ["serve", ds_dir, "--parallel", "65", "--port", str(free_port())],
         has=[r"--parallel N: 1 <= N <= 64 \(the engine's most sequence slots\)"])
    case("other: serve --max-queue without --parallel", ["serve", ds_dir, "--max-queue", "2", "--port", str(free_port())],
         has=[r"--max-queue bounds the requests waiting for a slot of --parallel N", r"add --parallel N, or leave --max-queue out"])
    case("other: unknown command", ["chat"], has=[r"no command .chat.: the commands are .*\bdoctor\b.*\bentx-convert\b", r"stblarge serve"])

    # run's own options and its prompt, before any load
    case("run: --format yaml", ["run", ds_dir, "--format", "yaml"], has=[r"invalid choice: 'yaml'"])
    case("run: --thinking=a level that is no word", ["run", ds_dir, "--thinking=9 9", "-p", "x"], has=[r"--thinking=9 9: on, off or an effort"])
    case("run: the same as --think=", ["run", ds_dir, "--think=9 9", "-p", "x"], has=[r"--thinking=9 9: on, off or an effort"])
    case("run: stdin empty and no prompt: the model made ready, nothing answered", ["run", ds_dir], want_rc=2,
         has=[r"no prompt \(stdin was empty", r"the model is ready"])
    case("run: a prompt given and stdin empty: not an error of the prompt", ["run", missing, "hello"], has=[r"no model in"],
         lacks=[r"no prompt"])
    case("list: nothing here", ["list"], want_rc=0, env={"HOME": os.path.join(TMP, "home-empty")}, has=[r"No models here"])
    case("list: a whole snapshot in the cache", ["list"], want_rc=0, env={"HOME": os.path.join(TMP, "home-empty"), "HF_HUB_CACHE": cache},
         has=[re.escape(DS), r"ready   yes", r"copies  none needed"])
    # the engine library: not built, or built but not loading: said before any download, with what to do (a library path that
    # is not there, and a PATH with no nvcc in it, whatever this machine has built or installed)
    no_cuda = {"STUB_LIB": "", "PATH": os.path.join(TMP, "no-tools"), "CUDA_HOME": os.path.join(TMP, "no-cuda")}
    nolib_says = [r"the engine library .*libstbl\.so is not built", r"make -C ", r"nothing was downloaded", r"nvcc is neither on PATH"]
    case("lib: run REPO, no library", ["run", HY, "-p", "x", *nolib], stub="download", env={"STUB_HF_DIR": ds_dir, **no_cuda}, has=nolib_says,
         lacks=[r"fetching"])
    case("lib: serve REPO, no library", ["serve", HY, "--port", str(free_port()), *nolib], stub="download", env={"STUB_HF_DIR": ds_dir, **no_cuda},
         has=nolib_says, lacks=[r"fetching", r"port .* open"])
    bad = os.path.join(TMP, "badlib", "libstbl.so")
    write(bad, "not a library")
    case("lib: run with a library that does not load", ["run", HY, "-p", "x", "--lib", bad], stub="download",
         env={"STUB_HF_DIR": ds_dir, "STUB_LIB": ""}, has=[r"does not load", r"build it again on this machine"], lacks=[r"fetching"])
    counter("lib: counter-example, no check (the download starts)", ["run", HY, "-p", "x", *nolib], stub="download",
            env={"STUB_HF_DIR": ds_dir, **no_cuda, "STUB_BROKEN": "lib_check"}, has=nolib_says, lacks=[r"fetching"])

    # a checkpoint without a file its chat format reads besides the weights (DeepSeek-V4.1's encoding/encoding.py)
    bare = model_dir("DeepSeek-bare", "deepseek_v41", files=False)  # a name no model.json gives: the repo from its config.json
    case("files: run DIR without encoding/", ["run", bare, "-p", "x"],
         has=[r"lacks encoding/encoding\.py", re.escape(f"hf download {DS} encoding/encoding.py --local-dir {bare}")], lacks=[HY, GLM])
    counter("files: counter-example, not checked (a traceback)", ["run", bare, "-p", "x"], env={"STUB_BROKEN": "model_files"},
            has=[r"lacks encoding/encoding\.py"])
    cache2 = os.path.join(TMP, "hub-ds-bare")
    snap2 = fake_cache(cache2, DS, "deepseek_v41", files=False)
    case("files: cached snapshot without encoding/, HF_HUB_OFFLINE=1", ["run", DS, "-p", "x"],
         env={"HF_HUB_CACHE": cache2, "HOME": os.path.join(TMP, "home-empty"), **off}, stub="files",
         has=[r"lacks encoding/encoding\.py", r"HF_HUB_OFFLINE is set", re.escape(f"hf download {DS} encoding/encoding.py --revision "
                                                                                   f"{os.path.basename(snap2)}")],
         lacks=[r"fetching", r"--local-dir"])

    # a copy that lacks only those files (its weights there): they alone are fetched, into the model's own directory (as
    # hf download --local-dir) or into the cached snapshot; never the whole repo (STUB_WHOLE: the stand-in's whole-repo requests)
    def alone(name, tag, enc=None, cache=None, env=None, **kw):
        """Case `run DS` with HOME TMP/home-TAG (the model's own directory there: its weights, no encoding/ unless
        cache is given); enc: where the fetched encoding.py must be (a link in the cache); True when the whole repo was asked for."""
        home, whole = os.path.join(TMP, "home-" + tag), os.path.join(TMP, f"whole-{tag}.txt")
        d = os.path.join(home, "models", "DeepSeek-V4.1-Flash-1214")
        if not cache:
            for f, text in (("config.json", config("deepseek_v41")), ("tokenizer.json", "{}"), ("model.safetensors", "x")):
                write(os.path.join(d, f), text)
        n = len(FAILED)
        case(name, ["run", DS], env={"HOME": home, "HF_HUB_CACHE": cache or os.path.join(TMP, "hub-empty"),
                                                     "STUB_WHOLE": whole, **(env or {})}, stub=kw.pop("stub", "files"),
             lacks=[r"fetching \S+ from Hugging Face"], **kw)  # the whole repo's download line
        placed = enc is None or os.path.isfile(enc) and os.path.islink(enc) == bool(cache)
        if not placed or os.path.exists(whole):
            print(f"     encoding.py fetched in place: {placed}; whole-repo requests: {os.path.exists(whole)}")
            FAILED[n:] = [name]
        return os.path.exists(whole)
    own = os.path.join(TMP, "home-own", "models", "DeepSeek-V4.1-Flash-1214")
    fetched = [r"lacked encoding/encoding\.py: fetched it alone from Hugging Face", r"the weights were there", r"the model is ready"]
    alone("files: the model's directory lacks encoding/ only: it alone, into the directory", "own",
          enc=os.path.join(own, "encoding", "encoding.py"), want_rc=2, has=[re.escape(f"at {own} (the model's directory"), *fetched])
    cache3 = os.path.join(TMP, "hub-ds-bare3")
    snap3 = fake_cache(cache3, DS, "deepseek_v41", files=False)
    alone("files: a cached snapshot lacks encoding/ only: it alone, into the snapshot", "empty", cache=cache3,
          enc=os.path.join(snap3, "encoding", "encoding.py"), want_rc=2, has=[re.escape(f"at {snap3} (the Hugging Face cache"), *fetched])
    for tag, kw, says in (("offline", {"env": off}, r"HF_HUB_OFFLINE is set"),
                          ("refused", {"stub": "notfound"}, r"fetching it failed \(RepositoryNotFoundError")):
        d = os.path.join(TMP, "home-" + tag, "models", "DeepSeek-V4.1-Flash-1214")
        alone(f"files: the model's directory lacks encoding/ only, {tag}", tag, **kw,
              has=[r"lacks encoding/encoding\.py", says, re.escape(f"hf download {DS} encoding/encoding.py --revision 1589eba"),
                   re.escape(f"--local-dir {d}")])
    n = len(FAILED)
    asked = alone("files: counter-example, such a copy not recognised (the whole repo)", "broken", env={"STUB_BROKEN": "files_alone"},
                  has=fetched)
    if len(FAILED) > n and asked:
        del FAILED[n:]
        print("     (caught: the counter-example asks for the whole repo)")
    else:
        FAILED[n:] = ["files: counter-example (not caught)"]

    # downloads go without xet unless HF_HUB_DISABLE_XET is set (any value: the user's)
    def xet(tag, **env):
        out = os.path.join(TMP, f"xet-{tag}.txt")
        stblarge(["run", HY, "-p", "x"], stub="download", env={"STUB_HF_DIR": ds_dir, "STUB_XET_OUT": out, **env})
        return open(out).read() if os.path.isfile(out) else None
    seen = {"default": xet("default"), "user 0": xet("user0", HF_HUB_DISABLE_XET="0"), "counter-example": xet("broken", STUB_BROKEN="xet")}
    ok = seen["default"] == "1" and seen["user 0"] == "0"
    print(f"{'ok  ' if ok else 'FAIL'} xet: HF_HUB_DISABLE_XET as huggingface_hub is imported: {seen}")
    if not ok:
        FAILED.append("xet")
    if seen["counter-example"] == "1":
        print("NOT CAUGHT xet: counter-example (not set) still 1")
        FAILED.append("xet counter-example")
    sock.close()

    print(f"{len(FAILED)} failed" + (": " + ", ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
