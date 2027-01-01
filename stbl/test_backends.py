"""stbl/backends.py, which engine library this machine uses, on stand-in directories of built libraries and stand-in probes:
one library built, two, none, the one named not built or not usable, a backend that does not run the model, the order of
--lib, --backend and STBL_BACKEND, and the messages; the entry points a Metal library must have with and without memory
limits; stblarge doctor's engine line and a backend's own checks; the rows' fields. A second backend is a row added here (as
a contributor adds one). No GPU, no engine, no network (python3 stbl/test_backends.py)."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = os.path.realpath(tempfile.mkdtemp(prefix="stbl-backends-"))  # left in place
import backends  # noqa: E402
import doctor  # noqa: E402

FAILED = []
ORIG = list(backends.BACKENDS)
CUDA = backends.BACKENDS[0]
VK = {"name": "vulkan", "label": "Vulkan", "system": "Linux", "lib": "libstbl-vulkan.so", "build": "make -C {stbl}/vk lib",
      "device": "Vulkan device", "models": None, "probe": lambda: (False, "a row added by the test"),
      "doctor": lambda d: d.add("ok", "GPU", "the Vulkan row's own GPU line")}
MTL = {"name": "metal", "label": "Metal", "system": "Darwin", "lib": "libstbl-metal.dylib", "build": "make -C {stbl}/mac",
       "device": "Apple GPU", "models": ("deepseek_v41",), "probe": lambda: (True, "Apple M5 Max"),
       "doctor": lambda d: d.add("ok", "machine", "the Metal row's own machine check")}


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def tree(name, *libs):
    """A directory with these libraries built (empty files: pick looks at the files, check loads them)."""
    d = os.path.join(TMP, name)
    os.makedirs(d, exist_ok=True)
    for x in libs:
        open(os.path.join(d, x), "w").close()
    return d


class Probes:
    """Stand-in probes by backend name, each call counted."""

    def __init__(self, **found):
        self.found, self.calls = found, []

    def __call__(self, b):
        self.calls.append(b["name"])
        f = self.found.get(b["name"], False)
        return (True, f"stand-in {b['name']} device") if f else (False, f"stand-in: no {b['name']} device")


def pick(d, probes, rows=(CUDA, VK), env=None, **kw):
    backends.BACKENDS[:] = list(rows)
    try:
        return backends.pick(env=env or {}, where=d, system=kw.pop("system", "Linux"), probe=probes, **kw)
    finally:
        backends.BACKENDS[:] = list(ORIG)


def model_dir(name, model_type):
    d = os.path.join(TMP, "models", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"model_type": model_type}, f)
    return d


def cases(pick):
    """(name, passed) of every case, with pick (the real one, or a counter-example's)."""
    out = []
    one, two, none = tree("one", "libstbl.so"), tree("two", "libstbl.so", "libstbl-vulkan.so"), tree("none")
    vk_only = tree("vk-only", "libstbl-vulkan.so")
    pr = Probes(cuda=True, vulkan=True)
    p = pick(one, pr, rows=(CUDA,))
    out.append(("only CUDA built (the table as it is): it, no line, no probe", p.lib == os.path.join(one, "libstbl.so")
                and p.row is CUDA and p.note is None and pr.calls == []))
    pr = Probes(vulkan=True)
    p = pick(one, pr)
    out.append(("CUDA built, Vulkan not: CUDA without a probe, even with no NVIDIA GPU found", p.row is CUDA and pr.calls == []))
    pr = Probes(cuda=True, vulkan=True)
    p = pick(two, pr)
    out.append(("both built, both devices here: CUDA (the table's order), a line naming Vulkan", p.row is CUDA
                and "Vulkan" in (p.note or "") and "--backend vulkan" in (p.note or "") and "STBL_BACKEND=vulkan" in (p.note or "")))
    p = pick(two, Probes(vulkan=True))
    out.append(("both built, no NVIDIA GPU: Vulkan, no line", p.row is VK and p.lib.endswith("libstbl-vulkan.so") and p.note is None))
    p = pick(two, Probes())
    w = p.why() if p.lib is None else ""
    out.append(("both built, neither device here: none, each said", p.lib is None and "CUDA: " in w and "Vulkan: " in w
                and "is built; no NVIDIA GPU found (stand-in: no cuda device)" in w and w.endswith("More: stblarge doctor")))
    p = pick(none, Probes(cuda=True))
    w = p.why() if p.lib is None else ""
    out.append(("none built: none; each not built, its make command, its device", p.lib is None and "is not built (make -C " in w
                and "nothing was downloaded or loaded" in w and "NVIDIA GPU: stand-in cuda device" in w and "no Vulkan device found" in w))
    out.append(("none built: the fix builds the one whose device is here", p.lib is None and (p.fixes() or "").startswith(f"make -C {none}")
                and "vk lib" not in (p.fixes() or "")))
    p = pick(none, Probes())
    out.append(("none built, no device: every make command", p.lib is None and "make -C" in (p.fixes() or "") and "/vk lib" in (p.fixes() or "")))
    # named: that one or a stop, never another
    p = pick(one, Probes(cuda=True), backend="vulkan")
    out.append(("--backend vulkan not built: a stop, CUDA (built) not used", p.lib is None and "--backend vulkan: " in (p.stop or "")
                and "libstbl-vulkan.so is not built: make -C" in (p.stop or "")))
    p = pick(two, Probes(cuda=True), backend="vulkan")
    out.append(("--backend vulkan built, no Vulkan device: a stop, not CUDA", p.lib is None
                and "no Vulkan device found (stand-in: no vulkan device), which the Vulkan engine runs on" in (p.stop or "")))
    p = pick(two, Probes(cuda=True), env={"STBL_BACKEND": "hip"})
    out.append(("STBL_BACKEND=hip, no such row: a stop naming the backends", p.lib is None and "STBL_BACKEND=hip: no such backend" in (p.stop or "")
                and "has cuda, vulkan" in (p.stop or "")))
    p = pick(two, Probes(cuda=True), rows=(CUDA, VK, MTL), backend="metal")
    out.append(("--backend metal on Linux: a stop, it runs on Darwin", p.lib is None and "the Metal engine runs on Darwin, and this is Linux"
                in (p.stop or "")))
    # the model: a backend that does not run it is skipped, before anything is downloaded
    vkds = dict(VK, models=("deepseek_v41",))
    q = model_dir("Qwen4-35B-A3B", "qwen4_moe")
    pr = Probes(cuda=True, vulkan=True)
    p = pick(two, pr, rows=(CUDA, vkds), model=q)
    out.append(("Vulkan runs DeepSeek only, a Qwen checkpoint: CUDA, no probe, no line", p.row is CUDA and p.note is None and pr.calls == []))
    p = pick(vk_only, Probes(vulkan=True), rows=(CUDA, vkds), model=q)
    w = p.why() if p.lib is None else ""
    out.append(("only Vulkan built, a Qwen checkpoint: none, it says what Vulkan runs", p.lib is None
                and "it runs deepseek_v41 only, and this is qwen4_moe" in w))
    p = pick(two, Probes(cuda=True, vulkan=True), rows=(CUDA, vkds), backend="vulkan", model=q)
    out.append(("--backend vulkan, a Qwen checkpoint: a stop", p.lib is None and "it runs deepseek_v41 only" in (p.stop or "")))
    p = pick(two, Probes(cuda=True, vulkan=True), rows=(CUDA, vkds), model="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    out.append(("a repo id a model.json names: its model_type before any download (DeepSeek: both run it)",
                p.model_type() == "deepseek_v41" and p.row is CUDA and p.note is not None))
    p = pick(two, Probes(cuda=True, vulkan=True), rows=(CUDA, vkds), model="someone/unknown")
    out.append(("a repo id no model.json names: not skipped (the library says at its load)", p.model_type() is None and p.note is not None))
    # the order of the four ways
    p = pick(two, Probes(), backend="vulkan", lib="/x/libstbl.so", env={"STBL_BACKEND": "cuda"})
    out.append(("--lib over --backend over STBL_BACKEND: the path as given, the backend named for its messages",
                p.lib == "/x/libstbl.so" and p.row is VK))
    p = pick(two, Probes(vulkan=True), backend="vulkan", env={"STBL_BACKEND": "cuda"})
    out.append(("--backend over STBL_BACKEND", p.row is VK and p.named[0] == "--backend vulkan"))
    p = pick(two, Probes(vulkan=True), env={"STBL_BACKEND": "vulkan"})
    out.append(("STBL_BACKEND over the pick (CUDA would come first)", p.row is VK and p.named[0] == "STBL_BACKEND=vulkan" and p.note is None))
    p = pick(two, Probes(), lib="/x/libstbl-vulkan.so")
    out.append(("--lib alone: its backend from its file name", p.row is VK and p.lib == "/x/libstbl-vulkan.so"))
    # macOS: only its own rows
    mac = tree("mac", "libstbl.so", "libstbl-metal.dylib")
    p = pick(mac, Probes(), rows=(CUDA, VK, MTL), system="Darwin")
    out.append(("macOS: Metal, a libstbl.so there not looked at", p.row is MTL and p.note is None))
    p = pick(mac, Probes(), rows=(CUDA, VK), system="Darwin")
    w = p.why() if p.lib is None else ""
    out.append(("macOS without a Metal row: none, where the engines run", p.lib is None and "no engine library runs on Darwin" in w
                and "the CUDA engine runs on Linux" in w))
    return out


real = cases(pick)
for name, ok in real:
    check(name, ok)


def falls_back(d, probes, **kw):
    """Counter-example: a stop falls back to the first library built, as the rule says it must not."""
    p = pick(d, probes, **kw)
    if p.lib is None:
        built = [b for b in p.rows if p.built(b)]
        if built:
            p.row, p.lib = built[0], p.path(built[0])
    return p


def probes_always(d, probes, **kw):
    """Counter-example: every backend probed even when one library is built."""
    p = pick(d, probes, **kw)
    for b in p.rows:
        p.hw(b)
    return p


for mutant, must in ((falls_back, "--backend vulkan not built: a stop, CUDA (built) not used"),
                     (probes_always, "only CUDA built (the table as it is): it, no line, no probe")):
    got = dict(cases(mutant))
    check(f"counter-example {mutant.__name__}: caught by '{must}'", got[must] is False)

# ---- the messages run and serve print (choose, check)


def choose(d, rows):
    """backends.choose() with these rows, d as stbl/, on Linux: (library, stderr) or (None, the stop's text)."""
    keep = backends.HERE, backends.SYSTEM
    backends.BACKENDS[:], backends.HERE, backends.SYSTEM = list(rows), d, "Linux"
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            return backends.choose(), err.getvalue()
    except SystemExit as e:
        return None, str(e.code)
    finally:
        backends.BACKENDS[:], (backends.HERE, backends.SYSTEM) = list(ORIG), keep


here = {"probe": lambda: (True, "stand-in")}
lib, said = choose(tree("two"), (dict(CUDA, **here), dict(VK, **here)))
check("choose: two usable, CUDA, the line on stderr", lib == os.path.join(TMP, "two", "libstbl.so")
      and said.startswith("stblarge: engine: CUDA (") and "--backend vulkan" in said, said)
lib, said = choose(tree("one"), (dict(CUDA, **here), dict(VK, **here)))
check("choose: one built, nothing on stderr", lib == os.path.join(TMP, "one", "libstbl.so") and said == "", said)
lib, said = choose(tree("none"), (dict(CUDA, **here),))
check("choose: none built, a stop with each backend and More", lib is None and said.startswith("stblarge: no engine library for this machine")
      and "CUDA: " in said and said.endswith("More: stblarge doctor"), said)


def stop(lib, backend=None):
    try:
        backends.check(lib, backend)
        return None
    except SystemExit as e:
        return str(e.code)


ENV, HOST = dict(os.environ), backends.SYSTEM
os.environ.update({"PATH": os.path.join(TMP, "no-tools"), "CUDA_HOME": os.path.join(TMP, "no-cuda")})
backends.SYSTEM = "Linux"  # on a Mac, a library file with another backend's name counts as Metal's
backends.nvidia_smi.cache_clear()
s = stop(os.path.join(TMP, "none", "libstbl.so"))
check("check: not built, CUDA's words and its nvcc", "is not built: build it with make -C" in (s or "") and "nothing was downloaded" in s
      and "nvcc is neither on PATH" in s, s)
bad = os.path.join(tree("bad"), "libstbl.so")
with open(bad, "w") as f:
    f.write("not a library")
s = stop(bad)  # (no nvidia-smi on this PATH)
check("check: built, does not load, no NVIDIA GPU found: says so, and to build it again once one is there",
      "does not load" in (s or "") and "no NVIDIA GPU found (nvidia-smi not found" in s and "build it again on this machine, with make -C" in s, s)
backends.BACKENDS[:] = [CUDA, dict(VK, probe=lambda: (True, "stand-in"))]
s = stop(os.path.join(TMP, "bad", "libstbl-vulkan.so"))
check("check: a Vulkan library not built: its own make command", "build it with make -C " + os.path.join(TMP, "bad") + "/vk lib" in (s or ""), s)
os.rename(bad, os.path.join(TMP, "bad", "libstbl-vulkan.so"))
s = stop(os.path.join(TMP, "bad", "libstbl-vulkan.so"))
check("check: a Vulkan library that does not load, its device here: build it again", "build it again on this machine, with make -C" in (s or "")
      and "/vk lib" in s, s)
backends.BACKENDS[:], backends.SYSTEM = list(ORIG), HOST
os.environ.clear()
os.environ.update(ENV)
backends.nvidia_smi.cache_clear()

# ---- Metal: the entry points run and serve need, checked before a download


class Exports:
    """What ctypes.CDLL returns for a library with these entry points and no others."""

    def __init__(self, names):
        self.__dict__.update(dict.fromkeys(names, True))


def preflight(names, lib=None, system="Darwin"):
    """check()'s stop (None: it passes) on a library that exports names, its shaders found."""
    keep = backends.SYSTEM, backends.ctypes.CDLL, os.environ.get("STBL_METAL_ROOT")
    backends.SYSTEM, backends.ctypes.CDLL = system, lambda path: Exports(names)
    os.environ["STBL_METAL_ROOT"] = HERE
    try:
        return stop(lib or os.path.join(HERE, "libstbl-metal-qwen4.dylib"))
    finally:
        backends.SYSTEM, backends.ctypes.CDLL = keep[:2]
        os.environ.pop("STBL_METAL_ROOT")
        if keep[2] is not None:
            os.environ["STBL_METAL_ROOT"] = keep[2]


NEED = set(backends.ENGINE_SYMBOLS)
LEAF = {"stbl_draft_leaf", "stbl_rollback_path"}
# An older Metal library: enough for run.py, not for the server.
OLD = LEAF | {"stbl_open", "stbl_close", "stbl_step", "stbl_step_n", "stbl_prefill", "stbl_rollback", "stbl_draft", "stbl_draft_auto",
              "stbl_draft_lazy", "stbl_draft_alt", "stbl_draft_stats", "stbl_leaf_stats", "stbl_vocab", "stbl_error", "stbl_stats",
              "stbl_timing", "stbl_prefetch", "stbl_lookahead"}
reinstall = f"install it again with make -C {backends.shlex.quote(HERE)}/metal/engine install"
s = preflight(NEED)
check("Metal: every required entry point and no optional one: passes", s is None, s)
s = preflight(NEED | LEAF | {"stbl_logit_at", "stbl_top1", "stbl_sample_gpu"})
check("Metal: the optional ones too: passes", s is None, s)
for name in backends.ENGINE_SYMBOLS:
    s = preflight(NEED - {name})
    check(f"Metal without {name}: a stop that names it and how to install", f"without {name}, " in (s or "") and reinstall in s
          and "nothing was downloaded" in s and "--lib" not in s, s)
s = preflight(NEED | LEAF - {"stbl_rollback_path"})
check("Metal with a leaf and no stbl_rollback_path: a stop", "without stbl_rollback_path, " in (s or ""), s)
s = preflight(OLD, os.path.join(TMP, "one", "libstbl-metal-qwen4.dylib"))
check("an older Metal library of another checkout: a stop with all it lacks, and the file to use after the install", s is not None
      and all(name in s for name in NEED - OLD) and "stbl_head_screen_mode" in s and reinstall in s
      and f"leave --lib out or name {os.path.join(HERE, 'libstbl-metal-qwen4.dylib')}" in s, s)
s = preflight(set(), os.path.join(TMP, "one", "libstbl.so"), "Linux")
check("CUDA: no entry point is looked at before the load", s is None, s)
backends.SYSTEM, backends.ctypes.CDLL, keep = "Darwin", lambda path: Exports(OLD), (backends.SYSTEM, backends.ctypes.CDLL)
s = doctor.Host().lib_error("libstbl-metal-qwen4.dylib")
backends.SYSTEM, backends.ctypes.CDLL = keep
check("doctor on that library: what it lacks", "stbl_head_screen_mode" in (s or ""), s)

# ---- the memory limits a user gives, before a client adds its own defaults

LIMITED = "stbl_metal_open_with_limits"
ENV3 = {"STBL_CACHE_HEADROOM_GIB": "15", "STBL_CACHE_RESERVE_GIB": "2", "STBL_CACHE_MAX_GIB": "20"}


def entry(lib="/x/custom.so", system="Darwin", names=NEED, env=None, ctx=32768, **kw):
    with patch.object(backends, "SYSTEM", system), patch.dict(os.environ, env or {}, clear=True):
        try:
            return backends.open_entry(lib, None, Exports(names), ctx=ctx, **kw)
        except SystemExit as e:
            return str(e.code)


for kw in ({}, {"reserve": 0.0}, {"session_budget": 2}, {"env": {"STBL_GLOBAL_RESERVE_GIB": "0"}},
           {"reserve": 0.0, "env": {"STBL_GLOBAL_RESERVE_GIB": "4"}}, {"env": dict.fromkeys(ENV3, "")},
           {"env": {"STBL_CACHE_RESERVE_GIB": "0", "STBL_CACHE_MAX_GIB": "0e9"}}):
    check(f"Metal defaults, also on the older library: {kw}", entry(**kw) == entry(names=NEED | {LIMITED}, **kw) == "stbl_open")
for kw in ({"reserve": 4.5}, {"env": {"STBL_GLOBAL_RESERVE_GIB": "4.5"}}, {"env": {"STBL_CACHE_HEADROOM_GIB": "0"}},
           {"env": {"STBL_CACHE_RESERVE_GIB": "2"}}, {"env": {"STBL_CACHE_MAX_GIB": "20"}}, {"env": ENV3}):
    s = entry(**kw)
    check(f"Metal cache budget: {kw}", entry(names=NEED | {LIMITED}, **kw) == LIMITED)
    check(f"Metal old library with {kw}: reinstall", LIMITED in s and "metal/engine install" in s, s)
for key in ENV3:
    for bad in ("-1", "nan", "inf", "3G", "0_0", str(2**34), "1e-325", "-1e-999"):
        s = entry(names=NEED | {LIMITED}, env={key: bad})
        check(f"invalid Metal budget: {key}={bad}", key in s and "GiB" in s, s)
s = entry(names=NEED | {LIMITED}, env={"STBL_CACHE_MAX_GIB": "1e-10"})
check("a positive cache cap cannot round to no limit", "smaller than one byte" in s, s)
with contextlib.redirect_stderr(io.StringIO()) as log:
    s = entry(reserve=4, experts=256)
check("Metal: explicit slots override automatic sizing, also on an old library", s == "stbl_open" and "--experts" in log.getvalue())
check("Metal: nonpositive expert count uses automatic sizing", entry(names=NEED | {LIMITED}, reserve=4, experts=-1) == LIMITED)
check("Metal: expert count cannot wrap to zero", "--experts" in entry(reserve=4, experts=2**32))
for ctx in (0, -1, 2**32 + 4096):
    check(f"Metal: invalid or wrapped context {ctx}", "--ctx" in entry(reserve=4, ctx=ctx))
got = [backends.given_features(**{"env": {}, **kw}) for kw in (
    {}, {"parallel": 4, "prefill": "fast", "images": ["a.png"]}, {"env": {"STBL_PF_FAST": "2", "STBL_QW_LEAF": "1"}},
    {"env": {"STBL_PF_FAST": "2"}, "prefill": "exact"}, {"env": {"STBL_PF_FAST": "0", "STBL_QW_LEAF": ""}})]
check("the features given, which --prefill exact and values that turn one off are not",
      got == [[], ["--parallel 4", "--prefill fast", "--image"], ["STBL_PF_FAST=2", "STBL_QW_LEAF=1"], [], []], got)
for b in (CUDA, VK):
    check(f"{b['label']} with a reserve keeps stbl_open", entry(b["lib"], "Linux", reserve=4, env=ENV3) == "stbl_open")

# ---- the Metal device probe


def probe(version):
    """apple_gpu() on an arm64 Mac of this macOS version, from a directory that holds a ctypes.py of its own."""
    d, here, keep = tree("planted"), os.getcwd(), (backends.SYSTEM, backends.platform)
    with open(os.path.join(d, "ctypes.py"), "w") as f:
        f.write("open('ran', 'w').close()\n")
    backends.SYSTEM = "Darwin"
    backends.platform = types.SimpleNamespace(machine=lambda: "arm64", mac_ver=lambda: (version, ("", "", ""), "arm64"))
    os.chdir(d)
    try:
        return *backends.apple_gpu.__wrapped__(), os.path.exists("ran")
    finally:
        os.chdir(here)
        backends.SYSTEM, backends.platform = keep


found, detail, ran = probe("15.0")
check("the probe imports nothing from the current directory", not ran and "macOS 15.0" in detail, (found, detail, ran))
found, detail, ran = probe("14.7.1")
check("macOS before 15 has no Metal Shading Language 3.2", not found and "needs macOS 15 or later" in detail, detail)

# ---- stblarge doctor: the engine line, the picked backend's own lines


class Host(doctor.Host):
    def __init__(self, where, sysname, found):
        super().__init__(os.path.join(TMP, "root"), {"HOME": TMP, "STBL_STATE_DIR": os.path.join(TMP, "state")})
        self.where, self.sysname, self.found = where, sysname, found

    def system(self): return self.sysname, "1.0-test", "arm64"
    def probe(self, b): return Probes(**self.found)(b)
    def lib_error(self, lib): return None
    def package(self, name): return "99"
    def python(self): return (3, 12, 3)
    def hostname(self): return "test"


def doc(h, rows, *argv):
    backends.BACKENDS[:] = list(rows)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = doctor.main(["--json", *argv], h)
    finally:
        backends.BACKENDS[:] = list(ORIG)
    j = json.loads(out.getvalue())
    return code, {r["check"]: r for r in j["checks"]}, [r["check"] for r in j["checks"]]


d = doctor.Doctor(Host(tree("two"), "Linux", {"vulkan": True}))
backends.BACKENDS[:] = [CUDA, VK]
d.engine()
backends.BACKENDS[:] = list(ORIG)
r = {x["check"]: x for x in d.rows}
check("doctor, both built, no NVIDIA GPU: Vulkan picked, its own GPU line, each backend in the engine line",
      r.get("GPU", {}).get("now") == "the Vulkan row's own GPU line" and r["engine"]["status"] == "ok"
      and "CUDA: built, no NVIDIA GPU found" in r["engine"]["now"] and r["engine"]["now"].endswith("Picked: Vulkan")
      and r["engine library"]["now"].endswith("libstbl-vulkan.so"), d.rows)
code, r, names = doc(Host(tree("mac"), "Darwin", {}), (CUDA, VK, MTL))
check("doctor on macOS with a Metal row: Metal's own checks, no io_uring or /proc lines", "machine" in r and "io_uring" not in r
      and "memory" not in r and r["engine"]["now"].endswith("Picked: Metal") and r["engine library"]["status"] == "ok", (code, r))
code, r, names = doc(Host(tree("mac"), "Darwin", {}), (CUDA,))
check("doctor on macOS without one: exit 2, nothing checked", code == 2 and r == {}, (code, r))

QW = backends.METAL
qwen, deepseek = "Qwen/Qwen4-35B-A3B", "deepseek-ai/DeepSeek-V4.1-Flash-1214"
d = tree("metal", QW["lib"], "libstbl.so")
p = pick(d, Probes(**{QW["name"]: True}), rows=ORIG, system="Darwin", backend=QW["name"], model=qwen)
check("Metal selects its own library", p.lib == os.path.join(d, "libstbl-metal-qwen4.dylib"), p.stop)
p = pick(d, Probes(), rows=ORIG, system="Darwin", lib=os.path.join(d, QW["lib"]), backend="cuda", model=deepseek)
check("--lib on macOS: naming CUDA cannot skip Metal's model check", p.lib is None and "qwen4_moe only" in p.stop, p.stop)
p = pick(d, Probes(), rows=ORIG, system="Linux", lib=os.path.join(d, CUDA["lib"]), env={"STBL_BACKEND": QW["name"]}, model=deepseek)
check("--lib on Linux: a Metal environment setting cannot restrict CUDA's models", p.row is CUDA and p.lib is not None, p.stop)
d = tree("metal-unidentified", "libstbl.so")
p = pick(d, Probes(**{QW["name"]: True}), rows=ORIG, system="Darwin", backend=QW["name"], model=qwen)
check("Metal does not take CUDA's libstbl.so", p.lib is None and "install" in p.stop, p.stop)

# Two Metal engines on one Mac, each with its own library and models, in either order of the rows.
both = tree("metal-both", QW["lib"], MTL["lib"])
probes = Probes(**{QW["name"]: True, "metal": True})
for rows in ((CUDA, QW, MTL), (CUDA, MTL, QW)):
    which = f"two Metal engines, {rows[1]['name']} first"
    for model, row in ((qwen, QW), (deepseek, MTL)):
        p = pick(both, probes, rows=rows, system="Darwin", model=model)
        check(f"{which}, {model}: {row['name']}", p.row is row and p.lib == os.path.join(both, row["lib"]), p.stop)
    p = pick(both, probes, rows=rows, system="Darwin", backend="metal", model=qwen)
    check(f"{which}: --backend metal is not {QW['name']}", p.lib is None and "it runs deepseek_v41 only" in (p.stop or ""), p.stop)
    keep, backends.SYSTEM, backends.BACKENDS[:] = backends.SYSTEM, "Darwin", list(rows)
    try:
        got = [backends.row_of(os.path.join(both, b["lib"]))["name"] for b in (QW, MTL)]
        limits = entry(os.path.join(both, MTL["lib"]), reserve=4)
        other = backends.row_of("/x/custom.dylib")
    finally:
        backends.SYSTEM, backends.BACKENDS[:] = keep, ORIG
    check(f"{which}: a library is known by its file name", got == [QW["name"], "metal"], got)
    check(f"{which}: the other one's library keeps its memory limits", limits == "stbl_open", limits)
    check(f"{which}: a library of another name on macOS is no CUDA library", other is rows[1], other["name"])

# ---- the rows: the fields a contributor fills in, the file names, the order
need = {"name", "label", "system", "lib", "build", "device", "models", "probe", "doctor"}
for b in backends.BACKENDS:
    check(f"row {b['name']}: every field", need <= set(b) and callable(b["probe"]) and callable(b["doctor"]), sorted(set(b)))
    want = "libstbl.so" if b["name"] == "cuda" else f"libstbl-{b['name']}" + (".dylib" if b["system"] == "Darwin" else ".so")
    check(f"row {b['name']}: its library is stbl/{want}", b["lib"] == want, b["lib"])
order = ["cuda", "hip", "vulkan", "metal", "metal-qwen4"]
names = [b["name"] for b in backends.BACKENDS]
check("rows in the order they are tried: CUDA, HIP, Vulkan (Metal: macOS)", names == [n for n in order if n in names], names)

# ---- the real Vulkan row: parser, software-device filtering, ICD fallback, and real CLI behavior
vk_summary_hw = """==========
VULKANINFO
==========

Devices:
========
GPU0:
\tapiVersion         = 1.4.363 (4211051)
\tdriverVersion      = 26.3.0 (109064192)
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Test Unified GPU
\tdriverName         = Mesa Vulkan
\tdriverInfo         = Mesa 26.3.0
GPU1:
\tapiVersion         = 1.3.289 (4206881)
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 19.1.0, 256 bits)
"""
parsed_hw = backends._parse_vulkaninfo_summary(vk_summary_hw)
check("vulkaninfo parser: reads hardware GPU and CPU entry", len(parsed_hw) == 2 and parsed_hw[0][0] == "Test Unified GPU"
      and parsed_hw[0][1] == "1.4.363" and parsed_hw[1][3] == "PHYSICAL_DEVICE_TYPE_CPU", parsed_hw)
check("vulkan probe: formats hardware device", backends.vulkan([("Test Unified GPU", "1.4.363", "Mesa 26.3.0")])
      == (True, "Test Unified GPU (Vulkan 1.4.363, Mesa 26.3.0)"))
check("vulkan probe: rejects missing/reason string", backends.vulkan("vulkaninfo not found")[0] is False)
icd_dir = os.path.join(TMP, "vk-icd")
os.makedirs(icd_dir, exist_ok=True)
with open(os.path.join(icd_dir, "lvp_icd.json"), "w") as f:
    json.dump({"ICD": {"library_path": "/usr/lib/libvulkan_lvp.so", "api_version": "1.3.289"}}, f)
with open(os.path.join(icd_dir, "radeon_icd.json"), "w") as f:
    json.dump({"ICD": {"library_path": "/usr/lib/libvulkan_radeon.so", "api_version": "1.4.300"}}, f)
fake_dri = os.path.join(TMP, "renderD128")
open(fake_dri, "w").close()
icd_found = backends._vulkan_icd_devices(env={"VK_DRIVER_FILES": icd_dir}, dev_globs=(fake_dri, os.path.join(TMP, "no-nv*")))
check("vulkan ICD fallback: ignores llvmpipe/lvp and finds hardware ICD", icd_found == [("radeon_icd", "1.4.300", "/usr/lib/libvulkan_radeon.so")], icd_found)
# vulkaninfo missing, failing, working, over a machine whose first driver manifest is another GPU's: a manifest's name is never the GPU's


def probed(info=None):
    """backends.vulkan() with that vulkaninfo script alone on PATH (None: none)"""
    d = tempfile.mkdtemp(dir=TMP)
    if info:
        with open(os.path.join(d, "vulkaninfo"), "w") as f:
            f.write("#!/bin/sh\n" + info)
        os.chmod(os.path.join(d, "vulkaninfo"), 0o755)
    old = os.environ["PATH"], backends._vulkan_icd_devices
    os.environ["PATH"], backends._vulkan_icd_devices = d, lambda: [("asahi_icd", "1.4.318", "libvulkan_asahi.so"), ("nvidia_icd", "1.4.312", "libGLX_nvidia.so.0")]
    backends.vulkan_devices.cache_clear()
    try:
        return backends.vulkan()
    finally:
        os.environ["PATH"], backends._vulkan_icd_devices = old
        backends.vulkan_devices.cache_clear()


got = probed()
check("vulkan probe, manifests only: still found, not named after a manifest, what to install", got == (
    True, "not identified, a driver is installed (Vulkan 1.4.318, vulkaninfo not found: install vulkan-tools to see which GPU)"), got)
got = probed("echo no display >&2; exit 1\n")
check("vulkan probe, vulkaninfo fails: still found, not named after a manifest, its error", got == (
    True, "not identified, a driver is installed (Vulkan 1.4.318, vulkaninfo exited 1: ['no display'])"), got)
got = probed("while IFS= read -r l; do echo \"$l\"; done <<'EOF'\n" + vk_summary_hw + "EOF\n")
check("vulkan probe, vulkaninfo works: the GPU it names", got == (True, "Test Unified GPU (Vulkan 1.4.363, Mesa 26.3.0)"), got)
check("real table includes vulkan row for deepseek_v41 only", any(b["name"] == "vulkan" and b["models"] == ("deepseek_v41",) for b in backends.BACKENDS))

# ---- the commands: --backend, STBL_BACKEND, the list line (fresh processes, as the stblarge entry point runs)


def cli(args, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("STBL_", "HF_"))}
    e.update({"HOME": os.path.join(TMP, "home"), "HF_HUB_CACHE": os.path.join(TMP, "hub"), "HF_HUB_OFFLINE": "1", **env})
    p = subprocess.run([sys.executable, os.path.join(HERE, "cli.py"), *args], capture_output=True, text=True, env=e, cwd=TMP, timeout=120)
    return p.returncode, p.stdout + p.stderr


ds = model_dir("DeepSeek-V4.1-Flash-1214", "deepseek_v41")
rc, out = cli(["run", ds, "-p", "x", "--backend", "hip"])
check("stblarge run --backend hip (no such row): a stop before anything else, no traceback", rc != 0 and "--backend hip: no such backend" in out
      and "Traceback" not in out, out[-600:])
rc, out = cli(["serve", ds, "--port", "1"], STBL_BACKEND="hip")
check("stblarge serve with STBL_BACKEND=hip: the same stop", rc != 0 and "STBL_BACKEND=hip: no such backend" in out and "Traceback" not in out,
      out[-600:])
rc, out = cli(["list"], STBL_BACKEND="hip")
check("stblarge list: the engine line last", rc == 0 and out.strip().splitlines()[-1].startswith("engine: STBL_BACKEND=hip: no such backend"),
      out[-600:])
q_cli = model_dir("Qwen4-35B-A3B", "qwen4_moe")
rc, out = cli(["run", q_cli, "-p", "x", "--backend", "vulkan"])
check("stblarge run --backend vulkan on Qwen: stops cleanly naming deepseek_v41 or build step, no traceback",
      rc != 0 and "--backend vulkan:" in out and ("deepseek_v41" in out or "make -C" in out or "engine runs on Linux" in out) and "Traceback" not in out, out[-600:])
rc, out = cli(["run", "--help"])
check("stblarge run --help: --backend", rc == 0 and "--backend NAME" in out and "--lib SO" in out, out[-600:])

print(f"test_backends: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
