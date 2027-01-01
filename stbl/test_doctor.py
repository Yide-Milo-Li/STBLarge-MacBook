"""stblarge doctor on stand-in machines: each check met and not met, the exit status, --json, and that it writes nothing. No GPU,
no Linux, no weights and no network needed: the machine's files (/proc, /sys) come from a directory of stand-in files and its
calls (io_uring_setup, nvidia-smi, libcuda, the limits) from a Host that answers them (python3 stbl/test_doctor.py)."""

import contextlib
import errno
import hashlib
import io
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = os.path.realpath(tempfile.mkdtemp(prefix="stbl-doctor-"))  # left in place
os.environ["HF_HUB_CACHE"] = os.path.join(TMP, "hub")  # an empty cache: a repo id is looked for here only
os.environ["HOME"] = os.path.join(TMP, "home")  # and not in this machine's own model directories (model.json "dir": ~/models/...)
import doctor  # noqa: E402

FAILED = []
GIB = 2**30
MEMINFO = "MemTotal: {t} kB\nMemFree: 1000 kB\nMemAvailable: {a} kB\nSwapTotal: 16777212 kB\nSwapFree: 12242004 kB\n"


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


class Fake(doctor.Host):
    """A DGX Spark-like Linux machine, every answer changeable."""

    def __init__(self, name, **kw):
        root = os.path.join(TMP, name)
        os.makedirs(os.path.join(root, "proc/sys/kernel"), exist_ok=True)
        os.makedirs(os.path.join(root, "proc/driver/nvidia"), exist_ok=True)
        state = os.path.join(TMP, name + "-state")
        os.makedirs(state, exist_ok=True)
        cuda = os.path.join(TMP, name + "-cuda")
        os.makedirs(cuda, exist_ok=True)
        with open(os.path.join(cuda, "version.json"), "w") as f:
            json.dump({"cuda": {"name": "CUDA SDK", "version": kw.pop("toolkit", "13.0.3")}}, f)
        where = os.path.join(TMP, name + "-stbl")  # the engine libraries' directory
        os.makedirs(where, exist_ok=True)
        if kw.pop("built", True):
            open(os.path.join(where, "libstbl.so"), "wb").close()
        if kw.pop("built_vk", False):
            open(os.path.join(where, "libstbl-vulkan.so"), "wb").close()
        super().__init__(root, {"HOME": TMP, "STBL_STATE_DIR": state, "CUDA_HOME": cuda, **kw.pop("env", {})})
        self.where, self.state = where, state
        files = {"proc/meminfo": MEMINFO.format(t=121 * 2**20, a=115 * 2**20), "proc/sys/kernel/io_uring_disabled": "0\n",
                 "proc/self/status": "Name:\tpython3\nCapEff:\t0000000000000000\n",
                 "proc/self/cgroup": "0::/user.slice/user-1000.slice/session-3.scope\n",
                 "sys/fs/cgroup/user.slice/user-1000.slice/session-3.scope/memory.swap.max": "max\n",
                 "proc/driver/nvidia/version": "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.178.04\n"}
        files.update(kw.pop("files", {}))
        for p, text in files.items():
            if text is not None:
                os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True)
                with open(os.path.join(root, p), "w") as f:
                    f.write(text)
        self.a = {"sys": ("Linux", "6.17.0-test", "aarch64"), "page": 4096, "memlock": (-1, -1), "uring": 0,
                  "smi": [("NVIDIA GB10", "12.1", "580.178.04")], "vk": "vulkaninfo not found", "cudav": 13000, "lib_error": None, "odirect": 0,
                  "py": (3, 12, 3), "pkgs": {"tokenizers": "0.22.2", "numpy": "2.5.3", "huggingface_hub": "0.36.2", "torch": "2.15.0",
                                             "transformers": "4.57.6", "sympy": "1.14.0", "safetensors": "0.8.0", "pillow": "12.3.0"},
                  "host": "spark-test", "user": "someone", "scope": None, **kw}

    def system(self): return self.a["sys"]
    def hostname(self): return self.a["host"]
    def page_size(self): return self.a["page"]
    def memlock(self): return self.a["memlock"]
    def uring(self): return self.a["uring"]
    def smi(self): return self.a["smi"]
    def vulkan_devices(self): return self.a["vk"]
    def probe(self, b):
        if b["name"] == "vulkan":
            return doctor.backends.vulkan(self.a["vk"])
        return doctor.backends.nvidia(self.a["smi"])
    def scope(self): return self.a["scope"]
    def cuda_driver(self): return self.a["cudav"]
    def lib_error(self, lib): return self.a["lib_error"]
    def o_direct(self, path): return self.a["odirect"]
    def package(self, name): return self.a["pkgs"].get(name)
    def python(self): return self.a["py"]
    def user(self): return self.a["user"]
    def group(self, gid): return "iouring"


def run(host, *argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = doctor.main(list(argv), host)
    return code, out.getvalue()


def rows(host, *argv):
    code, text = run(host, "--json", *argv)
    j = json.loads(text)
    return code, {r["check"]: r for r in j["checks"]}, j


def calib(host, key_host, drive="259:2 SAMSUNG X", provisional=0):
    with open(os.path.join(host.state, "calib.json"), "w") as f:
        f.write('{\n"%s | %s | NVIDIA GB10": {"disk_gbps": 10.670, "t0_ms": 0.3081, "b_dev_gbps": 172.5, "b_host_gbps": 159.5, '
                '"wake_us": 103.2, "provisional": %d}\n}\n' % (key_host, drive, provisional))


def shard(path, tensors, cut=0):
    """A safetensors file: header + data, cut bytes short."""
    off, head = 0, {}
    for name, n in tensors:
        head[name] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"\0" * (off - cut))


def checkpoint(name, model_type, extra_files=(), shards=2, cut=False):
    d = os.path.join(TMP, "models", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"model_type": model_type, **({"quantization_config": {"quant_method": "fp8"}} if model_type == "deepseek_v41" else {})}, f)
    for p in ["tokenizer.json", *extra_files]:
        os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
        open(os.path.join(d, p), "w").close()
    wm = {}
    for i in range(shards):
        s = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        shard(os.path.join(d, s), [(f"w{i}", 4096)], cut=100 if cut and i == shards - 1 else 0)
        wm[f"w{i}"] = s
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": wm}, f)
    return d


def tree_digest(*dirs):
    h = hashlib.sha256()
    for top in dirs:
        for root, ds, fs in sorted(os.walk(top)):
            ds.sort()
            for n in sorted(fs) + sorted(ds):
                p = os.path.join(root, n)
                st = os.lstat(p)
                h.update(f"{p} {st.st_size} {st.st_mtime_ns} {st.st_mode}".encode())
                if os.path.isfile(p):
                    h.update(open(p, "rb").read())
    return h.hexdigest()


# ---- the machine
h = Fake("spark")
calib(h, "spark-test")
code, r, j = rows(h)
check("a Spark-like machine: exit 0, every check ok", code == 0 and all(x["status"] == "ok" for x in r.values())
      and set(r) >= {"io_uring", "locked memory", "page size", "GPU", "engine", "engine library", "memory", "swap", "python packages",
                     "read speed"}, f"{code} {[(k, x['status']) for k, x in r.items()]}")
check("swap in a login session: ok, the scope, the engine killed first", "memory.swap.max max (session-3.scope)" in r["swap"]["now"]
      and "systemd user scope with MemorySwapMax=0" in r["swap"]["now"] and "oom_score_adj to 1000" in r["swap"]["now"], r["swap"])
check("--json: system, checks, exit, summary", j["exit"] == 0 and j["system"][0] == "Linux" and j["container"] is False and "summary" in j)
code, text = run(h)
check("the plain report: one line a check and a summary", code == 0 and text.startswith("stblarge doctor: Linux")
      and "0 FAIL, 0 warn" in text.splitlines()[-1] and "ok    io_uring" in text, text)

SV = "user.slice/user-1000.slice/user@1000.service/app.slice/x.service"
c, r, _ = rows(Fake("swap0", files={"proc/self/cgroup": f"0::/{SV}\n", f"sys/fs/cgroup/{SV}/memory.swap.max": "0\n"}))
check("memory.swap.max 0: ok", c == 0 and r["swap"]["status"] == "ok" and "x.service" in r["swap"]["now"], r["swap"])
c, r, _ = rows(Fake("swapup", files={"proc/self/cgroup": f"0::/{SV}\n", f"sys/fs/cgroup/{SV}/memory.swap.max": "max\n",
                                     "sys/fs/cgroup/user.slice/memory.swap.max": "0\n"}))
check("an enclosing cgroup's memory.swap.max 0: ok", c == 0 and r["swap"]["status"] == "ok", r["swap"])
c, r, _ = rows(Fake("swapsv", files={"proc/self/cgroup": f"0::/{SV}\n", f"sys/fs/cgroup/{SV}/memory.swap.max": "max\n"}))
check("swap in a service: note, MemorySwapMax=0 in the unit, the engine killed first", c == 0 and r["swap"]["status"] == "note"
      and r["swap"]["fix"] == "MemorySwapMax=0 in x.service" and "oom_score_adj to 1000" in r["swap"]["now"], r["swap"])
UNMET = __import__("run").NOSWAP_UNMET
UNMET["service"] = "stop"
c, r, _ = rows(Fake("swapsvstop", files={"proc/self/cgroup": f"0::/{SV}\n", f"sys/fs/cgroup/{SV}/memory.swap.max": "max\n"}))
UNMET["service"] = "run"
check("swap in a service where run.NOSWAP_UNMET stops: FAIL, exit 2", c == 2 and r["swap"]["status"] == "FAIL", r["swap"])
c, r, _ = rows(Fake("swapnoscope", scope="Failed to connect to bus: No medium found"))
check("no user scope: note, why", c == 0 and r["swap"]["status"] == "note" and "No medium found" in r["swap"]["now"], r["swap"])
c, r, _ = rows(Fake("swapoff", env={"STBL_NOSWAP": "0"}))
check("STBL_NOSWAP=0: note, oom_score_adj left alone", c == 0 and r["swap"]["status"] == "note" and "STBL_NOSWAP=0" in r["swap"]["now"]
      and "oom_score_adj" not in r["swap"]["now"], r["swap"])
c, r, _ = rows(Fake("swapctr", files={".dockerenv": "", "proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.swap.max": "max\n"}))
check("swap in a container: note, --memory-swap", r["swap"]["status"] == "note" and "--memory-swap" in r["swap"]["fix"], r["swap"])
c, r, _ = rows(Fake("swapctr0", files={".dockerenv": "", "proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.swap.max": "0\n"}))
check("a container with --memory-swap = --memory: ok", r["swap"]["status"] == "ok", r["swap"])
c, r, _ = rows(Fake("swapv1", files={"proc/self/cgroup": "1:memory:/user.slice\n"}))
check("no cgroup v2: note, exit 0", c == 0 and r["swap"]["status"] == "note" and r["swap"]["now"].startswith("no cgroup v2"), r["swap"])

c, r, _ = rows(Fake("eperm", uring=errno.EPERM, files={".dockerenv": ""}))
check("io_uring blocked in a container: FAIL, the seccomp file", c == 2 and r["io_uring"]["status"] == "FAIL"
      and "seccomp-io_uring.json" in r["io_uring"]["fix"], r["io_uring"])
c, r, _ = rows(Fake("dis2", uring=1, files={"proc/sys/kernel/io_uring_disabled": "2\n"}))
check("io_uring_disabled 2: FAIL, the sysctl", c == 2 and "kernel.io_uring_disabled=0" in r["io_uring"]["fix"], r["io_uring"])
c, r, _ = rows(Fake("dis1", uring=1, files={"proc/sys/kernel/io_uring_disabled": "1\n", "proc/sys/kernel/io_uring_group": "990\n"}))
check("io_uring_disabled 1: FAIL, the group to join", c == 2 and "usermod -aG iouring someone" in r["io_uring"]["fix"], r["io_uring"])
c, r, _ = rows(Fake("nosys", uring=errno.ENOSYS))
check("no io_uring in the kernel: FAIL", c == 2 and "no io_uring" in r["io_uring"]["now"], r["io_uring"])

need4k = 16 * 548 * 4096  # 16 stages of 2,244,608 bytes, 548 pages of 4 KiB each
c, r, _ = rows(Fake("ml8", memlock=(8 << 20, 8 << 20)))
check("memlock 8 MiB: warn, exit 1, the limits.d line", c == 1 and r["locked memory"]["status"] == "warn"
      and f"{need4k >> 10} KiB" in r["locked memory"]["now"] and "memlock unlimited" in r["locked memory"]["fix"], r["locked memory"])
c, r, _ = rows(Fake("mlpam", memlock=(8 << 20, 8 << 20), files={"etc/security/limits.d/99-x.conf": "*   hard    memlock   unlimited\n"}))
check("limits.d allows it, this session did not get it: says so", r["locked memory"]["status"] == "warn"
      and "already give unlimited" in r["locked memory"]["fix"] and "99-x.conf" in r["locked memory"]["fix"], r["locked memory"])
c, r, _ = rows(Fake("mlpamuser", memlock=(8 << 20, 8 << 20), files={
    "etc/security/limits.conf": "*  hard memlock unlimited\n", "etc/security/limits.d/50-u.conf": "someone - memlock 8192\n"}))
check("a line for the user over a '*' line: the limits.d line to add", "sudo tee" in r["locked memory"]["fix"], r["locked memory"])
c, r, _ = rows(Fake("mlok", memlock=(8 << 20, need4k)))
check("memlock exactly the 16 buffers: ok", r["locked memory"]["status"] == "ok", r["locked memory"])
c, r, _ = rows(Fake("mlless", memlock=(8 << 20, need4k - 4096)))
check("memlock one page short: warn", r["locked memory"]["status"] == "warn", r["locked memory"])
c, r, _ = rows(Fake("mldepth", memlock=(8 << 20, 8 << 20), env={"STBL_URING_DEPTH": "3"}))
check("STBL_URING_DEPTH=3 fits in 8 MiB: ok", r["locked memory"]["status"] == "ok", r["locked memory"])
c, r, _ = rows(Fake("ml64k", memlock=(need4k, need4k), page=65536))
check("64 KiB pages: 35 pages a stage, so the 4 KiB count is short", r["locked memory"]["status"] == "warn"
      and f"{16 * 35 * 65536 >> 10} KiB" in r["locked memory"]["now"], r["locked memory"])
c, r, _ = rows(Fake("mlcap", memlock=(8 << 20, 8 << 20), files={"proc/self/status": "CapEff:\t0000000000004000\n"}))
check("CAP_IPC_LOCK: ok whatever the limit", r["locked memory"]["status"] == "ok", r["locked memory"])
c, r, _ = rows(Fake("mlctr", memlock=(8 << 20, 8 << 20), files={".dockerenv": ""}))
check("memlock in a container: --ulimit memlock=-1", "--ulimit memlock=-1" in r["locked memory"]["fix"], r["locked memory"])
d = doctor.Doctor(Fake("mlgdec", memlock=(-1, 64 << 20)))
d.memlock(32)
check("48 buffers (an x64 copy's 32 more) need more than 64 MiB", d.rows[0]["status"] == "warn" and "48 read buffers" in d.rows[0]["now"],
      d.rows[0])

for v, row in (("12.3.0", False), ("12.9", False), ("13.0.0", True), (None, False)):
    h = Fake("pil" + str(v))
    h.a["pkgs"]["pillow"] = v
    c, r, _ = rows(h)
    got = r.get("image libraries")
    check(f"Pillow {v}: {'a note, and the version to go back to' if row else 'no image row'}", c == 0 and bool(got) == row
          and (not row or got["status"] == "note" and "pillow 13.0.0 (checked below 13)" in got["now"] and "'pillow>=12.3.0,<13'" in got["fix"]), got)
for v, want in (("0", "FAIL"), ("abc", "FAIL"), ("2", "ok"), ("1", "ok"), ("", "ok")):
    c, r, _ = rows(Fake("pg" + (v or "unset"), page=65536, env={"STBL_UPLOAD_STAGE": v} if v else {}))
    check(f"64 KiB pages, STBL_UPLOAD_STAGE={v!r}: {want}", r["page size"]["status"] == want, r["page size"])
c, r, _ = rows(Fake("pg4k0", env={"STBL_UPLOAD_STAGE": "0"}))
check("4 KiB pages, STBL_UPLOAD_STAGE=0: ok", r["page size"]["status"] == "ok", r["page size"])

c, r, _ = rows(Fake("nogpu", smi="nvidia-smi not found", files={".dockerenv": ""}))
check("no GPU in a container: FAIL, --gpus all", c == 2 and "--gpus all" in r["GPU"]["fix"], r["GPU"])
c, r, _ = rows(Fake("sm86", smi=[("NVIDIA A10", "8.6", "580.1")]))
check("compute capability 8.6: FAIL", c == 2 and r["GPU"]["status"] == "FAIL", r["GPU"])
c, r, _ = rows(Fake("sm90", smi=[("NVIDIA H100", "9.0", "580.1")]))
check("compute capability 9.0: ok", r["GPU"]["status"] == "ok", r["GPU"])
c, r, _ = rows(Fake("cu12", cudav=12080))
check("driver CUDA 12.8, toolkit 13.0.3: FAIL", c == 2 and r["GPU"]["status"] == "FAIL" and "13.0.3" in r["GPU"]["now"], r["GPU"])
c, r, _ = rows(Fake("cu131", toolkit="13.1.0"))
check("driver CUDA 13.0, toolkit 13.1: ok (same major)", r["GPU"]["status"] == "ok", r["GPU"])

c, r, _ = rows(Fake("nolib", built=False))
check("library not built: FAIL, make", c == 2 and r["engine"]["status"] == "FAIL" and r["engine"]["fix"].startswith("make -C")
      and "CUDA: not built, NVIDIA GPU: NVIDIA GB10" in r["engine"]["now"] and "engine library" not in r, r["engine"])
c, r, _ = rows(Fake("cudaenv", env={"STBL_BACKEND": "cuda"}))
check("STBL_BACKEND=cuda: picked, said", c == 0 and r["engine"]["now"].endswith("Picked: CUDA (STBL_BACKEND=cuda)"), r["engine"])
c, r, _ = rows(Fake("hipenv", env={"STBL_BACKEND": "hip"}))
check("STBL_BACKEND of no backend here: FAIL, not another", c == 2 and r["engine"]["status"] == "FAIL" and "no such backend" in r["engine"]["now"]
      and "engine library" not in r, r["engine"])
h_vk = Fake("vkgpu", built=False, built_vk=True, smi="nvidia-smi not found", vk=[("Test Unified GPU", "1.4.363", "Mesa 26.3.0")])
calib(h_vk, "spark-test")
c, r, _ = rows(h_vk)
check("Vulkan-only Linux machine: exit 0, Vulkan GPU and libstbl-vulkan.so ok",
      c == 0 and r["GPU"]["status"] == "ok" and "Vulkan 1.4.363" in r["GPU"]["now"]
      and r["engine"]["now"].endswith("Picked: Vulkan") and r["engine library"]["now"].endswith("libstbl-vulkan.so"), r)
c, r, _ = rows(Fake("vk12", built=False, built_vk=True, smi="nvidia-smi not found", vk=[("Old GPU", "1.2.199", "Mesa 22.0")]))
check("Vulkan 1.2 GPU: FAIL below Vulkan 1.3", c == 2 and r["GPU"]["status"] == "FAIL" and "below Vulkan 1.3" in r["GPU"]["now"], r["GPU"])
c, r, _ = rows(Fake("vknodev", built=False, built_vk=True, smi="nvidia-smi not found", vk="vulkaninfo not found", env={"STBL_BACKEND": "vulkan"}))
check("STBL_BACKEND=vulkan with no Vulkan GPU: FAIL", c == 2 and r["GPU"]["status"] == "FAIL" and r["engine"]["status"] == "FAIL", (r["GPU"], r["engine"]))
c, r, _ = rows(Fake("badlib", lib_error="libcudart.so.13: cannot open shared object file"))
check("library does not load: FAIL with the loader's words", c == 2 and "libcudart" in r["engine library"]["now"], r["engine library"])

c, r, _ = rows(Fake("mem3", files={"proc/meminfo": MEMINFO.format(t=121 * 2**20, a=3 * 2**20)}))
check("3 GiB available: FAIL (below the 4.1 GiB headroom)", c == 2 and r["memory"]["status"] == "FAIL", r["memory"])
c, r, _ = rows(Fake("mem5", files={"proc/meminfo": MEMINFO.format(t=121 * 2**20, a=5 * 2**20)}))
check("5 GiB available: ok", r["memory"]["status"] == "ok", r["memory"])

h = Fake("nonumpy")
del h.a["pkgs"]["numpy"]
c, r, _ = rows(h)
check("numpy missing: FAIL, the pip line", c == 2 and "'numpy>=" in r["python packages"]["fix"], r["python packages"])
h = Fake("oldtok")
h.a["pkgs"]["tokenizers"] = "0.21.0"
c, r, _ = rows(h)
check("tokenizers older than tested: note", c == 0 and r["python packages"]["status"] == "note", r["python packages"])
h = Fake("notorch")
del h.a["pkgs"]["torch"]
c, r, _ = rows(h)
check("torch (dev extra) missing: note, not a warn", c == 0 and r["optional packages"]["status"] == "note"
      and "torch" in r["optional packages"]["now"], r.get("optional packages"))
c, r, _ = rows(Fake("py311", py=(3, 11, 9)))
check("Python 3.11: FAIL", c == 2 and r["python"]["status"] == "FAIL", r.get("python"))

h = Fake("calother")
calib(h, "another-host")
c, r, _ = rows(h)
check("calib.json of another host: note, not measured yet", r["read speed"]["status"] == "note" and "not measured yet" in r["read speed"]["now"],
      r["read speed"])
h = Fake("calctr", files={".dockerenv": ""})
c, r, _ = rows(h)
check("no calibration in a container: --hostname", "--hostname" in (r["read speed"].get("fix") or ""), r["read speed"])
h = Fake("calprov")
calib(h, "spark-test", provisional=1)
c, r, _ = rows(h)
check("a provisional calibration says so", "provisional" in r["read speed"]["now"], r["read speed"])
h = Fake("calro")
os.chmod(h.state, 0o555)
c, r, _ = rows(h)
os.chmod(h.state, 0o755)
check("state directory not writable: warn", c == 1 and r["state directory"]["status"] == "warn", r.get("state directory"))
h = Fake("calzero", env={"STBL_CALIB": "0"})
calib(h, "spark-test")
c, r, _ = rows(h)
check("STBL_CALIB=0: note", r["read speed"]["status"] == "note" and "STBL_CALIB=0" in r["read speed"]["now"], r["read speed"])

mac = Fake("mac", sys=("Darwin", "25.6.0", "arm64"))
open(os.path.join(mac.where, "libstbl-metal-qwen4.dylib"), "wb").close()
mac.env["STBL_METAL_ROOT"] = HERE
mac.probe = lambda b: (True, "Darwin arm64")
mac.mac_memory = lambda: 48 << 30
c, r, _ = rows(mac)
check("Apple Silicon selects Metal", r["Apple Silicon"]["status"] == "ok" and "Picked: Metal" in r["engine"]["now"], r)
check("a 48 GiB Mac: memory ok", r["memory"]["status"] == "ok" and "48 GiB" in r["memory"]["now"], r["memory"])
check("Metal checks its shaders and skips CUDA calibration", r["Metal shaders"]["status"] == "ok" and "read speed" not in r, r)
mac.mac_memory = lambda: 32 << 30
c, r, _ = rows(mac)
check("a 32 GiB Mac: warn and offer automatic or fixed cache sizing",
      r["memory"]["status"] == "warn" and r["memory"]["now"].startswith("32 GiB")
      and "--reserve" in r["memory"]["fix"] and "--experts" in r["memory"]["fix"], r["memory"])
mac.mac_memory = lambda: None
c, r, _ = rows(mac)
check("a Mac whose memory cannot be read: note", r["memory"]["status"] == "note", r["memory"])
c, text = run(Fake("unsupported", sys=("FreeBSD", "14", "amd64")))
check("unsupported OS: exit 2, says what it runs on", c == 2 and "runs on Linux" in text and "nothing was checked" in text, text)
c, text = run(doctor.Host())
check(f"this machine ({os.uname().sysname}) runs doctor", c in (0, 1, 2) and "stblarge doctor" in text, text)

# ---- a model's files
ds = checkpoint("DeepSeek-V4.1-Flash-1214", "deepseek_v41", ["encoding/encoding.py"])
h = Fake("dsok")
calib(h, "spark-test", drive=f"{os.major(os.stat(ds).st_dev)}:{os.minor(os.stat(ds).st_dev)} SOME DRIVE")
c, r, _ = rows(h, ds)
check("a whole DeepSeek checkpoint: model, copies, direct reads ok, exit 0", c == 0 and r["model"]["status"] == "ok"
      and r["copies"]["status"] == "ok" and r["direct reads"]["status"] == "ok" and r["read speed"]["status"] == "ok",
      [(k, x["status"], x["now"]) for k, x in r.items()])
code, text = run(h, ds)
names = [ln.split()[1] for ln in text.splitlines()[1:-1] if ln[:1] in "owFn"]
check("the model's rows come after the machine's", names.index("model") > names.index("python"), names)
h2 = Fake("dsotherdrive")
calib(h2, "spark-test", drive="1:1 OTHER")
c, r, _ = rows(h2, ds)
check("calibration of another drive: not measured yet on this drive", "this drive" in r["read speed"]["now"], r["read speed"])
c, r, _ = rows(Fake("dsodirect", odirect=22), ds)
check("O_DIRECT refused: warn", c == 1 and r["direct reads"]["status"] == "warn", r["direct reads"])

bad = checkpoint("ds-noenc", "deepseek_v41")
c, r, _ = rows(Fake("dsnoenc"), bad)
check("encoding.py missing: FAIL", c == 2 and r["model"]["status"] == "FAIL" and "encoding/encoding.py" in r["model"]["now"], r["model"])
miss = checkpoint("ds-miss", "deepseek_v41", ["encoding/encoding.py"])
os.rename(os.path.join(miss, "model-00002-of-00002.safetensors"), os.path.join(miss, "moved.part"))
c, r, _ = rows(Fake("dsmiss"), miss)
check("a shard missing: FAIL", c == 2 and "model-00002-of-00002.safetensors" in r["model"]["now"], r["model"])
cut = checkpoint("ds-cut", "deepseek_v41", ["encoding/encoding.py"], cut=True)
c, r, _ = rows(Fake("dscut"), cut)
check("a shard cut short: FAIL", c == 2 and "end early" in r["model"]["now"], r["model"])
unk = checkpoint("unknown", "llama")
c, r, _ = rows(Fake("unk"), unk)
check("a model this engine does not run: FAIL", c == 2 and "has no chat format here" in r["model"]["now"], r["model"])
c, r, _ = rows(Fake("repo"), "deepseek-ai/DeepSeek-V4.1-Flash-1214")
check("a repo id not here: FAIL, stblarge run downloads it", c == 2 and "stblarge run deepseek-ai" in r["model"]["fix"], r["model"])
c, r, _ = rows(Fake("nodir"), os.path.join(TMP, "models", "none"))
check("a directory without config.json: FAIL", c == 2 and "no config.json" in r["model"]["now"], r["model"])

q = checkpoint("Qwen4-35B-A3B", "qwen4_moe", ["tokenizer-compat/tokenizer.json"])
c, r, _ = rows(Fake("q35"), q)
check("copies not made: warn, stblarge convert", c == 1 and r["copies"]["status"] == "warn" and "stblarge convert" in r["copies"]["fix"]
      and "f11" in r["copies"]["now"], r["copies"])
h = Fake("q35ro")
h.writable = lambda p: os.path.realpath(p) != os.path.realpath(os.path.dirname(q))  # (as a directory mounted read-only)
c, r, _ = rows(h, q)
check("copies not made, their directory not writable: warn, run and serve start without them", c == 1 and r["copies"]["status"] == "warn"
      and "cannot be written here" in r["copies"]["now"] and "start without the f11, f11res copies" in r["copies"]["now"]
      and "where it can be written" in r["copies"]["fix"], r["copies"])
os.environ["STBL_F11"] = "0"
c, r, _ = rows(Fake("q35off"), q)
del os.environ["STBL_F11"]
check("a copy switched off (STBL_F11=0): warn, which switch and to leave it out", c == 1 and r["copies"]["status"] == "warn"
      and "STBL_F11=0 is set here, which turns off the f11 copy" in r["copies"]["now"] and "leave out STBL_F11" in r["copies"]["fix"], r["copies"])
import switches  # noqa: E402
keep_env = dict(os.environ)
os.environ["STBL_CONVERT"] = "0"
switches.apply()
c, r, _ = rows(Fake("q35conv"), q)
os.environ.clear()
os.environ.update(keep_env)
check("every copy switched off (STBL_CONVERT=0): warn, one reason", c == 1 and r["copies"]["status"] == "warn" and "STBL_F1" not in str(r["copies"])
      and "STBL_CONVERT=0 is set here, which turns off the f11, f11res copies" in r["copies"]["now"] and "leave out STBL_CONVERT" in r["copies"]["fix"], r["copies"])
import fcntl  # noqa: E402
held = os.open(q, os.O_RDONLY)
fcntl.flock(held, fcntl.LOCK_EX)  # (as another stblarge making them)
c, r, _ = rows(Fake("q35busy"), q)
os.close(held)
check("another process making the copies: warn, wait for it", c == 1 and "another stblarge is making them now" in r["copies"]["now"]
      and "when it has finished, run stblarge run" in r["copies"]["fix"], r["copies"])
glm = checkpoint("GLM-5.3-Flash", "glm5_next")
c, r, _ = rows(Fake("glmnox64"), glm)
check("an x64 copy listed, not made: 16 read buffers", "16 read buffers" in r["locked memory"]["now"]
      and r["copies"]["status"] == "warn" and "and 257 GB more until the intermediate" in r["copies"]["now"], (r["locked memory"], r["copies"]))
import model_registry  # noqa: E402
ent = model_registry.MODELS["glm5_next"]["convert"][0]
os.environ["STBL_ENT"] = "0"
c, r, _ = rows(Fake("glment0"), glm)
off = r["copies"]["now"]
ent_sw = ent.pop("switch")  # counter-example: the recipe's intermediate copy without its later copy's switch
c, r, _ = rows(Fake("glment0nosw"), glm)
ent["switch"] = ent_sw
del os.environ["STBL_ENT"]
check("STBL_ENT=0: the intermediate ent copy is not made either", "not made: f12res (" in off and "until the intermediate" not in off
      and "turns off the ent, entx64, kc10 copies" in off, off)
check("counter-example: an intermediate copy without the switch is made", "not made: ent, f12res (" in r["copies"]["now"], r["copies"])
os.makedirs(glm + ".entx64")
open(os.path.join(glm + ".entx64", "entx.manifest"), "w").close()
c, r, _ = rows(Fake("glmx64"), glm)
check("an x64 copy made: 48 read buffers", "48 read buffers" in r["locked memory"]["now"], r["locked memory"])
os.makedirs(q + ".f11", exist_ok=True)
with open(os.path.join(q + ".f11", "f11.manifest"), "w") as f:
    f.write("stbl-f11 0\n")
c, r, _ = rows(Fake("q35stale"), q)
check("a copy of another format: warn, run and serve start without it, how to make it again", c == 1 and r["copies"]["status"] == "warn"
      and "another format" in r["copies"]["now"] and "move that directory away or delete it" in r["copies"]["fix"], r["copies"])

# ---- it writes nothing
h = Fake("ro")
calib(h, "spark-test")
DIRS = (h.root, h.state, os.path.join(TMP, "models"), os.environ["HF_HUB_CACHE"])
os.makedirs(os.environ["HF_HUB_CACHE"], exist_ok=True)
before = tree_digest(*DIRS)
for argv in ((), ("--json",), (ds,), (q,), (cut,), ("deepseek-ai/DeepSeek-V4.1-Flash-1214",)):
    run(h, *argv)
after = tree_digest(*DIRS)
check("no file written or changed (machine, state directory, checkpoints, cache)", before == after)
with open(os.path.join(h.state, "calib.json"), "a") as f:  # counter-example: one byte more is seen
    f.write(" ")
check("counter-example: a byte written is seen", tree_digest(*DIRS) != after)

print(f"test_doctor: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
