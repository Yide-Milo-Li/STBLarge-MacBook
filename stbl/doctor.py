"""stblarge doctor: what this machine (and, given MODEL, a model's files) has of what the engine needs. Read-only: it reads
files under /proc, /sys and the state directory, opens and closes one io_uring and one O_DIRECT descriptor, loads the engine
library and the driver's libcuda, and runs nvidia-smi and systemd-run --user --scope true; it writes nothing, needs no root
and uses no network. A check that is not met prints the command that fixes it, for the user to run.

  stblarge doctor [MODEL] [--json]

Each check is ok, note (a fact to know), warn (the engine runs, with the fallback the line names) or FAIL (the engine does not
run here). Exit status: 0 no warn and no FAIL, 1 a warn and no FAIL, 2 a FAIL (or a system no backend runs on). The engine
line is stbl/backends.py's pick, as run and serve make it; the GPU line and the checks of that kind of machine are the picked
backend's own (its row's doctor). Where each requirement comes from is beside its constant below."""

import argparse
import ctypes
import errno
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

import backends

HERE = os.path.dirname(os.path.abspath(__file__))

# core/io_uring.cu:121: a reader stage holds a 2 MiB piece and its scales (kPiece / 16), each with 4 KiB on both sides
K_PIECE, K_ALIGN = 2 << 20, 4096
K_STAGE = K_PIECE + 2 * K_ALIGN + K_PIECE // 16 + 2 * K_ALIGN
URING_SETUP, CAP_IPC_LOCK = 425, 14  # io_uring_setup's system call number (every architecture); capability(7)
MIN_CC = (9, 0)  # stbl/Makefile:3-4: the kernels need sm_90 or later
MIN_VK = (1, 3)  # stbl/vk/Makefile: shaders target vulkan1.3
BASE_HEADROOM_GIB, HOST_PER_POS, CTX = 4.0, 4096, 32768  # core/engine_types.h:44; cli.py: --ctx's default


def atoi(s):
    """C's atoi, as the engine reads its switches: leading space, a sign, digits; 0 for none."""
    m = re.match(r"\s*([+-]?\d+)", s or "")
    return int(m[1]) if m else 0


def gib(n):
    return f"{n / 2**30:.1f} GiB"


class Host:
    """Where the checks look: the files under root (the machine's own at "/"; stand-ins in stbl/test_doctor.py) and the calls
    a test replaces."""

    def __init__(self, root="/", env=None):
        self.root, self.env = root, os.environ if env is None else env
        self.where = backends.HERE  # where the engine libraries are built

    def path(self, p):
        return os.path.join(self.root, p.lstrip("/"))

    def read(self, p):
        try:
            with open(self.path(p), errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def system(self):
        return platform.system(), platform.release(), platform.machine()

    def hostname(self):
        return socket.gethostname()

    def page_size(self):
        return os.sysconf("SC_PAGE_SIZE")

    def memlock(self):
        """(soft, hard) RLIMIT_MEMLOCK in bytes, -1 for unlimited."""
        import resource
        return tuple(-1 if v == resource.RLIM_INFINITY else v for v in resource.getrlimit(resource.RLIMIT_MEMLOCK))

    def uring(self):
        """0 when io_uring_setup gives a ring (closed at once), else its errno."""
        libc = ctypes.CDLL(None, use_errno=True)
        params = ctypes.create_string_buffer(120)  # struct io_uring_params, zeroed
        fd = libc.syscall(ctypes.c_long(URING_SETUP), ctypes.c_uint(2), params)
        if fd < 0:
            return ctypes.get_errno()
        os.close(fd)
        return 0

    def smi(self):
        """[(name, compute capability, driver version)] of nvidia-smi, or a reason string."""
        return backends.nvidia_smi()

    def vulkan_devices(self):
        """[(name, api_version, driver)] of hardware Vulkan GPUs, or a reason string."""
        return backends.vulkan_devices()

    def probe(self, b):
        """Backend b's probe (stbl/backends.py): (found, detail)."""
        return b["probe"]()

    def scope(self):
        """None when systemd-run --user --scope -p MemorySwapMax=0 runs (as stbl/run.py noswap runs it), else why not."""
        try:
            r = subprocess.run([shutil.which("systemd-run") or "systemd-run", "--user", "--scope", "--quiet", "-p", "MemorySwapMax=0",
                                "true"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as e:
            return str(e)
        return None if r.returncode == 0 else (r.stderr.strip().splitlines() or [f"exit status {r.returncode}"])[-1]

    def mac_memory(self):
        return backends.mac_memory()

    def cuda_driver(self):
        """The CUDA version the driver supports (cuDriverGetVersion: 13000 = 13.0), or None."""
        try:
            v = ctypes.c_int()
            return v.value if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v)) == 0 else None
        except (OSError, AttributeError):
            return None

    def lib_error(self, lib):
        try:
            backends.load_library(lib)
            return None
        except OSError as e:
            return str(e)

    def o_direct(self, path):
        """0 when path opens with O_DIRECT (closed at once), else its errno."""
        try:
            os.close(os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0)))
            return 0
        except OSError as e:
            return e.errno

    def free_bytes(self, path):
        while path and not os.path.isdir(path):
            path = os.path.dirname(path)
        sv = os.statvfs(path or "/")
        return sv.f_bavail * sv.f_frsize

    def writable(self, path):
        while path and not os.path.isdir(path):
            path = os.path.dirname(path)
        return os.access(path or "/", os.W_OK)

    def package(self, name):
        from importlib import metadata
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    def python(self):
        return sys.version_info[:3]

    def user(self):
        import getpass
        try:
            return getpass.getuser()
        except (OSError, KeyError):  # a uid with no name (a container's --user)
            return str(os.getuid())

    def group(self, gid):
        try:
            import grp
            return grp.getgrgid(gid).gr_name
        except (ImportError, KeyError):
            return str(gid)


class Doctor:
    def __init__(self, host):
        self.h, self.rows = host, []
        self.metal = False
        self.container = any(os.path.exists(host.path(p)) for p in ("/.dockerenv", "/run/.containerenv"))

    def add(self, status, name, now, fix=None, why=None):
        self.rows.append({"check": name, "status": status, "now": now, **({"why": why} if why else {}), **({"fix": fix} if fix else {})})

    # ---- the machine
    def uring(self):
        dis = (self.h.read("/proc/sys/kernel/io_uring_disabled") or "").strip()
        e = self.h.uring()
        if not e:
            return self.add("ok", "io_uring", "a ring opens" + (f" (kernel.io_uring_disabled = {dis})" if dis else ""))
        why = ("the engine reads the checkpoint through io_uring and does not load without it (stbl/core/io_uring.cu:594-600, "
               "on unless STBL_URING=0: stbl/core/engine_load.cu:444-452)")
        now = f"io_uring_setup fails: {os.strerror(e)} (errno {e})"
        if e == errno.ENOSYS:
            return self.add("FAIL", "io_uring", now + ": this kernel has no io_uring", "a kernel built with io_uring (Linux 5.1 or later)", why)
        if dis == "2":
            return self.add("FAIL", "io_uring", now + ": kernel.io_uring_disabled = 2", "sudo sysctl -w kernel.io_uring_disabled=0", why)
        if dis == "1":
            g = (self.h.read("/proc/sys/kernel/io_uring_group") or "").strip()
            grp_name = self.h.group(atoi(g)) if g.lstrip("-").isdigit() and atoi(g) >= 0 else None
            fix = (f"sudo usermod -aG {grp_name} {self.h.user()} (then log in again), or " if grp_name else "") + \
                "sudo sysctl -w kernel.io_uring_disabled=0"
            return self.add("FAIL", "io_uring", now + ": kernel.io_uring_disabled = 1 allows only the group kernel.io_uring_group", fix, why)
        if self.container and e == errno.EPERM:
            return self.add("FAIL", "io_uring", now + ": the container's seccomp profile blocks it",
                            "docker run ... --security-opt seccomp=docker/seccomp-io_uring.json (docs/docker.md)", why)
        return self.add("FAIL", "io_uring", now, "run on the host, or allow io_uring where this runs", why)

    def memlock(self, extra=0):
        """The locked-memory limit against io_uring's registered read buffers: the reader's depth (STBL_URING_DEPTH, 16 by default,
        1..64) plus `extra` stages, each kStage rounded up to whole pages (io_uring counts the pages it pins)."""
        soft, hard = self.h.memlock()
        cap = (self.h.read("/proc/self/status") or "")
        m = re.search(r"^CapEff:\s*([0-9a-fA-F]+)", cap, re.M)
        if m and int(m[1], 16) >> CAP_IPC_LOCK & 1:
            return self.add("ok", "locked memory", "CAP_IPC_LOCK: io_uring's registered buffers are not counted against the limit")
        ud = self.h.env.get("STBL_URING_DEPTH")
        depth = max(1, min(atoi(ud) if ud else 16, 64))
        pd = self.h.env.get("STBL_PF_DEFER")
        n = depth + (max(0, min(atoi(pd), 512)) if pd else 0) + extra
        page = self.h.page_size()
        need = n * -(-K_STAGE // page) * page

        def kib(v):
            return "unlimited" if v < 0 else f"{v >> 10} KiB"
        now = f"hard limit {kib(hard)} (soft {kib(soft)}; stblarge raises the soft one to the hard one)"
        if hard < 0 or hard >= need:
            return self.add("ok", "locked memory", f"{now}; io_uring's {n} read buffers take {need >> 10} KiB")
        allow = self.limits_files()
        if self.container:
            fix = "docker run ... --ulimit memlock=-1 (docs/docker.md)"
        elif allow is not None and (allow < 0 or allow >= need):
            fix = (f"the limits files already give {kib(allow)} ({self.allow_file}), and this session did not get it: pam_limits applies "
                   "them at login. Start stblarge from a login that applies them (a systemd service: LimitMEMLOCK=infinity in its unit)")
        else:
            fix = (f"an administrator's change: echo '{self.h.user()} - memlock unlimited' | sudo tee /etc/security/limits.d/90-memlock.conf, "
                   "in effect from the next login (a systemd service: LimitMEMLOCK=infinity in its unit)")
        self.add("warn", "locked memory", f"{now}, below the {need >> 10} KiB of io_uring's {n} read buffers: reads go on without "
                 "registered buffers", fix, "stbl/core/io_uring.cu:121, 628-660; stbl/run.py:82-93")

    def limits_files(self):
        """The hard memlock that /etc/security/limits.conf and limits.d/*.conf give this user (bytes, -1 unlimited; None: they name
        none): a line for the user's name over a "*" line, a later file over an earlier one, as pam_limits reads them."""
        try:
            more = sorted(n for n in os.listdir(self.h.path("/etc/security/limits.d")) if n.endswith(".conf"))
        except OSError:
            more = []
        got, user = {}, self.h.user()
        for f in ["/etc/security/limits.conf", *(f"/etc/security/limits.d/{n}" for n in more)]:
            for ln in (self.h.read(f) or "").splitlines():
                w = ln.split("#")[0].split()
                if len(w) == 4 and w[2] == "memlock" and w[1] in ("hard", "-") and w[0] in ("*", user):
                    v = -1 if w[3] in ("unlimited", "infinity", "-1") else atoi(w[3]) * 1024
                    got[w[0]] = (v, f)
        self.allow_file = (got.get(user) or got.get("*") or (None, None))[1]
        return (got.get(user) or got.get("*") or (None, None))[0]

    def pages(self):
        page = self.h.page_size()
        st = self.h.env.get("STBL_UPLOAD_STAGE")
        if page > 4096 and st and atoi(st) == 0:
            return self.add("FAIL", "page size", f"{page >> 10} KiB, with STBL_UPLOAD_STAGE={st}: the resident weights are copied "
                            "from the file mapping, the copy that hung 6 of 8 loads on a DGX Spark with 64 KiB pages",
                            "unset STBL_UPLOAD_STAGE", "stbl/core/upload_stage.h:1-4; GitHub issue #1")
        self.add("ok", "page size", f"{page >> 10} KiB")

    def gpu(self):
        smi = self.h.smi()
        drv = (self.h.read("/proc/driver/nvidia/version") or "").splitlines()[:1]
        if isinstance(smi, str) or not smi:
            fix = "docker run ... --gpus all (docs/docker.md)" if self.container else "the NVIDIA driver and its nvidia-smi"
            return self.add("FAIL", "GPU", (smi or "nvidia-smi lists no GPU") + (f"; {drv[0].strip()}" if drv else ""), fix,
                            "the engine runs on an NVIDIA GPU (stbl/Makefile:1-5)")
        name, cc, dv = smi[0]
        cv = self.h.cuda_driver()
        now = f"{name}, compute capability {cc}, driver {dv}" + (f" (CUDA {cv // 1000}.{cv % 1000 // 10})" if cv else "")
        try:
            ccv = tuple(int(x) for x in cc.split(".")[:2])
        except ValueError:
            ccv = None
        if ccv is not None and ccv < MIN_CC:
            return self.add("FAIL", "GPU", now + f": below {MIN_CC[0]}.{MIN_CC[1]}", None, "stbl/Makefile:3-4: the kernels need sm_90 or later")
        home = self.h.env.get("CUDA_HOME", "/usr/local/cuda")
        try:
            with open(os.path.join(home, "version.json")) as f:
                tk = json.load(f)["cuda"]["version"]
        except (OSError, ValueError, KeyError, TypeError):
            tk = None
        if tk and cv and cv // 1000 < atoi(tk.split(".")[0]):
            return self.add("FAIL", "GPU", now + f"; the CUDA toolkit in {home} is {tk}, a newer major version than the driver's",
                            "a driver of CUDA " + tk.split(".")[0] + " or later, or build with the toolkit of the driver's CUDA version "
                            "(make -C stbl CUDA_HOME=DIR)", "stbl/run.py:73-74: the library needs the CUDA runtime it was built against")
        self.add("ok", "GPU", now + (f"; CUDA toolkit {tk} in {home}" if tk else ""))

    def vulkan_gpu(self):
        devs = self.h.vulkan_devices()
        if isinstance(devs, str) or not devs:
            fix = "docker run ... --device /dev/dri" if self.container else "a Vulkan 1.3 GPU driver and vulkan-tools (vulkaninfo)"
            return self.add("FAIL", "GPU", devs or "no hardware Vulkan GPU found", fix,
                            "the Vulkan engine runs on a Vulkan 1.3 GPU (stbl/vk/Makefile)")
        name, api, drv = devs[0]
        now = f"{name}, Vulkan {api}" + (f", {drv}" if drv else "") if api else f"{name}" + (f", {drv}" if drv else "")
        try:
            vk_ver = tuple(int(x) for x in api.split(".")[:2]) if api else None
        except ValueError:
            vk_ver = None
        if vk_ver is not None and vk_ver < MIN_VK:
            return self.add("FAIL", "GPU", now + f": below Vulkan {MIN_VK[0]}.{MIN_VK[1]}", "a Vulkan 1.3 or later driver",
                            "stbl/vk/Makefile: shaders target vulkan1.3")
        self.add("ok", "GPU", now)

    def engine(self, model=None):
        """The picked backend's GPU line and machine checks (its row's doctor; none picked: those of the backends whose device
        is here, else of the first), then which engine library run and serve use (backends.pick) and whether it loads."""
        p = backends.pick(model=model, env=self.h.env, where=self.h.where, system=self.h.system()[0], probe=self.h.probe, look=True,
                          any_model=model is None)
        self.metal = backends.METAL in p.rows and p.runs(backends.METAL)  # built or not: without the stores there is no load
        for b in [p.row] if p.row else [b for b in p.rows if p.hw(b)[0]] or p.rows[:1]:
            b["doctor"](self)
        if not p.lib:
            return self.add("FAIL", "engine", p.summary() + (f". {p.stop}" if p.stop else ""), p.fixes(), "stbl/backends.py")
        self.add("ok", "engine", p.summary())
        lib, build = p.lib, p.build(p.row) if self.metal else p.row["build"].format(stbl=p.where)
        e = self.h.lib_error(lib)
        if e:
            return self.add("FAIL", "engine library", f"{lib} does not load ({e})", f"{build} (on this machine)", "stbl/backends.py: check")
        self.add("ok", "engine library", lib)
        if self.metal:
            problem = backends.shader_error(lib, self.h.env)
            self.add("FAIL" if problem else "ok", "Metal shaders", problem or "kernel sources found")

    def memory(self):
        kv = {}
        for ln in (self.h.read("/proc/meminfo") or "").splitlines():
            w = ln.split()
            if len(w) >= 2 and w[1].isdigit():
                kv[w[0].rstrip(":")] = int(w[1]) * 1024
        if "MemAvailable" not in kv:
            return self.add("note", "memory", "/proc/meminfo has no MemAvailable")
        tot, av = kv.get("MemTotal", 0), kv["MemAvailable"]
        swap = kv.get("SwapTotal", 0) - kv.get("SwapFree", 0)
        head = (BASE_HEADROOM_GIB + CTX * HOST_PER_POS / 2**30) * 2**30
        now = (f"{gib(av)} available of {gib(tot)}; swap {gib(swap)} used of {gib(kv.get('SwapTotal', 0))}. The expert cache takes "
               f"what is left once the resident weights are loaded, less {gib(head)} (--ctx {CTX})")
        if av <= head:
            return self.add("FAIL", "memory", now + ": nothing is left for it", "stop programs that hold memory (free -h shows them)",
                            "stbl/core/engine_types.h:44, stbl/run.py:33-38")
        self.add("ok", "memory", now)

    def swap(self):
        """Whether the kernel may swap out the engine's own host memory, where run and serve start: memory.swap.max of this
        process's cgroup (v2) or an enclosing one, and what stbl/run.py noswap does about it."""
        cg = next((ln[3:].strip() for ln in (self.h.read("/proc/self/cgroup") or "").splitlines() if ln.startswith("0::")), None)
        parts = [p for p in (cg or "").split("/") if p]
        cur = None
        for i in range(len(parts), -1, -1):
            v = (self.h.read("/sys/fs/cgroup/" + "/".join([*parts[:i], "memory.swap.max"])) or "").strip() or None
            cur = cur or v
            if v == "0":
                cur = v
                break
        unit = parts[-1] if parts else "/"
        kill = "" if self.h.env.get("STBL_NOSWAP") == "0" else ("; run and serve raise their oom_score_adj to 1000: if memory runs out, "
                                                                "the engine is killed first")
        if cg is not None and cur == "0":
            return self.add("ok", "swap", f"memory.swap.max 0 ({unit}): the engine's host memory is kept out of swap" + kill)
        now = "no cgroup v2 here" if cg is None else f"memory.swap.max {cur or 'not there'} ({unit})"
        if self.h.env.get("STBL_NOSWAP") == "0":
            return self.add("note", "swap", now + "; STBL_NOSWAP=0: the kernel may swap out the engine's host memory", None,
                            "stbl/run.py noswap")
        if cg is not None and self.container:
            case, fix = "container", "docker run ... --memory M --memory-swap M, the same M (docs/docker.md)"
        elif cg is not None and unit.endswith(".service"):
            case, fix = "service", f"MemorySwapMax=0 in {unit}"
        else:
            why = None if cg is None else self.h.scope()
            if why is None and cg is not None:
                return self.add("ok", "swap", now + ": run and serve run themselves in a systemd user scope with MemorySwapMax=0, "
                                "which keeps the engine's host memory out of swap" + kill)
            case, fix = "none", None
            now += "" if why is None else f"; systemd-run --user --scope -p MemorySwapMax=0 does not run here ({why})"
        try:
            from run import NOSWAP_UNMET
            stop = NOSWAP_UNMET[case] == "stop"
        except ImportError:  # (a package run.py needs is missing: the python packages check says which)
            stop = False
        self.add("FAIL" if stop else "note", "swap", now + ": the kernel may swap out the engine's host memory"
                 + ("; run and serve stop" if stop else kill), fix, "stbl/run.py noswap")

    def python(self):
        v = self.h.python()
        if v < (3, 12):
            self.add("FAIL", "python", f"{'.'.join(map(str, v))}", "Python 3.12 or later", "pyproject.toml: requires-python >= 3.12")
        root = os.path.dirname(HERE)
        try:
            with open(os.path.join(root, "requirements.txt")) as f:
                reqs = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        except OSError:
            reqs = []
        try:
            import tomllib
            with open(os.path.join(root, "pyproject.toml"), "rb") as f:
                groups = tomllib.load(f)["project"]["optional-dependencies"]
        except (ImportError, OSError, ValueError, KeyError):
            groups = {}
        dev = groups.get("dev", [])
        bad, old, have = [], [], []
        for r in reqs:
            name, _, low = r.partition(">=")
            low = low.split(",")[0]  # (the upper bound after it, as in tokenizers>=0.22.2,<1, is not the tested version)
            got = self.h.package(name)
            if got is None:
                bad.append(r)
            else:
                have.append(f"{name} {got}")
                if low and _ver(got) < _ver(low):
                    old.append(f"{name} {got} (tested with {low})")
        pip = f"{sys.executable} -m pip install"
        if bad:
            self.add("FAIL", "python packages", "missing: " + ", ".join(bad), f"{pip} " + " ".join(f"'{r}'" for r in bad),
                     "requirements.txt")
        elif old:
            self.add("note", "python packages", "older than tested: " + ", ".join(old), f"{pip} -r {os.path.join(root, 'requirements.txt')}")
        else:
            self.add("ok", "python packages", f"Python {'.'.join(map(str, v))}; " + ", ".join(have))
        new = {}  # the image libraries (the *-images groups) past the version the images were checked with
        for r in sorted({r for g, rs in groups.items() if g.endswith("-images") for r in rs}):
            name, top = re.split(r"[<>=!~ ]", r)[0], re.search(r"<([0-9.]+)", r)
            got = self.h.package(name)
            if got and top and _ver(got) >= _ver(top[1]):
                new[r] = f"{name} {got} (checked below {top[1]})"
        if new:
            self.add("note", "image libraries", "newer than checked: " + ", ".join(new.values()), f"{pip} " + " ".join(f"'{r}'" for r in new), "pyproject.toml")
        miss = [r for r in dev if self.h.package(re.split(r"[<>=!~ ]", r)[0]) is None]
        if miss:
            self.add("note", "optional packages", "not installed: " + ", ".join(re.split(r"[<>=!~ ]", r)[0] for r in miss)
                     + ". Only the tests and tools use them (the dev extra)", f"{pip} -e '{root}[dev]'")

    def calibration(self, drive=None):
        """The engine's read-speed calibration on this host (core/calib.cu: calib.json in the state directory, measured at the first
        load and kept per host name | drive | GPU): read, not measured."""
        state = self.h.env.get("STBL_STATE_DIR") or os.path.join(self.h.env.get("HOME") or ".", ".cache", "stblarge")
        path = os.path.join(state, "calib.json")
        host = self.h.hostname()
        rows, text = [], None
        try:
            with open(path, errors="replace") as f:
                text = f.read()
        except OSError:
            pass
        for ln in (text or "").splitlines():
            m = re.match(r'\s*"([^"]*)":\s*(\{.*\})', ln)
            if not m:
                continue
            k = [x.strip() for x in m[1].split(" | ")]
            try:
                v = json.loads(m[2])
            except ValueError:
                continue
            if k[0] == host and (drive is None or (len(k) > 1 and k[1].split(" ")[0] == drive)):
                rows.append((k, v))
        notes = []
        if self.h.env.get("STBL_CALIB") == "0":
            notes.append("STBL_CALIB=0: loads use the reference values")
        if self.h.env.get("STBL_DISK_GBPS"):
            notes.append(f"STBL_DISK_GBPS={self.h.env['STBL_DISK_GBPS']} sets D whatever calib.json says")
        if not self.h.writable(path):
            self.add("warn", "state directory", f"{state} cannot be written: calib.json is not kept, so each load measures the drive again",
                     f"STBL_STATE_DIR=DIR (a writable directory), or mkdir -p {state}", "stbl/core/calib.cu:314")
        if rows:
            now = "; ".join(f"{' | '.join(k[1:])}: D {v.get('disk_gbps')} GB/s, t0 {v.get('t0_ms')} ms, B {v.get('b_dev_gbps')} GB/s"
                            + (" (provisional: measured again at the next load)" if v.get("provisional") else "") for k, v in rows)
            return self.add("note" if notes else "ok", "read speed", f"measured on {host} ({path}): {now}" + "".join("; " + x for x in notes))
        where = "this drive" if drive else "this host"
        now = f"not measured yet on {where} ({host}, {path}): the first load measures it" + "".join("; " + x for x in notes)
        self.add("note", "read speed", now, "docker run ... --hostname NAME with ~/.cache/stblarge mounted keeps it (docs/docker.md)"
                 if self.container else None)

    # ---- a model's files
    def model(self, model):
        import cli
        import model_registry
        path = os.path.expanduser(model)
        on_metal = self.h.system()[0] == backends.METAL["system"]
        if not os.path.isdir(path) and not model.startswith((".", "/", "~")) and model.count("/") == 1:
            metal = on_metal and model_registry.by_repo(model)[0] in backends.METAL["models"]
            found = cli.locate(model, None, metal=True) if metal else cli.locate(model, None)
            if not found[0]:
                return self.add("FAIL", "model", f"{model} is not here whole (looked in {', '.join(found[1])})",
                                f"stblarge run {model} (downloads it; a stopped download resumes)"), None
            path, lack = found[0], found[3]
            if lack:
                return self.add("FAIL", "model", f"{path} lacks {', '.join(lack)}", f"stblarge run {model} (fetches them alone)"), None
        # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
        if not os.path.isfile(os.path.join(path, "config.json")) and not model_registry.ckpt_native.is_native(path):
            return self.add("FAIL", "model", f"no config.json in {path}", "give the directory that holds the checkpoint"), None
        try:
            t = model_registry.model_type(path)
            v = model_registry.entry(t, path)
        except SystemExit as e:
            return self.add("FAIL", "model", str(e)), None
        other = cli.other_revision(path, v) if on_metal and t in backends.METAL["models"] else None
        if other:
            return self.add("FAIL", "model", f"{path} {other}", f"stblarge run {v['repo']} (uses a copy of that revision, or downloads one)"), None
        miss = cli.missing_files(path)
        if miss:
            return self.add("FAIL", "model", f"{path} lacks {len(miss)} files: {', '.join(miss[:4])}" + (" ..." if len(miss) > 4 else ""),
                            f"stblarge run {v.get('repo') or path} (a download resumes), or copy them from where the checkpoint came from"), None
        shards = _shards(path)
        cut = [x for x in (_shard_short(os.path.join(path, s)) for s in shards) if x]
        if cut:
            return self.add("FAIL", "model", f"{len(cut)} shards end early: {'; '.join(cut[:3])}",
                            "download those files again (a stopped download leaves them short)"), None
        whole = f"{t} at {path}: {len(shards)} shards whole (their headers' sizes)"
        doubt = cli.unconfirmed_revision(path, v) if on_metal and t in backends.METAL["models"] else None
        if doubt:  # its copies are still looked at: settling the revision leaves files that match as they are
            self.add("FAIL", "model", f"{whole}. {doubt[0]}", doubt[1])
        else:
            self.add("ok", "model", whole)
        return path, (t, v, shards)

    def copies(self, path, t, v):
        import cli
        steps = v.get("convert") or []
        if not steps:
            return self.add("ok", "copies", f"{t} reads its checkpoint as is")
        ckpt = os.path.abspath(path).rstrip("/")
        state = cli.copies_state(ckpt, steps, metal=self.metal)
        stale = [s for s, st, _ in state if st == "stale" and not cli._elsewhere(s)]
        todo = [s for s, st, _ in state if st == "to do" and not cli._elsewhere(s)]
        made = [s["name"] for s, st, _ in state if st == "done"]
        free = self.h.free_bytes(os.path.dirname(ckpt)) / 1e9
        busy = None
        if todo and not stale:  # another stblarge making them: its lock held (tried, not kept)
            fd = cli.try_lock(ckpt)
            busy = cli.progress(ckpt, todo) if fd is None else os.close(fd)
        slow = cli.slow_reasons(ckpt, state, free, path, None, busy, self.h.writable, metal=self.metal)
        if not todo and not slow:
            return self.add("ok", "copies", f"made: {', '.join(made)}")
        if self.metal:
            if slow:
                return self.add("FAIL", "copies", "Metal requires both stores. " + "; ".join(w for w, _ in slow),
                                "; ".join(h.replace("the same command", f"stblarge run {path}") for _, h in slow))
            return self.add("note", "copies", f"run and serve prepare {cli._copies(todo)} before loading",
                            cli.again("convert", path, None))
        now = []
        if todo:
            need, gb = cli.space_gb(todo)
            have = sum(cli.disk_bytes(ckpt + s["copy"]) for s in todo) / 1e9
            temp = sum(s["gb"] for s in todo if s.get("until"))  # intermediate copies, deletable once the later ones are made
            now.append(f"not made: {', '.join(s['name'] for s in todo)} (about {max(gb - temp - have, 0):.0f} GB"
                       + (f", and {temp:.0f} GB more until the intermediate one can be deleted" if temp else "") + f"; {free:.0f} GB free in "
                       f"{os.path.dirname(ckpt)}, about {max(need - have, 0):.0f} GB needed while they are made)")
        unread = cli.unread_steps(ckpt, state, busy)
        if slow:  # run and serve start without them: the reasons their notice gives
            now.append(f"run and serve start without {cli._copies(unread)}, reading {cli.meanwhile(ckpt, unread)}, more slowly than "
                       "with them, and say so: " + "; ".join(w for w, _ in slow))
        else:
            now.append(f"until they are, it runs from {cli.meanwhile(ckpt, todo)}, more slowly than with them")
        again = f"stblarge run {path}"
        fix = ("; ".join(h.replace("the same command", again) for _, h in slow) if slow else f"stblarge convert {path}")
        self.add("warn", "copies", "; ".join(now), fix, "stbl/cli.py:ensure_copies, slow_reasons")

    def direct(self, path, shards):
        p = os.path.join(path, shards[0])
        e = self.h.o_direct(p)
        if e:
            return self.add("warn", "direct reads", f"{p} does not open with O_DIRECT ({os.strerror(e)}): expert reads go through the "
                            "page cache, and the read-speed calibration keeps the reference values",
                            "keep the checkpoint on a local drive's file system (ext4, xfs)",
                            "stbl/core/engine_load.cu:248-261, stbl/core/calib.cu:299, 313")
        self.add("ok", "direct reads", "the checkpoint opens with O_DIRECT")

    def run(self, model=None):
        """The machine's checks, then the model's (looked at first: its copies decide io_uring's extra read buffers)."""
        extra, found, mine = 0, None, []
        if model:
            self.rows, mine = mine, self.rows
            found = self.model(model)
            self.rows, mine = mine, self.rows
            if found and found[0]:
                ckpt = os.path.abspath(found[0]).rstrip("/")
                steps = found[1][1].get("convert") or []
                # a made x64 copy: its decode holds STBL_GDEC_HOLD stages more (core/gdec_store.cu:1805, 1896)
                if any(s.get("copy") == ".entx64" and s.get("done") and os.path.isfile(os.path.join(ckpt + s["copy"], s["done"])) for s in steps):
                    gh = self.h.env.get("STBL_GDEC_HOLD")
                    extra = max(1, atoi(gh) if gh else 32)
        linux = self.h.system()[0] == "Linux"  # (io_uring, the locked memory, the page size, /proc: the Linux engines')
        if linux:
            self.uring()
            self.memlock(extra)
            self.pages()
        self.engine(found[0] if found and found[0] else model)
        if linux:
            self.memory()
            self.swap()
        self.python()
        self.rows += mine
        drive = None
        if found and found[0]:
            path, (t, v, shards) = found
            self.copies(path, t, v)
            if linux:
                self.direct(path, shards)
            try:
                d = os.stat(os.path.join(path, shards[0])).st_dev
                drive = f"{os.major(d)}:{os.minor(d)}"
            except OSError:
                pass
        if linux:
            self.calibration(drive)
        return self.rows


def _ver(s):
    return tuple(atoi(x) for x in re.findall(r"\d+", s)[:4])


def _shards(path):
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    import ckpt_native
    if ckpt_native.is_native(path):
        return ckpt_native.shards(path)
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx) as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    return ["model.safetensors"]


def _shard_short(p):
    """Why a safetensors file is shorter than its header says (8 + the header + the last tensor's end), or None."""
    try:
        with open(p, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n <= 0 or n > 1 << 30:
                return f"{os.path.basename(p)}: no safetensors header"
            head = json.loads(f.read(n))
            size = os.fstat(f.fileno()).st_size
    except (OSError, ValueError) as e:
        return f"{os.path.basename(p)}: {e}"
    end = max([t["data_offsets"][1] for k, t in head.items() if k != "__metadata__" and isinstance(t, dict)] or [0])
    return None if size >= 8 + n + end else f"{os.path.basename(p)} is {size} bytes, its header says {8 + n + end}"


def report(rows, out=None):
    out = out or sys.stdout
    width = max(len(r["check"]) for r in rows)
    for r in rows:
        print(f"{r['status']:<5} {r['check']:<{width}}  {r['now']}", file=out)
        if r.get("fix"):
            print(f"{'':<5} {'':<{width}}  fix: {r['fix']}", file=out)


def verdict(rows):
    st = [r["status"] for r in rows]
    if "FAIL" in st:
        return 2, "the engine does not run here until each FAIL is fixed"
    if "warn" in st:
        return 1, "the engine runs, with the fallbacks the warn lines name"
    return 0, "the engine has what it needs here"


def main(argv, host=None):
    ap = argparse.ArgumentParser(prog="stblarge doctor", description="Checks this machine, and MODEL's files when given, for what the "
                                 "engine needs; changes nothing (no writes, no root, no network). Exit status: 0 all met, 1 the engine "
                                 "runs with a fallback (warn), 2 it does not run here (FAIL).")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id (looked for here only, as stblarge run does "
                    "before it downloads)")
    ap.add_argument("--json", action="store_true", help="the checks as JSON on stdout")
    a = ap.parse_args(argv)
    h = host or Host()
    sysname, rel, mach = h.system()
    if not any(b["system"] == sysname for b in backends.BACKENDS):
        on = {b["system"]: [x["label"] for x in backends.BACKENDS if x["system"] == b["system"]] for b in backends.BACKENDS}
        msg = f"this is {sysname}; the engine runs on " + " and ".join(f"{s} ({', '.join(x)})" for s, x in on.items()) + ", so nothing was checked"
        if a.json:
            print(json.dumps({"system": [sysname, rel, mach], "checks": [], "exit": 2, "summary": msg}, indent=1))
        else:
            print(f"stblarge doctor: {msg}", file=sys.stderr)
        return 2
    d = Doctor(h)
    rows = d.run(a.model)
    code, summary = verdict(rows)
    if a.json:
        print(json.dumps({"system": [sysname, rel, mach], "container": d.container, "checks": rows, "exit": code, "summary": summary},
                         indent=1))
    else:
        print(f"stblarge doctor: {sysname} {rel} {mach}" + (", in a container" if d.container else ""))
        report(rows)
        n = {s: sum(r["status"] == s for r in rows) for s in ("FAIL", "warn", "note")}
        print(f"stblarge doctor: {n['FAIL']} FAIL, {n['warn']} warn, {n['note']} note: {summary}"
              + ("" if a.model else " (stblarge doctor MODEL also checks a model's files)"))
    return code


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    sys.exit(main(sys.argv[1:]))
