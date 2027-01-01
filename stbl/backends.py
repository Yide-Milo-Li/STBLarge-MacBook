"""Which engine library this machine uses, decided in this one place for stblarge run, serve, doctor and list, stbl/run.py
and scripts/bench_suite.py.

BACKENDS is the table, one row a backend, in the order they are tried (CUDA, HIP, Vulkan; on macOS, Metal). A row:
  name    what --backend and STBL_BACKEND call it
  label   what the messages call it
  system  the operating system it runs on, as platform.system() names it
  lib     its library's file name in stbl/: libstbl.so for CUDA, libstbl-<name>.so for the others (.dylib on macOS)
  build   the command that builds it ({stbl}: the library's directory)
  device  what it runs on, as the messages name it
  models  the model_types it runs (stbl/models/<model_type>/), or None for every one
  probe   () -> (found, detail): whether such a device is here, without starting a GPU runtime in this process (a separate
          program such as nvidia-smi, or the driver's files), within seconds; detail names the device, else why none was found
  doctor  (doctor.Doctor) -> None: stblarge doctor's GPU line and the checks this kind of machine needs
  hint    optional, (directory, built) -> None or one sentence more for the messages: not built, what its build lacks here;
          built and not loading, what it needs at run time
pick() looks at the libraries built here first, then at the devices: when one library is built (of those that run the model),
it is the one used, and the probe only explains an error; of several, the first whose device is here, with a line naming
the others. --lib PATH, else --backend NAME, else STBL_BACKEND=NAME: that library, or a stop that says why, never another."""

import ctypes
import functools
import glob
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = platform.system()


@functools.cache
def nvidia_smi():
    """[(name, compute capability, driver version)] of nvidia-smi, or a reason string."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "nvidia-smi not found"
    try:
        r = subprocess.run([exe, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"nvidia-smi: {type(e).__name__}"
    if r.returncode:
        return f"nvidia-smi exited {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[:1]}"
    return [tuple(x.strip() for x in ln.split(",")) for ln in r.stdout.strip().splitlines() if ln.count(",") == 2]


def nvidia(smi=None):
    """CUDA's probe: the first GPU nvidia-smi lists (smi: its answer, else nvidia-smi is run)."""
    gpus = nvidia_smi() if smi is None else smi
    if isinstance(gpus, list) and gpus:
        return True, f"{gpus[0][0]} (driver {gpus[0][2]})"
    container = any(os.path.exists(p) for p in ("/.dockerenv", "/run/.containerenv"))
    return False, (gpus or "nvidia-smi lists no GPU") + ("; in a container: docker run --gpus all" if container else "")


def nvcc_hint(tree, built):
    if built:
        return "it needs the CUDA runtime it was built against"
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    if any(os.access(os.path.join(d, "nvcc"), os.X_OK) for d in [*os.environ.get("PATH", "").split(os.pathsep), os.path.join(cuda, "bin")]):
        return None
    return (f"it needs the CUDA toolkit's nvcc, and nvcc is neither on PATH nor in {cuda}/bin: install the CUDA toolkit, or give "
            f"its directory as make -C {tree} CUDA_HOME=DIR")


_VK_SW = ("llvmpipe", "lavapipe", "swiftshader", "lvp_icd")


def _parse_vulkaninfo_summary(text):
    """Parse GPU entries from `vulkaninfo --summary` into [(name, api_version, driver, device_type)]."""
    gpus = []
    cur = None
    in_devices = False
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s == "Devices:":
            in_devices = True
            continue
        if re.match(r"^GPU\d+:$", s):
            in_devices = True
            if cur is not None:
                gpus.append(cur)
            cur = {}
            continue
        if not in_devices or cur is None or "=" not in s:
            continue
        k, _, v = s.partition("=")
        k, v = k.strip(), v.strip()
        if k == "apiVersion":
            m = re.search(r"\b(\d+\.\d+\.\d+)\b", v)
            cur["api"] = m.group(1) if m else v.split()[0]
        elif k == "deviceType":
            cur["type"] = v
        elif k == "deviceName":
            cur["name"] = v
        elif k == "driverInfo":
            cur["driver_info"] = v
        elif k == "driverName":
            cur["driver_name"] = v
    if cur is not None:
        gpus.append(cur)
    out = []
    for g in gpus:
        name = g.get("name")
        if not name:
            continue
        drv = g.get("driver_info") or g.get("driver_name") or ""
        out.append((name, g.get("api", ""), drv, g.get("type", "")))
    return out


def _vulkan_icd_devices(env=None, icd_dirs=("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d", "/usr/local/share/vulkan/icd.d"),
                        dev_globs=("/dev/dri/renderD*", "/dev/nvidia[0-9]*")):
    """Fallback out-of-process Vulkan probe via ICD JSON manifests + GPU device nodes (never loads libvulkan)."""
    env = os.environ if env is None else env
    dri_nodes = glob.glob(dev_globs[0]) if len(dev_globs) > 0 else []
    nv_nodes = glob.glob(dev_globs[1]) if len(dev_globs) > 1 else []
    if not dri_nodes and not nv_nodes:
        return None
    paths = []
    for var in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
        val = env.get(var)
        if val:
            for item in val.split(os.pathsep):
                if os.path.isdir(item):
                    paths.extend(sorted(glob.glob(os.path.join(item, "*.json"))))
                elif os.path.isfile(item):
                    paths.append(item)
            break
    if not paths:
        for d in icd_dirs:
            if os.path.isdir(d):
                paths.extend(sorted(glob.glob(os.path.join(d, "*.json"))))
    found = []
    for p in paths:
        base = os.path.basename(p).lower()
        if any(sw in base for sw in _VK_SW):
            continue
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                icd = json.load(f).get("ICD", {})
        except (OSError, ValueError, AttributeError):
            continue
        lib_path = str(icd.get("library_path") or "")
        if not lib_path or any(sw in lib_path.lower() for sw in _VK_SW):
            continue
        is_nv = "nvidia" in base or "nvidia" in lib_path.lower()
        if (is_nv and not nv_nodes) or (not is_nv and not dri_nodes):
            continue
        api = str(icd.get("api_version") or "")
        name = os.path.splitext(os.path.basename(p))[0]
        found.append((name, api, lib_path))
    return found or None


@functools.cache
def vulkan_devices():
    """[(name, api_version, driver)] of hardware Vulkan GPUs via vulkaninfo --summary (or ICD manifest fallback),
    or a reason string. Runs out of process and never initializes a Vulkan instance in Python."""
    exe = shutil.which("vulkaninfo")
    reason = None
    if exe:
        try:
            r = subprocess.run([exe, "--summary"], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as e:
            reason = f"vulkaninfo: {type(e).__name__}"
        else:
            if r.returncode == 0:
                parsed = _parse_vulkaninfo_summary(r.stdout)
                hw = [(name, api, drv) for name, api, drv, dtype in parsed
                      if dtype != "PHYSICAL_DEVICE_TYPE_CPU" and not any(sw in name.lower() for sw in _VK_SW)]
                if hw:
                    return hw
                if parsed:
                    return "vulkaninfo lists only software Vulkan devices (CPU/llvmpipe)"
                reason = "vulkaninfo lists no Vulkan GPU"
            else:
                reason = f"vulkaninfo exited {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[:1]}"
    else:
        reason = "vulkaninfo not found"
    icd = _vulkan_icd_devices()
    if icd:  # a manifest names a driver, not the GPU: say so in the name's place
        return [("not identified, a driver is installed", icd[0][1], reason + ("" if exe else ": install vulkan-tools to see which GPU"))]
    return reason


def vulkan(devs=None):
    """Vulkan's probe: the first hardware Vulkan GPU (devs: its answer, else vulkan_devices() is run)."""
    gpus = vulkan_devices() if devs is None else devs
    if isinstance(gpus, list) and gpus:
        name, api, drv = gpus[0]
        extra = ", ".join(x for x in (f"Vulkan {api}" if api else "", drv) if x)
        return True, f"{name} ({extra})" if extra else name
    container = any(os.path.exists(p) for p in ("/.dockerenv", "/run/.containerenv"))
    return False, (gpus or "no hardware Vulkan GPU found") + ("; in a container: pass --device /dev/dri" if container else "")


def vk_hint(tree, built):
    if built:
        return "it needs a Vulkan 1.3 driver (libvulkan.so.1) and liburing"
    miss = [tool for tool in ("g++", "glslangValidator") if not shutil.which(tool)]
    if not miss:
        return None
    return f"it needs {', '.join(miss)} (plus Vulkan headers and liburing-dev) on PATH to build {tree}/vk"


@functools.cache
def apple_gpu():
    machine = platform.machine()
    if SYSTEM != "Darwin" or machine != "arm64":
        return False, f"{SYSTEM} {machine}"
    version = platform.mac_ver()[0]
    if version.split(".")[0].isdigit() and int(version.split(".")[0]) < 15:
        return False, f"macOS {version}, and Metal Shading Language 3.2 needs macOS 15 or later"
    # Keep Metal initialization out of the CLI process, even for doctor.
    try:
        # -I: with -c alone Python also imports from the current directory, where a file can be named ctypes.py.
        r = subprocess.run([sys.executable, "-I", "-c",
                            "import ctypes as c, sys; "
                            "device = c.CDLL('/System/Library/Frameworks/Metal.framework/Metal').MTLCreateSystemDefaultDevice; "
                            "device.restype = c.c_void_p; sys.exit(0 if device() else 1)"],
                           capture_output=True, timeout=30)  # as nvidia_smi: a loaded machine is slow to start Python and Metal
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"Metal device probe: {type(e).__name__}"
    if r.returncode:
        return False, f"no default Metal device on macOS {version}"
    try:
        chip = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=1).strip()
    except (OSError, subprocess.SubprocessError):
        chip = machine
    return True, f"{chip}, default Metal device, macOS {version}"


def shader_error(lib, env):
    tree = os.path.dirname(os.path.realpath(lib))
    root = Path(env.get("STBL_METAL_ROOT") or tree)
    # An install records its sources so a missing file is visible even in the original checkout. The library's own install
    # comes first: --lib can name another checkout's, with other shaders. A library copied away is checked against this one's.
    lists = [Path(d) / "build/metal/decode/shaders.list" for d in (tree, HERE)]
    try:
        files = next(f for f in lists if f.exists()).read_text().splitlines()
    except StopIteration:
        files = [str(shader.relative_to(HERE)) for part in ("metal/compute", "models/qwen4_moe/metal")
                 for shader in (Path(HERE) / part).glob("*.metal")]
    except (OSError, ValueError) as e:
        return f"cannot read the Metal shader list: {e}"
    if not files:
        return "no Metal shader sources found. Run make -C stbl/metal/engine install"
    for name in files:
        path = root / name
        if not path.is_file():
            return (f"missing {path}. Install the library again (make -C stbl/metal/engine install) or set STBL_METAL_ROOT to the "
                    "matching stbl directory")


def mac_memory():
    """The Mac's memory in bytes, or None."""
    try:
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL, text=True, timeout=1))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def metal_doctor(d):
    found, detail = d.h.probe(METAL)
    d.add("ok" if found else "FAIL", "Apple Silicon", f"{detail}. Requires Apple Silicon and Metal Shading Language 3.2",
          None if found else "use native arm64 Python on an Apple Silicon Mac with an up-to-date macOS")
    size = d.h.mac_memory()
    if size is None:
        d.add("note", "memory", "sysctl hw.memsize gives no size")
    else:
        # 5,120 slots of 4,374,528 bytes (expert_capacity in models/qwen4_moe/metal/expert_stream.h). Only a 48 GiB Mac was measured.
        small = size < 48 << 30
        d.add("warn" if small else "ok", "memory", f"{size / 2**30:.0f} GiB. The Metal engine was tested with 48 GiB. Its expert cache is one "
              "buffer of up to 22.4 GB, and the resident weights and the context need memory beside it",
              "with less, the engine may not open or may swap. Use --reserve GIB for automatic sizing or "
              "--experts N for a fixed slot count with stblarge run or serve" if small else None)
    tools = Path(d.h.where) / "build/metal/weights"
    missing = [name for name in ("f12conv", "f12resconv", "verify") if not os.access(tools / name, os.X_OK)]
    if missing:
        d.add("note", "Metal converters", "run and serve build missing tools on first conversion: " + ", ".join(missing),
              METAL["build"].format(stbl=shlex.quote(d.h.where)))
    else:
        d.add("ok", "Metal converters", str(tools))


# Named after its model, so that an engine for another model can be installed beside it.
METAL = {"name": "metal-qwen4", "label": "Metal", "system": "Darwin", "lib": "libstbl-metal-qwen4.dylib",
         "build": "make -C {stbl}/metal/engine install", "device": "Apple Silicon",
         "models": ("qwen4_moe",), "probe": apple_gpu, "doctor": metal_doctor}


BACKENDS = [
    {"name": "cuda", "label": "CUDA", "system": "Linux", "lib": "libstbl.so", "build": "make -C {stbl}", "device": "NVIDIA GPU",
     "models": None, "probe": nvidia, "doctor": lambda d: d.gpu(), "hint": nvcc_hint},
    {"name": "vulkan", "label": "Vulkan", "system": "Linux", "lib": "libstbl-vulkan.so", "build": "make -C {stbl}/vk lib",
     "device": "Vulkan GPU", "models": ("deepseek_v41",), "probe": vulkan, "doctor": lambda d: d.vulkan_gpu(), "hint": vk_hint},
    METAL,
]


def model_type(model):
    """MODEL's model_type (a checkpoint directory, a Hugging Face repo id a model.json names, or None: the default checkpoint),
    or None when it cannot be told here without the network."""
    import model_registry
    try:
        d = os.path.expanduser(model) if model else model_registry.default_dir()
        if os.path.isdir(d):
            return model_registry.model_type(d)
        return model_registry.by_repo(model)[0]
    except (OSError, ValueError, SystemExit):
        return None


def row_of(lib, name=None, system=None):
    """For --lib, use the named backend on this system, else match the file name, else take the first local backend."""
    here = [b for b in BACKENDS if b["system"] == (system or SYSTEM)] or BACKENDS
    return (next((b for b in here if b["name"] == name), None) or next((b for b in here if b["lib"] == os.path.basename(lib)), None)
            or here[0])


KV_POLICIES = ("resident", "tiered", "auto")
KV_DEFAULT_HOT = 32768  # Match kHotWindow in metal/engine/kv_policy.h when choosing the open entry and session store.


def add_kv_policy(ap):
    ap.add_argument("--kv-policy", choices=KV_POLICIES,
                    help="Metal KV storage. Use resident for all rows in memory, tiered for a fixed window "
                         f"(STBL_METAL_KV_HOT, default {KV_DEFAULT_HOT}), or auto to budget a window for contexts "
                         f"above {KV_DEFAULT_HOT}. Overrides STBL_METAL_KV_POLICY. Without either policy, "
                         "STBL_METAL_KV_HOT still works.")


def apply_kv_policy(path, policy, backend=None):
    if policy is not None:
        if row_of(path, backend) is not METAL:
            sys.exit("stblarge: --kv-policy is available on Metal only")
        os.environ["STBL_METAL_KV_POLICY"] = policy


def auto_tiered(ctx):
    return os.environ.get("STBL_METAL_KV_POLICY") == "auto" and ctx > KV_DEFAULT_HOT


def metal_kv(path, lib, backend=None, *, ctx=None):
    """Check explicit KV requests before a fetch. With a context, select the matching session storage."""
    policy = os.environ.get("STBL_METAL_KV_POLICY")
    hot = os.environ.get("STBL_METAL_KV_HOT")
    trace = os.environ.get("STBL_METAL_KV_TRACE")
    if not policy and hot in (None, "", "0") and not trace:
        return False
    if row_of(path, backend) is not METAL:
        return False
    if policy and policy not in KV_POLICIES:
        sys.exit("STBL_METAL_KV_POLICY must be resident, tiered or auto")
    if policy in ("resident", "auto"):
        # Older libraries only understand HOT. An explicit resident request must disable it there too.
        os.environ["STBL_METAL_KV_HOT"] = hot = "0"
    elif policy == "tiered" and hot in (None, "", "0"):
        os.environ["STBL_METAL_KV_HOT"] = hot = str(KV_DEFAULT_HOT)
    n = 0
    if hot not in (None, "", "0"):
        # Match kv_settings() even when Python is given more digits than int() accepts.
        digits = hot.lstrip("0")
        n = int(digits) if digits.isascii() and digits.isdecimal() and len(digits) <= 10 else 0
        if not n or n % 4 or n > 1 << 30:
            raise SystemExit("STBL_METAL_KV_HOT must be 0 or a positive multiple of 4 up to 2^30")
    if policy in ("tiered", "auto") and not hasattr(lib, "stbl_metal_kv_policy"):
        sys.exit(f"stbl: {path} lacks stbl_metal_kv_policy for {policy}. Rebuild with make -C stbl/metal/engine install")
    if (n or trace or policy == "auto") and not hasattr(lib, "stbl_metal_kv_stats"):
        raise SystemExit(f"stbl: {path} lacks tiered KV and selection tracing. Rebuild with make -C stbl/metal/engine install")
    if ctx is not None and policy:
        return auto_tiered(ctx) or 0 < n < ctx
    return bool(n)


class Pick:
    """What pick() found: row and lib (None: none to use, why() says why and fixes() what to do); note, the line to print when
    the library picked is not the only one that runs here."""

    def __init__(self, where, system, model, probe):
        self.where, self.system, self.model, self._probe = where, system, model, probe
        self.rows = [b for b in BACKENDS if b["system"] == system]
        self.row = self.lib = self.note = self.stop = self.named = None
        self.seen, self._t = {}, False

    def path(self, b):
        return os.path.join(self.where, b["lib"])

    def built(self, b):
        return os.path.isfile(self.path(b))

    def hw(self, b):
        if b["name"] not in self.seen:
            self.seen[b["name"]] = self._probe(b)
        return self.seen[b["name"]]

    def model_type(self):
        if self._t is False:
            self._t = model_type(self.model)
        return self._t

    def runs(self, b):
        return b["models"] is None or self.model_type() is None or self.model_type() in b["models"]

    def build(self, b):
        hint = b.get("hint") and b["hint"](self.where, False)
        return b["build"].format(stbl=shlex.quote(self.where)) + (f"; {hint}" if hint else "")

    def device(self, b):
        found, detail = self.hw(b)
        return f"{b['device']}: {detail}" if found else f"no {b['device']} found ({detail})"

    def only(self, b):
        return f"it runs {', '.join(b['models'])} only, and this is {self.model_type()}"

    def state(self, b):
        """A backend's line in why(): built or not (and how), its device, the models it runs when this one is not of them."""
        return (f"{b['label']}: {self.path(b)} " + ("is built" if self.built(b) else f"is not built ({self.build(b)})")
                + f"; {self.device(b)}" + ("" if self.runs(b) else f"; {self.only(b)}"))

    def why(self):
        if self.stop:
            return f"{self.stop} (nothing was downloaded or loaded). More: stblarge doctor"
        if not self.rows:
            return (f"no engine library runs on {self.system}: " + "; ".join(f"the {b['label']} engine runs on {b['system']}" for b in BACKENDS)
                    + " (nothing was downloaded or loaded)")
        return "\n  ".join(["no engine library for this machine (nothing was downloaded or loaded):", *map(self.state, self.rows)]) + \
            "\nMore: stblarge doctor"

    def fixes(self):
        """What to run when none was picked: building the libraries of the devices found here, else of every backend here."""
        if self.stop:
            b = next((x for x in self.rows if self.named and x["name"] == self.named[1]), None)
            return self.build(b) if b and not self.built(b) else None
        todo = [b for b in self.rows if not self.built(b) and self.runs(b)]
        todo = [b for b in todo if self.hw(b)[0]] or todo
        return " or ".join(self.build(b) + (f" ({b['label']})" if len(todo) > 1 else "") for b in todo) or None

    def line(self):
        """stblarge list's engine line: the library picked, else why none and what to build."""
        if self.lib:
            return f"{self.row['label']} ({self.lib})"
        if self.stop or not self.rows:
            return self.stop or f"none runs on {self.system} (" + "; ".join(f"the {b['label']} engine runs on {b['system']}" for b in BACKENDS) + ")"
        return "none built for this machine" + (f": {self.fixes()}" if self.fixes() else f" ({'; '.join(map(self.state, self.rows))})")

    def summary(self):
        """stblarge doctor's engine line: each backend of this system, and the one picked."""
        each = [f"{b['label']}: {'built' if self.built(b) else 'not built'}, {self.device(b)}" + ("" if self.runs(b) else f", {self.only(b)}")
                for b in self.rows]
        if self.row:
            each.append(f"Picked: {self.row['label']}" + (f" ({self.named[0]})" if self.named else ""))
        return ". ".join(each) if each else f"no backend runs on {self.system}"


def pick(lib=None, backend=None, model=None, env=None, where=None, system=None, probe=None, look=False, any_model=False):
    """The engine library to use: lib (--lib) as given; else the backend named (--backend, else env's STBL_BACKEND), when it is
    built, runs the model and its device is here; else of the libraries built for this system that run the model, the only
    one, or the first whose device is here. model: MODEL as run and serve take it (its model_type found when a row lists
    models). where: the libraries' directory (default stbl/); probe: (row) -> (found, detail), default the row's; look: probe
    every backend (doctor); any_model: no MODEL was given and none is about to load, so the default checkpoint rules out no
    backend (list, doctor)."""
    env = os.environ if env is None else env
    p = Pick(where or HERE, system or SYSTEM, model, probe or (lambda b: b["probe"]()))
    if any_model:
        p._t = None
    name = backend or env.get("STBL_BACKEND") or None
    if lib:
        p.lib, p.row = lib, row_of(lib, name, p.system)
        if p.row is METAL and not p.runs(p.row):
            p.stop = f"{lib}: {p.only(p.row)}"
            p.lib = p.row = None
        return p
    if name:
        src = f"--backend {name}" if backend else f"STBL_BACKEND={name}"
        p.named = (src, name)
        b = next((x for x in BACKENDS if x["name"] == name), None)
        if b is None:
            p.stop = f"{src}: no such backend (stbl/backends.py has {', '.join(x['name'] for x in BACKENDS)})"
        elif b["system"] != p.system:
            p.stop = f"{src}: the {b['label']} engine runs on {b['system']}, and this is {p.system}"
        elif not p.built(b):
            p.stop = f"{src}: {p.path(b)} is not built: {p.build(b)}"
        elif not p.runs(b):
            p.stop = f"{src}: {p.only(b)}"
        elif not p.hw(b)[0]:
            p.stop = f"{src}: {p.device(b)}, which the {b['label']} engine runs on"
        else:
            p.row = b
    else:
        can = [b for b in p.rows if p.built(b) and p.runs(b)]
        here = can if len(can) == 1 else [b for b in can if p.hw(b)[0]]
        if here:
            p.row = here[0]
        if len(here) > 1:
            p.note = (f"engine: {p.row['label']} ({p.path(p.row)}); " + ", ".join(f"{b['label']} ({p.path(b)})" for b in here[1:])
                      + f" can run here too: --backend {here[1]['name']} (or STBL_BACKEND={here[1]['name']}) picks it")
    if p.row:
        p.lib = p.path(p.row)
    if look:
        for b in p.rows:
            p.hw(b)
    return p


def add_args(ap):
    """Engine options shared by run and serve."""
    add_kv_policy(ap)
    ap.add_argument("--lib", metavar="SO", help="the engine library to load (default: the one this machine uses, stbl/backends.py)")
    ap.add_argument("--backend", metavar="NAME", help=f"the engine library of this backend ({', '.join(b['name'] for b in BACKENDS)}): "
                    "it, or a stop that says why (default: STBL_BACKEND, else the one built for this machine's device)")
    ap.add_argument("--experts", dest="metal_experts", type=int, default=0, metavar="N",
                    help="Metal expert cache slots (0: automatic). A positive count overrides --reserve and other cache limits. "
                    "Fewer slots can increase SSD reads.")


def metal_expert_slots(a):
    """Check the explicit slot count before a fetch and before conversion to stbl_open's signed int."""
    count = getattr(a, "metal_experts", 0)
    if not isinstance(count, int) or not 0 <= count < 1 << 31:
        sys.exit("stblarge: --experts must be between 0 and 2147483647")
    if count and row_of(a.lib, getattr(a, "backend", None)) is not METAL:
        sys.exit("stblarge: --experts is available on Metal only")
    return count


def choose(lib=None, backend=None, model=None):
    """pick()'s library for run, serve, run.py and bench_suite.py, its note on stderr; none: a stop that says why (SystemExit)."""
    p = pick(lib, backend, model)
    if p.lib is None:
        sys.exit("stblarge: " + p.why())
    if p.note:
        print("stblarge: " + p.note, file=sys.stderr, flush=True)
    return p.lib


# The entry points serve.Engine, which both run and serve load, binds on every library. The others it uses are optional: it
# goes on without stbl_draft_leaf, stbl_logit_at, stbl_top1, stbl_sample_gpu, and the image and sequence slot ones.
ENGINE_SYMBOLS = (
    "stbl_open", "stbl_close", "stbl_error", "stbl_vocab", "stbl_stats", "stbl_step_n", "stbl_prefill", "stbl_rollback", "stbl_reset",
    "stbl_pos", "stbl_head_screen_mode", "stbl_draft", "stbl_draft_lazy", "stbl_draft_auto", "stbl_state_size", "stbl_state_save",
    "stbl_state_load", "stbl_cache_keys", "stbl_cache_warm", "stbl_cache_free_slots")


class OldLibrary(OSError):
    """An engine library that loads, but lacks entry points run and serve need."""


def missing_symbols(engine):
    need = [*ENGINE_SYMBOLS]
    if hasattr(engine, "stbl_draft_leaf"):  # serve.Engine then ends every round with stbl_rollback_path
        need.append("stbl_rollback_path")
    return [name for name in need if not hasattr(engine, name)]


def load_library(lib, backend=None):
    engine = ctypes.CDLL(lib)
    if row_of(lib, backend) is METAL:
        missing = missing_symbols(engine)
        if missing:
            raise OldLibrary(f"an older build, without {', '.join(missing)}, which run and serve need")
    return engine


def check(lib, backend=None):
    """Before a model is fetched, converted or loaded: the engine library is there and loads; else why, and what to do
    (SystemExit), in the words of its backend (row_of)."""
    try:
        engine = load_library(lib, backend)
    except OldLibrary as e:
        # Built from this checkout, whose serve.py needs them: --lib can name another checkout's, which would come out the same.
        new = os.path.join(HERE, METAL["lib"])
        sys.exit(f"stblarge: the engine library {lib} is {e}: install it again with {METAL['build'].format(stbl=shlex.quote(HERE))}"
                 + ("" if os.path.abspath(lib) == new else f", then leave --lib out or name {new}") + " (nothing was downloaded or loaded)")
    except OSError as e:
        b, tree = row_of(lib, backend), os.path.dirname(os.path.abspath(lib))
        build = b["build"].format(stbl=shlex.quote(tree))
        hint = b.get("hint") and b["hint"](tree, os.path.isfile(lib))
        if not os.path.isfile(lib):
            sys.exit(f"stblarge: the engine library {lib} is not built: build it with {build} (nothing was downloaded or loaded)"
                     + (f"; {hint}" if hint else ""))
        found, detail = b["probe"]()
        if found:
            sys.exit(f"stblarge: the engine library {lib} does not load ({e}): build it again on this machine, with {build}"
                     + (f" ({hint})" if hint else ""))
        sys.exit(f"stblarge: the engine library {lib} does not load ({e}); no {b['device']} found ({detail}), which the {b['label']} "
                 f"engine runs on. If one is there, build it again on this machine, with {build}")
    if row_of(lib, backend) is METAL:
        metal_kv(lib, engine, backend)
        problem = shader_error(lib, os.environ)
        if problem:
            sys.exit("stblarge: " + problem)
    return engine


def cache_gib(value):
    """Do not let a nonzero amount underflow to the no-limit sentinel before reaching the engine."""
    amount = float(value)
    if amount == 0 and isinstance(value, str) and re.search("[1-9]", value.lower().partition("e")[0]):
        raise ValueError("budget too small to represent")
    return amount


CACHE_LIMIT_VARS = ("STBL_CACHE_HEADROOM_GIB", "STBL_CACHE_RESERVE_GIB", "STBL_CACHE_MAX_GIB")


def active_limit(name, amount):
    # Zero headroom replaces the default. Other zeros disable their limits.
    return name == "STBL_CACHE_HEADROOM_GIB" or amount > 0


def open_entry(lib, backend, engine, reserve=None, *, ctx, experts=0, session_budget=None):
    """Choose before run and serve set their own headroom and session defaults. Metal's original stbl_open ignores
    those variables. Explicit limits and auto KV above the resident threshold request automatic sizing."""
    if row_of(lib, backend) is not METAL:
        return "stbl_open"
    if ctx < 1 or ctypes.c_int(ctx).value != ctx:
        sys.exit("stblarge: --ctx must be positive and fit in a signed C int on Metal")
    if ctypes.c_int(experts).value != experts:  # A wrapped count can switch between fixed and automatic sizing.
        sys.exit("stblarge: --experts must fit in a signed C int on Metal")

    def gib(name, value):
        try:
            # The native parser accepts neither digit separators nor non-ASCII digits.
            if isinstance(value, str) and ("_" in value or not value.isascii()):
                raise ValueError
            amount = cache_gib(value)
        except ValueError:
            amount = -1
        if not 0 <= amount < 2**34:  # GiB must fit in a uint64_t byte count.
            sys.exit(f"stblarge: {name} must be a finite, non-negative number of GiB below {2**34} on Metal")
        if name == "STBL_CACHE_MAX_GIB" and 0 < amount < 2**-30:
            sys.exit(f"stblarge: {name} is smaller than one byte")
        return amount

    if session_budget is not None:
        gib("--session-budget-gib", session_budget)
    name = "--reserve"
    if reserve is None and os.environ.get("STBL_GLOBAL_RESERVE_GIB"):  # run.apply_reserve takes it too
        name, reserve = "STBL_GLOBAL_RESERVE_GIB", os.environ["STBL_GLOBAL_RESERVE_GIB"]
    requested = gib(name, reserve or 0) > 0
    for name in CACHE_LIMIT_VARS:
        value = os.environ.get(name)
        if value and active_limit(name, gib(name, value)):
            requested = True
    if not requested and (experts > 0 or not auto_tiered(ctx)):
        return "stbl_open"
    if experts > 0:
        print("stbl: --experts fixes the slot count, so automatic cache limits do not apply", file=sys.stderr)
        return "stbl_open"
    if not hasattr(engine, "stbl_metal_open_with_limits"):
        sys.exit(f"stblarge: {lib} lacks stbl_metal_open_with_limits for --reserve and other cache limits. "
                 f"Rebuild with {METAL['build'].format(stbl=shlex.quote(HERE))} (nothing was downloaded or loaded)")
    return "stbl_metal_open_with_limits"


def given_features(parallel=1, prefill=None, images=None, env=None):
    """What the user asked for that the Metal engine does not have, by option or environment, as the messages name it. Called
    before serve puts --prefill into STBL_PF_FAST, which it replaces."""
    env = os.environ if env is None else env
    given = [f"--parallel {parallel}"] if parallel > 1 else []
    given += ["--prefill fast"] if prefill == "fast" else []
    given += ["--image"] if images else []
    return given + [f"{k}={env[k]}" for k in ("STBL_PF_FAST", "STBL_QW_LEAF")
                    if env.get(k) not in (None, "", "0") and not (k == "STBL_PF_FAST" and prefill)]


def refuse_features(lib, backend, given):
    """A stop (SystemExit) when given (given_features) has something the library does not do."""
    if given and row_of(lib, backend) is METAL:
        sys.exit(f"stblarge: not supported on Metal: {', '.join(given)}. Leave {'it' if len(given) == 1 else 'them'} out "
                 "(nothing was downloaded or loaded)")


def no_images(lib, backend=None):
    """Why the library takes no images, whatever the model; None when that is the model's to say (model_registry.images_refused)."""
    return "the Metal engine takes text only" if row_of(lib, backend) is METAL else None
