"""A model's image libraries, installed the first time it runs (stblarge run / serve), not before: a model that is never run with
images downloads nothing for them.

ensure(ckpt, say) after the checkpoint is found: when the engine takes images on it (model_registry.images_refused None) and the
packages of its vision_pre.py's PIP_GROUP (pyproject.toml's optional dependency group of that name) are not all importable at the
versions it asks, they are installed and one line says what and how large. Not tried, and the line says what is missing and the
command that installs it (text runs as before either way):
  HF_HUB_OFFLINE=1 (nothing is downloaded) or STBL_IMAGE_INSTALL=0
  no installer: python -m pip, else uv pip
Where they go: the running Python's environment when its site-packages can be written (a user's venv: as pip install -e
'.[group]' would put them); else (a read-only environment, the Docker image's /opt/venv as user 1000) a directory of the
stblarge cache, ~/.cache/stblarge/pylib/<python version>, put on sys.path here and on PYTHONPATH for the processes stblarge starts
(serve's engine runs in this process). The packages are the group's alone (Pillow for every model now), not the project again."""
import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
PYPROJECT = os.path.join(HERE, os.pardir, "pyproject.toml")
IMPORT_NAME = {"pillow": "PIL"}  # a distribution whose module is named otherwise
IMPORT_NAME["opencv-python-headless"] = "cv2"  # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


def target_dir():
    return os.path.join(os.path.expanduser(os.environ.get("STBL_CACHE", "~/.cache/stblarge")), "pylib",
                        f"py{sys.version_info.major}.{sys.version_info.minor}")


def use_target():
    """the cache's library directory on sys.path and PYTHONPATH when it holds anything (an earlier install there)"""
    d = target_dir()
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)
        os.environ["PYTHONPATH"] = d + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
        importlib.invalidate_caches()


def group_requirements(group):
    """the requirement strings of pyproject.toml's optional dependency group"""
    import tomllib
    with open(PYPROJECT, "rb") as f:
        return list(tomllib.load(f)["project"]["optional-dependencies"].get(group, []))


def _version_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def missing(reqs):
    """the requirements not met: the distribution not installed (or not importable), or below a >= bound, or not == a pinned one"""
    out = []
    for r in reqs:
        m = re.match(r"\s*([A-Za-z0-9_.\-]+)\s*(>=|==)?\s*([0-9.]+)?", r)
        name, op, ver = m.group(1), m.group(2), m.group(3)
        try:
            have = importlib.metadata.version(name)
            importlib.import_module(IMPORT_NAME.get(name.lower(), name.replace("-", "_")))
        except Exception:  # noqa: BLE001 (not installed, or a broken install: either way not usable)
            out.append(r)
            continue
        if op == ">=" and _version_tuple(have) < _version_tuple(ver) or op == "==" and _version_tuple(have) != _version_tuple(ver):
            out.append(r)
    return out


def installer():
    """the install command's head: python -m pip, else uv pip for this Python; None when neither is here"""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
    uv = shutil.which("uv")
    return [uv, "pip", "install", "--python", sys.executable] if uv else None


def writable_env():
    p = sysconfig.get_paths()["purelib"]
    return os.access(p, os.W_OK)


def dist_bytes(name):
    try:
        files = importlib.metadata.distribution(name).files or []
        return sum(os.path.getsize(f.locate()) for f in files if os.path.isfile(f.locate()))
    except Exception:  # noqa: BLE001
        return None


def hint(group, reqs):
    return f"{sys.executable} -m pip install " + " ".join(f"'{r}'" for r in reqs) + f" (the '{group}' group of pyproject.toml)"


def ensure(ckpt, say):
    """the model's image libraries in place, or a line saying what is missing and how to install it; returns True when they are"""
    import model_registry
    if model_registry.images_refused(ckpt) is not None:
        return False
    vm = model_registry.vision_module(ckpt)
    group = getattr(getattr(vm, "VP", None), "PIP_GROUP", None)
    if not group:
        return False
    use_target()
    reqs = group_requirements(group)
    lack = missing(reqs)
    if not lack:
        return True
    offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE")
    if offline or os.environ.get("STBL_IMAGE_INSTALL") == "0":
        say(f"images on this model need {', '.join(lack)}, not installed ({'HF_HUB_OFFLINE is set' if offline else 'STBL_IMAGE_INSTALL=0'}): "
            f"text works; to take images: {hint(group, lack)}")
        return False
    head = installer()
    if head is None:
        say(f"images on this model need {', '.join(lack)}, and neither pip nor uv is here to install them: text works; to take "
            f"images: {hint(group, lack)}")
        return False
    cmd = head + list(lack)
    where = "this Python's environment"
    if not writable_env():
        d = target_dir()
        os.makedirs(d, exist_ok=True)
        cmd = head + ["--target", d] + list(lack)
        where = d
    say(f"images on this model need {', '.join(lack)}: installing into {where} (once: later starts find it)")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
        say(f"installing {', '.join(lack)} failed ({tail[0][:200]}): text works; to take images: {hint(group, lack)}")
        return False
    use_target()
    importlib.invalidate_caches()
    left = missing(reqs)
    if left:
        say(f"installed, but {', '.join(left)} still does not import: text works; to take images: {hint(group, left)}")
        return False
    sizes = []
    for q in lack:
        n = re.match(r"\s*([A-Za-z0-9_.\-]+)", q).group(1)
        b = dist_bytes(n)
        sizes.append(f"{n} {importlib.metadata.version(n)}" + (f", {b / 1e6:.1f} MB" if b else ""))
    say(f"installed for images: {'; '.join(sizes)} (into {where})")
    return True
