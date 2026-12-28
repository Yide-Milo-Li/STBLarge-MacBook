"""image_deps.py (a model's image libraries installed the first time stblarge run / serve starts it), on stand-ins: no network, no
real install. The model registry's images_refused and vision_module are replaced by a stand-in model whose vision_pre names a
group; pyproject.toml is the real one (its groups read), the install a stand-in command that writes a distribution where the
real one would put it.
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT):
  groups     pyproject.toml's qwen-images, hy4-images and glm-images are Pillow alone (no torch, no torchvision); every *-images
             group's Pillow requirement is the dev group's, upper bound included
  present    the group's packages importable: nothing installed, nothing said, True
  offline    HF_HUB_OFFLINE=1 or STBL_IMAGE_INSTALL=0: no install; one line naming what is missing and the pip command; False
  install    a writable environment: the install command is the installer's with the missing packages alone (no --target);
             a read-only one: --target ~/.cache/stblarge/pylib/<python>, that directory put on sys.path and PYTHONPATH, the
             package then imported from it; one line saying what was installed and how large; True
  failed     the installer fails: a line with its last words and the pip command; False
  none       no pip and no uv: a line saying so; False
  text only  a model that takes no images (images_refused not None): nothing done
  pins       what a build takes is bounded: docker/Dockerfile's images by digest, its apt-get from a dated Ubuntu snapshot in each
             stage, and an upper bound on every package of pyproject.toml, the build's own (setuptools) included
usage: test_image_deps.py   (exit 0 when every check passes and every counter-example is caught)"""
import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import image_deps as D  # noqa: E402
import model_registry  # noqa: E402

RES = {"fail": 0, "uncaught": 0}
WORK = tempfile.mkdtemp(prefix="stbl-test-image-deps-")
os.environ["STBL_CACHE"] = os.path.join(WORK, "cache")
PKG = "stbltestimgpkg"  # a distribution that exists nowhere: the stand-in install makes it


def say_(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)
    RES["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {str(detail)[:300]}", flush=True)
    RES["uncaught"] += not ok


class Lines(list):
    def __call__(self, t):
        self.append(t)


def stand_in(group="test-images", refused=None):
    model_registry.images_refused = lambda ck: refused
    model_registry.vision_module = lambda ck: types.SimpleNamespace(VP=types.SimpleNamespace(PIP_GROUP=group))


def fake_install(rc=0):
    """a subprocess.run stand-in: records the command; with rc 0 writes PKG (module and dist-info) where the install would go"""
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if rc:
            return subprocess.CompletedProcess(cmd, rc, "", "ERROR: No matching distribution found for " + PKG)
        d = cmd[cmd.index("--target") + 1] if "--target" in cmd else ENVDIR
        os.makedirs(os.path.join(d, PKG), exist_ok=True)
        open(os.path.join(d, PKG, "__init__.py"), "w").write("")
        di = os.path.join(d, f"{PKG}-1.2.0.dist-info")
        os.makedirs(di, exist_ok=True)
        open(os.path.join(di, "METADATA"), "w").write(f"Metadata-Version: 2.1\nName: {PKG}\nVersion: 1.2.0\n")
        open(os.path.join(di, "RECORD"), "w").write(f"{PKG}/__init__.py,,0\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run, calls


def reset():
    for k in list(sys.modules):
        if k == PKG:
            del sys.modules[k]
    sys.path[:] = [p for p in sys.path if WORK not in p]
    os.environ.pop("PYTHONPATH", None)
    importlib.invalidate_caches()


real_groups, real_run, real_writable, real_installer = D.group_requirements, subprocess.run, D.writable_env, D.installer
groups = {g: real_groups(g) for g in ("qwen-images", "hy4-images", "glm-images", "ds-images")}
say_("groups: qwen-images, hy4-images, glm-images, ds-images are Pillow alone", all(v and all(r.lower().startswith("pillow") for r in v) for v in groups.values())
     and not any("torch" in r for v in groups.values() for r in v), groups)
import tomllib  # noqa: E402
with open(D.PYPROJECT, "rb") as f:
    extras = tomllib.load(f)["project"]["optional-dependencies"]
dev_pillow = [r for r in extras["dev"] if r.lower().startswith("pillow")]
image_groups = {g: v for g, v in extras.items() if g.endswith("-images")}


def pillow_as_dev(gs):
    """every group's Pillow requirement is the dev group's, both bounds"""
    return len(dev_pillow) == 1 and "<" in dev_pillow[0] and bool(gs) and all([r for r in v if r.lower().startswith("pillow")] == dev_pillow
                                                                            for v in gs.values())


say_("groups: every *-images group's Pillow requirement is the dev group's, upper bound included", pillow_as_dev(image_groups),
     (image_groups, dev_pillow))
caught("groups counter-example: an image group with no upper bound", not pillow_as_dev(dict(image_groups, **{"ds-images": ["pillow>=12.3.0"]})),
       dev_pillow)

def unpinned(docker, project):
    """The lines of a Dockerfile and the packages of a pyproject.toml that nothing pins or bounds."""
    stages = re.split(r"^(?=FROM )", docker, flags=re.M)
    bad = [s.split("\n")[0] for s in stages[1:] if not re.match(r"FROM \S+@sha256:[0-9a-f]{64}( AS \w+)?\n", s)]
    dated = re.search(r"^ARG UBUNTU_SNAPSHOT=\d{8}T\d{6}Z$", stages[0], re.M)
    for s in stages[1:]:
        steps = re.findall(r"^RUN (?:.*\\\n)*.*", s, re.M)
        bad += [x for x in steps if "apt-get update" in x and not (dated and "\nARG UBUNTU_SNAPSHOT\n" in s and re.search(
            r"snapshot\.ubuntu\.com/ubuntu/\$\{UBUNTU_SNAPSHOT\}/.*ubuntu\.sources && \\\n.*apt-get update", x))]
    p = tomllib.loads(project)
    return bad + [r for g in [p["build-system"]["requires"], *p["project"]["optional-dependencies"].values()] for r in g if ",<" not in r]


TOP = os.path.dirname(HERE)
if os.path.isfile(os.path.join(TOP, "docker", "Dockerfile")):
    DF, PP = (open(os.path.join(TOP, *x)).read() for x in (("docker", "Dockerfile"), ("pyproject.toml",)))
    say_("pins.bounded", unpinned(DF, PP) == [] and DF.count("@sha256:") == 2 and DF.count("apt-get update") == 2, f"{unpinned(DF, PP)}")
    for what, d, p in (("a_tag_alone", re.sub(r"@sha256:\w+", "", DF, count=1), PP),
                       ("no_date_in_the_second_stage", "ARG X\n".join(DF.rsplit("ARG UBUNTU_SNAPSHOT\n", 1)), PP),
                       ("ubuntus_moving_archive", DF.replace("snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}", "ports.ubuntu.com/ubuntu-ports", 1), PP),
                       ("setuptools_open", DF, PP.replace("setuptools>=64,<85", "setuptools>=64"))):
        caught(f"pins.{what}", (d, p) != (DF, PP) and len(unpinned(d, p)) == 1, f"{[x[:60] for x in unpinned(d, p)]}")
D.group_requirements = lambda g: ["pillow>=1.0"] if g == "present" else [f"{PKG}>=1.0"]
stand_in("present")
out = Lines()
r = D.ensure("ck", out)
say_("present: Pillow importable: True, nothing said", r is True and not out, out)

stand_in()
for env in ({"HF_HUB_OFFLINE": "1"}, {"STBL_IMAGE_INSTALL": "0"}):
    os.environ.update(env)
    run, calls = fake_install()
    subprocess.run = run
    out = Lines()
    try:
        r = D.ensure("ck", out)
    finally:
        subprocess.run = real_run
        for k in env:
            os.environ.pop(k)
    say_(f"offline ({list(env)[0]}): no install, one line with the pip command, False", r is False and not calls and len(out) == 1
         and PKG in out[0] and "-m pip install" in out[0] and "text works" in out[0], out)

ENVDIR = os.path.join(WORK, "env-site")
os.makedirs(ENVDIR)
sys.path.insert(0, ENVDIR)
D.writable_env = lambda: True
D.installer = lambda: [sys.executable, "-m", "pip", "install"]
run, calls = fake_install()
subprocess.run = run
out = Lines()
try:
    r = D.ensure("ck", out)
finally:
    subprocess.run = real_run
say_("install (writable environment): the missing package alone, no --target; installed, a line with what and how large; True",
     r is True and calls == [[sys.executable, "-m", "pip", "install", f"{PKG}>=1.0"]] and any("installed for images" in x and PKG in x for x in out), (calls, out))
reset()
import shutil  # noqa: E402
for x in (PKG, f"{PKG}-1.2.0.dist-info"):  # the environment's install moved aside (nothing deleted)
    shutil.move(os.path.join(ENVDIR, x), os.path.join(WORK, "moved-" + x))

D.writable_env = lambda: False
run, calls = fake_install()
subprocess.run = run
out = Lines()
try:
    r = D.ensure("ck", out)
finally:
    subprocess.run = real_run
tgt = D.target_dir()
mod = sys.modules.get(PKG)
say_("install (read-only environment): --target the cache's pylib, on sys.path and PYTHONPATH, imported from there; True",
     r is True and calls and calls[0][calls[0].index("--target") + 1] == tgt and tgt in sys.path and tgt in os.environ.get("PYTHONPATH", "")
     and mod is not None and mod.__file__.startswith(tgt), (calls, out, getattr(mod, "__file__", None)))
reset()
out = Lines()
r = D.ensure("ck", out)
say_("install: a later start finds the earlier install in the cache's pylib: True, nothing said", r is True and not out, out)
real_use = D.use_target
D.use_target = lambda: None  # counter-example: the cache's directory not put on sys.path
reset()
try:
    run, calls = fake_install()
    subprocess.run = run
    out = Lines()
    r2 = D.ensure("ck", out)
finally:
    subprocess.run = real_run
    D.use_target = real_use
caught("install counter-example: the target directory not on sys.path: the package does not import after the install", r2 is False, out)
reset()

D.group_requirements = lambda g: [f"{PKG}x>=1.0"]
run, calls = fake_install(rc=1)
subprocess.run = run
out = Lines()
try:
    r = D.ensure("ck", out)
finally:
    subprocess.run = real_run
say_("failed: a line with the installer's last words and the pip command; False", r is False and any("failed" in x and "No matching distribution" in x
     and "-m pip install" in x for x in out), out)

D.installer = lambda: None
out = Lines()
r = D.ensure("ck", out)
say_("none: neither pip nor uv: a line saying so; False", r is False and any("neither pip nor uv" in x for x in out), out)
D.installer = real_installer
has = importlib.util.find_spec("pip") is not None or shutil.which("uv") is not None  # this Python's own, as it is
say_("none: installer() finds this Python's pip or uv exactly when one is here", (D.installer() is not None) == has, (D.installer(), has))

stand_in(refused="this checkpoint takes text only")
out = Lines()
r = D.ensure("ck", out)
say_("text only: a model that takes no images: nothing done", r is False and not out, out)

print(f"test_image_deps: {RES['fail']} failed, {RES['uncaught']} counter-examples not caught", flush=True)
sys.exit(1 if RES["fail"] or RES["uncaught"] else 0)
