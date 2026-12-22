# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""Mistral native checkpoints (ckpt_native.py: params.json, tekken.json and consolidated*.safetensors, no config.json;
NemoChonk-Nano-95B-A7B-Preview, models/mistral_large5) through the shared modules, without a GPU, the engine, weights or a network:
- testdata/NemoChonk-Nano-95B-A7B-Preview: the checkpoint's own files, byte for byte (as test_testdata.py does for its files);
- stblarge run / list (test_cli_errors.py's stand-ins, a process each): a checkpoint without tekken.json names it and the line
  that fetches it; a Mistral checkpoint no model here takes names the params.json keys looked for; a whole native snapshot in the
  cache is ready, one without a shard says so;
- stblarge doctor (test_doctor.py's stand-in machine): a whole native checkpoint is ok, one without tekken.json or a shard, or
  with a shard cut short, fails naming it;
- model_registry and cli.resolve (test_qwen_base.py's stand-in huggingface_hub): params.json names the model by its model.json
  "params_keys", another params.json is refused naming them, a config.json beside params.json is read first; another repo with
  params.json and no config.json is fetched as the model it names, one with neither is not a model this engine runs.
usage: test_mistral_native.py"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "testdata", "NemoChonk-Nano-95B-A7B-Preview")
MI = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
SHA256 = {"params.json": "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
          "LICENSE.md": "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b",
          "chat_ids.json": "f795804bc90a8054f9fdea37b6844b3aed74cc49d6ba302174c9a2714b071dd0",
          "image_ref.json": "c7d02f8b1af434eb52655459b1ff777a160c1a9deaac10c86066a0ebd5e19e84"}
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILED.append(name)


def testdata_part():
    for rel, want in SHA256.items():
        got = hashlib.sha256(open(os.path.join(DATA, rel), "rb").read()).hexdigest()
        check(f"testdata {rel}", got == want, got)


def cli_part():
    import test_cli_errors as tce
    tce.write(os.path.join(tce.TMP, "stub", "huggingface_hub", "__init__.py"), tce.STUB)  # as its main() sets them up
    tce.write(os.path.join(tce.TMP, "stub", "huggingface_hub", "errors.py"), tce.STUB_ERRORS)
    tce.write(os.path.join(tce.TMP, "runner.py"), tce.RUNNER)
    n = len(tce.FAILED)

    def native(d, tekken=True, shards=("consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"), params=None):
        os.makedirs(d, exist_ok=True)
        if params is None:
            shutil.copy(os.path.join(DATA, "params.json"), d)
        else:
            tce.write(os.path.join(d, "params.json"), json.dumps(params))
        if tekken:
            tce.write(os.path.join(d, "tekken.json"), "{}")
        names = ("consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors")
        tce.write(os.path.join(d, "consolidated.safetensors.index.json"), json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(names)}}))
        for s in shards:
            tce.write(os.path.join(d, s), "x")
        return d
    bare = native(os.path.join(tce.TMP, "models", "NemoChonk-bare"), tekken=False)
    tce.case("mistral: run DIR without tekken.json", ["run", bare, "-p", "x"],
             has=[r"lacks tekken\.json", re.escape(f"hf download {MI} tekken.json --local-dir {bare}")], lacks=[r"config\.json missing", tce.DS])
    other = native(os.path.join(tce.TMP, "models", "mistral-other"), params={"dim": 8, "n_layers": 2})
    tce.case("mistral: run DIR of a Mistral checkpoint no model here takes", ["run", other, "-p", "x"],
             has=[r"no chat format here takes this Mistral checkpoint", r"hybrid_layer_pattern"], lacks=[r"config\.json missing"])
    rev = "0123456789abcdef0123456789abcdef01234567"
    for tag, shards, has in (("whole", None, r"ready   yes"), ("shard", ("consolidated-00001-of-00002.safetensors",), r"download not whole \(1 files missing")):
        cache = os.path.join(tce.TMP, f"hub-mi-{tag}")
        base = os.path.join(cache, "models--" + MI.replace("/", "--"))
        tce.write(os.path.join(base, "refs", "main"), rev)
        native(os.path.join(base, "snapshots", rev), **({"shards": shards} if shards else {}))
        tce.case(f"mistral: list, a native snapshot in the cache ({tag})", ["list"], want_rc=0,
                 env={"HOME": os.path.join(tce.TMP, "home-empty"), "HF_HUB_CACHE": cache}, has=[re.escape(MI), has])
    FAILED.extend(tce.FAILED[n:])


def upstream_test(name):
    """A test module that runs its checks as it loads (test_doctor.py), for its helpers: its own output put aside."""
    spec = importlib.util.spec_from_file_location(f"{name}_helpers", os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            spec.loader.exec_module(mod)
        except SystemExit:
            pass
    return mod


def doctor_part():
    td = upstream_test("test_doctor")

    def native(name, tekken=True, shards=2, cut=False, drop=None):
        d = os.path.join(td.TMP, "models", name)
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(DATA, "params.json"), d)
        if tekken:
            open(os.path.join(d, "tekken.json"), "w").close()
        wm = {}
        for i in range(shards):
            s = f"consolidated-{i + 1:05d}-of-{shards:05d}.safetensors"
            if s != drop:
                td.shard(os.path.join(d, s), [(f"w{i}", 4096)], cut=100 if cut and i == shards - 1 else 0)
            wm[f"w{i}"] = s
        with open(os.path.join(d, "consolidated.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": wm}, f)
        return d
    c, r, _ = td.rows(td.Fake("mi"), native("NemoChonk-Nano-95B-A7B-Preview"))
    check("doctor: a whole Mistral native checkpoint (params.json, no config.json): model ok, no copies",
          r["model"]["status"] == "ok" and r["copies"]["status"] == "ok", (r["model"], r["copies"]))
    c, r, _ = td.rows(td.Fake("minotk"), native("mi-notekken", tekken=False))
    check("doctor: tekken.json missing: FAIL naming it", c == 2 and r["model"]["status"] == "FAIL" and "tekken.json" in r["model"]["now"], r["model"])
    c, r, _ = td.rows(td.Fake("mimiss"), native("mi-miss", drop="consolidated-00002-of-00002.safetensors"))
    check("doctor: a shard missing: FAIL naming it", c == 2 and "consolidated-00002-of-00002.safetensors" in r["model"]["now"], r["model"])
    c, r, _ = td.rows(td.Fake("micut"), native("mi-cut", cut=True))
    check("doctor: a shard cut short: FAIL", c == 2 and "end early" in r["model"]["now"], r["model"])


def quiet(fn, *a):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            r = fn(*a)
        except SystemExit as e:
            r = ("exit", e.code)
    return r, out.getvalue(), err.getvalue()


def registry_part():
    os.environ["HOME"] = tempfile.mkdtemp(prefix="stbl-mi-home-")  # resolve looks in ~/models and the Hugging Face cache: empty
    for k in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        os.environ.pop(k, None)
    import cli
    import ckpt_native
    import model_registry as R
    root = tempfile.mkdtemp(prefix="stbl-mi-registry-")
    v = R.MODELS["mistral_large5"]
    nat = os.path.join(root, "mistral-native")
    os.makedirs(nat)
    shutil.copy(os.path.join(DATA, "params.json"), nat)
    check("registry: params.json names the model", ckpt_native.is_native(nat) and R.model_type(nat) == "mistral_large5"
          and R.quant_method(nat) is None and R.entry("mistral_large5", nat) is v)
    check("registry: model.json params_keys = ckpt_native.h's kNativeTypes keys",
          '"mistral_large5", "MistralLarge5ForCausalLM", "' + " ".join(v["params_keys"]) + '"' in open(os.path.join(HERE, "ckpt_native.h")).read())
    other = os.path.join(root, "mistral-other")
    os.makedirs(other)
    json.dump({"dim": 8, "n_layers": 2}, open(os.path.join(other, "params.json"), "w"))
    r, _, _ = quiet(R.model_type, other)
    check("registry: another params.json is refused, naming the keys looked for", isinstance(r, tuple) and "hybrid_layer_pattern" in str(r[1]), str(r))
    hf = os.path.join(root, "mistral-hf")
    os.makedirs(hf)
    json.dump({"model_type": "mistral_large5"}, open(os.path.join(hf, "config.json"), "w"))
    shutil.copy(os.path.join(nat, "params.json"), hf)
    check("registry: a config.json beside params.json is read first", not ckpt_native.is_native(hf) and R.model_type(hf) == "mistral_large5")
    # cli.missing_files and doctor's shards of a native checkpoint
    open(os.path.join(nat, "tekken.json"), "w").close()
    check("missing_files: without an index, the one weights file", cli.missing_files(nat) == ["consolidated.safetensors"], cli.missing_files(nat))
    with open(os.path.join(nat, ckpt_native.INDEX), "w") as f:
        f.write("{")
    check("missing_files: an unreadable index named", cli.missing_files(nat) == [f"{ckpt_native.INDEX} (unreadable)"], cli.missing_files(nat))
    os.remove(os.path.join(nat, ckpt_native.INDEX))

    # cli.resolve of a repo not here, on a stand-in huggingface_hub (test_qwen_base.py's)
    hub = types.ModuleType("huggingface_hub")
    e = hub.errors = types.ModuleType("huggingface_hub.errors")
    e.HfHubHTTPError = type("HfHubHTTPError", (OSError,), {})
    e.RepositoryNotFoundError = type("RepositoryNotFoundError", (e.HfHubHTTPError,), {})
    e.GatedRepoError = type("GatedRepoError", (e.RepositoryNotFoundError,), {})
    e.RevisionNotFoundError = type("RevisionNotFoundError", (e.HfHubHTTPError,), {})
    e.EntryNotFoundError = type("EntryNotFoundError", (Exception,), {})
    e.LocalEntryNotFoundError = type("LocalEntryNotFoundError", (FileNotFoundError, e.EntryNotFoundError), {})
    e.HFValidationError = type("HFValidationError", (ValueError,), {})
    hub.snapshot_download = lambda model, revision=None: os.path.join(root, "hf-" + model.replace("/", "--"))
    keep = {k: sys.modules.get(k) for k in ("huggingface_hub", "huggingface_hub.errors")}
    sys.modules["huggingface_hub"], sys.modules["huggingface_hub.errors"] = hub, hub.errors
    keep_free, cli.free_gb = cli.free_gb, lambda path: 1e9
    try:
        def dl(model, name, revision=None):
            if name == "config.json":
                raise e.EntryNotFoundError(name)
            return os.path.join(nat, name)
        hub.hf_hub_download = dl
        _, _, err = quiet(cli.resolve, "someone/mistral-native")
        check("resolve: another repo with params.json only is fetched as the model it names", "fetching someone/mistral-native" in err, err.strip()[:160])
        hub.hf_hub_download = lambda model, name, revision=None: (_ for _ in ()).throw(e.EntryNotFoundError(name))
        r, _, err = quiet(cli.resolve, "someone/no-model")
        check("resolve: another repo with neither is not a model this engine runs", "has no config.json on Hugging Face" in str(r) + err, (str(r) + err)[:160])
        offline = []
        hub.hf_hub_download = lambda model, name, revision=None: offline.append(name) or (_ for _ in ()).throw(e.LocalEntryNotFoundError(name))
        try:
            ckpt_native.hub_dir(hub.hf_hub_download, e, "someone/offline", None)
            got = "no error"
        except e.LocalEntryNotFoundError:
            got = "LocalEntryNotFoundError"
        check("hub_dir: config.json not in the local cache is raised as it is, params.json not asked for", got == "LocalEntryNotFoundError"
              and offline == ["config.json"], f"{got}, asked {offline}")
    finally:
        cli.free_gb = keep_free
        for k, m in keep.items():
            if m is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = m


def main():
    testdata_part()
    cli_part()
    doctor_part()
    registry_part()
    print(f"test_mistral_native: {len(FAILED)} failed" + (": " + ", ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
