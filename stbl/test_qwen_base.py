"""Qwen4Exp's changes to the shared engine:
- model.json "variants" (model_registry.entry / by_repo and their use in cli.py; no GPU): the three other model.json files give
  what they gave before (the same dict, the same download size and convert lookups); a model_type with two variants (the
  qwen4_exp model.json when present, else a stand-in with the same shape) gives the variant by the checkpoint's
  quantization_config.quant_method and by repo id, and stblarge run / convert's lookups (warn_copies, convert_model, resolve's
  download size) use it;
- the router softmax (ops/router_softmax.cu, behind stbl_sigmoid / stbl_sigmoid_to): bitwise, counted: STBL_RS_TORCH against
  torch.softmax(bf16 logits, dim=-1, dtype=torch.float) (Qwen4ExpTextTopKRouter.forward), in place = to another buffer, the
  sigmoid unchanged once set back to 0; the vLLM forms against the probe's vectors when QWEN_RS_PROBE names them (counted),
  else reported: STBL_RS_VLLM_TRITON against a Triton kernel with the same four lines as vLLM's _sorted_softmax_topk_kernel
  (when triton imports) and both against float64;
- the BF16 output head (ops/head_bf16.cu, behind stbl_gemv_bf16_n / stbl_head_screen): bitwise, counted: the full head's logits
  = bf16 of the same GEMV's values, its first maximum and the screen's row and value = the lowest row of the greatest rounded
  value, on a head with planted ties (rows whose fp32 values differ by far more than the screen's bound but round to the same
  BF16 value, the greatest fp32 value at a higher row) and on a random head of the real width; the head unchanged after close.
QWEN_RS_PROBE (optional): an .npz with logits_bf16 (uint16 [rows][512]), probs (float32 [rows][512], by expert) and variant
("triton" | "cuda"): vLLM's own softmax of those logits.
usage: test_qwen_base.py          everything (GPU; seconds, under 2 GB)
       test_qwen_base.py --cpu    the model.json part only (no GPU, no torch)
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# an empty home: resolve() looks in ~/models and the Hugging Face cache, which on a machine with the models hold real copies
os.environ["HOME"] = tempfile.mkdtemp(prefix="stbl-qb-home-")
for k in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
    os.environ.pop(k, None)
import model_registry as R  # noqa: E402
import cli  # noqa: E402

bad = 0


def check(name, cond, info=""):
    global bad
    bad += 0 if cond else 1
    print(f"{'ok  ' if cond else 'FAIL'} {name}{': ' + info if info else ''}", flush=True)


# ---------------------------------------------------------------- 1. model.json variants
QWEN_STANDIN = {  # the shape REC's qwen4_exp/model.json takes (values here only for the test)
    "architecture": "Qwen4ExpForConditionalGeneration",
    "variants": [
        {"quant_method": "modelopt", "dir": "~/models/Qwen3.8-Flash-Next-NVFP4", "repo": "local-inference-lab/Qwen3.8-Flash-Next-NVFP4",
         "download": "about 98.5 GiB", "convert": []},
        {"dir": "~/models/Qwen3.8-Flash-Next", "repo": "Qwen/Qwen3.8-Flash-Next", "download": "about 335 GiB",
         "expert_tensors": ["model.language_model.layers.{L}.mlp.experts.gate_up_proj", "model.language_model.layers.{L}.mlp.experts.down_proj"],
         "convert": [{"name": "stand-in", "copy": ".standin", "check": ["{python}", "-c", "raise SystemExit(0)"], "make": [], "gb": 1, "need_gb": 1,
                      "run": ["{python}", "-c", "raise SystemExit(0)"]}]},
    ],
}


def ckpt_dir(root, name, cfg):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    return d


def refused(v, path="stbl/models/x/model.json"):
    """check_entry's line on the model.json v, or None."""
    try:
        R.check_entry(path, v)
    except SystemExit as e:
        return e.code


def cut(v, *path):
    """A copy of v without the key at path."""
    v = json.loads(json.dumps(v))
    o = v
    for k in path[:-1]:
        o = o[k]
    del o[path[-1]]
    return v


def quiet(fn, *a):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            r = fn(*a)
        except SystemExit as e:
            r = ("exit", e.code)
    return r, out.getvalue(), err.getvalue()


def old_size(model):  # cli.resolve's expression before variants (over the model.json files it knew: none with variants)
    return next((v["download"] for v in R.MODELS.values() if "variants" not in v and v["repo"] == model), "all of its weights")


def old_convert_type(model):  # cli.convert_model's expression before variants (likewise)
    return next((k for k, v in R.MODELS.items() if "variants" not in v and v.get("repo") == model), None)


def entries_part(root):
    """A model.json that lacks a key the engine needs: one line that names the file, the key and what goes there, no traceback."""
    good = {**R.MODELS, "stand-in": QWEN_STANDIN}
    check("every model.json is taken", [refused(v) for v in good.values()] == [None] * len(good), str({t: refused(v) for t, v in good.items() if refused(v)}))
    v, w = R.MODELS["qwen4_moe"], QWEN_STANDIN
    cases = [(f"no {k}", cut(v, k), f'"{k}"', R.NEEDED[k]) for k in R.NEEDED]
    cases += [(f"variant 2 without {k}", cut(w, "variants", 1, k), f'"variants" entry 2: "{k}"', R.NEEDED[k]) for k in ("dir", "repo", "download")]
    cases += [(f"convert step 2 without {k}", cut(v, "convert", 1, k), f'"convert" step 2: "{k}"', what) for k, (_, what) in R.NEEDED_STEP.items()]
    cases += [("a convert step without done and check", cut(v, "convert", 0, "done"), '"convert" step 1', '"done"'), ("dir a number", {**v, "dir": 3}, '"dir"', "wrong kind"),
              ("dir empty", {**v, "dir": ""}, '"dir"', "missing"), ("variants empty", {**w, "variants": []}, '"variants"', "not a list"),
              ("variants an object", {**w, "variants": {}}, '"variants"', "not a list"), ("a list", [], '"architecture"', "missing")]
    cases += [(f"efforts {x}", {**v, "efforts": x}, '"efforts"') for x in (["high", "low"], ["low", "huge"], "low")]
    bad = {n: got for n, x, *want in cases for got in [refused(x)] if not got or "\n" in got or not all(s in got for s in ("stbl/models/x/model.json", *want))}
    check(f"{len(cases)} broken ones, each named in one line", not bad, str(bad)[:300] or refused(cases[1][1]))
    tree = os.path.join(root, "tree")  # as a user meets it: stblarge list on a tree with one broken model.json
    for f in [f for f in os.listdir(HERE) if f.endswith(".py")] + [os.path.join("models", t, "model.json") for t in R.MODELS]:
        os.makedirs(os.path.dirname(os.path.join(tree, f)), exist_ok=True)
        shutil.copy(os.path.join(HERE, f), os.path.join(tree, f))
    path = os.path.join(tree, "models", "qwen4_moe", "model.json")
    for name, text, want in (("without repo", json.dumps(cut(v, "repo")), '"repo" is missing'), ("cut short", json.dumps(v)[:-9], "is not valid JSON")):
        with open(path, "w") as f:
            f.write(text)
        r = subprocess.run([sys.executable, "-B", os.path.join(tree, "cli.py"), "list"], capture_output=True, text=True)
        check(f"stblarge list, a model.json {name}: one line", r.returncode == 1 and r.stderr.count("\n") == 1 and path in r.stderr and want in r.stderr, (r.stdout + r.stderr)[-300:])


def variants_part(root):
    hub = types.ModuleType("huggingface_hub")  # resolve's download, without the network: nothing in the cache, every repo fetched
    hub.errors = types.ModuleType("huggingface_hub.errors")  # the classes resolve names
    for name in ("HFValidationError", "GatedRepoError", "RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError"):
        setattr(hub.errors, name, type(name, (Exception,), {}))
    hub.errors.LocalEntryNotFoundError = type("LocalEntryNotFoundError", (hub.errors.EntryNotFoundError,), {})
    fetched = {}
    hub.snapshot_download = lambda model, revision=None: fetched.setdefault(model, os.path.join(root, "hf-" + model.replace("/", "--")))
    cfg = ckpt_dir(root, "hf-config", {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fp8"}})  # another repo's config.json: a model this engine runs
    hub.hf_hub_download = lambda model, name, revision=None: os.path.join(cfg, name)
    e = hub.errors = types.ModuleType("huggingface_hub.errors")  # the classes resolve tells apart, as huggingface_hub has them
    e.HfHubHTTPError = type("HfHubHTTPError", (OSError,), {})
    e.RepositoryNotFoundError = type("RepositoryNotFoundError", (e.HfHubHTTPError,), {})
    e.GatedRepoError = type("GatedRepoError", (e.RepositoryNotFoundError,), {})
    e.RevisionNotFoundError = type("RevisionNotFoundError", (e.HfHubHTTPError,), {})
    e.EntryNotFoundError = type("EntryNotFoundError", (Exception,), {})
    e.LocalEntryNotFoundError = type("LocalEntryNotFoundError", (FileNotFoundError, e.EntryNotFoundError), {})
    e.HFValidationError = type("HFValidationError", (ValueError,), {})
    sys.modules["huggingface_hub"], sys.modules["huggingface_hub.errors"] = hub, hub.errors
    cli.free_gb = lambda path: 1e9  # the sizes here are the real models': the free space is not what is tested
    others = [t for t in R.MODELS if "variants" not in R.MODELS[t]]
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    check("five model.json without variants", sorted(others) == ["glm5_next", "hy_v4_flash", "inkling2", "mistral_large5", "qwen4_moe"], str(sorted(R.MODELS)))
    for t in others:
        v = R.MODELS[t]
        d = ckpt_dir(root, t, {"model_type": t, "architectures": [v["architecture"]], "quantization_config": {"quant_method": "fp8"}})
        check(f"{t}: entry(t, ckpt) is its model.json", R.entry(t, d) is v)
        check(f"{t}: by_repo", R.by_repo(v["repo"]) == (t, v))
        check(f"{t}: convert's lookup as before", R.by_repo(v["repo"])[0] == old_convert_type(v["repo"]))
        _, _, err = quiet(cli.resolve, v["repo"])
        check(f"{t}: resolve's download size as before", f"({old_size(v['repo'])} the first time" in err, err.strip()[:120])
        steps = v.get("convert") or []
        check(f"{t}: warn_copies' steps", (R.entry(R.model_type(d), d).get("convert") or []) == steps)
    for m in ("nobody/none", None):
        check(f"by_repo({m!r}) none, as before", R.by_repo(m) == (None, None) and old_convert_type(m) is None)
    _, _, err = quiet(cli.resolve, "nobody/none")
    check("resolve of an unknown repo: the old size text", "(all of its weights the first time" in err, err.strip()[:120])

    real = R.MODELS.get("qwen4_exp")
    for label, mj in ([("qwen4_exp/model.json", real)] if real else []) + [("stand-in", QWEN_STANDIN)]:
        R.MODELS["qwen4_exp"] = mj
        nv = next(x for x in mj["variants"] if x.get("quant_method") == "modelopt")
        bv = next(x for x in mj["variants"] if x.get("quant_method") is None)
        dq = ckpt_dir(root, f"{label}-nvfp4", {"model_type": "qwen4_exp", "quantization_config": {"quant_method": "modelopt"}})
        db = ckpt_dir(root, f"{label}-bf16", {"model_type": "qwen4_exp"})
        dx = ckpt_dir(root, f"{label}-other", {"model_type": "qwen4_exp", "quantization_config": {"quant_method": "gptq"}})
        eq, eb = R.entry("qwen4_exp", dq), R.entry("qwen4_exp", db)
        check(f"{label}: the NVFP4 checkpoint's variant", eq["repo"] == nv["repo"] and eq["architecture"] == mj["architecture"] and "variants" not in eq)
        check(f"{label}: the BF16 checkpoint's variant", eb["repo"] == bv["repo"] and eb.get("convert") == bv.get("convert"))
        r, _, _ = quiet(R.entry, "qwen4_exp", dx)
        check(f"{label}: another quant_method is refused", isinstance(r, tuple) and r[0] == "exit", str(r)[:120])
        check(f"{label}: by_repo of both", R.by_repo(nv["repo"])[1]["dir"] == nv["dir"] and R.by_repo(bv["repo"])[1]["dir"] == bv["dir"])
        _, _, err = quiet(cli.resolve, nv["repo"])
        check(f"{label}: resolve names the variant's download size", f"({nv['download']} the first time" in err, err.strip()[:120])
        for x in [x for x in mj["variants"] if x.get("quant_method") == "modelopt"][1:]:  # another checkpoint of the same format
            cfg = {"model_type": "qwen4_exp", "quantization_config": {"quant_method": "modelopt"}}
            own = ckpt_dir(root, os.path.join(label + "-own", os.path.basename(os.path.expanduser(x["dir"]))), cfg)
            snap = ckpt_dir(root, os.path.join(label + "-snap", x["revision"]), cfg)
            got = (R.entry("qwen4_exp", own)["repo"], R.entry("qwen4_exp", snap)["repo"], R.entry("qwen4_exp", dq)["repo"])
            check(f"{label}: {x['repo']} by its directory and by its snapshot; another directory: the first", got == (x["repo"], x["repo"], nv["repo"]), str(got))
            e = R.by_repo(x["repo"])[1]
            check(f"{label}: by_repo of {x['repo']}", (e["dir"], e["revision"], e["convert"]) == (x["dir"], x["revision"], []), str(e)[:160])
            _, _, err = quiet(cli.resolve, x["repo"])
            check(f"{label}: resolve names {x['repo']}'s download size", f"({x['download']} the first time" in err, err.strip()[:120])
        if mj is QWEN_STANDIN:
            _, _, err = quiet(cli.warn_copies, dq, None, None)
            check("stand-in: no copies to make for the NVFP4 checkpoint", err == "", err[:120])
            saved = cli.resolve
            cli.resolve = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no download for a repo with nothing to make"))
            r, out, _ = quiet(cli.convert_model, [nv["repo"]])
            cli.resolve = saved
            check("stand-in: stblarge convert of the NVFP4 repo needs no copies (no download)", "needs no copies" in out, out.strip()[:160])
            cli.resolve = lambda *a, **k: (db, None)
            r, out, _ = quiet(cli.convert_model, [bv["repo"]])
            cli.resolve = saved
            check("stand-in: stblarge convert of the BF16 repo takes its steps", "stand-in" in out and "all copies made" in out, out.strip()[:200])
    if real:
        R.MODELS["qwen4_exp"] = real
    else:
        del R.MODELS["qwen4_exp"]


with tempfile.TemporaryDirectory() as tmp:
    variants_part(tmp)
    entries_part(tmp)

if "--cpu" in sys.argv[1:]:
    print("errors:", bad)
    raise SystemExit(1 if bad else 0)

# ---------------------------------------------------------------- GPU parts
import ctypes  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
P, I, S = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
lib.stbl_sigmoid.argtypes = [P, I, P]
lib.stbl_sigmoid_to.argtypes = [P, P, I, P]
lib.stbl_router_softmax_set.argtypes = [P, I, I]
lib.stbl_hb_open.argtypes = [P, I, I]
lib.stbl_hb_close.argtypes = [P]
lib.stbl_rs_take.argtypes = [P, P, I, P]
lib.stbl_hb_owns.argtypes = [P]
lib.stbl_gemv_bf16_n.argtypes = [P, P, P, S, I, I, I, I, I, P]
lib.stbl_quant_fp8_tiles.argtypes = [P, P, P, I, I, P]
lib.stbl_fp8_mismatch.argtypes = [P, P, P, I, I, P]
lib.stbl_fp8_mismatch.restype = ctypes.c_uint
lib.stbl_head_bound.argtypes = [P, P, P, P, I, I, P]
lib.stbl_gemv_fp8w_n.argtypes = [P, P, P, P, S, I, I, I, I, I, P]
lib.stbl_head_screen_scratch.argtypes = [I, I]
lib.stbl_head_screen_scratch.restype = S
lib.stbl_head_screen.argtypes = [P, P, P, P, P, I, I, I, I, P, P]
dev = "cuda"
p = lambda t: P(t.data_ptr())  # noqa: E731
torch.manual_seed(0)
E = 512


def epl(l):
    return l + 1


RS_TORCH = epl(0)  # kernels.h STBL_RS_*
RS_TRITON = epl(2) | (2 << 4) | (3 << 6) | 256
RS_CUDA = epl(3) | (1 << 6)


def report(name, a, b, counted=True):
    global bad
    torch.cuda.synchronize()
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    ai, bi = a.contiguous().view(torch.int32).long(), b.contiguous().view(torch.int32).long()
    d = int((ai != bi).sum())
    if counted:
        bad += d
    extra = f", max {(ai - bi).abs().max().item()} fp32 ulp" if d else ""
    print(f"{'ok  ' if not d else ('FAIL' if counted else 'info')} {name}: {d} of {a.numel()} differ{'' if counted else ' (reported, not counted)'}{extra}", flush=True)


def bf(x):
    return x.bfloat16().float()


# ---- 2. router softmax
def logits_rows():
    x = torch.randn(64, E, device=dev) * 3
    x[1] = 0.25  # all equal
    x[2] = torch.randn(E, device=dev) * 40  # far apart
    x[3, :] = -5
    x[3, 7] = 30  # one far above the rest
    x[4] = (torch.arange(E, device=dev) % 5).float()  # many equal values
    x[5] = torch.randn(E, device=dev) * 1e-3  # close together (most round to a handful of BF16 values)
    return x


x = logits_rows()
rows = x.shape[0]
sig0 = x.clone()
lib.stbl_sigmoid(p(sig0), rows * E, None)  # before anything is set: the sigmoid
torch.cuda.synchronize()


def run_rs(variant, src):
    lib.stbl_router_softmax_set(None, E, variant)  # the default stream's calls
    a, h = src.clone(), torch.full_like(src, float("nan"))
    lib.stbl_sigmoid(p(a), a.numel(), None)
    lib.stbl_sigmoid_to(p(h), p(src), src.numel(), None)
    torch.cuda.synchronize()
    return a, h


a, h = run_rs(RS_TORCH, x)
ref = torch.softmax(x.bfloat16(), dim=-1, dtype=torch.float)
report("router softmax STBL_RS_TORCH (stbl_sigmoid in place) vs torch.softmax(bf16, dtype=float)", a, ref)
report("router softmax STBL_RS_TORCH (stbl_sigmoid_to) vs in place", h, a)
f64 = torch.softmax(bf(x).double(), dim=-1)
for name, var in (("STBL_RS_VLLM_TRITON", RS_TRITON), ("STBL_RS_VLLM_CUDA", RS_CUDA)):
    a, h = run_rs(var, x)
    report(f"router softmax {name}: stbl_sigmoid_to vs in place", h, a)
    rel = ((a.double() - f64).abs() / f64.clamp_min(1e-300)).max().item()
    print(f"info router softmax {name} vs float64: max rel {rel:.3g}; vs STBL_RS_TORCH {int((a != ref).sum())} of {a.numel()} differ", flush=True)
    if name == "STBL_RS_VLLM_TRITON":
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _softmax_rows(logits, out, EXPERTS: tl.constexpr):  # the softmax lines of vLLM's _sorted_softmax_topk_kernel
                row = tl.program_id(0).to(tl.int64)
                expert = tl.arange(0, EXPERTS)
                values = tl.load(logits + row * EXPERTS + expert).to(tl.float32)
                exps = tl.exp(values - tl.max(values, 0))
                tl.store(out + row * EXPERTS + expert, exps / tl.sum(exps, 0))

            tout = torch.empty_like(x)
            _softmax_rows[(rows,)](x.bfloat16().contiguous(), tout, E, num_warps=4)
            report(f"router softmax {name} vs a Triton kernel of vLLM's softmax lines (triton {triton.__version__})", a, tout, counted=False)
        except ImportError as e:
            print(f"info router softmax {name}: no triton here ({e}); not compared with a Triton kernel", flush=True)
probe = os.environ.get("QWEN_RS_PROBE")
if probe:
    z = np.load(probe)
    lg = torch.from_numpy(z["logits_bf16"].astype(np.int16)).view(torch.bfloat16).to(dev).float()
    want = torch.from_numpy(z["probs"].astype(np.float32)).to(dev)
    kind = str(z["variant"])
    a, _ = run_rs(RS_TRITON if kind == "triton" else RS_CUDA, lg)
    report(f"router softmax vLLM {kind} form vs the probe's vectors ({probe}, {lg.shape[0]} rows)", a, want)
else:
    print("info router softmax vLLM forms: no QWEN_RS_PROBE; not compared with vLLM's own outputs", flush=True)
other = torch.cuda.Stream()  # another model's stream: its routers keep the sigmoid while the default stream's take the softmax
lib.stbl_router_softmax_set(None, E, RS_TRITON)
a = x.clone()
lib.stbl_sigmoid(p(a), rows * E, P(other.cuda_stream))
torch.cuda.synchronize()
report("router softmax set on one stream: stbl_sigmoid on another stream as before", a, sig0)
lib.stbl_router_softmax_set(P(other.cuda_stream), E, RS_TORCH)
lib.stbl_router_softmax_set(P(other.cuda_stream), E, 0)  # the other stream's entry off: the default stream's stays
b = x.clone()
check("router softmax: another stream's entry off leaves this stream's", lib.stbl_rs_take(p(b), p(b), b.numel(), None) == 1)
torch.cuda.synchronize()
lib.stbl_router_softmax_set(None, E, 0)
a = x.clone()
lib.stbl_sigmoid(p(a), rows * E, None)
report("router softmax set back to 0: stbl_sigmoid as before", a, sig0)

# ---- 3. BF16 output head
CAP = 4096
scr = torch.empty(lib.stbl_head_screen_scratch(8, CAP), device=dev, dtype=torch.uint8)
out = torch.zeros(8, 4, device=dev, dtype=torch.int32)


def head_copies(w):
    rows, k = w.shape
    q = torch.empty(rows, k, device=dev, dtype=torch.uint8)
    s = torch.empty(rows // 32, k // 32, device=dev, dtype=torch.uint8)
    lib.stbl_quant_fp8_tiles(p(q), p(s), p(w), rows, k, None)
    cb = torch.empty(rows, device=dev)
    lib.stbl_head_bound(p(cb), p(w), p(q), p(s), rows, k, None)
    torch.cuda.synchronize()
    return q, s, cb


def gemv(w, xx, round_out=0):
    rows, k = w.shape
    y = torch.empty(xx.shape[0], rows, device=dev)
    lib.stbl_gemv_bf16_n(p(y), p(w), p(xx), xx.stride(0), rows, k, round_out, 0, xx.shape[0], None)
    torch.cuda.synchronize()
    return y


def screen(w, q, s, cb, xx):
    rows, k = w.shape
    n = xx.shape[0]
    zz = torch.empty(n, rows, device=dev)
    lib.stbl_gemv_fp8w_n(p(zz), p(q), p(s), p(xx), xx.stride(0), rows, k, 0, 0, n, None)
    lib.stbl_head_screen(p(out), p(zz), p(cb), p(w), p(xx), rows, k, n, CAP, p(scr), None)
    torch.cuda.synchronize()
    return out[:n].clone().cpu()


def head_case(name, w, xs, need_ties=False):
    rows, k = w.shape
    w2 = w.clone()  # the same matrix at another address: the hooks leave it alone (the reference)
    q, s, cb = head_copies(w)
    lib.stbl_hb_open(p(w), rows, k)
    check(f"{name}: stbl_hb_owns(head) and not another pointer", lib.stbl_hb_owns(p(w)) == 1 and lib.stbl_hb_owns(p(w2)) == 0)
    tie_pos = fallback = scr_bad = top_bad = 0
    for xx in xs:
        n = xx.shape[0]
        u = gemv(w2, xx)  # fp32 values, unhooked
        r = bf(u)
        top = r.argmax(1)  # the first of equal maxima
        y = gemv(w, xx)
        report(f"{name} n {n}: the full head's logits vs bf16 of the same GEMV's values", y, r)
        top_bad += int((y.argmax(1) != top).sum())
        tie_pos += int((u.argmax(1) != top).sum())
        o = screen(w, q, s, cb, xx)
        for j in range(n):
            c = int(o[j, 1])
            if c < 1 or c > CAP:
                fallback += 1
                continue
            v = torch.tensor([int(o[j, 2])], dtype=torch.int32).view(torch.float32).item()
            scr_bad += int(int(o[j, 0]) != int(top[j]) or v != r[j, top[j]].item())
    check(f"{name}: the full head's first maximum = the lowest row of the greatest rounded value", top_bad == 0, f"{top_bad} differ")
    check(f"{name}: the screen's row and value = the full head's", scr_bad == 0, f"{scr_bad} differ, {fallback} past the cap")
    if need_ties:
        check(f"{name}: positions where the fp32 argmax is another row than the BF16 one (the ties exercised)", tie_pos > 0, str(tie_pos))
        lib.stbl_hb_close(p(w))
        old = [screen(w, q, s, cb, xx) for xx in xs]
        lib.stbl_hb_open(p(w), rows, k)
        new = [screen(w, q, s, cb, xx) for xx in xs]
        lo = sum(int((a[:, 1] < b[:, 1]).sum()) for a, b in zip(old, new))
        print(f"info {name}: positions where the screen without the BF16 head had fewer candidates: {lo}", flush=True)
    lib.stbl_hb_open(p(w2), rows, k)  # a second model's head open beside this one, then closed: this one stays open
    lib.stbl_hb_close(p(w2))
    check(f"{name}: another head opened and closed beside it, this head still owned", lib.stbl_hb_owns(p(w)) == 1 and lib.stbl_hb_owns(p(w2)) == 0)
    lib.stbl_hb_close(p(w))
    xx = xs[-1]
    report(f"{name}: after stbl_hb_close the head's GEMV as before", gemv(w, xx), gemv(w2, xx))
    check(f"{name}: after stbl_hb_close not owned", lib.stbl_hb_owns(p(w)) == 0)


# planted ties: entries on a grid the FP8 copy holds exactly (the screen's bound is only the dot products' rounding), positions
# whose inputs share one sign pattern; row B is aligned with it (the top value), rows below it copies of B with one entry a grid
# step smaller at a coordinate where |x| is small (their fp32 values below B's by ~1e-3, a BF16 spacing there 0.125).
rows, k = 8192, 512
grid = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], device=dev) / 32
w = grid[torch.randint(0, 7, (rows, k), device=dev)]
sgn = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
B = 6000
w[B] = sgn * (2.0 / 32)
coords = torch.arange(8, device=dev) * 37 + 5
planted = [100, 900, 1700, 2500, 3300, 4100, 4900, 5700]
for i, r_ in enumerate(planted):
    w[r_] = w[B]
    w[r_, coords[i]] = sgn[coords[i]] * (1.0 / 32)
w = w.bfloat16()
qq, ss, _ = head_copies(w)
check("planted head: the FP8 copy is exact", lib.stbl_fp8_mismatch(p(qq), p(ss), p(w), rows, k, None) == 0)
xs = []
for n in (1, 2, 5, 8, 8, 8):
    xx = sgn[None] * torch.randn(n, k, device=dev).abs().clamp_min(0.2)
    xx[:, coords] = sgn[coords][None] * 0.03 * (1 + 0.1 * torch.arange(n, device=dev)[:, None])
    xs.append(bf(xx).contiguous())
head_case("planted head", w, xs, need_ties=True)
# a random head of the real width
rows, k = 32768, 2560
w = (torch.randn(rows, k, device=dev) * 0.02).bfloat16()
xs = [bf(torch.randn(n, k, device=dev)).contiguous() for n in (1, 3, 8, 8)]
head_case("random head 32768 x 2560", w, xs)

print("errors:", bad)
if bad == 0:
    print("bitwise identical: every counted check")
raise SystemExit(1 if bad else 0)
