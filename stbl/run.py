"""Greedy generation with the STBLarge engine (libstbl.so), saved for comparison with ref/run_ref.py (scripts/compare.py):
OUT.npz holds prompt_ids, ids, logits [token][vocab], text and passes (JSON).

usage: run.py OUT.npz --prompt TEXT [--system TEXT] [--tokens N] [--ctx N] [--experts N] [--spec] [--reserve GIB]
                  [--model DIR] [--kv-policy resident|tiered|auto]
The engine, the official tokenizer and the model's chat format (model_registry.py: stbl/models/<model_type>/) read the
checkpoint directory (--model, else STBL_OFFICIAL, else the default model's, ~/models/DeepSeek-V4.1-Flash-1214). The
prompt is fed layer by layer (stbl_prefill; from 64 tokens, STBL_PF_MIN) or, with STBL_PREFILL_LAYERWISE=0, 8 positions per forward. --spec decodes with the draft head (DeepSeek-V4.1: DSpark, the checkpoint's
mtp.* layers; STBL_DRAFT=0: without it all the same): each pass verifies the token and its 5 drafts in one
forward and keeps the agreeing prefix; the greedy output is the same as without it. --conf T verifies drafts
while their confidence logit is >= T; --conf auto (dynamic verification) picks each pass's draft count that minimises the expected
time per token: drafts are accepted with p = sigmoid(1.15 conf - 0.1) (fitted on 96 prompts of 21 kinds,
measured 2026-11-06, the same across kinds), and the verify time is fitted per run as
a + s * positions (exponentially forgotten, with a fixed prior: DeepSeek-V4.1-Flash's measured seconds, or the shape the
model's recipe gives at load from its bytes and the read rate, STBL_VPRIOR_AS), so its expert reads are counted in; on a model
whose model.json sets "verify_table" (DeepSeek-V4.1) s is not below the slope of the table the engine measured at the model's
first run on this machine (verify_floor). The engine applies that
rule draft by draft (stbl_draft_auto; STBL_DRAFT_LAZY=0: here, after a full draft) and skips the drafts it will not verify.
With fewer than 8 positions of --ctx left (the widest forward), a pass verifies its token alone, without drafts.
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_registry  # noqa: E402
import backends  # noqa: E402
import switches  # noqa: E402

CKPT = model_registry.default_dir()
# Memory left to other programs (--reserve GIB, default 0): the expert cache takes all the memory it can, less the engine's
# own headroom (STBL_CACHE_HEADROOM_GIB, by default 4 GiB plus 4 KiB per position of ctx: the defaults in
# core/engine_types.h) and less --reserve (or STBL_GLOBAL_RESERVE_GIB) GiB more. Same output either way. serve.py's default leaves 15 GiB free in all.
BASE_HEADROOM_GIB, HOST_PER_POS = 4.0, 4096  # core/engine_types.h
MAX_POS = 8  # = kMaxPos (core/engine_types.h): the positions of the widest forward, a round's token, drafts and leaf


def use_model(path):
    """Points CKPT at the official checkpoint directory; exits with a hint when it is not there, or lacks a file besides the
    weights that its model reads (model_registry.missing_files)."""
    global CKPT
    CKPT = os.path.expanduser(path)
    name = os.path.basename(os.path.abspath(CKPT))  # a model's own directory name names its repo
    each = [x for v in model_registry.MODELS.values() for x in v.get("variants", [v])]  # a model.json's checkpoints
    repos = [x["repo"] for x in each if os.path.basename(os.path.expanduser(x["dir"])) == name] or [x["repo"] for x in each]
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    if not os.path.isfile(os.path.join(CKPT, "config.json")) and not model_registry.ckpt_native.is_native(CKPT):
        sys.exit(f"stblarge: no model in {CKPT} (config.json missing): give the directory that holds it, or its Hugging Face repo "
                 f"id ({' or '.join(repos)}), which is downloaded if needed (README, \"Use it\")")
    miss = model_registry.missing_files(CKPT)
    if miss:  # the repo of the model its config.json names (of several checkpoints of that model, the one it is)
        t = model_registry.model_type(CKPT)
        try:
            repos = [model_registry.entry(t, CKPT)["repo"]]
        except SystemExit:
            repos = [x["repo"] for x in model_registry.MODELS[t].get("variants", [])]
        sys.exit(f"stblarge: {CKPT} lacks {', '.join(miss)}, which its model's chat format reads: copy "
                 f"{'it' if len(miss) == 1 else 'them'} from where the checkpoint came from (from Hugging Face: hf download "
                 f"{' or '.join(repos)} {' '.join(miss)} --local-dir {CKPT})")
    return CKPT


def check_lib(lib, backend=None):
    """Before a model is fetched, converted or loaded: the engine library is there and loads; else why, and what to do
    (SystemExit), in its backend's words (stbl/backends.py)."""
    return backends.check(lib, backend)


def raise_memlock():
    """The locked-memory soft limit (RLIMIT_MEMLOCK, ulimit -l) raised to its hard limit, for io_uring's registered read
    buffers: before the engine library opens and before any thread starts. Above the hard limit only an administrator can go;
    a limit that cannot be raised is not an error. (soft before, soft now, hard), or None where there are no such limits."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft != hard:
            resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
        return soft, resource.getrlimit(resource.RLIMIT_MEMLOCK)[0], hard
    except (ImportError, AttributeError, ValueError, OSError):
        return None


# Where the engine's process cannot be kept out of swap, what it does once it has said why: "run" (as it is) or "stop" (exit
# status 2). service: a service unit that lets it swap; container: a container that lets it swap; none: no cgroup v2, or no
# systemd user scope to be had (systemd-run --user --scope does not run, or does not apply MemorySwapMax).
NOSWAP_UNMET = {"service": "run", "container": "run", "none": "run"}
# The engine's /proc/self/oom_score_adj: the highest the kernel takes (OOM_SCORE_ADJ_MAX), which any process may set for itself.
# The kernel ranks processes for an out-of-memory kill by their host memory; the expert cache is GPU memory it does not count, so
# without this the engine would rank below the other programs and they would be killed first.
OOM_ADJ = 1000
_swap_max = False  # noswap's answer, once a process


def noswap():
    """The engine's process kept out of swap, so that neither the reclaim a large allocation wakes nor another program's memory
    swaps out its own host memory (STBL_NOSWAP=0: left as it is). Before the engine library opens and before any thread. Where
    this process's cgroup (v2) lets it swap and it runs in a login session, it runs itself again, the same process ID, in a
    systemd user scope with MemorySwapMax=0 (systemd-run --user --scope); in a service unit or a container it says what to set
    there; with no cgroup v2, or where the scope cannot be had, it says why; then runs or stops as NOSWAP_UNMET says. In each of
    these it also raises its oom_score_adj to OOM_ADJ (kept across the re-run and by its child processes): if the machine runs out
    of memory, the engine is the first process killed. Nothing off Linux. Returns this process's memory.swap.max ("0": kept out
    of swap), or None."""
    global _swap_max
    if _swap_max is not False:
        return _swap_max
    _swap_max = None
    if sys.platform != "linux" or os.environ.get("STBL_NOSWAP") == "0":
        return None
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write(str(OOM_ADJ))
        oom = f"; first to be killed if the machine runs out of memory (oom_score_adj {OOM_ADJ})"
    except OSError as e:
        oom = f"; oom_score_adj not raised ({e.strerror})"

    def unmet(case, why, fix=""):
        stop = NOSWAP_UNMET[case] == "stop"
        print(f"stbl: swap: {why}: the kernel may swap out the engine's host memory" + (f"; {fix}" if fix else "") + oom
              + ("; stopped" if stop else ""), file=sys.stderr, flush=True)
        if stop:
            sys.exit(2)
        return _swap_max

    try:
        with open("/proc/self/cgroup") as f:
            cg = next((ln.strip()[3:] for ln in f if ln.startswith("0::")), None)
    except OSError:
        cg = None
    if cg is None:
        return unmet("none", "no cgroup v2 here")
    parts = [p for p in cg.split("/") if p]
    for i in range(len(parts), -1, -1):  # this cgroup's limit, else an enclosing one's 0
        try:
            with open(os.path.join("/sys/fs/cgroup", *parts[:i], "memory.swap.max")) as f:
                v = f.read().strip()
        except OSError:
            continue
        if _swap_max is None:
            _swap_max = v
        if v == "0":
            _swap_max = v
            break
    unit = parts[-1] if parts else "/"
    if _swap_max == "0":
        print(f"stbl: swap: the engine's host memory is kept out of swap ({unit}, memory.swap.max 0){oom}", file=sys.stderr, flush=True)
        return _swap_max
    now = f"memory.swap.max {_swap_max or 'not there'}"
    if os.environ.get("STBL_NOSWAP_SCOPED"):  # (set below: this is the process again, in its scope)
        return unmet("none", f"in {unit}, {now}: the user's systemd does not apply MemorySwapMax (its memory controller is not "
                     "delegated)")
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return unmet("container", f"this container lets it swap ({now})",
                     "give it no swap with docker run --memory M --memory-swap M, the same M (docs/docker.md)")
    if unit.endswith(".service"):
        return unmet("service", f"{unit} lets it swap ({now})", f"add MemorySwapMax=0 to {unit}")
    import shutil
    import subprocess
    cmd = [shutil.which("systemd-run") or "systemd-run", "--user", "--scope", "--quiet", "-p", "MemorySwapMax=0"]
    try:
        p = subprocess.run(cmd + ["true"], capture_output=True, text=True, timeout=20)
        why = None if p.returncode == 0 else (p.stderr.strip().splitlines() or [f"exit status {p.returncode}"])[-1]
    except (OSError, subprocess.TimeoutExpired) as e:
        why = str(e)
    if why:
        return unmet("none", f"systemd-run --user --scope -p MemorySwapMax=0 does not run here ({why})")
    os.environ["STBL_NOSWAP_SCOPED"] = "1"
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(cmd[0], cmd + ["--", sys.executable, *sys.orig_argv[1:]])


class Tok:
    """The checkpoint's tokenizer (tokenizer.json, through the tokenizers package as transformers' fast tokenizer runs it:
    no clean-up of spaces, special tokens kept when decoding), with the few calls the frontends use. eos_token_id: the
    tokenizer_config's eos_token (else generation_config's first), which closes a cut turn; eos_ids: it and every
    generation_config eos_token_id, any of which ends a generation (GLM-5.3-Flash lists three)."""

    ckpt = None  # the last one's checkpoint directory: the process's model, for VerifyCost's line
    plain = None  # encode_plain's tokenizer, made at its first call

    def __init__(self, ckpt):
        Tok.ckpt = ckpt
        # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
        if model_registry.ckpt_native.tekken_tok(self, ckpt):  # a Mistral tekken.json, no tokenizer.json
            return
        from tokenizers import Tokenizer
        path = os.path.join(ckpt, "tokenizer.json")
        compat = os.path.join(ckpt, "tokenizer-compat", "tokenizer.json")  # Qwen4: its tokenizers-format file (ids: chat.py encode_ids)
        self.t = Tokenizer.from_file(path if os.path.isfile(path) or not os.path.isfile(compat) else compat)

        def cfg(name):
            path = os.path.join(ckpt, name)
            if not os.path.isfile(path):
                return {}
            with open(path) as f:
                return json.load(f)
        gen = cfg("generation_config.json").get("eos_token_id")
        ids = gen if isinstance(gen, list) else [] if gen is None else [gen]
        eos = cfg("tokenizer_config.json").get("eos_token")
        if eos is None and not ids:
            sys.exit(f"{ckpt}: no eos_token in tokenizer_config.json nor eos_token_id in generation_config.json")
        self.eos_token_id = ids[0] if eos is None else self.t.token_to_id(eos["content"] if isinstance(eos, dict) else eos)
        self.eos_ids = frozenset([self.eos_token_id, *ids])

    def encode(self, text, add_special_tokens=True):
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids

    def encode_plain(self, text):
        """text's ids with a special token's name in it written out as text (DeepSeek's encoding.tokenize_prompt does the same)."""
        if self.plain is None:
            d = json.loads(self.t.to_str())
            d["added_tokens"] = []
            self.plain = type(self.t).from_str(json.dumps(d, ensure_ascii=False))
        return self.plain.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    def convert_tokens_to_ids(self, token):
        return self.t.token_to_id(token)


def own_headroom(ctx):
    """The engine's default headroom at ctx, in GiB, as core/engine_load.cu computes it."""
    return BASE_HEADROOM_GIB + ctx * HOST_PER_POS / 2**30


def reserve_arg(s):
    """--reserve's type: GiB, a finite number >= 0."""
    try:
        v = backends.cache_gib(s)
    except ValueError:
        v = math.nan
    if not (v >= 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError(f"{s!r} is not a number of GiB >= 0")
    return v


def apply_reserve(reserve, ctx, free=None):
    """Sets the engine's headroom for --reserve (before stbl_open): STBL_CACHE_HEADROOM_GIB = the headroom it has (that
    variable, else the default at ctx) + reserve; 0 sets nothing. reserve None (--reserve not given): STBL_GLOBAL_RESERVE_GIB;
    without it 0, or with `free` what leaves that many GiB free in all (nothing added to a headroom already in the environment).
    Returns it."""
    if reserve is None and os.environ.get("STBL_GLOBAL_RESERVE_GIB"):
        reserve = float(os.environ["STBL_GLOBAL_RESERVE_GIB"])  # (switches.apply has checked it)
    if reserve is None:
        reserve = free - own_headroom(ctx) if free is not None and "STBL_CACHE_HEADROOM_GIB" not in os.environ else 0.0
    if reserve:
        hr = os.environ.get("STBL_CACHE_HEADROOM_GIB")
        os.environ["STBL_CACHE_HEADROOM_GIB"] = repr((float(hr) if hr else own_headroom(ctx)) + reserve)
    return reserve


def c_env(name):
    """A variable as the process environment holds it now, read through the C library: a model's recipe sets its defaults
    when the engine loads, in the C environment, which os.environ (a copy taken at start) does not see. None: not set."""
    getenv = ctypes.CDLL(None).getenv
    getenv.restype, getenv.argtypes = ctypes.c_char_p, [ctypes.c_char_p]
    return getenv(name.encode())


def c_switch(name):
    v = c_env(name)
    return bool(v) and v != b"0"


def prior_given():
    """STBL_VPRIOR_AS = "a,s" (seconds): the verify cost's prior, set by the user or by the model's recipe at load (Qwen3.8's:
    its bytes per forward and per further position over the read rate measured at load). None: not set (or not two numbers,
    s >= 0): VerifyCost's own (DeepSeek-V4.1-Flash's measured 0.10 + 0.025 positions)."""
    v = c_env("STBL_VPRIOR_AS")
    try:
        a, s = (float(x) for x in v.decode().split(","))
    except (AttributeError, ValueError):
        return None
    return (a, s) if math.isfinite(a) and math.isfinite(s) and s >= 0 else None


OWN_PRICES = "the drafts are priced by the run's own passes alone"


def table_model(ckpt):
    """Whether ckpt's model has a verify table (its model.json's "verify_table")."""
    return model_registry.MODELS[model_registry.model_type(ckpt)].get("verify_table") is True


def slope_floor():
    """The least s of VerifyCost's fit: the slope, in seconds, of the verify table in effect, which the engine puts in
    STBL_VERIFY_SLOPE when stbl_open finds a kept one or stbl_verify_table measures it (core/verify_table.cu). None in effect, or
    STBL_CALIB=0: 0."""
    if os.environ.get("STBL_CALIB") == "0":
        return 0.0
    try:
        s = float((c_env("STBL_VERIFY_SLOPE") or b"0").decode())
    except ValueError:
        return 0.0
    return s if s > 0 and math.isfinite(s) else 0.0


class VerifyCost:
    """Verify seconds ~ a + s * positions: weighted least squares over the run's passes (weights decay by
    `keep` per pass) plus a fixed prior of `prior` passes at 2 and at 4 positions.
    shape (default: STBL_VPRIOR_AS set, prior_given; the model's recipe gives it from its bytes): the prior's (a, s) is that, and
    it is held as the cost's shape only. The level always comes from the passes (their weighted mean n, t), the slope is
    s = (Sxy + P s0) / (Sxx + P), with Sxx, Sxy the passes' spread about that mean and P = 2 prior (= 4: what the two prior
    passes at 2 and 4 put into Sxx about their mean). Passes all at one width cannot tell the slope from the level, and then the
    slope stays the prior's (the level fits them); passes over several widths move it as far as their spread outweighs P.
    No pass yet: the prior's (a, s).
    carry (default: STBL_VCOST_CARRY set and not 0): a new instance in the same process starts where the last one with the
    same prior left off (the passes it learned, e.g. the earlier turns of a conversation) instead of from the prior.
    scale (default: STBL_VPRIOR_SCALE set and not 0; shape only): the prior's slope in the formula above is s0 r, r = t / (a0 + s0 n)
    at the passes' mean (n, t): the prior's whole line scaled to the level the passes measure. Passes all at one width then give
    r (a0, s0), the prior's shape at their level, instead of the prior's slope with the level left to make up the rest; passes
    over several widths move the slope as before.
    hold (default: STBL_VPRIOR_HOLD set and not 0; shape only): the passes move the slope only once they span three widths;
    before that the slope is the prior's (scaled with scale), the level theirs, as when they are all at one width. Two widths
    always fit a line, the third is the first that can show it wrong: the first passes of a request also read its cold experts,
    and a wide one among them tilts a two-width line past the prior's (its level below 0, one position priced near nothing).
    floor (default: slope_floor; not with shape): the fitted slope is not below it. Passes nearly all at one width with one slow
    narrow pass among them otherwise fit a slope of 0, every draft is then verified, and passes of one width hardly correct it.
    Whatever they are, only the number of drafts verified changes; the tokens are the greedy ones."""

    _last = {}  # carry: the last instance by its prior
    _said = False  # scale's line, once a process
    _said_hold = False  # hold's line, once a process
    _said_floor = False  # the line of a model that has a verify table and runs without one, once a process

    def __init__(self, a=None, s=None, prior=2.0, keep=0.97, shape=None, carry=None, scale=None, hold=None, floor=None):
        given = prior_given() if a is None and s is None else None
        self.shape = given is not None if shape is None else shape
        a = (given[0] if given else 0.10) if a is None else a
        s = (given[1] if given else 0.025) if s is None else s
        self.floor = slope_floor() if floor is None else floor
        if not (self.floor or self.shape or VerifyCost._said_floor) and Tok.ckpt and os.environ.get("STBL_DSPARK", "") not in ("", "0"):
            VerifyCost._said_floor = True
            if table_model(Tok.ckpt):
                print(f"stbl: no verify table in effect: {OWN_PRICES}", file=sys.stderr, flush=True)
        self.keep, self.sums = keep, [0.0] * 5
        self.prior = [0.0] * 5
        for n in (2, 4):
            self._add(self.prior, n, a + s * n, prior)
        self.a0, self.s0, self.p = a, s, 2 * prior
        self.scale = self.shape and (c_switch("STBL_VPRIOR_SCALE") if scale is None else scale)
        if self.scale and not VerifyCost._said:
            VerifyCost._said = True
            print(f"stbl: STBL_VPRIOR_SCALE: the verify cost's prior {a * 1e3:.3f} + {s * 1e3:.3f} ms x positions scaled to the level "
                  "the passes measure until they span several widths", file=sys.stderr, flush=True)
        self.hold = self.shape and (c_switch("STBL_VPRIOR_HOLD") if hold is None else hold)
        if self.hold and not VerifyCost._said_hold:
            VerifyCost._said_hold = True
            print("stbl: STBL_VPRIOR_HOLD: the verify cost's slope stays the prior's until the passes span three widths",
                  file=sys.stderr, flush=True)
        self.widths = set()
        self.key = (a, s, prior, keep, self.shape) if (c_switch("STBL_VCOST_CARRY") if carry is None else carry) else None
        last = VerifyCost._last.get(self.key) if self.key else None
        if last:
            self.sums = list(last.sums)
            self.widths = set(last.widths)

    @staticmethod
    def _add(acc, n, t, w):
        for i, v in enumerate((w, w * n, w * n * n, w * t, w * n * t)):
            acc[i] += v

    def add(self, n, t):
        self.sums = [v * self.keep for v in self.sums]
        self._add(self.sums, n, t, 1.0)
        self.widths.add(n)
        if self.key:
            VerifyCost._last[self.key] = self

    def fit(self):
        if self.shape:
            w, wn, wnn, wt, wnt = self.sums
            if w <= 0:
                return self.a0, self.s0
            nb, tb = wn / w, wt / w
            s0 = self.s0
            if self.scale and self.a0 + self.s0 * nb > 0:
                s0 *= tb / (self.a0 + self.s0 * nb)
            if self.hold and len(self.widths) < 3:
                return tb - s0 * nb, s0
            s = max((wnt - wn * tb + self.p * s0) / (max(wnn - wn * nb, 0.0) + self.p), 0.0)
            return tb - s * nb, s
        w, wn, wnn, wt, wnt = (x + y for x, y in zip(self.sums, self.prior))
        s = max((w * wnt - wn * wt) / (w * wnn - wn * wn), self.floor)
        return (wt - s * wn) / w, s


VERIFY_TEXT = ("docs/server.md", "docs/server.zh-CN.md", "stbl/run.py")  # the verify table's text (verify_ids), from the repository's top


def verify_ids(tok):
    """The text the verify table is measured on (stbl_verify_table: a new piece of it at every forward, as decoding feeds): the
    engine's own docs in English and in Chinese and this file's code, each tokenized, then 64 tokens of one, of the next, in turn.
    None of it is a speed-suite sample."""
    root, parts = os.path.dirname(HERE), []
    for rel in VERIFY_TEXT:
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            parts.append(tok.encode(f.read(), add_special_tokens=False))
    return [t for at in range(0, max(map(len, parts)), 64) for p in parts for t in p[at:at + 64]]


def verify_floor(lib, m, tok, ckpt):
    """After stbl_open, before the first request: on a model whose model.json sets "verify_table", a verify table in effect
    (slope_floor). stbl_open has put a kept one in effect; with none for this machine, checkpoint and library (or STBL_CALIB=redo) it
    is measured here. When it cannot be, or STBL_CALIB=0 measures nothing, one line says why and the cost is
    the turn's own fit with a least slope of 0. Returns whether a forward ran for it (first_run then opens the model again)."""
    if not table_model(ckpt):
        os.unsetenv("STBL_VERIFY_SLOPE")  # (in the C environment, where slope_floor looks)
        return False
    mode, ran, why = os.environ.get("STBL_CALIB"), False, "STBL_CALIB=0"
    if slope_floor() and mode != "redo":
        return False
    try:
        f = lib.stbl_verify_table
    except AttributeError:  # a library from before it
        return False
    f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    try:
        ids = [] if mode == "0" else verify_ids(tok)
    except (OSError, UnicodeDecodeError) as e:
        ids, why = [], str(e)
    if ids:
        print("stbl: measuring how long a verify forward of 1 to 8 positions takes, then loading the model once more (only the first "
              "time this version runs this model on this machine, or with STBL_CALIB=redo)", file=sys.stderr, flush=True)
        lib.stbl_cache_free_slots.argtypes = [ctypes.c_void_p]
        free = lib.stbl_cache_free_slots(m)
        r = f(m, (ctypes.c_int * len(ids))(*ids), len(ids))
        ran = r >= 0 or lib.stbl_cache_free_slots(m) != free  # (refused before its first forward: nothing read into the cache)
        if r == 1:
            return True
        why = "measured twice, more positions took no longer" if r == 0 else lib.stbl_error(m).decode()
    print(f"stbl: no verify table ({why}): {OWN_PRICES}", file=sys.stderr, flush=True)
    VerifyCost._said_floor = True
    return ran


def first_run(lib, m, tok, ckpt, load):
    """verify_floor, and where a forward ran for it the model closed and opened again, once: the expert cache, the experts' use counts
    and the draft rule's prices are then those of any start, not the measured text's. load() is the caller's stbl_open (it exits when
    that fails). Returns the model to use, m or the one opened again. The new open reads the table just kept; one that could not be
    kept is put in effect again here; after a failed measurement none is, and none is measured."""
    if not verify_floor(lib, m, tok, ckpt):
        return m
    s = slope_floor()
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    lib.stbl_close(m)
    m = load()
    if s != slope_floor():  # (not kept; with STBL_CALIB=redo the open may also have read an older table)
        os.putenv("STBL_VERIFY_SLOPE", repr(s)) if s else os.unsetenv("STBL_VERIFY_SLOPE")  # (the C environment, as the engine does)
    return m


def use_draft(ckpt):
    """Before stbl_open: whether ckpt's draft head is loaded. STBL_DRAFT says so (switches.py; unset: yes); a checkpoint without a draft head the
    engine takes (model_registry.no_draft) turns it off, with a line that says why, and decodes one token at a time."""
    if os.environ.setdefault("STBL_DSPARK", "1") in ("", "0"):
        return False
    why = model_registry.no_draft(ckpt)
    if why:
        print(f"stbl: no draft head: {why}; decoding one token at a time", file=sys.stderr, flush=True)
        os.environ["STBL_DSPARK"] = "0"
    return not why


def use_fast_prefill(ckpt):
    """Before stbl_open: STBL_PF_FAST (serve's --prefill fast sets it) on a model without a fast prefill (its model.json does not set
    "fast_prefill") is turned off, with a line: the engine then keeps no memory for it and starts no cuBLAS."""
    if os.environ.get("STBL_PF_FAST", "") in ("", "0") or model_registry.MODELS[model_registry.model_type(ckpt)].get("fast_prefill") is True:
        return
    print("stbl: this model has no fast prefill: its prompts are read as without --prefill fast (STBL_PF_FAST)", file=sys.stderr, flush=True)
    os.environ["STBL_PF_FAST"] = "0"
    os.environ.pop("STBL_PF_PARTS", None)  # its parts: refused without a fast mode


def drafts_to_verify(conf, cost, draft_s):
    """The draft count 0..len(conf) (the drafts stbl_draft gave) with the least expected seconds per generated token.
    Acceptance sigmoid(1.15 conf - 0.1): DSpark's fit, the engine's DraftCalib acc_a / acc_b."""
    a, s = cost.fit()
    best, acc, tokens = (float("inf"), 0), 1.0, 1.0
    for n in range(len(conf) + 1):
        if n:
            acc *= 1 / (1 + math.exp(-(1.15 * conf[n - 1] - 0.1)))
            tokens += acc
        per_token = (draft_s + a + s * (n + 1)) / tokens
        if per_token < best[0]:
            best = (per_token, n)
    return best[1]


def before_stop(d, n_d, stop):
    """How many of the n_d drafts d to verify: those before the first one in stop (the tokens that end a generation). That draft
    is checked against the row of the position before it, and no row past it gives a token the generation keeps, so neither it
    nor any draft after it is fed; the tokens are those of verifying all n_d."""
    return next((q for q in range(n_d) if d[q] in stop), n_d)


def main():
    noswap()  # before anything else runs
    raise_memlock()  # before the engine library opens
    switches.apply()
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("out")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--image", action="append", default=[], help="local image file path(s) for vision prefill (DeepSeek-V4.1)")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--experts", type=int, default=0,
                    help="a positive count fixes the expert cache size and overrides --reserve (default 0: automatic)")
    backends.add_kv_policy(ap)
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--conf", default="auto",
                    help="--spec: verify drafts only while the draft head's confidence logit is >= this (at least one), or auto")
    ap.add_argument("--reserve", type=reserve_arg, metavar="GIB",
                    help="GiB of memory left to other programs beyond the engine's own headroom (default STBL_GLOBAL_RESERVE_GIB, else 0: the largest expert cache)")
    ap.add_argument("--model", default=CKPT, help=f"official checkpoint directory (default: STBL_OFFICIAL or {CKPT})")
    a = ap.parse_args()
    use_model(a.model)
    auto = a.conf == "auto"
    a.conf = 0.0 if auto else float(a.conf)
    if a.spec:
        a.spec = use_draft(CKPT)
    use_fast_prefill(CKPT)

    fmt = model_registry.Format(CKPT)
    tok = Tok(CKPT)
    vl_prepped = []
    if a.image:
        import base64
        if fmt.model_type != "deepseek_v41":
            sys.exit(f"stbl: --image is only supported for deepseek_v41 checkpoints (got {fmt.model_type})")
        vision_pre = model_registry._module("deepseek_v41", "vision_pre")
        vcfg = vision_pre.VisionConfig.from_ckpt(CKPT)
        if vcfg is None:
            sys.exit(f"stbl: --image is not supported for checkpoint {CKPT} (no vision_config)")
        os.environ.setdefault("STBL_CACHE_RESERVE_GIB", "2.5")  # the vision tower loads at the first image, after the expert cache is sized
        parts = []
        for img_path in a.image:
            with open(img_path, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:application/octet-stream;base64,{b64}"}})
        parts.append({"type": "text", "text": a.prompt})
        messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": parts}]
        prompt_text, media = fmt.chat.E.encode_messages(messages, thinking_mode="chat", return_multi_modal_data=True)
        # an encoder that tokenizes its own prompts (chat.py prompt_ids: control tokens only where the template writes them)
        base_ids = fmt.chat.prompt_ids(prompt_text) if fmt.native_ids else tok.encode(prompt_text)
        images_rec = (media or {}).get("images") or []
        ids, img_iter = [], iter(images_rec)
        for t_id in base_ids:
            if t_id != vcfg.image_token_id:
                ids.append(t_id)
                continue
            prep = vision_pre.prepare_image(next(img_iter), vcfg)
            vl_prepped.append((len(ids), prep))
            ids.extend([vcfg.image_token_id] * int(prep.types.size))
    else:
        messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
        ids = fmt.encode_ids(messages, "chat", tok)

    path = backends.choose(model=CKPT)  # (STBL_BACKEND names one)
    backends.apply_kv_policy(path, a.kv_policy)
    lib = ctypes.CDLL(path)
    backends.metal_kv(path, lib)
    entry = backends.open_entry(path, None, lib, a.reserve, ctx=a.ctx, experts=a.experts)
    apply_reserve(a.reserve, a.ctx)
    open_model = getattr(lib, entry)
    open_model.restype = ctypes.c_void_p
    open_model.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    lib.stbl_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_timing.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.stbl_lookahead.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_draft_leaf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.stbl_rollback_path.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_alt.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_lazy.argtypes = [ctypes.c_void_p]
    lib.stbl_draft_auto.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                                    ctypes.c_double, ctypes.c_double]
    lib.stbl_draft_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]

    def step_n(toks):  # -> (logits [n][vocab], greedy next tokens)
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = np.empty((len(toks), vocab), np.float32)
        if lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.ctypes.data), nx) < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return buf, list(nx)

    def snapshot():
        sec = (ctypes.c_double * 16)()
        n = lib.stbl_timing(m, sec, 16)
        hits, misses = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_stats(m, ctypes.byref(hits), ctypes.byref(misses))
        return list(sec[:n]), hits.value, misses.value
    err = ctypes.create_string_buffer(512)

    def load():
        t0 = time.time()
        m = open_model(CKPT.encode(), a.ctx, a.experts, err, 512)
        if not m:
            sys.exit(f"stbl: {switches.told(err.value.decode())}")
        print(f"stbl: loaded in {time.time() - t0:.0f}s, prompt {len(ids)} tokens", flush=True)
        return m
    m = load()
    if a.spec and auto:
        m = first_run(lib, m, tok, CKPT, load)  # (a first run measures here, before any timing)
    vocab = lib.stbl_vocab(m)

    logits = np.empty(vocab, np.float32)
    t0 = time.time()
    if vl_prepped:
        lib.stbl_dsv_has_vision.argtypes, lib.stbl_dsv_has_vision.restype = [ctypes.c_void_p], ctypes.c_int
        lib.stbl_dim.argtypes, lib.stbl_dim.restype = [ctypes.c_void_p], ctypes.c_int
        lib.stbl_dsv_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.stbl_dsv_encode.restype = ctypes.c_int
        lib.stbl_dsv_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.stbl_dsv_prefill.restype = ctypes.c_int
        if not lib.stbl_dsv_has_vision(m):
            sys.exit("stbl: vision is not available in this build or checkpoint")
        dim = lib.stbl_dim(m)
        pos_list, emb_list = [], []
        for st_pos, prep in vl_prepped:
            n_span = int(prep.types.size)
            emb = np.empty((n_span, dim), dtype=np.uint16)
            if lib.stbl_dsv_encode(m, prep.patches.ctypes.data, int(prep.n_vit_h), int(prep.n_vit_w),
                                   prep.types.ctypes.data, n_span, emb.ctypes.data) < 0:
                sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
            pos_list.append(np.arange(st_pos, st_pos + n_span, dtype=np.int32))
            emb_list.append(emb)
        pos_arr = np.ascontiguousarray(np.concatenate(pos_list), dtype=np.int32)
        emb_arr = np.ascontiguousarray(np.concatenate(emb_list, axis=0), dtype=np.uint16)
        nxt = lib.stbl_dsv_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), emb_arr.ctypes.data,
                                   pos_arr.ctypes.data, int(pos_arr.size), ctypes.c_void_p(logits.ctypes.data))
        if nxt < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    elif os.environ.get("STBL_PREFILL_LAYERWISE", "1") not in ("", "0"):
        lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        nxt = lib.stbl_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), ctypes.c_void_p(logits.ctypes.data))
        if nxt < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    else:
        for p in range(0, len(ids), 8):
            buf, nx = step_n(ids[p:p + 8])
        logits[:] = buf[-1]
        nxt = nx[-1]
    print(f"stbl: prefill {len(ids) / (time.time() - t0):.2f} tok/s", flush=True)
    before = snapshot()
    out_ids, all_logits = [], []
    t0 = time.time()
    passes, t_draft, t_verify, pass_log = 0, 0.0, 0.0, []
    cost, draft_avg = VerifyCost(), 0.022
    lazy = auto and lib.stbl_draft_lazy(m)
    if a.spec and a.tokens > 0:  # the prefill chose the first token: --tokens 1 needs no round
        out_ids.append(nxt), all_logits.append(logits.copy())
    while a.spec and len(out_ids) < a.tokens:  # out_ids[-1] / logits: the newest token and what chose it
        if out_ids[-1] in tok.eos_ids:
            break
        d, conf = (ctypes.c_int * 7)(), (ctypes.c_float * 7)()  # 7: DSpark's long block (STBL_DRAFT_EXT); the json keeps 7
        nb = n_d = 0
        room = a.ctx - (len(ids) + len(out_ids) - 1)  # the positions left; the newest token is not fed yet
        t1 = time.time()
        # Near the context's end the token is verified alone. Drafting there and cutting the block to fit is not safe: a draft
        # head may write its whole block's rows into caches of ctx rows, and a leaf's column is fixed by the drafts before it.
        if room < MAX_POS:
            pass
        elif lazy:
            n_d = lib.stbl_draft_auto(m, out_ids[-1], d, conf, *cost.fit(), draft_avg)
            if n_d < 0:
                sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
            draft_avg = 0.9 * draft_avg + 0.1 * (time.time() - t1)
        elif (nb := lib.stbl_draft(m, out_ids[-1], d, conf)) < 0:  # nb: the drafter's block (DSpark: 5)
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        t2 = time.time()
        if nb and auto:
            draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            n_d = drafts_to_verify(list(conf)[:nb], cost, draft_avg)
        elif nb:
            n_d = 1
            while n_d < nb and conf[n_d] >= a.conf:
                n_d += 1
            if conf[0] < a.conf:
                n_d = 1
        ld, lt = ctypes.c_int(0), ctypes.c_int(-1)  # the leaf the round hung (core/leaf.h): verify [token, drafts, leaf]
        leaf = lazy and room >= MAX_POS and lib.stbl_draft_leaf(m, ctypes.byref(ld), ctypes.byref(lt)) == 1
        # no draft from an end token on (before_stop), nor a leaf then (its column follows the drafts it was hung with) or one that is
        # an end token (the row of its depth gives that token)
        if (n_s := before_stop(d, n_d, tok.eos_ids)) < n_d or leaf and lt.value in tok.eos_ids:
            n_d, leaf = n_s, False
        buf, g = step_n([out_ids[-1]] + list(d)[:n_d] + ([lt.value] if leaf else []))
        if auto:
            cost.add(n_d + 1 + leaf, time.time() - t2)
        t_draft, t_verify = t_draft + t2 - t1, t_verify + time.time() - t2
        k = 0
        while k < n_d and d[k] == g[k]:
            k += 1
        if os.environ.get("STBL_DRAFT_ALT", "0") not in ("", "0"):  # runner-ups and the token the first miss wanted
            alt = (ctypes.c_int * 8)()
            lib.stbl_draft_alt(m, alt)
            pass_log.append((list(conf), n_d, k, list(alt)[:nb], g[k] if k < n_d else -1))
        elif os.environ.get("STBL_DRAFT_TOPK"):  # the drafts and the verify's greedy tokens
            pass_log.append((list(conf), n_d, k, list(d), list(g)))
        else:
            pass_log.append((list(conf), n_d, k))
        kept = leaf and k == ld.value - 1 and g[k] == lt.value  # the leaf kept: its depth's tokens, then its own next one
        rows = list(range(ld.value)) + [n_d + 1] if kept else list(range(k + 1))
        # up to an end token or --tokens; a leaf whose own next token is cut off is not kept, its token is only output
        keep = min(next((i + 1 for i, q in enumerate(rows) if g[q] in tok.eos_ids), len(rows)), a.tokens - len(out_ids))
        if lib.stbl_rollback_path(m, keep, int(kept and keep == len(rows)), k, g[k] if k < n_d else -1) < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        passes += 1
        for q in rows[:keep]:
            out_ids.append(g[q]), all_logits.append(buf[q].copy())
            print(f"stbl: step {len(out_ids) - 1} token {g[q]} {tok.decode([g[q]])!r}", flush=True)
    if a.spec:
        print(f"stbl: spec {passes} passes, {(len(out_ids) - 1) / max(passes, 1):.2f} tokens per pass; per pass "
              f"draft {t_draft / max(passes, 1) * 1000:.0f} ms, verify {t_verify / max(passes, 1) * 1000:.0f} ms", flush=True)
        dh, dm = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_draft_stats(m, ctypes.byref(dh), ctypes.byref(dm))
        print(f"stbl: draft experts hit {dh.value} miss {dm.value} ({dm.value / max(passes, 1):.2f} misses/pass)", flush=True)
        if auto:
            ca, cs = cost.fit()
            print(f"stbl: conf auto: verify ~ {ca * 1000:.0f} + {cs * 1000:.1f} ms x positions at the end; drafts verified "
                  f"{sum(p[1] for p in pass_log) / max(passes, 1):.2f} per pass", flush=True)
    for step in range(0 if a.spec else a.tokens):
        out_ids.append(nxt)
        all_logits.append(logits.copy())
        print(f"stbl: step {step} token {nxt} {tok.decode([nxt])!r}", flush=True)
        if nxt in tok.eos_ids or step == a.tokens - 1:
            break
        nxt = lib.stbl_step(m, nxt, ctypes.c_void_p(logits.ctypes.data))
        if nxt < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    dt = time.time() - t0
    after = snapshot()
    steps = max(len(out_ids) - 1, 1)
    print(f"stbl: generation {steps / dt:.2f} tok/s, experts hit {after[1]} miss {after[2]}"
          f" (generation: {(after[2] - before[2]) / steps:.1f} misses/token)", flush=True)
    if os.environ.get("STBL_TIMING", "0") not in ("", "0"):
        names = ["hc/norm", "engram", "attention", "router", "expert read", "expert compute", "shared expert", "head",
                 "attention per position"]
        per = [(a_ - b_) / steps * 1000 for a_, b_ in zip(after[0], before[0])]
        print("stbl: timing ms/token " + "  ".join(f"{n} {v:.1f}" for n, v in zip(names, per))
              + f"  total {sum(per):.1f}", flush=True)
    if os.environ.get("STBL_LOOKAHEAD", "0") not in ("", "0"):
        la = (ctypes.c_uint64 * 4)()
        lib.stbl_lookahead(m, la)
        print(f"stbl: lookahead top {os.environ['STBL_LOOKAHEAD']}: uncached guesses {la[0]}, routed {la[1]}"
              f" ({la[1] / max(la[0], 1):.0%}); misses {la[2]}, guessed {la[3]} ({la[3] / max(la[2], 1):.0%})", flush=True)
    if os.environ.get("STBL_DSGUESS", "0") not in ("", "0"):
        lib.stbl_dsguess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        nl = 40  # V4.1-Flash layers
        dg = (ctypes.c_uint64 * (6 * nl))()
        lib.stbl_dsguess(m, dg)
        for a0 in range(0, nl, 10):
            t = [sum(dg[l * 6 + i] for l in range(a0, min(a0 + 10, nl))) for i in range(6)]
            print(f"stbl: dsguess top {os.environ['STBL_DSGUESS']} layers {a0}-{min(a0 + 10, nl) - 1}: draft guesses {t[0]}, routed {t[1]}"
                  f" ({t[1] / max(t[0], 1):.0%}), covering {t[1] / max(t[2], 1):.0%} of {t[2]} routed; stale guesses {t[3]},"
                  f" routed {t[4]} ({t[4] / max(t[3], 1):.0%}); either covers {t[5] / max(t[2], 1):.0%}", flush=True)
    if sys.platform == "darwin":
        policy = "during cache fill" if os.environ.get("STBL_METAL_PREFETCH_FILL") == "1" else "in decode"
    else:
        top = os.environ.get("STBL_PREFETCH", "5")
        policy = f"top {top}" if top not in ("", "0") else None
    if policy:
        pf = (ctypes.c_uint64 * 4)()
        lib.stbl_prefetch(m, pf)
        if pf[0] or policy != "in decode":  # Metal decides at open whether decode reads ahead
            print(f"stbl: prefetch {policy}: issued {pf[0]}, routed and landed {pf[1]},"
                  f" routed while reading {pf[2]}, cancelled {pf[3]}", flush=True)
    with open(a.out, "wb") as f:  # a file object: np.savez keeps the name as given
        np.savez(f, prompt_ids=np.array(ids, np.int64), ids=np.array(out_ids, np.int64), logits=np.stack(all_logits),
                 text=np.array(tok.decode(out_ids)), passes=np.array(json.dumps(pass_log)))
    print("stbl: text", repr(tok.decode(out_ids)))
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    lib.stbl_close(m)  # writes STBL_TRACE, flushes the dumps


if __name__ == "__main__":
    main()
