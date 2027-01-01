"""stblarge: one command for the server and for chatting in the terminal (installed by `pip install -e .`).

  stblarge run   [MODEL] [PROMPT ...] [-p PROMPT] [-n N] [--reserve GIB] [--ctx N] [--system TEXT] [--thinking[=LEVEL]]
                 [--hidethinking] [--verbose] [--format json] [--kv-policy resident|tiered|auto]
  stblarge serve [MODEL] [--host H] [--port P] [--reserve GIB] [--ctx N] [--kv-policy resident|tiered|auto] [other serve.py options]
  stblarge list
  stblarge doctor [MODEL] [--json]
  stblarge convert [MODEL] [--revision REV]
  stblarge ent-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge f12-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge f11-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge entx-convert [MODEL] [--src DIR] [--out DIR] [--threads N] [--min-free-gb G]

MODEL is a local checkpoint directory or a Hugging Face repo id; without it, STBL_OFFICIAL or the default model's directory
(model_registry.py: ~/models/DeepSeek-V4.1-Flash-1214). A repo id is looked for first where it already is: the model's own
directory (its model.json "dir"), then the Hugging Face cache (at the revision its model.json pins, else any whole snapshot of
it; Metal passes over a copy known to hold another revision), without the network; a copy there that lacks only files its chat
format reads besides the weights (model.json "files") gets those files alone; otherwise the model is downloaded (a rerun
resumes). `run` and `serve` then make the
copies the model's recipe lists (model.json "convert", beside the checkpoint) that are not made yet; a stopped conversion goes
on from where it stopped. Both check the free space first and say what they found. HF_HUB_OFFLINE=1: nothing is downloaded.
A model that takes images gets its image libraries (Pillow) the first time `run` or `serve` starts it, with a line saying what
was installed and how large (image_deps.py); offline or when they cannot be installed, a line says what is missing and how to
install it, and text works as before.
Metal requires both F11 stores and stops if it cannot prepare them. On CUDA, copies that are not read this time
(too little free space or a directory that cannot be written to make them, a stale copy,
another stblarge making them, STBL_CONVERT=0) leave the model running from its checkpoint's own weights, more slowly, and a
notice at each start says so, each reason with what lets it read them (slow_reasons). `run` with a prompt answers it and exits;
without one it is a chat in the terminal (chat_cli.py; /? lists its commands). `stblarge list` shows the models on this machine and whether each is ready. `stblarge doctor` checks the machine
(and MODEL's files) for what the engine needs and changes nothing (doctor.py). `convert` makes the copies ahead of time.
"""

import argparse
import contextlib
import glob
import json
import math
import os
import re
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import backends  # noqa: E402
METAL_PENDING = ".stbl_run_meta.json"  # in a store: metal/weights/convert.py has not finished or verified it
CHILDREN = []  # converters running (stopped by their PIDs when a serve that is still preparing exits)


def say(text):
    print(f"stblarge: {text}", file=sys.stderr, flush=True)


# ---- where a model's files are
def hub_cache():
    """The Hugging Face cache huggingface_hub uses: HF_HUB_CACHE, else HF_HOME/hub, else $XDG_CACHE_HOME/huggingface/hub."""
    if os.environ.get("HF_HUB_CACHE"):
        return os.path.expanduser(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or "~/.cache", "huggingface")
    return os.path.join(os.path.expanduser(home), "hub")


def repo_cache(repo):
    return os.path.join(hub_cache(), "models--" + repo.replace("/", "--"))


def snapshots(repo, revision=None):
    """The cache's snapshot directories of repo: [the one of revision] (a commit hash, or a branch / tag through refs/), or with
    no revision every snapshot, the one refs/main names first."""
    d = repo_cache(repo)

    def ref(name):
        try:
            return open(os.path.join(d, "refs", name)).read().strip()
        except OSError:
            return None
    if revision:
        rev = revision if re.fullmatch(r"[0-9a-f]{40}", revision) else ref(revision)
        s = os.path.join(d, "snapshots", rev or "-")
        return [s] if os.path.isdir(s) else []
    try:
        names = sorted(os.listdir(os.path.join(d, "snapshots")))
    except OSError:
        return []
    main = ref("main")
    return [os.path.join(d, "snapshots", n) for n in sorted(names, key=lambda n: n != main)]


def missing_files(d):
    """What a checkpoint directory lacks to be loaded ([]: nothing): config.json, a tokenizer, and the weights (every shard the
    safetensors index names, or model.safetensors). In the Hugging Face cache a file appears only once its download is whole."""
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    import ckpt_native
    if ckpt_native.is_native(d):
        return ckpt_native.missing_files(d)
    need = ["config.json", "tokenizer.json" if not os.path.isfile(os.path.join(d, "tokenizer-compat", "tokenizer.json")) else None]
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try:
            with open(idx) as f:
                need += sorted(set(json.load(f)["weight_map"].values()))
        except (OSError, ValueError, KeyError, AttributeError):
            return ["model.safetensors.index.json (unreadable)"]
    else:
        need.append("model.safetensors")
    import model_registry
    return [f for f in need if f and not os.path.isfile(os.path.join(d, f))] + model_registry.missing_files(d)


def file_bytes(path):
    """The sizes of the files under path (a download's .incomplete parts too)."""
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                n += os.stat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n


def drop_parts(blobs):
    """Remove the parts of files that this process is downloading into blobs and that no later run goes on from: huggingface_hub
    names those ETAG.RANDOM.incomplete and removes them itself when a download fails (it goes on from an ETAG.incomplete)."""
    mine = set()
    for fd in os.listdir("/dev/fd"):
        try:
            st = os.fstat(int(fd))
            mine.add((st.st_dev, st.st_ino))
        except OSError:
            pass
    for p in glob.glob(os.path.join(glob.escape(blobs), "*.*.incomplete")):
        try:
            st = os.stat(p)
            if (st.st_dev, st.st_ino) in mine:
                os.remove(p)
        except OSError:  # whole and renamed since
            pass


def free_gb(path):
    while path and not os.path.isdir(path):
        path = os.path.dirname(path)
    sv = os.statvfs(path or "/")
    return sv.f_bavail * sv.f_frsize / 1e9


def size_gb(text):
    """model.json's "download" ("about 106 GB", "about 306 GiB") in GB; None when it says no number."""
    m = re.search(r"([\d.]+)\s*(GiB|GB)", text or "")
    return None if not m else float(m[1]) * (1.073741824 if m[2] == "GiB" else 1.0)


def eta(sec):
    sec = int(sec)
    return f"{sec} s" if sec < 90 else f"{(sec + 30) // 60} min" if sec < 5400 else f"{sec // 3600} h {(sec % 3600 + 30) // 60} min"


class Ticker:
    """A status line on stderr while something long runs: line() redrawn in place once a second on a terminal; elsewhere one
    line every `plain` seconds (logs stay short). stop() clears it."""

    def __init__(self, line, plain=300.0, out=None):
        self.line, self.plain, self.out = line, plain, out or sys.stderr
        self.tty = self.out.isatty()
        self.ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        last = time.monotonic()
        while not self.ev.wait(1.0):
            try:
                text = self.line()
            except Exception:  # noqa: BLE001  (a file gone while measured: next second)
                continue
            if self.tty:
                self.out.write(f"\r\033[Kstblarge: {text}")
                self.out.flush()
            elif time.monotonic() - last >= self.plain:
                last = time.monotonic()
                say(text)

    def stop(self):
        self.ev.set()
        self.th.join()
        if self.tty:
            self.out.write("\r\033[K")
            self.out.flush()


def meter(done, total, t0, done0):
    """"12.3 of 186.6 GB, 410 MB/s, about 7 min left" (the rate since t0, when done0 had been there)."""
    rate = (done - done0) / max(time.monotonic() - t0, 1e-3)
    text = f"{done / 1e9:.1f} of {total / 1e9:.1f} GB" if total else f"{done / 1e9:.1f} GB"
    if rate > 0:
        text += f", {rate / 1e6:.0f} MB/s"
        if total and total > done:
            text += f", about {eta((total - done) / rate)} left"
    return text


def pin(model):
    """(model.json entry, the revision it pins) of a repo id of the models here; (None, None) for another repo."""
    import model_registry
    _, v = model_registry.by_repo(model)
    return v, (v or {}).get("revision")


def source_revision(d, pinned):
    """(revision, doubt) of checkpoint directory d, by the evidence the Metal loader takes (check_source_revision in
    metal/weights/catalog.cpp) and without reading a weight: (pinned, None) where the loader confirms it; (another, None) where a
    commit is known, of the snapshot or of a single shard, that is not the pinned one; else (None, why it cannot be confirmed).
    A snapshot in the Hugging Face cache is named by its commit and links each shard to a blob named by its sha256. In another
    directory both come from the note `hf download --local-dir` left for each shard, valid while the shard is not newer."""
    d = os.path.realpath(d)
    parent, name = os.path.split(d)
    snap = name if os.path.basename(parent) == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", name) else None
    if snap and snap != pinned:
        return snap, None
    try:
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        shards = []
    doubt = None if shards else "its model.safetensors.index.json names no shards or cannot be read"
    for name in shards:
        sha = content_sha256(d, name)
        try:
            with open(os.path.join(d, ".cache", "huggingface", "download", name + ".metadata"), errors="replace", newline="\n") as f:
                commit, etag = (f.readline().rstrip("\r\n ") for _ in range(2))
        except FileNotFoundError:
            commit, etag = snap, sha
        except OSError:
            commit = etag = None
        if commit and commit != pinned and re.fullmatch(r"[0-9a-f]{40}", commit):
            return commit, None  # the loader refuses it for this shard alone, whatever is in doubt about the others
        if not doubt and sha is None:
            doubt = f"no sha256 is noted for {name}, or the file is newer than its note"
        elif not doubt and (commit != pinned or etag != sha):
            doubt = f"no download note gives the revision of {name}"
    return (None, doubt) if doubt else (pinned, None)


def other_revision(d, v):
    """Why Metal cannot load checkpoint directory d, of model.json entry v, whatever its stores: it is known to hold another
    revision than the pinned one. None when it holds that one or nothing tells (unconfirmed_revision)."""
    pinned = v.get("revision")
    held = source_revision(d, pinned)[0] if pinned else None
    return None if held in (None, pinned) else f"holds revision {held[:7]}, and Metal loads {v['repo']} at its pinned {pinned[:7]} only"


def unconfirmed_revision(d, v):
    """(why, how) when nothing shows which revision checkpoint directory d, of model.json entry v, holds: it is not ready then, as
    the production converter's preflight and the Metal loader refuse it too. It may be the right one, so it is not passed over
    for a download. None when it is confirmed, or known to be another revision (other_revision)."""
    import shlex
    pinned = v.get("revision")
    doubt = source_revision(d, pinned)[1] if pinned else None
    if not doubt:
        return None
    return (f"Metal cannot confirm that this is {v['repo']} at its pinned {pinned[:7]}, and does not load it: {doubt}",
            f"hf download {v['repo']} --revision {pinned} --local-dir {shlex.quote(os.path.abspath(d))} compares the weights there with "
            "that revision, replaces files that differ, and notes the revision")


def refused_copies(model):
    """{directory: why} of the copies of repo id `model` that are here and that Metal cannot load (other_revision)."""
    v, _ = pin(model)
    if not v:
        return {}
    dirs = [*([os.path.expanduser(v["dir"])] if v.get("dir") else []), *snapshots(model)]
    whys = {d: other_revision(d, v) for d in dirs if os.path.isdir(d)}
    return {d: why for d, why in whys.items() if why}


def refuse_revision(model, revision, commit):
    """For Metal: stops when --revision `revision` is known to name another commit than the pinned one (commit None: not known)."""
    pinned = pin(model)[1]
    if commit and pinned and commit != pinned:
        sys.exit(f"stblarge: --revision {revision} is {commit[:7]}, and Metal loads {model} at its pinned {pinned[:7]} only (nothing "
                 "was downloaded). Leave out --revision")


def ready_count(path, *, metal=False):
    """How many of the checkpoint's recipe copies are made (to prefer, of two whole checkpoints, the converted one)."""
    import model_registry
    try:
        steps = model_registry.entry(model_registry.model_type(path), path).get("convert") or []
        return sum(st in ("done", "not needed") for _, st, _ in copies_state(os.path.abspath(path).rstrip("/"), steps, metal=metal))
    except (SystemExit, OSError, ValueError, KeyError):
        return -1


def locate(model, revision, *, metal=False):
    """Where repo id `model` already is, without the network: (path, where, revision note, what it lacks) or (None, places
    looked, partial snapshots). What it lacks is [] for a whole one; else only files its model.json "files" lists (the weights
    are there), fetched alone (fetch_files). Looked at: the model's own directory (model.json "dir", unless a revision is asked
    for), the cache's snapshot at the asked or pinned revision, then (no revision asked) any other snapshot of it; a whole one
    first. metal: a copy known to hold another revision than the pinned one is passed over (named among the places looked), and
    one known to hold the pinned revision comes before one of which nothing tells."""
    v, pinned = pin(model)
    want = revision or pinned
    cands, looked = [], []
    if v and v.get("dir") and not revision:
        d = os.path.expanduser(v["dir"])
        cands.append((d, f"the model's directory {d}", ""))
        looked.append(d)
    for s in snapshots(model, want):
        cands.append((s, f"the Hugging Face cache {hub_cache()}", ""))
    if not revision:
        for s in snapshots(model):
            if all(s != c[0] for c in cands):
                note = f"; revision {os.path.basename(s)[:7]}, not the {pinned[:7]} this engine was checked with" if pinned else ""
                cands.append((s, f"the Hugging Face cache {hub_cache()}", note))
    looked.append(repo_cache(model))
    if metal:
        refused = refused_copies(model)
        cands = [c for c in cands if c[0] not in refused]
        looked += [f"{d} {why}" for d, why in refused.items()]
    import model_registry
    here = [(*c, missing_files(c[0])) for c in cands if os.path.isdir(c[0])]
    here = [c for c in here if set(c[3]) <= set(model_registry.missing_files(c[0]))]
    if metal and pinned:
        here = [c for c in here if source_revision(c[0], pinned)[0] == pinned] or here
    whole = [c for c in here if not c[3]]
    if whole:
        best = max(whole, key=lambda c: ready_count(c[0], metal=metal)) if len(whole) > 1 else whole[0]
        return best
    if here:
        return here[0]
    partial = [c[0] for c in cands if os.path.isdir(c[0])]
    return None, looked, partial


def fetch_files(model, d, lack):
    """The files `lack` (model.json "files") fetched alone from repo `model` into d, which has the rest: the model's own
    directory (as hf download --local-dir does, at the revision model.json pins), or a snapshot in the Hugging Face cache (into
    that snapshot, at its revision); their bytes. When they cannot be fetched: which files, and the command that fetches them
    (SystemExit); never the whole repo."""
    cached = d.startswith(os.path.join(repo_cache(model), "snapshots") + os.sep)
    rev = os.path.basename(d) if cached else pin(model)[1]
    how = f"hf download {model} {' '.join(lack)}" + (f" --revision {rev}" if rev else "") + ("" if cached else f" --local-dir {d}")
    them = "it" if len(lack) == 1 else "them"
    if os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE"):
        why = f"HF_HUB_OFFLINE is set: without it, {how} fetches {them} alone"
    else:
        try:
            from huggingface_hub import hf_hub_download
            where = {"cache_dir": hub_cache()} if cached else {"local_dir": d}
            return sum(os.path.getsize(hf_hub_download(model, f, revision=rev, **where)) for f in lack)
        except Exception as e:  # noqa: BLE001  (huggingface_hub's errors, said in one line)
            why = (f"fetching {them} failed ({type(e).__name__}: {(str(e).strip().splitlines() or [''])[0]}): {how} fetches {them} "
                   "alone")
    sys.exit(f"stblarge: {d} has the weights of {model} but lacks {', '.join(lack)}, which its model's chat format reads, and {why}")


ELSEWHERE_HINT = "if it is already downloaded somewhere else (hf download --local-dir, git clone), give that directory: stblarge run DIR"


def resolve(model, revision=None, copies=True, sub="run", *, metal=False):
    """(checkpoint directory, served name): a local directory as is; a repo id where it already is (locate), else fetched into
    the Hugging Face cache (check room for the download and, for Metal or stblarge convert, the copies too)."""
    import run
    if model is None:
        return run.CKPT, None
    path = os.path.expanduser(model)
    if os.path.isdir(path) or model.startswith((".", "/", "~")) or model.count("/") != 1:
        return path, None
    if metal and revision:  # refused here when it can be told without the network, else below, before the download
        here = [revision] if re.fullmatch(r"[0-9a-f]{40}", revision) else snapshots(model, revision)
        refuse_revision(model, revision, os.path.basename(here[0]) if here else None)
    found = locate(model, revision, metal=True) if metal else locate(model, revision)
    if found[0]:
        path, where, note, lack = found
        if metal:
            require_metal_model(path)
        if lack:
            n = fetch_files(model, path, lack)
            say(f"using the local copy of {model} at {path} ({where}{note}), which lacked {', '.join(lack)}: fetched "
                f"{'it' if len(lack) == 1 else 'them'} alone from Hugging Face ({n:,} bytes); the weights were there")
        else:
            say(f"using the local copy of {model} at {path} ({where}{note}): nothing to download")
        return path, model
    _, looked, partial = found
    if metal:
        require_metal_model(model)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # stblarge's own line (Ticker) instead of a bar per file
    from huggingface_hub import errors, snapshot_download
    import model_registry
    repos = [x["repo"] for v in model_registry.MODELS.values() for x in v.get("variants", [v])]
    offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE")
    v, pinned = pin(model)
    rev = revision or pinned
    stopped = f"\nstblarge: stopped (Ctrl+C); run the same command again to fetch the rest of {model}"
    try:
        if offline:  # what is here is not whole: no download can be tried
            raise errors.LocalEntryNotFoundError("offline")
        d = None
        if model not in repos:  # another repo: its config.json says whether it runs here, before its weights are fetched
            from huggingface_hub import hf_hub_download
            # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
            d = model_registry.ckpt_native.hub_dir(hf_hub_download, errors, model, rev)  # else its params.json (Mistral native)
            v = model_registry.entry(model_registry.model_type(d), d)
        if metal and revision and revision != pinned:
            refuse_revision(model, revision, remote_sha(model, revision))
        known = pin(model)[0]  # one of the models here (its model.json gives the download size when the Hub does not)
        total = remote_bytes(model, rev)
        total = total if total is not None else (size_gb(known.get("download")) or 0) * 1e9 if known else None
        refused = refused_copies(model) if metal else {}
        other = other_blobs(model, rev, refused) if refused else 0  # not a part of this download already there
        have = file_bytes(os.path.join(repo_cache(model), "blobs")) - other
        steps = [s for s in (v or {}).get("convert") or [] if not _elsewhere(s)] if copies else []
        need, made = space_gb(steps)
        dl = max((total or 0) - have, 0) / 1e9
        free = free_gb(hub_cache())
        conv = sub == "convert" or metal  # Metal has no fallback to unconverted weights.
        hard = dl + need if conv else dl
        if free < hard:
            temp = sum(s["gb"] for s in steps if s.get("until"))
            sys.exit(f"stblarge: {model} needs about {hard:.0f} GB free in {hub_cache()} and {free:.0f} GB is: about "
                     f"{hard - free:.0f} GB short (the download about {(total or 0) / 1e9:.0f} GB, {have / 1e9:.0f} GB of it already "
                     "there" + (f"; its copies about {made - temp:.0f} GB" + (f" and an intermediate one of {temp:.0f} GB, deletable "
                                "once made," if temp else "") + " with 100 GB kept free while they are made" if steps and conv else "")
                     + f"). Free some space or set HF_HUB_CACHE to a drive with room, then run {again(sub, model, revision)} again"
                     + (f"; its copies, which make it faster, need about {need:.0f} GB more" if steps and not conv else ""))
        if steps and free < dl + need:
            say(f"{model}: its copies, which make it faster, need about {need:.0f} GB free in {hub_cache()} besides the download, "
                f"and about {free - dl:.0f} GB will be left: about {dl + need - free:.0f} GB short. It is downloaded and then runs from "
                "the checkpoint's own weights, more slowly than with them; to run with them, free that space (or set HF_HUB_CACHE to a drive with room)")
        size = known["download"] if known else "all of its weights" + (f", {total / 1e9:.1f} GB" if total else "")
        for d, why in refused.items():
            say(f"{d} {why}: it is not used")
        say(f"fetching {model} from Hugging Face ({size} the first time; a rerun resumes) into {hub_cache()}"
            + (f", revision {rev[:7]}" if rev else "") + (f"; {partial[0]} is there in part" if partial else ""))
        blobs, t0 = os.path.join(repo_cache(model), "blobs"), time.monotonic()
        tk = Ticker(lambda: f"downloading {model}: " + meter(file_bytes(blobs) - other, total, t0, have))

        def stop(*_):  # a KeyboardInterrupt would only leave snapshot_download once the files its threads are fetching are whole
            tk.stop()
            drop_parts(blobs)
            print(stopped, file=sys.stderr, flush=True)
            os._exit(130)
        old = signal.getsignal(signal.SIGINT)
        ours = old is signal.default_int_handler and threading.current_thread() is threading.main_thread()  # (serve has its own)
        if ours:
            signal.signal(signal.SIGINT, stop)
        try:
            got = snapshot_download(model, revision=rev)
        finally:
            if ours:
                signal.signal(signal.SIGINT, old)
            tk.stop()
        say(f"{model}: downloaded in {eta(time.monotonic() - t0)} to {got}")
        newer = remote_sha(model) if pinned and not revision else None
        if newer and newer != pinned:
            say(f"{model}: the Hub has a newer revision ({newer[:7]}); this engine was checked with {pinned[:7]}, which it uses"
                + ("" if metal else f". --revision {newer[:7]} takes the newer one"))
        return got, model
    except KeyboardInterrupt:
        print(stopped, file=sys.stderr)
        sys.exit(130)
    except Exception as e:  # noqa: BLE001  (huggingface_hub's errors, said in one line)
        if isinstance(e, errors.HFValidationError):
            why = "is neither a directory here nor a valid Hugging Face repo id"
        elif isinstance(e, errors.GatedRepoError):
            why = "is a gated repo on Hugging Face: ask for access on its page and log in (hf auth login)"
        elif isinstance(e, errors.RepositoryNotFoundError):
            why = "is not a repo on Hugging Face (check the name)"
        elif isinstance(e, errors.RevisionNotFoundError):
            why = f"has no revision {rev!r} on Hugging Face"
        elif isinstance(e, errors.LocalEntryNotFoundError):
            part = bool(partial) or isinstance(e, getattr(errors, "IncompleteSnapshotError", ()))  # a download stopped part of the way
            why = (f"is {'only partly' if part else 'not'} here ({', '.join(looked)}), and HF_HUB_OFFLINE is set: without it, it is "
                   "downloaded" if offline else f"is {'only partly' if part else 'not'} in the local Hugging Face cache, and Hugging "
                   "Face cannot be reached (check the network)")
            if model not in repos:
                why += f"; it is also not one of the models here ({', '.join(repos)}): check the name"
            else:
                why += f"; {ELSEWHERE_HINT}"
        elif isinstance(e, errors.EntryNotFoundError):
            why = "has no config.json on Hugging Face: it is not a model this engine runs"
        else:
            why = f"could not be fetched from Hugging Face ({type(e).__name__}: {(str(e).strip().splitlines() or [''])[0]})"
        sys.exit(f"stblarge: {model} {why}")


def remote_bytes(model, rev):
    """The size of the repo's files at rev, from the Hub (None when it does not say); a repo or revision it does not have raises
    huggingface_hub's error, a Hub that cannot be reached its LocalEntryNotFoundError (as a download then would)."""
    from huggingface_hub import errors
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return None
    try:
        info = HfApi().model_info(model, revision=rev, files_metadata=True)
        return sum(s.size or 0 for s in info.siblings or [])
    except (errors.RepositoryNotFoundError, errors.RevisionNotFoundError):
        raise
    except errors.HfHubHTTPError:
        return None  # another answer of the Hub: the download says the rest
    except Exception as e:  # noqa: BLE001  (no answer at all)
        raise errors.LocalEntryNotFoundError(f"the Hub cannot be reached: {type(e).__name__}") from e


def remote_sha(model, revision=None):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model, revision=revision).sha
    except Exception:  # noqa: BLE001  (only a notice, or a check that metal_copies makes again)
        return None


def other_blobs(model, rev, dirs):
    """The bytes of the cache's blobs that the snapshots `dirs` hold and revision rev does not share (a blob is named by its
    file's sha256, a small git file's by its git id); 0 when the Hub does not list rev's files."""
    try:
        from huggingface_hub import HfApi
        files = HfApi().model_info(model, revision=rev, files_metadata=True).siblings or []
        shared = {s.lfs.sha256 if s.lfs else s.blob_id for s in files}
    except Exception:  # noqa: BLE001  (only an estimate: the download says the rest)
        return 0
    if None in shared:
        return 0
    blobs = os.path.realpath(os.path.join(repo_cache(model), "blobs"))
    held = {os.path.realpath(os.path.join(root, f)) for d in dirs for root, _, names in os.walk(d) for f in names}
    return sum(os.path.getsize(p) for p in held
               if os.path.dirname(p) == blobs and os.path.basename(p) not in shared and os.path.isfile(p))


# ---- the copies, made when missing
def require_metal_model(model):
    import model_registry
    t = backends.model_type(model)
    if t not in backends.METAL["models"]:
        sys.exit(f"stblarge: Metal runs qwen4_moe only. Give Qwen/Qwen4-35B-A3B or its local directory (got {model})")
    steps = model_registry.entry(t)["convert"]
    for s in steps:
        if _elsewhere(s):
            sys.exit(f"stblarge: Metal requires the adjacent {s['copy']} store. Unset {s['switch']} or set it to 1")
    return steps


class MetalTools:
    """Runs the build and the conversion, each in a session of its own so that a stop reaches the converter's children too.
    cancel() also covers the moment between the two, when no child is there to stop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.child = None
        self.cancelled = False

    def cancel(self):
        import signal
        with self.lock:
            self.cancelled = True
            if self.child and self.child.poll() is None:
                try:
                    # The conversion wrapper also has a writer or verifier of its own.
                    os.killpg(self.child.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):  # macOS: EPERM for a group that has just exited
                    pass
                self.child.wait()

    @contextlib.contextmanager
    def _signals(self):
        """A signal that ends stblarge does not reach the child's session: here it unwinds through run, which stops the child.
        serve prepares outside the main thread and calls cancel itself. A signal already ignored (nohup) stays ignored."""
        import signal

        def stop(signum, frame):
            sys.exit(128 + signum)
        old = {}
        if threading.current_thread() is threading.main_thread():
            old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(s) == signal.SIG_DFL}
        try:
            yield
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)

    def run(self, args, lock):
        """lock: the checkpoint's, which the child inherits. If stblarge is killed outright, the lock lasts as long as the writer."""
        import subprocess
        with self._signals():
            with self.lock:
                if self.cancelled:
                    sys.exit(0)
                self.child = subprocess.Popen(args, env=_child_env(), stdout=sys.stderr, start_new_session=True, pass_fds=(lock,))
            try:
                rc = self.child.wait()
            except BaseException:
                self.cancel()
                raise
        if self.cancelled:
            sys.exit(0)
        return rc


def _pending_tag(store):
    """The tag a stopped conversion was started with: convert.py resumes a store only under the same one."""
    try:
        with open(os.path.join(store, METAL_PENDING)) as f:
            tag = json.load(f)["tag"]
    except (OSError, ValueError, KeyError, TypeError):  # none pending, or one that convert.py refuses with its reason
        return "unknown"
    return tag if isinstance(tag, str) else "unknown"


def metal_copies(ckpt, model, revision, sub, tools=None):
    """The Metal loader opens both adjacent stores unconditionally, including after an upgrade."""
    import model_registry
    tools = tools or MetalTools()
    steps = require_metal_model(ckpt)
    v = model_registry.entry(model_registry.model_type(ckpt), ckpt)
    why = other_revision(ckpt, v)
    if why:
        sys.exit(f"stblarge: {ckpt} {why}. {again(sub, v['repo'], None)} uses a copy of that revision, or downloads one. Nothing here "
                 "was changed")
    doubt = unconfirmed_revision(ckpt, v)
    if doubt:  # said, not refused here: that is the converter's preflight's and the loader's to do, by the spec they run with
        say(f"{ckpt}: {'. '.join(doubt)}")

    def require_makeable(state):
        reasons = slow_reasons(ckpt, state, free_gb(os.path.dirname(ckpt)), model, revision, metal=True)
        if reasons:
            sys.exit("stblarge: Metal requires both stores. " + "; ".join(f"{why}. {fix}" for why, fix in reasons))
    state = copies_state(ckpt, steps, metal=True)
    # Finished stores need no lock: they load side by side, and from a volume that has no locks.
    if all(st == "done" for _, st, _ in state):
        return say(f"{ckpt}: f11 and f11res are made: nothing to convert")
    if any(st == "stale" for _, st, _ in state):  # no conversion replaces one, so this needs no lock either
        require_makeable(state)
    lock = None
    try:
        lock = take_lock(ckpt, sub, model, revision)
        state = copies_state(ckpt, steps, metal=True)
        todo = [s for s, st, _ in state if st != "done"]
        if not todo:
            return say(f"{ckpt}: f11 and f11res are made: nothing to convert")
        require_makeable(state)
        weights = os.path.join(HERE, "metal", "weights")
        cmds = [["make", "-C", weights, "host-tools", "verify-tool"]]
        # One conversion a tag. It skips the other stores: a completed one can come from an older revision with another tag.
        tags = {s["name"]: _pending_tag(ckpt + s["copy"]) for s in todo}
        for tag in dict.fromkeys(tags.values()):
            cmds.append([sys.executable, os.path.join(weights, "convert.py"), "--ckpt", ckpt, f"--tag={tag}",
                         *("--skip-" + s["name"] for s in steps if tags.get(s["name"]) != tag)])
        say(f"preparing {_copies(todo)} beside {ckpt}. If interrupted, repeat {again(sub, model, revision)}")
        for args in cmds:
            rc = tools.run(args, lock)
            if rc:
                # The converter goes in the stores' order, so the first one not finished is the one that failed. A store that fails
                # its verification does so again however often the command is repeated.
                bad = next((ckpt + s["copy"] for s, st, _ in copies_state(ckpt, steps, metal=True) if st != "done"), None)
                say(f"Metal preparation failed (exit {rc}). {again(sub, model, revision)} retries it"
                    + (f". If it stops the same way again, move {bad} away (or delete it) and repeat the command: that store is then "
                       "made from the start" if args is not cmds[0] and bad and os.path.isdir(bad) else ""))
                sys.exit(rc if rc > 0 else 128 - rc)
        for s, st, why in copies_state(ckpt, steps, metal=True):
            if st != "done":
                sys.exit(f"stblarge: {ckpt}{s['copy']} is incomplete after conversion: {why or st}")
    except OSError as e:
        sys.exit(f"stblarge: cannot prepare the Metal stores: {e}")
    finally:
        if lock is not None:
            os.close(lock)


def ensure_copies(path, model, revision, sub):
    """Before a load: one line on what the model's recipe copies are; those not made yet are made now (make_copies), after a
    check of the free space and of their directory, unless another stblarge holds the checkpoint's lock (it is making them) or a
    copy there is stale. Whatever is then not read (slow_reasons: each reason with what lets it read them) gets the box
    warn_copies gives, and its one-line form is returned; None when every copy is read. A stale copy, and while another process
    makes them the copies it writes, are switched off for this load (their switches set to 0: the engine opens none of them and
    reads the checkpoint, or an older copy made in their place)."""
    import model_registry
    ckpt = os.path.abspath(path).rstrip("/")
    steps = model_registry.entry(model_registry.model_type(path), path).get("convert") or []
    name = os.path.basename(ckpt) if model is None or os.path.isdir(os.path.expanduser(model)) else model
    if not steps:
        return say(f"{name}: needs no copies")
    state = copies_state(ckpt, steps)
    made = [s["name"] for s, st, _ in state if st == "done"]
    todo = [s for s, st, _ in state if st == "to do" and not _elsewhere(s)]
    stale = [s for s, st, _ in state if st == "stale" and not _elsewhere(s)]
    if not todo and not stale and not any(_off(s) for s, st, _ in state if st != "not needed"):
        return say(f"{name}: its copies are made ({', '.join(made) or 'none needed here'}): nothing to convert")
    busy = None
    if todo and not stale:
        lock = try_lock(ckpt)
        if lock is None:
            busy = progress(ckpt, todo)
        else:
            free = free_gb(os.path.dirname(ckpt))
            if not blocked(ckpt, todo, free, model, revision):
                need, gb = space_gb(todo)
                have = sum(disk_bytes(ckpt + s["copy"]) for s in todo) / 1e9
                temp = [s for s in todo if s.get("until")]
                what = ", ".join(f"{s['name']} about {s['gb']:.{0 if s['gb'] >= 10 else 1}f} GB" for s in todo)
                later = f"; {', '.join(s['name'] for s in temp)} can be deleted once the later copies are made" if temp else ""
                say(f"{name}: making its copies now ({what}, beside {ckpt}; {free:.0f} GB free, about {max(need - have, 0):.0f} GB "
                    f"needed{later}). If this stops, {again(sub, model, revision)} goes on from where it stopped; stblarge convert makes "
                    "them ahead of time")
                make_copies(ckpt, todo, model, revision, sub, quiet=sys.stderr.isatty())
                state = copies_state(ckpt, steps)
            os.close(lock)
    reasons = slow_reasons(ckpt, state, free_gb(os.path.dirname(ckpt)), model, revision, busy=busy)
    if not reasons:
        return None
    dirs = {ckpt + s["copy"] for s, st, _ in state if st == "to do"} if busy is not None else set()
    switch_off([s for s, st, _ in state if st == "stale" and s in stale or ckpt + s["copy"] in dirs])
    unread = unread_steps(ckpt, state, busy)
    names = [s["name"] for s in unread if not s.get("until")]
    if not names:  # (an intermediate copy alone: nothing the engine reads)
        return None
    warn_copies(path, model, revision, reasons, unread)
    return (f"slower than with the converted copies: its copies {', '.join(names)} are not read ({'; '.join(w for w, _ in reasons)}); it "
            f"reads {meanwhile(ckpt, unread)} in their place")


def try_lock(ckpt):
    """The checkpoint directory's lock, held while copies are made (two conversions of one model would write over each other): its
    descriptor, or None when another process holds it (nothing kept)."""
    import fcntl
    lock = os.open(ckpt, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock)
        return None
    return lock


def take_lock(ckpt, sub, model, revision):
    """try_lock, or exit 8 saying so."""
    lock = try_lock(ckpt)
    if lock is None:
        say(f"another stblarge is making this model's copies ({ckpt}): when it has finished, run {again(sub, model, revision)} again")
        sys.exit(8)
    return lock


def make_copies(ckpt, todo, model, revision, sub, quiet):
    """Runs the converters of the steps todo in order (each goes on from where a stopped run left it). quiet: their output into
    <copy>.log beside the checkpoint and one line in place: the copy, its GB so far of the recipe's, the rate and the time
    left; else their output as it comes. Exits (the reason said) when one does not finish."""
    import shlex
    import subprocess

    def out(text):
        print(f"stblarge {sub}: {text}" if sub == "convert" else f"stblarge: {text}", file=sys.stdout if sub == "convert" else sys.stderr,
              flush=True)
    try:
        targets = list(dict.fromkeys(m for s in todo for m in s.get("make", [])))
        if targets:
            log = open(ckpt + ".make.log", "ab") if quiet else None
            if subprocess.run(["make", "-C", HERE, *targets], stdout=log, stderr=log).returncode:
                out(f"make -C {HERE} {' '.join(targets)} failed" + (f" (its output: {ckpt}.make.log)" if quiet else ""))
                sys.exit(2)
        for i, s in enumerate(todo):
            cmd, d = _fill(s["run"], ckpt), ckpt + s["copy"]
            out(f"{s['name']}: {shlex.join(cmd)}")
            if quiet:
                shared = any(x["copy"] == s["copy"] for x in todo[:i])  # a directory an earlier step filled
                base = disk_bytes(d) if shared else 0
                t0, b0 = time.monotonic(), disk_bytes(d) - base
                tk = Ticker(lambda: f"copy {i + 1} of {len(todo)} ({s['name']}): " + meter(disk_bytes(d) - base, s["gb"] * 1e9, t0, b0))
                with open(d + ".log", "ab") as lf:
                    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_child_env())
                    CHILDREN.append(p)
                    try:
                        rc = p.wait()
                    except KeyboardInterrupt:
                        p.terminate()  # by its PID (it had the Ctrl+C too when it shares the terminal)
                        p.wait()
                        raise
                    finally:
                        tk.stop()
                        CHILDREN.remove(p)
            else:
                rc = subprocess.run(cmd, env=_child_env()).returncode
            rc = 128 - rc if rc < 0 else rc  # killed by a signal: 128 + its number, as a shell reports it
            st, why = copy_state(s, ckpt)
            if rc == 0 and st == "done":
                if quiet:
                    out(f"{s['name']} made: {disk_bytes(d) / 1e9:.1f} GB in {d}")
                for o in s.get("older", []):
                    if os.path.isdir(ckpt + o["copy"]):
                        out(f"{ckpt}{o['copy']} ({o['name']}, {disk_bytes(ckpt + o['copy']) / 1e9:.1f} GB) is no longer read (the engine "
                            f"reads {d}): it can be deleted")
                continue
            if quiet:
                try:
                    tail = open(d + ".log", errors="replace").read().splitlines()[-12:]
                except OSError:
                    tail = []
                print("\n".join(tail), file=sys.stderr)
            where = "its line above" if not quiet else f"{d}.log"
            if rc == 0:
                out(f"{s['name']} exited 0, but its copy does not check out ({st}{': ' + str(why) if why else ''})")
            elif rc == 3:
                out(f"{s['name']}: not enough free space ({where} says how much it needs)")
            elif rc == 8:
                out(f"{s['name']}: another run is converting into {d}: when it has finished, run {again(sub, model, revision)} again")
            else:
                out(f"{s['name']} stopped (exit {rc}; {where} says why). Running {again(sub, model, revision)} again skips "
                    f"the finished copies and goes on with this one from where it stopped; if it stops the same way again, move {d} away "
                    "(or delete it) and run it again: this copy is then made from the start")
            sys.exit(rc or 1)
    except KeyboardInterrupt:
        out(f"stopped (Ctrl+C). Running {again(sub, model, revision)} again goes on: the large copies from where they "
            "stopped, the small ones (a few GB) from the start")
        sys.exit(130)


class Prepare:
    """What serve does before its engine loads (in its loading thread, the port answering 503 meanwhile): the checkpoint found
    or fetched, the copies made; cancel() stops a converter still running when serve exits first. slow: ensure_copies' line when
    copies are not read (serve shows it on /health and in its "listening on" line)."""

    def __init__(self, a):
        self.a, self.slow, self.backend = a, None, None
        self.metal_tools = MetalTools()

    def __call__(self):
        import run
        a = self.a
        if self.backend is backends.METAL:
            return prepare_metal(a, "serve", self.metal_tools)[0]
        path, _ = resolve(a.model, a.revision, sub="serve")
        path = run.use_model(path)
        self.slow = ensure_copies(path, a.model, a.revision, "serve")
        import image_deps
        image_deps.ensure(path, say)  # the model's image libraries, the first time it runs (image_deps.py)
        return path

    def cancel(self):
        self.metal_tools.cancel()
        for p in list(CHILDREN):
            p.terminate()  # by its PID
            p.wait()


def serve(argv):
    ap = argparse.ArgumentParser(prog="stblarge serve", add_help=False)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--revision")
    backends.add_args(ap)
    # Consume budget values before they can be mistaken for MODEL. serve.py validates the original strings.
    budget = [ap.add_argument(flag, action="append") for flag in
              ("--reserve", "--headroom", "--cache-max-gib", "--ctx", "--session-budget-gib", "--session-disk-gib")]
    a, rest = ap.parse_known_args(argv)
    for option in budget:
        for value in getattr(a, option.dest) or ():
            rest.extend([option.option_strings[0], value])
    if a.lib:
        rest.extend(["--lib", a.lib])
    if a.backend:
        rest.extend(["--backend", a.backend])
    if a.metal_experts:
        rest.extend(["--experts", str(a.metal_experts)])
    if a.kv_policy is not None:
        rest.extend(["--kv-policy", a.kv_policy])
    import serve as srv
    if "-h" in rest or "--help" in rest:  # before resolve: no download, no load
        print("usage: stblarge serve [MODEL] [--revision REV] [the serve.py options below]\n\n"
              "The model is found, fetched and converted after the port opens; until it is loaded every endpoint answers 503.\n"
              "HF_HUB_OFFLINE=1: nothing is downloaded. Metal requires both F11 stores. On CUDA, copies not read this time\n"
              "(not makeable now, stale, being made by another stblarge, switched off) leave it running from the checkpoint's\n"
              "own weights, more slowly. It says why at the start,\n"
              "in its \"listening on\" line and on /health.\n")
        sys.argv = ["stblarge serve", *rest]
        return srv.main()
    repo = a.model is not None and not (os.path.isdir(os.path.expanduser(a.model)) or a.model.startswith((".", "/", "~"))
                                        or a.model.count("/") != 1)
    import run
    where = a.model if repo else os.path.expanduser(a.model) if a.model else run.CKPT
    sys.argv = ["stblarge serve", "--model", where, *(["--served-model-name", a.model] if repo else []), *rest]
    srv.main(prepare=Prepare(a))


CONVERTERS = {  # the derived expert stores (core/derived_store.cu): converter, directory suffix, what it holds
    "f12": ("f12conv", ".f12", "The f12 form of a checkpoint's BF16 routed experts (stbl/f12conv.cpp)"),
    "f11": ("f12conv", ".f11", "The F11 form of a checkpoint's BF16 routed experts (stbl/f12conv.cpp --format f11)"),
    "ent": ("entconv", ".ent", "The entropy-coded form of a checkpoint's FP8 routed experts (stbl/entconv.cpp)"),
}


def convert(kind, argv):
    exe_name, ext, what = CONVERTERS[kind]
    prog = f"stblarge {kind}-convert"
    ap = argparse.ArgumentParser(prog=prog, description=f"{what}, in a directory beside it by default.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--out", help=f"output directory (default: the checkpoint directory + {ext}, where a load looks for it, on the models that read this copy, unless STBL_CONVERT=0)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--min-free-gb", type=float, default=100, help="free space to keep besides the output (default 100)")
    a = ap.parse_args(argv)
    path, _ = resolve(a.model, copies=False)
    import model_registry
    import run
    t = model_registry.model_type(run.use_model(path))
    pats = model_registry.entry(t, path).get("expert_tensors")
    if not pats:
        raise SystemExit(f"{prog}: {t} declares no expert_tensors in its model.json")
    exe = os.path.join(HERE, exe_name)
    if not os.path.isfile(exe):
        raise SystemExit(f"{prog}: {exe} is not built: make -C {HERE} {exe_name}")
    import subprocess
    try:  # the Docker image's tree has no .git: its build writes the revision here
        tag = open(os.path.join(HERE, "REVISION")).read().strip()
    except OSError:
        tag = ""
    try:
        tag = tag or subprocess.run(["git", "-C", HERE, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # git is not installed
        tag = ""
    out = a.out or os.path.abspath(path).rstrip("/") + ext
    os.execv(exe, [exe, *(["--format", "f11"] if kind == "f11" else []), "--threads", str(a.threads), "--min-free-gb", str(a.min_free_gb),
                   "--tag", tag or "unknown", "--model-type", t, path, out, *pats])


def entx_convert(argv):
    ap = argparse.ArgumentParser(prog="stblarge entx-convert", description="The entropy-coded copy of a checkpoint's FP8 routed experts "
                                 "in the layout the GPU decodes (stbl/entxconv.cpp), from ent-convert's output; in a directory beside the checkpoint by default.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--src", help="the copy it converts (default: the checkpoint directory + .ent, ent-convert's)")
    ap.add_argument("--out", help="output directory (default: the checkpoint directory + .entx64, where a GLM-5.3-Flash load looks first)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--min-free-gb", type=float, default=100, help="free space to keep besides the output (default 100)")
    a = ap.parse_args(argv)
    path, _ = resolve(a.model, copies=False)
    exe = os.path.join(HERE, "entxconv")
    if not os.path.isfile(exe):
        raise SystemExit(f"stblarge entx-convert: {exe} is not built: make -C {HERE} entxconv")
    base = os.path.abspath(path).rstrip("/")
    dest = a.out or base + ".entx64"
    cmd = [exe, "--layout", "x64", "--threads", str(a.threads), "--min-free-gb", str(a.min_free_gb), a.src or base + ".ent", dest]
    if os.environ.get("STBL_P7C_LAYOUT") == "10":
        import subprocess
        subprocess.run(cmd, check=True)
        index = [sys.executable, "-B", os.path.join(HERE,"kc10_index.py"), "--ckpt", base, "--x64", dest]
        if os.environ.get("STBL_P7C_INDEX_DIR"):
            index += ["--index-dir",os.environ["STBL_P7C_INDEX_DIR"]]
        os.execv(sys.executable,index)
    os.execv(exe,cmd)


def prepare_metal(a, sub, tools=None):
    import run
    path, repo = resolve(a.model, a.revision, sub=sub, metal=True)
    # The C entry point appends .f11 and .f11res directly, even to a trailing slash.
    path = run.use_model(os.path.abspath(path))
    metal_copies(path, a.model, a.revision, sub, tools)
    return path, repo


def chat(argv):
    import run
    import chat_cli
    level = None  # --thinking=LEVEL (a bare --thinking is on; --think, the earlier name, too): taken out first, so a prompt after it stays one
    for x in list(argv):
        m = re.fullmatch(r"--think(?:ing)?=(.*)", x)
        if m:
            level = m[1]
            argv = [y for y in argv if y is not x]
    ap = argparse.ArgumentParser(prog="stblarge run", description="One prompt's answer (PROMPT words, -p, or stdin's text: piped "
                                 "text goes before the words), or without one a chat in the terminal (/? lists its commands).")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("words", nargs="*", metavar="PROMPT", help="the prompt (the words joined by spaces)")
    ap.add_argument("--revision")
    ap.add_argument("-p", "--prompt", help="one prompt, as given (stdin is not read)")
    ap.add_argument("-n", "--max-tokens", type=int, default=4096, help="tokens per answer at most")
    ap.add_argument("--reserve", type=run.reserve_arg, metavar="GIB",
                    help="GiB of memory left to other programs beyond the engine's own headroom (default STBL_GLOBAL_RESERVE_GIB, else 0: the largest expert cache)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--system", default="", help="system prompt")
    ap.add_argument("--thinking", action="store_true", help="thinking mode (--thinking=LEVEL: an effort the model takes, e.g. "
                    "low; --thinking=off: none); the reasoning shows in grey")
    ap.add_argument("--think", dest="thinking", action="store_true", help=argparse.SUPPRESS)  # the earlier name
    ap.add_argument("--hidethinking", action="store_true", help="do not show the reasoning")
    ap.add_argument("--verbose", action="store_true", help="after each answer: time to the first token, prefill and generation "
                    "speeds, tokens per verify forward, and the setup time the speeds do not count: tokenizing the prompt, finding "
                    "where the conversation goes on, its checkpoint, and with the first answer the load")
    ap.add_argument("--format", choices=["json"], help="answer in JSON")
    ap.add_argument("--image", action="append", metavar="PATH", help="an image sent with the first message (again for more); on a "
                    "model that takes images, image files named in a message go with it too")
    ap.add_argument("--log", action="store_true", help="show the engine's own lines here (on a terminal they go to run.log beside "
                    "the history file by default)")
    ap.add_argument("--prefill-chunk-s", type=float, default=0.0, metavar="S",
                    help="a long prompt goes in pieces of about S seconds, and Ctrl+C stops it when the piece being read is done; with the "
                    "default prefill the output is the same as in one piece, but the prefill is slower (default 0: one piece, and Ctrl+C "
                    "stops when the whole prompt is read)")
    backends.add_args(ap)
    ap.add_argument("--state-dir", default=os.path.expanduser("~/.cache/stblarge"))
    a = ap.parse_intermixed_args(argv)  # (the prompt's words may follow options: some 3.12 releases' parse_args refuse that)
    think = chat_cli.think_mode(level) if level is not None else "thinking" if a.thinking else "chat"
    if think is None:
        ap.error(f"--thinking={level}: on, off or an effort the model's chat format takes (e.g. low)")
    prompt = chat_cli.prompt_of(a)  # before the load: an empty pipe is said at once
    import run
    a.lib = backends.choose(a.lib, a.backend, a.model)
    slots = backends.metal_expert_slots(a)
    backends.apply_kv_policy(a.lib, a.kv_policy, a.backend)
    engine = run.check_lib(a.lib, a.backend)  # before a download or a conversion
    entry = backends.open_entry(a.lib, a.backend, engine, a.reserve, ctx=a.ctx, experts=slots)
    backends.refuse_features(a.lib, a.backend, backends.given_features(images=a.image))
    a.no_images = backends.no_images(a.lib, a.backend)
    import serve as srv
    if backends.row_of(a.lib, a.backend) is backends.METAL:
        srv.CKPT, repo = prepare_metal(a, "run")
    else:
        path, repo = resolve(a.model, a.revision)
        srv.CKPT = run.use_model(path)
        ensure_copies(srv.CKPT, a.model, a.revision, "run")
        import image_deps
        image_deps.ensure(srv.CKPT, say)  # the model's image libraries, the first time it runs (image_deps.py)
    if prompt == "":
        say(f"no prompt (stdin was empty, and no PROMPT or -p): the model is ready; {again('run', a.model, a.revision)} \"PROMPT\" answers one")
        sys.exit(2)
    if ":" in think:
        import model_registry
        try:
            model_registry.Format(srv.CKPT).encode([{"role": "user", "content": "x"}], think)
        except ValueError as e:
            ap.error(f"--thinking={level}: {e}")
    pics = chat_cli.Pictures(srv.CKPT, a.no_images)
    if a.image:  # before the load
        try:
            a.image = pics.given(a.image)
        except ValueError as e:
            ap.error(f"--image: {chat_cli.pip_hint(e)}")
    if prompt is not None:  # one prompt: its images checked and decoded before the load too
        try:
            a.content = pics.message(prompt, a.image or [])
            if isinstance(a.content, list):
                pics.decode(a.content[len(a.image or []):], pics.paths)
        except ValueError as e:
            say(chat_cli.pip_hint(e))
            sys.exit(1)
    srv.MODEL = repo or os.path.basename(srv.CKPT.rstrip("/"))  # a repo's snapshot directory is named by its revision
    run.apply_reserve(a.reserve, a.ctx)
    has_images = bool(a.image or (prompt is not None and isinstance(a.content, list)))
    if prompt is None:  # the chat keeps its session between turns (2 GiB of host memory set aside); one prompt (-p) has no next turn
        os.environ.setdefault("STBL_CACHE_RESERVE_GIB", "2.5" if has_images else "2")
    elif has_images:  # one-shot prompt with images: leave room for lazy vision tower open (same 2.5 GiB as run.py --image)
        os.environ.setdefault("STBL_CACHE_RESERVE_GIB", "2.5")
    quiet = chat_cli.Quiet(chat_cli.log_path()) if sys.stderr.isatty() and not a.log else None
    if quiet and not quiet.start():
        quiet = None
    try:
        t0 = time.monotonic()
        term = chat_cli.TERM or sys.stderr
        tk = Ticker(lambda: f"{srv.MODEL}: loading the model ... {time.monotonic() - t0:.0f} s", out=term) if term.isatty() else None
        try:
            eng = srv.Engine(argparse.Namespace(lib=a.lib, backend=a.backend, metal_experts=slots, open_entry=entry,
                                                ctx=a.ctx, state_dir=a.state_dir, session_budget_gib=2.0,
                                                max_prefixes=8, prefix_min=64, prefill_chunk_s=a.prefill_chunk_s))
        finally:
            if tk:
                tk.stop()
        a.load_s = time.monotonic() - t0  # (--verbose's first answer shows it)
        if tk:
            chat_cli.say(f"{srv.MODEL} loaded in {a.load_s:.0f} s")
        chat_cli.run(srv, eng, srv.CKPT, a, think, prompt)
    except BaseException as e:
        if quiet:
            quiet.failed(e)
        raise


def list_models(argv):
    """stblarge list: the checkpoints on this machine (the models' own directories, STBL_OFFICIAL, the Hugging Face cache's
    snapshots of a model this engine runs), each with its size, its copies and whether it is ready to run."""
    import model_registry
    argparse.ArgumentParser(prog="stblarge list", description=list_models.__doc__.split(":", 1)[1].strip()).parse_args(argv)
    engine = backends.pick(any_model=True)
    metal = engine.row is backends.METAL or backends.SYSTEM == "Darwin"
    found = {}
    for t, m in model_registry.MODELS.items():
        for v in m.get("variants", [m]):
            found.setdefault(os.path.abspath(os.path.expanduser(v["dir"])), v["repo"])
    if os.environ.get("STBL_OFFICIAL"):
        found.setdefault(os.path.abspath(os.path.expanduser(os.environ["STBL_OFFICIAL"])), None)
    try:
        cached = sorted(os.listdir(hub_cache()))
    except OSError:
        cached = []
    for c in cached:
        if c.startswith("models--") and c.count("--") >= 2:
            repo = c[len("models--"):].replace("--", "/", 1)
            for s in snapshots(repo):
                found.setdefault(s, repo)
    rows = []
    for d, repo in found.items():
        # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
        if not os.path.isfile(os.path.join(d, "config.json")) and not model_registry.ckpt_native.is_native(d):
            continue
        try:
            t = model_registry.model_type(d)
            v = model_registry.entry(t, d)
        except SystemExit:
            continue  # not a model this engine runs
        steps = v.get("convert") or []
        miss = missing_files(d)
        ours = metal and t in backends.METAL["models"]
        other, doubt = (other_revision(d, v), unconfirmed_revision(d, v)) if ours else (None, None)
        state = copies_state(d.rstrip("/"), steps, metal=ours)
        todo = [s["name"] for s, st, _ in state if st in ("to do", "stale") and not _elsewhere(s)]
        made = [s for s, st, _ in state if st == "done"]
        spare = [s for s, st, _ in state if st == "not needed" and os.path.isdir(d + s["copy"])]
        spare += [o for s, st, _ in state if st == "done" for o in s.get("older", []) if os.path.isdir(d + o["copy"])]
        ck, busy = d.rstrip("/"), None
        fresh = [s for s, st, _ in state if st == "to do" and not _elsewhere(s)]
        if fresh and len(fresh) == len(todo):  # another stblarge making them: its lock held (tried, not kept)
            fd = try_lock(ck)
            busy = progress(ck, fresh) if fd is None else os.close(fd)
        slow = [] if miss else slow_reasons(ck, state, free_gb(os.path.dirname(ck)), repo or d, None, busy, metal=metal)
        lacks = ["Metal requires both stores. " + "; ".join(w for w, _ in slow)] if ours and slow else []
        lacks += [". ".join(doubt)] if doubt else []
        ready = ("no: Metal runs qwen4_moe only" if metal and not ours
                 else f"no: {other}" if other
                 else f"no: download not whole ({len(miss)} files missing; stblarge run {repo or d} resumes it)" if miss
                 else f"no: {'; '.join(lacks)}" if lacks
                 else f"yes, more slowly than with the converted copies: {_copies(unread_steps(ck, state, busy))} not read "
                      f"({'; '.join(w for w, _ in slow)})" if slow
                 else f"yes, after its copies are made ({', '.join(todo)}; stblarge run makes them)" if todo else "yes")
        copies = ", ".join(f"{s['name']} {disk_bytes(d + s['copy']) / 1e9:.1f} GB" for s in made) or ("none needed" if not steps else "none made")
        if spare:
            copies += "; can be deleted: " + ", ".join(f"{d}{s['copy']} ({disk_bytes(d + s['copy']) / 1e9:.1f} GB)" for s in spare)
        rows.append((repo or os.path.basename(d), d, t, file_bytes(d) / 1e9, copies, ready))
    if not rows:
        print(f"No models here (looked in the models' directories and {hub_cache()}). stblarge run REPO_ID downloads one.")
    for name, d, t, gb, copies, ready in rows:
        print(f"{name}\n  path    {d}\n  model   {t}, {gb:.1f} GB\n  copies  {copies}\n  ready   {ready}")
    print("engine: " + engine.line())  # the library run and serve use here


# stblarge convert makes a model's copies from its recipe: model.json's "convert", the steps in order. A step:
#   name     what the messages call it
#   copy     its directory's suffix: <checkpoint directory><copy>, beside the checkpoint, where the engine looks for it
#   done     the manifest its converter writes last into that directory (the converter's own mark of a finished copy), or
#   check    a command that exits 0 when the copy is finished (and makes nothing)
#   format   the manifest's first line as this version's converter writes it
#   run      the command that makes it ({python}: this Python, {stbl}: this directory, {ckpt}: the checkpoint directory); run
#            again after a stop, it goes on from where it stopped
#   make     the stbl/Makefile targets it needs
#   gb       what the copy takes on the drive; need_gb: the free space its converter requires when it starts (what it will write
#            and the 100 GB its --min-free-gb keeps free)
#   switch   the environment variable(s) that point the engine elsewhere: set to anything but "1" (= the copy beside the
#            checkpoint), stblarge run / serve do not look for this copy and stblarge convert says the engine will not read it
#   until    an intermediate copy, needed only until the step of that name is done (then it can be deleted)
#   older    the copies an earlier version made in this one's place ({name, copy, done}): while this copy is not made, the engine
#            reads such a copy where it is made and fits; once this copy is made, they are no longer read (the conversion and
#            stblarge list say they can be deleted)
# A copy with a manifest counts as made only when it fits: its format line, the checkpoint's shard sizes its manifest names, and
# the sizes of the files it lists (stat only). One that does not is stale: convert names it and stops, and does not delete it.
# A model.json (or variant) "revision" pins the Hugging Face revision the engine was checked with: a download takes it.
def _fill(args, ckpt):
    return [x.replace("{python}", sys.executable).replace("{stbl}", HERE).replace("{ckpt}", ckpt) for x in args]


def _child_env():
    """The environment for the converters: STBL_P7C_LAYOUT=10 would make entx-convert build the kc10 index too (a later step)."""
    return {k: v for k, v in os.environ.items() if k != "STBL_P7C_LAYOUT"}


def _switches(step):
    sw = step.get("switch") or []
    return [sw] if isinstance(sw, str) else list(sw)


def _elsewhere(step):
    """The switches of the step set in this environment to something other than "1" (the copy beside the checkpoint);
    STBL_CONVERT when it turned all of them off (switches.py)."""
    if _switches(step) and os.environ.get("STBL_CONVERT") == "0":
        return [("STBL_CONVERT", "0")]
    return [(v, os.environ[v]) for v in _switches(step) if os.environ.get(v) and os.environ[v] != "1"]


def content_sha256(ckpt, name):
    """The sha256 of ckpt/name when it is known without reading the file (core/content_id.h, the same rules): the Hugging Face
    cache blob its snapshot link points at, else the etag `hf download --local-dir` noted for it while the file is not newer than
    the note; None when neither."""
    path = os.path.join(ckpt, name)
    try:
        b = os.path.basename(os.readlink(path))
        if re.fullmatch(r"[0-9a-f]{64}", b):
            return b
    except OSError:
        pass
    try:
        lines = open(os.path.join(ckpt, ".cache", "huggingface", "download", name + ".metadata")).read().splitlines()
        etag, when, mtime = lines[1].strip(), float(lines[2]), os.stat(path).st_mtime
    except (OSError, IndexError, ValueError):
        return None
    return etag if re.fullmatch(r"[0-9a-f]{64}", etag) and mtime - 1 <= when else None


def side_shas(manifest):
    """A copy's source sha256s kept in the state directory when its manifest could not be written (core/content_id.h)."""
    state = os.environ.get("STBL_STATE_DIR") or os.path.expanduser("~/.cache/stblarge")
    try:
        lines = open(os.path.join(state, "copy-sources", manifest.replace("/", "%"))).read().splitlines()
    except OSError:
        return {}
    return {w[1]: w[2] for w in (ln.split() for ln in lines) if len(w) >= 3 and w[0] == "shard"}


def crc32c(data):
    """The CRC-32C of data, as metal/weights/convert.py computes it (loaded on first use)."""
    if not hasattr(crc32c, "of"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("stbl_metal_convert", os.path.join(HERE, "metal", "weights", "convert.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        crc32c.of = mod.crc32c_bytes
    return crc32c.of(data)


def _other_source(ckpt, config, headers):
    """Why the Metal loader refuses a store whose sizes fit: the config.json or a shard header it was made from is not this
    checkpoint's, by the CRC-32C in its manifest (metal/weights/catalog.cpp compares the same); None when they agree. config:
    the manifest's value; headers: {shard: value}. Reads config.json and the shards' headers, no weight."""
    try:
        with open(os.path.join(ckpt, "config.json"), "rb") as f:
            now = f"{crc32c(f.read()):08x}"
        if now != config:
            return (f"made with another config.json than this checkpoint's (its CRC-32C {now}, the copy's {config}); with that "
                    "config.json put back it fits")
        for name, was in headers.items():
            with open(os.path.join(ckpt, name), "rb") as f:
                size = f.read(8)
                n = int.from_bytes(size, "little")
                # safetensors allows a header 100 MB: past that these are not a header's bytes, and are not read
                now = f"{crc32c(size + f.read(n)):08x}" if n <= 100_000_000 else "of no header"
            if now != was:
                return f"made from another {name} than this checkpoint's (its header: CRC-32C {now}, the copy's {was})"
    except OSError as e:
        return f"{e.filename}: {e.strerror}"
    return None


def _stale(step, ckpt, *, metal=False):
    """Why the finished copy (its manifest there) does not fit this checkpoint or this version's format; None when it does.
    metal: also what the Metal loader compares besides the sizes (_other_source)."""
    d = ckpt + step["copy"]
    try:
        with open(os.path.join(d, step["done"]), errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        return f"{step['done']}: {e.strerror}"

    def size(p):
        try:
            return os.stat(p).st_size
        except OSError:
            return None
    if step.get("format") and (not lines or lines[0] != step["format"]):
        return f"made in another format ({lines[0] if lines else 'an empty manifest'!r}; this version writes {step['format']!r})"
    kv, layers, shards, headers = {}, [], [], {}
    side = side_shas(os.path.join(d, step["done"]))
    for ln in lines:
        w = ln.split()
        if len(w) >= 3 and w[0] == "shard":
            shards.append((w[1], w[2], w[4] if len(w) >= 5 else side.get(w[1])))
            headers[w[1]] = w[3] if len(w) >= 4 else None
        elif len(w) >= 3 and w[0] == "layer":
            layers.append(w[2])
        elif len(w) >= 2:
            kv.setdefault(w[0], w[1:])
    try:
        for name, n, was in shards:
            if size(os.path.join(ckpt, name)) != int(n):
                return f"made from another {name} than this checkpoint's (its size)"
            now = content_sha256(ckpt, name) if was else None
            if now and now != was:
                return f"made from another {name} than this checkpoint's (its contents: sha256 {now[:12]}, the copy's {was[:12]})"
        why = _other_source(ckpt, kv["config_crc32c"][0], headers) if metal else None
        if why:
            return why
        kind, total, want = lines[0].split()[0], kv.get("total", []), {}
        if kind in ("stbl-f12", "stbl-f11"):  # an exception 2 bytes in f12's list, 1 in F11's
            e, xb = int(kv["experts"][0]), int(kv["expert_bytes"][0])
            want = {**{f: e * xb for f in layers}, "exc.bin": (2 if kind == "stbl-f12" else 1) * int(total[2]),
                    "index.bin": len(layers) * e * int(kv["blocks"][0]) * 16}
        elif kind in ("stbl-ent", "stbl-entx"):
            e, st = int(kv["experts"][0]), int(kv["expert_stride"][0])
            want = {**{f: e * st for f in layers}, "index.bin": len(layers) * e * int(kv["pieces"][0]) * 16,
                    "tables.bin": len(layers) * int(kv["segs"][0]) * 16}
        elif kind == "stbl-f12res" or (metal and kind == "stbl-f11res"):
            want = {"res.bin": int(total[2])}
    except (KeyError, IndexError, ValueError):
        return f"{step['done']} unreadable"
    for f, n in want.items():
        got = size(os.path.join(d, f))
        if got != n:
            return f"{f} {'missing' if got is None else f'is {got} bytes, its manifest says {n}'}"
    return None


def copy_state(step, ckpt, *, metal=False):
    """("done" | "to do" | "stale", why)."""
    if "check" in step:
        import subprocess
        r = subprocess.run(_fill(step["check"], ckpt), capture_output=True, text=True, env=_child_env())
        return ("done", "") if r.returncode == 0 else ("to do", ((r.stdout + r.stderr).strip().splitlines() or [""])[0])
    if not os.path.isfile(os.path.join(ckpt + step["copy"], step["done"])):
        return "to do", ""
    why = _stale(step, ckpt, metal=metal)
    return ("stale", why) if why else ("done", "")


def copies_state(ckpt, steps, *, metal=False):
    """[(step, state, why)], state "done", "to do", "stale" or "not needed" (an intermediate copy whose later step is done)."""
    st = {s["name"]: copy_state(s, ckpt, metal=metal) for s in steps}
    if metal:
        for s in steps:
            # convert.py removes its binding only after post-conversion verification.
            if st[s["name"]][0] == "done" and os.path.lexists(os.path.join(ckpt + s["copy"], METAL_PENDING)):
                st[s["name"]] = "to do", "verification pending"
    return [(s, "not needed", "") if st.get(s.get("until"), ("",))[0] == "done" else (s, *st[s["name"]]) for s in steps]


def older_copy(step, ckpt):
    """The first of step's older copies beside the checkpoint that is made and fits (what the engine reads while step's own copy
    is not made); None when there is none."""
    return next((o for o in step.get("older", []) if copy_state(o, ckpt)[0] == "done"), None)


def meanwhile(ckpt, steps):
    """What a load reads in place of the copies of steps (not made; intermediate ones aside): their older copies where those are
    made, else the checkpoint's own weights."""
    steps = [s for s in steps if not s.get("until")]
    old = [o for o in (older_copy(s, ckpt) for s in steps) if o]
    if not old:
        return "the checkpoint's own weights"
    return (f"the older cop{'y' if len(old) == 1 else 'ies'} {', '.join(ckpt + o['copy'] for o in old)}"
            + ("" if len(old) == len(steps) else " and the checkpoint's own weights"))


def disk_bytes(path):
    """What the files under path take on the drive (the blocks allocated, as du counts a sparse file)."""
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_blocks * 512
            except OSError:
                pass
    return n


def space_gb(todo):
    """(free space needed, what the copies take): each converter's requirement when it starts, after the copies before it."""
    need = made = 0.0
    for s in todo:
        need, made = max(need, made + s["need_gb"]), made + s["gb"]
    return need, made


def again(sub, model, revision):
    import shlex
    return " ".join(["stblarge", sub, *([shlex.quote(model)] if model else []), *(["--revision", shlex.quote(revision)] if revision else [])])


STALE_HINT = "this is an old or incomplete copy: move that directory away (or delete it), and stblarge convert makes it again"


def blocked(ckpt, todo, free, model, revision, writable=lambda p: os.access(p, os.W_OK)):
    """Why the copies todo cannot be made now, what makes them, and the GB short: (why, how, short or None); None when they can.
    free: the GB free beside the checkpoint; writable: the test of a directory (their parent, and those of them already begun)."""
    where = os.path.dirname(ckpt)
    ro = next((p for p in [where, *(ckpt + s["copy"] for s in todo if os.path.isdir(ckpt + s["copy"]))] if not writable(p)), None)
    if ro:
        return (f"{ro} cannot be written here", "make it writable and run the same command again (it makes them first), or make "
                f"them where it can be written ({again('convert', model, revision)}; for a directory mounted into a container, on the "
                "host) and give the engine those copies beside the checkpoint", None)
    need, _ = space_gb(todo)
    have = sum(disk_bytes(ckpt + s["copy"]) for s in todo) / 1e9
    if free < need - have:
        short = max(math.ceil(need - have - free - 1e-3), 1)  # whole GB, up (not up past a MB's rounding of the free space)
        return (f"making {_copies(todo)} needs about {need - have:.0f} GB free in {where}, with the 100 GB the converters keep free, and "
                f"{free:.0f} GB is: about {short} GB short", f"free about {short} GB there, then run the same command again: it makes "
                f"them first ({again('convert', model, revision)} makes them ahead of time)", short)
    return None


def switch_off(steps):
    """The copies of steps not opened by this load: each switch set to 0 (the engine's off, core/derived_store.cu's on())."""
    for s in steps:
        for v in _switches(s):
            os.environ[v] = "0"


def _off(step):
    """The step's switches set to 0 here (the copy turned off); STBL_CONVERT when that turned all of them off (switches.py)."""
    if _switches(step) and os.environ.get("STBL_CONVERT") == "0":
        return ["STBL_CONVERT"]
    return [v for v in _switches(step) if os.environ.get(v) == "0"]


def _copies(steps):
    names = [s["name"] for s in steps]
    return f"the {', '.join(names)} cop{'y' if len(names) == 1 else 'ies'}"


def _shared(state, step):
    """Another step of the recipe writes into step's directory too (kc10's index in the x64 copy's)."""
    return any(s is not step and s["copy"] == step["copy"] for s, _, _ in state)


def progress(ckpt, todo):
    """What is written so far of the copies todo (another process making them): "f11 about 12.3 of 46.8 GB written"."""
    return ", ".join(f"{s['name']} about {disk_bytes(ckpt + s['copy']) / 1e9:.1f} of {s['gb']:.1f} GB written" for s in todo
                     if os.path.isdir(ckpt + s["copy"]) and not any(x is not s and x["copy"] == s["copy"] for x in todo))


def unread_steps(ckpt, state, busy=None):
    """The recipe's steps a load does not read: not made, stale, or switched off (and, while another process makes the copies,
    those in a directory it writes)."""
    dirs = {s["copy"] for s, st, _ in state if st == "to do"} if busy is not None else set()
    return [s for s, st, _ in state if st != "not needed" and (_off(s) or st in ("to do", "stale") and not _elsewhere(s) or s["copy"] in dirs)]


def slow_reasons(ckpt, state, free, model, revision, busy=None, writable=lambda p: os.access(p, os.W_OK), *, metal=False):
    """Why a load does not read every copy of the recipe, each with what lets it read them: [(why, how)]; [] when it reads them
    all. state: copies_state's; free: the GB free beside the checkpoint; busy: progress's line when another stblarge holds the
    checkpoint's lock. One reason a line: a switch set to 0, a stale copy, another process making them, a directory that cannot
    be written, too little free space, and a conversion that stopped part of the way (said with the reason that keeps it from
    going on)."""
    conv, out = again("convert", model, revision), []
    if metal:
        for s, _, _ in state:
            for v, _ in _elsewhere(s):
                out.append((f"{v} overrides the required {s['copy']} store", f"unset {v} or set it to 1"))
        if out:
            return out
    off = {}
    for s, st, _ in state:
        if st != "not needed":
            for v in _off(s):
                off.setdefault(v, []).append((s, st))
    for v, ss in off.items():
        left = [s for s, st in ss if st != "done"]
        out.append((f"{v}=0 is set here, which turns off {_copies(s for s, _ in ss)}", f"leave out {v}" + (
            f" and run the same command again: it makes {'it' if len(left) == 1 else 'them'} first" if left else "")))
    stale = [(s, why) for s, st, why in state if st == "stale" and not _elsewhere(s)]
    todo = [s for s, st, _ in state if st == "to do" and not _elsewhere(s)]
    for s, why in stale:
        out.append((f"{ckpt}{s['copy']} ({s['name']}) does not fit this checkpoint or this version: {why}",
                    "move that directory away or delete it (stblarge leaves it as it is), then run the same command again: it makes it "
                    f"again{' with the copies not made yet' if todo else ''} ({conv} makes them ahead of time)"))
    if todo and not stale:
        if busy is not None:
            out.append(("another stblarge is making them now" + (f" ({busy})" if busy else ""),
                        "when it has finished, run the same command again"))
        else:
            # A Metal store awaiting verification already occupies its full output space.
            writing = [s for s in todo if not metal or not os.path.isfile(os.path.join(ckpt + s["copy"], s["done"]))]
            no = writing and blocked(ckpt, writing, free, model, revision, writable)
            if no:
                out.append(no[:2])
    held = bool(out) and busy is None  # a stopped conversion goes on once nothing holds it back
    for s, st, _ in state:
        if st == "to do" and (held and s in todo or _off(s)) and not _shared(state, s) and os.path.isdir(ckpt + s["copy"]):
            got = disk_bytes(ckpt + s["copy"]) / 1e9
            out.append((f"{s['name']} is partly made (about {got:.1f} of {s['gb']:.1f} GB): its conversion stopped",
                        ("without " + ", ".join(_off(s)) + ", the same command goes on from there" if _off(s)
                         else "once the above is dealt with, the same command goes on from there")))
    return out


def warn_copies(path, model, revision, reasons=None, unread=None):
    """Before a load: a box on stderr naming each copy of the model's recipe that this load does not read (unread; by default
    those not made or stale) and what it reads instead (an older copy made in its place, or the checkpoint's own weights), then
    each reason with what lets it read them (slow_reasons; by default the command that makes them)."""
    import model_registry
    steps = model_registry.entry(model_registry.model_type(path), path).get("convert") or []
    ckpt = os.path.abspath(path).rstrip("/")
    state = copies_state(ckpt, steps)
    if unread is None:
        unread = [s for s, st, _ in state if st in ("to do", "stale") and not _elsewhere(s)]
    why = {s["name"]: w for s, st, w in state if st == "stale"}
    bad = [s for s in unread if not s.get("until")]
    if bad:
        bar = "!" * 100
        print("\n".join([bar, "stblarge: this run is slower than with the converted copies.",
                         "This model has copies that make it faster, and these are not read this time:",
                         *[f"  {ckpt}{s['copy']} ({s['name']})" + (f": {why[s['name']]}; {STALE_HINT}" if s["name"] in why and not reasons
                                                                 else "") for s in bad],
                         f"It runs from {meanwhile(ckpt, unread)} instead, more slowly."
                         + (" Why, and what lets it read them:" if reasons else " To make the copies (once):"),
                         *([f"  - {w}. To run with them, {h}." for w, h in reasons] if reasons else [f"  {again('convert', model, revision)}"]),
                         bar]), file=sys.stderr, flush=True)


def convert_model(argv):
    import model_registry
    ap = argparse.ArgumentParser(prog="stblarge convert", description="Makes every copy the model's recipe (stbl/models/<model_type>/"
                                 "model.json, \"convert\") lists, beside the checkpoint, where stblarge run finds them. A copy "
                                 "already made is skipped; a step that stopped goes on from where it stopped. (stblarge run and "
                                 "serve make the missing ones themselves; this makes them ahead of time.)")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id (as stblarge run takes it)")
    ap.add_argument("--revision")
    a = ap.parse_args(argv)

    def say(text):
        print(f"stblarge convert: {text}", flush=True)

    t, v = model_registry.by_repo(a.model)
    if backends.SYSTEM == "Darwin" and (t in backends.METAL["models"] or backends.model_type(a.model) in backends.METAL["models"]):
        prepare_metal(a, "convert")
        return
    if t and not v.get("convert"):  # a repo id with nothing to make: no download
        return say(f"{a.model} needs no copies: {again('run', a.model, a.revision)} reads its checkpoint as is")
    if t:  # a repo id: what the copies will need, before a download
        need, made = space_gb(v["convert"])
        temp = sum(s["gb"] for s in v["convert"] if s.get("until"))  # intermediate copies, deletable afterwards
        say(f"{a.model}: its copies take about {made - temp:.0f} GB beside the download"
            + (f" (and an intermediate copy of about {temp:.0f} GB that can be deleted afterwards)" if temp else "")
            + f" and need about {need:.0f} GB free while they are made")
    path, _ = resolve(a.model, a.revision, sub="convert")
    import run
    t = model_registry.model_type(run.use_model(path))  # a directory without config.json: the same hint as run and serve
    steps = model_registry.entry(t, path).get("convert")
    if not steps:
        return say(f"{t} needs no copies: {again('run', a.model, a.revision)} reads its checkpoint as is")
    ckpt = os.path.abspath(path).rstrip("/")
    take_lock(ckpt, "convert", a.model, a.revision)  # held until the process ends
    state = copies_state(ckpt, steps)
    for s, st, why in state:
        say(f"{s['name']} ({ckpt}{s['copy']}): {st}" + (f": {why}" if st == "stale" else ""))
    stale = [(s, why) for s, st, why in state if st == "stale"]
    if stale:
        for s, why in stale:
            say(f"{ckpt}{s['copy']}: {STALE_HINT}")
        sys.exit(9)
    seen = set()
    for s, _, _ in state:
        for v, val in _elsewhere(s):
            if v not in seen:
                seen.add(v)
                say(f"{v}={val} is set here: with it the engine does not read the {s['name']} copy made beside the checkpoint")
    todo = [s for s, st, _ in state if st == "to do"]
    if todo:  # free space: the converters' requirements, less what is already written of the copies still to make
        kept = {ckpt + s["copy"] for s, st, _ in state if st != "to do"}
        have = sum(disk_bytes(d) for d in {ckpt + s["copy"] for s in todo} - kept) / 1e9
        need, made = space_gb(todo)
        free = free_gb(os.path.dirname(ckpt))
        if free < need - have:
            say(f"needs about {need - have:.0f} GB free in {os.path.dirname(ckpt)} (the copies still to make take about "
                f"{max(made - have, 0):.0f} GB, and the converters keep 100 GB free); {free:.0f} GB is free")
            sys.exit(3)
        say(f"{free:.0f} GB free, about {max(need - have, 0):.0f} GB needed")
        make_copies(ckpt, todo, a.model, a.revision, "convert", quiet=sys.stderr.isatty())
    shown = set()
    for s, st, _ in copies_state(ckpt, steps):
        d = ckpt + s["copy"]
        if d in shown or not os.path.isdir(d):
            continue
        shown.add(d)
        size = f"{disk_bytes(d) / 1e9:.1f} GB"
        if st == "not needed":
            later = next(x for x in steps if x["name"] == s["until"])
            say(f"{d}: {size}; no longer read (the engine reads {ckpt}{later['copy']}): it can be deleted")
        else:
            say(f"{d}: {size}")
    say(f"all copies made: {again('run', a.model, a.revision)}")


def setup(cmd):
    """Before a command fetches or opens anything, and before any thread: downloads without Hugging Face's xet transfer unless
    HF_HUB_DISABLE_XET is set (huggingface_hub reads it when it is imported), the engine's switches under the names it reads
    (switches.py), and, for a command that opens the engine library, the process kept out of swap (run.noswap) and the locked-memory
    soft limit raised to the hard one (run.raise_memlock)."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import switches
    switches.apply()
    if cmd not in ("list", "doctor"):  # doctor reports the limits as they are
        import run
        run.noswap()
        run.raise_memlock()


def main():
    cmds = {"serve": serve, "run": chat, "list": list_models, "convert": convert_model, "f12-convert": lambda a: convert("f12", a),
            "doctor": lambda a: sys.exit(__import__("doctor").main(a)),
            "f11-convert": lambda a: convert("f11", a),
            "ent-convert": lambda a: convert("ent", a), "entx-convert": entx_convert}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        if len(sys.argv) > 1 and sys.argv[1] not in ("-h", "--help"):
            print(f"stblarge: no command {sys.argv[1]!r}: the commands are {', '.join(cmds)}", file=sys.stderr)
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    setup(sys.argv[1])
    try:
        cmds[sys.argv[1]](sys.argv[2:])
    except KeyboardInterrupt:  # Ctrl+C outside the places that say more (a chat, a load): no traceback
        print(file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
