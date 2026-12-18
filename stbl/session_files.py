"""A conversation's engine state on disk, for the terminal chat's /save and /load and serve's POST /slots/{id}?action=save /
restore (llama.cpp server's slot save / restore). A save is two files beside each other: <name>.json (the conversation and its
session's tokens) and <name>.state (the engine state, stbl_state_save's bytes). A state is read back only by the same engine build
(lib md5) and model; otherwise the record alone is read (the conversation is then prefilled again)."""

import hashlib
import json
import os
import re
import time
from array import array

import numpy as np

FORMAT = "stblarge-chat 1"
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # no path separator, no leading dot
SHA_RX = re.compile(r"[0-9a-f]{64}")
# engine switches that do not change what a saved state holds: where the engine's files go and how much memory the expert cache
# leaves (serve sets them itself); every other STBL_* variable is part of a state's fingerprint
NOT_STATE = ("STBL_STATE_DIR", "STBL_CACHE_RESERVE_GIB", "STBL_CACHE_HEADROOM_GIB", "STBL_CACHE_MAX_GIB", "STBL_OFFICIAL")


def content_id(ckpt, name):
    """A checkpoint file's identity without reading it (as core/content_id.h): the sha256 its Hugging Face blob link or the note
    of `hf download --local-dir` names (that note only while the file is not newer than it), else its size and modification time."""
    path = os.path.join(ckpt, name)
    try:
        b = os.path.basename(os.readlink(path))
        if SHA_RX.fullmatch(b):
            return b
    except OSError:
        pass
    try:
        lines = open(os.path.join(ckpt, ".cache", "huggingface", "download", name + ".metadata")).read().splitlines()
        if len(lines) >= 3 and SHA_RX.fullmatch(lines[1].strip()) and os.stat(path).st_mtime - 1 <= float(lines[2]):
            return lines[1].strip()
    except (OSError, ValueError):
        pass
    try:
        st = os.stat(path)
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "missing"


def fingerprint(ckpt, env):
    """(hex, detail): what a saved state depends on besides the engine build and the tokens: the checkpoint's weights and config
    (each .safetensors / .json file's content_id) and the engine switches set (env's STBL_* but NOT_STATE)."""
    files = sorted(f for f in os.listdir(ckpt) if f.endswith((".safetensors", ".json")))
    detail = {"weights": {f: content_id(ckpt, f) for f in files},
              "switches": {k: v for k, v in sorted(env.items()) if k.startswith("STBL_") and k not in NOT_STATE}}
    return hashlib.sha256(json.dumps(detail, sort_keys=True).encode()).hexdigest(), detail


def durable_write(path, data):
    """data (bytes, or a contiguous numpy array) to path through path.part: the file synced, renamed, then its directory synced, so
    that after a power loss or a kernel crash path is the old file or the whole new one, not a renamed file whose data never
    reached the disk. Returns data's sha256 (hex). For the files kept across restarts: prefix snapshots and /slots saves."""
    mv = memoryview(data).cast("B")
    digest = hashlib.sha256(mv).hexdigest()
    with open(path + ".part", "wb") as f:
        f.write(mv)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".part", path)
    fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest


def sha256_of(buf):
    return hashlib.sha256(memoryview(buf).cast("B")).hexdigest()


def old_prefixes(root, model, fp, lib_md5):
    """The prefix snapshot directories under root (their owner.json written by save_prefixes) of this model and fingerprint saved by
    another engine build: their states this build cannot load. A directory without owner.json (the layout before it) or of another
    model or fingerprint is not one. [(directory name, its snapshot files, their bytes)]."""
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for d in names:
        dd = os.path.join(root, d)
        try:
            own = json.load(open(os.path.join(dd, "owner.json")))
        except (OSError, ValueError):
            continue
        if own.get("model") != model or own.get("fp") != fp or own.get("lib_md5") == lib_md5:
            continue
        bins = [f for f in os.listdir(dd) if f.endswith(".bin")]
        out.append((d, len(bins), sum(os.path.getsize(os.path.join(dd, f)) for f in bins)))
    return out


def remove_snapshot(path):
    """A prefix snapshot file of this build that cannot be used (no checksum, or one it does not match): a cache file, removed."""
    try:
        os.remove(path)
    except OSError:
        pass


def prune_prefixes(root, model, fp, lib_md5):
    """Removes old_prefixes' directories: only their *.bin, *.part and owner.json files, then the directory once empty. Returns the
    directories removed."""
    out = []
    for d, _, _ in old_prefixes(root, model, fp, lib_md5):
        dd = os.path.join(root, d)
        for f in os.listdir(dd):
            if f.endswith((".bin", ".part")) or f == "owner.json":
                os.remove(os.path.join(dd, f))
        try:
            os.rmdir(dd)
        except OSError:
            pass
        out.append(d)
    return out


class Spill:
    """Sessions past the memory budget on disk instead of dropped (serve --session-disk-gib): a session's state is written to
    <dir>/<n>.state and read back (then removed) when the conversation goes on; at most `budget` bytes on disk, the least recently
    used session past it dropped as before. A history-end checkpoint larger than the whole memory budget is kept there too
    (put_ckpt). dir is this process's own (<state dir>/sessions/<pid>); at start the directories of
    processes no longer running are emptied (their *.state files) and removed; cleared: (states removed, their bytes), for the
    line serve prints."""

    def __init__(self, root, budget):
        self.dir, self.budget, self.used, self.n = os.path.join(root, str(os.getpid())), budget, 0, 0
        self.counts = {"spilled": 0, "spill_loads": 0, "spill_lost": 0}
        self.cleared = [0, 0]
        for d in os.listdir(root) if os.path.isdir(root) else []:
            if d.isdigit() and (int(d) == os.getpid() or not alive(int(d))):
                for f in os.listdir(os.path.join(root, d)):
                    if f.endswith((".state", ".part")):
                        p = os.path.join(root, d, f)
                        self.cleared[0] += f.endswith(".state")
                        self.cleared[1] += os.path.getsize(p)
                        os.remove(p)
                try:
                    os.rmdir(os.path.join(root, d))
                except OSError:
                    pass
        os.makedirs(self.dir, exist_ok=True)

    def put(self, sess):
        """sess.state to disk (sess.disk = (path, bytes)); False when it cannot be written (then dropped as before)."""
        self.n += 1
        path = os.path.join(self.dir, f"{self.n}.state")
        try:
            sess.state.tofile(path + ".part")
            os.replace(path + ".part", path)
        except OSError:
            return False
        sess.disk = (path, int(sess.state.nbytes))
        self.used += sess.disk[1]
        self.counts["spilled"] += 1
        return True

    def take(self, sess):
        """sess's state read back (its file removed), or None when it is gone or of another size."""
        path, nbytes = sess.disk
        try:
            buf = np.fromfile(path, np.uint8)
        except OSError:
            buf = None
        self.forget(sess)  # (removes the file)
        if buf is None or buf.nbytes != nbytes:
            self.counts["spill_lost"] += 1
            return None
        self.counts["spill_loads"] += 1
        return buf

    def forget(self, sess):
        """sess's file no longer counted (and removed when it is still there)."""
        if getattr(sess, "disk", None):
            path, nbytes = sess.disk
            sess.disk, self.used = None, self.used - nbytes
            try:
                os.remove(path)
            except OSError:
                pass

    def put_ckpt(self, sess, nbytes, save):
        """sess's history-end checkpoint of nbytes on disk instead of in memory: save(buffer) writes it straight into <dir>/<n>.state
        through a file mapping (page cache written back to the file, not the process's memory), its pages then dropped; sess.ckpt
        becomes an OnDisk. False when it does not fit the disk budget or cannot be written."""
        if self.used + nbytes > self.budget:
            return False
        self.n += 1
        path = os.path.join(self.dir, f"{self.n}.state")
        try:
            mm = np.memmap(path + ".part", np.uint8, "w+", shape=(nbytes,))
            save(mm)
            mm.flush()
            del mm
            drop_pages(path + ".part", sync=True)
            os.replace(path + ".part", path)
        except BaseException as e:
            try:
                os.remove(path + ".part")
            except OSError:
                pass
            if isinstance(e, OSError):
                return False
            raise
        sess.ckpt = OnDisk(path, nbytes)
        self.used += nbytes
        self.counts["ckpts_on_disk"] = self.counts.get("ckpts_on_disk", 0) + 1
        return True

    def drop_ckpt(self, sess):
        """sess's checkpoint file (put_ckpt) no longer counted and removed, sess.ckpt None; nothing for a checkpoint in memory."""
        if isinstance(getattr(sess, "ckpt", None), OnDisk):
            self.used -= sess.ckpt.nbytes
            try:
                os.remove(sess.ckpt.path)
            except OSError:
                pass
            sess.ckpt = None


class OnDisk:
    """A session's checkpoint in a file (Spill.put_ckpt): path and nbytes; Engine.load_state maps it for the one call."""

    def __init__(self, path, nbytes):
        self.path, self.nbytes = path, nbytes


def drop_pages(path, sync=False):
    """path's pages out of the page cache (written to the disk first with sync): a state file of gigabytes, read or written once,
    is not left to push the engine's own memory out; nothing on a system without posix_fadvise."""
    if not hasattr(os, "posix_fadvise"):
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        if sync:
            os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def path_of(d, name):
    """The base path of save `name` in directory d; ValueError for a name that is not one plain file name inside d."""
    if not NAME_RX.fullmatch(name or ""):
        raise ValueError(f"invalid file name {name!r} (letters, digits, '.', '_', '-'; at most 64, not starting with '.')")
    base = os.path.join(os.path.realpath(d), name)
    if os.path.dirname(os.path.realpath(base + ".json")) != os.path.realpath(d):
        raise ValueError(f"invalid file name {name!r}")
    return base


def save(eng, sess, base, record):
    """Writes the record (a dict: what the caller keeps, e.g. its messages and settings) and, when sess has an engine state (it is
    the engine's or saved in memory), that state and the session's tokens. Returns (tokens saved, state bytes written)."""
    os.makedirs(os.path.dirname(base), exist_ok=True)
    data = {"format": FORMAT, "model": os.path.abspath(eng.ckpt_path), "lib_md5": eng.lib_md5, "fp": getattr(eng, "fp", None), "ctx": eng.ctx,
            "time": time.time(), **record}
    n, nbytes = 0, 0
    if sess is not None and sess.turns and (eng.cur is sess or sess.state is not None):
        buf = eng.save_state() if eng.cur is sess else sess.state
        digest = durable_write(base + ".state", buf)
        data["session"] = {"msgs": sess.msgs, "tools": sess.tools, "think": sess.think, "pending": list(sess.pending),
                           "hist": list(sess.hist), "state_bytes": int(buf.nbytes), "state_sha256": digest}
        if getattr(sess, "imgs", None):  # the images among its tokens (their positions: the state holds none)
            data["session"]["imgs"] = [[s, n, key, list(grid)] for s, n, key, grid in sess.imgs]
        n, nbytes = len(sess.hist), int(buf.nbytes)
    durable_write(base + ".json", json.dumps(data, ensure_ascii=False).encode())
    return n, nbytes


def load(eng, base, Session, sid):
    """(record, session or None, why not): the saved record; with its state readable by this engine, a Session `sid` holding it
    (put in eng's store: the conversation goes on from there). OSError / ValueError when there is no such save or it is not one."""
    with open(base + ".json") as f:
        data = json.load(f)
    if data.get("format") != FORMAT:
        raise ValueError("not a session file of this version")
    if data["model"] != os.path.abspath(eng.ckpt_path):
        raise ValueError(f"it was saved with {os.path.basename(str(data['model']).rstrip('/'))}, not this model: restore it where that "
                         "model is served")
    ses = data.get("session")
    if not ses:
        return data, None, "no engine state saved"
    if data["lib_md5"] != eng.lib_md5:
        return data, None, "saved by another engine build"
    if data.get("fp") != getattr(eng, "fp", None):
        return data, None, "saved with other weights or engine switches"
    buf = np.fromfile(base + ".state", np.uint8) if os.path.isfile(base + ".state") else None
    if buf is None or buf.nbytes != ses["state_bytes"]:
        return data, None, "its state file is missing or of another size"
    if "state_sha256" in ses and sha256_of(buf) != ses["state_sha256"]:  # (a save made before the checksum: read as it is; the caller says so)
        return data, None, "its state file does not match its checksum"
    if len(ses["hist"]) >= eng.max_len():
        return data, None, "longer than this server's context"
    eng.drop(sid)  # only now: a save that cannot be restored leaves the conversation sid as it was
    sess = eng.store.put(Session(sid))
    sess.msgs, sess.tools, sess.think = ses["msgs"], ses["tools"], ses["think"]
    sess.pending, sess.hist, sess.state, sess.turns = list(ses["pending"]), array("i", ses["hist"]), buf, 1
    sess.imgs = [(int(s), int(n), str(key), tuple(int(v) for v in grid)) for s, n, key, grid in ses.get("imgs", [])]
    return data, sess, None
