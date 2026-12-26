"""A conversation's engine state on disk, for the terminal chat's /save and /load and serve's POST /slots/{id}?action=save /
restore (llama.cpp server's slot save / restore). A save is two files beside each other: <name>.json (the conversation and its
session's tokens) and <name>.state (the engine state, stbl_state_save's bytes). A state is read back only by the same engine build
(lib md5) and model; otherwise the record alone is read (the conversation is then prefilled again)."""

import errno
import hashlib
import json
import mmap
import os
import re
import sys
import tempfile
import time
from array import array
from contextlib import contextmanager

import numpy as np

FORMAT = "stblarge-chat 1"
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # no path separator, no leading dot
SHA_RX = re.compile(r"[0-9a-f]{64}")
# Storage, expert cache headroom and diagnostics do not affect state. Metal serializes the same logical keys
# and values for every hot window and trace range.
NOT_STATE = ("STBL_STATE_DIR", "STBL_CACHE_RESERVE_GIB", "STBL_CACHE_HEADROOM_GIB", "STBL_CACHE_MAX_GIB", "STBL_OFFICIAL",
             "STBL_METAL_KV_HOT", "STBL_METAL_KV_DIR", "STBL_METAL_KV_TRACE", "STBL_METAL_KV_TRACE_BEGIN", "STBL_METAL_KV_TRACE_END")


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
    with memoryview(data).cast("B") as mv:
        digest = hashlib.sha256(mv).hexdigest()
        with open(path + ".part", "wb") as f:
            f.write(mv)
            f.flush()
            os.fsync(f.fileno())
    os.replace(path + ".part", path)
    sync_directory(path)
    return digest


def sync_directory(path):
    fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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


def reserve_state(fd, size):
    """Back every page before a native store. Extending a sparse file alone can turn ENOSPC into SIGBUS."""
    if not 0 < size <= sys.maxsize:
        raise OSError(f"invalid engine state size {size}")
    if hasattr(os, "posix_fallocate"):
        os.posix_fallocate(fd, 0, size)
    elif sys.platform == "darwin":
        import fcntl
        import struct
        # Darwin <sys/fcntl.h>, fstore_t: allocate the entire range starting at the physical EOF of this new file.
        F_PREALLOCATE, F_ALLOCATEALL, F_PEOFPOSMODE = 42, 4, 3
        request = struct.Struct("=Iiqqq")
        result = fcntl.fcntl(fd, F_PREALLOCATE, request.pack(F_ALLOCATEALL, F_PEOFPOSMODE, 0, size, 0))
        if request.unpack(result)[-1] < size:
            raise OSError(errno.ENOSPC, "incomplete state file reservation")
        os.ftruncate(fd, size)
    else:
        raise OSError("safe state file preallocation is unavailable")
    st = os.fstat(fd)
    if st.st_size != size or getattr(st, "st_blocks", 0) * 512 < size:
        raise OSError(errno.ENOSPC, "incomplete state file reservation")


def write_mapped(f, size, save, checksum=False):
    """The mapping is valid only for the duration of the synchronous transfer."""
    fd = f.fileno()
    reserve_state(fd, size)
    with mmap.mmap(fd, size, access=mmap.ACCESS_WRITE) as buf:
        save(buf)
        digest = sha256_of(buf) if checksum else None
        buf.flush()
    os.fsync(fd)
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    return digest


@contextmanager
def mapped_state(disk):
    """Only this process's own spill files are mapped. A named save can be truncated by its owner during a read."""
    path, size = disk
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size != size:
            raise OSError("state file is of another size")
        with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_READ) as buf:
            yield buf


class Spill:
    """Sessions past the memory budget on disk instead of dropped (serve --session-disk-gib): a session's checkpoint and its state are
    each written to a <dir>/<n>.state, and the one the conversation goes on from is read back (then both are removed); at most
    `budget` bytes on disk: past it the checkpoints go first, then the least recently used session (Sessions.to_disk). dir is
    this process's own (<state dir>/sessions/<pid>); at start the directories of processes no longer running are emptied (their
    *.state files) and removed; cleared: (states removed, their bytes), for the line serve prints."""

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

    def put_mapped(self, size, save):
        """A state written by save(buffer) straight to its file: its (path, bytes), charged only once it is complete. The file is not
        kept open: many short conversations would take the descriptors (256 by default on macOS) that connections need."""
        if size > self.budget - self.used:
            raise OSError(f"--session-disk-gib has {self.budget - self.used} bytes free for a {size}-byte state")
        self.n += 1
        path = os.path.join(self.dir, f"{self.n}.state")
        with open(path, "x+b") as f:
            try:
                write_mapped(f, size, save)
            except BaseException:
                os.remove(path)
                raise
        self.used += size
        self.counts["spilled"] += 1
        return path, size

    def put(self, buf):
        """A state to disk: its (path, bytes), or None when it cannot be written. On the drive when this returns, and out of the page
        cache: what the caller lets go of is free memory, not pages still to be written."""
        self.n += 1
        path = os.path.join(self.dir, f"{self.n}.state")
        try:
            with open(path + ".part", "wb") as f:
                buf.tofile(f)
                f.flush()
                os.fsync(f.fileno())
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.replace(path + ".part", path)
        except OSError:
            try:
                os.remove(path + ".part")
            except OSError:
                pass
            return None
        self.used += int(buf.nbytes)
        self.counts["spilled"] += 1
        return path, int(buf.nbytes)

    def take(self, sess, at_checkpoint=False):
        """sess's state (its checkpoint's) read back, both its files removed, or None when it is gone or of another size."""
        path, nbytes = sess.ckpt_disk if at_checkpoint else sess.disk
        try:
            buf = np.fromfile(path, np.uint8)
        except OSError:
            buf = None
        self.forget(sess)  # (removes the files)
        if buf is None or buf.nbytes != nbytes:
            self.counts["spill_lost"] += 1
            return None
        self.counts["spill_loads"] += 1
        return buf

    def forget(self, sess, which=("disk", "ckpt_disk")):
        """sess's files no longer counted (and removed when they are still there)."""
        for k in which:
            if getattr(sess, k, None):
                path, nbytes = getattr(sess, k)
                setattr(sess, k, None)
                self.used -= nbytes
                try:
                    os.remove(path)
                except OSError:
                    pass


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
    if not getattr(eng, "tiered_kv", False):
        return save_files(eng, sess, base, record)
    # Finish both writes before publishing either file. A failed allocation or metadata write keeps the previous save.
    with tempfile.TemporaryDirectory(dir=os.path.dirname(base)) as tmp:
        stage, old, state = os.path.join(tmp, "new"), os.path.join(tmp, "old.state"), base + ".state"
        n, size = save_files(eng, sess, stage, record)
        try:
            if size:
                if os.path.lexists(state):
                    os.replace(state, old)
                os.replace(stage + ".state", state)
            os.replace(stage + ".json", base + ".json")
        except BaseException:  # an interrupt too: the previous state must leave tmp before tmp is removed
            if os.path.exists(stage + ".json"):
                if os.path.lexists(old):
                    os.replace(old, state)
                elif size and not os.path.exists(stage + ".state"):
                    os.remove(state)
            raise
        sync_directory(base)
        return n, size


def save_files(eng, sess, base, record):
    data = {"format": FORMAT, "model": os.path.abspath(eng.ckpt_path), "lib_md5": eng.lib_md5, "fp": getattr(eng, "fp", None), "ctx": eng.ctx,
            "time": time.time(), **record}
    n, nbytes = 0, 0
    tiered = getattr(eng, "tiered_kv", False)
    if sess is not None and sess.turns and (eng.cur is sess or sess.state is not None or (tiered and sess.disk)):
        if tiered and eng.cur is sess:
            # This is the requested output itself, independent of the idle-session spill quota.
            nbytes = eng.lib.stbl_state_size(eng.m) or eng.check(-1)  # 0: the engine failed, and stbl_error says why
            with open(base + ".state", "x+b") as f:
                digest = write_mapped(f, nbytes, eng.save_state, checksum=True)
        elif tiered and sess.disk:
            with mapped_state(sess.disk) as buf:
                digest, nbytes = durable_write(base + ".state", buf), len(buf)
        else:
            buf = eng.save_state() if eng.cur is sess else sess.state
            digest, nbytes = durable_write(base + ".state", buf), int(buf.nbytes)
        data["session"] = {"msgs": sess.msgs, "tools": sess.tools, "think": sess.think, "pending": list(sess.pending),
                           "hist": list(sess.hist), "state_bytes": nbytes, "state_sha256": digest}
        if getattr(sess, "imgs", None):  # the images among its tokens (their positions: the state holds none)
            data["session"]["imgs"] = [[s, n, key, list(grid)] for s, n, key, grid in sess.imgs]
        n = len(sess.hist)
    durable_write(base + ".json", json.dumps(data, ensure_ascii=False).encode())
    return n, nbytes


def restore_tiered(eng, sess, path, ses):
    """Validate a stable copy before replacing the destination session. Never map a user-controlled path."""
    wrong_size = "its state file is missing or of another size"
    if not os.path.isfile(path):
        return wrong_size
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if not size or size != ses["state_bytes"]:
            return wrong_size

        def read(buf):
            # Keep individual I/O calls below the host's transfer limit even for multi-GiB images.
            with memoryview(buf) as view:
                for start in range(0, size, 1 << 20):
                    with view[start:start + (1 << 20)] as chunk:
                        if f.readinto(chunk) != len(chunk):
                            raise ValueError(wrong_size)
                if f.read(1):
                    raise ValueError(wrong_size)
            if "state_sha256" in ses and sha256_of(buf) != ses["state_sha256"]:
                raise ValueError("its state file does not match its checksum")
        try:
            if size <= eng.store.budget - eng.stored_bytes():
                try:
                    sess.state = np.empty(size, np.uint8)
                except MemoryError:
                    if not eng.store.spill:
                        raise
            if sess.state is not None:
                read(sess.state)
            elif eng.store.spill:
                # Idle sessions make way as for any other state, except the one this save is to replace.
                eng.counters["dropped"] += eng.store.disk_room(size, eng.store.get(sess.sid), True, None)
                sess.disk = eng.store.spill.put_mapped(size, read)
            else:
                return f"{size} bytes exceed the remaining --session-budget-gib and disk spill is disabled"
        except (OSError, MemoryError, OverflowError, ValueError) as e:
            return getattr(e, "strerror", None) or str(e) or "cannot allocate the saved state"
    return None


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
    tiered = getattr(eng, "tiered_kv", False)
    if not tiered:
        buf = np.fromfile(base + ".state", np.uint8) if os.path.isfile(base + ".state") else None
        if buf is None or buf.nbytes != ses["state_bytes"]:
            return data, None, "its state file is missing or of another size"
        if "state_sha256" in ses and sha256_of(buf) != ses["state_sha256"]:  # before the checksum: read as it is
            return data, None, "its state file does not match its checksum"
    if len(ses["hist"]) >= eng.max_len():
        return data, None, "longer than this server's context"
    sess = Session(sid)
    sess.msgs, sess.tools, sess.think = ses["msgs"], ses["tools"], ses["think"]
    sess.pending, sess.hist, sess.turns = list(ses["pending"]), array("i", ses["hist"]), 1
    sess.imgs = [(int(s), int(n), str(key), tuple(int(v) for v in grid)) for s, n, key, grid in ses.get("imgs", [])]
    if tiered:
        if why := restore_tiered(eng, sess, base + ".state", ses):
            return data, None, why
    else:
        sess.state = buf
    eng.drop(sid)  # only now: a save that cannot be restored leaves the conversation sid as it was
    eng.store.put(sess)
    return data, sess, None
