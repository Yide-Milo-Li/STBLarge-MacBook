"""A conversation's engine state on disk, for the terminal chat's /save and /load and serve's POST /slots/{id}?action=save /
restore (llama.cpp server's slot save / restore). A save is two files beside each other: <name>.json (the conversation and its
session's tokens) and <name>.state (the engine state, stbl_state_save's bytes, and after it the state of the session's checkpoint,
where its last prompt's history ends, when it has one: the next prompt goes on from there when it does not start with all of the
session's tokens). A state is read back only by the same engine build (lib md5) and model; otherwise the record alone is read (the
conversation is then prefilled again)."""

import contextlib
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

import numpy as np

import switches

FORMAT = "stblarge-chat 1"
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # no path separator, no leading dot
SHA_RX = re.compile(r"[0-9a-f]{64}")
# engine switches that do not change what a saved state holds: where the engine's files go and how much memory the expert cache
# leaves (serve sets them itself; STBL_VISION and its earlier names: a vision tower's room), and the users' names of switches
# that are there under the engine's (switches.py); every other STBL_* variable is part of a state's fingerprint.
# Metal serializes the same logical keys and values for every KV policy, hot window and trace range.
NOT_STATE = ("STBL_STATE_DIR", "STBL_CACHE_RESERVE_GIB", "STBL_CACHE_HEADROOM_GIB", "STBL_CACHE_MAX_GIB", "STBL_OFFICIAL",
             "STBL_VISION", *switches.VISION_1, *switches.USERS,
             "STBL_METAL_KV_POLICY", "STBL_METAL_KV_HOT", "STBL_METAL_KV_DIR", "STBL_METAL_KV_TRACE",
             "STBL_METAL_KV_TRACE_BEGIN", "STBL_METAL_KV_TRACE_END")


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
    """data to path through path.part: the file synced, renamed, then its directory synced, so that after a power loss or a kernel
    crash path is the old file or the whole new one, not a renamed file whose data never reached the disk. Returns data's sha256
    (hex). For the files kept across restarts: prefix snapshots and /slots saves."""
    digest = write_part(path, data)
    rename_parts(path)
    return digest


def write_part(path, *data, live=None):
    """data (each bytes, a contiguous numpy array, or a file read in blocks), one after the other, to path.part, synced (removed if
    that fails); the sha256 (hex) of the one, or of each of several. live: (size, save) to write the active state first."""
    digests = [hashlib.sha256() for _ in data]
    sums = []
    try:
        with open(path + ".part", "w+b" if live else "wb") as f:
            if live:
                size, save = live
                sums.append(write_mapped(f, size, save, checksum=True))
                f.seek(size)  # mmap does not advance the file's position past the state.
            for d, digest in zip(data, digests):
                for b in iter(lambda: d.read(1 << 24), b"") if hasattr(d, "read") else [memoryview(d).cast("B")]:  # noqa: B023
                    digest.update(b)
                    f.write(b)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        remove_snapshot(path + ".part")
        raise
    sums.extend(d.hexdigest() for d in digests)
    return sums[0] if len(sums) == 1 else sums


def rename_parts(*paths):
    """Each path.part to path, one after the other, then their directory synced. A crash between two renames leaves the first file
    new and the next one old: a save whose state does not match its checksum, which load refuses."""
    for path in paths:
        os.replace(path + ".part", path)
    sync_directory(paths[0])


def sync_directory(path):
    fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha256_of(buf):
    return hashlib.sha256(memoryview(buf).cast("B")).hexdigest()


def sha256_in(path, n):
    """The sha256 (hex) of a file's first n bytes, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while n > 0 and (b := f.read(min(n, 1 << 24))):
            digest.update(b)
            n -= len(b)
    return digest.hexdigest()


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
    """A prefix snapshot file of this build that cannot be used (no checksum, or one it does not match), or a file written in part."""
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


@contextlib.contextmanager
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
    the engine's, or saved in memory or on disk: then copied from there, where it stays), that state and the session's tokens, then its
    checkpoint's state and tokens (none without one, or when its file on disk is gone). Returns (tokens saved, state bytes written,
    the checkpoint's too). OSError, an earlier save of that name kept, when the state cannot be read or written."""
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
    if sess is not None and sess.turns and (eng.cur is sess or sess.state is not None or sess.disk):
        there = lambda disk: os.path.isfile(disk[0]) and os.path.getsize(disk[0]) == disk[1]  # noqa: E731  (Spill's file)
        images = lambda imgs: {"imgs": [[s, n, key, list(grid)] for s, n, key, grid in imgs]} if imgs else {}  # noqa: E731
        with contextlib.ExitStack() as files:
            live, state = None, sess.state
            if eng.cur is sess and getattr(eng, "tiered_kv", False):
                # The requested output has its own space, independent of the idle-session spill quota.
                size = eng.lib.stbl_state_size(eng.m) or eng.check(-1)
                live = (size, lambda buf: eng.save_state(buf=buf))
            elif eng.cur is sess:
                state = eng.save_state()
            elif state is None:
                if not there(sess.disk):
                    raise OSError("its state on disk is missing or of another size: send another request with this conversation_id, then save")
                state = files.enter_context(open(sess.disk[0], "rb"))
            ckpt = sess.ckpt
            if ckpt is None and sess.ckpt_disk and there(sess.ckpt_disk):
                ckpt = files.enter_context(open(sess.ckpt_disk[0], "rb"))
            parts = [] if live else [state]
            if ckpt is not None:
                parts.append(ckpt)
            sizes = [size] if live else []
            sizes.extend(os.fstat(x.fileno()).st_size if hasattr(x, "read") else int(x.nbytes) for x in parts)
            digests = write_part(base + ".state", *parts, live=live)
        digests, n, nbytes = digests if len(sizes) > 1 else [digests], len(sess.hist), sum(sizes)
        data["session"] = {"msgs": sess.msgs, "tools": sess.tools, "think": sess.think, "pending": list(sess.pending),
                           "hist": list(sess.hist), "state_bytes": sizes[0], "state_sha256": digests[0],
                           **images(sess.imgs)}  # the images among its tokens (their positions: the state holds none)
        if len(sizes) > 1:  # (state_bytes is the first state's alone: a version that reads no checkpoint refuses the longer file)
            data["session"]["ckpt"] = {"hist": list(sess.ckpt_ids), "state_bytes": sizes[1], "state_sha256": digests[1], **images(sess.ckpt_imgs)}
    try:
        write_part(base + ".json", json.dumps(data, ensure_ascii=False).encode())
    except BaseException:
        remove_snapshot(base + ".state.part")
        raise
    rename_parts(*[base + x for x in (".state", ".json") if x == ".json" or "session" in data])  # (both written by now)
    return n, nbytes


def said(e):
    """An error of load's in words."""
    if isinstance(e, OSError):
        return e.strerror or str(e)
    return str(e) if isinstance(e, ValueError) else f"its .json is damaged ({type(e).__name__}: {e})"


def restore_tiered(eng, sess, path, ses, ck, size, note):
    """Copy each image into budgeted memory or private spill space. Never map a user-controlled path."""
    left, room = eng.mem_left(), eng.store.budget - eng.stored_bytes()
    if left is not None:
        room = min(room, left)
    spill, keep = eng.store.spill, eng.store.get(sess.sid)
    wrong_size, bad_sum = "its state file is missing or of another size", "its state file does not match its checksum"

    def copy(f, record, available, checkpoint=False):
        length = record["state_bytes"]
        f.seek(ses["state_bytes"] if checkpoint else 0)

        def read(buf):
            # Keep individual I/O calls below the host's transfer limit even for multi-GiB images.
            with memoryview(buf) as view:
                for start in range(0, length, 1 << 20):
                    with view[start:start + (1 << 20)] as chunk:
                        if f.readinto(chunk) != len(chunk):
                            raise ValueError(wrong_size)
            if (checkpoint or "state_sha256" in record) and sha256_of(buf) != record["state_sha256"]:
                raise ValueError("its checkpoint does not match its checksum" if checkpoint else bad_sum)

        if length <= available:
            try:
                buf = np.empty(length, np.uint8)
            except MemoryError:
                if not spill:
                    raise
            else:
                read(buf)
                return buf, None
        if not spill:
            raise ValueError(f"{length} bytes exceed the remaining --session-budget-gib and disk spill is disabled")
        eng.counters["dropped"] += eng.store.disk_room(length, keep, not checkpoint, None)
        return None, spill.put_mapped(length, read)

    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size != size:
            raise ValueError(wrong_size)
        # Prefer the full state. A checkpoint alone requires replaying the last answer.
        only_ckpt = ck and not spill and ck["state_bytes"] <= room < ses["state_bytes"]
        if only_ckpt:
            if "state_sha256" in ses and sha256_in(path, ses["state_bytes"]) != ses["state_sha256"]:
                raise ValueError(bad_sum)
        else:
            sess.state, sess.disk = copy(f, ses, room)
            if sess.state is not None:
                room -= sess.state.nbytes  # the new session is not in stored_bytes() yet
        if ck:
            try:
                sess.ckpt, sess.ckpt_disk = copy(f, ck, room, checkpoint=True)
            except (OSError, MemoryError, OverflowError, ValueError) as e:
                note = f"{str(e) or type(e).__name__}: checkpoint left out"
                if only_ckpt:
                    sess.state, sess.disk = copy(f, ses, room)
            else:
                if only_ckpt:
                    note = f"{size} bytes exceed the remaining memory budget: only the checkpoint is read"
    return note


def load(eng, base, Session, sid):
    """(record, session or None, why not): the saved record; with its state readable by this engine, a Session `sid` holding it and
    its checkpoint (put in eng's store: the conversation goes on from there). A checkpoint that cannot be read is left out (why:
    what is missing). Tiered restores prefer the full state when only one image fits. When a resident restore has too little
    free memory for both, the checkpoint alone is read: the smaller one, and one that
    every next prompt that keeps the history starts with, where the whole state can turn out to be of no use; the last answer is
    then prefilled again. OSError / ValueError when there is no such save or it is not one, TypeError, KeyError and the like
    (serve.SHAPE_ERRORS) when a part of its record is missing or of another type."""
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
    path, n, ck = base + ".state", ses["state_bytes"], ses.get("ckpt")
    for x in (ses, ck) if ck else (ses,):  # what list() and array() would take, and the engine not
        for k, v in (("hist", x["hist"]), ("pending", ses["pending"]), ("imgs", x.get("imgs", []))):
            if not isinstance(v, list) or k != "imgs" and any(type(t) is not int for t in v):
                raise TypeError(f"{k!r} is not a list" + " of token ids" * (k != "imgs"))
    size = os.path.getsize(path) if os.path.isfile(path) else -1
    if type(n) is not int or n <= 0 or size < n or not ck and size != n:
        return data, None, "its state file is missing or of another size"
    note, both = None, n + ck["state_bytes"] if ck else n
    if ck and (type(ck["state_bytes"]) is not int or ck["state_bytes"] <= 0 or size != both):
        note, ck = "its checkpoint is cut short or of another size: left out", None
    if len(ses["hist"]) >= eng.max_len():
        return data, None, "longer than this server's context"
    images = lambda x: [(int(s), int(n), str(key), tuple(int(v) for v in grid)) for s, n, key, grid in x.get("imgs", [])]  # noqa: E731
    new = Session(sid)
    with contextlib.ExitStack() as cleanup:
        if getattr(eng, "tiered_kv", False):
            if eng.store.spill:  # metadata errors and interrupts must release both private copies
                cleanup.callback(eng.store.spill.forget, new)
            try:
                note = restore_tiered(eng, new, path, ses, ck, size, note)
            except (OSError, MemoryError, OverflowError, ValueError) as e:
                return data, None, getattr(e, "strerror", None) or str(e) or "cannot allocate the saved state"
        else:
            left = eng.mem_left() if ck else None
            whole = left is None or both <= left
            new.state = np.fromfile(path, np.uint8, n) if whole else None
            # (a save made before the checksum: read as it is; the caller says so)
            if "state_sha256" in ses and (sha256_of(new.state) if whole else sha256_in(path, n)) != ses["state_sha256"]:
                return data, None, "its state file does not match its checksum"
            new.ckpt = np.fromfile(path, np.uint8, offset=n) if ck else None
            if ck and sha256_of(new.ckpt) != ck["state_sha256"]:
                note, new.ckpt = "its checkpoint does not match its checksum: left out", None
                if new.state is None:
                    new.state = np.fromfile(path, np.uint8, n)
            elif not whole:
                note = (f"its state and its checkpoint take {both / 2**30:.2f} GiB, {left / 2**30:.2f} GiB may be taken now: only the checkpoint "
                        f"({len(ck['hist'])} of {len(ses['hist'])} tokens) is read; a larger --reserve leaves more")
        if new.state is not None or new.disk:
            new.msgs, new.tools, new.think = ses["msgs"], ses["tools"], ses["think"]
            new.pending, new.hist, new.turns = list(ses["pending"]), array("i", ses["hist"]), 1
            new.imgs = images(ses)
        if new.ckpt is not None or new.ckpt_disk:
            new.ckpt_ids, new.ckpt_imgs = array("i", ck["hist"]), images(ck)
        cleanup.pop_all()
    eng.drop(sid)  # only now: a save that cannot be restored leaves the conversation sid as it was
    return data, eng.store.put(new), note
