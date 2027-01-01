"""Budget and recovery checks for the tiered Metal server, using test_serve's sequence-sensitive stand-in."""

import ctypes
import errno
import hashlib
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import serve
import session_files
import test_serve as fake

CKPT = str(Path(__file__).resolve().parent / "testdata" / "Qwen3.8-Flash-Next")


def user(text):
    return {"role": "user", "content": text}


def ask(eng, messages, sid="a", given=True, **kwargs):
    return eng.chat({"messages": messages, "max_tokens": 16}, sid, None, given=given, **kwargs)


@contextmanager
def no_state_arrays():
    """Catch a transient state allocation even if trim() immediately frees it."""
    empty = np.empty

    def guarded(shape, dtype=float, *args, **kwargs):
        if np.dtype(dtype) == np.uint8:
            raise AssertionError(f"anonymous state of {shape} bytes")
        return empty(shape, dtype, *args, **kwargs)
    with mock.patch.object(np, "empty", guarded), mock.patch.object(np, "fromfile", side_effect=AssertionError("unbounded read")):
        yield


class TieredSessions(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lib = str(self.root / serve.backends.METAL["lib"])
        Path(self.lib).write_bytes(b"stand-in")
        self.enterContext(mock.patch.object(serve, "CKPT", CKPT))
        self.enterContext(mock.patch.dict(os.environ, STBL_METAL_KV_POLICY=""))
        self.enterContext(mock.patch.object(serve, "Tok", lambda _: fake.FakeTok()))
        self.lines = []
        self.enterContext(mock.patch.object(serve, "log", self.lines.append))
        self.first = [fake.SYS, user("A long question. " * 12)]
        self.other = [fake.SYS, user("A different conversation.")]

    def engine(self, budget=0, disk=1 << 20, hot="4", metal=True, prefix=1000000, marks=False, name="state", slots=0,
               policy="", ctx=4096):
        a = SimpleNamespace(lib=self.lib, ctx=ctx, state_dir=str(self.root / name), session_budget_gib=budget / serve.GiB,
                            session_disk_gib=disk / serve.GiB, max_prefixes=8, prefix_min=prefix, message_checkpoints=marks,
                            metal_experts=slots)
        lib = fake.FakeLib(fake.Model())
        lib.stbl_metal_kv_stats = lambda *args: 0
        def report_policy(model, out, count):
            out[0], out[1] = 2, 32768 if ctx >= 65536 else 0
            return 8
        lib.stbl_metal_kv_policy = report_policy
        with mock.patch.object(ctypes, "CDLL", return_value=fake.LibProxy(lib)), \
                mock.patch.object(serve.backends, "SYSTEM", "Darwin" if metal else "Linux"), \
                mock.patch.dict(os.environ, STBL_METAL_KV_HOT=hot, STBL_METAL_KV_POLICY=policy, STBL_DSPARK="1"):
            eng = serve.Engine(a)
        eng.fake, eng.model = lib, lib.M
        self.addCleanup(self.close_engine, eng)
        return eng

    def close_engine(self, eng):
        for sid in list(eng.sessions):
            eng.drop(sid)
        if eng.store.spill:
            self.assertEqual(eng.store.spill.used, 0)
            self.assertEqual(os.listdir(eng.store.spill.dir), [])

    def reference(self, messages):
        return ask(self.engine(budget=1 << 20, disk=0, hot="0", name="reference"), messages)[0]

    def test_expert_slots_reach_the_native_open(self):
        with mock.patch.object(fake.FakeLib, "stbl_open", autospec=True, return_value=1) as opened:
            for hot in ("0", "4"):
                for count in (0, 2304):
                    opened.reset_mock()
                    self.engine(hot=hot, slots=count, disk=0)
                    self.assertEqual([call.args[3] for call in opened.call_args_list], [count])
                    # A first run that measures the verify table closes the model and opens it again.
                    opened.reset_mock()
                    with mock.patch.object(serve, "first_run", lambda lib, m, tok, ckpt, load: load()):
                        self.engine(hot=hot, slots=count, disk=0)
                    self.assertEqual([call.args[3] for call in opened.call_args_list], [count, count])
            opened.reset_mock()
            for count in (-1, 1 << 31, 1 << 32):
                with self.assertRaisesRegex(SystemExit, "--experts"):
                    self.engine(slots=count)
            with self.assertRaisesRegex(SystemExit, "--experts"):
                self.engine(metal=False, slots=2304)
            opened.assert_not_called()

    def test_gate_and_fingerprint(self):
        for hot in ("-4", "1", "6", "4.0", "4x", "00", str((1 << 30) + 4), "5" * 5000):
            with self.subTest(hot=hot), self.assertRaisesRegex(SystemExit, "STBL_METAL_KV_HOT"):
                self.engine(hot=hot)
        with mock.patch.dict(os.environ, STBL_METAL_KV_TRACE=""):
            os.environ.pop("STBL_METAL_KV_HOT", None)
            self.assertFalse(serve.backends.metal_kv(self.lib, object()))
        for eng in (self.engine(hot="0", disk=0), self.engine(hot="", disk=0), self.engine(hot="bad", metal=False, disk=0)):
            self.assertFalse(eng.tiered_kv)
            self.assertEqual(eng.save_state().nbytes, 16)
        self.assertTrue(self.engine(hot="32768").tiered_kv)
        switches = {"STBL_METAL_KV_" + k: "4" for k in ("HOT", "DIR", "TRACE", "TRACE_BEGIN", "TRACE_END")}
        switches["STBL_METAL_KV_POLICY"] = "auto"
        self.assertEqual(session_files.fingerprint(CKPT, {}), session_files.fingerprint(CKPT, switches))
        self.assertNotEqual(session_files.fingerprint(CKPT, {}), session_files.fingerprint(CKPT, {**switches, "STBL_DSPARK": "1"}))

    def test_session_policy(self):
        for policy, hot, ctx, tiered in (("resident", "bad", 65536, False), ("auto", "4", 32768, False),
                                        ("auto", "bad", 32769, False), ("auto", "bad", 65536, True),
                                        ("tiered", "0", 32768, False),
                                        ("tiered", "", 65536, True), ("tiered", "4", 4096, True)):
            with self.subTest(policy=policy, hot=hot, ctx=ctx):
                eng = self.engine(policy=policy, hot=hot, ctx=ctx)
                self.assertEqual(eng.tiered_kv, tiered)
                self.assertEqual(eng.store.tiered_kv, tiered)
        with self.assertRaisesRegex(SystemExit, "STBL_METAL_KV_POLICY"):
            self.engine(policy="unknown")
        with self.assertRaisesRegex(SystemExit, "STBL_METAL_KV_HOT"):
            self.engine(policy="tiered", hot="3")

    def test_old_metal_library(self):
        with mock.patch.object(serve.backends, "SYSTEM", "Darwin"):
            for hot, trace in (("0", ""), ("4", ""), ("", "capture.jsonl")):
                with self.subTest(hot=hot, trace=trace), mock.patch.dict(os.environ, STBL_METAL_KV_HOT=hot, STBL_METAL_KV_TRACE=trace):
                    if hot == "0":
                        self.assertFalse(serve.backends.metal_kv(self.lib, object()))
                    else:
                        with self.assertRaisesRegex(SystemExit, "make -C stbl/metal/engine install"):
                            serve.backends.metal_kv(self.lib, object())

    def test_preflight_before_download(self):
        # All ordinary entry points are present, but this library predates the KV options.
        old = SimpleNamespace(**dict.fromkeys(serve.backends.ENGINE_SYMBOLS))
        with mock.patch.object(serve.backends, "SYSTEM", "Darwin"), mock.patch.object(ctypes, "CDLL", return_value=old), \
                mock.patch.object(serve.backends, "shader_error", return_value=None):
            for hot, trace in (("4", ""), ("", "trace.jsonl")):
                with self.subTest(hot=hot, trace=trace), mock.patch.dict(os.environ, STBL_METAL_KV_HOT=hot, STBL_METAL_KV_TRACE=trace), \
                        self.assertRaisesRegex(SystemExit, "lacks tiered KV"):
                    serve.backends.check(self.lib)

    def test_switch_by_tokens_and_checkpoint(self):
        for edited in (False, True):
            eng = self.engine(name=str(edited))
            with self.subTest(edited=edited), no_state_arrays():
                fake.script(eng, "Brief reply.")
                out, _ = ask(eng, self.first)
                fake.script(eng, None)
                a = eng.cur
                self.assertIsNotNone(a.ckpt_disk)
                ask(eng, self.other, "b")
                files = [a.disk[0], a.ckpt_disk[0]]
                self.assertEqual(eng.store.spill.used, a.disk[1] + a.ckpt_disk[1] + eng.cur.ckpt_disk[1])
                answer = {"role": "assistant", "content": "Edited answer."} if edited else fake.answer(eng, out)
                messages = self.first + [answer, user("And tomorrow?")]
                ids, stats = ask(eng, messages, "unspecified", given=False)
                self.assertEqual(stats["conversation_id"], "a")
                self.assertEqual(stats["how"], "resumed at checkpoint" if edited else "resumed by tokens")
                self.assertFalse([f for f in files if os.path.exists(f)])
                self.assertEqual(eng.stored_bytes(), 0)
                self.assertEqual(eng.store.spill.counts["spill_loads"], 1)
            self.assertEqual(ids, self.reference(messages))

    def test_same_session_and_cancelled_prefill(self):
        eng = self.engine()
        eng.chunk_s = 1.0  # a prefill in one call, the default, cannot be stopped
        with no_state_arrays():
            ask(eng, self.first)
            old = eng.cur.ckpt_disk[0]
            messages = self.first + [{"role": "assistant", "content": "Edited."}, user("Next?")]
            ids, st = ask(eng, messages)
            self.assertEqual(st["how"], "resumed at checkpoint")
            self.assertFalse(os.path.exists(old))
            sess = eng.session("cancel", True)
            eng.switch_to(sess)
            feed = [1001] * 1200
            alive = iter([True, False])
            _, st = eng.turn(sess, feed, 8, alive=lambda: next(alive))
            self.assertEqual(st["prefill_stopped"], eng.PF_PROBE)
            eng.park()
            eng.switch_to(sess)
            self.assertEqual(eng.fake.seq + sess.pending, feed + [eng.eos])
        self.assertEqual(ids, self.reference(messages))

    def test_no_disk_and_over_quota_replay(self):
        for disk in (0, 1):
            eng = self.engine(disk=disk, name=str(disk))
            with self.subTest(disk=disk), no_state_arrays(), mock.patch.object(session_files, "reserve_state") as reserve:
                out, _ = ask(eng, self.first)
                ask(eng, self.other, "b")
                messages = self.first + [fake.answer(eng, out), user("Continue.")]
                ids, st = ask(eng, messages)
                self.assertEqual((st["how"], st["conversation_id"], st["cached_tokens"]), ("fresh", "a", 0))
                self.assertGreater(eng.counters["not_saved"], 0)
                reserve.assert_not_called()
                self.assertTrue(any("will prefill from history" in s and "--session-" in s for s in self.lines))
            self.assertEqual(ids, self.reference(messages))

    def test_failed_reservation_never_maps_sparse_file(self):
        eng = self.engine()
        for allocate in (OSError(errno.ENOSPC, "disk full"), lambda fd, start, n: os.ftruncate(fd, n)):
            with mock.patch.object(os, "posix_fallocate", side_effect=allocate, create=True), \
                    mock.patch.object(session_files.mmap, "mmap", side_effect=AssertionError("sparse mapping")), no_state_arrays():
                ask(eng, self.first)
                eng.park()
                self.assertEqual(eng.store.spill.used, 0)
                self.assertIsNone(eng.store.get("a"))
        self.assertTrue(any("disk full" in s for s in self.lines))
        self.assertTrue(any("incomplete state file reservation" in s for s in self.lines))

    @unittest.skipUnless(os.name == "posix", "Darwin reservation uses fcntl")
    def test_darwin_reservation_reply(self):
        import fcntl
        import struct
        import sys
        # Exercise the Darwin ABI branch on a host without calling Darwin's command on its kernel.
        with tempfile.TemporaryFile(dir=self.root) as f, mock.patch.object(session_files, "os", wraps=os) as system, \
                mock.patch.object(sys, "platform", "darwin"):
            del system.posix_fallocate
            request = struct.pack("=Iiqqq", 4, 3, 0, 8193, 0)
            with mock.patch.object(fcntl, "fcntl", return_value=request[:-8] + struct.pack("=q", 8192)) as reserve:
                with self.assertRaises(OSError) as caught:
                    session_files.reserve_state(f.fileno(), 8193)
                reserve.assert_called_once_with(f.fileno(), 42, request)
                self.assertEqual(caught.exception.errno, errno.ENOSPC)
                self.assertEqual(os.fstat(f.fileno()).st_size, 0)
            os.write(f.fileno(), b"x" * 8193)
            with mock.patch.object(fcntl, "fcntl", return_value=request[:-8] + struct.pack("=q", 12288)):
                session_files.reserve_state(f.fileno(), 8193)

    def test_unavailable_storage_and_memory_pressure(self):
        with mock.patch.object(session_files, "Spill", side_effect=OSError(errno.EACCES, "read only")):
            eng = self.engine()
            self.assertIsNone(eng.store.spill)
            with no_state_arrays():
                ask(eng, self.first)
                eng.park()
            self.assertTrue(any("session spill disabled" in s for s in self.lines))
            self.assertEqual(eng.counters["not_saved"], 1)
        eng = self.engine(budget=1 << 20)
        ask(eng, self.first)
        with mock.patch.object(np, "empty", side_effect=MemoryError):
            eng.park()
        a = eng.store.get("a")
        self.assertIsNotNone(a.disk)
        eng.switch_to(a)
        self.assertEqual(eng.fake.seq + a.pending, list(a.hist))
        base = str(self.root / "pressure")
        session_files.save(eng, a, base, {})
        with mock.patch.object(np, "empty", side_effect=MemoryError):
            _, restored, why = session_files.load(eng, base, serve.Session, "copy")
        self.assertIsNone(why)
        self.assertIsNotNone(restored.disk)

    def test_transfer_leaves_nothing_on_interrupt(self):
        spill = self.engine().store.spill
        with self.assertRaises(KeyboardInterrupt):
            spill.put_mapped(8193, mock.Mock(side_effect=KeyboardInterrupt))
        self.assertEqual((os.listdir(spill.dir), spill.used, spill.counts["spilled"]), ([], 0, 0))

    @unittest.skipUnless(os.path.isdir("/dev/fd"), "counts this process's descriptors")
    def test_idle_sessions_hold_no_descriptor(self):
        eng = self.engine()
        before = len(os.listdir("/dev/fd"))
        for i in range(12):
            ask(eng, self.first, f"s{i}")
        self.assertEqual(eng.store.spill.counts["spilled"], 23)  # every checkpoint, and every state but the last
        self.assertEqual(len(os.listdir("/dev/fd")), before)

    def test_failed_save_keeps_checkpoint_and_target(self):
        eng = self.engine()
        ask(eng, self.first)
        a = eng.cur
        ask(eng, self.other, "b")
        checkpoint = eng.cur.ckpt_disk
        before = eng.store.spill.used
        with mock.patch.object(eng.lib, "stbl_state_save", return_value=3), self.assertRaisesRegex(serve.SwitchFailed, "saved 3 of"):
            eng.switch_to(a)
        self.assertEqual(eng.store.spill.used, before)
        self.assertIs(eng.store.get("a"), a)
        self.assertIs(eng.store.get("b").ckpt_disk, checkpoint)
        eng.switch_to(a)
        self.assertEqual(eng.fake.seq + a.pending, list(a.hist))
        with mock.patch.object(os, "fsync", side_effect=OSError(errno.ENOSPC, "disk full")):
            eng.park()
        self.assertEqual(eng.store.spill.used, checkpoint[1])
        self.assertTrue(any("disk full" in s for s in self.lines))

    def test_bad_image_and_failed_reset(self):
        for damage in ("truncate", "header", "reset"):
            eng = self.engine(name=damage)
            out, _ = ask(eng, self.first)
            a = eng.cur
            eng.park()
            file, size = a.disk
            if damage == "truncate":
                os.truncate(file, size - 1)
            elif damage == "header":
                with open(file, "r+b") as f:
                    f.write(b"BAD")
            else:
                with mock.patch.object(eng.lib, "stbl_state_load", return_value=-1), \
                        mock.patch.object(eng.lib, "stbl_state_size", return_value=0), \
                        self.assertRaises(serve.SwitchFailed):
                    eng.switch_to(a)
                self.assertTrue(os.path.exists(file))
                self.assertEqual(eng.store.spill.used, size + a.ckpt_disk[1])
            messages = self.first + [fake.answer(eng, out), user("Continue.")]
            with self.subTest(damage=damage), no_state_arrays():
                ids, st = ask(eng, messages)
                self.assertEqual(eng.store.spill.counts["spill_lost"], int(damage != "reset"))
                self.assertEqual(st["how"], "resumed" if damage == "reset" else "fresh")
                self.assertFalse(os.path.exists(file))
            self.assertEqual(ids, self.reference(messages))

    def test_raw_turn_replays_the_missing_prefix_once(self):
        # /v1/stbl/turn sends only what it adds, also to a conversation that the chat endpoints started.
        for chat in (False, True):
            eng = self.engine(name=str(chat))
            if chat:
                ask(eng, self.first)
                sess = eng.cur
            else:
                sess = eng.session("raw", True)
                eng.switch_to(sess)
                eng.turn(sess, [1003, 1007, 1010], 4)
            before = list(sess.hist)
            eng.park()
            os.truncate(sess.disk[0], 1)
            eng.switch_to(sess)
            _, stats = eng.turn(sess, [1011, 1012], 5)
            with self.subTest(chat=chat):
                self.assertEqual(stats["cached_tokens"], 0)
                self.assertEqual(eng.fake.prefills[-1], before + [1011, 1012])
                self.assertEqual(eng.fake.seq + sess.pending, list(sess.hist))

    def test_raw_http_turn_replays_complete_pending_history(self):
        for hot in ("0", "4"):
            eng = self.engine(hot=hot, name="http-" + hot)
            with self.subTest(hot=hot), mock.patch.object(serve.Handler, "dev_mode", True), \
                    mock.patch.object(serve.Handler, "eng", eng, create=True):
                if hot == "0":
                    # A disconnect before the first prefill piece leaves the whole prompt pending. (The default is one call, not pieces.)
                    eng.chunk_s = 1.0
                    ask(eng, self.first, alive=lambda: False)
                    self.assertEqual(list(eng.cur.hist), eng.cur.pending)
                else:
                    ask(eng, self.first)
                    eng.park()
                    os.truncate(eng.store.get("a").disk[0], 1)
                prefix = list(eng.store.get("a").hist)
                self.assertTrue(prefix)
                http = fake.Http(eng)
                try:
                    extra = [1011, 1012]
                    status, reply = http.post("/v1/stbl/turn", {"conversation_id": "a", "ids": extra, "max_tokens": 5})
                    self.assertEqual(status, 200, reply)
                    self.assertEqual(reply["stats"]["cached_tokens"], 0)
                    self.assertEqual(eng.fake.prefills[-1], prefix + extra)
                    self.assertEqual(eng.fake.seq + eng.cur.pending, list(eng.cur.hist))
                finally:
                    http.close()
                    http.httpd.server_close()

    def test_load_starts_without_the_parked_sequence(self):
        # Its cold rows would need the scratch space of a second context.
        eng = self.engine()
        ask(eng, self.first)
        a = eng.cur
        ask(eng, self.other, "b")
        load, held = eng.lib.stbl_state_load, []

        def observed(*args):
            held.append(eng.pos())
            return load(*args)
        with mock.patch.object(eng.lib, "stbl_state_load", observed):
            eng.switch_to(a)
        self.assertEqual(held, [0])
        self.assertEqual(eng.fake.seq + a.pending, list(a.hist))

    def test_prefix_restart_and_message_marks(self):
        resident = self.engine(budget=1 << 20, disk=0, hot="0", prefix=8)
        ids, _ = ask(resident, self.first)
        resident.save_prefixes()
        path, = Path(resident.prefix_dir()).glob("*.bin")
        before = path.read_bytes()
        with no_state_arrays():
            tight = self.engine(prefix=8, marks=True)
            out, st = ask(tight, self.first)
            self.assertEqual((out, st["cached_tokens"], tight.stored_bytes()), (ids, 0, 0))
            self.assertEqual(path.read_bytes(), before)
            messages = self.first + [fake.answer(tight, out), user("Continue.")]
            ask(tight, messages, "new")
            self.assertFalse(tight.cur.marks)
            self.assertEqual(tight.mark_gap(), 0)
        roomy = self.engine(budget=len(before), disk=0, hot="8", prefix=8)
        out, st = ask(roomy, self.first)
        self.assertEqual((out, st["how"]), (ids, "fresh, prefix hit"))
        self.assertLessEqual(roomy.stored_bytes(), roomy.store.budget)

    def test_quota_evicts_checkpoints_before_lru_and_protects_switch_target(self):
        eng = self.engine()
        ask(eng, self.first)
        a = eng.cur
        ask(eng, self.other, "b")
        b = eng.cur
        spill = eng.store.spill
        spill.budget = a.disk[1] + eng.lib.stbl_state_size(eng.m)
        eng.park()
        self.assertEqual(spill.used, spill.budget)
        self.assertIsNone(a.ckpt_disk)
        self.assertIsNone(b.ckpt_disk)
        eng.prompt_ckpt = False
        ask(eng, [user("short")], "c")
        with no_state_arrays():
            eng.switch_to(b)
        self.assertNotIn("a", eng.sessions)
        self.assertEqual(eng.fake.seq + b.pending, list(b.hist))
        self.assertEqual(spill.used, eng.store.get("c").disk[1])
        # A larger image that cannot fit even with every other session gone must leave the cache intact.
        c = eng.store.get("c")
        eng.prefill([1001] * spill.budget)
        eng.park()
        self.assertIs(eng.store.get("c"), c)
        self.assertEqual(spill.used, c.disk[1])

    def test_aggregate_memory_budget_and_ram_eviction(self):
        eng = self.engine(budget=2048)
        ask(eng, self.first)
        a = eng.cur
        self.assertIsNotNone(a.ckpt)
        self.assertLess(eng.lib.stbl_state_size(eng.m), eng.store.budget)
        self.assertGreater(eng.lib.stbl_state_size(eng.m) + eng.stored_bytes(), eng.store.budget)
        with no_state_arrays():
            eng.park()
        self.assertIsNotNone(a.disk)
        ask(eng, self.first, "b")
        self.assertLessEqual(eng.stored_bytes(), eng.store.budget)
        eng.switch_to(a)
        self.assertEqual(eng.fake.seq + a.pending, list(a.hist))
        self.assertLessEqual(eng.stored_bytes(), eng.store.budget)

    def test_slot_files_are_independent_and_checked(self):
        eng = self.engine()
        slots = self.root / "slots"
        self.enterContext(mock.patch.object(serve.Handler, "slot_dir", str(slots)))
        self.enterContext(mock.patch.object(serve.Handler, "eng", eng))
        h = fake.Http(eng)
        self.addCleanup(h.httpd.server_close)
        self.addCleanup(h.close)

        def slot(sid, action, name="save"):
            return h.post(f"/slots/{sid}?action={action}", {"filename": name})

        with no_state_arrays():
            req = {"messages": self.first, "conversation_id": "a", "max_tokens": 16}
            code, first = h.post("/v1/chat/completions", req)
            self.assertEqual(code, 200)
            code, saved = slot("a", "save")
            self.assertEqual(code, 200)
            path = slots / "save.state"
            original = path.read_bytes()
            record = json.loads((slots / "save.json").read_bytes())["session"]
            n = record["state_bytes"]
            self.assertEqual(n + record["ckpt"]["state_bytes"], len(original))
            self.assertEqual(record["state_sha256"], hashlib.sha256(original[:n]).hexdigest())
            self.assertEqual(record["ckpt"]["state_sha256"], hashlib.sha256(original[n:]).hexdigest())
            ask(eng, self.other, "b")
            self.assertEqual(slot("a", "save", "idle")[0], 200)
            self.assertEqual((slots / "idle.state").read_bytes(), original)
            code, restored = slot("copy", "restore")
            self.assertEqual(code, 200)
            self.assertEqual(restored["n_read"], saved["n_written"])
            copy = eng.store.get("copy")
            self.assertEqual((copy.disk[1], copy.ckpt_disk[1]), (n, len(original) - n))
            used = eng.store.spill.used
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            code, error = slot("copy", "restore")
            self.assertEqual(code, 400)
            self.assertIn("checksum", error["error"]["message"])
            self.assertIs(eng.store.get("copy"), copy)
            self.assertEqual(eng.store.spill.used, used)
            # A damaged optional checkpoint must not invalidate the primary state.
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            code, partial = slot("partial", "restore")
            self.assertEqual((code, partial["n_read"]), (200, n))
            self.assertIsNone(eng.store.get("partial").ckpt_disk)
            self.assertEqual(eng.store.spill.used, used + n)
            eng.drop("partial")
            path.unlink()
            messages = self.first + [first["choices"][0]["message"], user("Next?")]
            ids, st = ask(eng, messages, "copy")
            self.assertEqual((st["conversation_id"], st["how"]), ("copy", "resumed"))
            self.assertTrue((slots / "idle.state").is_file())
        self.assertEqual(ids, self.reference(messages))

    def test_checkpoint_only_and_mixed_budget_restore(self):
        eng = self.engine()
        base = str(self.root / "mixed")
        ask(eng, self.first)
        session_files.save(eng, eng.cur, base, {})
        n, m = eng.lib.stbl_state_size(eng.m), eng.cur.ckpt_disk[1]
        eng.drop("a")
        edited = self.first + [{"role": "assistant", "content": "Edited."}, user("Continue?")]
        expected = self.reference(edited)
        for disk, room in ((0, m), (n, m), (m, n), (n + m, 0)):
            other = self.engine(budget=n + m, disk=disk, name=f"disk-{disk}")
            with self.subTest(disk=disk), mock.patch.object(other, "mem_left", return_value=room):
                _, restored, note = session_files.load(other, base, serve.Session, "copy")
                self.assertEqual(other.stored_bytes(), room)
                if disk:
                    self.assertIsNone(note)
                    self.assertEqual(other.store.spill.used, disk)
                else:
                    self.assertIn("only the checkpoint", note)
                    self.assertFalse(restored.hist)
                ids, stats = ask(other, edited, "copy")
                self.assertEqual((ids, stats["how"]), (expected, "resumed at checkpoint"))

    def test_no_spill_prefers_full_state_when_it_fits_alone(self):
        eng = self.engine()
        base = str(self.root / "state-first")
        out, _ = ask(eng, self.first)
        session_files.save(eng, eng.cur, base, {})
        n, m = eng.lib.stbl_state_size(eng.m), eng.cur.ckpt_disk[1]
        self.assertGreater(n, m)
        messages = self.first + [fake.answer(eng, out), user("Continue?")]
        expected, control = ask(eng, messages)
        other = self.engine(budget=n, disk=0, name="state-only")
        with mock.patch.object(other, "mem_left", return_value=None):
            _, restored, note = session_files.load(other, base, serve.Session, "copy")
            self.assertIn("checkpoint left out", note)
            self.assertEqual(other.stored_bytes(), n)
            self.assertIsNotNone(restored.state)
            self.assertIsNone(restored.ckpt)
            session_files.save(other, restored, str(self.root / "resaved"), {})
            ids, stats = ask(other, messages, "copy")
            self.assertEqual((ids, stats["cached_tokens"]), (expected, control["cached_tokens"]))

    def test_slot_round_trip_between_windows(self):
        def options(mode):
            if mode.isdecimal():
                return dict(hot=mode, budget=0 if mode != "0" else 1 << 20)
            return dict(policy=mode, ctx=65536, budget=1 << 20)

        for source, target in (("0", "4"), ("4", "0"), ("4", "32768"), ("auto", "resident"),
                               ("resident", "auto"), ("tiered", "auto")):
            with self.subTest(source=source, target=target):
                a = self.engine(name="source", **options(source))
                b = self.engine(name="target", **options(target))
                self.assertEqual(a.fp, b.fp)
                out, _ = ask(a, self.first)
                expected = list(a.fake.seq)
                base = str(self.root / f"save-{source}-{target}")
                session_files.save(a, a.cur, base, {"messages": self.first})
                a.drop("a")
                _, restored, why = session_files.load(b, base, serve.Session, "copy")
                self.assertIsNone(why)
                b.switch_to(restored)
                self.assertEqual(b.fake.seq, expected)
                messages = self.first + [fake.answer(a, out), user("Next?")]
                ids, st = ask(b, messages, "copy")
                self.assertEqual((ids, st["how"]), (self.reference(messages), "resumed"))

    def test_restore_evicts_idle_sessions_but_not_its_target(self):
        eng = self.engine()
        base = str(self.root / "full")
        ask(eng, self.first, "saved")
        session_files.save(eng, eng.cur, base, {})
        eng.drop("saved")
        eng.prompt_ckpt = False
        for sid in ("target", "idle", "current"):
            ask(eng, self.first, sid)
        spill, target = eng.store.spill, eng.store.get("target")
        spill.budget = spill.used
        with no_state_arrays():
            _, restored, why = session_files.load(eng, base, serve.Session, "copy")
            self.assertIn("checkpoint left out", why)
            self.assertIsNone(restored.ckpt_disk)
            self.assertEqual(list(eng.sessions), ["idle", "current", "copy"])  # the least recently used one went
            spill.budget = restored.disk[1]
            _, refused, why = session_files.load(eng, base, serve.Session, "copy")
            self.assertIsNone(refused)
            self.assertIn("--session-disk-gib", why)
            self.assertIs(eng.store.get("copy"), restored)
        self.assertNotIn(target, eng.sessions.values())
        eng.switch_to(restored)
        self.assertEqual(eng.fake.seq + restored.pending, list(restored.hist))

    def test_named_save_reports_a_failed_engine(self):
        eng = self.engine()
        ask(eng, self.first)
        with mock.patch.object(eng.lib, "stbl_state_size", return_value=0), self.assertRaisesRegex(RuntimeError, "stbl: "):
            session_files.save(eng, eng.cur, str(self.root / "failed"), {})
        self.assertFalse(list(self.root.glob("failed*")))

    def test_overwrite_needs_no_hard_link_and_undoes_an_interrupt(self):
        eng = self.engine()
        ask(eng, self.first)
        base = str(self.root / "user")
        paths = [Path(base + ext) for ext in (".json", ".state")]
        replace = os.replace
        with mock.patch.object(os, "link", side_effect=OSError(errno.ENOTSUP, "no hard links")):
            for saved in (False, True):
                old = [p.read_bytes() for p in paths if p.exists()]
                self.assertEqual(len(old), 2 * saved)
                # The moves within save() end at the old state's refuge, the state and the record.
                for name in ("old.state", "user.state", "user.json")[not saved:]:
                    for done in (False, True):
                        if name == "user.json" and done:
                            continue  # published
                        calls = []

                        def interrupted(src, dst, name=name, done=done, calls=calls):
                            stop = not calls and os.path.basename(dst) == name
                            if stop:
                                calls.append(dst)
                            if done or not stop:
                                replace(src, dst)
                            if stop:
                                raise KeyboardInterrupt
                        with self.subTest(saved=saved, name=name, done=done):
                            with mock.patch.object(os, "replace", interrupted), self.assertRaises(KeyboardInterrupt):
                                session_files.save(eng, eng.cur, base, {"messages": self.other})
                            self.assertTrue(calls)
                            self.assertEqual([p.read_bytes() for p in paths if p.exists()], old)
                session_files.save(eng, eng.cur, base, {"messages": self.first})
        self.assertEqual(set(self.root.iterdir()), {Path(self.lib), self.root / "state", *paths})

    def test_failed_slot_overwrite_and_restore_leave_old_data(self):
        eng = self.engine(disk=0)
        ask(eng, self.first)
        base = str(self.root / "user")
        record = {"messages": self.first}
        with no_state_arrays():
            session_files.save(eng, eng.cur, base, record)
            paths = [Path(base + ext) for ext in (".json", ".state")]
            old = [p.read_bytes() for p in paths]
            ask(eng, self.other, "b")
            target = eng.cur
            replace = os.replace

            def fail_json(src, dst):
                if dst == base + ".json":
                    raise OSError(errno.ENOSPC, "metadata full")
                replace(src, dst)

            with mock.patch.object(os, "replace", fail_json), self.assertRaisesRegex(OSError, "metadata full"):
                session_files.save(eng, eng.cur, base, {"messages": self.other})
            self.assertEqual([p.read_bytes() for p in paths], old)
            _, loaded, why = session_files.load(eng, base, serve.Session, "b")
            self.assertIsNone(loaded)
            self.assertIn("--session-budget-gib", why)
            self.assertIs(eng.cur, target)
            self.assertIs(eng.store.get("b"), target)
        self.assertEqual(set(self.root.iterdir()), {Path(self.lib), *paths})


if __name__ == "__main__":
    unittest.main()
