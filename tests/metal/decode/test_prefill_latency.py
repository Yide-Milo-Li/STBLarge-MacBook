"""Exercise the real entry points with the CPU library and check trace failures."""

from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import tty
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prefill_latency as probe
import prefill_latency_child as child
from run_decode_session import processes
import server_http_mock


class Latency(unittest.TestCase):
    def test_skipped_token_length(self):
        def encode_ids(messages):
            text = messages[0]["content"]
            # A tokenizer that jumps from 127 to 129 inside a word.
            words = 0
            while text.endswith(" a"):
                words += 1
                text = text[:-2]
            return range(2 * len(text) + 1 + words)

        result = probe.make_prompt(SimpleNamespace(encode_ids=encode_ids), "prose", 128)
        self.assertEqual(len(encode_ids([probe.user(result)])), 128)

    def test_frontends(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = subprocess.check_output([sys.executable, "-B", probe.__file__, "--mock", "--mtp", "1", "--mix", "code"],
                                           env=dict(os.environ, TMPDIR=tmp), timeout=180)
            self.assertEqual(os.listdir(tmp), [])
        result = json.loads(data)
        self.assertTrue(result["completed"])
        self.assertEqual(result["backend"], "mock")
        runs = {run["name"]: run for run in result["runs"]}
        self.assertEqual(len(runs), 12)
        for run in runs.values():
            self.assertEqual(run["exit"], 0)
            self.assertTrue(run["draft"])
            for turn in run["turns"]:
                self.assertTrue(all(c["metal"] is None for c in turn["calls"]))
                # The mock proposes two tokens in every round.
                self.assertEqual(turn["verified_drafts"] > 0, len(turn["ids"]) > 1)
                self.assertEqual(turn["prompt_tokens"], turn["new_tokens"] + turn["cached_tokens"] + turn["unfed_tokens"])
                if turn["case"] == "cancel":
                    self.assertGreaterEqual(turn["cancel_ready_s"], turn["cancel_engine_s"])
                else:
                    self.assertLessEqual(turn["ttft_s"], turn["first_text_s"])
        for name in ("run", "chat", "chat-zero", "http-json", "http-json-three", "http-stream", "http-stream-three"):
            row, = runs[name]["turns"]
            self.assertEqual(row["new_tokens"], 1024)
            self.assertEqual(len(row["continuation_logits_sha256"]), 3)
            self.assertEqual(row["calls"][0]["length"] == 512, name in ("chat", "http-stream-three"))
        for mode in ("chat", "http"):
            cut, recovered, *clean = runs[f"{mode}-cancel-pieces"]["turns"]
            for row in clean:
                self.assertTrue(row["history_state_sha256"])
                self.assertEqual(row["history_state_sha256"], recovered["history_state_sha256"])
            self.assertEqual((cut["ids"], cut["ttft_s"], cut["pending"]), ([], None, 513))
            self.assertEqual(recovered["cached_tokens"], 512)
            whole = runs[f"{mode}-cancel-whole"]["turns"][0]
            self.assertEqual((len(whole["ids"]), whole["unfed_tokens"]), (1, 0))
        rows = {row["case"]: row for row in runs["http-sessions"]["turns"]}
        self.assertTrue(rows["live"]["history_state_sha256"])
        self.assertEqual(rows["live"]["history_state_sha256"], rows["restored"]["history_state_sha256"])
        new, hit = rows["prefix-new"], rows["prefix-hit"]
        self.assertEqual(new["new_tokens"] - new["reported_prefill"], hit["cached_tokens"])
        self.assertEqual(hit["new_tokens"], new["reported_prefill"])
        self.assertEqual(rows["prefix-changed"]["cached_tokens"], 0)
        for key in ("logits_sha256", "continuation_logits_sha256", "ids", "position", "prompt_sha256"):
            mutated = dict(rows["restored"], **{key: None})
            with self.assertRaisesRegex(AssertionError, key):
                probe.same(rows["live"], mutated)

    def test_heartbeat_is_not_text(self):
        class Response(BytesIO):
            status, chunked = 200, True
            headers = SimpleNamespace(get_content_type=lambda: "text/event-stream")

        def event(content, finish=None, **extra):
            delta = dict(content=content)
            if not content and not finish:
                delta["role"] = "assistant"
            record = dict(choices=[dict(delta=delta, finish_reason=finish)], **extra)
            return b"data: " + json.dumps(record).encode() + b"\n\n"

        data = (b": keep-alive\n\n" + event("") + event("a") + event("b") + event("", "length", stbl=dict(ids=[1, 2]))
                + b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n')
        response = Response(data)
        # Count bytes consumed at the first timestamp, independent of scheduler timing.
        with patch.object(probe, "monotonic", response.tell):
            text, first, _, _ = probe.streamed(response, 1)
        self.assertEqual(text, "ab")
        self.assertEqual(first, data.index(event("b")))

    def test_inconsistent_turn(self):
        row = dict(prompt=[1, 2], cached_tokens=0, calls=[dict(offset=0, length=2, start=1, end=2)],
                   how="fresh", reported_prefill=2, start=1, first=3, end=4, position=2,
                   ids=[4], logits_sha256="a", continuation_logits_sha256=[], content="b")
        probe.check_turn(deepcopy(row), [1, 2], 0, 5, 4, "b")
        for changes in (dict(prompt=[1, 3]), dict(cached_tokens=1), dict(reported_prefill=1),
                        dict(first=1), dict(position=1), dict(content="x")):
            with self.assertRaises(AssertionError):
                probe.check_turn(deepcopy(row | changes), [1, 2], 0, 5, 4, "b")

    def test_child_ends_with_the_runner(self):
        def children():
            return [int(line.split()[0]) for line in processes() if "prefill_latency_child" in line and tmp in line]

        def wait_until(done):
            deadline = time.monotonic() + 20
            while not done() and time.monotonic() < deadline:
                time.sleep(0.05)
            return done()

        with tempfile.TemporaryDirectory() as tmp:
            runner = subprocess.Popen([sys.executable, "-B", probe.__file__, "--mock", "--scenario", "sessions"],
                                      env=dict(os.environ, TMPDIR=tmp), stdout=subprocess.DEVNULL)
            try:
                self.assertTrue(wait_until(children))
                runner.kill()  # no cleanup in the runner can stop the server now
                runner.wait()
                self.assertTrue(wait_until(lambda: not children()), "the server outlived its runner")
            finally:
                runner.kill()
                runner.wait()
                for pid in children():
                    os.kill(pid, signal.SIGKILL)

    def test_terminal_input_timeout(self):
        def expired(*_):
            raise AssertionError("writing to the terminal ignored the timeout")

        master, slave = os.openpty()
        old = signal.signal(signal.SIGALRM, expired)
        try:
            tty.setraw(slave)
            os.set_blocking(master, False)
            # Show one prompt and exit. Nothing reads the message after that.
            chat = subprocess.Popen([sys.executable, "-c", "print('>>> ', end='')"], stdin=slave, stdout=subprocess.PIPE)
            with chat, tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(timeout=1)
                run = probe.Run(args, Path(tmp), None, chat, master, time.monotonic(), "chat", dict(turns=[]))
                chat.wait()
                signal.alarm(10)
                with self.assertRaisesRegex(TimeoutError, "terminal input"):
                    run.turn("fresh", [probe.user("a" * 200000)])
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
            os.close(master)
            os.close(slave)

    def test_library_reports_mtp(self):
        # A library that ignores STBL_DSPARK must not be filed under the requested mode.
        for requested in (False, True):
            with (tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, STBL_DSPARK=str(int(requested)),
                                                                 STBL_METAL_BF16_TILES="0"),
                  patch.object(child.cli, "metal_copies"), patch.object(child.serve, "log"),
                  patch.object(server_http_mock.Library, "do_draft_lazy", lambda *_: not requested)):
                root = Path(tmp)
                server_http_mock.checkpoint(root / "fixture")
                (root / "mock").touch()
                (root / "observer.json").write_text(json.dumps(dict(bf16_tiles_requested=False)))
                args = SimpleNamespace(lib=server_http_mock.API, ctx=256, state_dir=tmp, session_budget_gib=1,
                                       max_prefixes=1, prefix_min=64)
                with patch.object(child.serve, "CKPT", str(root / "fixture")), child.mock_library():
                    child.ObservedEngine(args)
                opened = json.loads((root / "trace.jsonl").read_text())
                self.assertEqual(opened["draft"], not requested)
                self.assertIs(opened["bf16_tiles_requested"], False)
                with patch.dict(os.environ, STBL_METAL_BF16_TILES="1"), self.assertRaisesRegex(ValueError, "BF16"):
                    child.ObservedEngine(args)

    def test_metal_settings_stay_out(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, STBL_CTX_X="1", MTL_SHADER_VALIDATION="1",
                                                               METAL_DEVICE_WRAPPER_TYPE="1"),
              patch.object(probe.subprocess, "Popen", side_effect=OSError) as start, self.assertRaises(OSError)):
            args = SimpleNamespace(root=Path(tmp), ckpt="c", lib="l", prompt="p", ctx=2048, mock=True, mtp=0, layer_bytes=0)
            with probe.launch(args, dict(runs=[]), "run"):
                pass
        inherited = {k for k in start.call_args.kwargs["env"] if k.startswith(("STBL_", "MTL_", "METAL_"))}
        self.assertEqual(inherited, {"STBL_METAL_ROOT", "STBL_DSPARK", "STBL_METAL_LAYER_PREFILL"})

    def test_library_replaced_during_a_run(self):
        # Take the native branch of main() with stand-ins for the machine and the scenario.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server_http_mock.checkpoint(root / "model")
            for store, manifest in ((".f11", "f11.manifest"), (".f11res", "res.manifest")):
                Path(f"{root / 'model'}{store}").mkdir()
                Path(f"{root / 'model'}{store}", manifest).touch()
            lib = root / "libstbl-metal.dylib"
            argv = ["prefill_latency.py", "--lib", str(lib), "--ckpt", str(root / "model"), "--scenario", "fresh"]
            for replacement in (b"first", b"second"):
                lib.write_bytes(b"first")
                out = StringIO()
                with (patch.object(sys, "argv", argv), patch.object(sys, "platform", "darwin"), redirect_stdout(out),
                      patch.object(probe, "benchmark_lock", nullcontext), patch.object(signal, "signal"),
                      patch.object(child.cli, "copies_state", lambda ckpt, steps, metal: [(s, "done", "") for s in steps]),
                      patch.object(probe, "fresh", lambda *_: lib.write_bytes(replacement))):
                    if replacement == b"first":
                        probe.main()
                    else:
                        with self.assertRaisesRegex(AssertionError, "changed during the run"):
                            probe.main()
                report = json.loads(out.getvalue())
                self.assertEqual((report["backend"], report["completed"]), ("metal", replacement == b"first"))
                self.assertEqual(set(report["stores"]), {"f11", "f11res"})

    def test_host_flags(self):
        counters = dict(compressions=0, swapins=0, swapouts=0, swap_used_mb=0, pageouts=0, pressure_level=1)
        host = dict(power="AC", thermal_warning=False, revision="a")
        run = dict(preflight=dict(end=counters), vm_end=counters.copy(), host=host, host_end=host.copy())
        self.assertEqual(probe.host_flags(run), [])
        run["vm_end"].update(swapouts=1, pressure_level=2)
        run["host_end"].update(power="battery", thermal_warning=None)
        self.assertCountEqual(probe.host_flags(run), ["pressure", "swapouts", "power", "thermal"])


if __name__ == "__main__":
    unittest.main()
