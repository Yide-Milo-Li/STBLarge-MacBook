"""Replay Qwen4 training prompts through run, terminal chat and loopback serve."""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import select
import signal
import stat
import struct
import subprocess
import sys
import tempfile
from time import monotonic, sleep, time_ns
import tty
import uuid

from run_suite_session import BUSY, busy, environment, local_changes, revision, sample, sha256_file, wait_for_vm_quiet
from prefill_arms import add_arm, arm_settings, check_library
from prefill_latency_evidence import host_flags
from test_server_http import CHAT, HERE, HOST, MODEL, STATS, STBL, events, ready, user

ROOT = STBL.parent
MIXES = {"prose": ["en-story-2", "en-story-4", "en-essay-1"],
         "code": ["code-c-1", "code-py-3", "code-js-1"]}
FOLLOW = "What should I do next?"
CAP = 4
PROMPT = b">>> "


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def make_prompt(fmt, mix, tokens):
    """Cut text, never token IDs, so all frontends receive the same user message."""
    train = json.loads((ROOT / "scripts/prompts_train.json").read_text(encoding="utf-8"))
    block = " ".join(train[key] for key in MIXES[mix]) + " "
    text = block

    def count(n):
        return len(fmt.encode_ids([user(text[:n].rstrip())]))

    while count(len(text)) < tokens:
        text *= 2
    lo, hi = 1, len(text)
    while lo <= hi:
        n = (lo + hi) // 2
        size = count(n)
        if size == tokens:
            return text[:n].rstrip()
        if size < tokens:
            lo = n + 1
        else:
            hi = n - 1
    # A BPE merge can change more than one token when the final character
    # changes. Fill a skipped length with whole words and check the encoding.
    if hi > 0:
        candidate = text[:hi].rstrip() + " a" * (tokens - count(hi))
        if len(fmt.encode_ids([user(candidate)])) == tokens:
            return candidate
    raise ValueError(f"cannot make a {tokens}-token chat prompt with this tokenizer")


def same(a, b):
    for key in ("prompt_sha256", "ids", "logits_sha256", "continuation_logits_sha256", "text_sha256", "position"):
        assert a[key] == b[key], f"{a['case']} and {b['case']} differ in {key}"


def check_turn(row, expected, sent, done, visible, text, cancel=None):
    assert row.pop("prompt") == expected, "prompt or retained history differs"
    row["prompt_sha256"] = digest(expected)
    row["prompt_tokens"] = len(expected)
    offset = row["cached_tokens"]
    for call in row["calls"]:
        assert call["offset"] == offset and call["length"] > 0
        offset += call["length"]
        start, end = call.pop("start"), call.pop("end")
        assert sent <= start <= end <= done
        call["seconds"] = end - start
        call["start_s"] = start - sent
    assert row["calls"] and offset <= len(expected)
    row["new_tokens"] = offset - row["cached_tokens"]
    row["unfed_tokens"] = len(expected) - offset
    # Engine.turn excludes a newly created system snapshot from its own
    # prefill counters. Its C calls still belong to this request.
    prefix = row["calls"][0]["length"] if row["how"] == "fresh, prefix new" else 0
    assert row["new_tokens"] == prefix + row["reported_prefill"]
    first, entered, ended = (row.pop(k) for k in ("first", "start", "end"))
    assert sent <= entered <= ended <= done
    if row["ids"]:
        assert end <= first <= ended and row["logits_sha256"]
        assert len(row["continuation_logits_sha256"]) == len(row["ids"]) - 1
        assert offset == len(expected) and row["position"] == offset + len(row["ids"]) - 1
    else:
        assert cancel and first is None and row["position"] == offset < len(expected)
        assert row["pending"] == row["unfed_tokens"] + 1
    if visible is not None:
        assert first is not None and first <= visible <= done
    if cancel is not None:
        call = row["calls"][0]
        assert call["start_s"] <= cancel - sent <= call["start_s"] + call["seconds"], "missed in-flight cancellation"
        row.update(cancel_after_s=cancel - sent, cancel_engine_s=ended - cancel, cancel_ready_s=done - cancel)
    content = row.pop("content")
    if text is not None:
        assert text.strip() == content.strip(), "visible reply differs from the parsed completion"
        assert not content.strip() or visible is not None
    row.update(ttft_s=first - sent if first else None, engine_ttft_s=first - entered if first else None,
               first_text_s=visible - sent if visible else None, elapsed_s=done - sent,
               text_sha256=hashlib.sha256(content.strip().encode()).hexdigest())
    return content


def terminal_output(stdout, interactive, timeout):
    """Read the actual flushed bytes up to the next prompt, or EOF for -p."""
    end, first, data = monotonic() + timeout, None, b""
    while True:
        if not select.select([stdout], [], [], max(0, end - monotonic()))[0]:
            raise TimeoutError("waiting for terminal output")
        part = os.read(stdout.fileno(), 65536)
        if not part:
            assert not interactive, "chat exited before the next prompt"
            break
        data += part
        if first is None and data.strip() and data != PROMPT:
            first = monotonic()
        if interactive and (data == PROMPT or data.endswith(b"\n" + PROMPT)):
            data = data[:-len(PROMPT)]
            break
    return data.decode(), first if data.strip() else None


def streamed(response, timeout):
    parts, first, stats, usage = [], None, None, None
    # events() discards comment heartbeats. The initial assistant role and
    # the final usage record also carry no text.
    for event in events(response, timeout):
        if not event["choices"]:
            usage = event["usage"]
            continue
        choice, = event["choices"]
        piece = choice["delta"].get("content")
        if piece:
            if first is None:
                first = monotonic()
            parts.append(piece)
        if choice["finish_reason"]:
            stats = event["stbl"]
    assert stats and usage
    return "".join(parts), first, stats, usage


class Run:
    def __init__(self, args, state, log, process, master, launched, name, result):
        self.args, self.state, self.process = args, state, process
        self.master, self.launched, self.result = master, launched, result
        self.trace = state / "trace.jsonl"
        self.name = name
        if name.startswith("http"):
            self.client = ready(process, log, args.timeout)
        elif master is not None:
            terminal_output(process.stdout, True, args.timeout)

    def type(self, data):
        """Write to the terminal. A chat that stopped reading must not block the runner."""
        deadline = monotonic() + self.args.timeout
        while data:
            if not select.select([], [self.master], [], max(0, deadline - monotonic()))[1]:
                raise TimeoutError("chat stopped reading its terminal input")
            data = data[os.write(self.master, data):]

    def interrupt(self, action):
        deadline = monotonic() + self.args.timeout
        while not (self.state / "in-flight").exists():
            if self.process.poll() is not None or monotonic() >= deadline:
                raise TimeoutError("first prefill call did not start")
            sleep(0.002)
        sleep(0.01)  # the child signals just before entering the synchronous call
        sent = monotonic()
        action()
        return sent

    def turn(self, case, messages, *, sid="test", stream=False, cut=False, cap=CAP, **options):
        sent, cancel, stats = monotonic(), None, None
        if self.name.startswith("http"):
            body = dict(model=MODEL, conversation_id=sid, messages=messages, max_tokens=cap,
                        stream=stream, stbl_ids=True, **options)
            if stream:
                body["stream_options"] = {"include_usage": True}
            if cut:
                conn = HTTPConnection(HOST, self.client.port, timeout=self.args.timeout)
                try:
                    conn.request("POST", CHAT, json.dumps(body).encode(), {"Content-Type": "application/json"})
                    cancel = self.interrupt(conn.close)
                finally:
                    conn.close()
                # This endpoint takes the engine lock. It cannot answer until
                # the disconnected turn has finished updating its session.
                assert self.client.json(STATS)["current"] == sid
                text = visible = None
            elif stream:
                with self.client.request(CHAT, body) as response:
                    text, visible, stats, usage = streamed(response, self.args.timeout)
            else:
                reply = self.client.json(CHAT, body)
                text = reply["choices"][0]["message"]["content"]
                visible = monotonic() if text else None
                stats, usage = reply["stbl"], reply["usage"]
        else:
            if self.master is not None:
                self.type((messages[-1]["content"] + "\n").encode())
                if cut:
                    cancel = self.interrupt(lambda: self.process.send_signal(signal.SIGINT))
            else:
                sent = self.launched
            text, visible = terminal_output(self.process.stdout, self.master is not None, self.args.timeout)
        done = monotonic()
        lines = self.trace.read_text().splitlines()
        assert len(lines) == len(self.result["turns"]) + 2
        row = dict(case=case, stream=stream, **json.loads(lines[-1]))
        if self.name.startswith("http") and not cut:
            assert stats, "missing HTTP turn statistics"
            assert stats["ids"] == row["ids"] and stats["conversation_id"] == sid
            assert stats["prompt_tokens"] == usage["prompt_tokens"] == len(row["prompt"])
            assert stats["cached_tokens"] == usage["prompt_tokens_details"]["cached_tokens"] == row["cached_tokens"]
            assert stats["gen_tokens"] == usage["completion_tokens"] == len(row["ids"])
        content = check_turn(row, self.args.fmt.encode_ids(messages), sent, done, visible, text, cancel)
        self.result["turns"].append(row)
        return row, content


@contextmanager
def launch(args, report, name, chunk=None, cancel=False):
    state = args.root / name
    state.mkdir()
    server, chat = name.startswith("http"), name.startswith("chat")
    cmd = [sys.executable, "-B", str(HERE / "prefill_latency_child.py"), str(os.getpid()), str(state),
           "serve" if server else "run", str(args.ckpt), "--backend", "metal", "--lib", str(args.lib),
           "--ctx", str(args.ctx), "--state-dir", str(state)]
    if chunk is not None:
        cmd.extend(["--prefill-chunk-s", str(chunk)])
    if server:
        cmd.extend(["--host", HOST, "--port", "0", "--served-model-name", MODEL, "--session-disk-gib", "0", "--no-warm"])
        if name.startswith(("http-sessions", "http-cancel")):
            cmd.extend(["--slot-save-path", str(state / "slots")])
        if args.mock:
            cmd.extend(["--heartbeat-s", "0.01"])
    else:
        cmd.extend(["-n", str(CAP)])
        if not chat:
            cmd.extend(["-p", args.prompt])
    if cancel:
        (state / "cancel").touch()
    if args.mock:
        (state / "mock").touch()
    # Metal's own variables turn on validation, capture and the HUD, which change the timing.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STBL_", "MTL_", "METAL_", "MOCK_", "DYLD_"))}
    env.update(HF_HUB_OFFLINE="1", XDG_STATE_HOME=str(state), STBL_METAL_ROOT=str(STBL),
               STBL_DSPARK=str(args.mtp), STBL_METAL_LAYER_PREFILL=str(int(bool(args.layer_bytes))))
    if args.layer_bytes:
        env["STBL_METAL_LAYER_PREFILL_BYTES"] = str(args.layer_bytes)
    if getattr(args, "arm", None):
        env.update(arm_settings(args.arm, args.layer_bytes))
    result = dict(name=name, turns=[])
    report["runs"].append(result)
    if not args.mock:
        result["preflight"] = wait_for_vm_quiet(sample, 60)
        result["host"] = environment()
        assert result["host"]["power"] == "AC" and result["host"]["processes_listed"] and not busy(BUSY), (
            "need a quiet host on AC")
    log = state / "stderr"
    master = slave = None
    process = None
    try:
        # A terminal on stdin selects the real REPL. Raw mode avoids the
        # terminal driver's canonical line limit on long training prompts.
        if chat:
            master, slave = os.openpty()
            tty.setraw(slave)
            os.set_blocking(master, False)
        with log.open("wb") as stderr:
            launched = monotonic()
            process = subprocess.Popen(cmd, stdin=slave if chat else subprocess.DEVNULL, env=env,
                                       pass_fds=() if args.mock else (args.lock,),
                                       stdout=subprocess.DEVNULL if server else subprocess.PIPE, stderr=stderr)
            run = Run(args, state, log, process, master, launched, name, result)
            yield run
            if server:
                process.terminate()
            if chat:
                run.type(b"/bye\n")
            assert process.wait(args.timeout) == 0
            opened = json.loads(run.trace.read_text().splitlines()[0])
            assert opened["chunk_s"] == (chunk if chunk is not None else 0 if server else 3)
            assert opened["streams_only"] == server and opened["draft"] == bool(args.mtp)
            if getattr(args, "arm", None):
                expected = arm_settings(args.arm, args.layer_bytes)
                assert opened["prefill_settings"] == expected, "child opened under different prefill settings"
                assert all(c["prefill_settings"] == expected for t in result["turns"] for c in t["calls"]), (
                    "child prefill settings changed")
            result.update(opened)
    except BaseException:
        if log.exists():
            print(log.read_text(errors="replace")[-3000:], file=sys.stderr)
        raise
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdout:
                process.stdout.close()
            result["exit"] = process.returncode
        if master is not None:
            os.close(master)
            os.close(slave)
        if not args.mock:
            result["vm_end"] = sample(pressure=True)
            result["host_end"] = environment()
            result["flags"] = host_flags(result)


def fresh(args, report):
    messages = [user(args.prompt)]
    control = None
    for name, chunk in (("run", None), ("chat", None), ("chat-zero", 0), ("http-json", None),
                        ("http-json-three", 3), ("http-stream", None), ("http-stream-three", 3)):
        with launch(args, report, name, chunk) as run:
            row, _ = run.turn("fresh", messages, stream="stream" in name)
            assert row["how"] == "fresh" and row["new_tokens"] == args.tokens
            lengths = [c["length"] for c in row["calls"]]
            if name in ("chat", "http-stream-three"):
                if args.tokens >= 1024:
                    assert lengths[0] == 512 and len(lengths) > len(control["calls"])
            elif control:
                assert lengths == [c["length"] for c in control["calls"]]
            if control:
                same(control, row)
            else:
                control = row


def history(messages, answer):
    return [*messages, {"role": "assistant", "content": answer}, user(FOLLOW)]


def cancellation(args, report):
    messages = [user(args.prompt)]
    for split in (True, False):
        label = "pieces" if split else "whole"
        terminal = None
        for http in (False, True):
            name = ("http-" if http else "chat-") + "cancel-" + label
            chunk = (3 if split else None) if http else (None if split else 0)
            with launch(args, report, name, chunk, cancel=True) as run:
                cut, answer = run.turn("cancel", messages, stream=http, cut=True)
                if split:
                    assert cut["position"] == 512 and not cut["ids"] and not answer
                    assert cut["stopped"] == "client left" and cut["ttft_s"] is None
                else:
                    # With no piece boundaries the first generated token can
                    # already be committed when the decode checks alive().
                    assert cut["position"] == args.tokens and len(cut["ids"]) == 1
                continuation = history(messages, answer)
                resumed, _ = run.turn("recover", continuation, stream=http)
                assert resumed["how"].startswith("resumed") and resumed["cached_tokens"] > 0
                if split:
                    assert resumed["cached_tokens"] == cut["position"]
                if http:
                    assert terminal is not None, "missing terminal recovery for " + label
                    same(terminal, resumed)
                    clean, _ = run.turn("clean", continuation, sid="clean")
                    assert clean["how"] == "fresh" and not clean["cached_tokens"]
                    same(clean, resumed)
                    # Damaged MTP state would only change later drafts, never these logits.
                    assert clean["history_state_sha256"] and clean["history_state_sha256"] == resumed["history_state_sha256"], (
                        "saved history differs after cancellation")
                else:
                    terminal = resumed


def sessions(args, report):
    with launch(args, report, "http-sessions") as run:
        def save(sid, filename):
            response = run.client.json(f"/slots/{sid}?action=save", {"filename": filename})
            assert response["n_written"] > 0
            return response

        # Use a one-token answer that round-trips through the Qwen4 history
        # encoder without whitespace trimming. The follow-up uses real logits.
        letter, = run.client.json("/tokenize", {"content": "A"})["tokens"]
        first = [user("Name the first letter of the alphabet.")]
        turn, answer = run.turn("start", first, cap=1, logit_bias={letter: 100})
        assert answer == "A" and turn["ids"] == [letter]
        saved = save("test", "before")
        follow = history(first, answer)
        live, _ = run.turn("live", follow, min_tokens=CAP)
        if not args.mtp:
            save("test", "live")
        restored = run.client.json("/slots/test?action=restore", {"filename": "before"})
        assert restored["n_restored"] == saved["n_saved"] and restored["n_read"] == saved["n_written"]
        replay, _ = run.turn("restored", follow, min_tokens=CAP)
        if not args.mtp:
            save("test", "replay")
        for row in (live, replay):
            assert row["how"] == "resumed" and row["cached_tokens"] == turn["position"]
        clean, _ = run.turn("clean", follow, sid="clean", min_tokens=CAP)
        assert clean["how"] == "fresh" and not clean["cached_tokens"]
        same(live, replay)
        same(clean, replay)
        assert live["history_state_sha256"] == replay["history_state_sha256"] == clean["history_state_sha256"]
        # Auto-draft state includes measured round times. Compare the whole
        # post-decode image only when that time-dependent policy is absent.
        if not args.mtp:
            states = [sha256_file(run.state / "slots" / f"{f}.state") for f in ("live", "replay")]
            assert states[0] == states[1], "serialized state differs after continuation"
            run.result["continued_state_sha256"] = states[0]

        system = "Answer each question in clear English and explain the reasoning behind your answer. " * 6
        a = [dict(role="system", content=system + "Use metric units."), user("How far is a mile?")]
        b = [dict(role="system", content=system + "Use imperial units."), a[1]]
        new, _ = run.turn("prefix-new", a, sid="new", min_tokens=CAP)
        hit, _ = run.turn("prefix-hit", a, sid="hit", min_tokens=CAP)
        changed, _ = run.turn("prefix-changed", b, sid="hit", min_tokens=CAP)
        again, _ = run.turn("prefix-original", a, sid="hit", min_tokens=CAP)
        assert changed["prompt_sha256"] != new["prompt_sha256"]
        for row in (new, changed):
            assert row["how"] == "fresh, prefix new" and row["cached_tokens"] == 0
        for row in (hit, again):
            assert row["how"] == "fresh, prefix hit" and row["cached_tokens"] == len(args.fmt.prefix_ids(a))
            same(new, row)
            assert row["history_state_sha256"] == new["history_state_sha256"]


def inputs(args, steps):
    """What every process of a report must share. Each engine start compiles the checkout's shaders again."""
    found = dict(revision=revision(ROOT), local_changes=local_changes(ROOT),
                 tokenizer_sha256=sha256_file(args.ckpt / "tokenizer-compat/tokenizer.json"))
    if not args.mock:
        found["library_sha256"] = sha256_file(args.lib)
        if args.arm:
            from prefill_cases import engine_identity
            found["build"] = engine_identity(args.ckpt, args.lib)
        found["stores"] = {s["name"]: sha256_file(Path(str(args.ckpt) + s["copy"]) / s["done"]) for s in steps}
        found["shaders"] = {str(p.relative_to(STBL)): sha256_file(p)
                            for d in ("metal/compute", "models/qwen4_moe/metal")
                            for p in sorted((STBL / d).glob("*.metal"))}
    return found


@contextmanager
def benchmark_lock():
    import fcntl

    # Share the lock used by stbl/metal/compute/benchmark_lock.h.
    fd = os.open(f"/tmp/stbl-metal-benchmark-{os.getuid()}.lock",
                 os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError("unsafe benchmark lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--lib", type=Path)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--scenario", choices=("all", "fresh", "sessions", "cancel"), default="all")
    parser.add_argument("--tokens", type=int, default=1024, help="encoded prompt length including the chat template")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--mix", choices=MIXES, default="prose")
    parser.add_argument("--mtp", type=int, choices=(0, 1), default=0)
    parser.add_argument("--layer-bytes", type=int, default=0, help="request layer prefill with this byte budget")
    add_arm(parser)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if not __debug__ or args.timeout <= 0 or args.tokens < 128 or args.ctx < max(1024, args.tokens + 128):
        parser.error("enable assertions, use a positive timeout, at least 128 tokens and ctx >= max(1024, tokens + 128)")
    if args.scenario in ("all", "cancel") and args.tokens < 1024:
        parser.error("cancellation needs at least 1024 prompt tokens")
    if not 0 <= args.layer_bytes < 2**64 or (args.mock and (args.ckpt or (args.layer_bytes and not args.arm))):
        parser.error("--mock takes no checkpoint and requires --arm for a layer budget, use uint64 bytes")
    if args.arm:
        try:
            arm_settings(args.arm, args.layer_bytes)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.mock and (not args.ckpt or not args.lib.is_file() or sys.platform != "darwin"):
        parser.error("native runs require macOS, --lib FILE and --ckpt DIR")
    if args.arm and not args.mock:
        try:
            check_library(args.lib, args.arm)
        except ValueError as exc:
            parser.error(str(exc))
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    lock = nullcontext() if args.mock else benchmark_lock()
    with tempfile.TemporaryDirectory() as tmp, lock as args.lock:
        args.root = Path(tmp)
        sys.path.insert(0, str(STBL))
        import cli
        import model_registry

        steps = []
        if args.mock:
            import server_http_mock
            args.ckpt, args.lib = args.root / "fixture", Path(server_http_mock.API)
            server_http_mock.checkpoint(args.ckpt)
        else:
            args.lib, args.ckpt = args.lib.absolute(), args.ckpt.absolute()
            steps = cli.require_metal_model(str(args.ckpt))
            if any(status != "done" for _, status, _ in cli.copies_state(str(args.ckpt), steps, metal=True)):
                parser.error("prepare both adjacent Metal stores before measuring")
        args.fmt = model_registry.Format(str(args.ckpt))
        args.prompt = make_prompt(args.fmt, args.mix, args.tokens)
        measured = inputs(args, steps)
        report = dict(backend="mock" if args.mock else "metal", **measured,
                      tokenizer_pin=model_registry.entry("qwen4_moe")["revision"] if not args.mock else None,
                      mix=MIXES[args.mix], tokens=args.tokens, ctx=args.ctx, mtp=args.mtp, layer_bytes=args.layer_bytes,
                      scenario=args.scenario, runs=[], completed=False)
        if args.arm:
            report.update(arm=args.arm, session=uuid.uuid4().hex, activation="unverified", started_ns=time_ns())
        try:
            for name, fn in (("fresh", fresh), ("sessions", sessions), ("cancel", cancellation)):
                if args.scenario in ("all", name):
                    fn(args, report)
            assert inputs(args, steps) == measured, "the checkout, library, tokenizer or stores changed during the run"
            report["completed"] = True
        finally:
            if args.arm:
                report["finished_ns"] = time_ns()
            print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
