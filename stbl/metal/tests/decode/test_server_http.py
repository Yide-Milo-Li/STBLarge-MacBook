"""Run the Metal server over loopback with --mock or --lib LIB --ckpt DIR."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
STBL = HERE.parents[3] / "stbl"
HOST, MODEL, CTX = "127.0.0.1", "metal-http", 256
CHAT, STATS = "/v1/chat/completions", "/v1/stbl/stats"


def child():
    sys.path.insert(0, str(STBL))
    import serve

    # Port zero lets the OS reserve the port until shutdown. Observe it after
    # the real listen call since serve logs the requested port (zero).
    listen = serve.listen_queue

    def announce(server):
        listen(server)
        print(f"bound port {server.server_port}", file=sys.stderr, flush=True)

    serve.listen_queue = announce
    library = nullcontext()
    mock = sys.argv.pop(1) == "--mock-child"
    if mock:
        import server_http_mock
        serve.backends.SYSTEM = "Darwin"
        sys.argv.extend(["--lib", server_http_mock.API])
        library = server_http_mock.install()
    with library:
        if mock:
            lib = serve.ctypes.CDLL(server_http_mock.API)
            limited = lib.stbl_metal_open_with_limits.call

            def open_with_limits(*args):
                if (Path(os.environ["STBL_STATE_DIR"]) / "cache-manifest.json").exists():
                    lib.capacity = 1  # the restart has less room than the two-key manifest
                print(f"mock: Metal expert cache {lib.capacity} slots with limits", file=sys.stderr, flush=True)
                return limited(*args)

            lib.stbl_metal_open_with_limits.call = open_with_limits
        serve.main()


class Client:
    def __init__(self, port, timeout):
        self.port, self.timeout = port, timeout

    @contextmanager
    def request(self, path, body=None):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        with closing(HTTPConnection(HOST, self.port, timeout=self.timeout)) as conn:
            conn.request("GET" if body is None else "POST", path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                yield response

    def json(self, path, body=None, status=200):
        with self.request(path, body) as response:
            data = response.read()
            assert response.status == status, (path, response.status, data[:500])
            assert response.headers.get_content_type() == "application/json"
            return json.loads(data)

    def drafts(self):
        """The draft tokens verified and accepted since the server started."""
        with self.request("/metrics") as response:
            assert response.status == 200
            metrics = response.read().decode()
        counts = []
        for kind in ("draft", "accepted"):
            name = f'stblarge:spec_decode_num_{kind}_tokens_total{{model_name="{MODEL}"}} '
            value, = [int(row.split()[-1]) for row in metrics.splitlines() if row.startswith(name)]
            counts.append(value)
        return counts

    def abandon(self, body):
        """Send a whole chat request and leave without reading the reply."""
        with closing(HTTPConnection(HOST, self.port, timeout=self.timeout)) as conn:
            conn.request("POST", CHAT, json.dumps(body).encode(), {"Content-Type": "application/json"})

    def declared_length(self, body, length):
        """End the sending side after the supplied bytes, even for an invalid length."""
        with closing(HTTPConnection(HOST, self.port, timeout=self.timeout)) as conn:
            conn.putrequest("POST", CHAT)
            conn.putheader("Content-Length", str(length))
            conn.endheaders(body)
            conn.sock.shutdown(socket.SHUT_WR)
            with conn.getresponse() as response:
                return response.status, json.loads(response.read())


def ready(process, log, timeout):
    deadline = time.monotonic() + timeout
    client = None
    while time.monotonic() < deadline:
        assert process.poll() is None, "server exited during startup"
        if client is None:
            bound = re.search(r"^bound port (\d+)$", log.read_text(), re.M)
            if bound:
                client = Client(int(bound[1]), timeout)
        if client is not None:
            with client.request("/health") as response:
                data = json.loads(response.read())
                if response.status == 200:
                    assert data["ok"] and data["status"] == "ok", data
                    return client
                assert response.status == 503 and data["error"]["message"] == "Loading model", data
        time.sleep(0.05)
    raise TimeoutError("server did not become healthy")


def launch(args, state, draft, *, parallel=False):
    state.mkdir(exist_ok=True)
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--mock-child" if args.mock else "--child",
           "--model", args.ckpt, "--served-model-name", MODEL, "--ctx", str(CTX), "--host", HOST, "--port", "0",
           "--state-dir", state, "--slot-save-path", state / "slots",
           "--server-dev-mode"]  # answers STATS
    if args.tiered_kv and not parallel:
        cmd.extend(["--session-budget-gib", "0", "--session-disk-gib", "1"])
    else:
        cmd.extend(["--session-disk-gib", "0"])
    # Naming the backend runs the Metal startup checks on every host, as macOS does.
    # The mock's --lib is stbl_api.cpp, and no shaders lie beside that source file.
    cmd.extend(["--backend", "metal-qwen4"] if args.mock else ["--lib", args.lib])
    if args.reserve is not None:
        cmd.extend(["--reserve", str(args.reserve)])
    env = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
    env["STBL_METAL_ROOT"] = str(STBL) if args.mock else os.environ.get("STBL_METAL_ROOT", str(STBL))
    env["STBL_DSPARK"] = str(int(draft))
    if args.tiered_kv:
        env.update(STBL_METAL_KV_HOT="4", STBL_METAL_KV_DIR=str(state))
    if draft:
        # As in test_draft_entry.py, price extra columns cheaply. /metrics
        # must still show that the server actually verified a proposal.
        env.update(STBL_CONF_DYN_VER="0", STBL_VPRIOR_AS="0.1,0.00001", STBL_VCOST_CARRY="0")
    return cmd, env


def refuse_parallel(args, state):
    cmd, env = launch(args, state, False, parallel=True)
    run = subprocess.run(cmd + ["--parallel", "2"], env=env, timeout=args.timeout, capture_output=True, text=True)
    assert run.returncode == 1 and "not supported on Metal: --parallel 2." in run.stderr, run.stderr
    assert "listening on" not in run.stderr and "load failed" not in run.stderr, run.stderr


@contextmanager
def server(args, state, draft):
    cmd, env = launch(args, state, draft)
    log = state / "server.log"
    with log.open("wb") as output:
        process = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, env=env)
        try:
            yield ready(process, log, args.timeout)
            assert process.poll() is None, "server exited before SIGTERM"
            process.send_signal(signal.SIGTERM)
            assert process.wait(args.timeout) == 0
            text = log.read_text()
            assert "exit: cache manifest" in text and "Traceback" not in text
            if args.mock or args.reserve is not None:
                source = "mock" if args.mock else "stbl"
                assert (f"{source}: Metal expert cache " in text) == bool(args.reserve), text
                if args.reserve:
                    assert f"reserve {args.reserve:.17g} GiB" in text, text
            if args.tiered_kv:
                assert not list((state / "sessions").rglob("*.state")), "session spill survived shutdown"
                assert not list(state.glob(".stbl-kv-*")), "active KV file survived shutdown"
            if args.mock:
                assert text.count("mock stbl_close") == 1
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            print(log.read_text(errors="replace")[-5000:], file=sys.stderr)
            raise


def user(text):
    return {"role": "user", "content": text}


def refused(client, mock):
    status, reply = client.declared_length(b'{"messages":', 100)
    assert status == 400 and reply["error"]["message"] == "bad JSON", (status, reply)
    # The mock checkpoint has every vision file, so only the library can refuse.
    # A real one may be text only, and the server then names the missing files.
    no_images = "stbl_qv_open" if mock else "images: "
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    for body, why in [(b'{"messages":', "bad JSON"), (b"\xff", "UTF-8"), ({"messages": "no"}, "messages required"),
                      ({"messages": [user("hi")], "max_tokens": 0}, "max_tokens"),
                      ({"messages": [user("hi")], "max_tokens": CTX}, "maximum context length"),
                      ({"messages": [user([image])]}, no_images)]:
        error = client.json(CHAT, body, 400)["error"]
        assert error["type"] == "invalid_request_error" and error["code"] == 400 and why in error["message"], error
    stats = client.json(STATS)
    assert stats["sessions"] == stats["gen_tokens"] == stats["pos"] == 0, stats


def events(response, timeout):
    assert response.status == 200, (response.status, response.read()[:500])
    assert response.headers.get_content_type() == "text/event-stream" and response.chunked
    deadline = time.monotonic() + timeout
    while True:
        line = response.readline()
        assert line and response.readline() == b"\n", ("incomplete SSE event", line)
        if line.startswith(b":"):
            if time.monotonic() >= deadline:
                raise TimeoutError("only SSE heartbeats received")
            continue
        assert line.startswith(b"data: "), line
        if line == b"data: [DONE]\n":
            assert response.read() == b"", "data after [DONE]"
            return
        event = json.loads(line[6:])
        assert "error" not in event, event
        deadline = time.monotonic() + timeout
        yield event


def stream(client, body, disconnect=False):
    chunks = []
    with client.request(CHAT, dict(body, stream=True, stream_options={"include_usage": True})) as response:
        for event in events(response, client.timeout):
            assert event["object"] == "chat.completion.chunk" and event["model"] == MODEL
            assert event["conversation_id"] == body["conversation_id"]
            if chunks:
                assert event["id"] == chunks[0]["id"]
            chunks.append(event)
            if disconnect and event["choices"] and event["choices"][0]["delta"].get("content"):
                client.abandon(dict(body, conversation_id="queued"))  # this stream still holds the engine
                return  # close both response and socket during generation
    assert not disconnect, "stream ended before a content delta"
    *messages, finish, usage = chunks
    assert usage["choices"] == [] and finish["choices"][0]["finish_reason"] == "length"
    assert messages[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    for message in messages:
        choice, = message["choices"]
        assert choice["index"] == 0 and choice["finish_reason"] is None
    parts = [m["choices"][0]["delta"]["content"] for m in messages[1:]]
    assert len(parts) >= 2 and all(parts), parts
    text = "".join(parts)
    assert client.json("/detokenize", {"tokens": finish["stbl"]["ids"]})["content"] == text
    return text, finish["stbl"], usage["usage"]


def chat(client, sid, messages, cap, *, streamed=False, **options):
    body = dict(model=MODEL, conversation_id=sid, messages=messages, max_tokens=cap, stbl_ids=True, **options)
    if streamed:
        text, stats, usage = stream(client, body)
    else:
        reply = client.json(CHAT, body)
        assert reply["object"] == "chat.completion" and reply["conversation_id"] == sid and reply["model"] == MODEL
        choice, = reply["choices"]
        assert choice["finish_reason"] == "length" and choice["message"]["role"] == "assistant", choice
        text, stats, usage = choice["message"]["content"], reply["stbl"], reply["usage"]
    assert stats["conversation_id"] == sid and stats.get("seed") == options.get("seed"), stats
    assert stats["gen_tokens"] == len(stats["ids"]) == usage["completion_tokens"] == cap, stats
    assert stats["cached_tokens"] == usage["prompt_tokens_details"]["cached_tokens"]
    assert stats["prompt_tokens"] == usage["prompt_tokens"] == stats["cached_tokens"] + stats["prefill_tokens"]
    assert usage["total_tokens"] == stats["prompt_tokens"] + cap
    return text, stats


def check_warm(fresh, count, restart_log, mock=False):
    expected = count
    if restart_log is not None:
        # With --reserve each start sizes the cache from a fresh VM snapshot.
        # The manifest can outgrow the new cache, but warming must fill it.
        source = "mock" if mock else "stbl"
        capacities = re.findall(rf"^{source}: Metal expert cache (\d+) slots ", restart_log, re.MULTILINE)
        assert len(capacities) == 1 and int(capacities[0]) > 0, capacities
        capacity = int(capacities[0])
        if mock:
            assert capacity < count, "the restart did not exercise a smaller cache"
        expected = min(count, capacity)
        assert fresh["free_cache_slots"] == capacity - expected, (capacity, count, fresh)
    assert fresh["warmed"] == expected and fresh["sessions"] == fresh["pos"] == 0, (count, expected, fresh)


def exercise(args, state, draft):
    first = [user("Which comes first, A or B?")]
    other = [user("Count from 1 to 20, separated by commas.")]
    sample = dict(seed=123, temperature=1.0, top_k=2, min_tokens=8)
    with server(args, state, draft) as client:
        refused(client, args.mock)
        # A single forced letter round-trips exactly through the Qwen4
        # history encoder, which trims outer spaces on a replayed answer.
        letter, = client.json("/tokenize", {"content": "A"})["tokens"]
        answer, a = chat(client, "a", first, 1, logit_bias={letter: 100})
        assert answer == "A" and a["ids"] == [letter] and a["how"] == "fresh", a
        history = first + [{"role": "assistant", "content": answer}, user("List ten more letters.")]
        before = client.json(STATS)
        assert before["model"] == MODEL and before["ctx"] == CTX and before["current"] is True
        assert before["pos"] == a["prompt_tokens"] and before["sessions"] == 1
        content, b = chat(client, "b", other, 10, streamed=True, min_tokens=10)
        switched = client.json(STATS)
        assert switched["current"] is True and switched["sessions"] == 2 and switched["saves"] > before["saves"]
        assert b["how"] == "fresh" and b["cached_tokens"] == 0 and switched["pos"] == b["prompt_tokens"] + b["gen_tokens"] - 1
        saved = client.json("/slots/a?action=save", {"filename": "first"})
        assert saved["n_saved"] == a["pos"] and saved["n_written"] > 0
        continuation, resumed = chat(client, "a", history, 8, **sample)
        assert resumed["how"] == "resumed" and resumed["cached_tokens"] == before["pos"], resumed
        restored = client.json(STATS)
        assert restored["current"] is True and restored["resumed"] == 1 and restored["loads"] > switched["loads"]
        if args.tiered_kv:
            assert switched["spilled"] and restored["spill_loads"] > switched["spill_loads"]
            assert not restored["spill_lost"]
        assert restored["gen_tokens"] == sum(s["gen_tokens"] for s in (a, b, resumed))
        assert restored["prompt_tokens"] == sum(s["prefill_tokens"] for s in (a, b, resumed))
        assert restored["expert_hits"] + restored["expert_misses"] > 0
        verified, _ = client.drafts()
        assert (verified > 0 if draft else verified == 0), (draft, verified)

        # /v1/stbl/stats takes the same engine lock as generation. The token delta
        # after closing the stream is final, even when a forward was in flight.
        stream(client, dict(conversation_id="cut", messages=other, max_tokens=64, min_tokens=64), disconnect=True)
        cut = client.json(STATS)
        assert cut["current"] is True and 0 < cut["gen_tokens"] - restored["gen_tokens"] < 64, cut
        # Every turn so far had an option that makes the server pick from the
        # logits. Without one it takes the library's own greedy tokens, which
        # must give the same reply, with drafts verified on that path too.
        verified, _ = client.drafts()
        again, recovered = chat(client, "recovery", other, 10)
        assert (again, recovered["ids"]) == (content.strip(), b["ids"])
        total, accepted = client.drafts()
        assert (total > verified if draft else total == 0), (draft, verified, total)
        if args.mock and draft:
            assert 0 < accepted < total, "the fixture must have drafts both kept and rolled back"
        assert client.json(STATS)["requests"] == cut["requests"] + 1, "a client that left the queue got a turn"
    log = (state / "server.log").read_text()
    assert '"stopped": "client left"' in log and "queued: the client left before its turn" in log
    manifest = json.loads((state / "cache-manifest.json").read_text())
    keys = manifest["keys"]
    assert manifest["model"] == MODEL and keys and len(keys) == len(set(keys))
    assert all(type(k) is int and 0 <= k < 2**64 for k in keys)
    if args.mock:
        assert keys == [5, (2 << 32) | 7]

    with server(args, state, draft) as client:
        deadline = time.monotonic() + args.timeout
        fresh = client.json(STATS)
        while not fresh["warmed"] and time.monotonic() < deadline:
            time.sleep(0.1)
            fresh = client.json(STATS)
        check_warm(fresh, len(keys), (state / "server.log").read_text() if args.reserve else None, args.mock)
        loaded = client.json("/slots/a?action=restore", {"filename": "first"})
        assert loaded["n_restored"] == saved["n_saved"] and loaded["n_read"] == saved["n_written"]
        replay, repeated = chat(client, "a", history, 8, **sample)
        assert repeated["how"] == "resumed" and repeated["cached_tokens"] == before["pos"]
        assert (replay, repeated["ids"]) == (continuation, resumed["ids"])
        # Both restores could agree on the same broken snapshot. Feed the
        # complete history from position zero as an independent control.
        reference, full = chat(client, "control", history, 8, **sample)
        assert full["how"] == "fresh" and full["cached_tokens"] == 0
        assert (reference, full["ids"]) == (continuation, resumed["ids"])
        if args.mock:
            # This seed picks the runner-up at least once on the fixture.
            _, greedy = chat(client, "greedy", history, 8)
            assert greedy["ids"] != full["ids"], "the sampler returned the greedy sequence"
    print(f"draft={int(draft)} verified={total} accepted={accepted} warmed={fresh['warmed']} "
          f"manifest={len(keys)} seeded_ids={resumed['ids']}", flush=True)
    return a["ids"], b["ids"], content, resumed["ids"], continuation


def save_failures(args, state):
    """A sequence the engine cannot save fails one request, and costs no other conversation."""
    from server_http_mock import SAVE_ERROR, UNSAVABLE

    first = [user("Which comes first, A or B?")]
    other = [user("Count from 1 to 20, separated by commas.")]
    with server(args, state, True) as client:
        letter, = client.json("/tokenize", {"content": UNSAVABLE})["tokens"]

        def spoil(sid):
            """Leave the engine with a conversation it cannot save."""
            assert chat(client, sid, other, 2, logit_bias={letter: 100})[0] == UNSAVABLE * 2
            assert client.json(STATS)["current"] is True

        answer, kept = chat(client, "kept", first, 4)
        saved = client.json("/slots/kept?action=save", {"filename": "kept"})
        history = first + [{"role": "assistant", "content": answer}, user("List ten more letters.")]
        body = dict(model=MODEL, conversation_id="kept", messages=history, max_tokens=4)
        for streamed in (False, True):
            spoil("spoiled")
            error = client.json(CHAT, dict(body, stream=streamed), 500)["error"]
            assert error["type"] == "server_error" and error["message"] == f"stbl: {SAVE_ERROR}", error
            assert client.json(STATS)["current"] is False
            chat(client, f"independent-{streamed}", other, 4)
        _, resumed = chat(client, "kept", history, 4)
        assert resumed["how"] == "resumed" and resumed["cached_tokens"] == kept["prompt_tokens"] + kept["gen_tokens"] - 1, resumed

        spoil("spoiled")
        files = {path: path.read_bytes() for path in (state / "slots").iterdir()}
        error = client.json("/slots/spoiled?action=save", {"filename": "kept"}, 500)["error"]
        assert error["type"] == "server_error" and SAVE_ERROR in error["message"], error
        assert len(files) == 2 and files == {path: path.read_bytes() for path in (state / "slots").iterdir()}
        chat(client, "independent", other, 4)
        assert client.json("/slots/restored?action=restore", {"filename": "kept"})["n_restored"] == saved["n_saved"]
        _, restored = chat(client, "restored", history, 4)
        _, control = chat(client, "control", history, 4)
        assert restored["how"] == "resumed" and control["how"] == "fresh"
        assert resumed["ids"] == restored["ids"] == control["ids"]


def stopped(args, root):
    """Stop another run while its server is up. The server and its files must go too."""
    root.mkdir()
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--mock", "--timeout", str(args.timeout)]
    if args.tiered_kv:
        cmd.append("--tiered-kv")
    if args.reserve is not None:
        cmd.extend(["--reserve", str(args.reserve)])
    run = subprocess.Popen(cmd, env=dict(os.environ, TMPDIR=str(root)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline, bound = time.monotonic() + args.timeout, None
    while not bound and run.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
        for log in root.glob("*/off/server.log"):
            bound = re.search(r"^bound port (\d+)$", log.read_text(), re.M)
    run.terminate()
    assert run.wait(args.timeout) == 128 + signal.SIGTERM and bound, (run.returncode, bound)
    with socket.socket() as probe:
        assert probe.connect_ex((HOST, int(bound[1]))) != 0, "the server outlived its test run"
    assert not list(root.iterdir()), "the stopped run left its files"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="use a tiny CPU stand-in for the Metal library")
    mode.add_argument("--lib", type=Path, help="the built Metal engine library")
    parser.add_argument("--ckpt", type=Path, help="local Qwen4 checkpoint for --lib")
    parser.add_argument("--reserve", type=float, metavar="GIB", help="pass a reserve to the Metal server")
    parser.add_argument("--tiered-kv", action="store_true", help="four hot rows and disk-only idle sessions")
    parser.add_argument("--timeout", type=int, default=300, help="seconds for startup, socket I/O, warming and exit")
    args = parser.parse_args()
    if args.timeout < 1 or not __debug__:
        parser.error("use a positive timeout and run Python with assertions enabled")
    if (args.mock and args.ckpt) or (args.lib and not args.ckpt):
        parser.error("pass --mock alone or --lib and --ckpt together")
    if args.reserve is not None and not 0 <= args.reserve < float("inf"):
        parser.error("--reserve needs a finite, non-negative number of GiB")
    # Unwind through server() when stopped, or the child keeps running with the model loaded.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.mock:
            import server_http_mock
            args.ckpt = root / "mock"
            server_http_mock.checkpoint(args.ckpt)
        else:
            args.ckpt, args.lib = args.ckpt.absolute(), args.lib.absolute()
            if not args.lib.is_file() or not (args.ckpt / "config.json").is_file():
                parser.error("--lib must be a file and --ckpt must contain config.json")
        refuse_parallel(args, root / "parallel")
        off = exercise(args, root / "off", False)
        on = exercise(args, root / "on", True)
        assert off == on, (off, on)
        if args.mock:
            save_failures(args, root / "save")
            stopped(args, root / "stopped")
    print("PASS", "CPU mock" if args.mock else "supplied library", "HTTP/SSE, session restore, draft parity, refusals and exit")


if __name__ == "__main__":
    if sys.argv[1:2] in (["--child"], ["--mock-child"]):
        child()
    else:
        main()
