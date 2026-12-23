# Metal server over loopback

Run the [HTTP test](../../tests/metal/decode/test_server_http.py) from the repository root with Python 3.12 and the packages in [requirements.txt](../../requirements.txt).

```sh
python3 -B tests/metal/decode/test_server_http.py --mock
```

## What runs

Each child runs `serve.main()` on `127.0.0.1` with a port assigned by the OS. The test reads the port after the server calls `listen_queue`. It sends requests over TCP, accepts a loading response from `/health` and waits for the model to be ready. All sessions, logs and cache manifests live in a temporary directory.

The [CPU mock](../../tests/metal/decode/server_http_mock.py) supplies a character tokenizer file and a stand-in for the symbols exported by the Metal library. The Qwen4 chat encoder, sampler, HTTP handlers and session store run as shipped. The mock makes one correct greedy proposal followed by a miss so that the server has to roll back part of a block. Each mock server starts with `--backend metal`, so the shader check that macOS makes at startup runs on every host, against this checkout's sources.

For an Apple Silicon run, replace `--mock` with `--lib stbl/libstbl-metal.dylib --ckpt "$CKPT"`. Use the installed Metal library and a local Qwen4-35B-A3B checkpoint with its tokenizer, both adjacent converted stores (`.f11` and `.f11res`) and MTP weights. The test uses the checkout's shader sources unless `STBL_METAL_ROOT` points elsewhere. It opens the library five times in sequence, including one startup with `--parallel 2` that must fail. Increase `--timeout` in seconds for slow loads or cache reads. SIGTERM or Ctrl-C ends the test and its server. SIGKILL leaves the server running with the model loaded.

## What a pass covers

- Negative content lengths, malformed or truncated JSON, non-object JSON, invalid UTF-8, missing message lists, token limits and image input return HTTP 400 with a reason. On the mock the image refusal must name the missing `stbl_qv_open`. A text-only checkpoint may name its missing vision files instead. The parallel startup must name the missing `stbl_conc_open` binding.
- The client reads chunked SSE through the assistant role, content deltas, finish reason, usage, `[DONE]` and the end of the HTTP body. It closes a second stream early while another client joins the queue and leaves. Generation must stop, and the queued request must never get a turn. A new request without sampling options must then reproduce the complete answer. That request uses the greedy tokens the library returns, while the others pick from its logits.
- Switching from conversation A to B and back must reuse A's tokens. The test saves A through `/slots`, sends SIGTERM, checks the manifest, then restarts the server and checks how many experts it warmed. A restored continuation with a fixed seed must match both the in-memory continuation and a fresh prefill of the full history.
- The two runs use `STBL_DSPARK=0` and `STBL_DSPARK=1` in separate state directories. They must produce identical token IDs and text. The test uses the draft cost settings from [test_draft_entry.py](../../tests/metal/decode/test_draft_entry.py) to encourage proposals and checks the number actually verified in `/metrics`, also for the request without sampling options. The mock must have drafts both accepted and rejected. These settings apply only to the child process.
- On the mock, a conversation whose MTP flush fails when its state is saved must fail exactly one request, with HTTP 500 and the engine's reason. The conversation that request named, new conversations and the files `/slots` wrote earlier must all remain usable. A `/slots` save that fails the same way must return a JSON error.

The CPU mock passed under WSL with NumPy 2.5.5 and tokenizers 0.22.2, and after the last changes with tokenizers 0.23.3. `--lib` mode passed there against a library built from the [CPU test adapter](../../tests/metal/decode/host_draft_api.cpp), with random weights and a scratch stand-in for its empty cache manifest that is not in the repository. No draft was accepted in those runs. All of these check the server protocol and state transitions. Device execution, production checkpoint output and performance require separate measurements on the Mac.
