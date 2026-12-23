# Qwen4 prefill latency at the application boundary

[prefill_latency.py](../../tests/metal/decode/prefill_latency.py) runs the checkout's
`stblarge run` and `stblarge serve` entry points in separate processes. Each
process gets a new temporary state directory. Interactive input comes through
a pseudo-terminal. The HTTP client connects only to `127.0.0.1` on an
OS-assigned port, without authentication. The runner disables downloads,
server cache warming and disk spill. It leaves the OS file cache alone.

## Run the checks

From the repository root, use Python 3.12 with the [runtime packages](../../requirements.txt).
These commands ran on WSL with the [CPU stand-in](../../tests/metal/decode/server_http_mock.py).

```sh
python3 -B tests/metal/decode/test_prefill_latency.py
python3 -B tests/metal/decode/prefill_latency.py --mock
python3 -B tests/metal/decode/prefill_latency.py --mock --scenario fresh --tokens 128
python3 -B tests/metal/decode/prefill_latency.py --mock --mix code --mtp 1 --tokens 4096 --ctx 8192
python3 -B tests/metal/decode/prefill_latency.py --mock --scenario fresh --tokens 8192 --ctx 16384
```

Save stdout as JSON for each run. A failed check exits nonzero. Keep partial
reports and stderr for diagnosis. The mock uses a character tokenizer, a
deterministic library with a longer state header, and an artificial delay on
long calls so a heartbeat or cancellation can arrive during prefill. It skips
store preparation. Mock timings have no performance meaning. Its `metal`
fields are null.

SIGTERM and Ctrl-C stop the child and remove the temporary directory. After
SIGKILL the child ends itself within about a second once its current engine
call lets Python run, but the directory remains.

For Apple Silicon, replace `--mock` with
`--lib stbl/libstbl-metal.dylib --ckpt "$CKPT"`. Use the matching checkout,
its installed library and a local Qwen4-35B-A3B checkpoint with the tokenizer
and both completed adjacent F11 stores. The native path requires the Metal
framework, the benchmark lock, AC power, a quiet host and a 60-second VM
preflight before each process. The only execution evidence here is from WSL.

The runner removes inherited `STBL_*`, `MTL_*` and `METAL_*` settings in the
child. It uses this checkout's shaders, forces the chunked engine control by
default, and sets `STBL_DSPARK` from `--mtp 0` or `--mtp 1`. For a candidate, add
`--layer-bytes 67108864` for 64 MiB or give a different budget in decimal
bytes. A native call longer than eight positions must show valid layer spans
when requested. Check the per-call span count, capacity, scratch bytes,
effective slots and CRC mode. The short tail can still use the chunked path.

## What to compare

- `--scenario fresh` repeats one message in seven fresh processes. It covers
  one-shot `-p`, terminal chat at its default and with `--prefill-chunk-s 0`,
  and streaming and nonstreaming HTTP at the server default and with
  `--prefill-chunk-s 3`. The interactive default probes 512 tokens first,
  then sizes pieces from the observed rate. One-shot has no cancellation
  callback. The server applies its piece limit only to streams. Even at zero,
  saving a history checkpoint can split a prompt before the generation suffix.
- `--scenario sessions` uses fixed short messages on one server. A forced
  one-token answer makes the history round-trip exactly. The next turn runs
  live, after a slot restore, and from the entire history in a new conversation.
  A separate sequence creates a system snapshot, reuses it, changes the system
  instruction on the same conversation ID and returns to the original prefix.
- `--scenario cancel` sends SIGINT to the chat process or closes the streaming
  socket during the first long C call. It checks both piece policies. A cut
  between pieces leaves the rest of the prompt and a closing EOS pending.
  With the piece limit off, the first generated token can be committed before
  the next cancellation check. The next message must resume the session and
  match a clean replay of the full conversation. On HTTP the saved history
  must match too, including the MTP cache. Use at least 1,024 tokens.

The default runs all three scenarios. `--tokens` counts the rendered input
including the generation prompt. The runner repeats the ordered `--mix prose`
or `--mix code` entries from [training prompts](../../scripts/prompts_train.json)
and cuts the text to length with the Qwen4 encoder. If a subword merge
skips the target length, it appends copies of the word `a` and checks the
length again. It checks the actual
prompt IDs against a separate encoding. The report includes their SHA-256
over little-endian int32 values, the tokenizer hash, and the repository's
revision pin for the native tokenizer. A pin alone cannot establish the
provenance of a local file. The revision, library, shaders and store manifests
are read again after the last process. A run whose inputs changed fails.

## Read the report

| Field | Observation |
| --- | --- |
| `open_s` | Engine model open, separately from inference. |
| `ttft_s` | Launch of the instrumented one-shot process, submission of a terminal line or start of the client request through the engine's first token callback. Null when prefill stops before generation. |
| `engine_ttft_s` | Entry to `Engine.chat` through the same callback. The observer supplies a timestamp-only callback for nonstreaming requests. |
| `first_text_s` | First visible terminal output, nonempty SSE content delta or complete JSON reply with text. A heartbeat, empty role delta or usage record cannot count. Null if no text was observed. |
| `cancel_engine_s`, `cancel_ready_s` | From signal or socket close to turn return and to the next terminal prompt or successful locked stats request. The latter includes client overhead. |
| `calls` | Offset, length and elapsed seconds around each synchronous `stbl_prefill`, with native span statistics when available. |
| `draft`, `verified_drafts` | Whether the library loaded MTP, and how many proposals the turn verified. The draft rule may offer none, so `--mtp 1` alone does not show that a rejected row was exercised. |
| `cached_tokens`, `new_tokens`, `unfed_tokens` | Already resident prompt positions, positions fed by this request, and input still pending. Their sum equals `prompt_tokens`. A newly built system prefix counts as new work even though the server's `reported_prefill` excludes it. |

The [child observer](../../tests/metal/decode/prefill_latency_child.py) reads
the generated IDs and hashes all FP32 bits of the last prefill row and each
retained continuation row. Rejected speculative rows are excluded. These
checks use the engine buffers. Text checks compare visible output with the
parsed completion after trimming outer whitespace. A text match alone says
nothing about logit equality.

Session checks compare the server's serialized history checkpoint before
generation. The HTTP cancellation checks do the same for the resumed and the
clean turn of one process. With MTP off the session checks also compare the
entire saved state after continuation. With MTP on, [the draft rule](../../stbl/metal/engine/draft_rule.h)
stores measured times in the state, so two live decode passes can produce
different state bytes. Use the [fixed-draft ABI check](../../tests/metal/decode/test_layer_prefill.py)
for that comparison.

Treat these instrumented timings as application diagnostics. The observer
adds work, including logit hashing during decode and state hashing at the end
of a turn. `completed` records that the checks ran to completion. It gives no speed verdict. Discard timing comparisons
with host flags, a missing revision or changed inputs. The VM samples bracket
each process and can miss transient pressure. Compare clean control and
candidate reports in both orders, one mix, context and MTP mode at a time.
Keep fresh and resumed turns separate. Use the uninstrumented production
call measurements for prefill throughput and the existing suite for
qualification. This probe changes no defaults.
