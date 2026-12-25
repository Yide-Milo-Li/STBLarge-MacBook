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

## Compare application pieces

`--compare-pieces N` runs four policies with the same training prompt and
engine settings. Supply a positive decimal token count, a layer arm and its
byte budget. The runner builds a small [host helper](../../tests/metal/decode/prefill_latency_plan.cpp)
with `c++` in the temporary directory. It uses the checkout's
[Qwen4 span planner](prefill-span.md) with the selected scratch layout, span
cap and short-tail target. A budget that cannot fit a layer span for the
initial history fails before any client starts.

These commands ran on x86-64 WSL with Python 3.12, g++ 13.3 and the CPU mock.

```sh
python3 -B tests/metal/decode/test_prefill_latency_pieces.py
out=$(mktemp -d)
python3 -B tests/metal/decode/prefill_latency.py --mock --arm layer --layer-bytes 67108864 --compare-pieces 129 --capture-dir "$out/evidence" > "$out/report.json"
python3 -B tests/metal/decode/prefill_latency.py --mock --scenario fresh --tokens 128 --arm layer --layer-bytes 67108864 --compare-pieces 17 > "$out/short.json"
```

| Policy | Request before the application merges a short tail |
| --- | --- |
| `single` | Disable piece sizing with zero seconds. Each prefix, history or generation segment still has its own call. |
| `adaptive` | Use the terminal default and set the stream to three seconds. The first request is 512 tokens. Subsequent requests use the engine's measured rate. |
| `fixed` | Request `N` tokens at each cancellation check. |
| `span` | Request the host capacity computed for the initial history, before the generation suffix. Hold that request fixed across subsequent turns. |

Only the instrumented child's `pf_piece()` changes the request. The existing
application decides when to poll the client and when to merge a tail. It
keeps one-shot and nonstreaming HTTP controls outside the piece loop.
Building a system snapshot also bypasses that loop. The server default
remains zero. Running all scenarios starts 23 application processes.

Check `requested_tokens` against each call's actual `offset` and `length`.
A null request means the loop was bypassed. A remaining segment up to
1.5 times the requested length goes in one call. In the 1,024-token mock
run above, a 776-token span request took all 1,011 history tokens. The
13-token generation suffix started a separate call. Both clients could
stop at the checkpoint with 14 pending tokens, including the closing EOS.
With `single`, the first generated token arrived before the decode poll.

`comparison` lists raw observations per turn. Match `prompt_sha256` when
comparing continuations. A cut after generation can produce a different
history. `call_seconds` sums only the synchronous prefill calls. Each call
gets a new span plan. Compare `planned_spans` with `unsplit_planned_spans`,
which keeps the same structural cuts and fed positions but removes the
application pieces. Both counts exclude chunked calls. Only native
`metal` counters contribute to `observed_spans`. Native calls also report
expert hit and miss deltas separately from cached prompt tokens.

The sessions scenario starts with the training prompt, restores the
follow-up and checks both system snapshots after a change. Cancellation
records the actual `alive()` polls and their positions. `cancel_observed_s`
ends at the first negative poll. Engine return and readiness for the next
request have separate timestamps. Recovery must feed the pending IDs
in order with zero `repeated_tokens` from the committed prefix. The HTTP
client also saves the interrupted slot and repeats recovery after restore.
The mock compares the continued state bytes with drafts on and off.

The report carries `scenario="piece-experiment"`. The ordinary ABBA reader
and qualification checks reject it, even for the single and adaptive
controls. The extra polling observations, state checks and artificial mock
delays make these runs unsuitable for choosing a default. No device timing
or Metal arithmetic was measured here.

## Keep local evidence

Add `--capture-dir DIR` independently of the experiment. Use a new directory
under an existing private parent. An existing destination stops the run.
Each application child writes `stderr`, `trace.jsonl` and `calls.jsonl`
directly into its own subdirectory. The trace gets one record at open and one
per turn. `calls.jsonl` gets each prefill call as soon as it returns. The
write takes place outside the call timer but counts toward `ttft_s`. The
ABBA checker rejects mixed capture settings. Enable capture for all four
runs or leave it off for all four. Session files and the mock checkpoint
stay temporary.
The raw files can contain paths, token IDs and reply text. Keep them local
and outside the checkout. The JSON report contains file digests and record
counts for completed captures. It omits raw logs and capture paths.

An ordinary failure leaves the partial files and `report.json` with
`completed=false`. A child that fails during startup can leave an empty
trace. After `--timeout` the runner kills the child, and the unfinished turn
is missing from the trace. Its finished calls are the lines of `calls.jsonl`
after those already listed in the trace. The call that hung is not recorded.
Killing the runner itself can leave only the bytes already written, without a
final report. The offline reader checks the capture metadata in the supplied
report. It does not open the private files. A missing record, incomplete
child or failed run cannot qualify. Without this option the original
temporary cleanup and stdout workflow still apply.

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
