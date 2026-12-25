# Comparing hybrid prefill in both run orders

Use [prefill_hybrid_abba.py](../../tests/metal/decode/prefill_hybrid_abba.py)
to compare a layer prefix and a chunked suffix against forced chunked
prefill on the same IDs. The [offline checker](../../tests/metal/decode/check_prefill_hybrid.py)
reads the raw session directories on Windows, Linux or macOS. Keep the
[one-off experiment](prefill-hybrid.md) for pending history, nonzero
offsets and requests to shorten the last span.

## What runs

One session covers one ID file, context, layer layout and byte budget.
Each MTP mode starts with one separate same-open parity worker. Each row
below then needs four fresh processes in A, B, B, A order for each
eligible suffix length `T`. No two groups share a sample.

| A | B | Question |
| --- | --- | --- |
| `chunked` | `hybrid:T` | How does the candidate compare with the current control? |
| `layer` | `split-layer:T` | What does splitting the layer call cost, including any span changes and the extra projection? |
| `split-layer:T` | `hybrid:T` | What changes if only the second call uses chunked prefill? |

Each split commits exactly `N - T` IDs before feeding the last `T`.
Every layer call needs more than eight IDs. For `T = 8`, only the first
comparison applies. The runner also pairs `layer` with `hybrid:8` in
that case. This includes both the split and the change of suffix path.
Check `skipped` for unavailable controls. A plan with no eligible hybrid
fails before opening the model.

The parity worker restores the same initial image before each pass.
It compares the chosen token, final FP32 logits, position, fixed draft
IDs and confidence bits, two continuation steps and serialized state,
including a second pass through save and reload. It checks rollback
refusal and rebuilds the initial state after an intentionally invalid
suffix. The checker verifies both passes for every arm and matches the
cold workers to their calls, predictions and continuations. Serialized
images can contain an MTP price measured at open. Compare those bytes
only within the parity worker.

## Reproduce the fixture run

Use the four-layer Qwen4 CPU simulator and converted checkpoint described
in [the fixture setup](prefill-hybrid.md#reproduce-the-fixture-check).
Set `CKPT`, `LIB` and a new `OUT` outside the checkout. The following
Bash commands use Python 3.12 on x86-64 WSL2. Each session runs one
parity worker and three ABBA groups with a 9 + 9 split.

```bash
tests=tests/metal/decode
python3 -B "$tests/test_prefill_hybrid_abba.py"
head -n 18 "$CKPT/ids.txt" > "$OUT.ids"
for session in first repeat; do
    python3 -B "$tests/prefill_hybrid_abba.py" --ckpt "$CKPT" --lib "$LIB" --ids "$OUT.ids" --source fixture --context 22 --tails 9 --mtp off --out "$OUT/$session"
done
python3 -B "$tests/check_prefill_hybrid.py" "$OUT/first" --repeat "$OUT/repeat"
```

Fixture mode fixes the cache at 80 slots and retains two tokens per
decode window. A successful replay prints `diagnostic` and omits all
timing comparisons. The checker rejects this evidence with
`--require-timing`.

## Collect native evidence

Native workers pass zero slots to `stbl_open`. On the 48 GiB M5 Pro,
`stbl-metal-prefill-hybrid-abba-2` requires 4,608 slots through 16,384
positions and 3,840 above, both with serial CRC. Schema 1 used 4,096
above 16,384. Other devices must show 5,120 slots. Both sessions must use
the same schema, even at contexts where the settings agree.

Use an ordinary Metal library on macOS and a clean checkout. Supply
`--source prose` or `--source code`, the corresponding
[training ID file](prefill-profile.md#run-a-session), `--context` with
space for 256 more tokens, and `--compiler` with the compiler version
and flags. Keep local paths out of that label. The runner checks the
IDs against the ordered training mix and checkpoint tokenizer. Keep
suite prompts out of tuning.

- The default `--tails` list is `8 16 32 64 128`. Select a subset
  for a smaller screen. The default `--mtp both` runs off and on
  separately. Choose `off` or `on` for a single mode.
- `--arm` selects a common layer layout, initially `layer`. Use
  `--budget` for decimal bytes (default 64 MiB) and `--span-cap` for
  an optional cap in positions. The worker holds all switches fixed
  except the layer enable flag. The ABI exposes the effective spans,
  slots and CRC. Native workers also check for zero prefetch activity
  before closing the model. Reader count is the build default.
  Individual switch activation needs separate trace evidence.
- One supervisor holds the shared benchmark lock across the session.
  Each worker inherits it and needs AC power, a clean host check and
  a 60-second quiet VM preflight. The supervisor records VM samples
  through exit, then looks for competing processes again. A process
  that both starts and ends during one worker leaves no record. Each
  timed open starts at position zero with an empty expert cache. OS
  file cache state remains uncontrolled.
- Use a new directory for each independent run. Keep the manifest,
  original ID bytes, parsed IDs, attempts, logs, worker JSON and
  completion hashes together. Keep logs private. A failed or flagged
  worker stops the session. Preserve the directory and rerun the
  entire sequence elsewhere. Combining partial sequences loses order
  and host evidence.

Pass the first directory to the checker and the second with `--repeat`.
Save redirected output outside both directories. Use `--revision`,
`--library` and `--input-sha256` to pin a known commit, ordinary library
digest and original ID file digest. The checker recomputes hashes,
order, actual slices, spans, counters and comparisons. It checks
independence using session IDs, launch times, process IDs within each
session and duplicate measurements across both. File hashes detect
edits against the recorded evidence. They cannot authenticate a
wholly regenerated archive. Keep every session you ran, including
the ones you do not pass to the checker. It cannot tell that others
exist.

The supervisor and its workers record each boundary on the wall clock
and on the system-wide monotonic clock (`start`, `end`). The checker
rejects a session in any of these cases:

- The monotonic boundaries are out of order, or a worker does not fit
  inside the recorded wait and process lifetime. Both durations are
  rounded to 0.1 s, so each comparison allows 0.051 s per duration.
- An engine timing slot exceeds the call or decode loop around it. In a
  native decode window, the logit scan must advance and the successive
  host intervals must fit in the loop. Reusing a window's counter deltas
  and timing readings within or across sessions fails the comparison,
  even after changing the wall time or shifting cumulative counters.
- A decode loop is shorter than its outer interval by more than 0.051 s
  or 1%, whichever is larger.
- In a native session, the wall clock runs backwards, the two clocks
  disagree by more than 2 s plus 0.1% of an interval, or more than 60 s
  passes outside the recorded waits and workers. A host that slept, a
  stopped supervisor and a removed attempt all look like this.
- A native record has a field or label that marks it as synthetic,
  simulated, mock, fixture or fake.

Fixture sessions skip the last two checks and the wall clock order
within a session. A virtual machine can set its wall clock back
during a run. On the WSL2 host used here it stepped back by about 0.9 s
every 32 s.

## Read the comparisons

| Field | Boundary |
| --- | --- |
| `prefill_seconds` | Sum of synchronous C calls with a final-row logits buffer for each call. |
| `between_calls_seconds` | Time between calls, including Python checks, hashing, counter reads and changing settings. |
| `prefill_wall_seconds` | From first call entry to last call return, including the gap. Use this to see whether splitting actually saved elapsed time. |
| `open_to_token_seconds` | From the start of model open through final prefill return, including setup. |
| `through_decode_seconds` | From first prefill entry through the second decode window's final counter snapshot, including gaps and checks. |
| `first`, `steady` | Consecutive greedy loops of 128 retained tokens each, excluding the surrounding counter snapshots. |

These intervals overlap. They exclude application startup, tokenization
and streaming. The checker reports prefill gains separately for the
call sum and elapsed time. A gain confined to the call sum can disappear
once the second call's setup is included.

Read each tail, control and MTP mode separately. The
[paired rule](prefill-qualification.md#read-the-verdict) uses adjacent
A/B and B/A samples. A median decode slowdown above that window's
repeat noise vetoes the comparison in either ABBA or in the pooled
samples. Check `decode_regressions` even when the prefill gain is large.
Every report leaves `default_qualified` false.

The capture command exits nonzero on a regression or invalid evidence.
The checker returns JSON. A native `single` screen, `regression`,
`failed`, `incomplete` or `contaminated` exits 1. Invalid evidence
yields no timings. A complete fixture replay or a matched native pair
with `no_decode_regression_detected` exits 0. This covers only the supplied
inputs. Native speed, memory fit, application latency and the unmodified
project checks require separate device evidence.
