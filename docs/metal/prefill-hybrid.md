# Testing a chunked tail after Qwen4 layer prefill

Does feeding the last few IDs in ordinary chunks leave more of the next
decode step's experts in cache? [This standalone experiment](../../tests/metal/decode/prefill_hybrid.py)
uses the existing Metal C API. It changes no engine, serving or suite settings
outside its own processes.

For paired measurements, use the [strict ABBA runner and offline checker](prefill-hybrid-abba.md).
The commands below still collect individual observations and exercise
nonzero history, pending verification and short-tail targets.

For each suffix length `T`, the runner uses these controls on the same `N`
new IDs. The initial history, if any, precedes all of them.

| Arm | Calls to `stbl_prefill` |
| --- | --- |
| `chunked` | Force chunked for all `N`. |
| `layer` | Use layer prefill for all `N`, with no tail target. |
| `short-tail:T` | Ask the [span planner](prefill-span.md) for a final span of at most `T` in one layer call. |
| `split-layer:T` | Use layer prefill for `N - T`, then layer prefill for `T`. |
| `hybrid:T` | Use the same layer prefix, then force chunked for `T`. |

The two-call arms cut at the exact ID, even mid-tile. A short-tail target can
leave the schedule unchanged or miss an unreachable target. Read `target_met`
and the actual spans. Each layer call needs more than eight positions.
For an eight-token suffix with a long enough prefix, only the hybrid can
make the requested split.
The runner lists ineligible arms in `skipped` and sets `hybrid_eligible` to
false if no hybrid can run. A requested layer call that falls back to
chunked fails the experiment.

## Reproduce the fixture check

The following Bash commands use Python 3.12 on x86-64 WSL2, a four-layer
Qwen4 MoE fixture with converted F11 stores (`CKPT`) and a CPU dispatcher
library built with fixture support (`LIB`). Choose an `OUT` path outside the
checkout where both `$OUT` and `$OUT.ids` are new. Captures need Linux or
macOS. The fast tests also run on Windows, without a checkpoint or library.

```bash
tests=tests/metal/decode
python3 -B "$tests/test_prefill_hybrid.py"
head -n 23 "$CKPT/ids.txt" > "$OUT.ids"
python3 -B "$tests/prefill_hybrid.py" --ckpt "$CKPT" --lib "$LIB" --ids "$OUT.ids" --source fixture --capacity 80 --context 27 --window 2 --tails 9 --prefix 4 --pending --arm batch-swiglu+pipeline+fused-reduce+direct-span --span-cap 16 --out "$OUT"
```

The worker feeds one history ID, verifies five more IDs, keeps three
and leaves that block pending. The next call begins at offset 4 and reuses
the two discarded IDs. For 19 new positions the split is 10 + 9, with the
second call starting at offset 14. The two decode windows fill the context,
so the worker also checks that one more ID is refused.

## Choose an input

Supply the entire stream as whitespace-separated decimal IDs. The runner
checks the file against the named source in order, cycling the source only
to verify longer files. It consumes exactly the IDs in the file. Each
worker checks the digest, vocabulary, limits and space for the continuation
before feeding any history.

- `--source fixture` uses the checkpoint's `ids.txt` and requires a simulated
  backend. Choose a cache capacity small enough to open without preloading
  every expert.
- For Metal, use `--source prose` or `--source code` with the corresponding
  ID file from the [profile runner](prefill-profile.md). The worker uses the
  checkout's shaders. Record the build flags and compiler version with
  `--compiler`. The supervisor checks the tokenizer and ordered
  [training mix](../../tests/metal/decode/prefill_cases.py), holds the
  benchmark lock and runs the host and VM checks. Keep suite samples out
  of the experiment.

`--prefix` counts IDs already in the model before the measured calls.
`--pending` requires at least three history IDs and two new IDs.
Reserve two positions after the file for parity and twice `--window` for
observations. The default window is 128 retained tokens. The default tails
are 8, 16, 32, 64 and 128. Use `--budget` in decimal bytes (default 64 MiB)
and `--span-cap` in positions (default disabled). The default `--arm layer`
uses the original layer layout. A [switch combination](prefill-combinations.md)
applies to every layer call. Only the layer enable flag and the designated
short-tail target vary between calls. The ordinary ABI establishes the
span schedule but cannot prove activation of individual kernel switches.

## Read the evidence

`--mode both` and `--mtp both` are the defaults. The runner handles each
MTP setting separately. Use `--mtp off` or `--mtp on` to select just one.
Each launch has a numbered log and a record in `attempts.json`. Successful
workers write numbered JSON files. The final `report.json` uses schema
`stbl-metal-prefill-hybrid-1` and includes the input and build identities,
configuration, arm definitions and skipped cases. Use a fresh output path
after any failure.

- `--mode parity` uses one open so MTP's measured price stays fixed. Each
  arm starts from the same saved initial state and rebuilds the history.
  One run continues directly. Another repeats the prompt, saves, reloads
  and continues. The worker compares the chosen token, every FP32 logit
  bit, serialized bytes, fixed draft IDs and confidence bits when enabled,
  both continuation predictions and logits, and the continued state.
  `parity` records the per-arm calls and the common output digests after
  byte comparisons pass. Restoring a session leaves the expert cache warm.
- `--mode observe` opens a fresh process and checks for an empty cache per
  arm. The OS file cache is uncontrolled. `observations[].setup` records
  any history and verification work before the measured prompt.
  `calls` contains absolute zero-based offsets, lengths, settings, logit
  hashes, raw span counters and reconstructed span lengths (tile widths
  for chunked calls). `first` and `steady` use consecutive greedy decode
  windows with matching tokens and total lookups across arms. Only the split
  into hits and misses can differ. Each window and call reports
  main and draft lookups, `delta.main` and `delta.draft` as hits then misses,
  and `delta.seconds` in `timing_fields` order, including router time.
  Each interval must start from the counters where the previous one ended,
  so work outside the reported intervals fails the run.
  Each layer looks up the union of experts in a span or chunk. For a
  group of `n` positions, that union has at least `top_k` experts and at
  most `min(experts, n * top_k)`. The runner adds these bounds across the
  actual groups in each call, including a short final group. Without
  MTP, each decode step needs exactly `layers * top_k` main lookups.
- `prefill_seconds` sums only the synchronous calls, each with a last-row
  logits buffer. `between_calls_seconds` includes Python checks, hashing,
  counter reads and switch changes between calls. `comparisons` subtracts
  the full layer call from the two layer calls to estimate split overhead.
  This includes any schedule change and the extra final projection.
  Subtracting the same-cut layer pair from the hybrid isolates the suffix
  change. Both comparisons that need a missing split control are null.

The fixture exercises scheduling and state transitions. These single
observations give no speed verdict. GPU arithmetic, memory fit and cache
retention on production weights require separate native measurements.

## Recover after a failed suffix

The two calls are **not atomic**. The first commits its prefix. If the
second rejects an invalid ID at entry, the model stays at the cut.
For the first eligible hybrid, parity injects that refusal,
checks the position, cleared span counters and rollback refusal, then
restores the initial image and rebuilds the history before comparing again.

On an unexpected error the worker stops and closes the model. In a caller,
restore a known-good pre-split session or reset and rebuild the history
before replaying input. Saving a pending verification block commits it.
Preserve the earlier image and the verification inputs if the pending
state matters. A lost completion requires reopening the model. See
[space and recovery](device-prefill.md#space-and-recovery).
