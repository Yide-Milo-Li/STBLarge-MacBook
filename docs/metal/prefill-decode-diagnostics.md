# Diagnose decode slowdowns after Qwen4 prefill

Use [prefill_decode_diagnostics.py](../../tests/metal/decode/prefill_decode_diagnostics.py)
to see which cache counts and host intervals changed alongside a slower
decode window. It reads the raw [prefill profiles](prefill-profile.md)
offline. It needs no engine, checkpoint or device.

## Inspect an ABBA sequence

Set `OUT` to the parent of the capture directories. Keep each manifest,
input, attempt record, worker JSON and log together. Run these commands
separately from the repository root. The first command that reads a
profile exits 1 even for a clean single sequence.

```sh
tests=tests/metal/decode
python3 -B "$tests/prefill_decode_diagnostics.py" "$OUT/first"
python3 -B "$tests/prefill_decode_diagnostics.py" "$OUT/first" --repeat "$OUT/repeat" --parity "$OUT/parity" --json > "$OUT/decode.json"
```

For [explicit switches](prefill-combinations.md), add `--trace DIR` to
check the companion diagnostic build. Only ordinary timing workers
contribute samples. A trace can verify activation in its own build.
Use `--revision` with the full capture commit and `--library` with the
ordinary library SHA-256 to pin a particular build.

The [evidence checks](../../tests/metal/decode/prefill_evidence.py) verify
the raw profiles and match the sessions. The diagnostic reads the worker
bytes against those same hashes. It rejects a decode window that repeats
another's counters, even with a changed wall time or shifted snapshots.
Smoke runs supply no timings. Hashes cannot authenticate the source or
establish how far apart the sessions ran.

## Read the comparison

Start with the control A. A layer or switch parent measures the change
from that parent alone. With a direct chunked control,
`direct_chunked_regression` is true after any regression and false only
with status `observed`. It is null otherwise. `regression` covers just the
supplied windows, so false in an `incomplete` report clears nothing.

Keep budgets, prompt mixes, lengths, contexts and MTP modes separate. Each
case reports effective slots and parallel CRC. On the 48 GiB M5 Pro the
current [profile schema](prefill-profile.md) uses 4,608 slots through
16,384 positions and 3,840 above, both with serial CRC. Schemas 1 and 2
used 4,096 slots above 16K and differed at shorter contexts. Sessions
from different schemas cannot be combined.

`first` covers retained tokens 1 through 128 and `steady` covers 129 through
256. Each window has its own wall clock. Pair adjacent runs in ABBA order,
always dividing B by A. The [qualification rule](prefill-qualification.md)
flags a regression when the median paired `B / A - 1` strictly exceeds
the larger of the two within-arm ranges divided by their respective
medians. The comparison uses exact decimal ratios before display rounding.
Check each session and the pooled pairs. Drift can hide a slowdown in the
pool. A regression in any group stands even if prefill improved.

JSON keeps each case's `runs` in acquisition order and its comparisons
under `groups`. Each metric gives the arm medians `A` and `B`, each
`paired_B_minus_A` and the median of those changes. Times in JSON are
seconds. Text shows the median wall times in seconds and paired time
changes in milliseconds per 128 retained tokens. Cache changes are counts
per window. Positive changes mean more time or more events in B.

## Interpret the counters

The [worker](../../tests/metal/decode/prefill_worker.py) records cumulative
`before` and `after` snapshots and their checked `delta`. Main and draft
lookups each equal hits plus misses. With MTP on, every round scores seven
proposals. Main verification looks up the union of routed experts per
layer before rollback. Rejected positions can therefore contribute work.
The wall clock includes drafting and rollback.

Chunked prefill leaves the state fold of its last tile of up to eight
positions pending, and its flush with MTP on. The first window pays for
both. Layer prefill finishes them before it returns. A comparison against
chunked can therefore understate a slowdown in `first`. Check `steady` too,
and a layer parent, which has no such difference.

The five populated [stbl_timing slots](../../stbl/metal/engine/stbl_api.cpp)
describe main forward calls. Their `delta.seconds` values already use seconds.

| Metric | What the interval covers |
| --- | --- |
| `expert_read_s` | Exposed time waiting for expert cache slots |
| `router_s` | Route and QSA selection plus cache lookup, release and acquisition |
| `row_wait_s` | Time in the row reader's wait |
| `compute_s` | Batch wall time from commit through completion plus host encoding and slot checks |
| `head_s` | Host logit scan and head checks |

These observations can suggest what to investigate. They cannot establish
why decode slowed. The calling thread times the five slots one after
another, so the diagnostic rejects slots that together exceed the window.
Background reads and GPU work can still overlap them, and they leave out
drafting and other host work. Do not add them or infer GPU execution time,
disk bandwidth or a separate draft cost. OS file cache state was uncontrolled.

## Exit status and coverage

- `regression` means at least one window exceeded noise against the supplied control.
- `incomplete` lists missing evidence. A single sequence can still reveal a regression.
- `failed` or `contaminated` withholds all timings. A missing input file also leaves `cases` empty, and the reason names its session.
- `observed` means no decode regression in both sessions and the pooled data across the full direct `confirm` matrix, with matched parity and a trace for explicit switches.

Only `observed` exits 0. Other reports exit 1 and usage errors exit 2.
`default_qualified` is always false. The diagnostic makes no prefill,
capacity, application latency or default decision.

The offline tests and report examples used synthetic profiles. The tests
ran on Windows and WSL. They establish no device performance result.

```sh
python3 -B tests/metal/decode/test_prefill_decode_diagnostics.py
```
