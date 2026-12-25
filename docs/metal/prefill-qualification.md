# Check Qwen4 prefill and decode regressions offline

Run [prefill_qualification.py](../../tests/metal/decode/prefill_qualification.py)
on the raw [profile directories](prefill-profile.md). Set `OUT` to the parent
directory from [the paired capture](prefill-combinations.md). Keep logs, IDs,
attempts and worker output together. A summary alone cannot establish order,
cache state or host health.

From the repository root, inspect a screen or save the repeated comparison.

```sh
tests=tests/metal/decode
python3 -B "$tests/prefill_qualification.py" "$OUT/first"
python3 -B "$tests/prefill_qualification.py" "$OUT/first" --repeat "$OUT/repeat" --parity "$OUT/parity" --trace "$OUT/trace" --json > "$OUT/verdict.json"
python3 -B "$tests/test_prefill_qualification.py"
```

The first command can detect a regression from one ABBA sequence. A clean
single sequence still exits 1. Run the commands separately in a shell that
stops on errors. Use `--revision` with the full commit and `--library` with
the ordinary library SHA-256 to reject stale archives against a known build.
Without those pins the tool checks the supplied captures against each other.
The checkout running the checker can differ from the capture revision.

## Read the verdict

| Status | Meaning |
| --- | --- |
| `failed` | A window regressed beyond noise, a worker failed or the evidence disagrees. Invalid evidence yields no timings. |
| `contaminated` | A host flag, refusal or VM alarm invalidated the comparison. Keep the attempts and collect a new sequence. |
| `incomplete` | Missing evidence, a partial matrix, a parent-only comparison, a mock replay or an inconclusive prefill gain. |
| `promising` | All 12 `confirm` cases beat prefill noise against chunked in both sessions and together, with matching same-open parity and no measured decode regression. Explicit switches also require a matched trace. |

Only `promising` exits 0. A usage error exits 2. Every report leaves
`default_qualified` false. Check `reasons`, `coverage` and `external_gates`
even after exit 0. The tool compares one candidate with one control at a
time. It does not rank budgets or assign a gain to an individual switch
when several changed.

Use the top-level status to decide which candidates to keep testing.
Rerun older captures to produce `stbl-metal-prefill-qualification-2`.
Version 1 could report a successful screen for a subset of cases or
for a comparison against a layer parent alone.
An individual case can be `promising` against its own control while the
overall report remains `incomplete`. For a pipeline candidate, capture
`--against chunked --arm pipeline` for the verdict. A separate
`--against layer --arm pipeline` comparison isolates the switch.
Never combine gains or decode timings across those controls.

Each case keeps its input digest, mix, length, context, MTP mode, byte
budget, slots and CRC. JSON includes raw timings in acquisition order,
main and draft misses, span statistics, model open, open-to-token time,
process peak RSS and VM changes. OS file cache state remains uncontrolled.
The checker also records session IDs and hashes of the parsed manifests
and attempts. It rejects repeated session IDs and timing workers copied
with new labels. Each timed decode window must have its own main and draft
counter deltas and timing readings as a set. Changing elapsed time or
shifting cumulative snapshots cannot turn a copied window into a repeat.
The profile format has no acquisition timestamps to prove how far apart
two sessions ran.

Pair adjacent runs in each ABBA sequence. Prefill gain is `1 - B/A`.
Decode slowdown is `B/A - 1`, separately for the first 128 retained tokens
and the next 128. For each window, divide each arm's range by its median
elapsed time and take the larger ratio as noise. A median paired slowdown
strictly above noise fails the screen. A prefill gain must exceed noise too.
The checker compares exact decimal ratios, so a change equal to noise does
not exceed it. Check each session and the pooled measurements so that drift
between sessions cannot hide a regression. Raw peaks can inform a separate
memory investigation. They cannot establish a memory fit.

Chunked prefill can leave the last tile's state fold and MTP flush to
the first decode window. Layer prefill finishes that work before returning.
The extra work in the chunked control can mask a slowdown in the candidate.
Inspect the second window and a separate layer comparison. The
[decode diagnostic](prefill-decode-diagnostics.md) breaks down each window's
cache misses and host timings.

The 15% test uses the pooled median paired prefill gain and requires a
positive gain in every pair against chunked. A layer or immediate parent
comparison leaves that field null. Throughput is input length divided by
median seconds. The primary 50 tokens/s result stays null until a repeated
`confirm` matrix with parity covers all 12 cases. Both sessions and the
pooled result must reach the target for each prose and code case, MTP off
and on, at 4096/8192 and 8192/16384 input/context. Inspect 8192/32768
separately under `cases` and `misses_50_tokens_s`. A speed target can be
met while decode still regresses.

## Attach other evidence

- Omit `--trace` for older profiles without an explicit arm and a recorded
  companion library. The checker uses the [cache rules](prefill-profile.md)
  of the recorded profile schema.
  Mixing schemas fails. A matching trace shows activation only in its
  diagnostic build.
- `--capacity A.json B.json` takes one full-context MTP off/on pair per arm
  from the [capacity scan](phase5-capacity.md). Choose a context in the
  profile and match slots, CRC, prefetch and budget. On the 48 GiB M5 Pro
  use capacity schemas 4 and 5 with profile schema 4. Match the
  [BF16 tile request](prefill-profile.md#pin-bf16-tiles-before-opening-the-model)
  across profiles, scans and application reports. Keep scans without that
  field with historical profiles. An explicit slot request only measures
  that size. Use `--expect-default` on both scans to test automatic selection.
  Explicit arms (capacity schemas 3 and 5) require a 60-second VM preflight.
  Ordinary chunked/layer pairs need
  matching library and config hashes and recorded CRC. They lack the full
  build identity. The scans do not identify the physical Mac or revision.
  The join reports observations with `fits: null`.
- Repeat `--latency A1.json B1.json B2.json A2.json` for separate
  [application scenarios](prefill-latency.md). Each ABBA group must match
  a profile case, tokenizer, host model, OS, revision, build and cache
  policy. The reasons list the `fresh`, `sessions` and `cancel` scenarios that
  no group covers. Chat rendering changes the input IDs. The checker compares
  application outputs within the group and reports each turn separately.
  A first-token, first-text or cancellation time that regresses beyond noise
  appears in the reasons. Instrumented latency remains diagnostic and does not
  change the status.

The offline tests use synthetic reports on Windows and WSL. WSL also
replayed four directories from the four-layer CPU simulator and withheld
timings. Device speed, capacity and the unmodified
[project checks](../../CONTRIBUTING.md) require separate native evidence.
Keep the 13 suite samples out of tuning.
