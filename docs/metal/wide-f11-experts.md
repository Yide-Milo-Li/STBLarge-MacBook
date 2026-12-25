# Wide F11 expert projections

This standalone Qwen4 experiment compares one wide expert projection with
[grouped F11](forward-f11-columns.md) on the same jobs. It covers gate/up
(`1024 × 2048`) and down (`2048 × 512`). The decoder, `LayerPrefill`,
`F11Policy` and `kForwardWidth` keep their existing behavior.

| Jobs for one expert | Control A | Candidate B |
| --- | --- | --- |
| 1 | Single GEMV | Same |
| 2–8 | One grouped GEMV | Same |
| 9–16 | Groups of eight and a remainder | One 16-column tile |
| 17–32 | Groups of eight and a remainder | One 32-column tile |
| 33–64 | Groups of eight and a remainder | One 64-column tile |

A one-job remainder uses the four-value word decoder for gate/up and the
byte decoder for down. Both modes cap a submission group at 64 jobs.

## Work per tile

The [shader](../../stbl/models/qwen4_moe/metal/wide_f11/kernels_qwen4_wide_f11.metal)
assigns four rows to each threadgroup. Its first SIMD group decodes all
four rows into a 16 KiB threadgroup array of BF16 words. After one barrier,
each SIMD group reads that panel for up to eight positions. This trades
shared storage and idle lanes during decode for one pass over the packed
weights and exception bytes. Short tiles still pay for the full array.

The SIMD lane selects the row and four K residues. Each column keeps four
FP32 FMA chains, XOR reductions at 4, 2 and 1, and the final sum
`(x + z) + (y + w)`. The optional FP32 trace precedes BF16 rounding.
Independent byte offsets preserve the source and rank destination of each
job. Inactive groups reach the barrier and skip all inputs and stores.

## Binding and lifetime

Only the experiment defines `STBL_WIDE_F11_EXPERIMENT`. Its Objective-C++
translation unit includes the existing dispatcher once, giving the new
encoder access to the same block checks and commit ledger as grouped F11.
The model subdirectory stays outside the installed shader list.

Both encoders require a job array with 1 to 64 entries. The wide encoder
checks the complete group for aliases. Control A checks each dispatch
separately, following `LayerPrefill::encode_jobs`.
A barrier orders control dispatches that share a rank. Every wide job must
match one validated binding generation. The batch tracks that token, the
packed block, exception slice, selection word and individual input and
output slices through completion.
An unavailable wide pipeline fails the encode. Discard the failed batch.
If a rebind invalidates a submission before commit, rebuild from current
views while the caller still owns the slot.

The runner owns synthetic buffers through the wait and stops on failure.
It never acquires an evictable cache slot. A future caller using live
weights must keep its route lease through completion, rebuild at most once
on a stale binding and quarantine the lease if completion is uncertain.

## Host checks

Run from the repository root with a C++17 compiler and Python 3.

```sh
make -C stbl/metal/engine -j2 test-wide-f11-host test-wide-f11-host-sanitize
make -C stbl/metal/engine -j2 test-wide-f11-replay
make -C stbl/metal/engine -j2 test-wide-f11-mutations
make -C stbl/metal/engine -j2 test-wide-f11-calibration test-wide-f11-calibration-sanitize
```

The WSL checks on x86-64 Ubuntu 24.04 with GCC 13.3 compile the candidate
Metal source as C++. The simulator executes the shader lane by lane and
counts decodes, barriers, vector FMAs and shuffles. It checks every BF16
payload and the rounding boundaries. The control unpacks to BF16 and runs
the ordered host GEMV. Both paths must match the original dense fixture
bit for bit, including padding and inactive ranks. The cases cover both
exception bindings, empty and nonempty lists, stale generations, conflicting
submissions and a batch destroyed in flight. One row stays finite only with
fused adds and one keeps the sign of a zero sum. Each identity field, shape
and device limit is refused on its own. The sanitizer build stops the shader
outside the ranges it declares. The mutation target requires each changed
source to compile and fail its specific check.

## Replay a layer trace

Use one layer-wise JSONL file from a checked [prefill trace session](prefill-profile.md).
In a diagnostic build, `LayerPrefill::encode_jobs` counts consecutive jobs
for the same leased slot before either projection splits them into eights.
Only a completed submission writes `expert_jobs` and the ordered lengths
in `expert_runs`. A rebuild starts with empty counters. A new lease or a
flush at `8 × top_k` jobs starts a new record, even when one expert spans
two batches. The new fields contain counts only.

The [reader](../../tests/metal/decode/wide_f11_replay.py) checks each batch,
both projection and activation dispatch counts, and the final
`expert_run_count`, `expert_run_jobs` and `routed_batches`. Job totals must
match the per-layer counts and `positions × expert_layers × expert_top_k`.
The dispatches of all submissions, dense ones included, must add up to the
stage totals. It rejects incomplete, concatenated, chunked and older traces.
`jobs_per_expert` counts a whole span and loses the submission boundaries.
It comes from the route selection, so the reader uses it to bound the number
and length of the runs. A full batch can cut at most one group in two.
The reader limits each JSONL record to 4 MiB and spools the counts to a
temporary file. The runner reuses at most 64 synthetic experts.

Set `TRACE` and `COSTS` to absolute paths. The optional JSON cost file
accepts `gate_up` and `down`, each with independent `global` and `window`
entries. Here is a synthetic test input in arbitrary units.

```json
{
  "gate_up": {
    "global": {"control": [2,2,2,2,2,2,2,2], "64": 3},
    "window": {"control": [2,2,2,2,2,2,2,2], "16": 3}
  },
  "down": {"global": {"control": [2,2,2,2,2,2,2,2], "32": 3}}
}
```

Each control entry prices one dispatch with 1 through 8 active columns.
A wide tile costs the same for a partial or full tile. Use positive integers
up to `2^31 - 1` in consistent units and a file of at most 4096 bytes. Supply
only widths qualified for the experiment. Missing widths and unsupported
pipelines drop out before submission. Missing rows or no file keep control.
The [planner](../../stbl/models/qwen4_moe/metal/wide_f11/wide_f11_replay.h)
compares the original split with full tiles followed by a control or masked
tail. Control wins ties. For 33 jobs the example selects a 64, two 16s
and a scalar, a 32 and a scalar, and control for the unpriced down window.
The costs only select the plan. `bench-wide-f11` cannot fill a whole row. It
skips control groups of 2 to 6, uses only global exceptions and packs 19%
exceptions.

```sh
make -C stbl/metal/engine -j2 replay-wide-f11-host TRACE="$TRACE" COSTS="$COSTS"
make -C stbl/metal/engine -n bench-wide-f11-replay TRACE="$TRACE" COSTS="$COSTS"
```

The WSL host checks use mock Qwen4 traces and synthetic costs. For native
timing on Apple Silicon, run `test-wide-f11` first, then omit `-n` on
`bench-wide-f11-replay`. Keep the trace session, cost inputs and runner
output together. Use separate training and held-out inputs. The runner
prints the trace digest, input costs, run frequencies and plans as
`active jobs/tile width`. Each pass replays every submission in order for
one projection and binding, using BF16 outputs. It checks dispatches, each
wide tile's selection word and all results against the dense fixture.

The native runner holds the benchmark lock, warms up each mode and runs
A/B/B/A. Each sample sums submission times from batch creation through
completion, with separate encode and GPU totals. File reads, width selection,
input reset and verification are outside the timer. The trace supplies job
counts and boundaries. Weights, input vectors and rank destinations are
synthetic. Every replayed expert has about 2.6% exceptions, the
[average of real checkpoints](phase0-m5pro-baseline.md), and each section
prints the range it used. Run `i` of every submission reads the same
expert, whose weights can stay in a cache between submissions. A prefill
moves on to other experts. This measures isolated projections and cannot
qualify a prefill default or show a change in end-to-end latency.

For changing weights across submissions, use the separate
[expert pool replay](wide-f11-pool.md). It accepts the same layer traces
and cost rows. It can also schedule a route file that supplies actual
expert IDs, positions and ranks, including files flagged as synthetic.

## Calibrate replay costs

The [calibration tool](../../tests/metal/decode/wide_f11_calibration.py)
uses the same fixture and output checks as replay. Each projection runs with
both a global list and a bounded window. The four rows each cover all 64
active job counts. Expert 0 has 54,385 exceptions in gate/up and 27,226
in down, about 2.6% in each. Inputs, ranks and exception bytes stay fixed
between arms. No prompts or suite samples enter calibration.

| Active jobs | A | B |
| --- | --- | --- |
| 1–8 | One control dispatch | Same control dispatch |
| 9–16 | Original split into eights and a tail | One 16-column tile |
| 17–32 | Original split | One 32-column tile |
| 33–64 | Original split | One 64-column tile |

On a quiet Apple Silicon Mac on AC power, use a clean checkout and a new
absolute directory for `CALIBRATION`. Set `TRACE` to a checked training
trace and reserve a separate trace for validation. Run these commands
one at a time from the repository root.

```sh
make -C stbl/metal/engine test-wide-f11
make -C stbl/metal/engine calibrate-wide-f11 CALIBRATION="$CALIBRATION"
make -C stbl/metal/engine check-wide-f11-calibration CALIBRATION="$CALIBRATION"
make -C stbl/metal/engine bench-wide-f11-replay TRACE="$TRACE" COSTS="$CALIBRATION/costs.json"
```

The measurement target builds a separate executable. The suite checks
for competing processes and requires 60 seconds of quiet VM counters.
The runner takes the exclusive benchmark lock. For each job count it
warms up both arms, then runs three A/B/B/A rounds with eight submissions
per slot. Every submission must match the dense BF16 reference bit for bit,
preserve all unused bytes and pass the dispatch and selection word checks.
Wall time starts before batch creation and ends after completion.

Keep the directory with the build. `manifest.json` identifies the session,
host, revision, executable, flags and shader hashes. `attempt.json` records
the launch, health checks and raw digest. The header in `raw.tsv` identifies
the Metal device, math settings and compiler. Each data line records the
manifest digest, projection, binding, rows, K, exception count, jobs,
round, slot, arm, repeat, dispatch count, selection word (zero for control)
and encode, GPU and wall nanoseconds. A failed or flagged attempt leaves
its evidence and issues no prices. Investigate before using a fresh directory.

### How a row qualifies

Each slot contributes its mean per submission. `summary.json` reports the
median, range, six adjacent paired gains (`1 - B/A`), repeat noise and
reasons for withholding prices. Noise is range divided by median, taking
the larger of the two arms. The identical control arms at 1–8 jobs form
one pool. A GPU or wall spread above 10% drops the affected width. A noisy
control drops its whole row. This is a screening limit for this experiment.

Replay adds dispatch costs, so the tool prices single dispatches in GPU
nanoseconds. Summing wall times would charge a separate command buffer
and wait for every piece. Each control costs its median rounded down.
A width costs the largest median across its full tile and all reachable
masked tails, rounded up. On the full tile, and wherever that price would
beat the control split, both GPU and wall time must improve in every pair
and their median gains must exceed their respective noise. Otherwise the
width drops out. The full tile always counts because the planner can put it
ahead of a cheaper tail, even at a price that only ties its own split.
The original planner keeps control on ties or missing rows.

Dispatches in one batch can overlap on the GPU. A sum of single prices
ignores that. The paired rows time whole submissions, but B is always one
tile there. Only replay times a plan that combines several pieces.

Only a fresh native run can issue `costs.json`. The check target recomputes
the report and costs against the same host, build and shaders. Run it before
reusing the file. Replay itself accepts plain JSON and cannot verify its
origin. The host targets run one A/B pass per cell without timing and test
the pricing rules with temporary synthetic records. They provide no measured
prices. Validate any promising plan on held-out route skew and in a full
prefill before drawing performance conclusions.

## Native checks and timing

Inspect the native commands on a host without Metal.

```sh
make -C stbl/metal/engine -n test-wide-f11 bench-wide-f11
```

On Apple Silicon, run the two targets separately without `-n`, starting
with `test-wide-f11`. The native control calls the existing dispatcher
kernels. Every pass checks dispatch counts and the tile width written
by the GPU. A zero in `verified_tiles` denotes an unchanged control path.

`bench-wide-f11` takes the exclusive Metal benchmark lock. It measures
individual group sizes and a synthetic 64-job mix of six distinct experts
with counts 33, 16, 9, 3, 2 and 1. Each shape and workload gets one warmup
per mode and three A/B/B/A rounds. The workload uses global exceptions and
BF16 output. Wall time starts before batch creation and ends after the
wait. It includes the group plan of mode B, which no control run makes. Allocation, input reset and verification are outside that interval.
The runner prints raw encode, GPU and wall microseconds, paired wall gains
and the wall median and range per mode.

Host simulation cannot establish Metal compilation, GPU parity or speed.
The synthetic benchmark excludes routing, cache reads, SwiGLU and the rank
reduction. Production decisions still need measured route distributions
and an end-to-end prefill comparison on the device.
