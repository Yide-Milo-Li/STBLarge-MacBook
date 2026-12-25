# Wide F11 expert pool replay

This opt-in [runner](../../tests/metal/decode/wide_f11_pool.cpp) changes the
weights read by successive submissions. It measures one Qwen4 projection
at a time. The [fixed-index replay](wide-f11-experts.md#replay-a-layer-trace),
calibration, installed shaders and prefill defaults stay unchanged.

## Run on a host

From the repository root, set `OUT` to a fresh absolute scratch directory.
The host and sanitizer targets need GCC with the AddressSanitizer headers,
Python 3 and the existing simulator. The commands below use a synthetic
route trace. The example schedules 16 positions, then a one-position tail.
The last two records are decode records and supply no replay jobs.

```sh
make -C stbl/metal/engine CXX=g++ BUILD="$OUT" -j2 test-wide-f11-pool test-wide-f11-pool-sanitize
"$OUT/wide_f11_trace_tool" synth --out "$OUT/demo.trace" --shape 1,4,2 --prefill 17 --decode 2 --seed 11 --reuse 0.7
make -C stbl/metal/engine BUILD="$OUT" replay-wide-f11-pool-host ROUTES="$OUT/demo.trace" POOL=6 SPAN=16
```

For a layer trace, set `TRACE` to the absolute path of one complete
layer-wise JSONL file. Choose a pool large enough for all experts in a submission. Supply
`COSTS` separately to try the same four cost rows as fixed-index replay.
The tests exercise partial prices, repeated tiles and scalar tails.

```sh
make -C stbl/metal/engine BUILD="$OUT" replay-wide-f11-pool-host TRACE="$TRACE" POOL=32
```

## What comes from the input

| Input | Preserved | Modeled |
| --- | --- | --- |
| `ROUTES` | Prefill expert IDs in rank order, layer and absolute position | Cold membership, lease order, spans and submissions |
| `TRACE` with attribution | Layer, span, job positions, run order and submission boundaries | Expert IDs and ranks |
| Count-only `TRACE` | Ordered run lengths and submission boundaries | Expert IDs, ranks and batch-local positions |

Use exactly one input. The [route reader](../../stbl/metal/cache/route_trace.h)
checks the complete STBLRTRC file, including CRC, shapes, positions, rank
uniqueness and decode records. `synthetic_routes` and `capture_flagged_routes`
describe the file flag. The flag alone cannot establish capture provenance.
For each span (default 776 positions, override with `SPAN`) and layer,
the reference prefill scheduler starts with empty slots. It orders groups
by descending use count and breaks ties by ID. Each lease covers up to
`top_k` experts and flushes after `8 × top_k` jobs or at lease end. A split
expert keeps the same weight slot. The runner checks every scheduled
position and rank against the file and requires complete prefill coverage.

JSONL replay keeps the [existing checks](wide-f11-experts.md#replay-a-layer-trace).
When positions are present it also checks the complete attribution schedule
and compares both reads by SHA-256. Synthetic expert IDs rotate through the
pool, one per run, and continue from one submission to the next. The
assignment skips IDs already used in the batch or at any of the run's
positions. If it runs out, increase `POOL`. A synthetic 776-position
capture with 256 experts and top-8 did not fit 32 slots but fit 64. Without
attribution, each batch gets a local span large enough for its longest run
and its jobs at the recorded top-k. No attempt is made to infer whether a
run in the next batch continues an expert. The rank at a position rotates
with the number of jobs already assigned there. The report marks these
labels as synthetic, and the positions too for a count-only trace.

## Weight reuse and bindings

`POOL` sets the number of synthetic weight slots, from 1 to 256 and at
least the declared expert count for a route file. `SEED` defaults to 1
and accepts unsigned 32-bit integers. Slot `(seed + layer + ID) % POOL`
stays fixed for every visit. Count-only batches use layer zero. Distinct
layers may share a weight. Compare `logical_keys` with `cold_slots` to
see how much sharing occurred. Bin zero of `reuse_distance` counts back-to-back
uses. Bin d counts returns after d other distinct slots, in run order
over one pass. These counts describe weight accesses, not hardware cache hits.

For a layer trace, `POOL` sets the reuse distance. A weight returns after
about `POOL - 1` other slots, sooner where the assignment skips IDs or a
new span goes back to layer zero. An expert split across two submissions
would read its weights again at once, which these labels miss. Use a route
file to replay reuse by expert ID.

Each slot holds a deterministic synthetic BF16 matrix packed losslessly as
F11. Gate/up cycles through outlier probabilities of 0, 0.5, 1.5, 2.6, 5,
10 and 19 percent by slot, and down shifts the cycle by three. These are
stress cases. `exceptions_by_slot` reports actual encoded counts for each
projection and marks unused slots with `-`. The two exception bindings
use the same matrix. The runner allocates only touched slots.

A shared buffer holds gate inputs by position and down outputs by
`column × top_k + rank`. Batch SwiGLU traces and route files use
job-ordered gate outputs and down inputs. Rank SwiGLU traces give each
rank its own gate, intermediate and down vectors. The synthetic input
bank repeats every 64 columns for gate/up and every 64 job indices for
down, with an offset for span start and layer. The projections run
independently, without a SwiGLU or rank reduction.

The runner limits a route file to 64 MiB, a JSONL line to 4 MiB, a span
to 1,024 positions, and the frozen schedule to 8,388,608 jobs and 524,288
submissions. It charges up to one exception byte per weight before
allocation and caps packed buffers, reference vectors, inputs and two
copies of the work area at 1,536 MiB. The schedule, route parser, one
temporary dense matrix, packing scratch and driver overhead are separate.
Only one projection and binding live at a time. Byte counts in the report
describe payloads and do not measure process or device memory.

## Interpreting a run

The runner prints a CRC32C over the ordered submission and job coordinates
and checks it against every pass. Each batch checks the actual weight
bindings, byte offsets, dispatch count, every wide selection word, BF16
outputs against ordered dense GEMV, and all other work bytes. Unpriced,
tied or unsupported widths retain control or a cheaper supported split.
The JSON cost file carries no proof of calibration. The cost model does
not adjust for exception density.

The x86-64 WSL checks use Ubuntu 24.04, GCC 13.3 and synthetic Qwen4 inputs.
They exercise the C++ simulator and reject timing requests. Inspect the
native command without launching Metal as follows.

```sh
make -C stbl/metal/engine BUILD="$OUT" -n bench-wide-f11-pool ROUTES="$OUT/demo.trace" POOL=6 SPAN=16 POOL_OUT="$OUT/native"
```

Native measurements require a clean Apple Silicon checkout and a new
absolute `POOL_OUT` directory. Run the native Wide F11 parity checks first.
The wrapper applies the suite's AC, competing process and 60-second quiet
VM checks. The target rebuilds the runner for each session. The wrapper
refuses output that names another device, revision or set of shader hashes.
Keep the input, costs, build, `raw.txt` and `attempt.json` together.
Discard timing conclusions from any failed or flagged run.

The native runner holds the benchmark lock, warms both arms and measures
A/B/B/A. A uses the original grouped split. B uses the existing planner.
Each sample sums encode, GPU and wall times separately over submissions.
Wall time starts before batch creation and ends after completion.
Scheduling, reset, allocation and verification stay outside the timer.
Those operations can still affect cache state. This replay excludes weight
loading, routing and the rest of prefill. It cannot qualify an engine
change or establish an Apple Silicon speedup.
