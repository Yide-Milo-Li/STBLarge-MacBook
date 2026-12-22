# M5 Pro results after the session and cache merges

On the last build measured here, `fcfeb78`, default generation rose from **21.50 to 22.79 tokens/s**
(**+6.03%**) in four 512-token comparisons covering
code and story in both execution orders. Including their prompts gave
+5.51%. On three shorter inputs with one model
open, two prompts and two continuations, the default improved total throughput
by **+2.53%**. It requested the same
number of expert loads. Single-sequence generation did **not** reach 10×.

All 39 public pairs matched on recorded outputs.
The final sweep had 8 of 13 pairs with no swap or other timing exclusion.
All 8 improved, with **+22.97%** in generation and
**+21.27%** including prompts. Long generations dominate
these totals. Giving each clean task equal weight yields a geometric mean
gain of **+10.27%** in generation.

The first merge had six workloads with clean timings in both orders.
Generation improved from 21.69 to 23.16 tokens/s (+6.80%).
The gain including prompts was +8.18%. All six stayed below the sparse index selection threshold.
The [saved-session tests](#prompt-and-saved-sessions) isolate longer continuations.
No sweep produced a clean timing estimate across all 13 workloads.

[Machine-readable results](m5pro-integration.json) include revisions, shader and library
hashes, workloads, checks, timing exclusions and sensitivity to swapping.
The [compute and cache report](m5pro-compute-cache.md) and
[attention and prompt report](m5pro-attention.md) isolate individual changes
on earlier builds. Their gains overlap.

These results end at `fcfeb78`. The engine has since gained forwards of up to
eight positions for `stbl_step_n` and `stbl_prefill`, rollback of part of a
block, and MTP drafts on the device ([Phase 5 host checks](phase5-host.md)).
This report measures none of them. Its prompt times are those of a prompt fed
one position at a time.

## What shipped

| Area | Decision and evidence |
| --- | --- |
| Router and grouped requests | Keep ordered host projections and independent request grouping. Use the smaller tiles and revised wide F11 projection shapes on qualified hardware. Grouping applies to independent inputs at one resident layer. |
| Projections and cache | Read adjacent BF16 lanes for four shapes. Avoid waking idle readers with no queued work. Verify both CRC32C blocks concurrently only at the measured reader counts and capacities. Both must pass before binding. |
| Attention | Keep ordered parallel QSA from position 256 through 32,767 on the qualified profile. Perform stable selection in the existing submission. At positions 2,051 through 32,767 the ten selection splits are removed, reducing the submissions of a single step from 51 to 41. |
| Prompt | Skip unused vocabulary rows only when the finite-range bound proves them safe. Keep the full last projection, all requested outputs and the fallback. |
| Expert prefetch | Keep initial-fill hints opt-in with `STBL_METAL_PREFETCH_FILL=1`. Guesses can reserve free slots and cannot displace a resident expert. Actual selection uses the original router. |
| Retired | Drop the hot BF16 expert promotion and two-position MTP experiments. Packed grouping won all 18 post-setup comparisons. The [six completed MTP pairs](speculative.md) matched on outputs but fell from 14.592 to 13.700 tokens/s (−6.11%). The later Phase 5 host reference is separate. |

The numerical contract remains [BF16 with the existing accumulation and rounding rules](numerical-contract.md).
The checkpoint was Qwen4-35B-A3B at `c93e56b88723044caa5fb44d752795e41f7a0cc8`,
with the existing lossless expert store. These are Metal-to-Metal results on
one 48 GiB Apple M5 Pro running macOS 27.3. They do not establish CUDA parity.

## Release history

| Comparison | Baseline | Integrated | What changed |
| --- | --- | --- | --- |
| First merge | `ff78063` | `20e5085` | Integrated 22 remote commits with the measured decoder. Resolved five conflicts in the C API, expert stream, cache test, decoder test and API test. |
| Follow-up | `f1dc230` | `fcfeb78` | Compared the first parent of the next remote merge with the integrated tip, including draft staging, shared cache accounting and separate column tests. |

The first merge kept the upstream session, forwarding and profiling interfaces.
Its GPU selector rejects non-finite scores before any next token is published.
The test-only fix `1f356d3` retains late matches when a long process description
is abbreviated. The library installed for the first official session was
byte-identical to the measured one. The second comparison also includes
upstream integration changes, so the two gains cannot be added.

## Public decode

Both arms used the same unmodified `scripts/bench_suite.py`, public input bytes,
5,120 expert slots, eight readers, greedy decoding, no draft and no fill hints.
The first comparison ran 13 workloads twice, reversing both the workload order
and the two builds. The follow-up ran the complete suite once, alternating the
build order. Each sweep covered 34 turns, 24,746 emitted tokens and 71,349
evaluated positions per build. Every turn matched on emitted IDs, recorded
top logits, ranked expert routes and reported misses. The public suite saves
a subset of the logits. Full-vocabulary checks are described below.

A pair qualifies only with AC power, nominal thermal readings, normal memory
pressure and zero system swap-ins or swap-outs during both runs and the gap.
All 11 first-merge exclusions and five follow-up exclusions involved swap.
One pair in each comparison also had a non-nominal thermal reading.
Each full sweep kept the original attempt. No slow run was removed based on
its time. The control test uses the first qualifying pair in each cell for
two prompts, both orders and a 512-token cap. It has its own denominators.

| Comparison | Pairs | Faster | Generation tok/s | Gain | With prompt |
| --- | ---: | ---: | ---: | ---: | ---: |
| First merge, both orders clean | 12 | 12 | 21.69 → 23.16 | +6.80% | +8.18% |
| First merge, all clean pairs | 15 | 15 | 18.27 → 22.43 | +22.74% | +34.37% |
| First merge, including swap | 26 | 26 | 18.14 → 23.20 | +27.91% | +41.21% |
| Follow-up, all clean pairs | 8 | 8 | 19.31 → 23.74 | +22.97% | +21.27% |
| Follow-up, including swap | 13 | 13 | 18.13 → 23.20 | +27.97% | +40.73% |
| First merge, 512-token controls | 4 | 4 | 21.45 → 22.76 | +6.14% | +5.62% |
| Follow-up, 512-token controls | 4 | 4 | 21.50 → 22.79 | +6.03% | +5.51% |

Throughput divides total generation steps by total generation time. The first
prediction of each turn comes from the prefill. The last column adds the
prompt time. Neither includes loading the model. The two rows including swap
are sensitivity checks only. Among all 15 clean first-merge pairs,
only 2 reached index selection.
In the follow-up only `lbw-en-98` reached it among the 8 clean pairs.
Its 8,191 generation steps account for 65.8% of the
12,446 timed steps in that sweep. Below the threshold
the other 7 tasks improved from 20.91 to 22.52 tokens/s
(+7.70%, or +8.00% with prompts).
The long English continuation improved from 18.57 to 24.43 tokens/s
(+31.58%, or +31.26% with prompts).
These are complete task timings, including positions before selection.

Dropping any single follow-up workload gave a range of
+7.70% to +24.47% for pooled generation. The 95%
bootstrap interval for its equal-workload geometric mean was
+7.00% to +16.21%. The first merge's matched-order subset
had +6.85% for baseline first and
+6.75% for integrated first. Dropping any one
of its six workloads gave +6.58% to +7.02%.
Weighting those workloads equally gave +6.69%, with a
95% bootstrap interval of +6.27% to +7.15%.

Each result cell below gives the number of clean pairs and the generation
gain on those pairs. A dash means that only correctness was established for
that workload in that comparison.

| Workload | Turns | Positions per sweep | First merge | Follow-up |
| --- | ---: | ---: | ---: | ---: |
| `bfcl-multiple_0` | 1 | 736 | 2 / +7.53% | 1 / +8.52% |
| `bfcl-parallel_0` | 1 | 347 | 2 / +6.35% | 0 / — |
| `bfcl-simple_python_0` | 1 | 325 | 2 / +6.31% | 1 / +7.14% |
| `c-hashtable` | 1 | 1,083 | 0 / — | 1 / +8.72% |
| `chat` | 1 | 512 | 2 / +5.93% | 1 / +5.63% |
| `en-story` | 1 | 867 | 2 / +7.22% | 1 / +7.83% |
| `lbv2-66f39aa7` | 1 | 17,163 | 1 / +52.19% | 0 / — |
| `lbv2-66fcf2f2` | 1 | 23,411 | 0 / — | 0 / — |
| `lbw-en-98` | 1 | 8,227 | 0 / — | 1 / +31.58% |
| `lbw-zh-95` | 1 | 6,335 | 0 / — | 0 / — |
| `py-lru` | 1 | 1,076 | 1 / +8.46% | 1 / +7.96% |
| `tau-airline-113` | 22 | 10,475 | 1 / +36.86% | 0 / — |
| `zh-essay` | 1 | 792 | 2 / +6.83% | 1 / +6.85% |

## Prompt and saved sessions

Separate public C API tests timed `stbl_prefill` at 64, 128, 256 and 512
positions. Each input ran in both orders, followed by 16 generation steps.
The second panel of the first merge used different input and length
combinations. The follow-up repeated the first panel. The last column
adds model setup once to the prompt and continuation.

| Build pair | Clean / attempted | Prompt tokens | Prefill seconds | Gain | With 16 steps | With steps and setup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First merge | 16/23 | 3,840 | 227.65 → 205.30 | +10.89% | +10.58% | +6.44% |
| Follow-up | 8/8 | 1,920 | 113.34 → 102.01 | +11.11% | +10.81% | +6.76% |

The first merge also compared the same binary with initial-fill hints off
and on. All eight clean prefill pairs improved, with a pooled gain of
+5.69%. This measures one empty-cache call.
The reset experiment below includes continued use of the process.

The long tests passed a saved prefix from one build to the other through
`stbl_state_load`. They restored the same ordered manifest of 5,120 experts,
replayed the last prompt token, then timed 256 calls to `stbl_step`. Model
load, session restoration, warming and the last prompt call were outside
the timer. Ranked route logging and the API's full FP32 logit export were
inside. Each comparison scheduled AB, BA, BA, AB and retained the first
eligible attempt in each cell.

| Build pair | Prompt | Clean / attempted | Generation tok/s | Gain | Step p95 ms | All attempts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First merge | 2,053 | 4/4 | 16.17 → 19.76 | +22.22% | 77.86 → 66.30 | +22.22% |
| Follow-up | 2,053 | 4/5 | 16.15 → 19.81 | +22.61% | 81.85 → 69.60 | +22.89% |
| Follow-up | 22,900 | 4/4 | 13.39 → 20.51 | +53.16% | 84.83 → 57.20 | +53.16% |

Both uninterrupted builds were checked against previous captures, including
all 248,320 BF16 logits and the order of the eight selected experts at every
layer. The 2,053- and 22,900-token controls cover
573,370,880 and 5,750,097,920
logits per build. The two prefix files contained 107,907,652
and 548,399,548 bytes. Prefix state, continuation state,
logits, predicted tokens, ordered cache keys and every continuation's
cumulative miss count matched. The shorter boundary also exercised an
entire prefix in one call, with hints off and on. Different speculative
loads may change cache contents with hints enabled. The state and outputs
must still agree.

## Initial fill and reuse

The follow-up ran story, chat and code inputs with 43, 51 and 60 prompt
tokens and 96, 128 and 128 further steps. Each triple used three fresh
processes in one of all six possible orders. Each process ran the same
input twice with `stbl_reset` in between, retaining its expert cache.
OS file-cache state was uncontrolled. The clean set contains
18 of 20 triples.
A load request counts a demand miss or a prefetch request. Actual SSD bytes
depend on the store and the OS.

| Change | First decode | Repeat decode | Both with prompts | Also with setup | Total wins | Load requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control to default | +4.11% | +4.13% | +3.72% | +2.53% | 18/18 | +0.00% |
| Default to fill hints | +5.34% | -0.10% | +4.52% | +3.00% | 18/18 | +14.11% |
| Control to fill hints | +9.67% | +4.03% | +8.41% | +5.61% | 18/18 | +14.11% |

Across the 18 accepted triples, setup, both prompts and both continuations
took 479.82 seconds on the control,
467.96 seconds on the default and 454.32 seconds with hints. For hints versus the default, the paired geometric mean gain was
+3.06% with a 95% interval of +2.79% to +3.33%.
Keeping all attempts gave +3.01%.
The [earlier matched experiment](m5pro-compute-cache.md#net-cost-for-two-passes)
measured +2.94% in total, −0.36% on repeat generation alone and +14.22% in
expert bytes. These are workload-specific trade-offs. Normal decoding leaves
fill hints off.

Intervals use 10,000 bootstrap resamples with seed 81358, sampling entire
paired units. For the public comparison, each unit is a distinct workload
after pooling its qualifying orders. For repeated runs, each unit is a
qualifying triple. These intervals describe the tested inputs and device.

## Throughput at a resident layer

Each independent-request run compared widths 512 and 1,024 to width one
in the same process. Each build covered layers 0, 19 and 39 in forward
and reverse order, with 73,728 verified inputs per width. This measures
wall time at one layer with resident expert weights. It excludes attention,
loading, causal dependencies and time to accumulate the batch.

| Build | Width one µs/input | Width 512 | Width 1,024 | Smallest ratio at 512 / 1,024 |
| --- | ---: | ---: | ---: | ---: |
| First merge | 373.10 | 13.67× | 16.11× | 13.60× / 15.85× |
| Follow-up | 362.59 | 13.73× | 16.17× | 13.64× / 15.92× |

The speedups in the table include the benefit of batching.
The follow-up's two guarded `bench-throughput` records each contain
42 workloads, 33,768 samples and 30 memory phases. The median of the six
ordered host-router comparisons against the serial projection was
+6.11%.
The earlier [same-width comparison](m5pro-compute-cache.md#verification-after-retiring-the-negative-experiments)
measured a 2.76% improvement at 512 and 2.26% at 1,024 over the previous grouped path.
The [40-layer recorded-route tests](m5pro-compute-cache.md#grouped-replay-on-real-routes)
measured 8.50× to 8.58× at width 1,024 on different inputs and schedules.

## Verification and limits

- Both integrations ran 47 core checks and 16 entry checks, plus reference
  and archive checks. Each full checkpoint pass covered 10,496 slots,
  62,976 output comparisons and 80 sublayers with zero FP32 or BF16
  differences. Three cache policies replayed 11,520 layers without a
  differing byte. The correctness replay requires every layer to match.
- The parallel selector matched 67 finite device cases through position
  32,767 and rejected 18 non-finite cases. Poisoned in-process state
  caused both selectors to reject the token at position 2,052, layer 3,
  without publishing logits, advancing position or allowing the failed
  session to be reused. The GPU diagnostic reports the stage and layer.
  The host version also reports the index of the invalid score.
- The head check covered all 65,536 BF16 encodings, 22,384 array cases
  and eight injected or control cases per build. Seven more C API cases
  per comparison covered prompt lengths 1, 63, 64, 65 and 128,
  null logits, all-row output, residual streams and continuation.
- Each integrated build passed 15 Python compatibility tests and seven
  real CLI executions. Story and long inputs matched the controls on
  the full saved output and rank files. The real `serve.Engine` test
  verified interleaved sessions, streaming, seeded sampling, disk prefix
  reuse and all 5,120 cache keys. These checks bypass the HTTP transport.
- Both official single-version checks repeated 256-token story generation
  and two 512-token workloads. The repetitions matched. They are
  correctness controls only. Some windows had swap activity.
- The follow-up passed 51 decode session tests
  and 100 suite session tests. It also checked
  restored sessions before and after index
  selection, widths 1 through 8 through the C API and error handling for
  unsupported partial rollback and device drafting. The independent column
  test covered 649 matrices at eight widths.
  The draft reference and its 25 mutation
  checks ran on the host. Neither result establishes a multi-column
  production decoder or Metal MTP throughput. Both were added after `fcfeb78`.
- The first attempt at the archive checker ran in a source snapshot and
  failed its Git-relative path check. It passed at the repository root.
  The two session harness failures on long process names passed after
  the diagnostic fix. The memory guard interrupted three prefix captures
  and one restored run across the two comparisons. They were repeated
  with the same limits. The archives preserve those four interruptions
  separately from the completed runs. The follow-up fault harness was
  rerun with its paths bound to the measured source snapshot.

## Reproduction

Use a Mac with the Metal toolchain, the exact checkpoint and its lossless
`.f11` and `.f11res` expert stores. Prepare at least 64 valid token IDs,
one per line, and the built public suite directory. Set
`CKPT`, `IDS` and `BENCH` to absolute paths and use a clean checkout.
These commands cover the main release checks. The comparison requires
separate builds of the listed commits, the same prompts and the ordering
and eligibility rules above. Run hardware tests sequentially.

```sh
set -e
export CKPT IDS BENCH
make -C stbl/metal/compute test-real MODE=full
make -C stbl/metal/compute bench-throughput
make -C stbl/metal/cache test-host test-sanitize test-metal test-faults
make -C stbl/metal/engine test-session test-suite-session test-server-entry test-suite-entry
make -C stbl/metal/engine test-api test-state test-dense COLUMNS=8 POSITIONS=3
make -C stbl/metal/engine install
SESSION="$(mktemp -d)/session"
make -C stbl/metal/engine check1 SESSION="$SESSION"
make -C stbl/metal/engine check2 SESSION="$SESSION"
python3 -B tests/metal/decode/run_suite_session.py check "$SESSION"
```

The following archives contain the earlier comparisons and both integrations.
They are separate from the repository. The two integration bundles include offline
verification instructions and source manifests. They exclude checkpoint
weights, raw states and executable files.

| File | Entries | SHA-256 |
| --- | ---: | --- |
| `verified-evidence.zip` | 1,479 | `7aea213a36327ef6e492ee2132e87c1b6003e7eb4281b3fb706febfb6fa9582c` |
| `verified-attention.zip` | 1,014 | `f97a0cb6595ebe5e294b8074f426c2d86f1c492cf2e811c756c798994116cad2` |
| `verified-integration.zip` | 382 | `c8e4eda0b8789a4824cfb7e9a27429646a1fd691d292ae8c5acd51938518f0e3` |
| `verified-landing.zip` | 447 | `875812903b8ed74b61006a6d444b57bf46279809f841f1c2cdded680f9f2cf75` |
| `p3-evidence.zip` | 245 | `78c4500281cab523d6a8ef0c0c1d447643a31efd039f11d9f401f19684b9c1f6` |
