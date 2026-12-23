# Qwen4 on M5 Pro, compute and cache measurements

This report covers the builds before the session API merge. See the
[post-merge comparison](m5pro-integration.md) for the later baseline,
measured up to `fcfeb78`, with additional checks and results.

`7e83851` is the control after updating the branch. `5fb58e7` is the measured decoder.
Both use checkpoint `c93e56b88723044caa5fb44d752795e41f7a0cc8` on a 48 GiB
Apple M5 Pro with macOS 27.3, AC power and high power mode. These builds
share the [numerical contract](numerical-contract.md) and the [qualified GD
selection](phase2.7-m5pro.md). The main shader did not change. See the
[paired results](m5pro-compute-cache.json) for the build and shader hashes,
timing totals, exclusions and comparisons by order.

See the [integrated decoder measurements](m5pro-attention.md) for the
subsequent attention and prompt changes. The results overlap.

The default compute and cache path improved first-pass generation by **4.30%** without extra
expert I/O. Optional prefetch during initial fill raised the total gain to
**10.43%** at the cost of 18.61% more expert bytes on the first pass. Keep
prefetch off for repeat workloads or when read traffic matters. The [MTP
experiment](speculative.md) was retired.

These results do not support a 10× single-sequence claim. That would require
about 4.97 ms per generation step at the measured control rate. Even the
default candidate's GPU time alone averaged 27.59 ms. Its 248,320 × 2,048
BF16 output projection reads a 1.017 GB matrix and took 3.42 ms in isolation.
An additional 320 routed slots span 1.400 GB per position. Streaming just
those two sets of bytes once from memory at the [Phase 0](phase0-m5pro-baseline.md)
rate of 295 GB/s would take 8.19 ms. This estimate assumes full reads with
no reuse and excludes other layers and overhead. It explains why independent
requests sharing weights have a different throughput ceiling.

## One sequence

The decoder ran 40 layers with eight readers, 5,120 expert slots and an 8,192
position limit. Each process loaded the model once. The first pass started
with an empty expert cache. The repeat restarted the same prompt within that
process, keeping its expert cache. The OS file cache was uncontrolled. We
measured each call to `Qwen4Decoder::step` from entry through greedy choice.
Evidence copies, the final drain and process launch were outside the timers.
The generation rates count steps after the prompt. The other ratios include
the prompt, then model setup once for the first pass.

| Comparison | Pass | A → B tok/s | Pooled gain | Paired 95% interval | Faster pairs | A → B p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Control → default | First | 20.114 → 20.979 | +4.30% | +3.39% to +4.83% | 12/12 | 64.32 → 61.81 |
| Control → default | Repeat | 22.782 → 23.818 | +4.55% | +4.03% to +4.79% | 12/12 | 54.15 → 51.54 |
| Control → prefetch | First | 20.027 → 22.116 | +10.43% | +9.37% to +11.92% | 12/12 | 64.63 → 56.49 |
| Control → prefetch | Repeat | 22.812 → 23.703 | +3.91% | +3.32% to +4.26% | 12/12 | 54.05 → 51.71 |
| Default → prefetch | First | 20.923 → 22.053 | +5.40% | +4.46% to +6.78% | 12/12 | 62.29 → 56.18 |
| Default → prefetch | Repeat | 23.792 → 23.706 | −0.36% | −0.72% to −0.01% | 4/12 | 51.54 → 51.64 |

Every comparison has its own paired control. The last two rows use the same
binary for both arms. With the prompt included, the first-pass gains against
the control were 3.52% by default and 12.79% with prefetch. Including model
setup as well gave 2.10% and 6.75% respectively.

The three fixed inputs were story (43 prompt positions, 96 generation steps),
chat (51 and 128) and code (60 and 128). For each comparison we fixed the
workloads and order before measurement. Each workload ran in both orders.
All three comparisons used four pairs per prompt. Each arm ran in a separate process.
We retained the first eligible attempt for each cell. The overall rate divides total
steps by total time. Intervals resample whole pairs 10,000 times with seed
81358 and take the 2.5th and 97.5th percentiles of the geometric mean speedup.
They measure variability on those fixed workloads. They say little about
unseen prompts or other devices.

A qualifying pair needed AC power, low power mode off, nominal thermal
endpoints, normal memory pressure, allocations within the device budget and
unchanged system swap counters across both arms and their gap. The probes
sampled through setup, the prompt, every 64 positions, drain and teardown.
The three comparisons excluded 6, 2 and 2 pairs respectively for swap.
Including every attempt for sensitivity gives first-pass gains of 4.40%,
10.81% and 4.98%. The primary results exclude those attempts.

At 2,048 slots, four additional chat and code pairs improved 15.530 to
16.416 tok/s (+5.71%). At 5,120 slots two pairs with a 128-position prompt
and 192 generation steps improved 22.281 to 23.195 (+4.10%). Two further
checks used 2,053 prompt positions and 16 more steps. Both crossed the QSA
split, increasing the batch count from 41 to 51 at position 2,051 (zero
based). Those two checks used different treatments and serve only as
correctness evidence.

Across these five plans all 54 attempts passed the output comparisons.
The 44 eligible pairs covered 18,296 positions per arm. With the swap
exclusions included for correctness, each arm covered 21,850 positions
and 5,425,792,000 BF16 logits. The 517,032 bytes checked per position include
the input and choice, all 248,320 logits, all 8,192 final residual words
and each layer's eight ranked experts, FP32 weights, scores and score sum.
Pass one was compared in memory with pass zero. The process snapshots were
compared byte for byte and hashed. The same inputs and step counts produced
the same captures across plans. These are Metal-to-Metal comparisons.

## What changed

- In [dense.cpp](../../stbl/metal/compute/dense.cpp), four BF16 projections
  use the [paired kernel](../../stbl/metal/compute/kernels_dense.metal) on the
  measured M5 Pro profile. Each lane loads two adjacent BF16 values and
  maintains two independent FP32 FMA chains. The same 32 residues are added at
  distances 16, 8, 4, 2 and 1 before BF16 round-to-nearest-even. The traced
  FP32 path and the fallback for other profiles keep the original encoder.
  The shape guard covers rows × columns of 256 × 8192, 4 × 8192, 32 × 2048
  and 8192 × 256. A separate sweep found little change on the vocabulary
  projection, so it retains its original implementation.
- The [expert cache](expert-cache.md) checks both queues under its mutex
  before waking readers. A fully cached layer with no other work no longer
  wakes eight threads. Demand, promoted prefetches and partial loads on
  failure retain their notifications. Slot pinning, CRC checks and completion
  requirements stay in force.
- The optional [next-layer prediction](../../stbl/models/qwen4_moe/metal/decoder.cpp)
  projects the next router on the current MoE input in the existing command
  buffer. The CPU enqueues guesses after requesting the current layer. Reads
  can overlap demand reads and the next GPU submission. Actual routing always
  uses the true logits for that layer. The cache checks the available slots
  while holding its lock, so a guess cannot evict a resident expert. The first
  check avoids the projection once fewer than eight free slots remain. An
  external route callback takes precedence over fill hints.

### Block checks

We screened a parallel CRC32C per slot, followed by a separate confirmation
against `7ef3488` on chat, English story, Chinese essay and Python LRU inputs.
Each ran in both orders with 256 generation steps per case, eight pairs per
capacity. Six further pairs had swap. All 16 eligible pairs improved, with
the same bytes, misses and outputs. Both orders and the sensitivity check
including exclusions were positive. The two block checks still finish before
binding. The first bad block in file order supplies the diagnostic.

| Slots | A → B µs per slot checking CRC | A → B tok/s | Gain | Paired 95% interval |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 149.23 → 103.02 | 15.921 → 16.285 | +2.29% | +1.52% to +3.34% |
| 5,120 | 140.32 → 98.54 | 22.142 → 22.289 | +0.67% | +0.51% to +0.83% |

These are per-reader service times and can overlap. Only the two measured
capacities at eight uncached readers on an M5 Pro use concurrent checks by
default. At 5,120 slots, the final default comparison against `7e83851`
reduced mean GPU time from 28.60 to 27.59 ms, lookup and release from
0.431 to 0.169 ms, and demand wait from 9.90 to 9.44 ms per generation step.

### Prefetch during fill

Use `STBL_METAL_PREFETCH_FILL=1` with the Metal library or `--prefetch-fill`
with the decoder test. The default is off. In the same-binary comparison,
40,917 guesses required a read, 19,744 of those guesses were used and
4,837 arrived late. Mean first-pass demand wait fell from 9.51 to 7.27 ms.
Total first-pass expert I/O including the prompt rose from 284.97 to
338.53 GB. No repeat issued a prefetch read. Repeat throughput was slightly
lower. In an earlier eight-pair screen, using four hints in place of eight
saved 11.10% of the bytes but lost 1.56% of generation throughput and 4.03%
including the prompt. Retain eight for the opt-in mode.

The alternative of issuing guesses throughout the run consumed too much
bandwidth in trace replay. With 5,120 slots and 256 warmup positions,
chat, code and long-document LRU reads rose from 36.6, 59.9 and 47.8 MB per
step to 130.3, 211.6 and 171.5 MB with unrestricted eight-way lookahead.
These are simulated bytes.

### Net cost for two passes

A second analysis sums the initial and repeated decode in each original
pair. It includes 2,816 generation steps per arm per comparison. The last
column shows total elapsed time for generation, both prompts and one
model open per process. This describes one specific reuse pattern. The ratio divides
total control time by total treatment time for equal work. Percentages
express changes in throughput.

| Comparison | Generation | With prompts | With prompts and setup | Expert bytes | Total time A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control → default | +4.42% | +3.96% | +2.80% | unchanged | 316.27 → 307.64 s |
| Control → prefetch | +7.28% | +9.01% | +6.01% | +14.09% | 318.39 → 300.35 s |
| Default → prefetch | +2.62% | +4.41% | +2.94% | +14.22% | 309.99 → 301.14 s |

All 12 eligible pairs in each row improved on all three time measures.
For the switch alone, the paired interval on generation was +2.09% to
+3.54%. For the full operation it was +2.60% to +3.39%. Both orders
improved. These paired trials used `5fb58e7`. The final decoder also
passed the output checks with the switch on. The [post-merge comparison](m5pro-integration.md#initial-fill-and-reuse)
measures the marginal cost and benefit again with the later attention kernel.

### Synchronization experiments

An early shared-event signal still followed by the normal command-buffer
completion check saved 17.9 µs on average over 7,680 measured layer
submissions per mode in an interleaved screen. The separate eight-pair
decoder comparison lost 0.15% on the first pass (interval −2.10% to +0.89%)
and gained 0.85% on repeat. Its first-pass result changed sign by order.
This change was dropped. So were a completion semaphore, skipping a second
ready-slot check and grouping F11 ranks that reduced dispatches without
showing a reliable wall-time win.

## Independent requests

The comparison uses `7e83851` and `7ef3488`. The later cache changes do not
participate in this resident path. The [request benchmark](../../metal/bench/bench_moe_requests.cpp) used the
same 2,048 distinct inputs on each of layers 0, 19 and 39 in each process.
Each path evaluated 12,288 inputs per process, rotating all six path orders.
Per layer, process pairs ran AB, BA, BA, AB. All request IDs, ranked experts,
BF16 logits and outputs, and FP32 route weights were checked against the
serial BF16 control. Each width below includes 147,456 timed inputs per arm.
These are resident MoE sublayers with a backlog. Attention, loading the
weights, queue arrival delays and token sampling are outside the measurement.

| Width | A µs/input | B µs/input | Pooled gain | Pair wins | 95% interval for paired gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 363.850 | 363.022 | 0.23% | 9/12 | 0.01% to 0.43% |
| 512 | 27.176 | 26.431 | 2.82% | 12/12 | 2.63% to 3.02% |
| 1024 | 22.966 | 22.450 | 2.30% | 12/12 | 2.08% to 2.49% |

[Grouped dispatch](../../stbl/models/qwen4_moe/metal/moe_batch.cpp) adds
widths 10, 14, 20 and 28 to reduce padding on uniform dynamic batches from
256 to 1,024 with the full tile limit on M5 Pro. Trace replay retains the previous
width selection. The release queue uses uniform weights. For 512 the extra rows fell
from 114,816 to 51,936, while dispatches rose from 15,120 to 16,032. For
1,024 the counts fell from 72,144 to 33,408, with 17,424 to 17,712 dispatches.
The [experimental shader](../../stbl/metal/compute/throughput.metal) also
uses 16 × 4 SIMD groups for F11 at 16, 24 and 32 columns on M5 Pro.
The separate shape screen found shorter GPU time in all 12 F11 cases and
longer time in all 12 BF16 cases. BF16 keeps 8 × 8 groups.

Three additional process pairs had system swap and were excluded. As a
sensitivity check, including those attempts gives 2.40% and 1.65% for the
two grouped widths. The small single-input difference changes sign on
layer 19. No single-input speedup is attributed to the grouped work.

The independent `bench-throughput` run checked with `--require-phases` covered 42
workloads and 33,768 samples with zero swap at all 30 checkpoints. Its
2,048-column grouped comparison against its own serial control reached
23.55×, 23.18× and 24.17× wall throughput. The archived B=1 comparison was
1.83×. Those ratios use different denominators from the table above.
Neither measures full-model generation. The experimental GPU router had up
to three ULP of FP32 weight difference in that control. It stays out of the
production decoder. The [checked chain](moe-chain.md) compared 8,192 layer
outputs in each direction. In the separate promotion test, every partial
BF16 cache (16, 64 and 128 experts) lost to the F11 control including setup
at both widths on all three layers. Layer 19's initial run had four swap-ins
and was repeated. The [hot cache](moe-throughput.md#hot-expert-bf16-cache)
and the MTP verifier were removed in `835aacc`. The earlier tests and
code remain available through `799121a` and `7e83851`, respectively.

### Verification after retiring the negative experiments

The cleaned queue in `835aacc` was rebuilt and tested against the aligned
control. This comparison used 12 new process pairs in the same four
orders across layers 0, 19 and 39. Five other attempts had swap-ins.
Each timed column below contains 147,456 inputs. The two speedup columns
use different controls. The first compares the same grouped width in
different builds. The last compares each group to sequential P0 requests
in the same release process, at 366.107 µs per request.

| Width | Previous grouped µs/input | Release µs/input | Gain vs previous grouped | Paired 95% interval | Throughput vs P0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 27.526 | 26.787 | +2.76% | +2.44% to +3.09% | 13.67× |
| 1,024 | 23.273 | 22.759 | +2.26% | +2.00% to +2.55% | 16.09× |

All 12 pairs improved at both widths. Including all attempts, the gains
against earlier grouping were 2.72% and 2.16%. The smallest throughput
ratios to P0 were 13.51× and 15.86×. Both widths cleared the resident
10× throughput threshold on every eligible layer and order. The single
request result was 0.31% faster in aggregate and improved in eight of
the 12 pairs. These results apply to busy queues at one resident layer.
They exclude the time to accumulate requests, attention and storage I/O.

## Grouped replay on real routes

Three version 2 route traces from the public Metal decoder supplied
1,792 measured inputs per layer after 256 warmup positions. The replay
in `d42a85f` staged a resident layer, used the recorded expert ranks
and compared schedules at widths 1, 32, 128, 512 and 1,024. The second
pass reversed that order. Each trace covered 40 layers, 400 samples and
573,440 grouped output rows verified against the width-one schedule.
The shader SHA matches the queue test. The serial schedule and the
inputs differ from the independent-request benchmark.

| Trace | Width 512 wall | Width 1,024 wall | Width 1,024 GPU | 10× gate |
| --- | ---: | ---: | ---: | --- |
| Chat | 7.32× | 8.58× | 8.48× | Below threshold |
| Code | 7.18× | 8.50× | 8.41× | Below threshold |
| Long document | 7.30× | 8.50× | 8.39× | Below threshold |

All three accepted traces had nominal thermal conditions, zero swap
and less than 1% spread between passes. The first chat run had four
swap-ins and was excluded. The 10× gate requires the same configuration
to clear both wall and GPU thresholds in both orders. No configuration
qualified. A trace replay with resident weights excludes cache loading
time and causal dependencies between tokens.

## Public greedy suite

The repository suite used identical tokenized inputs, an offline model,
one sequence and no speculation. The macOS adapter omitted unavailable Linux counters
and guarded the optional leaf statistics symbol. The outer runner
sampled system swap, memory pressure, temperature and power. All 13 workloads matched between `7e83851` and `5fb58e7`
on generated IDs, saved top logits and the 40-layer route trace.
The comparison covered 71,349 forward positions and 24,746 generated
tokens in 34 turns. Generation excludes the first token from each turn,
which comes from prefill.

Seven workloads had no system swap in the entire paired window.
Their 3,592 generation steps rose from 20.53 to 21.45 tok/s (+4.44%).
Including the 1,354 prompt positions gave +4.15%. All seven improved.
The six excluded workloads include the longest prompts. There is no
clean 13-workload timing estimate. Four separate 512-token cases
in both orders improved from 21.26 to 22.19 tok/s (+4.38%). The
[integrated run](m5pro-attention.md#end-to-end-results) repeats the
suite in the opposite order with attention and prefill enabled.

A separate offline check matched the recorded cache counters by
replaying expert IDs. Eviction policies other than LRU have
simulation data only. The default remained 5,120 slots and LRU after a
[device comparison with 6,144](phase4-device-comparison.md). The library
opens [4,096 slots](phase5-capacity.md#verify-the-m5-pro-scan-offline)
above 16,384 positions on the 48 GiB M5 Pro.

## Regression coverage

The historical compute and cache build passed the 49-target matrix of host, sanitizer,
checkpoint, Metal, cache, decoder and experimental verification tests. The
first pool preflight rejected four system swap-ins. The other 48 targets
passed on the first run. A fresh attempt passed all four pools without swap.
Both observations are in the evidence.

- The weight check covered 10,496 slots and 20,992 blocks. Both selected
  and control sweeps covered 20,480 main and 512 MTP projections each.
  The 80 sublayer comparisons on 40 layers had no failures.
- Three 96-token cache replays used no lookahead, four hints or eight hints.
  They compared 11,520 layers with no differing bytes. The prefetch modes
  here exercise cache correctness independently of the fill-only decoder.
- The GD, scalar and fill paths agreed on the decoder captures. The
  speculative sanitizer check covered 4,221,440 logit words. The host
  reference comparison used the repository's five-layer fixture.
- The 16 entry-point checks covered opt-in and disabled operation,
  direct and oracle output, route comparisons and invalid modes. All
  15 applicable Python compatibility commands passed on both builds.
  These ran with the normal test environment after an earlier inherited
  offline setting interfered with a mocked download.
- Three public CLI runs of 256 generated tokens produced identical NPZ
  bytes on the control, default and fill paths. That includes the saved
  vocabulary logits. The prefetch run reported 3,503 guesses.

The independent pressure check ran a 96-token synthetic trace at 512
slots with eight readers, with and without 8 GiB held by a second
process. Both checks compared all 3,840 layers with no differences.
Earlier reports remained unchanged. The cleaned build's regression
results are reported [separately](m5pro-attention.md#measurement-and-verification).

## Reproduction

Use the isolated export and command sequence in the accompanying evidence
archive. Check the archive inventory before and after recomputing the tables.
The scripts compare the live output files when present. The portable evidence
contains hashes, reports and ledgers. Checkpoint files, process binaries,
generated text and the large raw output arrays remain outside the archive.

For the in-tree checks on an Apple host, set `CKPT` to the local checkpoint
and `IDS` to an input token file. Run each device workload by itself.

```sh
make -C stbl/metal/compute test-host test-selection-host
make -C stbl/metal/cache test-host
make -C stbl/metal/engine test-host test-reference
make -C stbl/metal/engine test-dense CKPT=
make -C stbl/metal/engine test-api CKPT="$CKPT" IDS="$IDS"
```

The guarded throughput and grouped replay commands and the exact workload
settings are in the archive. Keep the swap guard enabled. Compare each
candidate only to its paired control at the same workload and cache size.
