# Qwen4 on M5 Pro, exact attention and prompt processing

This report covers the builds before the session API merge. See the
[post-merge comparison](m5pro-integration.md) for the later baseline,
measured up to `fcfeb78`, with additional checks and results.

On the 48 GiB M5 Pro, the integrated decoder improved generation by
**7.59%** on the seven public workloads that passed the timing checks.
Including prompt processing gave **8.41%**. All 13 workloads matched
the existing Metal implementation. Six saw system swap-ins during
the paired window, so the timing estimate excludes them. A separate
eight-pair test improved prompt processing alone by **11.57%**.
The evidence does not establish 10× single-sequence generation.

The [paired data](m5pro-attention.json) include run counts, comparisons in
both orders, setup costs, tail latency, the sensitivity to excluded attempts
and the source and shader hashes. All deltas below use wall time for the
stated workload. The [earlier compute and cache measurements](m5pro-compute-cache.md)
use the same aligned control. The gains from the two reports overlap.

## What is compared

| Revision | Role |
|---|---|
| `7e83851` | Aligned baseline after the P0–P3 work |
| `5fb58e7` | Compute and cache improvements, before changing attention |
| `21a3ef0` | Parallel QSA and in-batch selection, guarded by shape, device, compiler settings and shader hash |
| `4d59f62` | Integrated decoder, with finite-range checks for unobserved prompt rows |
| `835aacc` | Release after removing the hot expert and speculative experiments |

All runs used the same Qwen4-35B-A3B checkpoint at
`c93e56b88723044caa5fb44d752795e41f7a0cc8`, the 48 GiB M5 Pro,
the original BF16 numerical contract and the existing lossless expert
store. The control and treatment use 5,120 expert slots and eight readers.
Prefetch during fill is disabled except in explicit parity cases. MTP
remains off. The [numerical contract](numerical-contract.md) and the
earlier [reference comparison](phase4-decode-loop.md) still apply.
Equality is to the existing Metal computation on this device. CPU and
CUDA agreement are separate questions.

## End-to-end results

The repository's greedy suite ran all 13 workloads with identical
inputs on `7e83851` and `4d59f62`. We used the opposite execution
order for each case from the compute and cache sweep. The macOS adapter
skips Linux-only counters and checks whether the library exposes optional
leaf statistics. The outer process sampled the system during both runs
and between them. Each workload had one attempt in the full sweep.

The generated IDs, saved top-logit data and 40-layer expert route files
matched byte for byte. The suite covered 71,349 positions and generated
24,746 tokens in 34 turns. Generation time excludes the first prediction
per turn, which comes from prefill. The seven eligible cases covered
3,314 generation steps and 1,348 prompt positions. Generation rose from
21.16 to 22.77 tok/s. All seven tasks improved. The gain was 7.26%
in AB order and 7.70% in BA order. Omitting any one case gave +7.03%
to +8.03%. These are descriptive figures from one pair per task.

| Eligible workload | Generation gain |
| --- | ---: |
| C hash table | +8.77% |
| English story | +7.78% |
| Chinese essay | +7.11% |
| Chat | +4.87% |
| BFCL simple | +6.53% |
| BFCL multiple | +8.40% |
| BFCL parallel | +9.02% |

Six whole pairs were excluded from timing. Python LRU had 16 swap-ins,
the airline task 107, the two LongBench v2 cases 186 and 160, and the
English and Chinese long writing cases 31 and 15. None had swap-outs.
These exclusions affect most of the positions and all of the longest
prompts. The seven-case estimate should not be extrapolated to the
full suite. The accompanying JSON retains every exclusion and the
uncensored aggregate for sensitivity only.

Six workloads qualified in both sweeps. Using just those common cases,
generation improved 4.62% in the earlier compute and cache comparison
and 7.72% in the integrated comparison, each relative to its own
control. The following process pairs measure the changes directly.

### Paired decoder checks

These comparisons use the same integrated decoder (`4d59f62`). The
first three rows measure the total change against `7e83851`. The
last two start from `5fb58e7` to isolate the later changes. The
two 512–768 step plans use different prompts. Each cell runs its
own control. The first rate includes generation only. The next
column after the interval adds the time spent on prompt positions.

| Control | Generation plan | Eligible / attempted | First pass, tok/s | Gain | Paired 95% interval | With prompt | Repeat gain |
|---|---|---:|---:|---:|---:|---:|---:|
| `7e83851` | 96–128 steps | 12/15 | 20.12 → 21.13 | +5.03% | +4.69% to +5.40% | +4.41% | +4.96% |
| `7e83851` | 512–768 steps | 8/21 | 21.59 → 23.22 | +7.56% | +7.08% to +7.96% | +6.87% | +7.91% |
| `7e83851` | 256 steps after 2,053 tokens | 2/5 | 16.36 → 19.94 | +21.91% | Two pairs | +13.82% | +22.07% |
| `5fb58e7` | 512–768 steps | 8/10 | 22.71 → 23.28 | +2.52% | +2.05% to +2.86% | +2.18% | +2.79% |
| `5fb58e7` | 256 steps after 2,053 tokens | 2/2 | 16.93 → 19.89 | +17.44% | Two pairs | +9.64% | +17.82% |

Each of the 32 eligible pairs was faster on both passes, with unchanged
expert bytes. The other 21 attempts had swap-ins. Including those
attempts as a sensitivity check gives first-pass gains of 4.90%,
7.68%, 21.98%, 2.59% and 17.44% in table order. With one model
load and the prompt included, the first three gains are 2.53%,
5.55% and 12.76%.

Four separate 512-token pairs used C code and English fiction in both
execution orders. They matched across 2,270 positions, including 2,044
generation steps. Three additional attempts had swap-ins. The four
eligible pairs all improved, from 21.25 to 22.47 tok/s (+5.78%).
Including the prompt gave +5.26%. Leaving out any one pair gave a
generation gain of +5.65% to +5.93%. Taking only first attempts, even
when disqualified by swap, gave +6.18% as a sensitivity check.

## Attention

The previous QSA kernel processed the key blocks of one head in sequence.
In the new path each head and block can compute logits and value products
in parallel. The final kernel folds partial results in the original block
order. The calculation preserves the running maximum, the original
rounding and the normalization of the closing block, even when the block
has no selected group. One scratch allocation serves all the layers.
It costs 16 bytes plus 16,960 bytes per block of 128 positions, capped
at 4,341,776 bytes. Positions are zero-based. Only 256 through 32,767
take this path. Other positions, shapes or unqualified devices keep
the previous code.

When the number of complete four-key groups exceeds 512, the former
implementation needed a host decision between the two halves of each
QSA layer. The new selector finds the cutoff by comparing integer keys
for the original scores. Signed zeros tie. Earlier group indices win
equal scores. It retains the partial group and block order. At position
2,051 and later, within the measured range, the ten QSA layers can finish
in the same submissions as their score producers. Total submissions per
step fall from 51 to 41. The decoder still waits for completion before
releasing leased expert slots.

### Isolated measurements and qualification

The kernel comparison covered 135 cases and 253,002,240 matching bytes.
A separate selector probe matched 1,140 lists. The 67 production-path
device cases cover the implementation through position 32,767, including
cutoff ties, signed zeros and boundary counts.

| Blocks | Median GPU µs before → after | Median host wall µs before → after | Paired GPU ratio |
|---:|---:|---:|---:|
| 16 | 644.20 → 125.22 | 689.94 → 173.55 | 5.14× |
| 128 | 2,740.93 → 328.41 | 2,820.25 → 402.82 | 8.34× |
| 256 | 5,070.01 → 724.60 | 5,152.29 → 806.08 | 7.00× |

These are component ratios from 12 pairs at each size. For selection
alone at up to 8,192 positions, median CPU time was 26.60 µs while a
separate GPU submission and wait cost 174.13 µs. The design places
selection in an existing submission.

The first decoder screen used 512 generation steps and had four eligible
pairs from seven attempts. Its first-pass gain of 0.79% had a paired
interval of −0.75% to +1.95%. A separate 768-step check, using English
story, Python LRU, Chinese essay and a long-document prefix in both
orders, had eight eligible pairs from ten attempts. Against `5fb58e7`,
all eight pairs improved in both passes. The first pass rose from
22.87 to 23.52 tok/s (+2.83%, interval +2.28% to +3.29%). Repeat
throughput improved by 2.85%. Expert traffic was identical.

With 2,053 prompt positions and 256 generation steps, the experimental
implementation reached 19.77 versus 16.85 tok/s on the first pass
(+17.30%, +9.53% including the prompt) and gained 17.73% on repeat.
Two pairs out of five qualified. A second comparison kept block
parallelism in both arms and changed only the selection path. It gained
3.00% on the first pass and 2.67% on repeat. Two pairs qualified out of
three. These small samples motivated the additional continuation tests.

### Replaying the same continuation

A separate harness saved the decoder state after 2,052 prompt positions.
Before each pass it loaded that state into a matching decoder and replayed
656,640 real expert requests through acquire, wait, ready and release in
the original order. It then ran the last prompt position and generated
256 steps. The timer covers generation. The restore, cache reconstruction
and last prompt position are excluded. All 257 output records match the
suffix of a complete 2,309-position decode. The first and second passes
also match the original expert misses and bytes before and after the
restore point. The extra access to decoder state is confined to an
overlaid test header.

The intervention and the selector-only comparison each used four
process pairs in AB, BA, BA, AB order. Two extra pairs in the first
comparison had swap-ins. All four eligible pairs improved in each pass
of both comparisons. These repeats measure the same input.

| Experimental contrast | First pass, tok/s | Pooled gain | Median pair | Gain after omitting any one pair | Repeat gain |
|---|---:|---:|---:|---:|---:|
| Parallel blocks and GPU selection vs `5fb58e7` | 16.41 → 19.29 | +17.54% | +17.32% | +17.23% to +17.71% | +17.37% |
| Same parallel blocks, GPU vs host selection | 18.67 → 19.43 | +4.06% | +2.62% | +2.34% to +4.83% | +1.39% |

In the first comparison mean GPU time fell from 36.01 to 28.99 ms.
In the selector-only comparison the first control had elevated GPU
time. The smaller median and the range above show its effect on the
pooled estimate. Mean submission time outside GPU execution fell from
9.13 to 7.97 ms. Time in route and QSA selection fell from 0.41 to
0.17 ms. Both paths fetched exactly the same expert bytes.

The integrated code was then checked on the same saved prefix. All
eight process pairs qualified and all eight improved on both passes.
Each arm requested the same expert bytes.

| Control | First pass, tok/s | Gain | Paired 95% interval | First pass p95, ms | Repeat gain |
|---|---:|---:|---:|---:|---:|
| `5fb58e7` | 16.55 → 19.38 | +17.15% | +16.44% to +17.91% | 79.20 → 70.51 | +17.22% |
| `7e83851` | 15.99 → 19.48 | +21.81% | +20.98% to +22.36% | 83.31 → 70.11 | +21.68% |

The 21.81% total gain here and the 21.91% in uninterrupted generation
measure the same suffix. Only the uninterrupted run includes the cost
of processing the full prompt in its separate prompt-inclusive ratio.

### Long public prompt

The longest public prompt has 22,900 tokens. Two reference decodes
started from the original prompt and ran the full vocabulary projection
at every position, including 256 subsequent generation steps. Their
23,156 records matched byte for byte across 11,972,392,992 bytes per
arm. This includes 5,750,097,920 BF16 logits. Route IDs and generated
tokens also agree with the public suite. The full reference runs had
43 and 12 swap-ins respectively. They supply the correctness reference
only. Two earlier starts exceeded the 1 GiB compression limit. For both
arms we then used an uncached evidence stream with a fixed 1 MiB buffer,
outside the timer, keeping the same limits.

We saved 562,208,152 bytes of identical sequence state and history after
position 22,898. For each pass, the test loaded this state and replayed
the actual 655,360 expert requests from the most recent 2,048 positions
into the 5,120-slot cache. A separate replay from position zero verified
that the reconstructed LRU order matched the original before and after
the continuation. The device reported the same misses and stalled layers
at every step. Processing the last prompt position and 256 more steps
reproduced all 257 records of the uninterrupted run.

The timer covers only those 256 generation steps. The restore, expert
reloads and final prompt position are excluded. Four of eight pairs passed
the system-wide timing checks. The other four had swap-ins. Both orders
improved on both passes. The same prompt and continuation repeat in each
pair. These intervals describe run-to-run variability for that input.

| Pass | Control → release tok/s | Gain | Paired 95% interval | Control → release p95 ms | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 13.178 → 20.188 | +53.19% | +52.80% to +53.43% | 86.33 → 57.67 | 4/4 |
| Repeat | 13.212 → 20.219 | +53.03% | +51.62% to +54.63% | 86.02 → 57.57 | 4/4 |

Omitting any one pair gave +53.09% to +53.38% on the first pass.
Including all attempts gave +53.28% as a sensitivity check. Over the
1,024 timed generation steps of the eligible first passes, total wall
time fell from 77.70 to 50.72 s. Expert reads were 60,735,946,752 bytes
on each arm. Mean GPU time per step fell from 50.67 to 29.93 ms.
Submissions fell from 51 to 41, time outside GPU execution within
submission fell from 9.43 to 7.60 ms, and host selection fell from
2.54 to 0.17 ms. The 53.19% result describes a continuation after
a long prompt. Timing the entire request would also include the prompt.

## Prompt bandwidth

The Metal C API uses the final prediction from `stbl_prefill`. Earlier
rows still run the original model, including the final mixer and all
cache updates, route choices and requested dumps. On the measured M5 Pro
profile, prompts of 64 tokens or more can omit the unused vocabulary
projections and their greedy scans. The final prediction always runs.
`stbl_step` and `stbl_step_n` retain every requested row.

The old decoder detects nonfinite logits even when the caller never
reads them. To preserve that behavior, each long call scans the staged
head weights once. It also checks each final activation vector before
advancing the position. Both operands must have magnitude below
2^32. Even a sum of 2,048 absolute products is then below 2^75
before rounding, leaving ample FP32 and BF16 headroom. A value at
the limit, an infinity or a NaN triggers the original projection and
finite-logit scan. An activation outside the range requires an extra
submission. The normal path retains the same completion and lease checks.

The first candidate retained the result of its scan across calls.
Injecting a NaN into the staged weights between two 64-token calls
made that candidate report the error at position 127 instead of 64.
We rejected it. The accepted implementation checks again in every
call. The baseline, corrected trial and release matched in all eight
fault and boundary cases. They reported the same offending logit,
preserved the failed state and produced the same outputs for valid
inputs. No checkpoint files were modified. A second test exercised
all 65,536 BF16 bit patterns and 22,384 arrays with outliers at
different offsets.

| Prompt comparison | Qualified / complete pairs | A → B prompt tok/s | Pooled gain | Paired 95% interval | Including setup |
|---|---:|---:|---:|---:|---:|
| Initial sweep, 64–512 tokens | 8 / 8 | 17.59 → 18.53 | +5.34% | +1.77% to +6.11% | +3.22% |
| Independent 64-token check | 8 / 9 | 12.54 → 13.07 | +4.25% | +3.89% to +4.76% | +1.57% |
| Independent 128-token check | 8 / 10 | 14.75 → 15.54 | +5.30% | +4.95% to +5.64% | +2.58% |
| `21a3ef0` → `4d59f62`, 64–512 tokens | 8 / 10 | 17.90 → 18.97 | +5.99% | +4.48% to +6.20% | +3.57% |

Two individual timings in the initial sweep were slower, at 64 and
128 tokens. Each length then ran on four different inputs in both
orders. All 16 eligible follow-ups improved. The integrated comparison
used different input and length combinations from the initial sweep.
All eight qualified pairs improved. The gain was 5.62% with 16 steps
of subsequent generation and 6.28% including the two swap-affected
attempts for prompt timing alone. The timed comparisons recorded routes
and checked all returned logits. Boundary cases separately recorded
every layer's FP32 stream dump, including the null-logits, all-rows
and fill-prefetch modes.

Directly comparing `7e83851` and `4d59f62` at the same lengths, all
eight process pairs passed the timing gate and improved. Prompt
throughput rose from 16.84 to 18.79 tok/s (+11.57%, interval +8.41%
to +12.37%). Including setup, the gain was 6.98%. Including the
next 16 generation steps and excluding setup, it was 11.23%.

On the 1,920 prompt positions of the integrated comparison, accumulated
compute and encoding time fell from 77.26 to 71.06 s. Expert read wait
was 28.61 versus 28.68 s. The BF16 vocabulary matrix occupies
1,017,118,720 bytes. Avoiding 1,912 projections while scanning the
matrix eight times implies about 1.94 TB less logical weight access
for these eight calls. That is an estimate from tensor dimensions.
Physical DRAM traffic was not measured.

## Measurement and verification

The paired decoder harness records the time inside each step. Capturing
the evidence, comparing it and draining the cache are outside the timer.
Each process runs the prompt and generation twice, with an empty expert
cache at first and the same cache after restarting the sequence. The
operating system file cache is uncontrolled. Generation rates exclude
prompt processing. Both arms process the full prompt in the decoder
harness, which requests a prediction at every position. The C API plans
and the repository suite exercise the actual `stbl_prefill` contract.

Two initial 2,053-position prompt runs exceeded the 1 GiB compression guard before
completing a pair. Both arms then used the same streamed capture, keeping
one evidence row in memory. The guard remained in force. For each
eligible run using that prompt the first 1,069,739,208 bytes also match the earlier
in-memory comparison over 2,069 positions.

Each decoder record contains the input and greedy token, 248,320 BF16
logits, 8,192 BF16 residual values and the ranked expert IDs, weights,
scores and score sum for each of 40 layers. The first pass is compared
across builds and the second against the first within each process.
Both builds must also match expert bytes and the per-step miss and
stall counts. Qualification checks AC power, nominal thermal state,
memory pressure and system-wide swap counters across each pair. The
first eligible attempt fills each planned cell. Rejected pairs remain
in the sensitivity check. Throughput pools steps and elapsed times.
The intervals use 10,000 fixed-seed resamples of the geometric mean of
paired ratios. The sample unit is a process pair. A two-pair comparison
is descriptive.

The cleanup in `835aacc` removed the P2 mixed-weight request path and
the P3 draft experiment. A fresh export matched all 876 Git blobs.
The release and integrated libraries have the same SHA-256
(`3491c4ed4cdc8427655c41c8099f331127a523d00eed5caad224ec0ecb767f75`).
The four shaders also match byte for byte. The request executable did
change and received a [separate measurement](m5pro-compute-cache.md#verification-after-retiring-the-negative-experiments).

The cleaned build passed the 47 remaining core targets on its first
run, including the four selection pools with no swap. The earlier
49-target run also included two verifier targets since retired.
The full checkpoint sweep covered 10,496 slots, 20,992 host comparisons,
62,976 output comparisons and 80 sublayers. It reported zero FP32 or
BF16 differences, sublayer failures or nonfinite results. The three
cache replays checked 11,520 layers with no differing bytes.

All 16 entry checks and all 15 applicable Python commands passed.
Seven public CLI executions compared outputs on a 43-token prompt
with 256 generated tokens and a 677-token prompt with 128 generated
tokens. The NPZ files and full route traces matched across control,
release and fill-prefetch modes. The longer prompt also matched when
processed in chunks. The release reported 3,500 and 3,345 prefetch
reads with the switch on and zero with it off. The integrated build
also passed three archive checks and the synthetic host reference
comparison.

## Reproducing the checks

The accompanying offline evidence contains the paired ledgers, scripts,
source comparisons, shader text, checksums and a step-by-step audit in
`attention/NOTES.md`. A fresh device run requires the pinned checkpoint
and lossless sidecars. Set `CKPT` to their checkpoint directory and
`IDS` to a valid token file. Run the tests serially on the same host.

```sh
make -C stbl/metal/engine test-dense CKPT=
make -C stbl/metal/engine test-dense CKPT="$CKPT" POSITIONS=3
make -C stbl/metal/engine test-api CKPT="$CKPT" IDS="$IDS"
make -C stbl/metal/compute test-requests CKPT="$CKPT"
```

These commands check correctness. Timing requires independent processes,
the same inputs in both orders and the swap checks described above.
Results from other devices or checkpoints require separate measurements.
