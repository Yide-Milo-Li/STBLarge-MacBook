# Greedy two-position verification on Metal

**Retired after all six pairs qualified.** The P3 verifier, benchmark,
correctness checks and sanitizer target are archived in revision `7e83851`.
The current engine does not use this verifier. Its optional MTP drafting
(`STBL_DSPARK=1`) is a separate, later implementation, described in the
[Phase 5 host checks](phase5-host.md#mtp-through-the-metal-api).
All paths and reproduction commands below refer to the archived revision.

This experiment measured a single Qwen4-35B-A3B sequence. The serial reference and the verifier run all 40 layers, eight dynamically selected experts per layer, the full vocabulary projection and greedy selection. Both read losslessly packed F11 experts through the same GD policy and use BF16 resident weights. The [independent request benchmark](moe-throughput.md) measures a different workload.

## How a round works

1. The main model has just processed position p and chosen the next token. The MTP layer (`mtp.cpp`) combines the four final streams before the main mixer at p with the embedding of that chosen token. It uses the checkpoint's BF16 feedback projections, one QSA layer, its own MoE and final mixer, and the shared vocabulary head. The feedback uses the flattened hidden RMS of the BF16 recipe. The draft is a proposal only. The experiment does not qualify its rounding against CUDA.
2. The verifier (`speculative.cpp`) runs the pending token and proposal in causal order inside each layer. Both route sets are acquired before waiting. A common expert needs just one load. Its two consumers keep separate leases until the command buffer completes. On a failed wait both leases are quarantined. Each position uses separate scratch. Both positions together take 41 submissions, the same count as one serial step within this context window.
3. The head kernel (`speculative.metal`) reads each BF16 weight once for two accumulators. Each output keeps the target's 32 FMA chains and reduction order. A match emits the first prediction and a bonus prediction. A mismatch emits only the first and restores the GDN recurrence, convolution histories and PLE ring from the first position. QSA writes the next key, value and index rows before they are consumed again. The next token always comes from the main model.
4. The draft cache consumes committed target streams and their true successors only. During the prompt and after an acceptance, known transitions stop after the QSA cache writes. The final single position and positions requiring sparse QSA use serial decode. EOS ends the continuation. One worker owns a decoder, its verifier and its drafter. Keep the target alive as long as its drafter borrows the vocabulary head.

## Reproduction

The Phase 2 source snapshot at `367c868` predates the device decoder. The build target (`speculative.mk`) reads eleven decoder prerequisites from local Git object `5fd75a05c4690fee6a98439e8b0acc18a08f31f5` into an isolated build directory and grants the two experimental classes access to the staged decoder. The experiment used a separate build target. The working branch advanced to `f0ca8ab` during the measurements. Its newer decoder is outside this comparison. The experiment still pins the original decoder on that revision. Use a repository containing that object, the local compute changes including the benchmark lock, and the pinned checkpoint with its .f11 and .f11res stores.

```sh
export CKPT="$HOME/models/Qwen4-35B-A3B"
cd stbl/metal/engine
make -f speculative.mk test-speculative test-speculative-sanitize
make -f speculative.mk bench-speculative-sweep SWEEP=../../build/metal/decode/speculative/sweep-1
```

The driver (`bench_speculative.cpp`) runs three chat prompts with thinking off. Story is the 43-token lighthouse prompt in the host reference. Code is `code-py-1` in `scripts/prompts_train.json`. Science asks “How does a rainbow form? Explain it for a curious ten-year-old.” Only prompt IDs are supplied. The first generated token comes from the final prompt step. Each decode measurement then times up to 96 additional greedy tokens. There is no sampling, tokenization, network or UI work in the measured interval.

Each path opens a fresh model and an empty 2,048-slot expert cache with eight readers. The serial path allocates no draft weights. The MTP path adds 1,536 MiB of routed BF16 weights, dense draft weights, work vectors and rollback storage. The benchmark times model setup, prompt ingestion and decode separately. Decode includes the draft, target, waits for expert and embedding reads, rollback, catch-up and CPU argmax. Recording and comparing the full BF16 logit vectors happens outside timing. The total with setup includes one model open per request, excluding teardown.

The checker (`check_speculative.py`) reconstructs emitted tokens from each round, checks acceptance, termination, route counts and expert read bytes, and requires complete logit comparison coverage. It checks the checkpoint, four shader hashes, AC power, nominal thermal state, normal pressure, Metal budget and zero additional swap at eight boundaries from before the first model opens through both teardowns. A run rejected by the guard contributes no timings. The sweep requires a new directory. To repeat a rejected window separately, use `make -f speculative.mk bench-speculative CASE=story ORDER=ab REPORT=story-retry.json` with the appropriate prompt and order. Preserve rejected attempts. With multiple reports the checker requires one complete forward and reverse sweep. A is serial and B is MTP. Pool equal work by dividing total serial time by total MTP time.

## M5 Pro findings on 2026-12-20

**No-Go.** The verifier reduced throughput in all three prompt groups. Single-stream generation went from 14.592 to 13.700 tokens/s, a 6.11% throughput regression. The pooled ratios are 0.9634× including prompt ingestion and 0.9611× including prompt ingestion and model setup. Every comparison uses the same number of outputs and the sum of unrounded wall times.

| Prompt | Draft hits | Serial tok/s | MTP tok/s | Decode | With prompt | With setup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Story | 70 / 120 | 16.477 | 14.211 | 0.8625× | 0.9365× | 0.9572× |
| Code | 90 / 100 | 13.232 | 12.969 | 0.9801× | 0.9523× | 0.9339× |
| Science | 82 / 110 | 14.424 | 13.985 | 0.9696× | 1.0033× | 0.9949× |
| Overall | 242 / 330 | 14.592 | 13.700 | 0.9389× | 0.9634× | 0.9611× |

The accepted set contains the first qualifying report per prompt and order. The reverse code measurement used the same frozen build as the earlier five pairs. Every pair ran with a fresh model on each side, unchanged swap counters, normal pressure, allocations within budget, AC power and nominal thermal state. The six independent windows come from multiple attempts. Each prompt has only one accepted run in each order. Variability across runs and the small set of fixed prompts limit generalization.

The accepted reports were `ab-code-s6`, `ba-science-s6`, `ba-story-s6`, `ab-story-r7`, `ab-science-r8`, `ba-code-r21`. The ledger also records 42 rejected attempts including two early pilots and 3 interruptions. No rejected or interrupted attempt contributed to the ratios. All six accepted pairs reproduced every committed greedy token and 204,615,680 BF16 logit words across 824 prompt and decode positions. This establishes parity between the two tested Metal paths only.

### Why a shorter loop took longer

The verifier accepted 242 of 330 proposals. Four serial tails brought the total to 334 rounds for 576 outputs. Target submissions fell from 41 to 23.77 per output, excluding draft submissions. The target still processed 664 positions, 15.3% more than serial. Demand misses increased from 29,606 to 31,652, adding 8.34 GiB of logical expert reads. Sampled Metal allocation grew by about 1.68 GiB.

Wall time rose from 68.53 to 72.99 ms per output. Target GPU time changed from 31.88 to 34.10 ms and measured demand waits from 25.36 to 23.59 ms. Draft work including catch-up averaged 4.12 ms per output. These counters omit other CPU and scheduling costs.

### Separate round-level diagnosis

Two instrumented runs sampled system counters immediately before and after each round. The acceptance checker rejects this report kind. The diagnostic matches each MTP round to the corresponding one or two consecutive serial positions. It requires constant swap counters, normal pressure and allocations within budget during both intervals, as well as matching proposals, outputs, power and thermal conditions. Sampling occurs outside the timers but may perturb execution. Excluding affected intervals can bias the result.

- Before the other workloads were cleared, 305 of 334 paired rounds qualified, covering 526 outputs. The throughput ratio was 0.9520×. Requiring the same positions in both execution orders left 482 outputs and 0.9506×.
- After cleanup, all 334 paired rounds and 576 outputs qualified individually. The overall diagnostic ratio was 0.9374× (14.78 to 13.85 tokens/s). Three of those six instrumented windows saw swap outside the timed rounds. The instrumentation never replaces the main acceptance test.
- A match saved 9.07 ms per two outputs on average after cleanup. Each of the 88 rejected proposals lost to serial, costing an average of 54.78 ms for one output. Holding these conditional costs fixed, the break-even hit rate is about 85.8% from 54.78 / (54.78 + 9.07), excluding tails. The observed rate was 73.3%. These conditional costs vary with the prompt.

Reducing the cost of a rejected pair or skipping low-confidence proposals merits testing on held-out prompts. One proposal can commit at most two outputs per round. A 10× speedup would also require a substantial reduction in the cost per round.

### Correctness and scope

The full checkpoint gate covered 10,496 slots, 80 sublayers, 20,992 host comparisons and 62,976 output comparisons with zero FP32, BF16 or nonfinite discrepancies. The ordinary and ASan/UBSan device tests checked 48 forced positions including rejection, restart and resumption. They also checked 4,221,440 BF16 words on a short causal MTP continuation. The sweep used a 256-position context. No long-context, sampling, streaming UI or multi-user claim follows from this experiment.

After the branch update, both device tests were rebuilt and passed again with the pinned decoder.

The Phase 2 suite also passed the host, sanitizer, Metal, chain replay, selection, ready-slot, smoke, fault, negative, stage and request checks. The decoder host, staging, reference, row-reader, guard, synthetic dense and device GD tests passed. A concurrent change to `throughput.metal` was checked separately with `test-throughput-metal`, `test-chain` and `test-requests` at L0, L19 and L39. P3 does not load that shader.

The selection pools, resident checks and resident throughput controls ran in a separate build that waits for the same exclusive benchmark lock before starting. Only the nonblocking flag was removed in that temporary build. The source checkout, the VM guard, the power checks and the acceptance checker are unchanged. All four pools qualified with 384 slots each. The resident checks passed for 120 matrices, 48 route groups and 2,976 column slices. Verify mode can exit successfully with a swap during verification. An extra rerun confirmed zero deltas at all four checkpoints. The accepted resident throughput report covered 42 workloads and 33,768 samples, with zero swap across all 30 checkpoints. Its grouped multi-request wall time met the 10× threshold against its own baseline on all three layers. That comparison cannot be used to estimate single-sequence decode speed.
