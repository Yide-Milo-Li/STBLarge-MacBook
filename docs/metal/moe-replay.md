# Streaming MoE replay

The [replay](../../stbl/models/qwen4_moe/metal/moe_replay.h) runs the MoE sublayer of every main layer for one position after another. The routed experts come from the [expert cache](expert-cache.md), which streams them from the F11 store, and the routes come from a [route trace](route-trace.md). It is the first place where the cache, the reader threads and the Metal kernels run together.

It covers the MoE sublayers only. Attention, norms, the residual stream and sampling are Phase 4, so a token time measured here is the MoE and I/O share of a token, not a decode speed.

## One token

By default a token takes `layers + 1` submissions. Each is committed and waited for, so the host waits once per layer; the Phase 2 path waits twice.

| Batch | Holds |
|---|---|
| 0 | router(0), shared(0) |
| L, for 0 < L < layers | routed(L − 1), combine(L − 1), router(L), shared(L) |
| layers | routed(layers − 1), combine(layers − 1) |

For Qwen4 the default is 41 batches and 960 dispatches. Between the completion of batch L and the commit of batch L + 1 the host:

1. releases the slots of layer L − 1, which batch L was the last to read;
2. runs `select_routes` on layer L's logits and discards the result. The trace supplies the routes. It holds no routing weights, so each rank takes a fixed weight (`MoeReplayConfig::rank_weights`);
3. acquires the trace's routes of layer L from the cache, which starts a read for every miss;
4. hints the prefetch mode's guess for layer L + 1;
5. waits until the layer's slots are ready, runs the loader's check on them (`ExpertStream::ready_slots`) and encodes batch L + 1.

By default only one route set is pinned at a time, so the stream opens with `pinned_routes = 1`.

Each layer reads one dense BF16 vector that is written when the replay opens. Its output goes to its own slice and is not fed forward: with no attention and no norm between layers a chain would overflow or vanish. Every layer also has its own scratch slice, so the intermediates of all layers can be read back after a token.

If `commit` refuses a batch with field `f11_binding`, a binding it was encoded against was replaced. The slots are still pinned, so the loader's check runs again and the batch is encoded once more. A second refusal fails the token. If `wait` fails, the batch's completion is uncertain and the slots it read are quarantined instead of released. Every failure names the token's position, the layer and the stage (`select`, `acquire`, `prefetch`, `load`, `slots`, `encode`, `commit`, `wait`), and the replay takes no more tokens.

## Prefetch modes

The modes are the [simulator's](cache-sim.md), and the hint for layer L + 1 comes from the simulator's own function (`prefetch_guess` in [cache_sim.h](../../stbl/metal/cache/cache_sim.h)):

| Mode | Guess for layer L + 1 |
|---|---|
| `none` | nothing |
| `oracle` | the token's true routes |
| `previous` | the previous record's routes of that layer |
| `lookahead:N` | the top N of the trace's look-ahead scores plus the router bias |

No hint crosses into the next token, so layer 0 is never prefetched.

The cache follows the simulator step for step while every hinted read lands before its layer is looked up. When a wasted guess is still being read at that point, the cache drops it and the simulator keeps it cached, so the counts drift apart from then on. The report marks this: `simulator_comparable` is true when no read was cancelled and no guess was skipped, and only then must the cache's counts equal the simulator's.

`LeasedSlot::ready` says whether a slot was ready when `acquire` returned. From it the replay counts the prefetch hits whose read had not landed yet (`late_prefetch_hits`) and the layers that had to wait for at least one slot (`stalled_layers`). A late prefetch hit avoided a demand read but still held the layer up.

## Running it

On Apple silicon, with the pinned checkpoint and its stores:

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/cache synth-trace                  # stbl/build/metal/cache/synthetic.rtrc
TRACE="$PWD/stbl/build/metal/cache/synthetic.rtrc"
caffeinate -i make -C stbl/metal/cache replay CKPT="$CKPT" TRACE="$TRACE" MODE=correct
caffeinate -i make -C stbl/metal/cache replay CKPT="$CKPT" TRACE="$TRACE" MODE=time RUN=1
```

`TRACE` is a trace file with an absolute path. `synth-trace` writes a synthetic one of the Qwen4 shape (`SYNTH_TOKENS`, `SYNTH_ZIPF`, `SYNTH_REUSE`, `SEED`). `SYNTH_LOOKAHEAD=0.6` adds look-ahead scores that rank about that share of the next layer's route on top, which `PREFETCH=lookahead:N` needs ([route-trace.md](route-trace.md)). A synthetic trace exercises the mechanics; its hit rates and token times say nothing about the model's real routes.

| Variable | Default | Meaning |
|---|---|---|
| `MODE` | `correct` | `correct` or `time` |
| `PAIR` | `selected` | `selected`: the device policy's pair, refused if the policy fell back. `scalar`: the rollback pair on purpose. `gd`: the qualified kernels by name, for a device the policy does not qualify. `batched` uses [experimental rank batching](#grouped-submissions-and-batched-ranks) |
| `CAPACITY` | 6,857 | cache slots; the default is the Phase 0 budget (29,996,138,496 bytes) in slots, at most one per key |
| `PREFETCH` | `none` | `none`, `oracle`, `previous` or `lookahead:N` |
| `READERS` | 8 | reader threads |
| `BLOCK_CHECK` | `records` | `records` or `full_scan`, as [expert-cache.md](expert-cache.md) describes them |
| `TOKENS` | all | decode records replayed, from the first |
| `CHECK_EVERY` | 50 | `correct`: the interval of checked tokens |
| `WARMUP` | 200 | `time`: tokens replayed before the timed ones |
| `RUN` | | labels a timing run; the report is `phase3-replay-time-run$(RUN).json` |

The report goes to `stbl/build/metal/cache/phase3-replay-$(MODE).json`, and [check_replay_report.py](../../tests/metal/cache/check_replay_report.py) then checks it on its own (`make -C stbl/metal/cache check-replay` repeats that).

The replay starts cold at the trace's first decode record, as the simulator does. Prefill records are skipped.

### `MODE=correct`

On every `CHECK_EVERY`-th token and on the last one, each layer is computed again the Phase 2 way: a router batch that is waited for, then one batch for the whole sublayer, on slots read straight from the store into a buffer of their own, bound by the full scan, with a private exception list that has no guard. Both paths read the same staged residents and the same input. Every stage is compared bit for bit: the logits, the shared expert's gate/up, mid, down and gate, each rank's gate/up, mid and down, the routed sum, the output, and any scratch byte outside those regions. The scratch and the outputs are poisoned before a checked token, so a dispatch that did not run shows.

The run fails on any differing byte, on a nonfinite output word, on a failed load, and when the cache's counts are not the simulator's. In this mode the replay waits for every read after each hint (`settle_prefetch`), so the counts are comparable whatever the timing. `REPLAY_ARGS=--no-settle` leaves the reads to race the layers as a timing run does; the comparison with the Phase 2 path still applies, and the comparison with the simulator applies if nothing was cancelled.

### `MODE=time`

The first `WARMUP` tokens run untimed. For each token after them the report holds:

| Sample | Meaning |
|---|---|
| `wall_us` | the whole token |
| `gpu_us` | GPU time of the token's command buffers |
| `batch_us` | commit through completion, summed over the batches |
| `read_wait_us` | time inside `ExpertCache::wait` |
| `host_us` | `wall_us − batch_us − read_wait_us` |
| `select_us`, `lookup_us`, `encode_us` | parts of the host time: `select_routes`; release, acquire and the hint; the loader's check and the encoding |
| `read_bytes` | bytes the reader threads read while the token ran |
| `hits`, `prefetch_hits`, `demand_misses`, `late_prefetch_hits`, `stalled_layers` | the lookups' outcomes |

The summary gives p50, p95, mean, minimum and maximum of each time, with quantiles interpolated at `q × (n − 1)`. The samples are in the report, so the checker recomputes the summary from them. The totals add the prefetch reads, the wasted ones, the cancelled reads and the evictions over the timed tokens. The report also records the power source and the thermal state at both ends of the run.

Nothing is compared in this mode. A run with `PAIR=selected` on a device or a kernel file the policy does not qualify is refused before anything is timed.

To choose the reader count, repeat a timing run with `READERS=4`, `8` and `12` and compare `wall_us`.

### Offline replay of known routes

Use `REPLAY_ARGS="--trace-window 6"` with `PREFETCH=none` only when the trace can supply future routes. A live router learns a layer's routes after that layer's logits arrive. Leave the window at its default of one when measuring that path. The Phase 3 archive checker requires one.

With a window of six and the default submission schedule, the token timer starts before the first six layers acquire their slots. The replay still computes every router, selects on the host, waits for all 41 batches and runs all 960 dispatches. After batch 1 finishes reading layer 0, the replay releases that lease and acquires layer 6, then repeats through the last layer. Each load checks both CRCs and both bindings. No work crosses the token boundary.

The window must fit the layer count and the cache must hold at least `top_k × trace_window` slots. At six, as many as 48 slots can be pinned. On failure the replay drops all outstanding leases, quarantining only those slots a batch with uncertain completion could still read. Acquisition stays in layer and rank order. These are demand loads issued early, so the LRU simulator must still match and the miss count stays meaningful. `stalled_layers` counts unready slots at lookup by layer, even if the read finishes before the host needs it. Use `read_wait_us` for the time spent waiting.

### Comparing load paths

[compare_replay.py](../../tests/metal/cache/compare_replay.py) runs the original demand path, the updated demand path and the six-layer offline window in both orders. Each has a separate correctness run against Phase 2. The checker compares the trace, checkpoint, kernel, per-token lookup counts and bytes, all correctness comparisons and the final output hash. It rejects wall p50 spread above 5% for any pair. The script needs two binaries and a fresh output directory. From the repository root on the M5 Pro, with both derived stores beside the checkpoint, run

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
rev=$(git rev-parse 6a628d4)
work=$(mktemp -d)
git archive "$rev" stbl tests/metal | tar -x -C "$work"
make -C "$work/stbl/metal/cache" -f metal.mk ../../build/metal/cache/replay REPO_REV="$rev"
make -B -C stbl/metal/cache -f metal.mk ../../build/metal/cache/replay
make -B -C stbl/metal/cache synth-trace SYNTH_TRACE="$work/miss.rtrc" SYNTH_LOOKAHEAD=0.6
caffeinate -i python3 -B tests/metal/cache/compare_replay.py "$work/results" \
    --baseline "$work/stbl/build/metal/cache/replay" --candidate stbl/build/metal/cache/replay \
    --ckpt "$CKPT" --trace "$work/miss.rtrc"
python3 -B tests/metal/cache/compare_replay.py "$work/results"
```

#### M5 Pro load audit

The baseline was `6a628d4` ([before the rebase](revisions.md)) and the candidate was the local change on that revision. Both used the original selected kernels and checkpoint. The synthetic miss trace had the same SHA-256 as the [archive](phase3-m5pro.md). After 200 warm-up tokens, each 400-token run issued 6,812 demand reads for 29,799,284,736 bytes. The three paths agreed on every token's lookup counts and bytes. No prefetch guesses were used.

The baseline paid for a whole slot read, a serial CRC32C dependency chain per block and repeated scans and moves in the binding table. The new reader checks three 4 KiB stripes independently and combines their CRCs in order. The new table uses ordered offsets to find overlaps. Both changes apply to ordinary demand loads. Only the offline path also acquires a window of six layers from the trace.

Three sessions on AC power, each with two timing orders and the same independent correctness evidence, gave the following means in ms per token. Each triplet is baseline / updated demand / offline. The first session included competing workloads and swap activity. In the second session the updated demand path was slower than the baseline in reverse order (35.57 vs 35.10 ms mean). Only the third passed the Phase 3 repeatability gate for all three paths.

| Session | Wall | Read wait | Largest wall p50 spread |
|---|---|---|---|
| 1 | 42.52 / 35.13 / 26.51 | 16.42 / 11.17 / 0.48 | 23.99%, baseline |
| 2 | 36.26 / 34.61 / 16.54 | 16.04 / 11.61 / 0.56 | 6.55%, updated demand |
| 3 | 38.70 / 34.60 / 16.78 | 16.70 / 11.61 / 0.58 | 0.83%, updated demand |

Session 3, forward / reverse in ms per token. Ratios below use unrounded means across both orders.

| Path | Wall p50 | Wall p95 | Read wait p95 | Mean GPU | Wall speedup |
|---|---|---|---|---:|---:|
| Baseline | 37.53 / 37.65 | 52.01 / 47.69 | 22.97 / 22.76 | 13.07 | 1.00× |
| Updated demand | 34.36 / 34.08 | 47.22 / 41.93 | 15.89 / 15.68 | 14.07 | 1.12× |
| Offline, exact routes | 16.52 / 16.50 | 17.59 / 18.43 | 1.48 / 1.50 | 9.03 | 2.31× |

On the demand path, mean time per load including warm-up fell from 49.52 to 4.22 µs for both binds (11.72×) and from 459.25 to 182.94 µs for CRC32C (2.51×). The read took 759 vs 770 µs. Exposed read wait fell by a factor of 1.44. GPU time rose by about 1 ms per token, limiting the wall gain. The experiment did not isolate the cause of the GPU variation.

The offline window hid most of that wait (28.99× less time in `wait` than the baseline) even though each read averaged 901 µs. Its 9.03 ms of GPU work alone exceeds the 3.87 ms wall target for a tenfold replay speedup. The window measures what exact future routes can buy in this replay. Full-model decode and real route prediction remain unmeasured.

Splitting a slot across reader threads did little for the read itself. A separate test read the same sequence of real slots in both orders with 40 warm-up and 600 timed slots per cell. Median time from waking the workers through the last read was 493–501 µs for one read, 495–512 µs for two, 529–541 µs for four and 543–545 µs for eight. The slot checksums matched. The cache keeps one contiguous read.

Each correctness run replayed all 600 tokens and compared 13 positions against the direct Phase 2 path. Across the three paths, all 1,560 layer comparisons matched at every stage and the final output hashes matched the archive. Six layers peaked at 48 pinned slots. A separate run at the minimum capacity of 48 recovered from a replaced binding and rejected a second replacement. With 64 slots, a read error, short read, corruption of either block and a timeout each left zero busy or quarantined slots after draining. Each expert loaded again with identical bytes.

### Grouped submissions and batched ranks

The replay can change two independent parts of the schedule.

- `--layers-per-batch N` above one puts up to N **complete** layers in a command buffer. It requires `N <= trace_window`. If the last group would be short, it goes first so that the GPU can start before all the reads land. With 40 layers and N = 17 the groups are 0–5, 6–22 and 23–39. Each layer still computes its router logits, shared expert, routed experts and combined output. The host runs every selection after its group's wait. This is valid here because each layer reads its own fixed input, the trace supplies the IDs and rank weights are fixed. A decoder feeding one layer into the next cannot defer a required routing decision this way.
- `PAIR=batched KERNELS=../compute/throughput.metal` runs the eight gate/up projections in one dispatch and the eight down projections in another, using the existing rank dimension of the grid. This also works with a window of one. The experimental kernel uses the four-word decoder with zero staging for both projections. It is outside the selected policy. The reference still dispatches each rank separately using GD from the same source. The comparison script checks the final output hash across both Metal sources as well.

A batch keeps every lease until completion. A stale binding triggers one rebuild of the entire batch, including a new loader check for every layer. A second refusal ends the replay. Submission failures name the group's first routed layer. An uncertain wait quarantines the entire group's leases, including a group that wraps around the window. Future leases outside the group are released. The dispatcher's search for identical ranges only examines its last 48 entries. Older ranges remain protected in the in-flight ledger, even if it records a duplicate.

#### M5 Pro GPU and synchronization measurements

A local build on `6a628d4` included the load changes above. All rows below used that same binary, 6,857 slots, eight readers, no speculative prefetch, the production checkpoint and the Phase 3 synthetic traces. The table gives means in ms per token across two opposite timing orders on AC power at nominal thermal state. The wall p50 spread was at most 1.66% for the all-hit rows and 2.13% for the miss rows. The system swap-out counter did not advance during either timing suite. Other processes were not controlled. Compare rows within one trace and session.

Submission overhead is the sum of each commit-to-completion interval minus Metal GPU time. It includes queueing, submission and host wake-up. It does not isolate the CPU wait call. Host time includes encoding, selection and cache management. Each row's GPU, submission, read wait and host means add up to wall time before rounding.

| Trace | Window | Backend | Submissions | Dispatches | GPU | Submission | Read wait | Host | Wall | Wall p50, forward / reverse |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hit | 40 | selected | 41 | 960 | 8.908 | 5.122 | 0.002 | 1.222 | 15.253 | 15.13 / 14.88 |
| Hit | 40 | selected | 1 | 960 | 8.142 | 0.167 | 0.003 | 0.856 | 9.168 | 9.03 / 9.02 |
| Hit | 40 | batched | 1 | 400 | 7.430 | 0.157 | 0.003 | 0.760 | 8.350 | 8.22 / 8.19 |
| Miss | 6 | selected | 41 | 960 | 18.843 | 5.316 | 0.479 | 1.783 | 26.421 | 26.36 / 25.99 |
| Miss | 40 | selected | 41 | 960 | 17.451 | 5.234 | 0.806 | 1.345 | 24.835 | 24.80 / 24.29 |
| Miss | 40 | selected | 3 | 960 | 8.276 | 0.706 | 2.090 | 1.016 | 12.087 | 12.18 / 12.19 |
| Miss | 40 | batched | 3 | 400 | 7.464 | 0.736 | 2.207 | 0.909 | 11.316 | 11.40 / 11.42 |
| Miss | 40 | batched | 1 | 400 | 7.373 | 0.554 | 5.060 | 0.971 | 13.958 | 13.91 / 13.88 |

**All hits.** After 80 warm-up tokens, each order timed 320 tokens with zero reads. Keeping the selected kernels and all 960 dispatches, the grouped schedule reduced submission overhead by 30.67×. Batched ranks brought the reduction to 32.52×. GPU execution improved by 1.20× and wall time by 1.83× end to end within the replay.

**Misses.** After 200 warm-up tokens, each order timed 400 tokens with the same 6,812 demand reads and 29,799,284,736 bytes. At a fixed 40-layer window, the best measured wall time was 2.19× faster, with 2.34× faster GPU execution and 7.11× less submission overhead. One submission cut overhead by 9.45× but delayed the GPU until all reads were ready. Three submissions hid an additional 2.85 ms of read wait. At equal grouping, changing from selected to batched ranks improved GPU time by 1.11×. That comparison changes both the grid and the Metal source. The large GPU time difference between 41 and three submissions does not establish a kernel speedup of that size. The six-layer control also ran substantially slower than in the earlier load audit. The experiment did not isolate the cause of that variation.

**No future routes.** With a window of one, both paths still made 41 submissions. Switching from selected to batched ranks reduced mean wall time from 34.551 to 29.782 ms in forward order but increased it from 32.037 to 34.328 ms in reverse. The wall p50 spreads were 5.18% and 14.27%, respectively. Neither met the 5% repeatability threshold. These results do not support changing the default.

**Feasibility of 10× GPU execution.** A token addresses 320 packed slots and 294,256,640 resident bytes, totaling 1,694,105,600 bytes before exceptions. A separate probe ran the Phase 0 `mem_read_bw` kernel over alternating shared buffers of that size, checking the XOR after every read. Across two passes of 24 warm-up and 120 measured reads each, the GPU median was 7.106 ms. The all-hit 10× GPU budget was 0.891 ms, requiring about 1.90 TB/s of logical weight traffic if each byte were fetched once. This probe describes a specific access pattern. It is neither a hardware lower bound nor a measurement of actual DRAM traffic in the replay. An independent no-op submission measured 139 µs median wall time.

A second prototype grouped the same stage of four independent layers together. Its all-hit wall mean changed from 9.27 to 9.43 ms in forward order and from 10.11 to 9.35 ms in reverse order. A short miss run also regressed from 12.98 to 13.58 ms. That reordering was dropped.

#### Correctness and fault coverage

All 20 timing reports matched the archived per-token cache outcomes and byte counts for their trace. Correctness runs were separate from timing. At 6,857 slots the three all-hit configurations each replayed 400 tokens, comparing all 40 layers at nine positions. All 1,080 comparisons matched the direct path byte for byte. The last output hashes also matched the archive.

The full-capacity miss and demand timings are exploratory. The separate 6,857-slot correctness pass was stopped when a concurrent reference job caused sustained paging. The regular comparison script still requires that pass. No timings from the contended correctness runs enter the table.

An eviction stress test kept only 320 slots, exactly enough for the 40-layer window. It replayed the routes at positions 0, 50, …, 550 and 599 from the miss trace as 13 consecutive records without look-ahead scores. Every one of the five miss and two demand configurations evicted 3,133 slots. All 3,640 layer comparisons matched across the 11 reported regions, and each final output hash matched the archived miss trace. This workload has a different cache history and is excluded from all timings.

The default fault suite passed 11 cases and nine invalid configurations. A five-layer group with an eight-layer window also passed a control, failed read, short read, two corruption cases, stall and timeout. With a 20-layer window and 17-layer groups, replacing a binding at layer 21 once caused a rebuild and twice caused a commit failure. Injecting an error after the middle group's wait exercised the uncertain-completion path. It quarantined exactly 136 slots (17 × 8) and left none busy.

#### Reproduce the schedule comparisons

Run from the repository root with room for a 30 GB cache. The [comparison script](../../tests/metal/cache/compare_replay.py) measures in both orders and checks each configuration separately against the direct Phase 2 path. Its report-only mode checks the shader source hashes against the checkout, the exact trace, timings, dispatch counts, per-token cache outcomes, correctness evidence and repeatability. It uses the archive for workload and output identity only. A wall p50 spread above 5% fails the comparison and leaves the reports for inspection. Use a new directory for each session.

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
work=$(mktemp -d)
make -B -C stbl/metal/cache -f metal.mk ../../build/metal/cache/replay
make -B -C stbl/metal/cache synth-trace SYNTH_TRACE="$work/hit.rtrc" SYNTH_TOKENS=400 SYNTH_REUSE=1.0
make -B -C stbl/metal/cache synth-trace SYNTH_TRACE="$work/miss.rtrc" SYNTH_LOOKAHEAD=0.6
for suite in hit miss demand; do
    trace=miss
    if [ "$suite" = hit ]; then trace=hit; fi
    caffeinate -i python3 -B tests/metal/cache/compare_replay.py "$work/$suite" --suite "$suite" \
        --candidate stbl/build/metal/cache/replay --ckpt "$CKPT" --trace "$work/$trace.rtrc"
done
python3 -B tests/metal/cache/compare_replay.py "$work/miss" --suite miss
```

### Cross-input weight reuse and grouped GEMM

[bench_grouped.cpp](../../tests/metal/cache/bench_grouped.cpp) stages the union of each layer's selected experts through a 256-slot `ExpertStream` and holds all leases until the layer finishes. This isolates the cost of applying weights already in memory. It excludes loading, cache replacement, attention, residuals, sampling and time waiting for inputs to arrive. Real applications need independent sequences or a prefill batch to supply multiple ready inputs. Future positions of a single autoregressive stream are unavailable.

The production checkpoint, F11 blocks and experimental `throughput.metal` are identical across schedules. All schedules compute the BF16 router projection and run the host selector for each input. The recorded IDs and the replay's fixed rank weights determine the expert work. Each layer and decode record gets a distinct vector from `make_dense_bf16_vec(2048, 1 + layer + 40 * record, 0.125)`. The control encodes up to 40 independent single-column sublayers per submission, each with the previous ten-dispatch rank-batched path. Grouping processes a batch of inputs in one submission. It includes the time to pack by expert, encode, commit, wait and gather in original rank order.

The optional `MoeBatchRequest::trace_routes` lets [run_moe_batch](../../stbl/models/qwen4_moe/metal/moe_batch.cpp) defer host selection until completion. Without it, host selection still separates two submissions and chooses the experts and weights. A batch using the same eight experts in every row reads the input directly, even if their ranks differ. Mixed batches pack rows per expert. The final tile rounds up to an available width. A singleton in a trace uses the one-column projection. The dispatcher coalesces adjacent one-column accesses in each independent wave, keeping the overlap checks. This avoids making a long series of one-column operations an artificially expensive control.

The `batch/tile` notation gives the input count per batch and the maximum number of columns sharing one expert projection. The latter can be 1, 2, 4, 8, 16 or 32. Comparing the full batch at limits 1 and 32 isolates expert grouping while keeping shared projections and submission counts fixed. It includes differences in dispatches and padding. Reuse counts are logical assignments per distinct expert in a batch or per executed tile. They do not measure physical DRAM traffic.

#### Reproduction

Set `CKPT` and `work` and run the two `synth-trace` commands in [the schedule comparison](#reproduce-the-schedule-comparisons). This experiment uses one layer at a time and does not require the large replay cache. Here `WARMUP` skips that many decode records to match the timed window. Each schedule also runs an untimed warm-up on the retained records before measuring in forward and reverse order within each layer. Run these commands from the repository root.

```sh
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_WIDTHS="32 128 320/1 320/8 320" GROUPED_REPORT="$work/group-hit.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_WIDTHS="32 128 400/1 400/8 400" GROUPED_REPORT="$work/group-miss.json"
python3 -B tests/metal/cache/check_grouped.py "$work/group-miss.json" "$work/miss.rtrc" --require-10x
```

Every grouped execution compares all real rows to the control after timing, including rank IDs, FP32 route weights and ten BF16 regions. These are logits, the shared scalar gate, gate/up, SwiGLU and down for both branches, the routed sum and the final output. The control must have finite outputs and repeat its output hash. [check_grouped.py](../../tests/metal/cache/check_grouped.py) independently reads the route IDs, reconstructs tile and dispatch counts, checks the trace and shader hashes and computes ratios from the raw layer timings. The optional strict command fails unless one candidate reaches 10× on both wall and GPU time in every pass across 40 layers. It requires at least two passes, agreement within 5% on both metrics across all schedules, AC power, nominal thermals, normal pressure and no swap activity. The subset without observed paging is a sensitivity check only.

#### M5 Pro grouped measurements

These exploratory measurements use a local `6a628d4-dirty` build, AC power, nominal thermals and the same experimental shader in every cell. The hit trace exercises maximal reuse. The mixed trace uses the IDs from the miss workload with the weights already resident. Each time is the sum for 40 MoE sublayers divided by the number of real inputs, averaged across the two orders. Each speedup uses the corresponding trace's single-column control. Input packing, padding and the CPU selector are included in wall time.

| Trace | Batch/tile | Real rows per tile | Extra padded rows | Wall ms | GPU ms | Wall speedup | GPU speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hit | 1/1 | 1.00 | 0% | 8.3409 | 7.5020 | 1.00× | 1.00× |
| Hit | 32/32 | 32.00 | 0% | 1.8526 | 1.4925 | 4.50× | 5.03× |
| Hit | 128/32 | 32.00 | 0% | 1.5815 | 1.3862 | 5.27× | 5.41× |
| Hit | 320/1 | 1.00 | 0% | 5.1497 | 4.7858 | 1.62× | 1.57× |
| Hit | 320/8 | 8.00 | 0% | 1.8644 | 1.7110 | 4.47× | 4.38× |
| Hit | 320/32 | 32.00 | 0% | 1.4907 | 1.3569 | 5.60× | 5.53× |
| Mixed | 1/1 | 1.00 | 0% | 8.6298 | 7.7899 | 1.00× | 1.00× |
| Mixed | 32/32 | 3.66 | 26.2% | 3.6326 | 3.0483 | 2.38× | 2.56× |
| Mixed | 128/32 | 6.14 | 22.6% | 2.6873 | 2.3379 | 3.21× | 3.33× |
| Mixed | 400/1 | 1.00 | 0% | 5.5751 | 4.9985 | 1.55× | 1.56× |
| Mixed | 400/8 | 6.21 | 5.6% | 2.3979 | 2.0685 | 3.60× | 3.77× |
| Mixed | 400/32 | 11.92 | 18.4% | 2.0981 | 1.8705 | 4.11× | 4.16× |

At fixed full batch size, raising the expert tile limit from 1 to 32 improved wall time by **3.45×** for repeated experts and **2.66×** for mixed experts. The mixed trace averaged 14.16 assignments per active expert, with 11.92 real assignments per tile after splitting long groups. Reducing the limit to eight reduced padding but increased total GPU time. The best measured GPU times alone exceeded the full 10× wall budgets of 0.834 and 0.863 ms per input. Removing every remaining host cost would still miss the goal on these schedules.

All 288,000 timed grouped rows matched the control in every checked region. The maximum wall or GPU spread between orders was 1.79%. Across the two traces system-wide swap-ins advanced by 302 and 155 respectively, with zero swap-outs. Restricting the comparison to layers without observed paging in any timed cell left 38 and 33 layers, with wall speedups of 5.61× and 4.11×. The strict 10× checks failed on both traces.

A second session ran mixed first and then hit, omitting the intermediate 320/8 cell. Full-width wall speedups were 4.08× mixed and 5.74× hit, with GPU speedups of 4.13× and 5.55×. The 262,400 timed grouped rows matched again and all 80 per-layer output hashes matched the first session. System counters recorded 36 and 1,225 swap-ins respectively, with no swap-outs. Hit wall times varied by more than 5% between sessions. Use within-session ratios for comparison.

A separate `simdgroup_float8x8` prototype changed the reduction order. On layer zero with the 320 hit inputs it changed 2,667 of 655,360 final BF16 words, including four sign changes. The maximum absolute difference was 3.052e-5. It failed the bitwise check and was discarded. The default replay, precision and qualified Metal kernels remain unchanged.

#### Additional checks

- **Submission counts** over one pass fell from 320 to 40 for hit and from 400 to 40 for mixed. The full grouped schedule reduced Metal dispatches from 128,000 to 1,240 for hit and from 160,000 to 3,352 for mixed. The reduction in launch counts did not translate proportionally to time saved.
- **Tail packing** was tested in a local prototype that split tails with 9–10 or 17–20 real rows into two tiles. On mixed at batch 400, padding fell from 18.4% to 10.4%. Mean dispatches per layer increased from 83.8 to 90.35. Wall time improved by 2.66% in the sweep and 0.36% in a second test, which also found a 0.12% regression at batch 128. Eliminating all padding by splitting every partial tile into powers of two increased wall time by 12.1% in the sweep. The current implementation keeps the simpler rounded tail.
- **Live routing** on the two-submission path selects routes in chunks of 64 inputs and packs mixed groups in chunks of 256 rows on Apple platforms. Each worker owns disjoint rows. The host finishes all chunks before encoding GPU reads. A local, same-process A/B used 2,048 independent inputs for each of layers 0, 19 and 39 with all 256 experts resident, following the [dynamic throughput input recipe](moe-throughput.md#read-the-results). Sixteen pairs per layer alternated the order of serial and parallel host work. Both used the same grouped GPU path. The parallel version won 44 of 48 wall comparisons. The aggregate mean fell from 48.20 to 44.65 µs per input per layer. Wall minus GPU time fell from 5.74 to 2.66 µs. This residual includes submission and wake-up. Ranked IDs, FP32 weights and final BF16 outputs matched in every pair. Three pairs saw swap activity. This diagnostic used a local A/B harness and supplies no full-model or 10× qualification.
- **Short windows** used only the last 128 records of each trace with `GROUPED_WIDTHS=128` and `WARMUP=272` for hit or `WARMUP=472` for mixed. Three runs per trace gave 5.17–5.32× wall speedup on hit and 3.22–3.28× on mixed. Only the first hit run had zero swap activity throughout. It took 8.436 vs 1.632 ms wall and 7.500 vs 1.385 ms GPU for the control and grouped path respectively. It passed the environment and repeatability checks but missed 10×.

The separate `test-resident` and `bench-throughput` targets rejected setup at the memory guard during this evaluation. No speedup claim uses a rejected timing report.

## Faults

```sh
make -C stbl/metal/cache test-faults CKPT="$CKPT"
```

The suite ([run_replay_faults.py](../../tests/metal/cache/run_replay_faults.py)) runs the replay eleven times in a fresh directory under `stbl/build/metal/cache/faults/`, on two synthetic traces it writes itself, with caches of `FAULT_CAPACITY` slots (64) so that every token reads. Each run carries one fault, given to the replay as `--fault`. The read faults go through [fault_source.h](../../stbl/metal/cache/fault_source.h), a byte source between the cache and the layer files that only a test arms, so the cache's own handling of a bad read is what runs.

| Case | Fault | The run must |
|---|---|---|
| `control` | none | pass |
| `read-error` | the first read layer `FAULT_LAYER` needs from token 3 on fails | fail at stage `load`: `read failed`, with the file and the slot's offset |
| `short-read` | that read ends after half a slot | fail at `load`: `short read: N of M bytes`, with the offset it stopped at |
| `flip-gate-up`, `flip-down` | one bit of that slot's gate/up or down block is flipped after the read | fail at `load`: `crc failed`, naming the block |
| `stall` | that read starts 300 ms late | pass, with the token compared, the same outputs and the same cache counts as `control` |
| `stall-past-deadline` | it starts 1,500 ms late and the layer's deadline is 200 ms (`--slot-wait-ms`) | fail at `load`: `timed out` |
| `all-pinned` | every slot of a full cache is pinned before token 2 | fail at `acquire`: `no slot can be taken` |
| `revived-read` | a look-ahead guess that its layer does not route is still being read when the next token routes it | pass, with that token compared |
| `kernel-file-time`, `kernel-file-correct` | the kernel file has one comment added; `PAIR=selected` | fail before any token: the policy fell back |

A damaged slot is caught by the reader's CRC32C before any bind, since a block bound by its records is not scanned ([expert-cache.md](expert-cache.md)).

A failing run exits 1 with exactly one failure, which names the token, the layer, the stage and the expert. Its report then shows the cache after the failure: no slot is left pinned, awaited or quarantined; a failed load left its slot free and was counted once; a read that outlived its deadline still landed as a good slot; no slot was evicted while all were pinned. The replay takes no further token after a failure, so the tool asks the cache for the same expert once more, and it must load with the store's bytes.

`revived-read` stages its race by editing the trace in memory: an expert the layer has not routed is ranked first in one token's look-ahead scores and routed by the next token, and its read is stalled across the two. The run passes only if the read began before the layer settled the guess as wasted and the cache counted it as asked for again (`revived_reads`).

The suite writes `summary.json` beside the reports. [check_fault_report.py](../../tests/metal/cache/check_fault_report.py) `SUITE_DIR` checks such a directory again from its files alone. The reports already in the build directory and the archived ones in `docs/metal/` must be byte-identical after the suite.

## Memory pressure

```sh
caffeinate -i make -C stbl/metal/cache test-pressure CKPT="$CKPT" TRACE="$TRACE"
```

[run_replay_pressure.py](../../tests/metal/cache/run_replay_pressure.py) makes five runs in a fresh directory under `stbl/build/metal/cache/pressure/`: a correctness and a timing run alone, the same two while [mem_hog](../../tests/metal/cache/mem_hog.cpp) holds `PRESSURE_GIB` GiB (8) that it filled with incompressible bytes and keeps writing, and a timing run after it is gone. Every run must pass the report checker, and the two correctness runs must end with the same output bytes. The token times are recorded, not judged: `summary.json` holds each timing run's quantiles, their ratios to the run without the hog, and the system's paging counters (`vm_stat`, swap use, the pressure level) before and after every run. The replay's other variables (`PREFETCH`, `READERS`, `CAPACITY`, `TOKENS`, `WARMUP`) apply. The run needs the machine to itself.

## The archive

```sh
caffeinate -i make -C stbl/metal/cache archive CKPT="$CKPT" ARCHIVE_INSTALL="$PWD/docs/metal"
make -C stbl/metal/cache check-phase3
```

[run_phase3_archive.py](../../tests/metal/cache/run_phase3_archive.py) makes the runs of the [Phase 3 report](phase3-m5pro.md) in one session, since timings of different sessions are not comparable. It writes two synthetic traces, replays six cells (all hits with the qualified and with the scalar pair; no prefetch, the oracle, the previous token's routes and eight look-ahead guesses on a trace that misses) once in correctness mode and twice in timing mode, the second time in reverse order, and then runs the fault suite. The raw reports and six archive files land in a fresh directory under `stbl/build/metal/cache/archive/`; `ARCHIVE_INSTALL` copies the six files once they have passed their check. The session needs a clean checkout, whose revision it records, and the machine to itself.

[check_phase3.py](../../tests/metal/cache/check_phase3.py) checks the archived files with Python alone, on any host: the manifest's hashes, every report against `check_replay_report.py` and the cell it is filed under, equal outputs for every correctness run of one trace, the fault suite's cases, the summary recomputed from the archived samples, and the agreement of the two timing runs within 5% at the p50 of a token. `--raw DIR` also compares the archive with a session's raw reports.

## Measured on the M5 Pro

The archived session with its token estimate is the [Phase 3 report](phase3-m5pro.md). The figures below are from two earlier sessions, and timings of different sessions are not comparable.

Apple M5 Pro, macOS 27.3, Apple clang 21.0.0, AC power, thermal state nominal at both ends, no other benchmark running; the real checkpoint and stores, review commit `e188a4d` (`2282ef3` with a device script, not published). The traces are synthetic (`synth-trace` with seed 1: 600 tokens, Zipf 1.0, reuse 0.5; the look-ahead rows add `SYNTH_LOOKAHEAD=0.6`; the all-hit trace has reuse 1.0 and 400 tokens). The figures show what the mechanics cost. The hit rates are the generator's, not the model's.

Every correctness run found zero differing bytes against the Phase 2 path: the qualified pair and the scalar pair, capacities of 6,857 and 1,024 slots, every prefetch mode, the bind by records and the full scan. That includes the runs with `--no-settle` on look-ahead guesses, where the cache cancelled 4,075 to 47,951 reads that were under way when their layer routed other experts. With the reads left to land, the cache's counts were the simulator's in every run.

Timing, per token, p50 / p95 in ms over 400 timed tokens (320 for the all-hit trace) after the warm-up. The qualified pair, 8 readers and 6,857 slots unless a row says otherwise:

| Run | Wall | GPU | Read wait | Host | Read per token | Lookups without a demand read |
|---|---:|---:|---:|---:|---:|---:|
| All hits | 15.69 / 16.21 | 8.64 / 9.02 | 0.00 / 0.01 | 1.34 / 1.49 | 0 | 100% |
| All hits, second run | 15.70 / 16.23 | 8.71 / 9.01 | 0.00 / 0.01 | 1.29 / 1.44 | 0 | 100% |
| All hits, scalar pair | 19.37 / 19.85 | 12.01 / 12.12 | 0.00 / 0.01 | 1.45 / 1.61 | 0 | 100% |
| No prefetch | 40.09 / 47.96 | 14.02 / 15.59 | 17.20 / 23.81 | 2.23 / 2.52 | 74.5 MB | 94.7% |
| No prefetch, second run | 40.30 / 49.47 | 14.14 / 16.77 | 17.36 / 23.76 | 2.19 / 2.57 | 74.5 MB | 94.7% |
| No prefetch, 4 readers | 43.29 / 53.72 | 16.04 / 19.64 | 18.36 / 24.50 | 1.75 / 2.07 | 74.5 MB | 94.7% |
| No prefetch, 12 readers | 38.51 / 46.89 | 12.94 / 15.19 | 16.85 / 23.10 | 2.56 / 2.94 | 74.5 MB | 94.7% |
| Oracle | 23.42 / 25.84 | 8.86 / 9.48 | 7.15 / 9.49 | 1.69 / 1.91 | 74.5 MB | 99.9% |
| Look-ahead, 8 guesses | 32.75 / 45.16 | 9.67 / 25.51 | 14.38 / 19.90 | 1.89 / 2.32 | 259.4 MB | 97.8% |
| Look-ahead, 16 guesses | 46.60 / 54.96 | 11.68 / 14.49 | 25.37 / 31.80 | 1.77 / 2.17 | 592.6 MB | 97.8% |
| 2,048 slots, no prefetch | 64.85 / 75.17 | 11.89 / 21.82 | 42.89 / 48.00 | 1.74 / 2.12 | 296.6 MB | 78.8% |
| 2,048 slots, oracle | 40.09 / 59.48 | 15.58 / 42.00 | 14.45 / 19.20 | 1.88 / 2.39 | 296.6 MB | 99.5% |
| 2,048 slots, look-ahead, 8 guesses | 72.30 / 112.55 | 17.44 / 33.62 | 44.56 / 68.37 | 1.97 / 2.41 | 740.1 MB | 91.3% |

- **With every slot cached, the MoE sublayers of a token take 15.7 ms**: 8.6 to 8.7 ms on the GPU, 5.7 ms more between commit and completion of the 41 batches (about 139 µs a batch), and 1.3 ms on the host, of which encoding is 0.93 to 0.98 ms, the lookups 0.23 ms and route selection 0.07 ms. The scalar pair takes 19.4 ms.
- **A demand read costs about a millisecond of token time.** Seventeen misses a token add 24.4 ms. 17.2 ms of that is spent waiting for reads. GPU time also rises, from 8.6 to 14.0 ms; the cause was not measured. Per load the reader threads spent 0.77 ms in the read and 0.39 to 0.48 ms in the CRC32C.
- **A hint one layer ahead comes too late to hide a read.** With the true routes as hints, 81% of the prefetch hits (5,382 of 6,633) were still loading when their layer looked them up. Read wait fell from 17.2 to 7.2 ms, not to zero.
- **Wasted guesses are paid for in reads.** Eight look-ahead guesses a layer, of which 19% of the reads were routed, still beat no prefetch (32.8 against 40.1 ms). Sixteen read 593 MB a token and were slower than none. With 2,048 slots the eight guesses were also slower than none.
- **Reader threads**: 43.3, 40.1 to 40.3 and 38.5 ms with 4, 8 and 12 on this trace.
- **Repeatability**: the two all-hit runs agree within 0.1% at p50, the two runs without prefetch within 0.6%.
- **The bind and the encoding slow down as more slots are bound**: a load's two binds took 5 to 6 µs with 320 slots bound, 18 µs at 2,048 and 39 to 57 µs at 6,857, and encoding a token rose from 0.95 to 1.45 ms. The dispatcher's binding table is searched linearly. Small beside a read today; worth an index before Phase 4.

Six source mutants of the driver were run on the device against a 12-token correctness run. Five failed it: the routes of another layer, a missing combine, the router of layer 0, a hint for the same layer, and slots that are never released. One passed: looking a layer's keys up in reverse rank order changes neither the slots nor the output, only the order in which the cache ages them, and without prefetch that did not move a count in 12 tokens. The host runs catch it through the simulator's counts under the oracle prefetch.

### Faults and memory pressure

The same machine, review commit `bda02f9` (`22f53e8` with a device script, not published), AC power, thermal state nominal; 51,539,607,552 bytes of memory.

The fault suite passed twice: with the qualified pair and the read faults in layer 20, and with the scalar pair in layer 39. All eleven cases and nine refusals ended as the table in [Faults](#faults) says, and each suite left the 23 earlier reports (build directory and `docs/metal`) byte-identical. In every failing case no slot stayed pinned, awaited or quarantined, the failed load was counted once and its slot was free, and the same expert then loaded with the store's bytes. The read that outlived its 200 ms deadline landed as a ready slot. The stalled token waited 363 and 348 ms for its 300 ms stall and ended with the control's outputs and cache counts. The revived read was under way before its layer settled the guess, was counted once, and the token that asked for it waited 966 and 956 ms of its 1,000 ms stall. With the pinned kernel file the control ran the qualified pair; with one comment added to the file the policy fell back and both modes refused. Five source mutants (a flip that flips nothing, a deadline that is ignored, a revived read that is not counted, one slot left unpinned, a stall that does not stall) each failed the cases meant to notice them.

The pressure run, on the 600-token trace without prefetch (6,857 slots, 8 readers, 400 timed tokens), per token, p50 / p95 in ms:

| Run | Wall | GPU | Read wait | Host | Longest token |
|---|---:|---:|---:|---:|---:|
| Alone | 33.59 / 40.03 | 10.14 / 12.76 | 15.23 / 20.58 | 1.82 / 2.10 | 44.6 |
| 8 GiB held by another process | 56.27 / 72.67 | 31.62 / 44.91 | 17.45 / 23.45 | 1.90 / 2.21 | 90.1 |
| After it ended | 40.00 / 50.51 | 13.56 / 17.82 | 17.17 / 22.88 | 2.07 / 2.41 | 75.5 |

- **The outputs did not change.** The correctness run under pressure compared 520 layers with zero differing bytes and ended with the same output hash as the run alone. No load failed in any run.
- **A token took 1.68 times as long at p50 and 1.82 times at p95**, and the time went to the GPU, not to the reads: GPU time rose 3.1 times, read wait 1.15 times. The 30 GB cache and the 8 GiB together do not fit beside the rest of this 48 GiB machine, so the system compressed and swapped pages: 31.0 GB out and 25.9 GB back in during the correctness run under pressure (which took 119 s instead of 58 s), 2.7 GB back in during the timing run, and swap use went from 4.2 to 8.9 GB. The kernels read the slots in place, so the likely cause is that a slot the system compressed or swapped is paid for inside the batch that reads it; the run does not separate that from other effects of the pressure.
- **It did not recover at once.** After the other process ended, a token still took 1.19 times as long at p50, with 6.7 GB of swap still in use.
- The system's memory pressure level read "normal" before and after every run, so it is no warning of this state.
- One run per condition, and 4.2 GB of swap were already in use when the runs began. The run alone was also faster than the same configuration in the table above (33.6 against 40.1 ms at p50), measured hours earlier; runs of one session agree within 0.6%, so the difference is between sessions, and its cause was not looked into.

For Phase 4 this bounds the budget from above: whatever the KV cache and the model's state need has to come out of the cache's 6,857 slots, not be added to them.

## What it does not show yet

- **Real routes.** The repository holds no captured trace, so no hit rate or token time from this replay describes the model. The capture recipe is in [route-trace.md](route-trace.md).
- **Faults of the device and the file system themselves.** The fault suite injects its faults between the cache and the files; a failing drive, a full disk or a GPU error was not produced. `--stale-binding TOKEN:LAYER:COUNT` (`MODE=correct`) remains the injection for a binding replaced between encode and commit: once, the batch is encoded again and the token must still match; twice, the token must fail at stage `commit`.
- **Memory pressure beyond one case.** One size of the other process, one trace, one run per condition; no run with a smaller cache that leaves the 8 GiB free.
- **The non-MoE work of a layer.** Reads overlap only the MoE compute, which is shorter than a real layer. A stand-in for the rest is an optional later step.
