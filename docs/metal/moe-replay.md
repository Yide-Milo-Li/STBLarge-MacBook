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

The cache follows the simulator step for step while every hinted read lands before its layer is looked up. When a wasted guess is still being read at that point, the cache drops it and the simulator keeps it cached, so the counts drift apart from then on. A lookup may ask for such a read again before it is dropped; until then its slot could not be evicted, while the simulator evicts it first. The report marks this: `simulator_comparable` is true when no read was cancelled, none was asked for again and no guess was skipped, and only then must the cache's counts equal the simulator's.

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

The run fails on any differing byte, on a nonfinite output word, on a failed load, and when the cache's counts are not the simulator's. In this mode the replay waits for every read after each hint (`settle_prefetch`), so the counts are comparable whatever the timing. `REPLAY_ARGS=--no-settle` leaves the reads to race the layers as a timing run does; the comparison with the Phase 2 path still applies, and the comparison with the simulator applies if nothing was cancelled or asked for again.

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

The `batch/tile` notation gives the input count per batch and the maximum number of columns in one logical expert tile. The latter can be 1, 2, 4, 8, 16 or 32. Multiple 32-column tiles can share one packed matrix in the v3 schedule below. Comparing the full batch at limits 1 and 32 isolates expert grouping while keeping shared projections and submission counts fixed. It includes differences in dispatches and padding. Reuse counts are logical assignments per distinct expert in a batch or per executed tile. They do not measure physical DRAM traffic.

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

### Exact multi-column kernel on M5 Pro

This follow-up starts at `367c868`. Only the experimental multi-column projections in [throughput.metal](../../stbl/metal/compute/throughput.metal) changed. The single-column control, qualified kernels, dispatch geometry, F11 decoding, routing and tile limits stayed fixed.

The old kernel assigned eight lanes with four FP32 accumulators each to a dot product. The new kernel assigns the same 32 partial sums to 32 lanes. Lane `i` still processes `K = i, i + 32, ...` with explicit FP32 FMA. Each threadgroup transposes a 128-element K tile in shared memory so a lane can reuse each loaded vector across several rows and columns. The two barriers publish the tile and protect its reuse. The previous double buffer used the same number of barriers per 128 elements.

The reduction combines lanes at XOR distances 16, 8 and 4, then 2 and 1. These correspond to the original float4 lane reductions at 4, 2 and 1 followed by `(x + z) + (y + w)`. Each lane pair splits ownership of the remaining outputs after the exchange. Keeping the five steps fixed at compile time mattered. A prototype with a runtime reduction loop was about twice as slow as the old kernel on the 32-column routed gate/up projection.

[test_sublayer.cpp](../../tests/metal/compute/test_sublayer.cpp) compares FP32 bits before rounding and BF16 words after rounding against separate single-column calls at widths 2, 4, 8, 16 and 32. It exercises BF16, global and bounded F11 exceptions, a four-row gate, signed zeros, tiny inputs and padding between columns. An injected change to just the low bit of each FP32 store left the BF16 stores intact and failed all 35 projection checks. The conversion and underflow rules in the [numerical contract](numerical-contract.md) still apply.

#### Holding the grouped schedule fixed

A local paired harness used two dispatchers with the same resident weights and inputs. Each layer ran an untimed single-column reference and grouped warm-up for each shader. The harness then alternated shader order by pass and layer for six pairs per layer. The table gives means in ms per input summed over 40 MoE layers. Both sides used full batches and a tile limit of 32.

| Trace | Batch | Old GPU | New GPU | GPU speedup | Old wall | New wall | Wall speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hit | 320 | 1.3561 | 1.0242 | 1.324× | 1.5064 | 1.1765 | 1.280× |
| Mixed | 400 | 1.8518 | 1.4026 | 1.320× | 2.0858 | 1.6352 | 1.276× |

The new shader won all 480 paired GPU and wall comparisons. Every timed grouped row on both sides matched its control in all ten BF16 regions and ranked routes. All 80 layer output hashes matched the baseline. There were no swap events within the measured cells. System counters recorded 12 hit and 24 mixed swap-ins across the complete sessions, with zero swap-outs, AC power and nominal thermals.

An isolated projection diagnostic on layers 39, 19 and 0 used eight slots per dispatch, 20 alternating pairs per layer and width, and separate calls for gate/up and down. At width 32, median paired GPU speedups were 1.38× and 1.34× for routed F11, and 1.46× and 1.49× for shared BF16. At width 2 the routed speedups fell to 1.21× and 1.11×. Both FP32 and BF16 matched the single-column reference. This local test repeats resident projections, includes command-buffer overhead and saw competing GPU workloads. Treat the ratios as diagnostic.

#### Against the single-column control

Independent `bench-grouped` runs used two opposite orders per layer, the same windows and the final shader. This comparison includes the earlier batching and submission savings.

| Trace | Single wall | Grouped wall | Wall speedup | Single GPU | Grouped GPU | GPU speedup | 10× wall budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hit | 8.3932 | 1.1465 | 7.32× | 7.5053 | 0.9944 | 7.55× | 0.8393 |
| Mixed | 8.4438 | 1.5936 | 5.30× | 7.5654 | 1.3505 | 5.60× | 0.8444 |

All 57,600 timed grouped rows matched. The maximum spread between orders was 0.84%. Both strict 10× checks failed. GPU time alone exceeded the target wall budget even with weights resident. The hit and mixed sessions recorded eight and four system swap-ins respectively and zero swap-outs. These are exploratory MoE throughput measurements on independent inputs. They exclude storage, attention and autoregressive dependencies.

Repeating with the trace order reversed gave 1.1459 ms wall and 1.0024 ms GPU on hit (7.11× and 7.32×), and 1.6087 ms wall and 1.3616 ms GPU on mixed (5.28× and 5.55×). All 57,600 rows matched again. The same swap counts occurred outside the timed cells.

To compare the two shader revisions with the repository benchmark, generate the traces as above and run the following from the project root. The two invocations per trace use separate processes, so they reproduce the workloads without the local harness's layer-by-layer interleaving. Keep the shader path relative to the cache Makefile.

```sh
make -C stbl/metal/compute test-chain test-throughput-metal
mkdir -p stbl/build/metal/cache
git show 367c868:stbl/metal/compute/throughput.metal > stbl/build/metal/cache/pre-gemm.metal
for trace in hit miss; do
    skip=80
    batch=320
    if [ "$trace" = miss ]; then skip=200; batch=400; fi
    for version in old new; do
        shader=../compute/throughput.metal
        if [ "$version" = old ]; then shader=../../build/metal/cache/pre-gemm.metal; fi
        make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/$trace.rtrc" \
            WARMUP="$skip" GROUPED_WIDTHS="$batch" GROUPED_LAYERS=40 GROUPED_PASSES=2 \
            GROUPED_KERNELS="$shader" GROUPED_REPORT="$work/$version-$trace.json"
    done
done
```

### Mixed expert tails and F11 decoding on M5 Pro

This experiment starts from the exact multi-column shader above (SHA-256 `ebf42d36369d5482d1ce09321d95efa08e7e59d5beeb0a143c6a96ebf36f65b1`). Both shaders use the same checkpoint, 40 layers, pinned slots, single-column control and synthetic route windows. All timings cover independent MoE inputs. They exclude weight loading, attention, sampling and dependencies between successive decode steps.

#### Where the work went

With all 400 mixed inputs together, 5,860 of 10,736 expert tiles had at most eight columns. They carried 22,979 of 128,000 assignments. The 16- and 32-column tiles accounted for 18,915 of 23,596 padding rows. A single tail rounded to 6, 12 or 24 columns can eliminate much of that padding without another read and decode of the expert. At widths 6 and 12 the butterfly uses a power-of-two temporary array. Only the scheduled 6 or 12 columns receive FMAs and stores. The 24-column kernel uses six SIMD groups. The limit supplied by the caller remains a power of two.

| Mixed batch | Old extra rows | New extra rows | Old dispatches | New dispatches | Expert tiles, both |
|---:|---:|---:|---:|---:|---:|
| 32 | 33,519 | 15,291 | 15,462 | 16,936 | 35,003 |
| 128 | 28,931 | 12,685 | 7,114 | 7,568 | 20,846 |
| 400 | 23,596 | 9,846 | 3,352 | 3,454 | 10,736 |

Counts cover one pass through all 40 layers. At batch 400, utilization (assignments divided by executed rows) rose from 84.4% to 92.9%. The maximum padding per expert fell from 15 rows to seven. The workspace now reserves up to seven extra rows per resident slot instead of 16. Grouping by more widths introduces some partially filled dispatches. The all-hit window has no expert tails at batch 320.

#### Decoder and accuracy checks

The F11 down projection at K = 512 specializes the row pitch and the single segment loop. The generic path handles other K values. The original BF16 bits, exception representation, FP32 FMA order, reduction tree and rounding are unchanged. A local test compared the two F11 paths with the same eight expert matrices expanded losslessly to BF16 before timing. Each shape ran 20 alternating rounds per layer on layers 39, 19 and 0. The following are median paired GPU time ratios. The BF16 comparison includes the different memory traffic and excludes expansion cost.

| Columns | F11 / expanded BF16, gate/up | F11 / expanded BF16, down | Generic / specialized F11, down |
|---:|---:|---:|---:|
| 2 | 0.95 | 1.38 | 1.005 |
| 4 | 1.05 | 1.49 | 1.011 |
| 6 | 1.21 | 1.52 | 1.009 |
| 8 | 1.28 | 1.43 | 1.033 |
| 12 | 1.35 | 1.31 | 1.030 |
| 24 | 1.21 | 1.16 | 1.019 |
| 32 | 1.19 | 1.12 | 1.027 |

Keeping only inputs in threadgroup memory or computing several columns directly in registers slowed the four- and eight-column projections. Reusing exception windows, replacing prefix sums with popcount, and double buffering did not give consistent wins. The implementation keeps the original decoder and transposed tiles.

The device tests compare raw FP32 and rounded BF16 against single-column Metal calls for eight widths and seven projection cases. A one-bit change to the FP32 store alone failed all 56 checks. Repeated-input tests exercise direct reads after a full tile with tails of 5, 9, 17 and 25 columns. Every measured grouped run checked the ten BF16 regions and the ranked IDs and FP32 weights against its control.

#### Paired grouped runs

The local harness alternated shader order by layer and pass. Each dispatcher first ran its own single-column reference and grouped warm-up. Each row below uses the same 400 inputs split into batches at the given width with four pairs per layer. The times are means in ms per real input summed over all 40 layers. The last columns give medians of the 160 individual old/new ratios.

| Batch | Old wall | New wall | Old GPU | New GPU | Wall median | GPU median |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.0432 | 2.9234 | 2.5395 | 2.4210 | 1.032× | 1.042× |
| 128 | 2.1291 | 2.0474 | 1.8028 | 1.7237 | 1.040× | 1.049× |
| 400 | 1.5796 | 1.4999 | 1.3419 | 1.2622 | 1.056× | 1.064× |

Two additional sessions of six pairs per layer at full width swapped dispatcher creation order. On mixed, the paired median wall ratios were 1.057× and 1.053×, with GPU ratios of 1.065× and 1.063×. The second session had zero paging and went from 1.5947 to 1.5194 ms wall and 1.3655 to 1.2897 ms GPU. The candidate won 215 of 240 wall pairs and 214 GPU pairs. The first session saw 3,832 system swap-ins and large spikes. Its ratio of GPU totals was 1.264×, far above the typical paired gain. On hit the median wall ratios were 1.010× and 1.006×. With intermediate widths active on both sides, specializing the F11 single-segment path alone yielded a median GPU ratio of 1.009× in each mixed session.

These are exploratory timings. Other benchmarks ran on this machine, wall time varied across runs, and thermal state reached `fair`. All pairs contribute to the statistics. The paired harness is a local diagnostic. The repository's independent runs below use the standard validator.

#### Single-column comparison and the 10× target

The following two-order runs used the final shader and the same single-column control in each process. Times are in ms per input across 40 MoE layers.

| Trace | Batch | Single wall | Grouped wall | Wall speedup | Single GPU | Grouped GPU | GPU speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 32 | 8.6624 | 2.9174 | 2.97× | 7.7878 | 2.3493 | 3.31× |
| Mixed | 128 | 8.6624 | 2.1156 | 4.09× | 7.7878 | 1.7307 | 4.50× |
| Mixed | 400 | 8.6624 | 1.5631 | 5.54× | 7.7878 | 1.3199 | 5.90× |
| Hit | 320 | 8.1623 | 1.1126 | 7.34× | 7.3097 | 0.9618 | 7.60× |

Both runs had zero swap events and less than 2.5% spread between orders. Thermal state was `fair`. In the next round the mixed full batch had 6.76% GPU spread and 5.66× wall speedup. Hit reached 7.33× wall. Repeating only the full batches in reverse trace order yielded 7.15× wall on hit and 5.39× on mixed. The latter used 1.4925 ms wall and 1.2640 ms GPU against an 8.0506 ms wall control. GPU time alone exceeded the 0.8051 ms wall budget. Both later mixed sessions counted four swap-ins each. No session passed `--require-10x`. All 300,800 timed grouped rows across the three rounds passed, and all 80 layer hashes matched the prior control.

Run the following after generating the two traces as above. The validator reconstructs the rounded widths and counters separately for `phase3_grouped_v1` (older shader) and `phase3_grouped_v2` (new shader). A tile limit of 32 allows all widths. Use the existing `GROUPED_KERNELS` override to compare a saved older shader. The strict check at the end is expected to fail on these measurements.

```sh
make -C stbl/metal/compute test-chain test-throughput-metal
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS="32 128 400" GROUPED_REPORT="$work/tails-mixed.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS=320 GROUPED_REPORT="$work/tails-hit.json"
python3 -B tests/metal/cache/check_grouped.py "$work/tails-mixed.json" "$work/miss.rtrc" --require-10x
```

### Reusing F11 results across tiles

The experimental grouped path can now share one decoded matrix across consecutive 32-column tiles of the same expert. In [moe_batch.cpp](../../stbl/models/qwen4_moe/metal/moe_batch.cpp) a run starts at three full tiles and ends at 16. A rounded 25–31 column tail can contribute one tile. Smaller tails, short runs, smaller tile limits, BF16 matrices and older shaders keep the previous schedule. Logical tiles, padding and the rank-to-row map stay the same.

The first dispatch decodes the F11 matrix once and interleaves both the original BF16 weights and the inputs in groups of eight at each K. The second dispatch reads that layout directly. Each SIMD group computes eight rows by eight columns using the same 32 independent FP32 FMA chains, butterfly and round-to-nearest-even conversion as the previous shader. The encoder orders these dispatches with a buffer barrier. It checks the binding token at commit, tracks the scratch as writable and orders each reuse of the same scratch. No decoded content survives as a cache entry across projections, experts, submissions or slot replacement. A workspace retains at most 6 MiB of additional capacity for the panels. A short-only workload never allocates them.

#### How often can the decode be shared?

The following are counts for one pass over the two synthetic traces. A matrix pass here means one logical decode of a routed gate/up matrix and one of the corresponding down matrix. Counts come from reconstructing the schedules from the ranked IDs. They do not measure external memory traffic. Each run pays two extra packing dispatches and leaves the ordinary eight-slot batches.

| Trace and batch | Real expert rows in runs | Runs | Logical tiles in runs | Matrix passes before → after | Total dispatches before → after |
|---|---:|---:|---:|---:|---:|
| Mixed 32 | 0 / 128,000 | 0 | 0 | 35,003 → 35,003 | 16,936 → 16,936 |
| Mixed 128 | 8,049 / 128,000 | 86 | 258 | 20,846 → 20,674 | 7,568 → 7,780 |
| Mixed 400 | 36,590 / 128,000 | 238 | 1,153 | 10,736 → 9,821 | 3,454 → 4,120 |
| Hit 320 | 102,400 / 102,400 | 320 | 3,200 | 3,200 → 320 | 1,240 → 1,720 |

On mixed 400 the 9,040 distinct layer/expert pairs impose a floor on whole-matrix decode counts within this batch. Even perfect reuse would remove only 1,696 of 10,736 passes. The new schedule removes 915, with 28.6% of real assignments in runs. Hit 320 removes 90% of the decodes. Every output still needs all of its original multiplications.

#### Alternatives measured on the device

An exploratory projection test on layer 19 used eight 32-column tiles, independent inputs and the same resident F11 matrices in each comparison. It checked raw FP32 and BF16 results against independent single-column projections before timing and the BF16 results again after timing. The ratios below are medians of paired baseline GPU time divided by candidate GPU time. Expansion, packing and buffer barriers are included. Both kernels in the packed prototypes ran inside every timed iteration.

| Variant | Tiles per expert | Gate/up | Down |
|---|---:|---:|---:|
| Merge pairs in a 512-thread workgroup, stage 128 K values and BF16 inputs | 2 | 0.74× | 0.81× |
| Expand to row-major BF16 | 2 | 0.94× | 0.89× |
| Expand to row-major BF16 | 8 | 1.03× | 1.01× |
| Interleave eight rows and columns | 2 | 1.01× | 1.06× |
| Interleave eight rows and columns | 4 | 1.13× | 1.10× |
| Interleave eight rows and columns | 8 | 1.19× | 1.17× |
| Interleave eight, unroll the K loop twice | 8 | 1.19× | 1.27× |

The first row used ten rounds, the last used sixteen, and the middle rows used fourteen. The threshold of three tiles is a scheduling choice between the two- and four-tile measurements. The grouped measurements include the costs of dispatching a separate run per expert and reusing one scratch allocation.

#### Paired comparison against the preceding grouped shader

The paired diagnostic used the same checkout, the production checkpoint, warmed resident slots, distinct inputs and the 40-layer traces above. Both sides ran the single-column oracle and checked every real row on every invocation. The old shader kept the 6/12/24 tails and single-segment down specialization. The first session alternated order by layer and pass, with four pairs per layer. The second reversed dispatcher creation order and used six pairs per layer. Times are arithmetic means in ms per input over 40 MoE sublayers. Speedups in the last two columns are medians of within-pair ratios.

| Trace | Pairs | Old wall | New wall | Old GPU | New GPU | Wall ratio | GPU ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed 400 | 160 | 1.5365 | 1.4795 | 1.3089 | 1.2552 | 1.033× | 1.039× |
| Mixed 400 | 240 | 1.5336 | 1.4781 | 1.2994 | 1.2481 | 1.036× | 1.040× |
| Hit 320 | 160 | 1.1512 | 0.9403 | 1.0266 | 0.8150 | 1.239× | 1.281× |
| Hit 320 | 240 | 1.1684 | 0.9362 | 1.0264 | 0.7989 | 1.252× | 1.287× |

All four runs used AC power with nominal thermal state at the endpoints. The second mixed run counted 16 system swap-ins and no swap-outs. Its ratio of wall totals was 1.038× both across all layers and on the 39 layers without paging or pressure in timed pairs. The other three runs recorded zero swap events. All observations are included. Pooling the ten pairs within each layer, all 40 layer medians improved on each trace for both metrics. Resampling these 40 layers with replacement 10,000 times gave central 95% ranges of 1.030–1.041× for the median mixed wall ratio and 1.237–1.259× for hit. This measures sensitivity to layer composition on this device and workload.

#### Live selection and independent controls

A separate paired diagnostic selected routes on each input from the actual router weights at layers 0, 19 and 39. The inputs were still synthetic independent vectors. Each batch used two submissions, with host selection between them. Both variants checked nine BF16 regions, the ranked IDs and FP32 route weights against single-column projections. The extra pre-combine routed sum is available only in traced replay. Each size had eight pairs per layer with nominal thermals and no observed swap activity.

| Inputs | Tiles in runs / total | Mean wall per input per layer, µs | Mean GPU per input per layer, µs | Median wall ratio | Median GPU ratio | Wall wins |
|---|---:|---:|---:|---:|---:|---:|
| 400 | 23 / 809 | 39.384 → 39.197 | 34.267 → 34.016 | 1.029× | 1.018× | 17 / 24 |
| 2,048 | 823 / 1,928 | 30.571 → 27.476 | 28.000 → 25.345 | 1.123× | 1.117× | 23 / 24 |

At 400 the ratio of wall totals was only 1.005× and layer zero regressed slightly in mean time. The larger batch supplied more repeated tiles. Neither measurement establishes a gain for a single autoregressive stream.

The following are separate standard benchmark runs on the M5 Pro. Each compares the new grouped schedule to the single-column control in the same process. Times are ms per independent input summed over 40 MoE sublayers. The extension retained the original 320 hit routes and appended the first 192 of them with fresh input vectors. It probes the maximum 16-tile run. The first extension run also tested two 256-input batches on the same 512 records, yielding 9.07× wall and 9.61× GPU.

| Trace | Passes | Single wall | Grouped wall | Wall ratio | Single GPU | Grouped GPU | GPU ratio | System swap in/out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed 400 sweep | 2 | 8.6438 | 1.5370 | 5.62× | 7.7482 | 1.2996 | 5.96× | 542 / 0 |
| Mixed 400 repeat | 2 | 8.6901 | 1.4952 | 5.81× | 7.7774 | 1.2572 | 6.19× | 0 / 0 |
| Hit 320 sweep | 2 | 8.2388 | 0.9071 | 9.08× | 7.3943 | 0.7710 | 9.59× | 0 / 0 |
| Hit 320 repeat | 2 | 8.8362 | 0.9664 | 9.14× | 7.9318 | 0.8287 | 9.57× | 8 / 0 |
| Hit 512 extension | 2 | 8.8711 | 0.9030 | 9.82× | 7.9376 | 0.7926 | 10.015× | 0 / 0 |
| Hit 512 repeat | 4 | 9.2712 | 1.0053 | 9.22× | 8.4054 | 0.8981 | 9.36× | 4 / 1,324 |
| Hit 512 second repeat | 4 | 9.0155 | 0.9256 | 9.74× | 8.1549 | 0.8152 | 10.004× | 4 / 0 |

**No run passed the strict 10× gate.** The clean 512-input run reached 9.635× wall and 9.797× GPU in forward order and 10.019× wall and 10.243× GPU in reverse order. Both metrics must pass in every order. In the last four-pass repeat the individual wall ratios ranged from 9.70× to 9.84×. The clean mixed repeat would need 0.8690 ms wall. GPU time alone took 1.2572 ms. The clean 320 hit run had 0.1361 ms outside GPU time and needed 0.0832 ms less wall time. Several other jobs used the machine during this work. The main measurements used the project's exclusive Metal benchmark lock. Compare methods within a session since the reference timings also changed.

The seven standard reports checked 476,160 timed grouped inputs across all sizes, orders and layers, including smaller batches in the sweeps. Every checked region matched. Each of the 80 original layer hashes matched the previous controls, and the extension hashes agreed across all three runs. Device tests also compare raw FP32 and BF16 bits for 96, 320 and 512 columns on both F11 projections with global and bounded exceptions. They check non-dense strides, sentinels, overlapping and short scratch, invalid widths and a 601-input live batch split across two runs. Mutating only the low bit of the FP32 store failed all 68 projection comparisons, including the 12 new ones.

#### Reproduce the standard comparison

Use the same CKPT and work variables and the original two synthetic traces above. Reports use `phase3_grouped_v3`. The validator independently reconstructs logical tiles, panel runs, ordinary batches and all dispatches. A saved v2 shader remains usable via `GROUPED_KERNELS`. A strict check exits unsuccessfully on the reported results.

```sh
make -C stbl/metal/compute test-host test-chain test-throughput-metal test-metal
make -C stbl/metal/cache check-phase3 check-probe
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS="32 128 400" GROUPED_REPORT="$work/panels-mixed.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS="64 128 320" GROUPED_REPORT="$work/panels-hit.json"
python3 -B tests/metal/cache/check_grouped.py "$work/panels-mixed.json" "$work/miss.rtrc" --require-10x
```

### Low-reuse experts and dispatch packing on M5 Pro

The v4 schedule starts from the preceding v3 shader (`634325c11e6e5fec78c4001c14f00a828064df88d5225d8e173cfeec5b430e57`). The new shader is `aa7c14a1b9ad9708983b08a02e7770f8ca1b2511a964493f8c5f9a2a6be7635c`. The workloads, layer count, single-column control and checkpoint are unchanged. All results here are for independent resident MoE inputs. In particular the timings exclude fetching weights, attention, residuals and sampling.

[The scheduler](../../stbl/models/qwen4_moe/metal/moe_batch.cpp) now assigns contiguous physical rows in descending tile width before copying inputs. A stable sort preserves order within a width. The rank map still selects the correct outputs in the original order. A multi-column dispatch can carry 32 equal-width expert tiles. Singletons use the previous eight-slot kernel, including live tails that formerly rounded to two columns. A long F11 run still uses one scratch allocation per workspace. The BF16 router and shared gate/up and down projections reuse this allocation for groups of 9–16 full input tiles. Each such group takes one pack and one product. The four-row shared gate retains the previous path. Scratch remains bounded at 6 MiB. Traced replay now runs the same parallel host selector as live batching, including the full softmax, ranking and finite checks. It discards the computed routes after validation and retains the recorded routes for execution.

[The shader](../../stbl/metal/compute/throughput.metal) stages input tiles in their original 16-bit representation and widens with `float4(as_type<bfloat4>(x))` at use. This halves the input tile's threadgroup footprint. F11 weight staging stays FP32. The interleaved panel product also uses the native widening operation. The 32 FP32 FMA chains, their operand order, reduction tree, BF16 rounding and exception bytes stay unchanged. Older shaders still accept the eight-slot descriptor table. The dispatcher checks every slot for binding lifetime, bounds and overlapping writes.

#### How much work is small?

These are one-pass counts over all 40 layers of the same mixed trace. The number of useful assignments is 128,000 at every batch size. Counts include all dispatches, including shared work. Both versions execute the same number of logical tiles and padded rows on traced workloads.

| Batch | Tiles of width 1–8 / total | Assignments in those tiles | v3 dispatches | v4 dispatches |
|---:|---:|---:|---:|---:|
| 32 | 31,934 / 35,003 | 84,591 | 16,936 | 14,074 |
| 128 | 16,804 / 20,846 | 52,057 | 7,780 | 5,288 |
| 400 | 5,860 / 10,736 | 22,979 | 4,120 | 2,472 |

The mixed 400 dispatch count fell by 40%. The preceding 9,821 logical matrix passes are all still necessary under this schedule. The hit 320 trace has no small tiles and still takes 1,720 dispatches. Its speedup measures other changes, principally widening in the panel product and parallel host selection.

#### Projection and scheduling experiments

A local projection harness used eight independent F11 experts and 14 rounds at each of layers 0, 19 and 39. The old and new kernels ran in alternating order. Each shape checked raw FP32 and BF16 against single-column Metal projections before timing and BF16 again after timing. Median paired GPU ratios for the smaller input staging and native widening follow. Width one uses the same shader on both sides.

| Width | Gate/up | Down |
|---:|---:|---:|
| 1 | 1.000× | 0.997× |
| 2 | 1.013× | 1.021× |
| 4 | 1.016× | 1.056× |
| 6 | 1.016× | 1.034× |
| 8 | 1.015× | 0.998× |
| 12 | 0.999× | 1.005× |
| 16 | 1.016× | 1.009× |
| 24 | 1.021× | 0.979× |
| 32 | 1.036× | 1.004× |

In separate layer-19 tests, a register-only transpose at width eight delivered 0.66× gate/up and 0.67× down. Packing transposed inputs in a separate GPU pass delivered 0.88× for both. The latter paid the pack and barriers inside each timed iteration. In six-layer replay screens, widening the dispatch table alone yielded 1.005× wall and 0.996× GPU on mixed. Packing four full F11 experts at once used four times the scratch and slowed hit to 0.981× wall. In eight-layer mixed screens, the combined candidate with a GPU row copy reached 1.146× wall and 1.072× GPU. The same candidate with the existing parallel CPU copy reached 1.146× wall and 1.082× GPU. The implementation retains that CPU copy. Nine additional specializations for widths below 16 gave 1.013× wall over the smaller-width implementation in a separate screen. They were left out to avoid 18 extra pipelines across the two formats.

#### Same-process comparisons

The local A/B harness links the previous grouped host routine under a different name. Each version uses its matching shader, its own single-column oracle and a warmed resident set. Invocation order alternates by layer and pass. Both versions check all ten BF16 regions and ranked IDs and FP32 route weights after every timed call. The reverse sessions also swap dispatcher creation order. The ratios below are medians of individual old/new pairs. A win counts a lower elapsed time for v4. All samples are retained.

| Trace | Batch | Pairs | Wall ratio | GPU ratio | Wall wins | GPU wins | System swap in/out |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 32 | 160 | 1.029× | 1.017× | 105 | 95 | 4 / 0 |
| Mixed | 128 | 160 | 1.091× | 1.041× | 141 | 118 | 0 / 0 |
| Mixed | 400 | 160 | 1.144× | 1.080× | 155 | 135 | 0 / 1,040 |
| Mixed reverse | 400 | 240 | 1.132× | 1.080× | 228 | 211 | 15 / 20 |
| Hit | 320 | 160 | 1.185× | 1.163× | 156 | 154 | 0 / 0 |
| Hit reverse | 320 | 240 | 1.186× | 1.165× | 231 | 227 | 0 / 0 |

All six sessions reported `fair` thermal state at both endpoints. The smallest batch showed little gain. Its GPU totals went from 2.576 to 2.590 ms per input across the 40 layers. On mixed 400 the wall ratios of totals were 1.457× and 0.957×. One 676 ms control call in the first session and two 372 and 266 ms candidate calls in the reverse session dominate the difference. Those three calls spent only 14–21 ms on GPU. The GPU ratios of totals were 1.093× and 1.085×. Across the ten pairs per layer, all 40 layer medians improved on each full trace for both metrics. The median of those layer medians was 1.136× wall and 1.081× GPU on mixed and 1.185× wall and 1.164× GPU on hit. Resampling the 40 layers with replacement 10,000 times yielded central 95% ranges of 1.132–1.141× and 1.180–1.192× for the respective wall medians. This describes layer sensitivity and does not bound latency spikes.

The live diagnostic on layers 0, 19 and 39 used the real router with independent synthetic vectors, two submissions and eight pairs per layer. All nine available BF16 regions, IDs and FP32 weights matched single-column runs. No swaps were observed. At 400 inputs, 63 singleton padding rows disappeared across the three layers and dispatches fell from 281 to 149. Median paired speedups were 1.102× wall and 1.068× GPU. At 2,048 they were 1.138× and 1.114×, with 1,029 dispatches reduced to 837. Layer 39 at 2,048 regressed in mean wall time from 25.11 to 25.21 µs per input despite winning six of eight pairs.

#### Comparison with single-column Metal

The following independent runs used the standard benchmark, its original rank-batched control and the unmodified 10× criteria. Each row reports ms per real input across 40 sublayers. The two sweeps also timed 32 and 128 on mixed and 64 and 128 on hit. Both four-pass repeats measured only the full batch and the control. Two further two-pass sessions checked hit stability after the four-pass repeat exceeded the spread threshold. A final pair used the repository make target to check reproduction. All eight sessions are included.

| Trace | Passes | Single wall → grouped | Wall ratio | Single GPU → grouped | GPU ratio | Strict 10× |
|---|---:|---:|---:|---:|---:|---|
| Mixed 400 sweep | 2 | 9.2072 → 1.3710 | 6.72× | 8.1731 → 1.2117 | 6.75× | Fail |
| Mixed 400 repeat | 4 | 8.8828 → 1.3562 | 6.55× | 7.9496 → 1.1949 | 6.65× | Fail |
| Hit 320 sweep | 2 | 8.7744 → 0.7726 | 11.36× | 7.8654 → 0.6695 | 11.75× | Fail |
| Hit 320 repeat | 4 | 8.9556 → 0.7840 | 11.42× | 8.0405 → 0.6787 | 11.85× | Fail |
| Hit 320 confirmation A | 2 | 9.5437 → 0.8105 | 11.77× | 8.6561 → 0.7094 | 12.20× | Fail |
| Hit 320 confirmation B | 2 | 8.9493 → 0.7822 | 11.44× | 8.0225 → 0.6795 | 11.81× | Fail |
| Hit 320 make target | 2 | 8.9455 → 0.8042 | 11.12× | 8.0277 → 0.7039 | 11.40× | **Pass** |
| Mixed 400 make target | 2 | 8.9420 → 1.4071 | 6.35× | 8.0347 → 1.2519 | 6.42× | Fail |

The validator requires 10× wall and GPU in every order, at most 5% spread for every timing cell, nominal thermal state, AC power, normal pressure and zero swap events. Both sweeps reported `fair` thermal state. Hit's control also had 8.12% GPU spread. The mixed repeat went from `nominal` to `fair`. The hit repeat stayed nominal without swap, with individual ratios of 11.01–11.78× wall and 11.41–12.36× GPU. Its grouped spreads of 5.46% wall and 6.97% GPU failed the stability check.

Confirmation A had minimum ratios of 11.37× wall and 11.88× GPU, a maximum spread of 5.25%, thermal states `fair` and `fair`, and 0/0 system swap-ins/outs. Confirmation B had minimum ratios of 11.39× wall and 11.79× GPU, a maximum spread of 1.37%, thermal states `nominal` and `nominal`, and 28/0 system swap-ins/outs.

**One of five hit sessions passed the strict 10× gate. All three mixed sessions failed.** The passing hit run measured 11.10× and 11.15× wall, 11.38× and 11.43× GPU. Maximum spread was 1.26%, thermal state stayed nominal and there were no swap events. The mixed make run had four swap-ins. The hit result depends on the same eight experts serving every input. It does not establish repeatable 10× under mixed routing.

On the mixed repeat, the wall budget for 10× was 0.8883 ms. GPU execution alone took 1.1949 ms. Even eliminating all host time requires a further 25.7% reduction in GPU time to meet that wall budget. Meeting the GPU target itself requires 0.7950 ms, a 33.5% reduction. Combining dispatches does little for the cost of streaming and decoding thousands of different matrices.

All 396,800 new timed grouped rows in the eight standard sessions matched their controls, including the smaller batches. All 80 layer hashes matched v3. A standalone device check widened every one of the 65,536 BF16 patterns and compared the resulting FP32 bits with the original left shift. It found zero differences. The resident verification checked 120 matrices and 2,976 multi-column slices with zero raw FP32 or BF16 differences. The separate experimental GPU route check on 48 groups reported no ID changes and a maximum route-weight difference of 3 FP32 ULP. The grouped path here uses host selection and checks route weights bitwise. The device regression suite covers strided panel inputs, scratch canaries, the last of 32 slots, overlapping writes and a refused 33rd slot. Flipping only the least significant FP32 bit in the multi-column store failed all 92 comparisons.

#### Reproduce v4

Set `CKPT` and `work` and generate the same two traces as above. Use two passes to reproduce the make runs and four for the repeats. The final check is expected to reject the mixed result. The project benchmark lock serializes measurement processes. Supply a saved v3 shader with `GROUPED_KERNELS` for the previous GPU schedule. The current host selector runs in parallel even with an older shader. The paired measurements above also restore the previous host routine.

```sh
make -C stbl/metal/compute test-host test-chain test-throughput-metal test-metal
make -C stbl/metal/compute test-resident CKPT="$CKPT"
make -C stbl/metal/cache check-phase3 check-probe
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS=320 GROUPED_REPORT="$work/v4-hit.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS=400 GROUPED_REPORT="$work/v4-mixed.json"
python3 -B tests/metal/cache/check_grouped.py "$work/v4-hit.json" "$work/hit.rtrc" --require-10x
python3 -B tests/metal/cache/check_grouped.py "$work/v4-mixed.json" "$work/miss.rtrc" --require-10x
```

### Low-reuse F11 reads and decoding on M5 Pro

The [shader](../../stbl/metal/compute/throughput.metal) changed from `aa7c14a1b9ad9708983b08a02e7770f8ca1b2511a964493f8c5f9a2a6be7635c` to `894b896ef43899659dac8bba88a7dea7f171c70d69001104575e9d8e81eaef54`. Both use the same v4 schedule, 40-layer checkpoint, synthetic inputs and recorded routes. As above, timings cover resident MoE execution only. A fresh two-pass run of the old shader on mixed 400 measured 1.3375 ms wall and 1.1819 ms GPU per input, or 6.63× and 6.75× against its own single-column control.

#### Where the time went

A local instrumented build split the old grouped submission at projection boundaries. It executed the entire sublayer in order and checked the results against the serial path. Each layer ran one warm-up and four measured passes. Each pass retained all 2,472 dispatches across the 40 layers. The counts below include the F11 payload and 16-byte row records for both matrices of each expert. They exclude exception lists, activations and temporary storage. These are logical byte counts. Caches and transaction sizes affect actual traffic.

| Tile width | Matrix pairs read | Logical GB | Gate/up GPU ms | Down GPU ms | Share of split GPU time |
|---|---:|---:|---:|---:|---:|
| 1 | 1,010 | 4.42 | 0.0298 | 0.0170 | 3.72% |
| 2–8 | 4,850 | 21.22 | 0.2271 | 0.1160 | 27.29% |
| 9 and up, including panels | 3,961 | 17.33 | 0.4700 | 0.2549 | 57.65% |

The remaining 11.34% went to shared work, activation and gather. Splitting the submissions raised GPU time to 1.2575 ms per input. Applying the measured 31.01% small-tile share to the unsplit 1.1819 ms gives an optimistic 0.8154 ms even if all those projections were free. The old GPU budget was 0.7972 ms for 10×. This sensitivity estimate depends on the split timing. The larger projections account for most of the time despite fewer matrix reads.

#### Shader changes and checks

Each F11 K lane has 24 bytes of codes in a 704-byte segment. The new reader loads three aligned 16-bit words at a time for the current 16 weights. It reconstructs four 12-bit fields without selecting between four different layouts. Both the multi-column projection and the panel packer use this reader. The total encoded bytes are unchanged. The FP32 decoder now shifts each raw byte into the high position and uses an arithmetic right shift and a mask to recover sign and mantissa together. This also applies to the single-column control. The block format, exception cursor, BF16 values, FP32 FMA chains, reduction order, rounding, scratch sizes and dispatch schedule are unchanged.

The [device test](../../tests/metal/compute/test_sublayer.cpp) projects a 512-column identity through a constructed matrix. Every block position covers all 4,096 possible four-code combinations. All 262,144 individual weights matched their original BF16 and widened FP32 bits. Swapping two code fields, clearing the sign or flipping only the lowest bit of the FP32 store each failed this test. A separate device check of the shader's decoder covered 1,048,576 quartets and every BF16 bit pattern, including nonfinite values. All 4,194,304 FP32 words and cursor increments matched the integer oracle.

The first two resident checks stopped during preload with 556 swap-outs and four swap-ins respectively. The third passed without swapping. It verified 120 real W-layout matrices and 2,976 fixed-route slices with zero BF16 or FP32 differences. The separate experimental GPU selector retained the same IDs with a maximum weight difference of 3 ULP over 48 groups. Grouped execution uses host selection and compares the route weights bitwise.

#### Isolated projections

A diagnostic projected 32 distinct checkpoint experts on layers 0, 19 and 39. Each shape ran 12 rounds per layer, reversing order every round. The first screen changed one part of the multi-column shader at a time. A second run used the exact final shader. Each entry gives median paired old/new GPU time for **gate/up / down**. The width-one control in the first screen retained both original operations. Each shape passed raw FP32 and BF16 comparisons against the old single-column projections before timing and BF16 checks after each timed sample.

| Width | Six-byte reads only | Sign extension only | Final shader |
|---:|---:|---:|---:|
| 1 | 0.997 / 1.001 | 0.998 / 1.006 | 1.014 / 1.031 |
| 2 | 1.042 / 1.032 | 1.054 / 1.044 | 1.058 / 1.069 |
| 4 | 1.052 / 1.051 | 1.045 / 1.058 | 1.093 / 1.096 |
| 6 | 1.035 / 1.039 | 1.032 / 1.032 | 1.071 / 1.041 |
| 8 | 1.024 / 1.051 | 1.033 / 1.030 | 1.018 / 1.029 |
| 12 | 1.014 / 1.044 | 1.028 / 1.024 | 1.031 / 1.059 |
| 16 | 1.031 / 1.020 | 1.004 / 1.023 | 1.028 / 1.024 |
| 24 | 1.029 / 1.045 | 1.006 / 1.045 | 1.005 / 1.029 |
| 32 | 1.023 / 1.027 | 1.010 / 1.031 | 1.020 / 1.036 |

Working set changed the comparison with pre-expanded BF16. For two-column gate/up the old F11 time divided by expanded BF16 time was 1.942 with the same matrix in all eight slots, 0.933 with eight distinct matrices and 0.901 with 32. The corresponding down ratios were 1.895, 1.360 and 0.948. On layer 19 alone the initial 32-matrix gate/up screen measured 1.515. The three-layer rerun did not reproduce that advantage. This comparison excludes expansion, changes the bytes read and includes cache effects. No extra decoded copy is retained.

Other layer-19 screens tested reloading the exception window only on cursor movement, patching exceptional exponents individually, changing the prefix calculation, rotating the code stream and prefetching raw vectors. At width four, conditional window reloads measured 0.946× gate/up, individual repairs 0.820× and prefetch with unrolling 0.656×. These variants were discarded.

#### Same-process comparison with the previous grouped shader

Every layer ran a serial reference and a warm-up for each shader. Execution order alternated by layer and pass. The second session reversed dispatcher creation order. Small batches used the same 400 inputs in slices. Each layer had eight pairs for batches 32 and 128, and ten pairs for the full batches. Medians are over the 40 within-layer medians. Totals divide all old durations by all new durations. Wins count improved layer medians out of 40. Swap counts are system-wide in/out in each session. No samples were discarded.

| Workload | Pairs | Wall median | Wall totals | Wall wins | GPU median | GPU totals | GPU wins | Swap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mixed 32 | 320 | 1.035× | 1.012× | 38 | 1.045× | 1.013× | 38 | 4/0 and 28/0 |
| Mixed 128 | 320 | 1.036× | 1.034× | 40 | 1.041× | 1.040× | 40 | 0/0 and 28/0 |
| Mixed 400 | 400 | 1.028× | 1.029× | 37 | 1.030× | 1.031× | 39 | 0/0 and 4/368 |
| Hit 320 | 400 | 1.000× | 0.999× | 20 | 1.000× | 1.000× | 24 | 0/0 and 0/0 |

Mixed 400 improved from 1.3615 to 1.3236 ms wall and 1.2032 to 1.1665 ms GPU per input across 40 layers. Resampling layers 10,000 times gave central 95% ranges of 1.022–1.035× wall and 1.028–1.035× GPU for the median. This measures sensitivity to layer selection. The first mixed 32 session regressed in GPU totals (0.985×), then improved in reverse order (1.051×).

The live-router diagnostic on layers 0, 19 and 39 used synthetic inputs with real router weights and eight pairs per layer. At 400 and 2,048 inputs, median paired wall ratios were 1.013× and 1.012×. Mean wall time per position per layer **rose** from 38.00 to 39.29 µs and 25.21 to 26.70 µs respectively. The two sessions recorded zero and 24 swap-ins. All outputs matched. These results do not establish a live throughput improvement.

#### Standard 10× gate

All six runs use the unchanged single-column versus grouped comparison and validator. Times are ms per input across 40 layers. The sweeps additionally timed batches 32 and 128 on mixed, 64 and 128 on hit. The four-pass repeats and the default make target timed only the full batch and the control.

| Trace and run | Passes | Single wall → grouped | Wall ratio | Single GPU → grouped | GPU ratio | Swap in / out | Strict 10× |
|---|---:|---:|---:|---:|---:|---:|---|
| Mixed 400 sweep | 2 | 8.7652 → 1.3079 | 6.70× | 7.8381 → 1.1523 | 6.80× | 4 / 0 | Fail |
| Mixed 400 repeat | 4 | 8.5224 → 1.2813 | 6.65× | 7.6592 → 1.1235 | 6.82× | 0 / 0 | Fail |
| Mixed 400 make | 2 | 8.1703 → 1.2622 | 6.47× | 7.3387 → 1.1132 | 6.59× | 0 / 0 | Fail |
| Hit 320 sweep | 2 | 8.6307 → 0.8017 | 10.77× | 7.6745 → 0.6992 | 10.98× | 0 / 0 | Pass |
| Hit 320 repeat | 4 | 9.0890 → 0.7920 | 11.48× | 8.1556 → 0.6939 | 11.75× | 8 / 0 | Fail |
| Hit 320 make | 2 | 8.4526 → 0.7843 | 10.78× | 7.6223 → 0.6902 | 11.04× | 1174 / 0 | Fail |

**Mixed passed zero of three sessions. Hit passed one of three.** The passing hit sweep reached 11.02× and 10.52× wall and 11.26× and 10.71× GPU in its two orders. The hit repeat exceeded the 5% spread threshold and observed swap activity. The final hit run also observed swap activity. All six runs had nominal thermal state at both ends. The mixed make run had zero swap and at most 1.25% spread. It would need a further 34.1% GPU time reduction from 1.1132 to 0.7339 ms. High reuse showed essentially no incremental gain against the prior grouped shader.

The six candidate sessions checked 345,600 timed grouped rows, including the smaller batches. The fresh old-shader control added 32,000. Every comparison passed, including the ten BF16 regions, IDs and FP32 route weights. All 80 layer output hashes matched the previous reports.

#### Reproduce the matrix-read comparison

Use the two original synthetic traces from [the schedule comparison](#reproduce-the-schedule-comparisons) and run from the project root. The grouped commands under [Reproduce v4](#reproduce-v4) run the default two-pass make comparison with the current shader. Set `GROUPED_PASSES=4` for the repeats, or use the following commands for the sweeps. The strict command can exit unsuccessfully even when the correctness checks pass.

```sh
make -C stbl/metal/compute test-host test-chain test-throughput-metal test-metal
make -C stbl/metal/compute test-resident CKPT="$CKPT"
make -C stbl/metal/cache check-phase3 check-probe
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS="32 128 400" GROUPED_REPORT="$work/reads-mixed.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_LAYERS=40 GROUPED_PASSES=2 GROUPED_WIDTHS="64 128 320" GROUPED_REPORT="$work/reads-hit.json"
python3 -B tests/metal/cache/check_grouped.py "$work/reads-mixed.json" "$work/miss.rtrc" --require-10x
```

### Wide F11 projections and FP32 throughput on M5 Pro

This comparison starts at the previous [matrix-read shader](#low-reuse-f11-reads-and-decoding-on-m5-pro) (`894b896ef43899659dac8bba88a7dea7f171c70d69001104575e9d8e81eaef54`). The new [shader](../../stbl/metal/compute/throughput.metal) hashes to `98cfb28e58052406e75994eef9a4665f7d5a9d358b2c817dd8a15c034119f190`. Both use the same v4 dispatcher, MSL 3.2 safe math, production checkpoint and synthetic route windows. Timings cover independent inputs across 40 resident MoE sublayers. They exclude weight loading, attention, sampling and dependencies between successive tokens.

#### Where the time went

A fresh two-order mixed 400 run of the old shader took 1.2496 ms wall and 1.0952 ms GPU per input. Its own single-column control took 8.0080 and 7.1823 ms, giving 6.41× and 6.56×. The largest order spread was 0.42%, with no swap. A diagnostic split each layer into 15 submissions to time ordinary widths separately from panel runs. It preserved all 2,472 dispatches per pass and checked every output. The following sums use each layer's median of four measured passes after one warm-up. Rows include padding. One multiply-add counts as two operations. Throughput includes staging, decoding, reduction and stores.

| Ordinary width | Matrix pairs | Rows | Gate/up GPU ms | Down GPU ms | Split GPU share | Effective TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| 12 | 1,290 | 15,480 | 0.0762 | 0.0410 | 10.08% | 2.08 |
| 16 | 716 | 11,456 | 0.0491 | 0.0277 | 6.60% | 2.35 |
| 24 | 748 | 17,952 | 0.0757 | 0.0419 | 10.11% | 2.40 |
| 32 | 969 | 31,008 | 0.1335 | 0.0728 | 17.73% | 2.36 |

These projections took 0.5179 of 1.1635 split GPU ms per input. Panel runs took another 14.64%. Applying the 44.52% ordinary-wide share to the unsplit timing gives a required speedup of about 4.4× on this subset to reach 0.7182 ms GPU with everything else fixed. Using means instead of medians gives a 45.07% share and about 4.2×. Submission overhead and interactions limit this estimate.

#### Double buffering and numerical checks

For F11 widths 12, 16, 24 and 32, `gemv_mc` stores the upper 16 bits of each decoded FP32 weight. The lower 16 bits are zero by construction. Two weight tiles fit in the previous 8 KiB. The input tiles also alternate, raising total threadgroup storage from 11/12/14/16 KiB to 14/16/20/24 KiB respectively. The barrier publishing the next 128 K values also protects the previous tile until all readers finish. This halves the barrier count from 32 to 16 at K = 2,048 and from 8 to 4 at K = 512. Inputs and weights widen before FP32 FMA. All 32 independent K chains, the butterfly order, rounding, dispatches and workspace sizes stay unchanged. Smaller widths, BF16 and panel runs retain their old paths.

The [identity test](../../tests/metal/compute/test_sublayer.cpp) now exercises all four wide paths as well as width 8. Each reads all 262,144 constructed weights with every four-code combination. The final tiles at 12 and 24 wrap to the first identity columns. Both BF16 and raw FP32 matched exactly. Perturbing the second bank's K index failed at width 12, K = 128. Swapping transposed values at width 32 failed at K = 0. Flipping just the low FP32 output bit failed all 92 projection comparisons and the identity test. A separate Metal diagnostic passed the actual decoder, pack and load helpers through threadgroup storage for 4,194,304 values covering all 65,536 BF16 bit patterns, with zero FP32 or exception cursor mismatches.

#### Isolating transpose and compute costs

The local projection runner used 32 distinct active experts from each of layers 0, 19 and 39, independent synthetic vectors and reversed order on alternate rounds. Every kernel first matched the single-column F11 oracle in raw FP32 and BF16. Every timed sample checked BF16 again. Ratios are medians of matched old GPU time divided by variant time, for gate/up and down respectively. The offline variants used 12 rounds per layer. They exclude any format conversion and packing before the GPU timer. Prepacking both matrices and inputs also bypassed threadgroup storage and used a two-step unroll. These are diagnostic comparisons with different memory traffic.

| Width | Pretranspose inputs only, F11 | Expand weights to row-major BF16 | Prepack both as BF16 |
|---|---:|---:|---:|
| 12 | 0.983 / 0.992 | 1.126 / 1.154 | 1.253 / 1.333 |
| 16 | 0.942 / 0.915 | 1.146 / 1.247 | 1.303 / 1.370 |
| 24 | 0.991 / 0.998 | 1.134 / 1.112 | 1.486 / 1.428 |
| 32 | 0.975 / 1.014 | 1.142 / 1.119 | 1.569 / 1.453 |

With both operands prepacked, the 32-column gate/up projection achieved 3.67 effective TFLOP/s against 2.37 for the original kernel. Even this favorable case fell well short of the estimated requirement. A layer-19 screen also tested smaller register tiles, changes to SIMD ownership, alternate lane permutations, vectorized transposes, FMA loop orders and unroll factors. Direct strided input reads at width 32 measured 0.708× and 0.690×. A 4 by 8 register tile in an eight-row threadgroup measured 0.916× and 0.920×. The retained kernel keeps the original 4 by 12 and 8 by 8 register tiles.

The final projection comparison used 16 alternating rounds per layer, giving 48 pairs per width and projection. All three variants pay for online decoding and transposition. The retained combination improved the median in all 24 layer, width and projection combinations.

| Width | Compact weights only | Two buffers with FP32 weights | Both changes | Effective gate/up TFLOP/s | Effective down TFLOP/s |
|---|---:|---:|---:|---:|---:|
| 12 | 0.998 / 1.000 | 1.013 / 0.977 | 1.015 / 1.051 | 1.86 → 1.89 | 1.72 → 1.81 |
| 16 | 1.044 / 1.023 | 0.981 / 0.943 | 1.036 / 1.040 | 2.18 → 2.23 | 2.03 → 2.11 |
| 24 | 1.026 / 1.024 | 1.047 / 1.075 | 1.078 / 1.087 | 2.34 → 2.50 | 2.19 → 2.35 |
| 32 | 1.034 / 1.018 | 1.060 / 1.074 | 1.103 / 1.109 | 2.40 → 2.64 | 2.17 → 2.39 |

Effective rates use the median duration of each variant. The ratios use the median of per-round ratios. A repeat of the split profile attributed 43.80% of GPU time to ordinary wide tiles, 29.38% to widths 1–8 and 15.69% to panel runs. Even unchanged narrow tiles varied in absolute timing between profiles. Use the interleaved measurements below for incremental gains.

#### Paired grouped measurements

Each side warmed up separately against its own serial control. The harness alternated execution order by layer and pass and reversed dispatcher creation order in the second session. Both sessions used the same old and new shader hashes. Each mixed session processed the same 400 inputs, sliced by batch size. The median is over the 40 within-layer medians. Totals divide sums of all old times by sums of all new times. Wins count layers whose median ratio exceeded one. No measured pairs were discarded.

| Trace and batch | Pairs | Wall median | Wall totals | Wall wins | GPU median | GPU totals | GPU wins | Swap in / out by session |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mixed 32 | 320 | 1.009× | 1.010× | 39 | 1.012× | 1.013× | 40 | 269/0 and 4/0 |
| Mixed 128 | 320 | 1.017× | 1.017× | 40 | 1.021× | 1.020× | 40 | 4/0 and 0/0 |
| Mixed 400 | 400 | 1.019× | 1.024× | 30 | 1.028× | 1.027× | 36 | 0/0 and 0/0 |
| Hit 320 | 400 | 0.996× | 0.997× | 16 | 0.999× | 0.999× | 17 | 0/0 and 0/0 |

Across all 400 mixed full-batch pairs, wall time went from 1.2813 to 1.2519 ms and GPU time from 1.1334 to 1.1041 ms per input. The two sessions' GPU ratios of totals were 1.040× and 1.018×. One of the ten passes regressed to 0.969×. Resampling the 40 layers 10,000 times gave central 95% ranges of 1.007–1.032× wall and 1.021–1.031× GPU for the median. These ranges describe sensitivity to layer selection on this device. At hit 320 every routed tile belongs to a panel run. Wall time moved from 0.7551 to 0.7575 ms, with a median interval of 0.994–1.003×. The high-reuse case shows no measurable incremental gain.

A separate diagnostic used real router weights on layers 0, 19 and 39 with eight pairs per layer. These were synthetic independent inputs with two submissions and host route selection between them. All nine BF16 regions, ranked IDs and FP32 route weights matched the serial oracle. Thermal state was nominal with no swap. At 400 inputs all 24 wall pairs improved, with a median of 1.040× and a mean change from 33.39 to 31.58 µs per layer per input. At 2,048, 22 of 24 improved and the median was 1.042×. The mean fell from 26.30 to 23.29 µs, a larger effect influenced by slow control samples. The corresponding median GPU ratios were 1.040× and 1.055×. The live-selection sample covers only three MoE layers.

#### Standard acceptance

The unmodified single-column control and checker require both wall and GPU to reach 10× in every order, clean system counters, nominal thermal state and at most 5% spread on every cell. Times below are ms per independent input across the 40 sublayers. The sweeps include the smaller batches in the preceding reproduction commands. The four-pass repeats and default make runs time the full batch and control only.

| Trace and session | Passes | Single wall → grouped | Wall ratio | Single GPU → grouped | GPU ratio | Swap in / out | Strict 10× |
|---|---:|---:|---:|---:|---:|---:|---|
| Mixed 400 sweep | 2 | 7.8775 → 1.2132 | 6.49× | 7.0336 → 1.0589 | 6.64× | 4 / 0 | Fail |
| Mixed 400 repeat | 4 | 8.0900 → 1.2417 | 6.52× | 7.2212 → 1.0850 | 6.66× | 0 / 0 | Fail |
| Mixed 400 make | 2 | 7.7738 → 1.2226 | 6.36× | 6.9443 → 1.0645 | 6.52× | 0 / 0 | Fail |
| Hit 320 sweep | 2 | 7.8465 → 0.7673 | 10.23× | 6.9832 → 0.6576 | 10.62× | 4 / 0 | Fail |
| Hit 320 repeat | 4 | 7.9575 → 0.7701 | 10.33× | 7.1097 → 0.6584 | 10.80× | 0 / 0 | Pass |
| Hit 320 make | 2 | 7.7310 → 0.7645 | 10.11× | 6.8905 → 0.6511 | 10.58× | 0 / 0 | Pass |

**Mixed passed zero of three sessions. Hit passed two of three.** The first hit sweep exceeded 10× in both orders but recorded four system swap-ins. The other hit runs met the complete gate. The minimum passing wall ratio was 10.038× in the two-pass make run. All six sessions started and ended at nominal thermal state on AC. The device lock serialized measurements with other project benchmarks on this machine. System activity varied across sessions. Compare each schedule with the control in its own session.

The four-pass mixed session had at most 1.87% spread and zero swap. It needs another 33.4% reduction in GPU time, from 1.0850 to 0.7221 ms, and 34.8% in wall time, from 1.2417 to 0.8090 ms. As a sensitivity exercise, dividing the old split times for each wide projection by its measured offline prepack ratio would take the wide portion from 0.518 to about 0.365 ms. Applying that fractional reduction to the old unsplit mix yields about 0.951 ms GPU, or 7.55×. This scenario omits packing and assumes the three-layer ratios transfer to all 40 layers. This estimate serves only to assess the size of the remaining gap.

All six new-shader sessions checked a combined 345,600 timed grouped rows, including the smaller batches. The fresh old-shader control checked another 32,000. All ten BF16 regions, ranked IDs and raw FP32 route weights matched the control, including all 80 layer hashes across both traces. The first resident verification stopped on four system swap-ins during preload. An unchanged repeat with zero swap passed on 120 real W-layout matrices and 2,976 fixed-route slices with zero BF16 and FP32 diffs. The separate experimental GPU router matched the IDs over 48 groups with a maximum weight difference of 3 ULP. The grouped measurements use host selection.

#### Reproduce the wide projection comparison

Use the two original traces from [the schedule comparison](#reproduce-the-schedule-comparisons). Run the following from the repository root. For the two-pass sweeps use [the matrix-read commands](#reproduce-the-matrix-read-comparison). For a saved previous shader set `GROUPED_KERNELS` to its path relative to `stbl/metal/cache`. The strict mixed check exits unsuccessfully on these results.

```sh
make -C stbl/metal/compute test-host test-chain test-throughput-metal test-metal
make -C stbl/metal/compute test-resident CKPT="$CKPT"
make -C stbl/metal/cache check-phase3 check-probe
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_LAYERS=40 GROUPED_PASSES=4 GROUPED_WIDTHS=320 GROUPED_REPORT="$work/wide-hit.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_LAYERS=40 GROUPED_PASSES=4 GROUPED_WIDTHS=400 GROUPED_REPORT="$work/wide-mixed.json"
python3 -B tests/metal/cache/check_grouped.py "$work/wide-hit.json" "$work/hit.rtrc" --require-10x
python3 -B tests/metal/cache/check_grouped.py "$work/wide-mixed.json" "$work/miss.rtrc" --require-10x
```

### FP32 execution and low-reuse F11 projections on M5 Pro

This experiment compares the previous v4 [shader](../../stbl/metal/compute/throughput.metal) (`98cfb28e58052406e75994eef9a4665f7d5a9d358b2c817dd8a15c034119f190`) with `416f7861b99b07a1861be719e8e88e31b3a9d21a2bd1f09db52df9d54cf8a7e0`. The checkpoint, host schedule, dispatches, single-column control, MSL 3.2 safe math, F11 format and numerical criteria are unchanged. The schedule comparisons process independent synthetic inputs and recorded routes on 40 MoE sublayers with weights resident for each layer. A separate three-layer diagnostic uses live routing. Weight loading, attention, sampling and inter-token dependencies are outside the timer.

#### What limits the result

The mixed window requires 137,846 routed columns including padding across 40 layers. At two operations per FMA, routed and shared projections together perform 2.474 GFLOP per input. This counts 416 padded dense columns per layer and excludes decoding, activation, reduction and gather. At the preceding 1.0850 ms GPU result, a further 10× over grouped would require 22.80 effective TFLOP/s. The separate 10× target against that session's serial control would require 3.43 effective TFLOP/s.

A device diagnostic computed 64 FP32 accumulators per lane with 65,536 threads. It checked the full output bitwise against a scalar `std::fma` loop for every variant before timing. Each variant ran 16 rounds in alternating order. At 256 steps, four-way unrolling with operands reused in registers sustained a median 5.63 TFLOP/s. Reloading varying BF16 operands from a small working set at each step gave 4.52 TFLOP/s. This is an empirical reference for a specific loop. The projection kernels also decode weights, transpose inputs, reduce the 32 chains and write BF16 results.

Two fresh mixed controls experienced concurrent GPU work. They took 2.0064 and 2.0315 ms GPU, with 44 and 156 system swap-ins. The second split profile used one warm-up and four measured passes per layer with separate submissions for each group of widths. Summing within-layer medians, widths 1–8 took 36.25% of split GPU time, widths 12–32 took 40.53%, and panel runs took 13.66%. Splitting changes scheduling. The older quiet profile assigned these groups 29.38%, 43.80% and 15.69% respectively. Comparing absolute times between these sessions would confound the kernel change with load.

#### Changes and rejected alternatives

* For two F11 columns, each set of eight lanes computes one row. Each lane decodes four consecutive quartets, holds them in registers and updates both input columns. This removes the threadgroup transpose and all barriers on this path. The eight lanes still reduce with XOR 4, 2 and 1 followed by `(x + z) + (y + w)`.
* For six and eight columns, the existing wide F11 double buffer now stages two BF16 copies of the weights and inputs. Total threadgroup storage grows from 6 to 8 KiB. Each 128-K step uses one barrier instead of two. Four columns keep the previous staging. The ordinary 12–32 kernels and the shared and routed panel products retain their execution strategy.
* A panel prototype loaded the eight BF16 words at each K in one 16-byte vector. An isolated screen looked promising. In a four-pass 40-layer comparison, adding this to the six- and eight-column changes yielded a mixed GPU ratio of 1.021× and a hit ratio of 0.962×. Every hit pass regressed. The session had 138 and 44 swap-ins respectively. The vector change was dropped.
* The panel sweep included alternate reduction exchanges, compact weight decoding, register transposes during packing, threadgroup shapes, loop orders and unroll factors. The 128-accumulator variants at width 96 slowed both projections by more than 5×. Charging both the packing and product dispatches, the original panel time divided by separate 32-column tiles was 1.47 / 1.52 at 32, 0.99 / 1.17 at 64 and 0.89 / 0.88 at 96 (gate/up and down). These exploratory medians used 18 paired rounds on layer 19. Other GPU clients were active during this screen.

#### Panel packing and dispatch cost

After the competing decode jobs exited, 16 more paired rounds at layer 19 gave panel/ordinary time ratios of 1.133 / 1.134 at 32, 0.916 / 0.931 at 64, 0.846 / 0.860 at 96 and 0.738 / 0.762 at 320. Values below one favor panels. In another 14 rounds, four extra pack or product dispatches with barriers estimated the marginal cost on recently accessed data. At 64, packing accounted for 23.5% / 19.5% of the sum of the incremental costs. This fell to 7.5% / 6.3% at 320, where the product alone delivered 4.25 / 3.78 effective TFLOP/s. These estimates include repeat access effects.

A diagnostic host lowered the minimum from three 32-column tiles to two, with identical shaders on both sides. At mixed 400 this moved 157 more expert runs to panels and raised dispatches from 2,472 to 3,100 per 40 layers. Across six alternating passes, wall time moved from 1.2217 to 1.2231 ms per input and GPU time from 1.0735 to 1.0772 ms. Median within-layer speedups were 1.003× and 1.002×. All layer hashes matched. The session recorded 39 swap-ins. The small isolated gain at 64 did not carry through to the batch, so the threshold stays at 96.

#### Paired projections

On layers 0, 19 and 39 the diagnostic selected the first 32 active checkpoint experts by ID. Each projection matched independent single-column Metal in BF16 and raw FP32 before timing. Every timed sample checked BF16 again. The runner alternated order over 48 rounds per layer under concurrent decode and repeated 32 rounds after that workload ended. Ratios are median paired old/new GPU times. The times shown are medians in microseconds per eight matrices from the second session. Width 4 is a control.

| Width | Gate/up µs | Down µs | Gate/up and down speedup after decode ended | During decode |
|---:|---:|---:|---:|---:|
| 2 | 101.06 → 93.22 | 53.28 → 49.78 | 1.081× / 1.070× | 1.118× / 1.208× |
| 4 | 106.92 → 106.48 | 57.73 → 57.66 | 1.003× / 1.002× | 1.003× / 1.006× |
| 6 | 130.59 → 123.12 | 71.40 → 69.14 | 1.064× / 1.033× | 1.036× / 1.156× |
| 8 | 145.22 → 135.87 | 76.49 → 73.49 | 1.071× / 1.041× | 1.091× / 1.022× |

After decode ended, all 18 modified width, layer and projection combinations improved. The width 8 gate/up projection went from 1.85 to 1.98 effective TFLOP/s including decoding and staging. Applying the two-column register method to width 8 instead gave 0.652× and 0.568× in a 96-pair screen. More columns increase register pressure and repeated input reads.

The separate decode clients ran outside the measurement lock. The four-shader panel comparison under concurrent load measured 0.800× to 1.038× even between identical panel kernels on eight checkpoint experts and 72 pairs per shape. The repeat of the FMA probe after those clients exited measured 4.35 TFLOP/s with register reuse and 3.73 with loads at 256 steps and unroll four. These loop timings varied with device conditions.

#### Combined schedules

A first mixed comparison under competing load recorded 436 swap-ins and 1.004× in aggregate on GPU. The main paired comparison held the host code fixed, alternated the shader order by pass and layer, and reversed dispatcher creation in the second session. Together these runs give ten pairs per layer. For each metric, divide the old time by the new time in each pair, take a median within each layer, then take the median across layers. The ranges resample the 40 layer medians 10,000 times on one device. They quantify sensitivity to layer selection. System noise and other devices are outside these ranges.

| Workload | Wall median and central 95% range | GPU median and central 95% range | Layers faster on GPU | Aggregate wall / GPU ratio |
|---|---:|---:|---:|---:|
| Mixed 400 during decode | 1.008× [0.955, 1.057] | 1.010× [0.953, 1.063] | 22/40 | 1.005× / 1.005× |
| Mixed 400 after decode | 1.010× [1.005, 1.013] | 1.010× [1.010, 1.012] | 38/40 | 1.010× / 1.012× |
| Hit 320 control across both periods | 0.999× [0.996, 1.001] | 1.000× [0.998, 1.001] | 19/40 | 0.992× / 0.990× |

After decode ended, mixed wall time fell from 1.2304 to 1.2185 ms per input across 40 layers and GPU time from 1.0830 to 1.0699 ms. Both sessions improved in aggregate on GPU (1.007× and 1.015×). Four out of ten individual GPU passes regressed. The sessions saw 3,886 and 56 system swap-ins. Restricting each session to layers with no observed paging in the timed pairs gave 1.012× and 1.015× on GPU over 32 and 40 layers respectively. The mixed sessions during decode recorded 2,386 and 336 swap-ins. The two hit sessions recorded 142 and zero. At hit 320 all routed columns use panels, so neither changed narrow path executes.

A further check ran the real router weights on independent synthetic inputs for layers 0, 19 and 39. After decode ended, 72 pairs per batch gave the following means in µs per layer per input. All compared BF16 regions, expert IDs and raw FP32 host routing weights matched. The 2,048 case regressed slightly in aggregate, consistent in direction with the earlier 96 pairs under load (0.981× wall and 0.989× GPU). The evidence does not support a general live-routing speedup.

| Inputs | Wall µs | GPU µs | Median paired wall / GPU ratio | Swap-ins |
|---:|---:|---:|---:|---:|
| 400 | 34.261 → 34.016 | 30.438 → 30.228 | 1.005× / 1.005× | 16 |
| 2,048 | 22.807 → 22.941 | 21.348 → 21.459 | 0.987× / 0.990× | 12 |

#### Full-batch acceptance against single-column execution

Each row compares the full batch with the single-column control in the same session. Times are ms per independent input across all 40 MoE sublayers. The two sweeps also include smaller batches and overlapped other decode work at fair thermal state. All later sessions started and ended at nominal thermal state. All ran on AC with zero swap-outs. The last two-pass runs repeated the full-batch comparison after other diagnostics finished.

| Session | Passes | Wall ms | Wall ratio | GPU ms | GPU ratio | Swap-ins |
|---|---:|---:|---:|---:|---:|---:|
| Mixed 400 sweep | 2 | 14.9122 → 1.9348 | 7.71× | 14.0972 → 1.8263 | 7.72× | 36 |
| Mixed 400 repeat | 4 | 8.5879 → 1.2691 | 6.77× | 7.7731 → 1.1292 | 6.88× | 176 |
| Mixed 400 make | 2 | 8.0958 → 1.2205 | 6.63× | 7.2765 → 1.0751 | 6.77× | 4 |
| Mixed 400 final | 2 | 8.0902 → 1.2132 | 6.67× | 7.2752 → 1.0683 | 6.81× | 16 |
| Hit 320 sweep | 2 | 15.9433 → 1.0696 | 14.91× | 15.1470 → 1.0171 | 14.89× | 252 |
| Hit 320 repeat | 4 | 8.6147 → 0.7897 | 10.91× | 7.7835 → 0.6946 | 11.20× | 4 |
| Hit 320 make | 2 | 8.3168 → 0.7752 | 10.73× | 7.4097 → 0.6690 | 11.07× | 12 |
| Hit 320 final | 2 | 8.0977 → 0.7537 | 10.74× | 7.2686 → 0.6565 | 11.07× | 12 |

**None of these eight sessions passed the strict 10× gate.** All recorded swap-ins. The sweeps also exceeded 5% spread on smaller batches. Hit reached the timing ratios in both orders but already used the same panel kernels before this change. Mixed fell short in every order. In the final mixed session, reaching 10× requires a further 33.3% wall reduction to 0.8090 ms and 31.9% GPU reduction to 0.7275 ms. That would require 3.40 effective TFLOP/s across the full MoE computation, up from 2.32. A separate split profile of the new shader under load attributed 33.6% to widths 1–8, 42.9% to widths 12–32 and 14.0% to panels by mean GPU time. If these shares carried over to the unsplit batch, eliminating all panel costs would cover less than half the gap to 10×.

#### Checking both precisions

The [sublayer test](../../tests/metal/compute/test_sublayer.cpp) now projects a 512-column identity at all eight multi-column widths. Each width exposes all 262,144 constructed weights, including every four-code combination at every 32-K block. Both BF16 and the unrounded FP32 bits must match. A new mixed test fixes the ranked routes, varies the inputs and compares a 96-column panel followed by 2, 4, 5 or 8 columns to single-column expert projections. It checks the mapped gate/up and down rows and the gathered output. An earlier check using identical inputs missed a swap of two panel columns. The distinct inputs caught it.

Intentional mutations of the two-column quartet, the six-column transpose, the second bank index, the 32-column transpose and the panel product all failed the device tests. Flipping only the lowest FP32 store bit failed all 92 projection comparisons and the identity test. The existing host reference tolerances for transcendental functions and CPU/Metal subnormal differences still apply. The grouped comparisons between Metal schedules use byte equality.

A separate GPU decoder test exercised 1,048,576 quartets covering all 65,536 BF16 bit patterns, including nonfinite encodings. All 4,194,304 widened FP32 bit patterns and all exception cursor advances matched the integer oracle. This checks decoding and staging. Arithmetic on nonfinite inputs is outside this test.

The eight standard sessions checked 403,200 timed grouped rows for this shader, plus 64,000 in two fresh previous-shader controls. All ten BF16 regions, ranked expert IDs and raw FP32 route weights matched single-column execution. The layer hashes matched the previous shader across both traces. The standalone resident validation stopped at its memory guard during setup on all 16 attempts with swap activity or elevated pressure. It did not run its three correctness gates. Its outcome remains unverified.

#### Reproduce the FP32 and low-reuse comparison

Use the checkpoint and the two synthetic traces from the [schedule comparison](#reproduce-the-schedule-comparisons). Keep other GPU clients idle. Set `work` to the trace directory. Run the strict checks individually to retain both reports on failure.

```sh
make -C stbl/metal/compute test-host test-chain test-throughput-metal test-metal
make -C stbl/metal/compute test-resident CKPT="$CKPT"
make -C stbl/metal/cache check-phase3 check-probe
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_WIDTHS=400 GROUPED_LAYERS=40 GROUPED_PASSES=4 GROUPED_REPORT="$work/fma-mixed.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_WIDTHS=320 GROUPED_LAYERS=40 GROUPED_PASSES=4 GROUPED_REPORT="$work/fma-hit.json"
python3 -B tests/metal/cache/check_grouped.py "$work/fma-mixed.json" "$work/miss.rtrc" --require-10x
python3 -B tests/metal/cache/check_grouped.py "$work/fma-hit.json" "$work/hit.rtrc" --require-10x
```

### Cross-expert packing, indexed inputs and FP32 overlap on M5 Pro

This pass starts at the [previous grouped shader](#fp32-execution-and-low-reuse-f11-projections-on-m5-pro) (`416f7861b99b07a1861be719e8e88e31b3a9d21a2bd1f09db52df9d54cf8a7e0`). Timings cover resident MoE execution or isolated projections on independent synthetic inputs with real checkpoint weights. The 40-layer comparisons use the same replay windows, rank weights and single-column Metal reference as before. Layer loading, attention, sampling and dependencies in autoregressive decoding are outside the timing window.

#### Cross-expert packing

The mixed trace has 238 routed panel runs. In 127 of them only one expert has that width in its layer. In the hit trace all eight experts have the same width. A prototype issued a single pack and a single product for several equal-width experts. Each matrix has separate BF16 storage in the same scratch buffer. A second version shared the input panel among gate/up projections when their input offset and stride matched.

The table shows median ratios of GPU times across ten alternating rounds on eight distinct layer-19 experts, including online packing. The first comparison uses ordinary projections in up to 32-column tiles as the numerator and a two-expert panel implementation as the denominator. The second isolates the benefit of batching panels by comparing against one panel per expert. The third tests a larger packing batch. Each cell reports gate/up and down.

| Columns | Ordinary / two | One / two | One / eight |
|---:|---:|---:|---:|
| 8 | 0.551 / 0.594 | 1.096 / 1.048 | 0.783 / 1.020 |
| 16 | 0.687 / 0.738 | 1.071 / 1.078 | 0.895 / 1.063 |
| 24 | 0.815 / 0.834 | 1.054 / 1.079 | 0.898 / 1.052 |
| 32 | 0.912 / 0.923 | 1.049 / 1.071 | 0.915 / 1.032 |
| 64 | 1.110 / 1.111 | 1.032 / 1.044 | 0.933 / 0.995 |
| 96 | 1.203 / 1.193 | 1.027 / 1.038 | 0.941 / 1.036 |
| 160 | 1.258 / 1.222 | 1.003 / 1.019 | 0.963 / 1.033 |
| 320 | 1.346 / 1.313 | 1.008 / 1.027 | 0.981 / 1.016 |

The ordinary path won through 32 columns. The larger gate/up matrix costs 4 MiB per expert just for its decoded weights. A batch of eight at 320 columns needs 42 MiB including inputs. The down matrix costs 2 MiB, so two down panels fit in the scratch space for one gate/up panel at the same width.

With six alternating pairs on each of the first ten layers, the following schedules gave these ratios of total times. Values above one favor the prototype. A batch was capped at four experts and 1,024 columns. At width 320 this limits each batch to three experts, even with a requested batch of four. All results include the pack and product dispatches.

| Trace and minimum panel width | Dispatches before → after | GPU ratio |
|---|---:|---:|
| Mixed 96 | 618 → 554 | 0.997× |
| Mixed 64 | 618 → 606 | 1.007× |
| Mixed 32 | 618 → 758 | 0.985× |
| Mixed 24 | 618 → 958 | 0.963× |
| Hit 96 | 430 → 230 | 0.997× |

Pairing only the down panels avoids increasing scratch capacity. Over 40 layers and six pairs per layer it reduced mixed dispatches from 2,472 to 2,370. The ratio of total GPU times was 1.004× (95% layer bootstrap 0.995–1.012). Hit went from 1,720 to 1,400 dispatches at 1.002× (0.994–1.011). The sessions recorded zero and four swap-ins respectively.

#### Removing intermediate writes

The existing direct path already skips the CPU gather when every expert sees every input. On mixed 400 the host copies or zeroes 137,846 rows of 4,096 bytes. A prototype passed per-column indices to the F11 projections, including panel packing. It removed 564,617,216 bytes of logical writes per 40-layer window. This counts stores in the source code. The experiment did not measure DRAM traffic. It retained all observable intermediate outputs and the original rank order.

In the first 40-layer test the prototype took longer and the machine recorded 43,407 swap-ins and 14,446 swap-outs. After background work was reduced, a repeat with reversed shader construction order had four swap-ins, all outside the timed pairs. Across 240 pairs, wall time went from 1.2080 to 1.2134 ms per input and GPU time from 1.0611 to 1.0780 ms. The GPU ratio was 0.984× (0.978–0.990). Each threadgroup still has to fetch the relevant inputs, with an additional index lookup. The production path retains the contiguous gather.

#### Overlapping the FP32 outer product with staging

A diagnostic split of the original mixed schedule attributed 29.9% of GPU time to ordinary routed widths 1–8, 16.7% to 12–16, 27.2% to 24–32 and 15.9% to routed panels. The remaining 10.3% covered shared work, routing, activation and the final gather. These are sums of within-layer median GPU durations from four measured passes after one warmup. Splitting command buffers introduces overhead, so the shares are estimates. A separate run of the selected shader attributed 28.9% to widths 1–8, 17.6% to 12–16, 25.8% to 24–32, 16.0% to panels and 11.8% to the rest. These two split profiles were measured at different times. The paired unsplit comparisons below determine the speedup.

The [shader](../../stbl/metal/compute/throughput.metal) changes the order of work for F11 widths 24 and 32. Four SIMD groups decode weights into the next bank. Two groups at width 24 or four at width 32 transpose the next input tile. All groups compute the previous 128 K values before the publish barrier. The barrier also retires readers of the previous bank before its next overwrite. The final iteration leaves one tile to consume in bank one. No new dispatch, intermediate buffer or synchronization point is required.

Inputs and losslessly decoded weights stay in BF16 until the FP32 outer product. Each lane accumulates the same terms in the same order, and the reduction and output conversion are unchanged. With 72 alternating pairs per shape on layers 0, 19 and 39, postponing the computation alone gave 1.012× / 1.000× at 24 and 1.028× / 1.022× at 32 for gate/up and down. Splitting the staging work as well gave 1.057× / 1.024× and 1.062× / 1.046× respectively.

An independent rerun used just the two shaders on the same three layers with 16 alternating pairs per layer and 32 distinct experts per projection. The table gives median GPU time normalized to eight matrices. The useful FLOP count is twice the product of rows, K, columns and experts. Ratios are medians of paired times. The individual trials were noisy, with improvements in all three layers for gate/up and in two for down. At the unchanged widths 2–16 the median ratios ranged from 0.999× to 1.005×.

| Width | Projection | GPU µs before → after | Effective TFLOP/s | Paired ratio |
|---:|---|---:|---:|---:|
| 24 | gate/up | 291.98 → 276.43 | 2.758 → 2.913 | 1.0556× |
| 24 | down | 157.66 → 154.04 | 2.554 → 2.614 | 1.0236× |
| 32 | gate/up | 388.71 → 363.04 | 2.762 → 2.958 | 1.0640× |
| 32 | down | 206.29 → 197.35 | 2.603 → 2.720 | 1.0454× |

#### Paired grouped execution

Each comparison uses two dispatchers. Execution order alternates by layer and pass, and a second run reverses dispatcher construction. Mixed A and B each have six pairs per layer in each construction order. Hit has four. The times below are means in ms per input over all 40 layers. The ratio divides total before time by total after time. Intervals resample layers 10,000 times with replacement, keeping all rounds of a layer together. They describe layer variation within this experiment. The last column counts pairs affected by observed paging or elevated memory pressure during timing. All pairs are retained.

| Replay | Metric | Pairs | Before → after | Ratio | 95% interval | Session swaps in / out | Affected pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| Mixed A | wall | 480 | 1.2109 → 1.1934 | 1.0146× | 1.0102–1.0190 | 387 / 0 | 0 |
| Mixed A | GPU | 480 | 1.0662 → 1.0480 | 1.0174× | 1.0129–1.0220 | 387 / 0 | 0 |
| Mixed B | wall | 480 | 1.2023 → 1.1889 | 1.0112× | 1.0069–1.0154 | 8 / 0 | 1 |
| Mixed B | GPU | 480 | 1.0532 → 1.0397 | 1.0131× | 1.0088–1.0171 | 8 / 0 | 1 |
| Mixed pooled | wall | 960 | 1.2066 → 1.1912 | 1.0129× | 1.0096–1.0163 | 395 / 0 | 1 |
| Mixed pooled | GPU | 960 | 1.0597 → 1.0438 | 1.0152× | 1.0119–1.0186 | 395 / 0 | 1 |
| Hit | wall | 320 | 0.7313 → 0.7298 | 1.0020× | 0.9923–1.0123 | 0 / 0 | 0 |
| Hit | GPU | 320 | 0.6616 → 0.6612 | 1.0006× | 0.9917–1.0101 | 0 / 0 | 0 |
| Hit, shared input prototype | wall | 480 | 0.7115 → 0.7029 | 1.0122× | 1.0056–1.0189 | 8 / 0 | 0 |
| Hit, shared input prototype | GPU | 480 | 0.6483 → 0.6426 | 1.0089× | 1.0032–1.0144 | 8 / 0 | 0 |

Of the 960 mixed pairs, 959 had no recorded paging or elevated pressure during timing. Restricting the analysis to those 959 gives 1.0130× wall and 1.0153× GPU. One complete mixed run with reversed dispatcher construction had no swaps anywhere in the session. Those 240 pairs gave 1.0106× wall and 1.0127× GPU. The schedule ran 2,472 dispatches per 40 layers on both versions.

The last two rows compare the combination of panel batching and input sharing with the previous grouped path. The prototype combines up to three 320-column panels. It packs the common gate/up inputs three times per layer instead of eight, saving 250 MiB of logical writes across 40 layers. Dispatches drop from 1,720 to 920. The diagnostic allocator reserves 21 MiB for four panels, versus 5.25 MiB in the previous schedule. The prototype gained 0.9% in total GPU throughput on this favorable trace. The selected implementation keeps the original scratch size, dispatch interface and panel threshold. The prototypes are excluded from the strict gate results below.

A separate test let the router select its own experts for independent synthetic inputs with the real checkpoint. The two versions used identical ranked IDs, raw FP32 route weights and nine BF16 result regions. These 24 alternating pairs per layer on layers 0, 19 and 39 include the CPU selection and both submissions in wall time. The 400-input session recorded no swap activity. The 2,048-input session had eight swap-ins outside the timed pairs. Ratios are medians of the 72 individual pairs. Times are means in microseconds per layer per input.

| Inputs | Wall before → after | Wall ratio | GPU before → after | GPU ratio | GPU wins |
|---:|---:|---:|---:|---:|---:|
| 400 | 32.133 → 31.650 | 1.014× | 27.961 → 27.404 | 1.018× | 45/72 |
| 2,048 | 22.343 → 21.590 | 1.030× | 20.792 → 20.055 | 1.031× | 60/72 |

#### Strict 10× check against single-column execution

The controls and all subsequent acceptance sessions below started after background load was reduced. The previous shader already reached 10× on the hit trace. Hit uses the existing long panels for all routed projections. Mixed has 400 inputs and hit has 320. Each row shows the full batch in ms per input over 40 layers. The sweeps also measured batches of 32 and 128 for mixed, 64 and 128 for hit. Spread is the largest variation across passes for any cell or metric in the session. The standard checker requires 10× wall and GPU in every order, stable timing and clean system conditions including zero swap activity.

| Session | Passes | Wall serial → grouped | Wall | GPU serial → grouped | GPU | Spread | Swaps in / out | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Previous mixed | 2 | 8.0447 → 1.2029 | 6.69× | 7.2093 → 1.0537 | 6.84× | 1.40% | 32 / 0 | fail |
| Previous hit | 2 | 7.9835 → 0.7752 | 10.30× | 7.1584 → 0.6678 | 10.72× | 0.67% | 0 / 0 | pass |
| Four-pass mixed | 4 | 8.0462 → 1.2065 | 6.67× | 7.2243 → 1.0599 | 6.82× | 0.55% | 0 / 0 | fail |
| Four-pass hit | 4 | 8.0005 → 0.7684 | 10.41× | 7.1720 → 0.6652 | 10.78× | 2.79% | 32 / 0 | fail |
| Two-pass mixed | 2 | 8.4570 → 1.2397 | 6.82× | 7.6110 → 1.0947 | 6.95× | 1.24% | 682 / 0 | fail |
| Two-pass hit | 2 | 8.0029 → 0.7631 | 10.49× | 7.1872 → 0.6607 | 10.88× | 1.57% | 4 / 0 | fail |
| Warm mixed | 2 | 8.5643 → 1.2746 | 6.72× | 7.7405 → 1.1350 | 6.82× | 2.46% | 0 / 0 | fail |
| Warm hit | 2 | 8.3097 → 0.7717 | 10.77× | 7.4632 → 0.6737 | 11.08× | 0.16% | 4 / 0 | fail |
| Sweep mixed | 2 | 7.9717 → 1.2027 | 6.63× | 7.1643 → 1.0559 | 6.79× | 2.57% | 4 / 0 | fail |
| Sweep hit | 2 | 8.0027 → 0.7648 | 10.46× | 7.1587 → 0.6698 | 10.69× | 2.71% | 8 / 0 | fail |

**The selected shader passed no strict 10× session.** Two mixed sessions had zero swaps and stable timings, with 6.82× GPU speedup in both. Every hit session with this shader exceeded 10× on average at full width, but all recorded swap-ins. At smaller batch sizes the mixed GPU ratios were 3.46× at 32 and 4.82× at 128. Hit reached 8.20× at 64 and 9.35× at 128. These results measure grouped MoE execution. They do not establish end-to-end token throughput.

The four-pass mixed session needs 0.8046 ms wall and 0.7224 ms GPU per input for a 10× mean speedup. That requires a further 33.3% wall and 31.8% GPU time reduction. If the measured split shares hold for an unsplit batch, even eliminating the entire 24–32 contribution would fall short. Further gains need to include other widths.

The standard sessions verified 403,200 timed grouped rows with the selected shader (`6ba01f9ba174e7d94d41c06b0e97b864e07c556ae5d66f7d496feb1ffa65602a`). All ten BF16 regions, ranked IDs, raw FP32 route weights and previous output hashes matched. The first standalone resident check stopped after four swap-ins during preload. The next attempt recorded no swaps and passed all three gates. Its 120 real matrices and 2,976 multi-column slices had zero BF16 or FP32 differences. The separate experimental GPU routing gate had no ID or fused output differences across 48 groups and a maximum route weight difference of 3 ULP under its existing tolerance. The grouped replay uses the original host route selection.

#### Precision and reproduction

The [device regression](../../tests/metal/compute/test_sublayer.cpp) now tests 21 slots at width 24, 16 slots at width 32 and 32 slots at width two. Each width uses a single dispatch. It compares BF16 and raw FP32 against independent single-column calls, including stride gaps and the unused tail. Omitting the final tile or toggling the low bit of the input offset caused failures at both widths. The selected throughput shader passed 779 committed batches. A GPU decoder probe covered 1,048,576 quartets, all 65,536 BF16 encodings and 4,194,304 widened FP32 patterns with zero bit or cursor differences.

Use the [same synthetic traces](#reproduce-the-schedule-comparisons) and run from the repository root. The replay still uses the v4 schedule and the unchanged checker. The two strict commands are independent. A timing failure returns a nonzero status even if the comparisons passed.

```sh
make -C stbl/metal/compute test-host test-chain test-throughput-metal test-metal
make -C stbl/metal/compute test-resident CKPT="$CKPT"
make -C stbl/metal/cache check-phase3 check-probe
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/miss.rtrc" WARMUP=200 \
    GROUPED_WIDTHS=400 GROUPED_LAYERS=40 GROUPED_PASSES=4 GROUPED_REPORT="$work/overlap-mixed.json"
make -C stbl/metal/cache bench-grouped CKPT="$CKPT" TRACE="$work/hit.rtrc" WARMUP=80 \
    GROUPED_WIDTHS=320 GROUPED_LAYERS=40 GROUPED_PASSES=4 GROUPED_REPORT="$work/overlap-hit.json"
python3 -B tests/metal/cache/check_grouped.py "$work/overlap-mixed.json" "$work/miss.rtrc" --require-10x
python3 -B tests/metal/cache/check_grouped.py "$work/overlap-hit.json" "$work/hit.rtrc" --require-10x
```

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
- **The bind and the encoding slow down as more slots are bound**: a load's two binds took 5 to 6 µs with 320 slots bound, 18 µs at 2,048 and 39 to 57 µs at 6,857, and encoding a token rose from 0.95 to 1.45 ms. At this revision the dispatcher searched its binding table linearly. Phase 4.0 replaced the table with an [ordered map](phase4-groundwork.md#m5-pro-measurements).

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

- **Real routes.** The repository holds no captured trace, so no hit rate or token time from this replay describes the model. The capture recipe is in [route-trace.md](route-trace.md). Phase 4 has since captured [three traces](phase4-m5pro-decode.md#the-traces) on the Mac. No figure on this page uses them.
- **Faults of the device and the file system themselves.** The fault suite injects its faults between the cache and the files; a failing drive, a full disk or a GPU error was not produced. `--stale-binding TOKEN:LAYER:COUNT` (`MODE=correct`) remains the injection for a binding replaced between encode and commit: once, the batch is encoded again and the token must still match; twice, the token must fail at stage `commit`.
- **Memory pressure beyond one case.** One size of the other process, one trace, one run per condition; no run with a smaller cache that leaves the 8 GiB free. The decode loop was later measured at [5,120 and 4,096 slots](phase4-decode-loop.md#memory) beside 8 GiB held elsewhere.
- **The non-MoE work of a layer.** Reads overlap only the MoE compute, which is shorter than a real layer. A stand-in for the rest is an optional later step.
