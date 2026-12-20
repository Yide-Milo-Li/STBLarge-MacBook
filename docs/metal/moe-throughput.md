# Resident MoE execution on Metal

This experiment measures one Qwen4 main-layer MoE sublayer with its input and weights already in shared memory. It excludes attention, embedding, token sampling, SSD reads, expert loading and weight conversion. The vectors are deterministic test inputs with real checkpoint weights. They do not reproduce a prompt's activation distribution.

## Execution paths

- The existing two-submission interface keeps the CPU router. Its router and sublayer use 1 and 23 dispatches. Independent dispatches can overlap, with buffer barriers before conflicting accesses. The default dispatcher uses the qualified `kernels.metal` and its original threadgroup sizes. Only the experimental targets load `throughput.metal`, whose modified dec4 kernels use smaller threadgroups. This source is outside the GD qualification. The benchmark rows named GD bind both variants explicitly and do not go through the policy.
- [qwen4_router_logits_host](../../stbl/models/qwen4_moe/metal/route_select.h) moves the router matrix-vector product to the CPU for one input. Pass CPU-readable BF16 weights and input after all writers finish. Feed the 256 BF16 logits to `select_routes`, resolve the eight slots, then submit the usual 23-dispatch sublayer once. This trades CPU work for one fewer GPU submission and wait. The host projection keeps the reference's 32 ordered FMA chains, reduction tree and round-to-nearest-even conversion. On Apple builds the default host projection uses four synchronous jobs of 64 rows each. Pass `HostRouterExecution::kSerial` as the final argument when parallelizing across inputs or limiting CPU use. Other platforms run serially. Both modes retain host gradual underflow. Metal can flush subnormals, so equivalence on ordinary vectors does not establish identical results for all bit patterns.
- [encode_moe_sublayer_fused](../../stbl/models/qwen4_moe/metal/moe_sublayer.h) uses one submission with GPU top-k and 10 dispatches with BF16 shared weights, or 11 with packed W shared weights. Slots share buffers per projection and a common exception window. The caller supplies the candidate set before routing. Always check the result of `wait()` before consuming output. Missing experts, invalid routes or invalid W exception cursors invalidate the submission. GPU softmax can differ from CPU softmax near rounding boundaries. The benchmark tests the selected IDs, weight error and final BF16 words separately.
- [run_moe_batch](../../stbl/models/qwen4_moe/metal/moe_batch.h) takes independent BF16 inputs in contiguous rows of 2,048 elements. It computes router logits and shared outputs, calls the CPU selection routine for every row, packs by selected expert and runs tiled gate/up, SwiGLU and down. The final gather follows each input's original rank order. The projection kernels reuse decoded weights and preserve the single-column FMA and reduction order. Padding is internal. A missing selected expert fails the call. Use one workspace per concurrent call and retain the input and resident buffers until the synchronous call returns. Copy outputs before reusing the workspace.

The host projection, GPU routing and grouped batching are opt-in. CPU route selection remains the default. Use the original ready-slot interface for split buffers, per-slot exception windows, traces, streaming or requests where the resident set is unknown.

GPU routing is experimental and outside the [numerical contract](numerical-contract.md). The contract requires the same route membership, rank and rounded weights as the host router and has no rule for a device softmax. On the benchmark inputs the GPU router's FP32 weights were up to 3 ULP from the host's on the 48 archived cases and up to 4 ULP on the 6,144 dynamic vectors, and no rounded weight changed. A difference of that size can move a weight across a BF16 rounding boundary on other inputs, so `encode_moe_sublayer_fused` is not guaranteed to reproduce the two-submission output bit for bit.

The [dependent L38 case](moe-chain.md#l38-rounding-and-recovery) reproduced a BF16 weight change with just one FP32 ULP of error. The checked chain validates the rounded weights on the host and replays the affected layers before returning a result.

## Independent request batching

[MoeRequestBatcher](../../stbl/models/qwen4_moe/metal/moe_requests.h) collects one hidden vector per independent request at the same resident layer. It uses the existing dynamic [run_moe_batch](../../stbl/models/qwen4_moe/metal/moe_batch.cpp) implementation. Each group computes new router logits, selects all eight experts on the host, groups by expert and gathers in rank order. The normal single-position and replay paths are unchanged.

Use one queue per worker and resident layer. Keep the dispatcher and the underlying weight buffers alive and immutable. The caller owns scheduling and backpressure.

1. Construct the queue with the dispatcher, the descriptors from `ResidentMoeLayer::packed()` and the maximum time to wait for more requests.
2. Drain available requests into `enqueue(id, input, 2048, err)` until empty or at capacity. The queue copies each BF16 input immediately. A full queue rejects further input without dropping any pending rows.
3. Check `ready()` after draining. It becomes true at 512 pending rows or when the oldest row reaches the configured wait. Schedule another check at that deadline even when no more inputs arrive. There is no background timer. An existing backlog can fill all 1,024 slots in one drain.
4. Call `flush(err)` when ready or at end of stream. A failed flush consumes that group and publishes no results. On success consume `result(i)` for each index below `completed()` before the next enqueue or flush. Each view carries the original opaque ID, BF16 output, BF16 logits and host-selected routes.

The [paired benchmark](../../metal/bench/bench_moe_requests.cpp) uses one process per layer. Each layer has 2,048 distinct BF16 inputs. A separate serial BF16 pass produces the reference. Each half of the corpus runs all six permutations of the three paths. Every round compares 1,024 sequential four-way host calls (P0), two groups of 512 and one group of 1,024 (P1). Each path processes 12,288 timed inputs per layer. Input copies, grouping, device completion and copying results out are timed. All request IDs, logits, ranked expert IDs, FP32 weights and BF16 outputs are checked outside timing. Arrival delays, weight loading, attention and sampling are excluded.

The [checker](../../tests/metal/compute/check_moe_requests.py) divides total wall or GPU time by real inputs, including neither padding nor synthetic extra requests in the denominator. It checks the exact order, input coverage, shader, checkpoint and four memory samples from startup through completion. One swap anywhere in this interval disqualifies the layer. The wall goal is 10× over P0 at the same width choice on every tested layer. GPU speedup and whole-batch p95 are reported separately. Keep the single-position path for latency-sensitive requests without a backlog.

### M5 Pro request results

The measured build was based on `367c868` with the four-way host projection, benchmark guard and experimental shader SHA-256 `634325c11e6e5fec78c4001c14f00a828064df88d5225d8e173cfeec5b430e57`. Both paths used the same executable and resident weights within each window. A ran layers in ascending order, B in descending order. The L0 attempts in A and C failed the swap gate. D supplied the second eligible L0 window. All six eligible windows are included, even where throughput missed 10×. Sixteen other windows had swap activity. Concurrent work affected the machine during part of the experiment. Zero swap and nominal temperature do not guarantee exclusive memory bandwidth.

| Layer | Window | P0 µs/input | 512 µs/input | 512 speedup | 1,024 µs/input | 1,024 speedup | Batch p95 ms (512 / 1,024) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | B | 375.86 | 34.43 | 10.916× | 30.45 | 12.343× | 18.40 / 32.84 |
| 0 | D | 369.96 | 33.92 | 10.906× | 30.75 | 12.030× | 18.12 / 33.30 |
| 19 | A | 455.21 | 46.14 | 9.866× | 42.62 | 10.680× | 29.72 / 49.86 |
| 19 | B | 375.67 | 34.26 | 10.966× | 29.96 | 12.539× | 18.20 / 32.10 |
| 39 | A | 545.30 | 60.75 | 8.976× | 56.64 | 9.628× | 37.12 / 64.23 |
| 39 | B | 376.80 | 34.84 | 10.814× | 30.58 | 12.320× | 19.17 / 32.78 |

Across 73,728 timed inputs per path, total wall time per input fell from 416.47 µs to 40.73 µs at 512 and 36.83 µs at 1,024. Dividing summed P0 time by summed P1 time gives **10.23×** and **11.31×**. The corresponding GPU ratios were 6.29× and 6.89×. The strict wall target passed in four and five of six windows, respectively. Neither size met it in every window. Grouping reduced 1,024 serial submissions to four or two. Each group selected 233–255 distinct experts. The batch p95 values have 24 and 12 observations per window and exclude time waiting for arrivals.

An additional L19 control compared 24 alternating pairs at each width. Direct calls to `run_moe_batch` started with contiguous device inputs. The queue gathered individual requests, and both paths copied results. At 512, direct and queued wall means were 33.485 and 33.639 µs/input (+0.46%). At 1,024 they were 30.465 and 30.320 µs/input (−0.48%). The queue was faster in 10 and 13 pairs, respectively. The throughput gain over P0 comes from executing requests together. These small differences give no evidence of an additional speedup over preassembled batches.

The separate standard benchmark passed all 30 memory checks with 42 workloads and 33,768 samples after seven swap rejections. Its B=1 four-way host p50 was 1.338–1.358× faster than same-build GD. Its 2,048-column grouped throughput was 17.87–18.07× versus serial GD. Both comparisons use a different baseline from the request table. None of these measurements establish full-model tokens per second.

### Follow-up with concurrent compute changes

A later integration build used updated dispatcher and grouping code and shader SHA-256 `aa7c14a1b9ad9708983b08a02e7770f8ca1b2511a964493f8c5f9a2a6be7635c`. The request tests passed again on layers 0, 19 and 39. One complete ascending sweep measured 373.73 µs/input for its own P0, 31.21 µs at 512 (11.97×) and 25.70 µs at 1,024 (14.54×). The batch p95 ranges were 17.50–17.76 ms and 27.20–29.17 ms. A reverse sweep repeated L39 at 12.23× and 14.84×. Swap and competing benchmark locks prevented completing the reverse sweep. In all, four windows passed and five were rejected for swap. No subsequent shader changes are covered here.

Keep this result separate from the full-suite snapshot. The shader, dispatch code and machine load changed together. The difference between builds cannot be attributed to the request queue.

## Hot expert BF16 cache

[MoeHotCache](../../stbl/models/qwen4_moe/metal/moe_hot_cache.h) is an optional per-queue cache for a resident F11 layer. A copy of one expert uses 6 MiB of additional Metal storage, 4 MiB for gate/up and 2 MiB for down. The packed originals stay resident for misses and eviction. The byte budget covers the decoded slab. The request workspace, descriptor metadata, shared weights and original F11 storage are separate. The queue never changes the checkpoint, rank order, output precision or default single-position path.

1. Call `queue.enable_hot_cache(budget_bytes, err)` on an empty queue. The capacity is the number of whole experts that fit, capped by the supplied resident set. A budget smaller than one expert fails. Use the queue without enabling the cache for the packed baseline.
2. Submit requests as usual. A successful flush counts each selected expert once per assignment. Cold experts run directly from F11. A miss does not stall the group to convert weights.
3. Call `queue.refresh_hot_cache(err)` between groups when there is enough history. The queue selects experts by frequency since the last successful refresh, favoring resident copies on ties, then lower expert IDs. A refresh reuses retained slots and decodes replacements synchronously from the bound F11 buffers. Each promotion requires two submissions. Up to eight workers decode into disjoint ranges and join before any replacement is published. Evicted descriptors revert to F11 before their storage is reused. If a decode fails, retained copies remain valid, replacement slots stay on F11 and the queue retains the observation history for a retry. Check the return value before continuing.
4. Inspect `queue.hot_cache()` for capacity, last-group hits and cumulative promotions and evictions. Call `queue.disable_hot_cache()` to release the copies and return to F11. Retain the original layer and its immutable weights for the queue's lifetime.

The [paired test](../../metal/bench/bench_moe_requests.cpp) compares the P1 packed queue, three P2 budgets (16, 64 and 128 experts), and an already resident all-BF16 control. Each width starts cold and uses the same 20,480 distinct inputs. Each round processes 1,024 inputs per path. Rotation and reversal give each path each order position four times. Timing includes input gathering, two device submissions per batch, CPU routing, bookkeeping and result copies. The net cost also includes slab allocation and refresh after 1,024 and 10,240 inputs. Warm cost excludes the first round and refresh time. The BF16 control uses 1,536 MiB for the 256 routed experts alone and incurs no timed conversion. During the experiment all five paths coexist, so the benchmark's total allocation exceeds the deployment cost of a single queue.

All timed outputs, route IDs and weights, logits and request IDs are checked against a separate serial BF16 pass. Each refresh also checks every decoded word against the checkpoint image outside timing. The [report checker](../../tests/metal/compute/check_hot_cache.py) rebuilds the hot sets and hit counts from past reference histograms, checks identical route totals across widths and rejects swap at any of 12 memory boundaries. The experiment uses deterministic dense test vectors, with no queue arrival delays or prompt traces.

```sh
export CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-requests
make -C stbl/metal/compute bench-hot-cache
python3 -B tests/metal/compute/check_hot_cache.py --layer 19 \
  --kernels stbl/metal/compute/throughput.metal stbl/build/metal/compute/hot-cache-L19.json
```

### M5 Pro cache results

Keep the cache **off by default**. With a backlog of 1,024 requests, the packed queue took 25.236 µs/input. Every cache size lost to it in all six paired runs. At 512, the 128-expert cache delivered the largest average gain (+1.79%) but cost 768 MiB per queue and more than doubled the longest observed batch. The 64-expert cache won all six pairs at 512 for a smaller +0.94%.

The build used `367c868` with local compute changes and throughput shader SHA-256 `894b896ef43899659dac8bba88a7dea7f171c70d69001104575e9d8e81eaef54`. Layers 0, 19 and 39 ran in ascending and descending order. All six accepted runs passed all 12 memory checks. Ten other runs had swap activity and were excluded. Each path processed 122,880 timed inputs per width, repeating the same input stream on the return pass. Percentages compare summed P1 wall time with summed candidate time for equal work. The last column charges setup to the immediately following batch and takes the maximum over all six runs.

| Batch | Cached experts | Extra MiB | Warm hit rate | Setup per run (ms) | Net µs/input | Net throughput change | Warm change | Wins | Slowest batch (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0 | 0 | — | 0 | 29.807 | — | — | — | 18.90 |
| 512 | 16 | 96 | 28.15% | 3.71 | 29.909 | −0.34% | +0.60% | 2/6 | 21.23 |
| 512 | 64 | 384 | 61.60% | 12.97 | 29.529 | +0.94% | +3.46% | 6/6 | 29.65 |
| 512 | 128 | 768 | 83.10% | 24.19 | 29.281 | +1.79% | +6.51% | 5/6 | 46.37 |
| 1,024 | 0 | 0 | — | 0 | 25.236 | — | — | — | 29.44 |
| 1,024 | 16 | 96 | 28.15% | 3.77 | 26.153 | −3.51% | −2.95% | 0/6 | 31.80 |
| 1,024 | 64 | 384 | 61.60% | 12.33 | 26.044 | −3.10% | −0.85% | 0/6 | 41.19 |
| 1,024 | 128 | 768 | 83.10% | 24.91 | 25.980 | −2.86% | +2.11% | 0/6 | 55.57 |

The first implementation decoded one expert at a time. Across one eligible run per layer it spent 63.64 ms at 512 and 61.78 ms at 1,024 on setup for 128 experts. With up to eight concurrent workers those means fell to 24.19 and 24.91 ms. These were separate sweeps under changing system load. At 1,024 the warm path saved about 0.52 µs/input, too little to recover 24.91 ms within the measured stream. Even the preloaded all-BF16 control gained only 9.17% at 512 and 5.18% at 1,024 versus packed P1. It pays no conversion cost here.

The full checkpoint gate covered 10,496 slots and 80 sublayers with zero FP32 or BF16 differences. Separate cache tests exercised mixed layouts, eviction, invalid inputs and recovery on the three measured layers. The standard throughput run passed 30 memory checks, 42 workloads and 33,768 samples after four swap rejections. Later shader and sublayer-test changes passed a separate integration run. The timing table applies only to the pinned build above. These data describe a resident MoE sublayer and do not establish model-level generation speed.

## Single-input execution

The fused path accepts one position. Its first dispatches compute the router logits and the scalar shared gate. Route selection can then overlap the shared gate/up projection. The shared SwiGLU can run alongside routed gate/up. After routed SwiGLU the two down projections can overlap, and the final dispatch waits for both.

The optional [dependent MoE chain](moe-chain.md) adds a checked multi-layer path with reusable projection tables. The following describes the original uncached path.

One routed projection can address any of the resident slots. The dispatcher checks the common Metal objects once per projection and validates each slot's allocation identity, size, range, shape and exception metadata. It takes a binding token for each F11 slot through the normal GEMV validator and checks every token again at commit. The 256-slot descriptor table uses a separate Metal buffer per dispatch. The in-flight ledger records every candidate range directly. Duplicate reads cost some extra ledger space, but inserting the list no longer needs a quadratic search. No routing decision or validation result is reused across inputs.

## Four-way host projection on M5 Pro

A local paired probe linked the original host projection from `367c868` and the four-way implementation into one executable. It used the pinned `kernels.metal` (SHA-256 `eef3a22e7a4c9853c7e58dd68903f1ba3729a41a4c49de5c99744e0eb0503d90`). The standard benchmark below uses the experimental shader and the current serial implementation as its control.

Each layer used 2,048 deterministic dense inputs in both orders, with 16 warmups per path. GD, original host, four-way host and current serial host rotated in 128-input blocks. Each path checked BF16 logits, ordered expert IDs, FP32 weights and BF16 outputs against the BF16 control outside timing. The table uses the first complete AC-powered, nominal, zero-swap window per layer and order. Eight other attempts failed the thermal or swap checks. A concurrent decode job shared memory bandwidth. Compare paths within each row, as load varied substantially between runs.

| Layer | Order | Original p50 (µs) | Four-way p50 (µs) | Speedup | Original p95 (µs) | Four-way p95 (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Forward | 733.50 | 709.00 | 1.035× | 974.52 | 945.17 |
| 0 | Reverse | 733.27 | 710.73 | 1.032× | 947.83 | 938.76 |
| 19 | Forward | 738.06 | 719.62 | 1.026× | 965.47 | 947.19 |
| 19 | Reverse | 465.90 | 452.38 | 1.030× | 613.61 | 570.99 |
| 39 | Forward | 725.31 | 698.56 | 1.038× | 951.69 | 911.67 |
| 39 | Reverse | 487.21 | 451.98 | 1.078× | 824.43 | 840.50 |

The median of the six wall p50 speedups was 1.033× over the original host projection and 1.189× over GD. Four-way won 79 of 96 paired blocks. The p95 increased in one window. Across 12,288 samples per path, projection p50 fell from 46.92 to 23.96 µs while GPU p50 moved from 524.75 to 525.25 µs. These single-sublayer results include contention and do not establish full-model token throughput.

## Earlier M5 Pro single-input measurements

On the local `d464d71-dirty` build with Metal source SHA-256 `6ce3ac2dd012ea9ad53142270dbb4d9a630711c37e11b7d53173808fc58acb4a`, the host projection cut median wall time by about 21%. The 10× single-input target was missed. These are measurements of a resident MoE sublayer. They do not establish token generation speed or qualify a new default kernel pair.

| Run | Main layer | GD wall p50 (µs) | Host projection wall p50 (µs) | GD / host | GD wall p95 (µs) | Host projection wall p95 (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 504.81 | 397.69 | 1.269× | 554.83 | 413.21 |
| 1 | 19 | 505.92 | 398.79 | 1.269× | 554.96 | 412.61 |
| 1 | 39 | 505.81 | 398.29 | 1.270× | 557.36 | 411.36 |
| 2 | 0 | 501.83 | 397.33 | 1.263× | 552.69 | 412.25 |
| 2 | 19 | 503.25 | 398.54 | 1.263× | 556.93 | 412.68 |
| 2 | 39 | 505.58 | 398.96 | 1.267× | 554.77 | 413.01 |

Each run used the same 6,144 vectors with 256 experts available per layer. In that revision the benchmark ran serial BF16, explicit GD and then the host projection in separate loops. Each ratio uses the unrounded medians from the same run and layer. Each run compared 1,572,864 logits, the top-eight ranks and FP32 weights, and all output words against serial BF16 with zero differences. Serial BF16 wall p50 was 1.30–1.31× the host path’s wall p50. This comparison changes both the projection location and expert weight format.

The four accepted timing runs used the previous binary, the new binary twice, then the previous binary. Each ran on AC power at nominal thermal state with no swap activity. Three previous-binary attempts with 504, 160 and 4 swap-ins were excluded and repeated. Both binaries used the same Metal source. The experimental GPU path reached 1.25–1.27× the same-run GD wall speed and 0.980–0.993× its GPU speed. Compared with its own previous implementation, the experimental path improved by 1.18–1.23× in median wall time. These cross-build comparisons pair the first two and last two accepted runs. They do not affect the host projection results.

An independent probe measured a 127.21 µs median wall time for a single no-op submission and wait. A separate GPU read probe rotated through 12 buffers of 42,352,640 bytes each, the packed bytes of eight experts plus BF16 router and shared weights, excluding exceptions. Its median GPU time was 150.50 µs. Each probe used 960 samples. Both measurements exceed the roughly 50 µs wall budget for 10× on this workload. They describe this dispatch and memory access pattern. They cannot be added together or treated as hardware limits.

## Benchmark isolation and memory evidence

Rebuild participating programs before measuring. The Metal benchmark executables, cache replay and grouped benchmark use a per-user advisory lock at `/tmp/stbl-metal-benchmark-<uid>.lock` across builds and checkouts. A competing measurement exits with status 75 before loading weights. The real checkpoint sweep, ready-slot tests, host decode and dense tests use shared access and wait for an active measurement. The OS releases the lock on exit, including a crash. Leave the lock file in place. Older binaries, other users and unrelated programs can still affect system-wide counters.

A full `bench-throughput` report includes `memory.phases` with a starting sample and 29 contiguous intervals. Each row names the interval that just ended. Setup, initial preload, correctness, buffer allocation, warmup, fixed workloads and pool release precede per-layer preload, BF16 control, paired B=1, fused B=1, grouped warmup, grouped timing and release. The last sample covers finalization. Sampling happens outside individual timed calls. Interval durations include validation and setup work and are not per-input latencies.

- `swapins_delta` and `swapouts_delta` count system-wide changes since the preceding boundary. File-backed page reads alone are expected. A swap cannot be attributed to a particular process from these counters.
- `device_bytes`, `recommended_bytes`, `footprint_bytes` and `pressure` are boundary observations. `peak_rss_bytes` is the process high-water mark to date. Do not add Metal allocation and process footprint on unified memory.
- The whole run must pass the original environment checks. Swap, elevated pressure or excess Metal allocation at any sampled boundary disqualifies it. Check stderr for the last sampled phase if preload aborts before a full JSON report can be written. Use a fresh report path per attempt.
- Make passes `--require-phases` to the checker. Omit that flag only to inspect historical reports that sample just the start and end. Run `python3 -B tests/metal/compute/test_benchmark_guard.py` to check lock recovery and phase validation.

## Reproduce

From the repository root on a Metal-capable Mac with the checkpoint and sibling `.f11` and `.f11res` stores available, run the following commands. Use AC power and run the benchmarks sequentially after other tests finish.

```sh
export CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-host test-sanitize test-metal test-selection-host
make -C stbl/metal/compute test-ready-slots test-real-faults test-selection-negative
make -C stbl/metal/compute test-throughput-metal
make -C stbl/metal/compute test-resident
make -C stbl/metal/compute test-real MODE=full
make -C stbl/metal/compute test-requests
make -C stbl/metal/compute bench-requests
for run in 1 2; do
  make -C stbl/metal/compute bench-throughput JSON="../../build/metal/compute/resident-$run.json" || break
done
```

The `test-resident` target checks real-checkpoint packed W, the host projection and selection on 48 archived cases, experimental GPU routing and multi-column projections without a timing run. It requires the same checkpoint as the benchmark. The full checkpoint sweep exercises the original sublayer interface. For each tested sublayer input it also compares all 256 host-projected BF16 logits with the device logits before checking the sublayer reference.

The benchmark writes one JSON report per invocation and runs [check_throughput.py](../../tests/metal/compute/check_throughput.py). The checker recomputes counts, minima, linearly interpolated percentiles, means and ratios from the series. It checks the kernel hash and the reported correctness and environment gates. Use the strict flags below to require a specific performance goal. The default check accepts valid measurements even when a target is missed.

```sh
python3 -B tests/metal/compute/check_throughput.py --kernels stbl/metal/compute/throughput.metal \
  stbl/build/metal/compute/resident-1.json --require-resident-b1-10x
python3 -B tests/metal/compute/check_throughput.py --kernels stbl/metal/compute/throughput.metal \
  stbl/build/metal/compute/resident-1.json --require-grouped-wall-10x
python3 -B tests/metal/compute/check_throughput.py --kernels stbl/metal/compute/throughput.metal \
  stbl/build/metal/compute/resident-1.json --require-b1-10x
```

The request targets default to layers 0, 19 and 39. Use `REQUEST_LAYERS=19` to rerun one layer. Recompute the 1,024-request wall goal from the saved reports with the following command. Pass `512` to check the smaller groups.

```sh
for layer in 0 19 39; do
  python3 -B tests/metal/compute/check_moe_requests.py --kernels stbl/metal/compute/throughput.metal \
    --layer "$layer" --require-wall-10x 1024 "stbl/build/metal/compute/requests-L$layer.json" || break
done
```

## Read the results

- **Four-way host projection** compares `B1_dynamic_host_serial_L*` with `B1_dynamic_host_L*`. Each uses one submission and the same 23 dispatches. After building the serial BF16 reference, the benchmark rotates GD, serial host and parallel host in blocks of 128 inputs. Each path sees the same ordered input stream. The checker reports the serial / parallel wall p50 ratio separately from the GD comparison. Older reports lack this control.
- **All-resident single-input latency** compares `B1_dynamic_host_L*` with `B1_dynamic_gd_L*` on the same 2,048 inputs per layer. Every sample runs a single input and a single sublayer. Wall time includes projection, CPU selection, slot lookup, encoding, submission and completion. GPU time excludes CPU work. The control uses Metal for the router projection. Both paths select on the CPU and explicitly request GD for the eight chosen experts. After timing, the benchmark compares all logits, ranked IDs, FP32 weight bits and BF16 output words with the serial BF16 control. The checker divides same-build GD p50 by host-projection p50. The `--require-resident-b1-10x` gate requires wall and GPU ratios to reach 10 on **each** of layers 0, 19 and 39. Reports without a host projection cannot pass this gate.
- **Experimental GPU selection** uses `B1_dynamic_fused_L*` with all 256 descriptors. The checker prints its own ratios against same-build GD. These results cannot qualify the host path.
- **Single-position latency** uses 48 archived routing cases, each with eight preloaded selected slots. Compare `B1_fused_single_cb_bf16sh` with `refactored_B1_complete_sublayer_gd` for the current build. The separate historical 10× test requires both GPU and wall p50 to reach one tenth of P2.7.6 GD forward (291.44 and 628.94 microseconds). This is a cross-build reference. Those medians come from the first P2.7 selection, which ran with serial encoders. The [current selection](phase2.7-m5pro.md) measured 209.00 and 504.77 microseconds on the concurrent dispatcher.
- **Dynamic throughput** uses all 256 resident experts on each of layers 0, 19 and 39. Each layer has 2,048 independent vectors seeded with `0x82130000 + layer * 65536 + column`. For each weight format, there is one serial measurement per vector and 16 measurements of the same complete batch, alternating the format order. Each timed batch is checked against serial BF16 for expert IDs, FP32 weight bits and BF16 outputs after the timer stops. The same vectors also run individually through the GPU router with all 256 slot descriptors, including descriptor validation in wall time. This baseline requires exact rank, rounded BF16 weight and BF16 output parity and records unrounded FP32 weight drift separately. The ratio divides mean serial GD wall time by mean batched F11 wall time per real input. All three layers must reach 10× to pass the grouped wall target. The report also gives the ratio against the all-resident fused baseline in `wall_throughput_vs_fused`. GPU time sums command-buffer durations. Wall time includes CPU routing, packing, encoding, submission and waits. Compare `grouped_dynamic_bf16_L*` with `grouped_dynamic_L*` to isolate the effect of the weight format.
- **Fixed routes** replay the same eight experts and weights on multiple columns without the router. The 40-sublayer samples use independent inputs and reuse scratch. Neither workload measures autoregressive latency or full-model tokens per second.
