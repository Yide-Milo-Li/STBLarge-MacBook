# Phase 3 handoff: what the decode loop gets

Phase 3 leaves Phase 4 an expert cache that streams routed experts from the F11 store into one Metal buffer, and a driver that shows how to use it: the [streaming MoE replay](moe-replay.md). This page lists what a decode loop has to call, what it must not do, what the cache holds in memory, what a layer costs, and why the defaults are what they are. The measurements behind it are in the [Phase 3 report](phase3-m5pro.md).

Everything here was measured on synthetic route traces. The mechanics and their costs carry over. The hit rates do not, so the eviction policy and the prefetch default are still open ([below](#open-when-phase-4-starts)).

This page records the state at the end of Phase 3. The [expert cache page](expert-cache.md) describes the current cache, and the [decode loop](phase4-decode-loop.md) and [decode](phase4-m5pro-decode.md) reports what Phase 4 built on it.

## The calls

Open one [ExpertStream](../../stbl/models/qwen4_moe/metal/expert_stream.h) per dispatcher. It verifies a sample of the store, allocates the cache buffer and the exception list, and starts the reader threads. Then, for every layer of every position:

```cpp
RouteLease lease;                                    // one per route set that is alive
cache.acquire(keys, top_k, lease, error);            // the layer's routes in rank order; starts the demand reads
cache.prefetch(guesses, n, error);                   // optional: what a later layer may route
cache.wait(lease, slot_wait_ms, error);              // kReady, kFailed or kTimedOut
stream.ready_slots(lease, slots, error);             // the loader's check; fills ReadyExpertSlot values
// encode against `slots`, commit, wait for the batch
cache.release(lease);                                // after the LAST batch that reads the slots completed
```

| Call | Rule |
|---|---|
| `acquire` | Returns at once. It settles the prefetch hinted for this layer, so call it once per layer and before the next hint. It fails when a miss finds no slot to take; the lease is then empty. |
| `prefetch` | Between a layer's `acquire` and the next layer's. At most `prefetch_round` guesses are outstanding; more are refused. A guess is held until its layer's `acquire`, which cancels the read of every guess the layer did not route. |
| `wait` | Give it a deadline. After `kFailed` or `kTimedOut` the lease must still be released. The error names the key, the stage, the file and the offset. |
| `ready_slots` | Only on a lease that `wait` reported ready. The result is valid while the lease's pins last. |
| `release` | Only after the batch that reads the slots has completed. A slot released earlier can be evicted and overwritten under a running kernel; the dispatcher cannot see host writes into a slot. |
| `quarantine` | Instead of `release` when `Dispatcher::wait` failed and the batch's completion is uncertain. The slots are withdrawn for the life of the cache. |
| `commit` refused with field `f11_binding` | A binding the batch was encoded against was replaced. The slots are still pinned: run `ready_slots` again and encode once more. The replay treats a second refusal as an error. |

A lease that is dropped without `release` or `quarantine` keeps its pins until the cache is destroyed.

`pinned_routes` is the number of route sets a caller keeps pinned at once, and the cache refuses a capacity below `top_k × pinned_routes + mtp_pins + prefetch_round`. `mtp_pins` came with the draft layer and is 0 without it. The default replay pins one set at a time, because the batch that reads layer L's slots completes before layer L + 1's routes are known. A decode loop that keeps two layers' experts in flight needs 2, which is the default. The optional [offline window](moe-replay.md#offline-replay-of-known-routes) requires exact future routes from a trace.

As handed over, the cache holds the main group only and refuses MTP experts as keys. Since `c4fe2ad` a stream opened with `include_mtp` also caches the draft layer's experts, as group 1.

## The batch shape that was measured

One submission per layer, each committed and waited for: `routed(L − 1), combine(L − 1), router(L), shared(L)`. The host needs layer L's logits before it can look up layer L's experts, so one wait per layer is the floor while routes are selected on the host. This is 41 batches a token for the MoE sublayers alone, against 80 for the Phase 2 structure.

Phase 4 puts the rest of a layer (attention, GDN, norms, the residual) between the combine of L − 1 and the router of L. That work can go into the same batch, and the reads for layer L's misses then overlap it. In the replay nothing but the shared expert overlaps a read, which is why a hint one layer ahead arrived too late for 81% of its hits. A real layer is longer, so this is the pessimistic case for prefetch.

## Threads

- Every method of `ExpertCache` may be called from any thread. The replay itself is single-threaded: one thread drives a position.
- Loads run on the reader threads: one `pread` of the whole slot into the cache buffer, the CRC32C of both blocks, then both binds. The binder (`Dispatcher::bind_f11_k_block`) is therefore called from several threads at once, without the cache's lock. The dispatcher serializes its own tables.
- The catalog is called under the cache's lock and must not call back into the cache.
- The buffer, the catalog, the byte source and the binder must outlive the cache. `ExpertStream` owns all of them and destroys the cache first.

## Memory it holds

| What | Bytes | Notes |
|---|---:|---|
| Cache buffer | `capacity` × 4,374,528; 29,996,138,496 at 6,857 slots | one shared `MTLBuffer`, allocated at open, slots page aligned back to back |
| Exception list | 935,252,630 + 272 | resident, bound whole, never written after load; the 272 bytes are the zeroed guard, which takes the place of the format's 8 slack bytes |
| Staged residents (routers and shared experts) | 294,256,640 | `load_layer_residents`, once |
| Scratch and outputs of the replay | 40 × (69,136 + 4,096) | per layer, so every intermediate can be read back; a decode loop needs fewer |

**The capacity of 6,857 slots is a ceiling, and Phase 4 should expect less.** It is what the Phase 0 budget of 37.44 GiB leaves after 5 GiB of residents, 2.5 GiB for KV and recurrent state and 2 GiB for staging, scratch and the n-gram row cache. The replay holds about 29.1 GiB: the cache, the exception list and its staged residents. With another process holding 8 GiB on this 48 GiB machine, 37.1 GiB in all and so about the whole budget, the same replay took 1.68 times as long per token at p50, with identical outputs: the system compressed and swapped cache pages, and a kernel that reads such a slot pays for it in GPU time ([moe-replay.md](moe-replay.md#faults-and-memory-pressure)). That was one run, on a machine with 4.2 GB of swap already in use. Until a run with a smaller cache shows what fits, what the residents, the KV cache and the state need has to come out of the cache's slots, not be added to them. The system's memory pressure level stayed "normal" throughout, so it cannot serve as a warning. `capacity` is a parameter of `ExpertStreamConfig`.

## What a layer costs

From the [report](phase3-m5pro.md), the [replay's measurements](moe-replay.md#measured-on-the-m5-pro) and the [Phase 3.1 probe](phase3-probe.md), on the M5 Pro with the qualified pair:

| Quantity | Value |
|---|---:|
| One host round trip (commit, `waitUntilCompleted`) of a router GEMV, idle | 121 to 125 µs p50 |
| The same in the replay, per batch, outside the GPU | about 139 µs |
| A completion handler or a shared event instead | no faster (108 to 126 µs) |
| A CPU spin poll of the logits | 85 to 98 µs, at the cost of one spinning core and a reliance Metal does not document |
| Host work per token: encoding, lookups, route selection | 0.93 to 0.98 ms, 0.23 ms, 0.07 ms |
| One load on a reader thread: read, CRC32C, both binds by records | 0.77 ms, 0.39 to 0.48 ms, 7 µs |
| A demand read, in token time | about 1 ms each at 17 a token |
| Both binds of a load with 320 / 2,048 / 6,857 slots bound | 5 to 6 / 18 / 39 to 57 µs |

The archived costs above predate two changes to demand loads. The reader now checks each large block with three independent CRC32C chains on little-endian arm64 with CRC instructions. The dispatcher indexes validated blocks by offset. It invalidates the overlapping predecessor, if any, and the entries starting inside the written range. Lookup and commit still check binding metadata and generation tokens. See the [paired comparison](moe-replay.md#comparing-load-paths) for the updated costs.

## Defaults and their reasons

| Setting | Default | Why |
|---|---|---|
| Kernel pair | `F11Policy::selected(device)`; a timing run that fell back to scalar is refused | The Phase 2.7 selection. `kernels.metal` is pinned by hash, and any edit sends every request to the scalar pair, which costs 19.4 instead of 15.7 ms per token at 100% hits |
| I/O | `pread` on 8 reader threads, `F_NOCACHE`, no read-ahead, one read per slot straight into the cache buffer | Phase 0 Gates A and C: full drive speed beside GPU work, no growth of the file cache, no copy. Throughput is flat from 4 threads up while one read's latency grows with depth; 4 / 8 / 12 readers gave 43.3 / 40.1 / 38.5 ms per token on the trace that misses |
| Validation of a streamed slot | CRC32C of both blocks, then a bind by the row records (`F11KBlockCheck::kRecords`); a sample of the store is verified at open | As the CUDA engine: check the store once, stream without a scan. The full scan costs 4.41 ms per slot on one thread and falls behind the drive. `block_check = kFullScan` brings it back for a run |
| Exception guard | 272 zero bytes after the list | Bounds what a records-bound block can make the qualified kernels read. The scalar pair's staged copy is not covered ([expert-cache.md](expert-cache.md#the-exception-guard)) |
| Eviction | LRU | The simple policy until real traces show that the CUDA engine's tail scan gains something. The order sits behind `EvictionPolicy` |
| Prefetch | none | No mode has been judged on real routes. On synthetic traces eight look-ahead guesses helped at 6,857 slots and hurt at 2,048, and sixteen hurt at both |
| Slot deadline | 60 s per layer (`slot_wait_ms`) | Long enough that only a stuck read trips it; a read that outlives it still lands as a good slot |
| Route weights and layer inputs | fixed per rank; one dense vector per layer | The replay's stand-ins. A decode loop has real ones |

## Failure behavior Phase 4 can rely on

Each of these was injected on the device ([Faults](moe-replay.md#faults)):

- A failed read, a short read and a flipped bit in either block each fail the layer's `wait` with a message that names the expert, the file and the offset. The slot returns to the free list, nothing stays pinned, and the same expert loads on the next request.
- A read that is slow but inside the deadline changes nothing but the time. One that outlives the deadline fails the token, and its slot still becomes ready when the read lands.
- When every slot is pinned, `acquire` fails; nothing is evicted.
- A wasted prefetch that a later lookup asks for while it is still being read is used, not read twice (`revived_reads`).

Faults of the drive or the GPU themselves were not produced.

## Follow-up work for Phase 4

P3.8 and P3.9 are done on the Pro; the items after them are planned. [Discussion #22](https://github.com/joyzhang14-14/STBLarge/discussions/22) supplied [three Phase 0 runs](https://gist.github.com/dmumber/45e4cfeaa9591c856429cddbf71975f9/f7672652e3c4f9bfcf0c96c054ab21f1a0aa5833) at `9c7f10e8` ([before the rebase](revisions.md)). Against the [Pro baseline](phase0-m5pro-results.json), median Ultra shared reads rose from 295 to 1,019 GB/s while random 2 MiB reads at QD16 rose from 13.87 to 14.80 GB/s. During concurrent F11 work, the Ultra retained 99.6% of solo GPU throughput with pread and 87.9% with MTLIO. Keep pread and eight readers as the starting point. These microbenchmarks cannot predict decode speed or qualify the selected dispatcher kernels.

### P3.8 — Make Phase 0 safe to rerun (done)

[phase0-runs.md](phase0-runs.md) describes how the benchmark runs now.

- Each run writes a new result file, and `--json` refuses a path that exists, so `make run` no longer replaces the Pro JSON. Scratch files go into a directory of the run's own. The run removes it when it ends, after a fatal error, and on SIGINT, SIGTERM and SIGHUP, and removes nothing it did not create.
- Labels come from the device. The budget reports nominal and usable slots: 6,857 and 6,857 on the Pro (bounded by memory), and 56,576 and 10,240 for the Ultra's device values (bounded by the experts). It stops with the numbers when fewer than the cache's minimum of 16 slots fit. The pressure headroom is an option that defaults to 0, because none has been measured.
- Scratch data is new in every chunk. A seeded pass without replacement over the pread file, or over a file named with `--io-file`, runs beside the original sweeps, twice over the same blocks, with the file-cache counters around each pass. MTLIO has the same pass on its own file.
- A result records the math mode, the kernel file's hash, the gate's tolerances, each correctness case and the samples behind the pipelined GEMV and random pread medians. A failed gate is written as a failed result. Every result states that it does not qualify the dispatcher's kernels.

Two full runs on the M5 Pro on 2026-12-19, with no other benchmark running:

| | Run 1 | Run 2 |
|---|---:|---:|
| pread, shuffled pass, 4.17 MiB at QD16 | 14.08 GB/s | 14.11 GB/s |
| The same blocks again | 14.04 GB/s | 13.23 GB/s |
| File cache growth over the two passes | 0 MiB | 0 MiB |
| pread, random sweep at the same size and depth | 14.05 GB/s | 14.03 GB/s |
| MTLIO, shuffled pass | 12.20 GB/s | 14.04 GB/s |
| MTLIO, the same blocks again | 51.73 GB/s | 57.85 GB/s |
| File cache growth during the first MTLIO pass | 590 MiB | 1,001 MiB |

The first random pass had 25 overlapping pairs of neighbors in file order. Replaying its offsets gives 47 of 256 reads that share bytes with at least one other read. The runs above trimmed the shuffled passes to whole batches of 16 (1,952 of 1,963 pread blocks and 240 of 245 MTLIO blocks). The benchmark now reads every complete block. In those two runs the shuffled and random pread speeds were within 2% of the baseline's 13.94 GB/s on the repeated chunk. MTLIO read the same blocks about four times as fast the second time and the file cache grew during the first, as in the baseline's check.

The compiler's default is `MTLMathModeFast`. With `--math-mode safe` the gate passed with 0 ULP between BF16 and F11 in its three GEMV cases, in one run. Timings under the two modes were not compared.

### P3.9 — Prepare the cross-device run (done on the Pro)

`make -C metal session` is the one command ([phase0-runs.md](phase0-runs.md#a-session)). It runs six configurations three times each as separate processes and writes a manifest (revision, OS, power source and energy mode, compiler and flags, each configuration's arguments, the run order, a hash per result), every raw result, and a summary of medians and ranges. A configuration with fewer than three passed runs makes the session incomplete. [phase0_report.py](../../tests/metal/bench/phase0_report.py) reads the three Ultra files of Discussion #22 and reports their three redacted fields without reading them as numbers.

The dry run is archived in [phase0-session-m5pro/](phase0-session-m5pro/summary.md): revision `5128ee5` ([before the rebase](revisions.md)), M5 Pro on AC power in high-power mode, thermal state nominal in every run, 18 Phase 0 runs and 3 dispatcher runs in 10.5 minutes. `python3 tests/metal/bench/phase0_report.py --check-session docs/metal/phase0-session-m5pro` checks the files against the manifest.

BF16 time over F11 time, median of three runs with the smallest and largest:

| Configuration | lm_head | 8x gate_up | 8x gate_up, 10% exceptions | dense |
|---|---:|---:|---:|---:|
| BF16 first (the baseline's order) | 0.933 (0.929 to 0.933) | 0.836 (0.823 to 0.855) | 0.623 (0.606 to 0.636) | 0.815 (0.815 to 0.820) |
| F11 first | 0.928 (0.713 to 0.942) | 0.829 (0.827 to 0.833) | 0.618 (0.616 to 0.621) | 0.813 (0.813 to 0.847) |
| 250 ms of warm-up per kernel | 0.935 (0.933 to 0.944) | 0.837 (0.837 to 0.865) | 0.625 (0.623 to 0.643) | 0.827 (0.821 to 0.840) |
| `MTLMathModeSafe` | 0.932 (0.930 to 0.942) | 0.828 (0.828 to 0.861) | 0.619 (0.619 to 0.640) | 0.818 (0.812 to 1.193) |

- **On AC power the Pro is stable.** Order, warm-up and math mode moved no median by more than 1.5%. `MTLMathModeSafe` costs nothing measurable: gate_up F11 took 142.1 µs against 141.8 µs.
- **lm_head F11 was slow in 2 of the 15 runs that timed it.** In one full run, three of its five timed command buffers took 3.9 to 4.2 ms against 3.65 ms. In one F11-first run, where lm_head F11 is the first GEMV work of the process, all five took 4.2 to 5.9 ms. The ratios were 0.86 and 0.71. Three more runs had one slow command buffer of the five (3.9 to 5.2 ms), which their medians do not show. This is the case that moved most on the Ultra. The thermal state was nominal both times and the cause was not found.
- **Warm-up changed nothing on AC power and a lot on battery.** The probe's four warm-up cells for gate_up (0, 10, 50 and 250 ms) gave 0.829 to 0.830 in the session. A test run earlier the same day, on battery power, gave 0.49, 0.49, 0.64 and 0.84 for the same cells. That was one run, its energy mode was not recorded and its result was not kept. It suggests that a GPU that is not held at full speed needs more than 50 ms of work to get there, and that F11 loses more than BF16 until it does. The baseline's own warm-up lasts 37 to 66 ms on the Pro and would last about 10 ms on the Ultra, computed from its lm_head time. Whether this explains the Ultra's 0.58 to 1.33 is open until the Ultra runs the `gemv-warm` configuration and the probe.
- **Threadgroup size is a small effect.** F11 is 4.9% (lm_head) and 4.3% (gate_up) slower with 256 threads than with 128, and 1.4% to 2.5% faster with 64. BF16 stays within 1.1%, except dense, which is 2.4% slower with 32 threads and 3.2% faster with 256. The probe's kernels at 128 threads are 0.9% to 1.4% slower than the originals.
- **Exception density sets the ratio.** For gate_up it is 1.04 without exceptions, 0.95 at 0.5%, 0.83 at 1.5%, 0.68 at 5%, 0.62 at 10% and 0.63 at 16%. At 16% every SIMD-group reads the exception list directly and F11 is 2% faster than at 10%, where every group stages it. The cost is the branch per exception code, not the staging. At 10%, lm_head falls from 0.93 to 0.69 and dense from 0.82 to 0.61.
- **The dispatcher's kernels**, on real expert weights in the same session: `dec4w_s0` runs gate_up at 1.217 times BF16 (1.216 to 1.219) and `dec4b_s0` runs down at 1.144 times (1.126 to 1.153). The scalar pair is at 0.731 and 0.787. This is a separate measurement and qualifies nothing.
- **One number differs from the first baseline.** BF16 GEMV beside pread kept 93.0% of its solo throughput (92.7% to 93.3%), against 101.7% in the baseline and 99.7% on the Ultra. Not looked into.

No kernel file that was there before changed, so nothing needs requalification. The probe compiles its own file, [phase0_probe_kernels.metal](../../metal/bench/phase0_probe_kernels.metal), and each size returned the original kernels' output bit for bit before it was timed.

Open: a session on the Ultra, which needs its owner and does not hold up Phase 4; a session on battery or in Low Power Mode, to confirm the warm-up effect in a recorded run; the cause of the slow lm_head runs.

### P4.0 — Decode groundwork

The [M5 Pro groundwork report](phase4-groundwork.md) covers the indexed binding table, resident staging, auxiliary dispatches and the CPU reference for the next step.

### P4.1 — Decode and capture routes

Integrate the remaining layer work described above, embedding and n-gram reads, the output head and sampling. Start with LRU and prefetch off. Track the last GPU submission per slot generation in debug builds. Inject an early release, a timeout and uncertain completion to verify rejection, pin handling and quarantine. Capture [real routes](route-trace.md) with model, sample and token IDs. Report measured decode time separately from replay estimates and record the first divergence against available CUDA captures.

### P4.2 — Measure the cost of misses

- Replay identical traces with fixed warm-up and at least two comparable runs per mode in one session. On Ultra try 100%, 67%, 40% and 20% of main experts where safe. Verify full residency after warm-up by counting demand misses. A smaller Ultra cache controls capacity only. On Pro include a reduced budget under pressure.
- Sweep 4/8/12 readers, then compare LRU with decaying usage and prefetch off with one-layer prediction. Use the [simulator](cache-sim.md) to screen longer lookahead before implementing it. Preserve demand priority and measure speculative reads adopted, cancelled, wasted or late.
- Track hit rate, SSD bytes/token, slot wait p50/p95/p99, GPU time, memory pressure and token time p50/p95. Require identical replay outputs and repeatable latency gains without worse tail latency before changing defaults.
- Study [mlx-serve](https://github.com/ddalcu/mlx-serve/tree/main/src/sdk/weights/streamed) for scheduling ideas while retaining bit-exact weights. Compare MTLSharedEvent with host waits only if traces show blocking. Measure end-to-end savings and rerun lifetime fault tests.

### P4.3 — Cross-device validation

Checks 1 and 2 [passed on the M5 Pro](phase4-suite.md). The CUDA comparison and the Ultra run are pending.

Once the benchmark interface can decode the same samples, run [checks 1 and 2](../../CONTRIBUTING.md) for one model on Pro and request the same run on Ultra. Archive each sample's `NAME.ids.json` and `NAME.json` with the run manifest. [Upstream accepts branch-only data on Apple Silicon](https://github.com/joyzhang14-14/STBLarge/discussions/22#discussioncomment-20518268). Track CUDA token parity independently and mark unavailable comparisons as pending.

## Open when Phase 4 starts

Two of these have changed since. Phase 4 captured three [real traces](phase4-m5pro-decode.md#the-traces) and measured the [capacity](phase4-decode-loop.md#memory) with the whole model loaded. The [simulator on those traces](phase4-cache-candidates.md) kept LRU, no prefetch and F11 storage. Whole decodes at both capacities then [kept 5,120 slots](phase4-device-comparison.md): 6,144 are faster and made the system compress memory.

- **Real route traces.** None has been captured, so the eviction policy, the prefetch default, the F11-against-BF16 storage question and every hit rate are undecided. The capture recipe is in [route-trace.md](route-trace.md); the [simulator](cache-sim.md) and the replay take a captured trace as they are. Phase 4 will produce real routes on the Mac itself.
- **The cache's capacity**, once the memory of KV, recurrent state and n-gram rows is known.
- **GPU time rises with misses** and under memory pressure. Between 100% hits and 17 misses a token it went from 8.5 ms per token to 11.6 to 12.5 ms in the archived session, and from 8.6 to 14.0 ms in an earlier one. The cause was not measured.
- **Timing differs between sessions.** The same configuration measured 40.1 ms, 33.6 ms and 35.7 to 37.0 ms per token in three sessions, while two runs of one session agree within 4%. Compare timings only inside one session.
- **The spin poll, early launch of cached experts, and a stand-in for the non-MoE work of a layer** were left out. The first would save 1.0 to 1.6 ms per token.
- **Route selection on the device.** Even one wait per layer leaves about 5.7 ms per token outside the GPU. Removing it means selecting routes and resolving slots on the GPU, which needs new kernels and so a new qualification of the pinned kernel file.
