# Phase 3 handoff: what the decode loop gets

Phase 3 leaves Phase 4 an expert cache that streams routed experts from the F11 store into one Metal buffer, and a driver that shows how to use it: the [streaming MoE replay](moe-replay.md). This page lists what a decode loop has to call, what it must not do, what the cache holds in memory, what a layer costs, and why the defaults are what they are. The measurements behind it are in the [Phase 3 report](phase3-m5pro.md).

Everything here was measured on synthetic route traces. The mechanics and their costs carry over. The hit rates do not, so the eviction policy and the prefetch default are still open ([below](#open-when-phase-4-starts)).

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

`pinned_routes` is the number of route sets a caller keeps pinned at once, and the cache refuses a capacity below `top_k × pinned_routes + prefetch_round`. The replay pins one set at a time, because the batch that reads layer L's slots completes before layer L + 1's routes are known. A decode loop that keeps two layers' experts in flight needs 2, which is the default.

The cache holds the main group only. MTP experts are refused as keys and stay outside it.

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

The per-token times of the MoE sublayers, with and without misses, are in the report.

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

## Open when Phase 4 starts

- **Real route traces.** None has been captured, so the eviction policy, the prefetch default, the F11-against-BF16 storage question and every hit rate are undecided. The capture recipe is in [route-trace.md](route-trace.md); the [simulator](cache-sim.md) and the replay take a captured trace as they are. Phase 4 will produce real routes on the Mac itself.
- **The cache's capacity**, once the memory of KV, recurrent state and n-gram rows is known.
- **The dispatcher's binding table is searched linearly.** Binds and encoding slow down with the number of bound slots (the last row of the cost table; encoding rose from 0.95 to 1.45 ms per token). An index is worth adding before the loop grows.
- **GPU time rises with misses** and under memory pressure. Between 100% hits and 17 misses a token it went from 8.5 ms per token to 11.6 to 12.5 ms in the archived session, and from 8.6 to 14.0 ms in an earlier one. The cause was not measured.
- **Timing differs between sessions.** The same configuration measured 40.1 ms, 33.6 ms and 35.7 to 37.0 ms per token in three sessions, while two runs of one session agree within 4%. Compare timings only inside one session.
- **The spin poll, early launch of cached experts, and a stand-in for the non-MoE work of a layer** were left out. The first would save 1.0 to 1.6 ms per token.
- **Route selection on the device.** Even one wait per layer leaves about 5.7 ms per token outside the GPU. Removing it means selecting routes and resolving slots on the GPU, which needs new kernels and so a new qualification of the pinned kernel file.
