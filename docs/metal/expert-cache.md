# Expert cache

The [expert cache](../../stbl/metal/cache/expert_cache.h) streams routed experts from the F11 store into the slots of one buffer, where the Metal kernels read them in place. Most of this page covers the part that runs on any host: slots, keys, reads, eviction and the rules that keep a slot safe while a batch reads it. [Metal side](#metal-side) covers the catalog, the binder and what is checked when. The driver that uses it is the [streaming MoE replay](moe-replay.md).

The cache does not know Qwen4 or Metal. It reaches the rest through three interfaces:

| Interface | Supplies | Metal side |
|---|---|---|
| `SlotCatalog` | where a key's slot is in the store, and the CRC32C of each of its two blocks | `StoreSlotCatalog`, read once from the weight store |
| `ByteSource` | the bytes | [PosixFiles](../../stbl/metal/cache/posix_files.h): `pread`, with `F_NOCACHE` and no read-ahead on macOS |
| `SlotBinder` | validation and device binding of one block | `MetalSlotBinder`, which calls `Dispatcher::bind_f11_k_block` |

A key is (group, layer, expert). Group 0 is the main layers. Group 1 is the draft (MTP) layer, and only a cache opened with it (`mtp_layers` above 0) takes its keys. A key of any other group is refused. Layers are numbered within their group.

## One layer

```cpp
RouteLease lease;
std::string error;
if (!cache.acquire(keys, 8, lease, error)) fail(error);               // rank order; returns at once
if (cache.wait(lease, -1, error) != WaitResult::kReady) fail(error);  // every slot is now ready and pinned
// lease.slots()[rank] gives the slot, its generation and its offset in the buffer.
// Encode, commit and wait for the batch that reads the slots.
cache.release(lease);            // or cache.quarantine(lease) if the batch's completion is uncertain
cache.prefetch(guesses, n, error);  // optional: a later layer's likely experts
```

`acquire` pins the slots that are ready and starts a demand read for every key that holds no slot. A miss takes a free slot, or evicts the least recently used slot that nothing depends on. If no slot can be taken the call fails and the lease stays empty. `wait` accepts a timeout and reports which key is still loading. Each leased slot says whether its key was cached (`cached`), whether through the prefetch hinted for the layer (`prefetched`), and whether it was ready when `acquire` returned (`ready`), so a caller can count the lookups that had to wait.

## Slot rules

These are the caller rules of [ready-slots.md](ready-slots.md), enforced in [slot_table.h](../../stbl/metal/cache/slot_table.h) because the dispatcher cannot see host writes into a slot.

| State | Meaning | Leaves it by |
|---|---|---|
| free | holds nothing | being given to a key |
| reading | given to a key; a reader is filling it, or will | the read landing, or failing |
| binding | bytes landed; they are being checked and bound | both blocks bound, or a failure |
| ready | both blocks bound for this generation | eviction, or quarantine |
| quarantined | a batch of uncertain completion read it | never |

- A slot gets a new generation each time it is given to a key. A pin names a generation, and a pin on an older one is refused.
- A slot is written only while it is reading. A ready slot is evicted only when it has no pin, no waiting lookup and no prefetch hold.
- A slot is published only after its read, the CRC32C of both blocks and both bindings succeeded. Any failure returns it to the free list.
- A quarantined slot is never handed out, evicted or written again. It lowers the usable capacity for the life of the cache.

## Loads and failures

A reader loads the whole slot and checks both CRC32C values against the catalog before binding blocks 0 and 1 in order. The cache releases its lock during reads, checks and bindings. When neither queue has work, a cache hit leaves sleeping readers alone.

On an Apple M5 Pro with unified memory, `ExpertStream` enables concurrent block checks for 4,374,528-byte slots with uncached reads, eight reader threads and either 2,048 or 5,120 slots. Both checks finish before the first bind. If both fail, the error still names block 0. Other configurations keep the serial check, including the 4,096 slots that the library opens [above 16,384 positions](phase5-capacity.md#verify-the-m5-pro-scan-offline) on the 48 GiB M5 Pro. `ExpertStreamConfig::slot_crc`, or `--slot-crc` in the decoder test program, sets one kind of check for a run, so that a comparison of capacities or reader counts does not also compare the checks. See the [paired measurements](m5pro-compute-cache.md#block-checks).

A failed load ends every lookup that waits on it. The message names the key, the stage, the slot, the file and the offset. A main expert's reads as below, and a draft expert's also names the MTP group:

```text
layer 1 expert 5: read failed for slot 0 generation 1, file L01.f11 offset 496: short read: 48 of 96 bytes
```

The stages are `read`, `crc`, `bind` and `publish`. File names appear without their directory.

## Prefetch

The decoder can project the next router on the current MoE input during initial cache fill. Set `STBL_METAL_PREFETCH_FILL=1` for the Metal library or pass `--prefetch-fill` to the decoder test program. The default is off. This mode trades extra reads for lower initial read wait. It improved [total throughput for an initial run and one repeat](m5pro-integration.md#initial-fill-and-reuse) by 3.00% including model open and prompts. It requested 14.11% more expert loads. Repeat generation alone was 0.10% slower.

The decoder uses `Admission::kFreeOnly`. The cache checks for a full round of free slots while holding the same lock that reserves them. If the round cannot fit, the whole hint is skipped. A guess cannot displace a resident expert. The real router still runs at every layer and selects the experts and weights used for computation. An external route callback takes precedence. The test program rejects combining this option with `--oracle`.

`prefetch` takes guesses for a later layer. A guess that already holds a slot is held, so the round's own reads cannot evict it. A guess that holds none is read at lower priority than any demand read, if a slot can be taken; otherwise it is skipped and counted. At most `prefetch_round` guesses are outstanding. Near the smallest capacity the cache accepts, guesses are also skipped while the reads of wasted ones still hold slots, so that the pinned routes keep theirs.

The `acquire` of the guessed layer settles its guesses:

- A routed guess counts as a prefetch hit. If its read is still queued or under way, the lookup joins it and the read moves ahead of every prefetch.
- A guess that was read and not routed is wasted and becomes least recently used. If no reader has started it, its read is dropped and the slot is free at once. If the read is under way, the slot stays taken until the read lands and is then freed without binding, unless a lookup or a new guess asked for the key in the meantime. The cache counts such a read in `revived_reads`.

`drop_prefetch` settles every outstanding guess as not routed.

## Agreement with the simulator

The cache follows the [cache simulator](cache-sim.md) step for step: a layer's routes end most recently used in rank order, misses take slots in rank order, a wasted prefetch becomes least recently used. The host test replays 75 combinations of trace shape, prefetch mode and capacity through a real cache and requires the simulator's evictions, in order, and its hit, miss, prefetch and waste counts. A policy and capacity chosen in the simulator therefore describe what the cache will do, as long as every read lands before the next layer, which the simulator assumes.

The simulator holds a layer's routes only until the next layer starts. A caller may keep two route sets pinned at once, so `pinned_routes` defaults to 2 (the replay opens with 1 unless it is given a trace window), and the cache refuses a capacity below `top_k × pinned_routes + mtp_pins + prefetch_round`. `top_k` is the most keys one `acquire` takes. `ExpertStream` sets it to the model's top-k times the positions of a forward, 64 for the engine library's eight. `mtp_pins` is zero unless the stream includes the draft layer, which then reserves the model's top-k slots for a draft lease held beside the main routes.

Only LRU is implemented. The eviction order sits behind [EvictionPolicy](../../stbl/metal/cache/eviction.h), so the CUDA engine's tail scan can be added if real traces show a gain.

## Metal side

[ExpertStream](../../stbl/models/qwen4_moe/metal/expert_stream.h) owns the cache buffer, the resident exception list and the cache for Qwen4's routed experts. After `wait` reports a lease ready, `ready_slots` turns it into the `ReadyExpertSlot` values the encoders take:

```cpp
std::unique_ptr<ExpertStream> stream;
ExpertStreamConfig cfg;
cfg.capacity = 6857;
if (!ExpertStream::open(dispatcher, store, cfg, stream, error)) fail(error);

RouteLease lease;
std::vector<ReadyExpertSlot> slots;
if (!stream->cache().acquire(keys, 8, lease, error)) fail(error);
if (stream->cache().wait(lease, -1, error) != WaitResult::kReady) fail(error);
if (!stream->ready_slots(lease, slots, error)) fail(error);
// req.slots = slots.data(); encode, commit and wait as in ready-slots.md
stream->cache().release(lease);
```

`ready_slot` is the loader's check of [ready-slots.md](ready-slots.md): the slot must be ready and pinned, hold the lease's key and be of the lease's generation. Both projections get the global exception list and its full slice.

### What is checked, and when

This follows the CUDA engine ([f11_store.cu](../../stbl/core/f11_store.cu)), which verifies the store when it opens it and streams experts without a check per slot.

| When | Check | Cost |
|---|---|---|
| Conversion | `make -C stbl/metal/weights verify MODE=full`: every block decoded and compared with the checkpoint | once per store |
| `ExpertStream::open` | `WeightStore::verify` in sample mode: one random expert of every layer file, both blocks, against the checkpoint's words | once per run |
| `ExpertStream::open` | `exc.bin`, the exception list, is read whole into memory. The store checks the file's size. Its bytes have no checksum, and nothing checks them at open except the ranges of the sampled experts | once per run |
| Every load, reader thread | CRC32C of each block against the store's index | 0.39 ms per slot |
| Every load, reader thread | bind by the row records alone (`F11KBlockCheck::kRecords`): shape, bounds, records chained over exactly the block's exception range | O(rows) |

The full scan of Phase 2 (`F11KBlockCheck::kFullScan`) also counts the exception codes of every row against its record. It costs 4.41 ms per slot on one thread of an M5 Pro, which is slower than the drive delivers slots ([phase3-probe.md](phase3-probe.md)), so a streamed block skips it. `ExpertStreamConfig::block_check = kFullScan` brings it back for a run. Blocks that are not streamed are bound with the full scan as before. Measured by the device test on the M5 Pro over 112 loads on eight reader threads, in two runs with different seeds: a load spends 0.40 ms on the CRC32C of its two blocks and 7 µs on the two binds by records, against 5.03 ms on the two full scans.

### The exception guard

A block bound by its records can hold more exception codes than they count only if its bytes match the store's CRC32C and the store itself is wrong. A kernel thread then walks past its own exceptions: it decodes k/8 values of a row, each of which may claim one exception byte, and the dec4 kernels read two aligned words from the cursor's word. The overrun is at most k/8 + 8 bytes past the block's exception range (`f11_k_records_overrun_bytes`).

- The dispatcher refuses a view of a records-bound block, with field `exceptions`, unless its exception slice extends that far past the block's range.
- `ExpertStream` allocates the exception list with a zeroed guard after its last byte (272 bytes for Qwen4).

With the guard, a kernel that reads the bound exceptions directly (`stage_words` 0, which includes the qualified pair) stays inside the slice whatever the block's codes say. Its output is then wrong, as it would be on CUDA, whose kernels read the list without a bound. A variant with `stage_words` above 0, such as the scalar rollback pair, would read past its staged copy in threadgroup memory in that case, which Metal leaves undefined. Nothing short of the full scan closes that, so a run that must rule it out sets `block_check = kFullScan`.

## Threads

Every method may be called from any thread. The binder and the byte source's `read_at` are called from the reader threads without the cache's lock, for several slots at once. The catalog and the byte source's `name` are called under the lock and must not call back into the cache. The caller keeps the buffer, the catalog, the source and the binder alive longer than the cache. A lease that is dropped without `release` keeps its pins.

## Tests

```sh
make -C stbl/metal/cache test-host test-sanitize
```

`test-sanitize` runs the address and undefined-behavior build of every test, then the thread-sanitizer build of the cache test. Both need no device. [test_cache.cpp](../../tests/metal/cache/test_cache.cpp) uses a fake store and a fake binder and covers the slot table, the LRU order, every refusal at setup and at lookup, pins against eviction, each load failure, reuse and stale pins, quarantine, the two read priorities, prefetch cancellation, the replay against the simulator, four threads that evict and reuse slots under each other, real files through `PosixFiles`, and the fault source the replay's fault suite reads through ([fault_source.h](../../stbl/metal/cache/fault_source.h), [moe-replay.md](moe-replay.md)).

On Apple silicon, with the pinned checkpoint and its stores:

```sh
make -C stbl/metal/compute test-host test-metal
make -C stbl/metal/cache test-metal CKPT="$HOME/models/Qwen4-35B-A3B"
```

The compute targets cover the bind by records and the guard on synthetic blocks ([test_host.cpp](../../tests/metal/compute/test_host.cpp), [test_metal.cpp](../../tests/metal/compute/test_metal.cpp)). The cache target runs [test_stream.cpp](../../tests/metal/cache/test_stream.cpp): eight route sets of eight real experts go twice through a cache of sixteen slots, so slots are reused throughout. After every acquire each leased slot must hold the store's bytes, and the routed composition over the leased slots must equal the same request over directly loaded, fully scanned slots in every byte of its scratch and output. This runs for the qualified pair and the scalar pair, with the bind by records and with the full scan. A second stream checks the slot contract on the device: a third route set cannot take pinned slots, a released or reused slot is refused, a batch encoded before its slots were reused is refused at commit, and the binder refuses a block that is not where the catalog puts it. [check_stream_report.py](../../tests/metal/cache/check_stream_report.py) then checks the report at `stbl/build/metal/cache/phase3-stream.json` on its own. `PAIRS=gd,scalar` runs the qualified kernels by name on a device the policy does not qualify.
