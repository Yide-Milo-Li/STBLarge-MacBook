# Expert cache: host side

The [expert cache](../../stbl/metal/cache/expert_cache.h) streams routed experts from the F11 store into the slots of one buffer, where the Metal kernels read them in place. This page covers the part that runs on any host: slots, keys, reads, eviction and the rules that keep a slot safe while a batch reads it. The Metal binder, the device parity tests and the replay driver are not written yet.

The cache does not know Qwen4 or Metal. It reaches the rest through three interfaces:

| Interface | Supplies | Metal side (planned) |
|---|---|---|
| `SlotCatalog` | where a key's slot is in the store, and the CRC32C of each of its two blocks | the weight store's `locate_expert` |
| `ByteSource` | the bytes | [PosixFiles](../../stbl/metal/cache/posix_files.h): `pread`, with `F_NOCACHE` and no read-ahead on macOS |
| `SlotBinder` | validation and device binding of one block | `Dispatcher::bind_f11_k_block` |

A key is (group, layer, expert). Only group 0, the main layers, is cached; a key of another group is refused.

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

`acquire` pins the slots that are ready and starts a demand read for every key that holds no slot. A miss takes a free slot, or evicts the least recently used slot that nothing depends on. If no slot can be taken the call fails and the lease stays empty. `wait` accepts a timeout and reports which key is still loading.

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

A load runs on a reader thread: one read of the whole slot, the CRC32C of each block against the catalog's value, then the binder for block 0 and block 1. Reads, checks and bindings of different slots run at the same time; the cache's lock is not held across them.

A failed load ends every lookup that waits on it. The message names the key, the stage, the slot, the file and the offset:

```text
layer 1 expert 5: read failed for slot 0 generation 1, file L01.f11 offset 496: short read: 48 of 96 bytes
```

The stages are `read`, `crc`, `bind` and `publish`. File names appear without their directory.

## Prefetch

`prefetch` takes guesses for a later layer. A guess that already holds a slot is held, so the round's own reads cannot evict it. A guess that holds none is read at lower priority than any demand read, if a slot can be taken; otherwise it is skipped and counted. At most `prefetch_round` guesses are outstanding.

The `acquire` of the guessed layer settles its guesses:

- A routed guess counts as a prefetch hit. If its read is still queued or under way, the lookup joins it and the read moves ahead of every prefetch.
- A guess that was read and not routed is wasted and becomes least recently used. If no reader has started it, its read is dropped and the slot is free at once. If the read is under way, the slot stays taken until the read lands and is then freed without binding, unless a lookup or a new guess asked for the key in the meantime.

`drop_prefetch` settles every outstanding guess as not routed.

## Agreement with the simulator

The cache follows the [cache simulator](cache-sim.md) step for step: a layer's routes end most recently used in rank order, misses take slots in rank order, a wasted prefetch becomes least recently used. The host test replays 75 combinations of trace shape, prefetch mode and capacity through a real cache and requires the simulator's evictions, in order, and its hit, miss, prefetch and waste counts. A policy and capacity chosen in the simulator therefore describe what the cache will do, as long as every read lands before the next layer, which the simulator assumes.

The simulator holds a layer's routes only until the next layer starts. The replay will keep two route sets pinned at once, so `pinned_routes` defaults to 2 and the cache refuses a capacity below `top_k × pinned_routes + prefetch_round`.

Only LRU is implemented. The eviction order sits behind [EvictionPolicy](../../stbl/metal/cache/eviction.h), so the CUDA engine's tail scan can be added if real traces show a gain.

## Threads

Every method may be called from any thread. The binder and the byte source are called from the reader threads without the cache's lock, for several slots at once. The catalog is called under the lock and must not call back into the cache. The caller keeps the buffer, the catalog, the source and the binder alive longer than the cache. A lease that is dropped without `release` keeps its pins.

## Tests

```sh
make -C stbl/metal/cache test-host test-sanitize
```

`test-sanitize` runs the address and undefined-behavior build of every test, then the thread-sanitizer build of the cache test. [test_cache.cpp](../../tests/metal/cache/test_cache.cpp) uses a fake store and a fake binder and covers the slot table, the LRU order, every refusal at setup and at lookup, pins against eviction, each load failure, reuse and stale pins, quarantine, the two read priorities, prefetch cancellation, the replay against the simulator, four threads that evict and reuse slots under each other, and real files through `PosixFiles`.
