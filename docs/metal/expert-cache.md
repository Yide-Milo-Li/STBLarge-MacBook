# Expert cache

The [expert cache](../../stbl/metal/cache/expert_cache.h) streams routed experts from the F11 store into the slots of one buffer, where the Metal kernels read them in place. Most of this page covers the part that runs on any host: slots, keys, reads, eviction and the rules that keep a slot safe while a batch reads it. [Metal side](#metal-side) covers the catalog, the binder and what is checked when.

The cache does not know Qwen4 or Metal. It reaches the rest through three interfaces:

| Interface | Supplies | Metal side |
|---|---|---|
| `SlotCatalog` | where a key's slot is in the store, the CRC32C of each of its two blocks, and its [side data](#exceptions) if the cache has any | `StoreSlotCatalog`, read once from the weight store |
| `ByteSource` | the bytes | [PosixFiles](../../stbl/metal/cache/posix_files.h): `pread`, with `F_NOCACHE` and no read-ahead on macOS |
| `SlotBinder` | validation and device binding of one block | `MetalSlotBinder`, which calls `Dispatcher::bind_f11_k_block` |

A key is (group, layer, expert). Group 0 is the main layers. Group 1 is the draft (MTP) layer, and only a cache opened with it (`mtp_layers` above 0) takes its keys. With [4-bit drafts](README.md#drafts-in-4-bits) the engine opens it without. A key of any other group is refused. Layers are numbered within their group.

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

`acquire` pins the slots that are ready and starts a demand read for every key that holds no slot. A miss takes a free slot, or evicts the least recently used slot that nothing depends on. If no slot can be taken the call fails and the lease stays empty. `wait` accepts a timeout and reports which key is still loading. Each leased slot says whether its key was cached (`cached`), whether through the prefetch hinted for the layer (`prefetched`), and whether it was ready when `acquire` returned (`ready`), so a caller can count the lookups that had to wait. A slot that was ready is pinned from then on, and a batch may read it before `wait`.

## Slot rules

[slot_table.h](../../stbl/metal/cache/slot_table.h) enforces these rules, because the dispatcher cannot see host writes into a slot.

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

A reader loads the whole slot and its side data and checks every CRC32C against the catalog before binding blocks 0 and 1 in order. The cache releases its lock during reads, checks and bindings. When neither queue has work, a cache hit leaves sleeping readers alone.

On an Apple M5 Pro with unified memory, 4,374,528-byte slots, uncached reads and eight reader threads, `ExpertStream` lets each reader run the parts of a load at once: the reads of the slot and of its side data, then their checks. All checks finish before the first bind. If several fail, the error still names block 0 first. Other configurations run one part after the other. `ExpertStreamConfig::slot_crc`, or `--slot-crc` in the decoder test program, sets one of the two for a run.

A failed load ends every lookup that waits on it. The message names the key, the stage, the slot, the file and the offset. A main expert's reads as below, and a draft expert's also names the MTP group:

```text
layer 1 expert 5: read failed for slot 0 generation 1, file L01.f11 offset 496: short read: 48 of 96 bytes
```

The stages are `read`, `crc`, `bind` and `publish`. File names appear without their directory.

## Prefetch

The decoder can project the next router on the current MoE input during initial cache fill. Set `STBL_METAL_PREFETCH_FILL=1` for the Metal library or pass `--prefetch-fill` to the decoder test program. The default is off: with drafts on, the mode made the prompt of three short samples 2% to 4% faster and the decode after it slower, so every complete answer took longer, by 0.1% to 1.6% in eight pairs of runs.

The decoder uses `Admission::kFreeOnly`. The cache checks for a full round of free slots while holding the same lock that reserves them. If the round cannot fit, the whole hint is skipped. A guess cannot displace a resident expert. The real router still runs at every layer and selects the experts and weights used for computation. An external route callback takes precedence. The test program rejects combining this option with `--oracle`.

`prefetch` takes guesses for a later layer. A guess that already holds a slot is held, so the round's own reads cannot evict it. A guess that holds none is read if a slot can be taken; otherwise it is skipped and counted. Its read starts only while no lookup waits for one, because both would share the drive. At most `prefetch_round` guesses are outstanding. Near the smallest capacity the cache accepts, guesses are also skipped while the reads of wasted ones still hold slots, so that the pinned routes keep theirs.

The `acquire` of the guessed layer settles its guesses:

- A routed guess counts as a prefetch hit. If its read is still queued or under way, the lookup joins it and the read moves ahead of every guess.
- With a [protected segment](prefill.md#segmented-lru-in-decode), a routed guess stands where a miss would, behind the slots that were routed twice.
- A guess that was read and not routed is wasted and becomes least recently used. If no reader has started it, its read is dropped and the slot is free at once. If the read is under way, the slot stays taken until the read lands and is then freed without binding, unless a lookup or a new guess asked for the key in the meantime. The cache counts such a read in `revived_reads`.

`drop_prefetch` settles every outstanding guess as not routed.

### Guesses in decode

After the prompt the decoder reads up to six likely experts of the next layer while the GPU works on the present one, also in place of cached experts. `STBL_METAL_PREFETCH_DECODE` turns this on (`1`) or off (`0`). Unset, it is on for the 48 GiB M5 Pro with at least 1,024 slots. It stays off if every expert is resident or `STBL_METAL_PREFETCH_FILL=1` is set. The output is the same either way, because the real router still picks the experts of every layer.

The next layer's router runs once more, on the streams as they are after this layer's attention, through the norm and the mix of the next MoE site. That input lacks this layer's experts and the next layer's attention. The present layer's own MoE input, which prefetch on fill uses, needs no norm and mix but ranks the experts less well.

[ExpertGuess](../../stbl/models/qwen4_moe/metal/expert_guess.h) decides which of them are worth a read. It counts how often an expert without a slot was routed after all, by its distance from the eighth logit of its best column and by the number of forwards since the layer last routed it. An expert is read if that happened in at least a quarter of the cases, the likeliest first. The counts start empty with the model and follow the text.

[Measurements](results.md#guesses-in-decode).

## Ready experts first

A layer that waits for reads does not leave the GPU idle. Right after `acquire`, the decoder commits
an early batch with the gate/up projections, the SwiGLU and the down projections of the experts that were `ready`, for every position
that routes to them. The layer's next batch has the same for the other experts, then the weighted sums and the rest as usual. The
draft layer does the same. This is on for the 48 GiB M5 Pro, and `STBL_METAL_EARLY_EXPERTS` turns it on (`1`) or off (`0`) elsewhere.
[Measured](results.md#ready-experts-first) alone it gains 3% to 7%.

Every rank writes its own part of the scratch, and the sums read the parts in the router's order. The split therefore does not show in
any bit of the output, and no expert is computed twice.

- The next batch is committed as soon as the reads have landed, even if the early one still runs. `Dispatcher::commit_after` allows that
  for one named batch. Both are on one queue and Metal tracks their buffers, so the GPU finishes the early batch first.
- The lease covers both batches. Its slots are released only after both have ended, also when a read fails or misses its deadline. If
  the end of either is unknown, all slots of the lease are quarantined.
- The GPU is [kept awake](results.md#a-gpu-that-stays-awake) only after the early batch has ended.
- An early batch needs at least `kMinEarlyJobs` [jobs](../../stbl/metal/engine/stbl_api.cpp), one for each position that an expert is for.

With `STBL_METAL_WAIT_STATS=1` the engine prints one line for the main layers and one for the draft layer when it closes:

```text
[metal-early] main batches N experts N jobs N gpu_ms T overtaken N idle_ms T
```

`overtaken` counts the early batches that still ran when the last read had landed. `idle_ms` is the time from the end of the others to
the end of their reads. The `[metal-wait]` line leaves early batches out.

## Capacity

A caller may keep two route sets pinned at once, so `pinned_routes` defaults to 2, and the cache refuses a capacity below `top_k × pinned_routes + mtp_pins + prefetch_round`. `top_k` is the most keys one `acquire` takes. `ExpertStream` sets it to the model's top-k times the positions of a forward, 64 for the engine library's eight. `mtp_pins` is zero unless the stream includes the draft layer, which then reserves the model's top-k slots for a draft lease held beside the main routes.

The Qwen4 Metal library needs at least 128 slots, 136 with the draft layer unless it keeps its experts [in 4 bits](README.md#drafts-in-4-bits). Prefetch on fill adds eight to either minimum, guesses in decode six.
For [explicit limits](README.md#memory), the clients call `stbl_metal_open_with_limits`, which takes the same arguments as
`stbl_open`. Older clients can set CUDA's server defaults even on a Mac, so the original entry point ignores those variables.
Both entry points honor a positive fixed slot count.

The budgeted path samples free pages plus pageable file-backed pages after staging the main weights. It counts speculative
pages once and excludes anonymous pages that would need compression or swap. It subtracts buffers still to be allocated,
including decoder state and workspaces, MTP weights, any layer-wise prefill allowance, and the list of all exceptions where
the slots do not carry [their own](#exceptions).
The span needs at most one full context. After sizing the cache, optional recency records may use the remaining
space up to the configured prefill limit. An environment change after open cannot enlarge the prefill allowance.
It then deducts headroom and the host session allowance. The resulting slot buffer also has to fit the device's buffer
limit, the requested cache maximum and the default capacity. Rounding down to whole slots keeps the buffer within budget.

### Slots that come and go

`STBL_METAL_ELASTIC_SLOTS=1` lets the cache grow while the Mac has free memory to spare and gives the memory back when it runs
out. It is off by default, and the output is the same either way. It needs automatic sizing: with `--experts N` the cache keeps its N slots.
It never goes below the slots it opened with. `STBL_METAL_ELASTIC_MAX=N` (5,120), `--cache-max-gib` and the number of experts bound it above.

On the 48 GiB M5 Pro 4,608 slots decode code 7% to 12% faster than the 3,927 that it opens with, and 5,120 slots 10% to 15%. Whether
they fit depends on the day. Runs that left 1.09 GiB of free memory or more compressed nothing. Runs that left 0.15 and 0.06 GiB made macOS
compress 5,594 and up to 318,645 pages of other programs, although 13 GiB of cached files were there to drop. The pressure level stayed
normal all the time. So [the policy](../../stbl/metal/engine/elastic_policy.h) looks at free memory without the file cache and at the count
of compressed pages, once a second:

| Sample | Slots |
| --- | --- |
| The cache is full and still misses, a step leaves 1.5 GiB free, and 1 GiB more than the reserve free or file-backed | 64 more, at most every two seconds |
| Less than 1 GiB free, or free and file-backed memory below the reserve | back what is missing |
| More than 1 MiB compressed, or a pressure warning | back half of the extra slots, or as much as was compressed |
| Pages swapped out, or critical pressure | back all extra slots |

The reserve is the engine's headroom with `--reserve`, the session allowance and what the engine's own buffers still have to fill. After slots
went back, the cache does not grow for 30 seconds, and twice as long each further time, up to ten minutes. `STBL_METAL_ELASTIC_FREE_GIB`
replaces the 1.5 GiB for measurements. 0 leaves the decision to the alarms.

The opening slots stay one buffer. The others come in segments of 64, each with a buffer of its own for the slots and one for their exceptions, because
Metal makes a whole buffer resident with its first use. `ExpertCache::remove_segment` gives up the segment whose experts are worth least to
the eviction policy. It takes only one in which every slot is free or evictable. A segment with a slot that is pinned, awaited, held, loading or
quarantined stays. Slots keep their generations while they are gone, so a stale pin is refused after they have come back. The protected
segment of the LRU, retention and the checks of free slots follow the present count, `ExpertCache::capacity()`.

[A helper thread](../../stbl/metal/engine/elastic_slots.h) takes the samples, allocates a segment, writes to each of its pages and frees what
came back. The thread that runs the model only adds or removes segments between two forwards, and between two layers of a layer-wise prompt. While no
call runs, the helper gives slots back by itself and sends one tiny batch, as macOS takes a released buffer's memory only with the next
GPU work of the process.

With `STBL_METAL_WAIT_STATS=1` one line at the end says what happened, and `stbl_metal_elastic_slots(model, uint64_t *out, int n)` gives
the numbers during a run:

```text
[metal-elastic] slots N at open, N most, N at the end | segments of 64: added N returned N refused N late N, experts dropped N | returned for reserve N compression N pressure N swap N | ms between forwards T longest T, helper T
```

`refused` counts segments that got no memory, `late` the times a segment in use had to stay until a later call.

`make -C stbl/metal/engine test-elastic-policy` needs no device. With a small converted checkpoint, `test-elastic-slots`,
`test-elastic-decoder` and `test-elastic-output CKPT=FIXTURE IDS=FIXTURE/ids.txt` check the helper, failures while slots change, and the output
bit for bit. `probe-slot-memory` shows how macOS treats the memory of such buffers.

### Queries

For diagnostics, `stbl_metal_cache_budget(model, uint64_t *out, size_t n)` returns 8 for an open model and writes up to
`n` values in order. They are available bytes, pending bytes, headroom including the requested reserve, session allowance,
bytes per slot with its exceptions, slots, minimum slots and the user cap in bytes (zero if unset). Without automatic limits only
the three slot fields are set. The values describe the decision at open, even after the cache fills. Only the slots are those of the moment in
a cache whose [slots come and go](#slots-that-come-and-go).

The [eviction policy](../../stbl/metal/cache/eviction.h) uses LRU during prefill, and in decode without MTP unless asked otherwise. With [segmented LRU](prefill.md#segmented-lru-in-decode),
hits move to a protected prefix of the same list and misses enter immediately behind it. At the limit, the oldest protected
slot becomes the newest unprotected one. With MTP the limit falls on misses and recovers on hits. Eviction still scans from the back and skips ineligible slots in both segments.
Protection changes eviction order without pinning keys, allocating a second list or displacing any slots.

## Metal side

[ExpertStream](../../stbl/models/qwen4_moe/metal/expert_stream.h) owns the cache buffer, the exceptions and the cache for Qwen4's routed experts. After `wait` reports a lease ready, `ready_slots` turns it into the `ReadyExpertSlot` values the encoders take:

```cpp
std::unique_ptr<ExpertStream> stream;
ExpertStreamConfig cfg;
cfg.capacity = 4096;
if (!ExpertStream::open(dispatcher, store, cfg, stream, error)) fail(error);

RouteLease lease;
std::vector<ReadyExpertSlot> slots;
if (!stream->cache().acquire(keys, 8, lease, error)) fail(error);
if (stream->cache().wait(lease, -1, error) != WaitResult::kReady) fail(error);
if (!stream->ready_slots(lease, slots, error)) fail(error);
// req.slots = slots.data(). Encode, commit and wait for the batch.
stream->cache().release(lease);
```

`ready_slot` checks each one: the slot must be ready and pinned, hold the lease's key and be of the lease's generation.

### Exceptions

F11 keeps an exponent that misses its row's window as a byte of its own in `exc.bin`. That is 3% of the values, 89 KB for a usual
expert and 116 KB for the largest. For all 10,496 experts it is 935 MB, while a 48 GiB machine caches fewer than a third of them.
So each slot carries the exceptions of its own expert in a second buffer, 116 KB a slot. The reader takes the 16 KiB pages around
an expert's exceptions, checks their CRC32C and lays out each block's part with a zero guard behind it. This adds 2.4% to the bytes of a load.
The store's index has no checksum for `exc.bin`, so opening reads the file once and records one for each expert.

A cache of more than about 8,000 slots needs less memory with the whole list, and gets it. With drafts off, the list
ends before the MTP experts. `STBL_METAL_SLOT_EXCEPTIONS=0` asks for the list and `1` for the slots, for comparisons.

### What is checked, and when

This follows the CUDA engine ([f11_store.cu](../../stbl/core/f11_store.cu)), which verifies the store when it opens it and streams experts without a check per slot.

| When | Check | Cost |
|---|---|---|
| Conversion | `make -C stbl/metal/weights verify MODE=full`: every block decoded and compared with the checkpoint | once per store |
| `ExpertStream::open` | `WeightStore::verify` in sample mode: one random expert of every layer file, both blocks, against the checkpoint's words | once per run |
| `ExpertStream::open` | The store checks the size of `exc.bin`. The loader reads the prefix used by the enabled layers and records a CRC32C for each expert. Only the sampled ranges get a word comparison at open. The block CRCs exclude this file | once per run |
| Every load, reader thread | CRC32C of each block against the store's index, and of the exceptions against the value from open | 0.39 ms per slot |
| Every load, reader thread | bind by the row records alone (`F11KBlockCheck::kRecords`): shape, bounds, records chained over exactly the block's exception range | O(rows) |

The full scan (`F11KBlockCheck::kFullScan`) also counts the exception codes of every row against its record. It costs 4.41 ms per slot on one thread of an M5 Pro, which is slower than the drive delivers slots, so a streamed block skips it. `ExpertStreamConfig::block_check = kFullScan` brings it back for a run. Blocks that are not streamed are bound with the full scan as before. Measured by the device test on the M5 Pro over 112 loads on eight reader threads, in two runs with different seeds: a load spends 0.40 ms on the CRC32C of its two blocks and 7 µs on the two binds by records, against 5.03 ms on the two full scans.

### The exception guard

A block bound by its records can hold more exception codes than they count only if its bytes match the store's CRC32C and the store itself is wrong. A kernel thread then walks past its own exceptions: it decodes k/8 values of a row, each of which may claim one exception byte, and the dec4 kernels read two aligned words from the cursor's word. The overrun is at most k/8 + 8 bytes past the block's exception range (`f11_k_records_overrun_bytes`).

- The dispatcher refuses a view of a records-bound block, with field `exceptions`, unless its exception slice extends that far past the block's range.
- `ExpertStream` keeps a zeroed guard after the exceptions of each block in a slot's area, or after the last byte of the whole list (272 bytes for Qwen4).

With the guard, a kernel that reads the bound exceptions directly (`stage_words` 0, which includes the qualified pair) stays inside the slice whatever the block's codes say. Its output is then wrong, as it would be on CUDA, whose kernels read the list without a bound. A variant with `stage_words` above 0, such as the scalar rollback pair, would read past its staged copy in threadgroup memory in that case, which Metal leaves undefined. Nothing short of the full scan closes that, so a run that must rule it out sets `block_check = kFullScan`.

## Threads

Every method may be called from any thread. The binder and the byte source's `read_at` are called from the reader threads without the cache's lock, for several slots at once. The catalog and the byte source's `name` are called under the lock and must not call back into the cache. The caller keeps the buffer, the catalog, the source and the binder alive longer than the cache. A lease that is dropped without `release` keeps its pins.

## Tests

```sh
make -C stbl/metal/cache test-host test-sanitize
```

`test-sanitize` runs the address and undefined-behavior build, then the thread-sanitizer build. Both need no device. [test_cache.cpp](../../stbl/metal/tests/cache/test_cache.cpp) uses a fake store and a fake binder and covers the slot table, the LRU order, every refusal at setup and at lookup, pins against eviction, each load failure, reuse and stale pins, quarantine, the two read priorities, prefetch cancellation, four threads that evict and reuse slots under each other, real files through `PosixFiles`, and the [fault source](../../stbl/metal/cache/fault_source.h).

On Apple silicon, with the pinned checkpoint and its stores:

```sh
make -C stbl/metal/cache test-metal CKPT="$CKPT"
```

[test_stream.cpp](../../stbl/metal/tests/cache/test_stream.cpp) sends eight route sets of eight real experts twice through a cache of sixteen slots. After every acquire each leased slot must hold the store's bytes, and the routed composition over the leased slots must equal the same request over directly loaded, fully scanned slots in every byte of its scratch and output. A second stream checks the slot rules on the device: a third route set cannot take pinned slots, a released or reused slot is refused, and a batch encoded before its slots were reused is refused at commit.
