# Batch expert lookups during layer-wise prefill

Set both `STBL_METAL_LAYER_PREFILL=1` and `STBL_METAL_PREFILL_BATCH_LOOKUP=1` to try the batched lookup on an eligible Qwen4 prompt. Only the exact string `1` enables it, and each eligible pass reads it once before its first span. Unset the second variable to keep layer-wise prefill with one `find` per expert. Unset both to return to the chunked default. The lookup switch has no effect on path selection, chunked prefill or decode.

## What the scheduler sees

[LayerPrefill::experts](../../stbl/models/qwen4_moe/metal/layer_prefill.cpp) orders the routed union using one membership hint per expert. For each layer of each span, [ExpertCache::layer_membership](../../stbl/metal/cache/expert_cache.cpp) takes the cache mutex once and copies a byte per expert into a stack buffer bounded by `kMaxRouterExperts`. It releases the mutex before the caller fills `residents`. Each entry keeps its main-layer key and a `last_use` of 0 or 1.

The query matches `find(key) != kNoSlot` at one instant. A slot counts while reading, binding or ready. Failed loads and quarantined slots leave the key absent. Main and MTP layer numbers are local to their groups. Invalid groups and layers yield zeros. A null or short output buffer fails without a write.

The snapshot can go stale immediately. Concurrent loads or evictions could occur between individual calls to `find` in the control. With batching, a competing reader may wait for the whole scan. The query allocates nothing, returns no slot or generation, and leaves counters, LRU order and pins alone. Each scheduled batch still acquires and waits for its own lease before using any slot.

## Host checks

Run from the repository root under WSL with GCC and GNU Make.

```sh
build=$(mktemp -d)
make -C stbl/metal/engine \
  BUILD="$build" CXX=g++ test-prefill-batch-lookup test-prefill-batch-lookup-sanitize \
  test-prefill-batch-lookup-tsan bench-prefill-batch-lookup
```

The [host test](../../tests/metal/decode/test_prefill_batch_lookup.cpp) checks bounds, allocation failure injection, group and layer isolation, policy order and ownership. It pauses a read and a bind before failing each one, then retries. During concurrent eviction, exactly one of two keys must hold the only slot in every snapshot.

The [fixture test](../../tests/metal/decode/test_prefill_batch_lookup_fixture.cpp) runs a full span and a one-position tail through the real layer pass on a converted `decode --write-fixture` checkpoint. With and without the pipeline, both lookups must give the same leases, slot generations, LRU order, cache counters, logits and first decoded token. Set `FIXTURE` to the checkpoint. On Linux, set `MOCK_DISPATCHER` and `MOCK_FLAGS` to a CPU dispatcher as well.

```sh
make -C stbl/metal/engine \
  BUILD="$build" CKPT="$FIXTURE" test-prefill-batch-lookup-fixture
```

The fixture compares batch lookup and the [reusable planner](prefill-fast-plan.md) separately and together against both options off. It has run only on a CPU dispatcher. To verify activation, use [`--arm batch-lookup`](prefill-combinations.md) with a diagnostic build and check that `batch_lookup_layers` counts every layer of every span.

The microbenchmark reports host nanoseconds per layer for an idle cache with zero, half and all experts present. Each sample scans one layer 20,000 times. Both arms build the same resident entries and check their contents. The order is find, batch, batch, find. Timings exclude setup, environment parsing, scheduling, I/O and device work.

## Device decision

Compare the default chunked path in the previous and candidate libraries as well. Changes to shared cache code can affect compiler inlining even with the switch off. A within-library comparison cannot detect this effect.

Host timings cannot establish a change in prompt or decode speed. Before considering adoption, check same-open token, logit and state parity and compare against both ordinary layer-wise and chunked prefill on Metal. Measure the first 128 retained decode tokens and the next 128 separately. Reject a regression beyond either window's repeat noise in any ABBA session or in the pooled samples for any case, regardless of prefill time or memory use.
