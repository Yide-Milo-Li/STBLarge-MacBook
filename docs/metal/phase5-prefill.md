# P5.5 layer-wise prefill on the CPU

[HostDecoder::prefill](../../stbl/models/qwen4_moe/metal/reference/host_decode.cpp) processes a whole span at each main layer. The [ordinary forward](phase5-host.md) still accepts at most eight positions. The Metal entry points, kernels and defaults are unchanged.

## One committed pass

The decoder validates the plan and every token before committing any pending prefix. Each layer projects tiles of one to eight positions. GDN advances its convolution ring and committed recurrence in position order. QSA can project the whole tile first, but each query sees only its own prefix, including only groups complete at that position. PLE reads the absolute token history and updates its ring before the attention norm.

The layer collects every route before it runs any expert. It scatters each expert's results back to the original position and rank, so the weighted sum sees the same operands in the same order as a forward. All positions finish the layer before any position enters the next one.

The pass returns every row of BF16 logits and its greedy token. With MTP enabled, each input at position p completes the draft cache row for p − 1, including across calls. The last main streams stay in carry for their future successor. The pass leaves no reversible suffix. A numerical failure after the first state update requires reopening the decoder. It publishes neither the result vector nor the new slot table.

## Expert slots

The [scheduler](../../stbl/models/qwen4_moe/metal/reference/prefill.h) groups the whole layer by expert ID. As in [the CUDA pass](../../stbl/core/prefill_pass.cu), it runs resident experts first and orders missing experts by decreasing pair count, with lower IDs first on ties. Each expert appears in exactly one batch. The route sink receives one call per batch. Slots stay pinned through the last pair of the batch, then return to their previous pin state.

`PrefillPlan::slots` carries the simulated cache across calls. A zero `last_use` marks a free slot. A miss takes a free slot or evicts the least recently used unpinned key. Recency follows the last routed position, then layer and rank, so an early layer's final routes can outlive a later layer's early routes. To retain the entire last T positions, allow T × layers × top_k unpinned slots plus `pool_slots` for the next batch. Smaller caches can recycle those slots. A draft key and a main key with matching layer and expert IDs remain distinct.

These are simulated acquisitions. The CPU reads BF16 weights directly for each pair. This check measures neither physical reads nor asynchronous overlap and makes no prediction about Metal timing or the long-prompt gate.

## Memory budget

Set the slot table, `pool_slots` and `dense_width` before calling `prefill_scratch(count, plan)`. Supply at least the returned byte count in `plan.scratch_bytes`. The estimate includes the row descriptors, streams, injection coefficients, MoE inputs, ranked outputs, route selections and pairs. It also covers a working copy of the slots, the expert groups, batch IDs, a norm workspace and the larger of the GDN and QSA projection tiles. Increasing the prompt length grows the row buffers. Increasing the layer count does not multiply them.

The budget excludes allocator overhead, per-operator temporaries, weights, persistent sequence state, trace sinks and returned results. The logits alone require `count × vocab × sizeof(uint16_t)` bytes. An undersized budget leaves even a pending rollback window intact.

## Verification

Run from the repository root with a C++17 compiler. The [tests](../../tests/metal/decode/test_prefill.cpp) ran on x86-64 Linux under WSL2 with g++ 13.

```sh
make -C stbl/metal/engine -f Makefile -f ../../../tests/metal/decode/prefill.mk CXX=g++ -j2 test-prefill test-prefill-sanitize
```

The four-layer fixture compares spans of 1, 7, 8, 9, 11, 12, 13, 16, 17, 19 and 41 positions with consecutive forwards of eight and a short final forward when needed. The span of 19 uses 512 hidden columns. At 256 the two norm orders agree on every stream the n-gram layer leaves in this fixture, so the narrower cases cannot detect a swapped order there. It checks every recorded stage by position, every logit and greedy token, MTP hints before saving, the state CRC32C and full bytes, and seven draft predictions when enabled. Both the live and the reloaded decoder then run five more positions as one forward, roll it back to the last prompt position, repeat it keeping two positions, and take three single steps. The cases include a partially rolled-back prefix, both draft norm layouts and the eager arithmetic.

A three-layer fixture routes eight experts per position in two consecutive 13-position passes with an unverified draft between them. A separate hand-built schedule checks the order of hits and misses, concurrent pins, reuse of a single slot and invalid routes. Refusal tests cover invalid lengths, tokens, plans and warm keys, clock and position overflow, a budget short by one byte and a nonfinite output head. A counting allocator checks the scratch estimate against the live heap during the first expert lease and across projection tiles of one and eight positions.
