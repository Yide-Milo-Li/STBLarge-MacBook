# Ready expert slots on Metal

A [ReadyExpertSlot](../../stbl/models/qwen4_moe/metal/routed_experts.h) describes two projections already on the device. The router supplies eight logical expert IDs and FP32 weights in rank order. The slots may arrive in any order. Resolve IDs within one layer and keep each ID unique. The buffer and its byte slice locate a block. `physical_slot` is a diagnostic label.

## Load and pin

1. Validate the group, layer, ID and generation in the loader. The compute descriptor has no layer or generation. Copy the validated packed bytes into an idle range. Keep the global exception list immutable, including eight zero slack bytes.
2. Call [Dispatcher::bind_f11_k_block](../../stbl/metal/compute/dispatcher.h) on each projection with its 64-bit byte offset, rows, K, global exception base and length. Set the matching `ReadyProjection` fields, including `kGlobalList` and the full exception slice. Publish the new generation only after both bindings succeed. A failed replacement leaves the slot unavailable. The call checks every exception code of the block (`F11KBlockCheck::kFullScan`). A streamed slot whose bytes matched the store's CRC32C is bound with `kRecords` instead, and its views then need the [exception guard](expert-cache.md#the-exception-guard) after the list; `ExpertStream` does both.
3. Pin the generation before encoding. Serialize pin acquisition with replacement. Keep the dispatcher, device buffers, bindings, inputs, resident weights, scratch and outputs alive until completion. Protect CPU accesses separately. The dispatcher cannot intercept writes through `contents()`.

## Submit a sublayer

Run [encode_router](../../stbl/models/qwen4_moe/metal/moe_sublayer.h) in its own batch. Commit and wait, then call `select_routes` on the BF16 logits at `scratch_slice.offset_bytes + layout.logits_bf16`. Pin the eight slots for that selection. The example assumes `req` already holds the router's input, scratch, router and shared weights, a separate output and the final shape. The caller owns the pins outside this function.

```cpp
#include "models/qwen4_moe/metal/f11_policy.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

bool run_pinned(const Dispatcher &device, MoeSublayerRequest req,
                const RouteSelection &routes, const ReadyExpertSlot (&slots)[8],
                ComputeError &err) {
    req.slots = slots;
    req.slot_count = 8;
    F11Policy::selected(device).bind(req);
    if (!set_routes(req, routes, err)) return false;
    CommandBatch batch;
    MoeSublayerPlan plan;
    GemvTiming timing;
    if (!device.begin_batch(batch, err) ||
        !encode_moe_sublayer(device, batch, req, plan, err) ||
        !device.commit(batch, err)) return false;
    return device.wait(batch, timing, err);
}
```

[F11Policy](../../stbl/models/qwen4_moe/metal/f11_policy.h) also binds a standalone `RoutedExpertsRequest`. Choose the policy once per dispatcher and bind it after setting the shape. The [M5 Pro decision](phase2.7-m5pro.md) applies only to the recorded device capabilities (including maximum buffer length), shader SHA-256, MSL 3.2, safe math, precise functions and disabled fast math. The routed shape must match hidden 2,048, intermediate 512, 256 experts and top eight. The full request also requires shared intermediate 512.

Any mismatch selects scalar F11 for both projections. For explicit rollback call `F11Policy::scalar().bind(req)`. Both policies overwrite both variant fields, leave storage untouched and require no report files. Requests default to scalar until the caller binds a policy or sets variants directly. BF16 projections ignore these fields.

The router adds one dispatch. A complete second batch contains 23 dispatches. With known routes and just the routed branch, use `encode_routed_experts` for 18 dispatches. Both encoders leave submission and completion to the caller.

Use `routed_scratch_layout` or `moe_sublayer_layout` for the actual shape and trace flags. For the untraced Qwen4 shape, input and scratch offsets are 16-byte aligned. Each output holds 4,096 bytes. Routed scratch takes 57,344 bytes and complete scratch takes 69,136 bytes including the routed region. Two simultaneous sublayers need disjoint scratch totaling 138,272 bytes before padding, plus disjoint outputs. Keep writes clear of every resident range, including slots omitted from the request.

## Completion and reuse

A successful wait releases one consumer. Retain shared slots until the last consumer completes. Destroy a cancelled batch before dropping its pins. Destroying a committed batch waits for completion but loses its status. Quarantine resources if completion is uncertain. A foreign dispatcher cannot wait on a batch. An `in_flight` conflict at commit leaves the batch open for retry after the conflict clears. A binding changed since encoding invalidates the batch. Discard it, rebuild both bindings after replacement, and encode a fresh batch.

## Reproduce the handoff test

From the repository root, run

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-ready-slots CKPT="$CKPT" SEED=1 PAIR=selected
make -C stbl/metal/compute test-ready-slots CKPT="$CKPT" SEED=1 PAIR=scalar
make -C stbl/metal/compute test-ready-slots CKPT="$CKPT" SEED=1 PAIR=all
```

The `selected` acceptance test requires the qualified device and an actual GD plan. It fails if the policy falls back. The `scalar` test forces SS through the rollback API. With `all`, the [replay](../../tests/metal/compute/test_ready_slots.cpp) checks `SS`, `GS`, `SD` and `GD` explicitly. Pass one of these codes to test a single pair. The [fixture](../../tests/metal/compute/ready_slots.h) checks main layer 0, input 0 against the pinned route archive. A second request uses the same input scaled by one half. Both routers must select the same IDs and produce independently verified outputs. The fixture pins the group as a unit on one host thread. Phase 3 owns cache synchronization, I/O and eviction.

The target checks the latest report at `stbl/build/metal/compute/phase2-ready-slots.json` against its copy under `runs/<run_id>/`. The report records the requested mode, effective pair, rank map, buffer indices, byte ranges, route bits and output digests for each placement. These correctness checks make no performance or kernel selection decision.
