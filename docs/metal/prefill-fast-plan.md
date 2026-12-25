# Reusable expert planning for Qwen4 Metal prefill

Set `STBL_METAL_LAYER_PREFILL=1` and `STBL_METAL_PREFILL_FAST_PLAN=1` to try
the [host planner](../../stbl/models/qwen4_moe/metal/prefill_fast_plan.h).
The [layer pass](device-prefill.md) reads the second switch once per eligible
call. Unset, empty, `0`, `01` and every other value except the single character
`1` keep the [reference scheduler](../../stbl/models/qwen4_moe/metal/reference/prefill.h).
Chunked prefill remains the default. Single steps and verification blocks
keep their existing code paths.

Use [`--arm fast-plan`](prefill-combinations.md) in a profile to check
the diagnostic build. The `fast_plan_layers` counter must equal the number
of layers times the number of spans, including the last partial span.

The planner reserves one group per expert and one position/rank pair per
route at full span capacity. Those tables already count toward the span
budget. They stay allocated across all layers and spans of the call, including
a short final span. If reservation runs out of memory, the caller can use
chunked prefill before committing a pending block. Once the pass starts, a
failure still requires recovery as described in [Space and recovery](device-prefill.md#space-and-recovery).

The planner validates all routes before the first lease. It rejects duplicate
experts within one row and groups repeated uses across rows. Residents run
first. Within each class, larger groups run first and lower expert IDs break
ties. Each job keeps its original position and rank. Sequential planning
emits one callback per lease. With the pipeline active, one callback exposes
the entire ordered union so the existing decoder can acquire the next batch.
The planner skips the simulator's slot selection and pin bookkeeping.
`ExpertCache` still owns the real leases, eviction order and generations.

## Host checks

Run from the repository root with a C++17 compiler.

```sh
make -C stbl/metal/engine CXX=g++ \
  test-prefill-fast-plan test-prefill-fast-plan-sanitize bench-prefill-fast-plan
```

The [differential test](../../tests/metal/decode/test_prefill_fast_plan.cpp)
compares callback boundaries, groups, lease splits and every job with the
reference. It also checks malformed routes, residents of other layers,
callback failures and reuse with allocations disabled. To exercise real
cache ownership on a converted four-layer fixture, set `CKPT` to its
absolute path and run on Apple Silicon.

```sh
STBL_METAL_PREFILL_FAST_PLAN=1 make -C stbl/metal/engine CKPT="$CKPT" \
  test-layer-prefill test-prefill-pipeline test-prefill-span-faults
```

On x86-64 WSL with g++ 13.3, a CPU dispatcher and grouped F11 disabled,
the three fixture checks passed. With 80 slots, MTP enabled and a 17-position
prompt split into 16 and 1, both planners produced identical logits, session
bytes, ordered cache keys and hit/miss counts after prefill and the next
step. This held on cold and repeated calls with the pipeline off and on.

## Timing scope

The [microbenchmark](../../tests/metal/decode/bench_prefill_fast_plan.cpp)
uses synthetic routes for 40 layers, 256 experts and eight ranks. Each timed
pass includes table allocation, copying membership and sampling the output
in a callback. Five ABBA rounds yield ten samples per planner. The reported
unit is microseconds per layer. The pipeline case measures the full-union
callback without issuing reads.

Across three WSL runs with 776 positions, 50% resident probability and skewed
routes, sequential medians ranged from 49.15 to 61.20 µs for the reference
and from 20.90 to 31.72 µs for the experiment. Host load was uncontrolled.

A 4,096-position prompt at the default 64 MiB budget needs six spans, or
240 plans over 40 layers. Saving about 28 µs on each would take roughly 7 ms
off a prompt whose layer pass took [about 84 s](device-prefill.md#m5-pro-span-measurements)
on the M5 Pro. That is far below the spread between repeated runs.

Native Metal correctness, prompt latency and
[both decode windows](prefill-qualification.md) still need device checks.
