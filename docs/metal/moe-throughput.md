# Resident MoE execution on Metal

This experiment measures one Qwen4 main-layer MoE sublayer with its input and weights already in shared memory. It excludes attention, embedding, token sampling, SSD reads, expert loading and weight conversion. The vectors are deterministic test inputs with real checkpoint weights. They do not reproduce a prompt's activation distribution.

## Execution paths

- The existing two-submission interface keeps the CPU router. Its router and sublayer use 1 and 23 dispatches. Independent dispatches can overlap, with buffer barriers before conflicting accesses. The default dispatcher uses the qualified `kernels.metal` and its original threadgroup sizes. Only the experimental targets load `throughput.metal`, whose modified dec4 kernels use smaller threadgroups. This source is outside the GD qualification. The benchmark rows named GD bind both variants explicitly and do not go through the policy.
- [qwen4_router_logits_host](../../stbl/models/qwen4_moe/metal/route_select.h) moves the router matrix-vector product to the CPU for one input. Pass CPU-readable BF16 weights and input after all writers finish. Feed the 256 BF16 logits to `select_routes`, resolve the eight slots, then submit the usual 23-dispatch sublayer once. This trades CPU work for one fewer GPU submission and wait. The host projection keeps the reference's 32 ordered FMA chains, reduction tree and round-to-nearest-even conversion. It retains host gradual underflow. Metal can flush subnormals, so equivalence on ordinary vectors does not establish identical results for all bit patterns.
- [encode_moe_sublayer_fused](../../stbl/models/qwen4_moe/metal/moe_sublayer.h) uses one submission with GPU top-k and 10 dispatches with BF16 shared weights, or 11 with packed W shared weights. Slots share buffers per projection and a common exception window. The caller supplies the candidate set before routing. Always check the result of `wait()` before consuming output. Missing experts, invalid routes or invalid W exception cursors invalidate the submission. GPU softmax can differ from CPU softmax near rounding boundaries. The benchmark tests the selected IDs, weight error and final BF16 words separately.
- [run_moe_batch](../../stbl/models/qwen4_moe/metal/moe_batch.h) takes independent BF16 inputs in contiguous rows of 2,048 elements. It computes router logits and shared outputs, calls the CPU selection routine for every row, packs by selected expert and runs tiled gate/up, SwiGLU and down. The final gather follows each input's original rank order. The projection kernels reuse decoded weights and preserve the single-column FMA and reduction order. Padding is internal. A missing selected expert fails the call. Use one workspace per concurrent call and retain the input and resident buffers until the synchronous call returns. Copy outputs before reusing the workspace.

The host projection, GPU routing and grouped batching are opt-in. CPU route selection remains the default. Use the original ready-slot interface for split buffers, per-slot exception windows, traces, streaming or requests where the resident set is unknown.

GPU routing is experimental and outside the [numerical contract](numerical-contract.md). The contract requires the same route membership, rank and rounded weights as the host router and has no rule for a device softmax. On the benchmark inputs the GPU router's FP32 weights were up to 3 ULP from the host's on the 48 archived cases and up to 4 ULP on the 6,144 dynamic vectors, and no rounded weight changed. A difference of that size can move a weight across a BF16 rounding boundary on other inputs, so `encode_moe_sublayer_fused` is not guaranteed to reproduce the two-submission output bit for bit.

The [dependent L38 case](moe-chain.md#l38-rounding-and-recovery) reproduced a BF16 weight change with just one FP32 ULP of error. The checked chain validates the rounded weights on the host and replays the affected layers before returning a result.

## Single-input execution

The fused path accepts one position. Its first dispatches compute the router logits and the scalar shared gate. Route selection can then overlap the shared gate/up projection. The shared SwiGLU can run alongside routed gate/up. After routed SwiGLU the two down projections can overlap, and the final dispatch waits for both.

The optional [dependent MoE chain](moe-chain.md) adds a checked multi-layer path with reusable projection tables. The following describes the original uncached path.

One routed projection can address any of the resident slots. The dispatcher checks the common Metal objects once per projection and validates each slot's allocation identity, size, range, shape and exception metadata. It takes a binding token for each F11 slot through the normal GEMV validator and checks every token again at commit. The 256-slot descriptor table uses a separate Metal buffer per dispatch. The in-flight ledger records every candidate range directly. Duplicate reads cost some extra ledger space, but inserting the list no longer needs a quadratic search. No routing decision or validation result is reused across inputs.

## M5 Pro single-input measurements

On the local `d464d71-dirty` build with Metal source SHA-256 `6ce3ac2dd012ea9ad53142270dbb4d9a630711c37e11b7d53173808fc58acb4a`, the host projection cut median wall time by about 21%. The 10× single-input target was missed. These are measurements of a resident MoE sublayer. They do not establish token generation speed or qualify a new default kernel pair.

| Run | Main layer | GD wall p50 (µs) | Host projection wall p50 (µs) | GD / host | GD wall p95 (µs) | Host projection wall p95 (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 504.81 | 397.69 | 1.269× | 554.83 | 413.21 |
| 1 | 19 | 505.92 | 398.79 | 1.269× | 554.96 | 412.61 |
| 1 | 39 | 505.81 | 398.29 | 1.270× | 557.36 | 411.36 |
| 2 | 0 | 501.83 | 397.33 | 1.263× | 552.69 | 412.25 |
| 2 | 19 | 503.25 | 398.54 | 1.263× | 556.93 | 412.68 |
| 2 | 39 | 505.58 | 398.96 | 1.267× | 554.77 | 413.01 |

Each run used the same 6,144 vectors with 256 experts available per layer. Within a layer the benchmark ran serial BF16, explicit GD and then the host projection in separate loops. Each ratio uses the unrounded medians from the same run and layer. Each run compared 1,572,864 logits, the top-eight ranks and FP32 weights, and all output words against serial BF16 with zero differences. Serial BF16 wall p50 was 1.30–1.31× the host path’s wall p50. This comparison changes both the projection location and expert weight format.

The four accepted timing runs used the previous binary, the new binary twice, then the previous binary. Each ran on AC power at nominal thermal state with no swap activity. Three previous-binary attempts with 504, 160 and 4 swap-ins were excluded and repeated. Both binaries used the same Metal source. The experimental GPU path reached 1.25–1.27× the same-run GD wall speed and 0.980–0.993× its GPU speed. Compared with its own previous implementation, the experimental path improved by 1.18–1.23× in median wall time. These cross-build comparisons pair the first two and last two accepted runs. They do not affect the host projection results.

An independent probe measured a 127.21 µs median wall time for a single no-op submission and wait. A separate GPU read probe rotated through 12 buffers of 42,352,640 bytes each, the packed bytes of eight experts plus BF16 router and shared weights, excluding exceptions. Its median GPU time was 150.50 µs. Each probe used 960 samples. Both measurements exceed the roughly 50 µs wall budget for 10× on this workload. They describe this dispatch and memory access pattern. They cannot be added together or treated as hardware limits.

## Reproduce

From the repository root on a Metal-capable Mac with the checkpoint and sibling `.f11` and `.f11res` stores available, run the following commands. Use AC power and run the benchmarks sequentially after other tests finish.

```sh
export CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-host test-sanitize test-metal test-selection-host
make -C stbl/metal/compute test-ready-slots test-real-faults test-selection-negative
make -C stbl/metal/compute test-throughput-metal
make -C stbl/metal/compute test-resident
make -C stbl/metal/compute test-real MODE=full
for run in 1 2; do
  make -C stbl/metal/compute bench-throughput JSON="../../build/metal/compute/resident-$run.json" || break
done
```

The `test-resident` target checks real-checkpoint packed W, the host projection and selection on 48 archived cases, experimental GPU routing and multi-column projections without a timing run. It requires the same checkpoint as the benchmark. The full checkpoint sweep exercises the original sublayer interface. It does not exercise the optional host projection on every layer.

The benchmark writes one JSON report per invocation and runs [check_throughput.py](../../tests/metal/compute/check_throughput.py). The checker recomputes counts, minima, linearly interpolated percentiles, means and ratios from the series. It checks the kernel hash and the reported correctness and environment gates. Use the strict flags below to require a specific performance goal. The default check accepts valid measurements even when a target is missed.

```sh
python3 -B tests/metal/compute/check_throughput.py --kernels stbl/metal/compute/throughput.metal \
  stbl/build/metal/compute/resident-1.json --require-resident-b1-10x
python3 -B tests/metal/compute/check_throughput.py --kernels stbl/metal/compute/throughput.metal \
  stbl/build/metal/compute/resident-1.json --require-grouped-wall-10x
python3 -B tests/metal/compute/check_throughput.py --kernels stbl/metal/compute/throughput.metal \
  stbl/build/metal/compute/resident-1.json --require-b1-10x
```

## Read the results

- **All-resident single-input latency** compares `B1_dynamic_host_L*` with `B1_dynamic_gd_L*` on the same 2,048 inputs per layer. Every sample runs a single input and a single sublayer. Wall time includes projection, CPU selection, slot lookup, encoding, submission and completion. GPU time excludes CPU work. The control uses Metal for the router projection. Both paths select on the CPU and explicitly request GD for the eight chosen experts. After timing, the benchmark compares all logits, ranked IDs, FP32 weight bits and BF16 output words with the serial BF16 control. The checker divides same-build GD p50 by host-projection p50. The `--require-resident-b1-10x` gate requires wall and GPU ratios to reach 10 on **each** of layers 0, 19 and 39. Reports without a host projection cannot pass this gate.
- **Experimental GPU selection** uses `B1_dynamic_fused_L*` with all 256 descriptors. The checker prints its own ratios against same-build GD. These results cannot qualify the host path.
- **Single-position latency** uses 48 archived routing cases, each with eight preloaded selected slots. Compare `B1_fused_single_cb_bf16sh` with `refactored_B1_complete_sublayer_gd` for the current build. The separate historical 10× test requires both GPU and wall p50 to reach one tenth of P2.7.6 GD forward (291.44 and 628.94 microseconds). This is a cross-build reference. Those medians come from the first P2.7 selection, which ran with serial encoders. The [current selection](phase2.7-m5pro.md) measured 209.00 and 504.77 microseconds on the concurrent dispatcher.
- **Dynamic throughput** uses all 256 resident experts on each of layers 0, 19 and 39. Each layer has 2,048 independent vectors seeded with `0x82130000 + layer * 65536 + column`. For each weight format, there is one serial measurement per vector and 16 measurements of the same complete batch, alternating the format order. Each timed batch is checked against serial BF16 for expert IDs, FP32 weight bits and BF16 outputs after the timer stops. The same vectors also run individually through the GPU router with all 256 slot descriptors, including descriptor validation in wall time. This baseline requires exact rank, rounded BF16 weight and BF16 output parity and records unrounded FP32 weight drift separately. The ratio divides mean serial GD wall time by mean batched F11 wall time per real input. All three layers must reach 10× to pass the grouped wall target. The report also gives the ratio against the all-resident fused baseline in `wall_throughput_vs_fused`. GPU time sums command-buffer durations. Wall time includes CPU routing, packing, encoding, submission and waits. Compare `grouped_dynamic_bf16_L*` with `grouped_dynamic_L*` to isolate the effect of the weight format.
- **Fixed routes** replay the same eight experts and weights on multiple columns without the router. The 40-sublayer samples use independent inputs and reuse scratch. Neither workload measures autoregressive latency or full-model tokens per second.
