# Wide BF16 projections for Qwen4 prefill

This standalone experiment compares one tiled GEMM with one BF16 GEMV per
position. It uses the GDN dimensions from the production-shape config in
the [decode fixture](../../tests/metal/decode/fixture/config.json).
Weights and input vectors are deterministic synthetic BF16 data.

| Projection | Weight rows | K | Input to stage |
| --- | ---: | ---: | --- |
| QKV | 8192 | 2048 | Mixed attention input |
| Z | 4096 | 2048 | Same input as QKV |
| Output | 2048 | 4096 | Gated, normalized recurrent output |

## Reproduce the checks

Run from the repository root. The host tests require a C++17 compiler.

```sh
make -C stbl/metal/engine -j2 test-wide-gdn-host
make -C stbl/metal/engine -j2 test-wide-gdn-host-sanitize
make -C stbl/metal/engine test-wide-gdn-mutations
```

On Linux under WSL, the host tests compiled the [shader](../../stbl/models/qwen4_moe/metal/kernels_qwen4_wide_gdn.metal)
as C++ and compared it with the ordered CPU reference. The simulator runs
each SIMD group in descending lane order and records the operands needed
for lane zero. It checks the gather, both rows of each tile, every FP32
sum, BF16 rounding and the scatter. Each kernel runs on copies of exactly
the ranges its dispatch declares, so the sanitizer build also reports an
access outside them. The [mutation check](../../tests/metal/decode/test_wide_gdn_mutations.py)
changes the shader or the encoder and requires the sanitizer build to fail
as expected. None of this can verify Metal compilation, device arithmetic,
barriers, register use or timing.

For a native run, use an Apple Silicon Mac with Metal 3.2. The following
dry run shows the build and the shader paths.

```sh
make -j2 -n -C stbl/metal/engine test-wide-gdn bench-wide-gdn
```

Run each target separately with `-n` removed. Start with `test-wide-gdn`
for device parity. Then run `bench-wide-gdn` on a quiet machine on AC
power and save the complete output, exit status and revision. Both native
targets take the Metal benchmark lock. The engine install collects the
new source through its model shader wildcard. Only the standalone driver
loads the auxiliary library. The decoder and its pinned kernels stay on
their existing paths.

## Read a run

The driver records the device, compiler, math settings, both shader hashes
and seed. It captures 32 split projections with FP32 traces and checks
each active prefix against the same device's results byte for byte. The
inputs include signed zeros, subnormals, extreme finite values, cancellation,
ties in both directions, a product that overflows unless the add is fused
and a row whose products are all negative zero. See the [numerical contract](numerical-contract.md).
The active lengths are 1, 7, 8, 9, 15, 16, 17, 31 and 32. The driver also
forces a single position through each of the two wider kernels.

Each `parity` line identifies the function and reports the tile width
written by that kernel. The driver checks both against the requested
width and checks the completed dispatch count. Missing kernels, bad
ranges, unexpected paths or differing bits fail the run. Discard timings
from any run that fails or encounters memory pressure.

For each matrix and length the benchmark warms both paths, then records
four untraced samples in split, tiled, tiled, split order. A split sample
has width zero. Pair samples 0 and 1, then 3 and 2. Compare `elapsed_s`
within each pair. It covers batch creation, encoding, GPU work and the
wait for completion. `commit_s` starts at commit and `gpu_s` covers the
command buffer on the GPU. Allocation, initialization and byte checks
fall outside these intervals.

## Staging and scheduling limits

The [encoder](../../stbl/models/qwen4_moe/metal/wide_gdn_projection.cpp)
accepts independent banks of at most eight contiguous positions. Split
GEMV uses the banks directly. The tiled path gathers one bank per dispatch,
runs one GEMM and scatters one bank per dispatch. Overlapping scratch
ranges tell the dispatcher where to insert barriers. For `n` positions,
`scratch_bytes` covers `2 * n * (K + rows) + 8` bytes, including a dummy
trace binding and the kernel's width word. A parity trace uses a separate
`4 * n * rows` bytes. Keep every bank and the scratch allocation live
through completion. Discard a failed batch without submitting it.

[LayerPrefill](../../stbl/models/qwen4_moe/metal/layer_prefill.cpp) reuses
entry, attention and exit storage after each eight-position group. A wider
schedule would need to retain the mixed inputs and residuals, project QKV
and Z, then consume each group in causal order. Convolution and recurrence
must see the previous group's fold. Save each gated result before reusing
its scratch, project the collected outputs, then resume the exits. The
experiment stops at the projection boundary. It leaves that schedule,
state updates, decode and `kForwardWidth` unchanged.

Only device parity and measurements of both the full GDN stage and an
untraced prompt can support a production change. The projection benchmark
does not measure either workload.
