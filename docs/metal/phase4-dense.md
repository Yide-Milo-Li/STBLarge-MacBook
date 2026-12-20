# Phase 4.1.2 — the gated residual on the device

**Every gated-residual site of the real checkpoint matches the ordered host reference bit for bit on Apple M5 Pro.** 1,296 sites (16 positions, two sites in each of 40 layers and the final mixer) gave 66.5 million values with no difference of any kind. The fused write-back and norm gives the same bits as the two separate kernels and takes 1.1 µs less GPU time, so the decode loop will use it.

## What was added

| File | Content |
|---|---|
| [`kernels_dense.metal`](../../stbl/metal/compute/kernels_dense.metal), [`dense.h`](../../stbl/metal/compute/dense.h) | `gemv_bf16_rows`: a BF16 GEMV with one thread a row, for the shapes the pinned kernel refuses |
| [`kernels_qwen4.metal`](../../stbl/models/qwen4_moe/metal/kernels_qwen4.metal) | The grouped norm, the low-rank activation, the stream mix, the write-back, and the write-back fused with the next norm |
| [`gated_residual.h`](../../stbl/models/qwen4_moe/metal/gated_residual.h) | Shape checks, the scratch layout of a mix and the encoders |
| [`test_dense.cpp`](../../tests/metal/decode/test_dense.cpp) | The device test |

Both kernel files are auxiliary libraries with their own hashes. `kernels.metal` and its pin are unchanged.

One shape of the model needs the new GEMV: the up projection of a site, 8,192 rows of 256. It keeps the order of `gemv_bf16_ref`. The other projections of a site run on the pinned kernel.

A site is six dispatches: the norm, the down projection, the inject projection, the activation, the up projection and the mix. The final mixer has no inject projection.

## Contraction

`MTLMathModeSafe` lets the compiler fuse a multiply and an add written in one statement. The kernels write them as separate statements and carry `#pragma STDC FP_CONTRACT OFF`. `check_contraction` runs a probe kernel when the libraries load. It fails if the compiler fused `a * b + c` or did not fuse `fma(a, b, c)`. The probe passed on the M5 Pro.

At the model's sizes the gated residual does not depend on this. Its norm multiplies a sum by 1/2,048, which is exact, and every other product is rounded to BF16 before it is added. The recurrence of Phase 4.1.3 does depend on it.

## How a value is judged

The test computes the reference of every device vector from the vectors the device read. A value is

- **exact** when it equals the reference;
- **anchored** when it equals the reference once that starts from the device's own FP32 `rsqrt`, SiLU or sigmoid, and this FP32 value is within `kExpMaxUlp` (3 ULP) of the host's;
- **underflow** when it equals the reference run with subnormals flushed to zero, in results only or in results and operands;
- **unexplained** otherwise. The test fails on the first one.

The kernels trace the FP32 values for this: the sum of squares and the inverse RMS of every stream, the SiLU of the activation and every sigmoid of the mix. The reference has the matching steps (`hc_square_sums`, `hc_scale`, `lowrank_silu`, `hc_mix_sigmoids`, `hc_mix_from`) and an `Underflow` argument for the two flushed executions. The GEMVs must be exact.

## Results on the M5 Pro

macOS 27.3, Apple clang 21.0.0, AC power, revision `1fa5936`.

| Run | Values | Anchored | Underflow | Unexplained |
|---|---:|---:|---:|---:|
| Synthetic sites, three shapes | 3,393,504 | 14 | 7,860 | 0 |
| Checkpoint, 16 positions, 1,296 sites | 66,516,288 | 0 | 0 | 0 |

The largest distance from the host's function was 0 ULP for `rsqrt` and 2 ULP for SiLU and for the sigmoid. The device flushes subnormals: the synthetic cases plant zeros, subnormal words and gates far enough out for 234 subnormal sigmoids, and all 7,860 differing values there equal a flushed execution. The checkpoint's values never reach that range.

On the checkpoint every device vector also equals the vector the host decode recorded for the same site: norm, down, inject, activation, gate, mix, inject scale and write-back, 1,296 of 1,296 each (1,280 where the mixer has none). A second run over four positions gave the same result.

The token IDs are the 43 prompt IDs and the first greedy IDs of the Phase 4.1.1 serial capture. The site inputs (the streams, the attention outputs and the MoE outputs) come from the host decode of those positions.

## Fusing the write-back with the norm

`qw_hc_combine_norm` writes a sublayer's output back and norms the result in one dispatch. Its thread layout sums the squares in packs of eight columns, the order the reference uses for a norm after a write-back.

| | GPU time per write-back and norm |
|---|---:|
| Two dispatches | 4.31 to 4.37 µs |
| Fused | 3.24 to 3.28 µs |

Each number is the median of 200 batches of 32 copies, the two forms alternating, on the real inputs of layers 0, 20 and 39. The second run gave the same values. In the first run layer 0 was measured first and read 7.7 and 5.9 µs; the GPU was still ramping up. The machine was not idle: a CPU job of another session had just ended and the load average was 4.4.

The outputs, the norm and the traced FP32 values of the fused kernel equal those of the separate kernels at every site of both runs. That meets the rule set before the measurement: identical bits and a repeatable gain. The gain is 1.1 µs at 79 places a token, about 0.09 ms. The write-back before the n-gram layer stays on its own, because that layer norms after its update.

A norm and a mix together take 41 µs of GPU time a site, 3.3 ms over a token's 81 sites. The two projections read 8.4 MB of weights, for which the Phase 0 bandwidth model gives 36 µs.

## Host checks

The private CPU stand-in of the dispatcher runs the kernels' own source through a shim that executes threadgroups on host threads, with barriers, threadgroup memory and SIMD-group shuffles. The test passed there on the synthetic sites and on a five-layer synthetic checkpoint, also under ASan and UBSan. The stand-in is not in the repository.

## Not covered

- **The decode loop.** The sites ran one at a time from host vectors. Chaining them through a token is Phase 4.1.6.
- **Staged weights.** The test copies the checkpoint's BF16 tensors to the device. The F11 resident store was checked word for word in Phase 4.0 and is not on this path.
- **A quiet machine.** The timings ran just after another session's CPU job. They are GPU times and agreed across two runs, but no session with the machine idle was measured.

## Reproduce

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/engine test-reference
make -C stbl/metal/engine test-dense
# One token ID a line; the measurements used the IDs of the Phase 4.1.1 serial capture.
make -C stbl/metal/engine test-dense CKPT="$CKPT" IDS=ids.txt POSITIONS=16
```

The checkpoint run took 8 seconds at 15.5 GB. The raw logs stay in the measuring checkout's build directory.
