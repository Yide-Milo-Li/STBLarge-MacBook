# Phase 4.1.2 and 4.1.3 — the gated residual and GDN on the device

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

At the model's sizes the gated residual does not depend on this. Its norm multiplies a sum by 1/2,048, which is exact, and every other product is rounded to BF16 before it is added. The GDN recurrence does depend on it.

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

## Phase 4.1.3 — GDN layers

**Every GDN layer of the real checkpoint matches the ordered host reference on the M5 Pro once the reference starts from the device's own `exp`, `log1p` and sigmoid values.** 30 layers over 50 positions gave 1,500 steps and 894 million values, the recurrent state after every step among them, with none unexplained. A step takes about 0.3 ms of GPU time on a warm device.

### What was added

| File | Content |
|---|---|
| [`kernels_qwen4.metal`](../../stbl/models/qwen4_moe/metal/kernels_qwen4.metal) | `qw_gdn_conv`, `qw_gdn_l2norm`, `qw_gdn_gates`, `qw_gdn_recurrence`, `qw_gdn_output` |
| [`gdn.h`](../../stbl/models/qwen4_moe/metal/gdn.h) | The layouts of a layer's kept state and of a step's vectors, and `encode_gdn` |
| [`dense.h`](../../stbl/metal/compute/dense.h) | `encode_projection`: the pinned GEMV where it takes the shape, `gemv_bf16_rows` elsewhere |

A step is ten dispatches: four input projections, the convolution, the L2 norm of the queries and keys, the gates, the recurrence, the output norm and the output projection. A layer keeps 2.1 MB between positions: three rows of convolution inputs and the FP32 state of 32 heads of 128 × 128. A sequence starts from zeroed bytes. The state is updated in the step itself.

The recurrence multiplies and adds without fusing, in eight sums a row as the reference does. The Metal language has no `log1p`. The softplus of the gates uses `log(u) * (x / (u - 1))` with `u = 1 + x`, which restores what the addition rounded away.

### How a step is judged

The test reads the layer's state before a step and every vector after it. The reference then recomputes the step from what the device read. Four more functions are checked by distance, each against the host's function of the device's own argument: `exp` of `A_log`, `exp` and `log1p` of the softplus, the sigmoid of `b`, and `exp` of the decay. The recurrence and the output norm start from the traced device values and must then match exactly, or match a flushed execution. `log1p` is a logarithm, a division and a multiplication, so its limit is 6 ULP; the others keep `kExpMaxUlp`.

### Results on the M5 Pro

Revision `ca4e306` for the counts, `b6ecc4a` for the warm timing.

| Run | Steps | Values | Underflow | Unexplained |
|---|---:|---:|---:|---:|
| Synthetic layers, two shapes, two gate scales, 64 positions each | 256 | 77,169,532 | 0 | 0 |
| Checkpoint, 16 positions | 480 | 286,233,596 | 0 | 0 |
| Checkpoint, 50 positions | 1,500 | 894,479,990 | 0 | 0 |

The largest distances were 0 ULP for `rsqrt`, 2 ULP for SiLU, the sigmoid and `exp`, and 3 ULP for `log1p`.

Against the vectors the host decode recorded for the same 50 positions, the projections and the convolution are identical at all 1,500 steps. The recurrence's output is identical at 977 steps, the gated output at 1,051 and the layer's output at 1,254. The rest follows from the device's `exp` and `log1p`: a decay that differs by an ULP changes the FP32 state, and the state is kept. These steps are the ones the comparison from the device's values settles.

### GPU time

| | Median | 10th to 90th percentile |
|---|---:|---:|
| A step, layer 0 | 287 and 299 µs | 282 to 337 µs |
| A step, layer 38 | 300 and 337 µs | 285 to 453 µs |
| Its five projections alone | 254 to 276 µs | |

200 batches back to back after 96 warm-up batches, the whole step and the projections alternating, in two runs. The projections read 67 MB of weights, for which the Phase 0 bandwidth model gives 0.29 ms. The five kernels of the layer add 30 to 60 µs.

The checked steps of the same runs read 0.69 and 1.3 ms. Tens of milliseconds of host work lie between them, and the GPU clocks down. That number does not describe a decode, where a token's batches follow each other.

The load average was 2.8 to 3.8 during these runs. In one of them the write-back timings of the gated residual read up to three times their earlier values; the fused form stayed at three quarters of the separate one in every reading.

## Host checks

The private CPU stand-in of the dispatcher runs the kernels' own source through a shim that executes threadgroups on host threads, with barriers, threadgroup memory and SIMD-group shuffles. The test passed there on the synthetic sites and GDN steps and on a five-layer synthetic checkpoint, also under ASan and UBSan. The stand-in is not in the repository.

## Not covered

- **The decode loop.** The sites and the GDN layers ran one at a time from host vectors. Chaining them through a token is Phase 4.1.6.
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

The checkpoint run with both parts took 23 seconds at 15.8 GB for 16 positions and 66 seconds at 27.7 GB for 50. The raw logs stay in the measuring checkout's build directory.
