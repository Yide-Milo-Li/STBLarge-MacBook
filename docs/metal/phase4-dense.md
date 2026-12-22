# Phase 4.1.2 to 4.1.5 — the gated residual, GDN, QSA and the n-gram update on the device

For later work on the same device, see the [decode loop report](phase4-decode-loop.md),
the [attention report](m5pro-attention.md) and the [compute and cache comparison](m5pro-compute-cache.md).
The kernels and timings below are those of the revisions each section names.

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

macOS 27.3, Apple clang 21.0.0, AC power, revision `1fa5936` ([before the rebase](revisions.md)).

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
| [`dense.h`](../../stbl/metal/compute/dense.h) | `encode_projection`: the pinned GEMV where it takes the shape, `gemv_bf16_rows` elsewhere. Since `3274f55` four shapes (4 and 256 × 8,192, 32 × 2,048 and 8,192 × 256) use the pair kernels of `kernels_dense.metal` on the measured M5 Pro profile |

A step is ten dispatches: four input projections, the convolution, the L2 norm of the queries and keys, the gates, the recurrence, the output norm and the output projection. A layer keeps 2.1 MB between positions: three rows of convolution inputs and the FP32 state of 32 heads of 128 × 128. A sequence starts from zeroed bytes. The state is updated in the step itself.

The recurrence multiplies and adds without fusing, in eight sums a row as the reference does. The Metal language has no `log1p`. The softplus of the gates uses `log(u) * (x / (u - 1))` with `u = 1 + x`, which restores what the addition rounded away.

### How a step is judged

The test reads the layer's state before a step and every vector after it. The reference then recomputes the step from what the device read. Four more functions are checked by distance, each against the host's function of the device's own argument: `exp` of `A_log`, `exp` and `log1p` of the softplus, the sigmoid of `b`, and `exp` of the decay. The recurrence and the output norm start from the traced device values and must then match exactly, or match a flushed execution. `log1p` is a logarithm, a division and a multiplication, so its limit is 6 ULP; the others keep `kExpMaxUlp`.

### Results on the M5 Pro

Revision `ca4e306` for the counts, `b6ecc4a` for the warm timing ([before the rebase](revisions.md)).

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

## Phase 4.1.4 — QSA layers

**Every QSA layer of the real checkpoint matches the ordered host reference on the M5 Pro in both forms, once the reference starts from the device's own `exp2` and sigmoid values.** Ten layers gave 580 steps and 21 million values with none unexplained: 50 positions with every position attended to, and eight positions a layer past the budget, where groups are selected. The attention is slow at long context: 0.83 ms a layer over 2,051 keys. `21a3ef0` replaced this kernel on the M5 Pro for single steps at positions 256 to 32,767 ([attention report](m5pro-attention.md#attention)).

### What was added

| File | Content |
|---|---|
| [`kernels_qwen4.metal`](../../stbl/models/qwen4_moe/metal/kernels_qwen4.metal) | `qw_norm_rope`, `qw_idx_mean`, `qw_idx_scores`, `qw_qsa_attention` |
| [`qsa.h`](../../stbl/models/qwen4_moe/metal/qsa.h) | The layouts of a layer's caches and of a step's vectors, the rotary rows, the selection, and the encoders |

A position is encoded in two parts. `encode_qsa_front` runs the four projections and the three norms with their rotation. The key norm writes the key cache row and the value projection writes the value cache row. The index projection writes one of four ring slots; when a position completes a group, the mean of the four raw keys is normed and rotated into the pooled keys. `encode_qsa_attention` runs the attention and the output projection.

The host writes the two rotary rows of a position and the list of key blocks to attend to. Up to 512 complete groups that list is every position, and the layer is one batch of nine dispatches, eleven when a group completes. Past that the list depends on the scores, which one more kernel computes. The host reads them, keeps the 512 best groups and the positions after the last complete group, and encodes the attention in a second batch. Selecting on the host follows what the routes already do. Since `21a3ef0` a single step on the measured M5 Pro profile selects on the device, in the same batch.

The attention kernel runs one threadgroup a query head. It visits the listed blocks of 128 positions in order and keeps the running maximum, the running sum and the output in the threads' registers. A block entry carries a mask of its selected slots. When the block of the current position holds no selected position, a last entry with an empty mask applies the normalization.

### How a step is judged

As for GDN, with these additions. The rotary rows and the block list must equal the reference's `rope_row` and what `idx_select` gives from the device's scores. The cache rows, ring slots and pooled keys a step does not own must be unchanged. The device traces every `exp2` (128 probabilities and one rescale factor a head and block) and every gate sigmoid. Their arguments are exact, so they are compared with the host's values directly. The reference then runs the attention from the traced values, and the device's FP32 softmax sum and output before the last rounding must equal its bits, as must the rounded output.

### Results on the M5 Pro

Revision `383ddbf`.

| Run | Steps | Selecting | Values | Anchored | Unexplained |
|---|---:|---:|---:|---:|---:|
| Synthetic, 32-value heads, budget of two groups, 300 positions | 300 | 289 | | | |
| Synthetic, the model's sizes: 24 positions, then 2,048 to 2,063 on a filled cache | 40 | 13 | | | |
| Both synthetic runs | 340 | 302 | 2,476,300 | 59 | 0 |
| Checkpoint, 16 positions and the selected form | 240 | 50 | 10,253,560 | 27 | 0 |
| Checkpoint, 50 positions and the selected form | 580 | 50 | 20,999,080 | 29 | 0 |

24 synthetic steps ended with an empty closing entry. The largest distances were 0 ULP for `rsqrt`, 1 ULP for `exp2` and 2 ULP for the sigmoid.

Against the host decode's recorded vectors for the 50 positions, the queries, keys and index queries are identical at all 500 steps, and the attention output and the layer's output at 495.

The selected form on the checkpoint uses the layer's real weights and the first eight positions' real inputs, on cache rows and pooled keys filled with random words up to position 2,048. It is not a real sequence of 2,052 tokens.

### GPU time

| | Median | Entries |
|---|---:|---:|
| Layer 3 at position 49 | 250 µs | 1 |
| Layer 3 at position 2,055, selected, two batches | 1.09 to 1.10 ms | 17 |
| Synthetic weights at position 2,050, every position | 1.07 to 1.09 ms | 17 |
| Synthetic weights at position 2,063, selected | 1.08 to 1.11 ms | 17 |

200 runs of the same position back to back after 96 warm-up runs, in three test runs. A position's 57 MB of projection weights account for the 0.25 ms. The attention over 17 blocks adds 0.83 ms. Ten layers then take 11 ms a token at this context, 8 ms of it the attention.

That is the cost of the kernel's shape. A thread runs its chain of 256 fused multiply-adds for one block, waits, and does the same for the next block, so only 128 score chains a head run at a time. The scores of all selected positions are independent of each other. A kernel with one thread a head and position would run them at once, and the block loop would keep the exponentials, the sums and the output. This was not tried here. `21a3ef0` later ran the blocks of a head in parallel and folded their results in the original order. Over 16 blocks the median GPU time fell from 644 to 125 µs ([measurements](m5pro-attention.md#isolated-measurements-and-qualification)).

## Phase 4.1.5 — the n-gram update and a position's rows

**The n-gram update of the real checkpoint matches the ordered host reference bit for bit on the M5 Pro, and the row reader returns the checkpoint's bytes for every row it was asked for.** 50 positions of the n-gram layer gave 6.2 million values with no difference, and the updated streams equal the host decode's at all 50. 7,650 row reads returned the mapped bytes. Seventeen rows of a position took 0.24 ms at the median when the drive had to read them.

### What was added

| File | Content |
|---|---|
| [`kernels_qwen4.metal`](../../stbl/models/qwen4_moe/metal/kernels_qwen4.metal) | `qw_ple_gate`, `qw_ple_conv` |
| [`ple.h`](../../stbl/models/qwen4_moe/metal/ple.h) | The scratch layout, the ring and `encode_ple` |
| [`row_reader.h`](../../stbl/metal/engine/row_reader.h) | `RowReader`: rows of weight files read as the 4 KiB blocks that hold them, on its own threads |
| [`token_rows.h`](../../stbl/models/qwen4_moe/metal/token_rows.h) | `plan_token_rows`: where a position's embedding row and sixteen n-gram rows are in the files |
| [`test_rows.cpp`](../../tests/metal/decode/test_rows.cpp) | The reader's test |

The update is four dispatches. Two projections of the position's sixteen rows give a key of four streams and a value. `qw_ple_gate` norms the key and the streams, takes their dot product per stream, gates the value with its sigmoid and writes the normed result into one row of a ring of ten positions. `qw_ple_conv` runs the dilated convolution over the ring and adds the result to the streams.

The reader has its own threads. The Phase 4 plan put the rows on the expert cache's reader pool ahead of demand reads. That pool's queue is private to the cache, so rows would have needed a second kind of job in it. With threads of their own they never wait behind a slot load. A token costs seventeen small reads against up to 320 slot loads of 4.4 MB.

A failed read names the stage, the file and the row's offset, for example `short read of FILE for the row at offset N`. A ticket ends when all its rows have ended, so the caller may free the destination after any result but a timeout.

### How it is judged

The update follows the rules above. The two projections must be exact. The kernel traces five FP32 values a stream: the inverse RMS of the key and of the streams, the dot product, the sigmoid, and the inverse RMS of the gated value. The three `rsqrt` values and the sigmoid are compared by distance. The dot product and the convolution before its rounding must be the reference's bits from the traced values, and the ring row and the streams must be its words.

A row read has no tolerance. Each of the seventeen rows is compared with the bytes of the memory-mapped checkpoint, and the sixteen table rows with those the host decode computed.

### Results on the M5 Pro

Revision [`7430078`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/74300783e1f71bfa67b713486b9c0bb2e0fa9c3a) for the update and [`81e3533`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/81e35330c99eba0b6f01a2ebc6ba25bbe3628e2e) for the rows, on AC power.

| Run | Values | Anchored | Unexplained |
|---|---:|---:|---:|
| Synthetic updates, two shapes | 4,498,688 | 0 | 0 |
| Checkpoint, the n-gram layer at 50 positions | 6,247,400 | 0 | 0 |

`rsqrt` was 0 ULP from the host's, the sigmoid and SiLU at most 2. The key projection, the value projection and the updated streams equal the host decode's record at all 50 positions.

| Rows | Run | Failed | Time per row | A position's 17 rows, median | 90th percentile |
|---|---|---:|---:|---:|---:|
| 7,650 | First | 0 | 78.6 µs | 245 µs | 323 µs |
| 7,650 | Again | 0 | 3.3 µs | 35 µs | 62 µs |

The 7,650 rows are 50 positions of the serial capture and 400 random histories of one to six tokens, one in five of them the segment token. The first run is the drive: the random rows had not been read before. Its 245 µs sits above the 167 µs Phase 0 measured for sixteen concurrent 4 KiB reads. A position is 18 or 19 blocks on eight threads, since an embedding row spans two blocks unless it starts on one. The second run found the same blocks in the system's cache. The test compares each row with the mapped file, which loads those pages, and `F_NOCACHE` does not bypass pages already cached. A decode maps nothing, so it will see the first run's times.

The reader's cases and six positions also passed under ASan and UBSan on the Mac.

### Not covered

- **Faults on the device path.** The injected read error, short read and stalled read ran against temporary files. On the real checkpoint only successful reads ran.
- **Reads beside slot loads.** No expert was streaming while the rows were read. The decode loop measures that.

## Host checks

The private CPU stand-in of the dispatcher runs the kernels' own source through a shim that executes threadgroups on host threads, with barriers, threadgroup memory and SIMD-group shuffles. The test passed there on the synthetic sites, GDN steps, QSA steps and n-gram updates and on a five-layer synthetic checkpoint, also under ASan and UBSan. The row reader has no kernel: its test ran on Linux as it is, also under ASan, UBSan and TSan. It does not know the language's type names: a kernel variable called `half` compiled there and failed on the device. The stand-in is not in the repository.

## Not covered

- **The decode loop.** The sites, the GDN layers, the QSA layers and the n-gram update ran one at a time from host vectors. Chaining them through a token is Phase 4.1.6.
- **Staged weights.** The test copies the checkpoint's BF16 tensors to the device. The F11 resident store was checked word for word in Phase 4.0 and is not on this path.
- **A quiet machine.** The timings ran just after another session's CPU job. They are GPU times and agreed across two runs, but no session with the machine idle was measured.

## Reproduce

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/engine test-reference
make -C stbl/metal/engine test-dense
# One token ID a line; the measurements used the IDs of the Phase 4.1.1 serial capture.
make -C stbl/metal/engine test-dense CKPT="$CKPT" IDS="$PWD/ids.txt" POSITIONS=16
make -C stbl/metal/engine test-rows test-rows-sanitize CKPT="$CKPT" IDS="$PWD/ids.txt" POSITIONS=50
```

The checkpoint run with all three parts took 32 seconds at 15.8 GB for 16 positions and 74 seconds at 27.7 GB for 50. The raw logs stay in the measuring checkout's build directory.
