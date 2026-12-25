# BF16 projections that read each weight once

**Measured on the M5 Pro, not used by the decoder yet.** The candidates give the same bits as single projections. They are [faster for the large matrices and slower for the small ones](#results-on-the-m5-pro). On the M5 Pro a forward of several positions runs every BF16 projection once a position, because the one shared kernel tried so far was [slower than separate dispatches](phase5-host.md#forward-and-session-checks-on-the-host) at every shape and width. That kernel, [`gemv_bf16_columns`](../../stbl/metal/compute/kernels_columns.metal), loads one weight and one input word at a time. At width eight it ran the vocabulary head in 31.2 ms, about 0.26 TFLOP/s. The [grouped F11 kernels](moe-replay.md#fp32-execution-and-low-reuse-f11-projections-on-m5-pro) reached 1.98 TFLOP/s at the same width on the same device, decoding included, by staging both operands in threadgroup memory. This page describes the same idea for BF16.

## The candidates

[kernels_bf16_tiles.metal](../../stbl/metal/compute/kernels_bf16_tiles.metal) holds five kinds of kernel, each with one pipeline per width. [encode_bf16_tiles](../../stbl/metal/compute/bf16_tiles.h) takes the arguments of `encode_gemv_columns`. Only the test loads the file, so the engine library and its shaders are unchanged.

| Kind | Widths | Rows a threadgroup | Operands |
| --- | --- | ---: | --- |
| `lanes` | 2 to 4 | 8 | Four adjacent words a lane, straight from the device buffers. No barrier |
| `tile8` | 2 to 8 | 8 | 128 values of K at a time in threadgroup memory, two barriers a step |
| `tile8x2` | 2 to 8 | 8 | The same with two banks and one barrier a step |
| `tile16`, `tile16x2` | 2 to 8 | 16 | As above, with the staged inputs shared by twice the rows |

All of them keep the order of the single projection for each output: 32 FMA chains by column residue, the additions at residue distances 16, 8, 4, 2 and 1, and one rounding to BF16. The tiles need k to be a multiple of 128, which holds for all 15 shapes of the model. The low-rank up projection (8,192 × 256) is among them.

## Check the bits

```sh
make -C stbl/metal/engine test-bf16-tiles CKPT="$CKPT"
python3 -B tests/metal/decode/test_bf16_tile_mutations.py stbl/build/metal/decode/test_bf16_tiles
```

[The test](../../tests/metal/decode/test_bf16_tiles.cpp) compares every kind and width with single projections, word for word. `CKPT` is optional and adds one checkpoint matrix of each shape. In the cancelling matrices the exact result is zero, so each output is only the rounding error of its additions and shows a changed order. The second command changes the shader in eight ways and expects the test to fail each time. `--races` adds two changes that remove a barrier or a bank. A device may not show those.

Under WSL the shader source ran as C++ on a CPU stand-in of the dispatcher. All 31 synthetic matrices and the 13 shapes of a small checkpoint matched, the synthetic ones also with the address and undefined behavior sanitizers, and all ten changes were caught. On the M5 Pro the 31 synthetic matrices and one checkpoint matrix of each of 14 shapes matched, and the eight changes were caught.

## Compare the times

```sh
make -C stbl/metal/engine bench-bf16-tiles TILES_JSON="$OUT/tiles-1.json"
```

The benchmark takes the measurement lock and needs no checkpoint. For widths 2 to 8 and every shape it compares the GPU time of one operation as separate dispatches, as the shared kernel and as each candidate. The arms alternate. Each matrix comes from a pool of at least 1 GiB and has not been read recently, since a forward also reads each matrix once. The `forward` lines add the medians up by how often a forward uses each shape, without the head for a prompt and with it for a verification. They leave out the experts, attention, recurrence and overlap between different projections.

Fixed before the first run: a candidate replaces separate dispatches at a shape and width only if its median is lower in two runs by more than either arm differs between them. The decoder comes after that, with equal tokens, logits and state, and with prompt and draft times measured in both orders.

## Results on the M5 Pro

Two runs of `bfe263df` on 2026-12-24, on AC power, with no thermal warning, compression or swap. The table gives the fastest kind that passes the rule above. A dash leaves the shape to separate dispatches. The one-row matrix already runs the shared kernel today, so that is its baseline.

| Shape | Uses a forward | Width 2 | 3 | 4 | 5 | 6 to 8 |
| --- | ---: | --- | --- | --- | --- | --- |
| 248320 × 2048 (head) | 1 | `lanes` | `lanes` | `lanes` | `tile8` | `tile8` |
| 8192 × 2048 | 41 | `lanes` | `lanes` | `lanes` | `tile8` | `tile8` |
| 8192 × 256 | 81 | `lanes` | `lanes` | `lanes` | `tile8` | `tile8` |
| 4096 × 2048 | 30 | `lanes` | `lanes` | `lanes` | `tile16` | `tile8` |
| 1 × 2048 | 40 | `lanes` | `lanes` | `lanes` | `tile16x2` | `tile16x2` |
| 2048 × 4096 | 40 | - | `lanes` | `lanes` | `tile16` | `tile16` (`tile16x2` at 7) |
| 2048 × 2048 | 1 | - | `lanes` | `lanes` | `tile16x2` | `tile16x2` |
| 2048 × 512 | 40 | - | - | `lanes` | `tile16x2` | `tile16x2` |
| 1024 × 2048 | 40 | - | - | - | - | `tile16x2` |
| 640, 512, 256 and 32 × 2048, 256 and 4 × 8192 | 291 | - | - | - | - | - |

At width eight the head takes 4.45 ms instead of 27.1 ms, about 1.8 TFLOP/s. The small matrices lose, probably because one threadgroup walks all of k in order: 256 × 8192 takes 127 µs with `tile8` and 39 µs as eight separate dispatches.

Two kinds are enough: `lanes` through width four and `tile8` above, each only where it passes the rule. That costs about 0.3 ms a forward or less against the fastest kind of every shape. The sums below are the means of both runs in milliseconds of GPU time. They cover the BF16 projections only.

| Width | Prompt, separate | Prompt, two kinds | Verification, separate | Verification, two kinds |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 22.4 | 19.1 | 29.2 | 23.4 |
| 3 | 30.0 | 19.9 | 40.1 | 24.2 |
| 4 | 37.4 | 20.4 | 51.0 | 24.8 |
| 5 | 45.1 | 22.3 | 62.0 | 26.7 |
| 6 | 52.7 | 23.0 | 73.0 | 27.4 |
| 7 | 60.3 | 23.4 | 83.9 | 27.9 |
| 8 | 67.9 | 24.0 | 95.0 | 28.4 |

A verification grows by 0.9 ms a position instead of 11.0 ms. Width one is unchanged.

These are times of dependent dispatches over synthetic words, not of a decoder. A forward overlaps some projections with each other and with expert reads, so it can save less. Prompt and draft times with the kernels in the decoder are not measured.
