# BF16 projections that read each weight once

A forward of several positions multiplies every BF16 matrix by one input a position. On the M5 Pro it ran one dispatch a position, because the first shared kernel was [slower than separate dispatches](phase5-host.md#forward-and-session-checks-on-the-host) at every shape and width. That kernel, [`gemv_bf16_columns`](../../stbl/metal/compute/kernels_columns.metal), loads one weight and one input word at a time.

[kernels_bf16_tiles.metal](../../stbl/metal/compute/kernels_bf16_tiles.metal) loads four adjacent words a lane instead. For the large matrices it is up to six times as fast as separate dispatches. The decoder now uses it for those by default on the M5 Pro. The kernels were timed on their own. **Prompt and draft times of the decoder with them are not measured yet.**

`STBL_METAL_BF16_TILES=0` turns them off and `1` turns them on for another device. An empty value counts as unset, and any other value turns them off. The variable is read when a model opens. While the kernels are on, a missing or invalid shader source fails the open. Single-position steps do not change.

## The kernels

| Kind | Widths | k | Operands |
| --- | --- | --- | --- |
| `lanes` | 2 to 4 | multiple of 32 | Straight from the device buffers. No barrier |
| `tile8` | 5 to 8 | multiple of 128 | 128 values of k at a time in threadgroup memory, two barriers a step |

Both compute eight rows a threadgroup and keep the order of the single projection for each output: 32 FMA chains by column residue, the additions at residue distances 16, 8, 4, 2 and 1, and one rounding to BF16. So the tokens, logits and session state do not depend on the choice.

[encode_projection_columns](../../stbl/metal/compute/dense.h) chooses by size. It takes the tiles for one row, and from 6,144 rows times positions (8,192 for k up to 512). Every projection of a forward, a layer-wise prompt and the draft layer goes through it. The other matrices keep one dispatch a position.

## Check the bits

```sh
make -C stbl/metal/engine test-bf16-tiles CKPT="$CKPT"
python3 -B tests/metal/decode/test_bf16_tile_mutations.py stbl/build/metal/decode/test_bf16_tiles
make -C stbl/metal/engine test-dense-host
```

[The test](../../tests/metal/decode/test_bf16_tiles.cpp) compares every width with single projections, word for word. `CKPT` is optional and adds one checkpoint matrix of each shape. In the cancelling matrices the exact result is zero, so each output is only the rounding error of its additions and shows a changed order. The second command changes the shader in eight ways and expects the test to fail each time. `--races` adds two changes that remove a barrier, which a device may not show. The third command needs no GPU. It checks the choice for all 15 shapes at every width, the refusals and the offsets.

A decoder built with `STBL_DECODE_FIXTURE` uses the tiles for every matrix they can run, since the matrices of a fixture are below the limit. Under WSL that decoder ran the shader source as C++ on a CPU stand-in of the dispatcher, with a four-layer fixture. Forwards of 2, 5 and 8 positions, rollback, drafts, the draft layer, layer-wise prompts, session state and the fault tests passed. With one BF16 step added to every tile output, the same run failed at the first attention output.

## Compare the times

```sh
make -C stbl/metal/engine bench-bf16-tiles TILES_JSON="$OUT/tiles-1.json"
```

The benchmark takes the measurement lock and needs no checkpoint. For widths 2 to 8 and every shape it compares the GPU time of one operation as separate dispatches, with the tile kernels and as the decoder selects. The arms alternate. Each matrix comes from a pool of at least 1 GiB and has not been read recently, since a forward also reads each matrix once. The `forward` lines add the medians up by how often a forward uses each shape, without the head for a prompt and with it for a verification. They leave out the experts, attention, recurrence and overlap between different projections.

## Results on the M5 Pro

`bfe263df` held five kinds of kernel: `lanes`, `tile8` also for 2 to 4 columns, and three variants of it with 16 rows or two banks. It ran twice on 2026-12-24, on AC power, with no thermal warning, compression or swap. The rule was fixed before the first run: a kernel replaces separate dispatches at a shape and width only if its median is lower in both runs by more than either arm differs between them. The table gives the fastest kind that passes. A dash leaves the shape to separate dispatches. The one-row matrix ran the shared kernel before, so that is its baseline.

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

The decoder has only `lanes` through width four and `tile8` above, each where it passes the rule. The other kinds would save about 0.3 ms a forward or less. The sums below are the means of both runs in milliseconds of GPU time. They cover the BF16 projections only.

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

These are times of dependent dispatches over synthetic words. A forward overlaps some projections with each other and with expert reads, so it can save less. The shader has lost its unused variants since then, so these timings have to be repeated together with the decoder.
