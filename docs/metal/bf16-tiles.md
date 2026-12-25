# BF16 projections that read each weight once

A forward of several positions multiplies every BF16 matrix by one input a position. On the M5 Pro it ran one dispatch a position, because the first shared kernel was [slower than separate dispatches](phase5-host.md#forward-and-session-checks-on-the-host) at every shape and width. That kernel, [`gemv_bf16_columns`](../../stbl/metal/compute/kernels_columns.metal), loads one weight and one input word at a time.

[kernels_bf16_tiles.metal](../../stbl/metal/compute/kernels_bf16_tiles.metal) loads four adjacent words a lane instead. For the large matrices it is up to 7.7 times as fast as separate dispatches, and the decoder uses it for those by default on the M5 Pro. There [a prompt of 4,080 tokens took 20 to 30% less time and decoding with drafts ran 7 to 31% faster](#the-whole-decoder), with equal output.

`STBL_METAL_BF16_TILES=0` turns them off and `1` turns them on for another device. An empty value counts as unset, and any other value turns them off. The variable is read when a model opens. While the kernels are on, a missing or invalid shader source fails the open. Single-position steps do not change.

## The kernels

| Kind | Widths | k | Operands |
| --- | --- | --- | --- |
| `lanes` | 2 to 4 | multiple of 32 | Straight from the device buffers. No barrier |
| `tile8` | 5 to 8 | multiple of 128 | 128 values of k at a time in threadgroup memory, two barriers a step |

Both compute eight rows a threadgroup and keep the order of the single projection for each output: 32 FMA chains by column residue, the additions at residue distances 16, 8, 4, 2 and 1, and one rounding to BF16. So the tokens, logits and session state do not depend on the choice.

[encode_projection_columns](../../stbl/metal/compute/dense.h) chooses by size. It takes the tiles for one row, and otherwise from a number of rows times positions: 6,144 up to width four (8,192 for k up to 512) and 3,072 above. Every projection of a forward, a layer-wise prompt and the draft layer goes through it. The other matrices keep one dispatch a position.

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

### The first comparison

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

The decoder has only `lanes` through width four and `tile8` above, each where it passed the rule.

### The two kinds alone

The shader of the decoder, without the other variants, was timed twice at `3d918f79` on 2026-12-25. `tile8` takes 20 to 66% less time than in the first comparison, most at the small matrices. Separate dispatches took the same time as before. The cause was not looked into. The sums are the means of both runs in milliseconds of GPU time. The runs differ by 0.1 ms or less. They cover the BF16 projections only.

| Width | Prompt, separate | Prompt, as selected | Verification, separate | Verification, as selected |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 22.5 | 19.2 | 29.3 | 23.6 |
| 3 | 30.0 | 20.0 | 40.2 | 24.4 |
| 4 | 37.5 | 20.6 | 51.1 | 25.0 |
| 5 | 45.2 | 16.7 | 62.2 | 20.2 |
| 6 | 52.8 | 16.6 | 73.1 | 20.1 |
| 7 | 60.3 | 17.3 | 84.1 | 20.8 |
| 8 | 68.1 | 17.9 | 95.3 | 21.4 |

At width eight the head takes 3.5 ms instead of 27.2 ms, about 2.3 TFLOP/s. Matrices with few rows still lose, probably because one threadgroup walks all of k in order.

With the faster `tile8` the limit is no longer exact. Tiles would now also win at 1024 × 2048 for width five, 640 × 2048 from width five and 512 × 2048 from width six. A limit of 3,072 rows times positions for five columns and more would split every shape as measured here. It would save 0.7 ms at width five and 0.1 to 0.2 ms above.

### The whole decoder

The same revision answered five prompts in each of four new processes, in the order off, on, on, off. Each prompt started with an empty cache of 4,608 experts. Drafts were on. The first two rows are the same 4,080 tokens, once in blocks of eight and once [layer by layer](device-prefill.md).

| Measurement | Off, both runs | On, both runs | Change |
| --- | ---: | ---: | ---: |
| Prefill in blocks (s) | 137.6, 137.1 | 109.4, 110.0 | -20% |
| Prefill by layers (s) | 88.3, 87.8 | 62.0, 61.6 | -30% |
| Decode, code edit after that prompt (tok/s) | 22.7, 22.8 | 28.5, 28.6 | +25% |
| Decode, C hash table (tok/s) | 26.9, 27.1 | 35.4, 35.5 | +31% |
| Decode, English story (tok/s) | 24.3, 24.0 | 25.9, 25.9 | +7% |
| Decode, Chinese chat (tok/s) | 24.6, 24.4 | 27.2, 27.2 | +11% |

All four processes gave the same tokens and top logits. Separate runs compared every logit at widths two to eight with rollback, and the saved session, with the kernels on and off and for both prompt paths. They were equal, and so were forwards and drafts against single steps.

The draft policy prices a verification by its measured time, so it verifies more drafts once wide forwards are cheaper: 3.9 instead of 3.2 a round for the hash table. The decode gains include that. The medians below are over all rounds of a width, in milliseconds. They include expert reads, and the two arms did not verify the same rounds.

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 41.3 | 60.6 | 84.9 | 119.0 | 144.1 | 182.8 | 221.1 | 253.8 |
| On | 42.1 | 53.6 | 64.9 | 88.8 | 98.5 | 127.0 | 141.1 | 173.6 |

The machine was on AC power without a thermal warning or swap, but every process carries the flag `memory pressure`, which any page compression sets. In order the four counted 269,432, 84,633, 793 and 1,414 compressions. The last two, one with the kernels and one without, differ from the first two by less than 2% in every row, so the compression does not explain the gains.
