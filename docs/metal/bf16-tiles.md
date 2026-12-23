# BF16 projections that read each weight once

**Not measured on a device yet, and not used by the decoder.** On the M5 Pro a forward of several positions runs every BF16 projection once a position, because the one shared kernel tried so far was [slower than separate dispatches](phase5-host.md#forward-and-session-checks-on-the-host) at every shape and width. That kernel, [`gemv_bf16_columns`](../../stbl/metal/compute/kernels_columns.metal), loads one weight and one input word at a time. At width eight it ran the vocabulary head in 31.2 ms, about 0.26 TFLOP/s. The [grouped F11 kernels](moe-replay.md#fp32-execution-and-low-reuse-f11-projections-on-m5-pro) reached 1.98 TFLOP/s at the same width on the same device, decoding included, by staging both operands in threadgroup memory. This page describes the same idea for BF16.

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

Under WSL the shader source ran as C++ on a CPU stand-in of the dispatcher. All 31 synthetic matrices and the 13 shapes of a small checkpoint matched, the synthetic ones also with the address and undefined behavior sanitizers, and all ten changes were caught. Whether Metal compiles the file, and how fast it runs, is open.

## Compare the times

```sh
make -C stbl/metal/engine bench-bf16-tiles TILES_JSON="$OUT/tiles-1.json"
```

The benchmark takes the measurement lock and needs no checkpoint. For widths 2 to 8 and every shape it compares the GPU time of one operation as separate dispatches, as the shared kernel and as each candidate. The arms alternate. Each matrix comes from a pool of at least 1 GiB and has not been read recently, since a forward also reads each matrix once. The `forward` lines add the medians up by how often a forward uses each shape, without the head for a prompt and with it for a verification. They leave out the experts, attention, recurrence and overlap between different projections.

Fixed before the first run: a candidate replaces separate dispatches at a shape and width only if its median is lower in two runs by more than either arm differs between them. The decoder comes after that, with equal tokens, logits and state, and with prompt and draft times measured in both orders.
