# Grouped F11 projections in Qwen4 Forward

This path is on by default where `F11Policy` qualifies the four-value decoder,
which is the measured Apple M5 Pro configuration. `STBL_METAL_F11_COLUMNS=0`
turns it off and `1` turns it on for another device. An empty value counts as
unset and any other value turns it off. The standalone decoder and the C
library use the same Forward loader and read the variable when a model opens.
When the path is on, the loader compiles `metal/compute/kernels_f11_columns.metal`
beside `kernels_dense.metal`. A missing or invalid source fails that open, and so
does one without `gemv_f11_columns` or whose pipeline allows fewer than 32 threads
per threadgroup. The dispatcher keeps the choice until close.

The grouped kernel always decodes four values at once, so an explicit
`--pair scalar` of the standalone decoder turns this path off on every device.
With `--forward` or `--draft` it refuses `STBL_METAL_F11_COLUMNS=1` before it opens
the stores. Without `--pair scalar` the option and the device decide as above.

## What changes

Within one layer, the router may choose an expert for several of the 1–8
positions. For hidden size 2048 and expert intermediate size 512, each such
F11 K block now takes one gate/up dispatch and one down dispatch per expert.
An expert used once keeps its usual GEMV. Other dimensions, non-F11 projections
and single steps keep their usual paths. The pinned kernel source and
`F11Policy` stay unchanged.

The kernel extends the two-column register tile in `throughput.metal`.
Each lane decodes four weights once for all active columns. Registers cover
2, 4 or 8 columns, with no reads or writes for unused columns. Every column
keeps the original FMA order, XOR reductions at 4, 2 and 1, and final
`(x + z) + (y + w)`. Independent byte offsets preserve each position's rank,
including the optional FP32 output. SwiGLU and the weighted sum still use the
original rank layout.

The dispatcher checks each view against the same block and exception range,
tracks its binding generation through commit and records the individual
input and output ranges. The existing lease protects the slot through
completion. A stale binding triggers the decoder's usual single rebuild.
The path adds an auxiliary compilation at open and more registers per
thread. The benefit depends on repeated routes, cache misses and GPU costs.

## Results on the M5 Pro

Both sides ran the same build of `8c98f6e` on 2026-12-22, with 5,120 slots and
the 16,652-token LongBench input of the [width sweep](phase5-host.md). Only the
option differed.

| Measurement | Off | On |
| --- | ---: | ---: |
| Prefill of 4,096 tokens, both runs (s) | 105.63, 104.58 | 100.24, 100.11 |
| Block of eight, positions 2,056 to 4,095 (ms) | 226.2 | 217.1 |
| GPU time of that block (ms) | 157.1 | 148.9 |
| Encoding time of that block (ms) | 9.9 | 9.0 |
| Warm block of 2 positions, both rounds (ms) | 70.43, 70.42 | 69.29, 69.55 |
| Warm block of 4 positions, both rounds (ms) | 120.86, 120.84 | 116.55, 116.80 |
| Warm block of 8 positions, both rounds (ms) | 225.06, 225.97 | 216.55, 213.59 |

The prefill runs alternated as off, on, on, off and gave the same token, logits
and session. The rows for one block come from a single profiled pass per side.
Warm blocks are means over the second pass of the first 304 tokens. A single
step took 45.3 ms on both sides. In those warm blocks 19%, 35% and 48% of the
routed uses at widths 2, 4 and 8 repeated an expert of another position. The
isolated benchmark below was too noisy to show the gain at width 2.

The device checks below passed, as did the C API with random rollback at width
8 and with drafts. At `cac6b3e` they also confirmed that the path is on by
default on this device. All timings used one document, so other text may repeat
experts more or less often. The full 16,652 tokens were not timed with this
path.

## Check on Apple Silicon

Run from the repository root with the converted checkpoint and its sibling
`.f11` and `.f11res` stores. Use at least eight valid token IDs, one per line,
from a training prompt. Keep the evaluation suite separate.

```sh
export CKPT=/path/to/Qwen4-35B-A3B
export IDS=/path/to/train.ids
make -C stbl/metal/engine -j2 test-f11-column-views
make -C stbl/metal/engine -j2 test-forward-f11-columns \
    CKPT="$CKPT" IDS="$IDS" F11_SLOTS=2048
```

The first target needs no checkpoint. It checks that a source with a renamed
entry is refused and leaves the library name free, then widths 2–8 with shuffled
inputs and destinations, both exception binding modes, untouched padding,
FP32 and BF16 bits, invalid views, stale generations, in-flight rebinding and
a conflict with every input and output range of an in-flight group.
The second includes the first, checks the default for the device and compares
two decoder opens across widths 1–8. It checks ranked intermediates, logits, predictions and serialized
state after full and partial rollback. One repeated down projection is
rebound before commit to force a retry. For each extra occurrence of an
expert, exactly two dispatches must disappear with no change in submission
count. The check fails if it sees no repeated expert. The target then profiles one
block of eight through the standalone decoder. `--pair scalar` must run ungrouped,
with those two dispatches more per extra occurrence than the grouped run and the
same logits, and must refuse `STBL_METAL_F11_COLUMNS=1`.

For an existing converted `decode_fixture --write-fixture` model, use
`F11_FIXTURE=1 F11_SLOTS=96`, with `CKPT` pointing to the fixture and
`IDS` to its `ids.txt`. Only the test binary enables fixture staging.

Run the standalone decoder and the C API comparison separately. On another
device, set `STBL_METAL_F11_COLUMNS=1` for both.

```sh
make -C stbl/metal/engine -j2 decode \
    CKPT="$CKPT" IDS="$IDS" MODE=correct TOKENS=8 \
    ARGS="--forward 8 --capacity 2048 --no-host"
make -C stbl/metal/engine -j2 decode \
    CKPT="$CKPT" IDS="$IDS" FORWARD=8 ROLLBACK=random \
    ARGS="--capacity 2048"
```

## Compare A and B

```sh
make -C stbl/metal/engine -j2 bench-forward-f11-columns \
    CKPT="$CKPT" IDS="$IDS" F11_WIDTH=8
```

The benchmark acquires the exclusive Metal benchmark lock. Exit 75 means
the machine is busy. A uses the control and B enables grouping. Each pass in
A/B then B/A order opens a fresh model, warms up once and measures three
untraced forwards of the same first block. Each forward starts at position
zero with the expert cache retained. `F11_WIDTH` accepts 2–8. A width with
no repeated routes cannot demonstrate this candidate. `F11_SLOTS` defaults to
2560 here, enough for eight experts at eight positions in 40 layers. The run
fails if a measured forward still has to load an expert.

Each pass first prints the kernels of its single projections. B always uses
the four-value decoder for a group. On a device or shape that `F11Policy` has
not qualified, including the fixture, A keeps the scalar decoder. Such a run
measures the change of decoder together with the grouping.

Compare wall, GPU, encode and read-wait microseconds per block alongside
misses and dispatches. The reported interval covers `Qwen4Decoder::forward`
through logit selection. It excludes model open, restart, inspection and
the final state fold. The runner compares output bits and dispatch counts
for both pairs. This isolated experiment does not establish a change in
end-to-end speed. CPU simulation can check the comparisons and
failure paths only. Metal compilation, device parity and performance need
an Apple Silicon run.
