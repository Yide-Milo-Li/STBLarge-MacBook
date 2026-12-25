# Fused reduction for Qwen4 layer prefill

Set `STBL_METAL_PREFILL_FUSED_REDUCE=1` before opening the model to load the
[auxiliary shader](../../stbl/models/qwen4_moe/metal/kernels_qwen4_prefill_reduce.metal).
Keep it set and enable [layer prefill](device-prefill.md) with
`STBL_METAL_LAYER_PREFILL=1` for the prompt. Both switches require the
literal value `1`. The default open skips this library. A request to use
it after opening without it fails before the previous verification block
is committed. Reopen with the switch set to enable the experiment.

On an open that loaded the shader, clear the reduction switch to run the
split control and set it again to compare from the same saved state.
Chunked prompts, verification, decoding and MTP use their existing kernels.

Set `STBL_METAL_PREFILL_COALESCE_REDUCE=1` for a prompt to put up to eight
fused dispatches in one command buffer. Layer prefill reads this switch
once per call. Only the literal `1` enables it. An unset variable, an
empty value, `0`, `01` or any other value keeps one fused dispatch per
submission. The switch alone loads no shader and has no effect on the
split control or on a prompt that falls back to chunked prefill.

## Work and storage

After the last expert lease of a layer, the split control dispatches a
weighted sum and a shared combine for every position, up to 64 positions
per submission. The fused path reduces up to 64 positions per dispatch,
including the tail. Coalescing groups consecutive dispatches within one
layer and span. The host waits for each submission before it submits the
next group or uses the results.

In a completed [diagnostic trace](prefill-profile.md), count records with
`kind` equal to `fused_reduce` for submissions and sum their `dispatches`
for kernel launches. The split control uses `reduce`. For each span of
length `n` and each main layer, both fused modes issue `ceil(n / 64)`
dispatches. Coalescing changes the submission count from `ceil(n / 64)`
to `ceil(n / 512)`. Count each span separately.

The [encoder](../../stbl/models/qwen4_moe/metal/prefill_reduce.h) binds
the first down vector, gate, shared vector and output of each dispatch.
Each position's ranks follow one another. The stride skips gate/up and
SwiGLU data in the ordinary layout. With batched SwiGLU only down vectors
remain in the rank array. The kernel rounds the FP32 router weights and
each product to BF16, adds into four FP32 accumulators in rank order and
rounds their ordered sum to BF16. It preserves the precise sigmoid and the
separate BF16 roundings of the sigmoid, gated product and final addition.

Fusion adds shader compilation at open and a 2,072-byte inline argument
per reduction dispatch. The dispatcher copies that argument during encoding.
The [dispatcher](../../stbl/metal/compute/dispatcher.mm) reserves 32 range
entries in each of its two tracking lists. Eight dispatches use at most
those 32 entries and carry up to 16,576 bytes of inline arguments in one
command buffer. The four ranges per dispatch stay in the original span.
Coalescing requires no additional span storage or shader changes.

If encoding any dispatch fails, the decoder discards the whole unsubmitted
group. After an encode or commit failure, reset the decoder or restore a
saved state before continuing. If completion is lost, the decoder retains
the span and requires reopening the model.

## Verification

Run the CPU checks from the repository root with a C++17 compiler.

```sh
make -C stbl/metal/engine -j2 CXX=g++ test-prefill-reduce test-prefill-reduce-sanitize
```

On x86-64 WSL2 with g++ 13.3, the [host test](../../tests/metal/decode/test_prefill_reduce.cpp)
compiled the shader as C++ and compared both layouts to the ordered reference
for 1 through 64 rows and 1 through 8 ranks. The checks include a partial
threadgroup, nonzero offsets, cancellation, ties, changed weights and a
dropped tail. Each argument gets a separate allocation in the simulation
so ASan can detect accesses beyond the bound slices.

On the same host, the [fixture test](../../tests/metal/decode/test_prefill_reduce_fixture.cpp)
ran with a private CPU dispatcher and a converted four-layer Qwen4 fixture.
It compares the split, fused and coalesced paths from the same saved state,
including all logits, the next token, session bytes and continuation after
restore. It counts reduction waits separately from the decoder's batch
totals. The cases cover batched SwiGLU, lease pipelining, direct span views,
MTP and a corrupt state image. In a 513-position span the first coalesced
submission completes with eight dispatches and the second loses its completion.

With 65 positions in one span, the CPU dispatcher recorded eight fused
dispatches in eight submissions with coalescing off and four submissions
with it on. For spans of 72, 72 and 1 positions, the same 20 dispatches
took 20 and 12 submissions, respectively. A trace of 513 positions in one
span with coalescing on showed two submissions per layer, with eight
dispatches and then one. These checks establish host behavior only.
Metal compilation, GPU arithmetic and performance require an Apple Silicon run.

For a native check, set `FIXTURE` to the absolute path of the converted
`--write-fixture` checkpoint. This dry run lists both targets.

```sh
make -C stbl/metal/engine -j2 -n test-prefill-reduce-device test-prefill-reduce-fixture CKPT="$FIXTURE"
```

Remove `-n` and run each target separately on Apple Silicon. The device
test compares every output word against the original two kernels on the
same device, so both paths use Metal's implementation of `exp`. It also
checks a malformed tail after the first dispatch and a commit conflict
that affects only the tail.

The [ABI test](../../tests/metal/decode/test_prefill_reduce_abi.py) takes
`--lib` and `--ckpt`. Use a library built with `STBL_DECODE_FIXTURE`, set
`STBL_METAL_ANY_SHAPE=1` and point `STBL_METAL_ROOT` at the matching
`stbl` source directory. It checks rollback after late activation, then
compares against chunked prefill with and without fixed drafts. For a
production checkpoint, set the reduction switch before starting the
[layer prefill comparison](../../tests/metal/decode/test_layer_prefill.py).
