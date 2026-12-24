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

## Work and storage

After the last expert lease of a layer, each submission covers up to 64
positions. The split control dispatches a weighted sum and a shared combine
for every position. The fused path dispatches one kernel per submission,
including the tail. In a diagnostic trace, look for `fused_reduce` in place
of `reduce`. For each span of length `n`, expect `ceil(n / 64)` dispatches
per main layer. Count each span separately.

The [encoder](../../stbl/models/qwen4_moe/metal/prefill_reduce.h) binds
the first down vector, gate, shared vector and output of the batch.
Each position's ranks follow one another. The stride skips gate/up and
SwiGLU data in the ordinary layout. With batched SwiGLU only down vectors
remain in the rank array. The kernel rounds the FP32 router weights and
each product to BF16, adds into four FP32 accumulators in rank order and
rounds their ordered sum to BF16. It preserves the precise sigmoid and the
separate BF16 roundings of the sigmoid, gated product and final addition.

The option adds shader compilation at open and a 2,072-byte inline argument
per reduction dispatch. The dispatcher copies that argument during encoding.
No extra device allocation or per-position scratch is required. All four
ranges stay in the original span, which the decoder retains if completion
is lost. A lost completion requires reopening the model.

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

The [fixture test](../../tests/metal/decode/test_prefill_reduce_fixture.cpp)
ran with a private CPU dispatcher on the converted four-layer Qwen4 fixture.
It compared logits, prediction, session bytes, continuation and dispatches
with batched SwiGLU, lease pipelining and MTP independently on and off.
The 65-position case crossed a reduction boundary. The tests also rejected
a corrupt state image and retained the span on a lost reduction completion.
These checks establish host behavior only. Metal compilation, GPU arithmetic
and performance require an Apple Silicon run.

For a native check, set `FIXTURE` to the absolute path of the converted
`--write-fixture` checkpoint. This dry run lists both targets.

```sh
make -C stbl/metal/engine -j2 -n test-prefill-reduce-device test-prefill-reduce-fixture CKPT="$FIXTURE"
```

Remove `-n` and run each target separately on Apple Silicon. The device
test compares every output word against the original two kernels on the
same device, so both paths use Metal's implementation of `exp`.

The [ABI test](../../tests/metal/decode/test_prefill_reduce_abi.py) takes
`--lib` and `--ckpt`. Use a library built with `STBL_DECODE_FIXTURE`, set
`STBL_METAL_ANY_SHAPE=1` and point `STBL_METAL_ROOT` at the matching
`stbl` source directory. It checks rollback after late activation, then
compares against chunked prefill with and without fixed drafts. For a
production checkpoint, set the reduction switch before starting the
[layer prefill comparison](../../tests/metal/decode/test_layer_prefill.py).
