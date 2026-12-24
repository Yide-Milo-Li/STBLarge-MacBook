# Direct span views for Qwen4 Metal prefill

Set `STBL_METAL_LAYER_PREFILL=1` and `STBL_METAL_PREFILL_DIRECT_SPAN=1` together.
The [layer pass](device-prefill.md) reads the second switch on each eligible
call. An unset switch or any other value keeps the tile copies. Chunked
prefill, verification, single steps and the draft decoder keep their usual
buffers. The span budget, allocation size and tile width stay the same.

## Where the data lives

Each field starts at a 16-byte boundary in the existing span. For a tile
starting at row `first` within that span, the encoder binds the field at
`base + first * row_bytes` and uses only the active columns. The last tile
can have one column. Each span starts at row zero, even when the prompt
follows a saved prefix.

| BF16 field | Bytes per row | Producer and last use |
|---|---:|---|
| Residual | `2 * streams * hidden` | Attention write-back to next entry or head |
| Injection coefficients | `2 * streams` | MLP mix to next entry or head |
| Expert input | `2 * hidden` | MLP mix to router, shared projections and routed experts. Reduction reuses it for the routed sum after all leases finish. |
| Shared output | `2 * hidden` | Shared down projection to combine |
| Shared gate | `2 * kSharedGateRows` | Padded gate projection to combine, which reads the first value |
| MoE output | `2 * hidden` | Combine to next entry or head |

Entry consumes the previous residual, coefficients and MoE output in the
original sum order. Only then can exit overwrite that tile's residual and
coefficients. The dispatcher tracks these reads and writes by byte range.
A split QSA submission waits for its front half before host selection.
Router logits and shared intermediates stay in decoder scratch. The host
reads logits and folds rings after completion.

The decoder still waits for each command buffer. A binding retry reuses
the same span. Lost completion retains the allocation until close and
quarantines any exposed lease. Row reads still target decoder memory so a
late read cannot write into a freed span.

## Checking copies

In a [diagnostic build](prefill-profile.md), `direct_span_tiles` counts
each completed dense tile once per main layer, including the first layer
and short tails. Split QSA counts once. The head, MTP and binding retries
add nothing. A successful direct pass reports `tiles * main_layers`.
The control and chunked paths report zero.

`copies_bytes` still counts embedding replication across streams, MTP carry
transfers and the final logit move to row zero. It excludes ring updates
and device traffic. For each position and layer, direct views remove the
two transfers of the residual and coefficients, plus one transfer each of
the expert input, shared output, gate and MoE output.

The [fixture test](../../tests/metal/decode/test_prefill_direct_span.cpp)
ran on x86-64 WSL2 with g++ 13.3, a CPU dispatcher and a converted four-layer,
four-rank Qwen4 fixture with grouped F11 off. It kept three positions of a
five-position block, then ran 25 prompt positions in one span and again in
spans of 16 and 9. The prediction, final logit bits and saved session
matched. Both direct passes counted 16 dense tiles.

| Settings | Control copy bytes | Direct copy bytes |
|---|---:|---:|
| MTP, packed SwiGLU and pipeline off | 4,815,456 | 307,456 |
| All three on | 5,356,128 | 848,128 |

The test guards unused tile fields and injects lost dense and head
completions. It also passed with grouped F11 on, for this fixture and for one
with eight ranks and 96 experts, at the same copy counts. With
`STBL_METAL_PREFILL_DIRECT_SPAN=1` in the environment, the
[fault test](../../tests/metal/decode/test_layer_prefill.cpp) and the
[pipeline test](../../tests/metal/decode/test_prefill_pipeline.cpp) passed with
packed SwiGLU off and on. They cover late rows, failed expert reads, binding
retries, allocation failures and quarantined leases. Only the fault test then
compares direct views with chunked prefill. The pipeline test's sequential
reference inherits the switch.

These host checks establish copy counts and simulated parity. Native Metal
synchronization, device parity, memory pressure and throughput require Apple
Silicon measurements.
