# Single-call hybrid prefill for Qwen4

This experiment runs the [two-call hybrid](prefill-hybrid.md) inside one
`stbl_prefill`. For `N` new IDs and tail length `T`, the layer pass consumes
exactly `N - T` IDs. The ordinary chunked loop starts at that cut, even in
the middle of a tile. A nine-token tail runs one eight-column forward and
one step. Only the final row supplies the greedy token and FP32 logits.

## Select the diagnostic build

The [separate make fragment](../../tests/metal/decode/prefill_hybrid_single.mk)
defines `STBL_EXPERIMENTAL_HYBRID_SINGLE`. Its native target writes
`libstbl-prefill-hybrid-single.dylib` under the decode build directory.
It has no installation step. The ordinary engine and trace builds omit
the experiment, including its environment variable. Combining the two
diagnostic macros fails at compile time.

In the experimental library, set `STBL_METAL_PREFILL_HYBRID_TAIL` before
each prefill. The setting can change between calls on one open.

| Setting | Behavior |
| --- | --- |
| Unset | Refuse prefill so ordinary profiling workers cannot time this library by accident. |
| `0` | Run the existing control selected by `STBL_METAL_LAYER_PREFILL`. |
| Positive unsigned decimal through 4294967295 | Request that many chunked positions when the layer path is enabled. |
| Empty, signed, whitespace, trailing junk or overflow | Refuse before discarding a pending verification block. |

Set `STBL_METAL_LAYER_PREFILL=1` and use a nonzero layer byte budget to
exercise the split. The existing [span cap and short-tail target](prefill-span.md)
apply to the layer prefix alone. On an eligible layer call, a positive
tail must leave more than eight positions for the prefix. Short calls of
up to eight positions, a disabled layer pass or zero budget use chunked
prefill. Stream and route dumps bypass all layer and hybrid options and
keep the ordinary per-position writes.

The prefix keeps the layer pass's 64-position threshold. At or above it,
the last tile can omit its vocabulary projection only if the existing
device, compiler, shape, weight and normalized-input checks pass. Otherwise
the engine projects and scans for nonfinite logits. Every tile still
produces its final streams and flushes MTP when enabled. The suffix uses
its own length for the chunked projection policy and retains the ordinary
pending last tile. The final scan keeps the first maximum on ties.

## Counters and recovery

Read `stbl_metal_prefill_stats` immediately after the call. On a successful
split, its first three values describe only the prefix. Check them against
`N - T` and the explicit layer control. The other two values still give
slots and parallel CRC. Cumulative main counters include both parts.
Changing the order of expert reads can change cache contents and the cost
of subsequent decode. Do not use ordinary layer profile or ABBA reports
to label this mixed schedule. The [cross-build guard](prefill-cross-build.md)
rejects the experimental library.

The API checks the full token array and context before committing any
positions. If the initial layer reservation fails, the entire input can
run chunked with zero span counters. Once the layer pass starts, no error
replays input. A successful prefix commits before the first suffix tile.
A later failure can therefore leave the position at the cut or farther
along. Failed calls publish no span counters. Reset or restore a known
session after execution failure. A lost completion requires reopening.

## Reproduce the CPU checks

The checks used x86-64 WSL2, g++ 13.3, Python 3.12 and a converted
four-layer Qwen4 fixture with 128 vocabulary entries. These commands need
the separate CPU dispatcher harness. In a private source snapshot, place
its `p5-integration.mk` and `mock-harness` at the root. Set `CKPT` to the
fixture beside its F11 stores and `py` to the Python executable. Start with
separate empty object directories so no compiler switches carry over.

```bash
tests=tests/metal/decode
make -j4 -C stbl/metal/engine -f ../../../p5-integration.mk O=$PWD/tmp-objects CXX=g++ $PWD/tmp-objects/libstbl.so
make -j4 -C stbl/metal/engine -f ../../../p5-integration.mk O=$PWD/tmp-single CXX='g++ -DSTBL_EXPERIMENTAL_HYBRID_SINGLE' $PWD/tmp-single/libstbl.so
make -j3 -C stbl/metal/engine -f ../../../p5-integration.mk O=$PWD/tmp-trace CXX='g++ -DSTBL_METAL_PREFILL_TRACE' $PWD/tmp-trace/libstbl.so
"$py" -B "$tests/test_prefill_hybrid_single_guards.py" --ordinary tmp-objects/libstbl.so --lib tmp-single/libstbl.so --trace tmp-trace/libstbl.so --ckpt "$CKPT"
make -C stbl/metal/engine -f ../../../p5-integration.mk -f ../../../tests/metal/decode/prefill_hybrid_single.mk O="$PWD/tmp-single" CXX=g++ MOCK_OBJECTS='$(call obj,$(DECODER) $(H)/mock/mock_dispatcher.cpp)' CKPT="$CKPT" test-prefill-hybrid-single-faults
```

For [parity](../../tests/metal/decode/test_prefill_hybrid_single.py),
run the following command for each row with `mode=off` and `mode=on`.
Set `length` to the value in the first column.

```bash
"$py" -B "$tests/test_prefill_hybrid_single.py" --lib tmp-single/libstbl.so --ckpt "$CKPT" --tail "$length" --mtp "$mode"
```

| Tail | Prior positions | Layer spans | Chunked suffix |
| ---: | ---: | --- | --- |
| 1 | 0 | 9 | 1 |
| 8 | 4 | 16 | 8 |
| 9 | 4 | 16 + 16 + 1 | 8 + 1 |
| 128 | 4 | 16 + 1 | 16 groups of 8 |

Each row compares forced chunked, two explicit calls and one hybrid call
on the same open. With prior history the test keeps three of five
verification positions pending. It compares token IDs, every FP32 logit
bit, serialized history and session bytes, fixed drafts and confidence
bits, two continuation steps and the continued session. It repeats with
save and reload before continuing.

The [fault test](../../tests/metal/decode/test_prefill_hybrid_single_faults.cpp)
injects commit failures on both sides of the cut and a lost suffix
completion. A separate CPU case supplies synthetic device metadata after
open to exercise the bounded projection branch on 65 + 1 positions.
These checks cover CPU control flow and fixture parity only. They give no
Metal arithmetic, memory, cache-retention or performance verdict.
