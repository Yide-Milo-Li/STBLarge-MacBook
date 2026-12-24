# Choosing a Qwen4 prefill span

With [layer-wise prefill](device-prefill.md) enabled, use
`STBL_METAL_PREFILL_SPAN_CAP` to compare split and
[packed SwiGLU](prefill-batch-swiglu.md) at the same span length. The cap
limits positions per span. Keep `STBL_METAL_LAYER_PREFILL_BYTES` fixed and
check the actual capacity in `stbl_metal_prefill_stats` on both runs.
Either layout can hit the byte limit first.

`STBL_METAL_PREFILL_SHORT_TAIL` sets a target maximum length for the last
nonempty span. A shorter final pass can change which experts the first decode
step finds in the cache. It costs an extra visit to every layer. Measure
prefill time separately from decode time and cache misses.

Each `stbl_prefill` call plans its own spans. By default terminal chat
[feeds a long prompt in several calls](prefill-latency.md#what-to-compare),
and a saved history checkpoint can split one too. A tail target applies to
every such piece. At 64 MiB, a target of 64 turns a 512-token piece from one
pass into 504 + 8 in either layout. To compare schedules, time a single call
for the whole prompt.

Both settings take unsigned decimal position counts through 4294967295.
Unset or zero disables each one. Empty strings, signs, whitespace, other
characters and overflow fail before the call can commit a pending verification
block. The ABI reads these settings only for prompts longer than eight tokens
with layer prefill enabled, a nonzero byte budget and no stream or route dump.

## How the planner chooses a capacity

The [planner](../../stbl/models/qwen4_moe/metal/prefill_storage.h) takes the
smallest of the prompt length, byte-limited capacity and any active cap. If
the whole prompt fits, it can end mid-tile. Otherwise the planner rounds down
to a multiple of eight. A capacity of eight or less selects chunked prefill.

For a prompt of `N` positions and capacity `C`, the ordinary pass count is
`P = ceil(N / C)`. The last span has `N - (P - 1) * C` positions, including a
full span when `C` divides `N`. If it exceeds an active tail target, the
planner tries the largest multiple of eight at most `(N - 1) / P`. This
leaves at least one position after `P` full spans. It uses that capacity only
if it exceeds eight and the new last span meets the target. Otherwise it
keeps `C`. Even a single full pass can split into two.

The host test below produced these schedules at 64 MiB with the
Qwen4-35B-A3B layout on x86-64 WSL2, g++ 13.3. Each expression gives the
full spans followed by the last span.

| Positions | Layout | Cap | Tail target | Schedule |
|---:|---|---:|---:|---|
| 4,096 | Split | 0 | 0 | 5 × 776 + 216 |
| 4,096 | Packed | 0 | 0 | 3 × 1,080 + 856 |
| 4,096 | Packed | 776 | 0 | 5 × 776 + 216 |
| 4,096 | Packed | 0 | 64 | 4 × 1,016 + 32 |
| 8,192 | Split | 0 | 64 | 11 × 744 + 8 |
| 8,192 | Packed | 0 | 64 | 8 × 1,016 + 64 |

When either setting is active, both layouts charge the aligned shared span,
route selections, expert groups, position/rank pairs, membership table and
job descriptors. Packed spans also charge the reusable activation workspace.
The original split control keeps its alignment allowance and excludes the
fixed job table, so a tight budget can give a smaller split span when a
setting is active. The reported shared bytes exclude host tables. The
decoder keeps its existing context checks, cache slots, MTP reservations
and lease limits.

## Verification

Run the planner and allocation checks from the repository root.

```sh
make -C stbl/metal/engine -j2 CXX=g++ test-prefill-span test-prefill-span-sanitize
```

[The ABI test](../../tests/metal/decode/test_prefill_span_abi.py) takes
`--lib` and `--ckpt` for a converted four-layer fixture with `ids.txt`.
Run it with and without `--draft`. The
[tail fault test](../../tests/metal/decode/test_prefill_span_faults.cpp)
uses the `test-prefill-span-faults` target with the fixture as `CKPT`.

On the same WSL2 host, a CPU dispatcher ran the converted four-layer Qwen4
fixture. At 33 positions, a cap of 24 and a tail target of one gave
`16 + 16 + 1`. With packed SwiGLU, grouped F11, pipeline, direct views,
fused reduction and MTP, the token, final logit bits, session, fixed drafts
and continuation matched chunked prefill. A failure before the last span's
expert commit allowed recovery from a saved session. A lost completion
retained the span, quarantined the exposed slot and required a reopen.
Native Metal arithmetic, memory pressure, cache retention and throughput
require device measurements.
