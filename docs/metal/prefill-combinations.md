# Comparing Qwen4 prefill switches

Use `--arm` to select `chunked`, the original `layer` pass, or one or more
layer optimizations joined by `+`. The tools set every switch explicitly for
these runs. They leave the engine defaults and the [paired suite](phase5-suite.md)
unchanged.

| Name | Environment variable | Evidence in a layer trace |
| --- | --- | --- |
| `batch-swiglu` | `STBL_METAL_PREFILL_BATCH_SWIGLU` | One `batch_swiglu` dispatch per routed batch. The control has one `rank_swiglu` per job. |
| `pipeline` | `STBL_METAL_PREFILL_PIPELINE` | At least one successful `ahead_leases` acquisition. Deferred attempts alone fail. |
| `fused-reduce` | `STBL_METAL_PREFILL_FUSED_REDUCE` | Only `fused_reduce` appears for reduction, with `ceil(rows / 64)` dispatches per span and layer. The control has two `reduce` dispatches per position and layer. |
| `direct-span` | `STBL_METAL_PREFILL_DIRECT_SPAN` | `direct_span_tiles` equals the layer count times the number of eight-position tiles, rounding the tail up. |
| `coalesce-reduce` | `STBL_METAL_PREFILL_COALESCE_REDUCE` | Groups up to eight consecutive `fused_reduce` dispatches per submission within each layer and span. Requires `fused-reduce`. |
| `batch-lookup` | `STBL_METAL_PREFILL_BATCH_LOOKUP` | One batched residency query per layer and span in `batch_lookup_layers`. |
| `fast-plan` | `STBL_METAL_PREFILL_FAST_PLAN` | One call to the reusable planner per layer and span in `fast_plan_layers`. |

## Choose a comparison

From the repository root, print the matrix or run the offline tests.

```sh
tests=tests/metal/decode
python3 -B "$tests/prefill_compare.py" matrix
python3 -B "$tests/prefill_compare.py" matrix --bf16-tiles 1
python3 -B "$tests/test_prefill_combinations.py"
```

The matrix includes the [BF16 tile request](prefill-profile.md#pin-bf16-tiles-before-opening-the-model)
in every generated command. It stays fixed while the prefill arm changes.

The default matrix lists `chunked`, `layer` and standalone `pipeline` at
64 MiB for the layer paths. These are comparisons to run. Keep chunked
as the default until the [decode checks](prefill-qualification.md) and
the other qualification gates pass. Each pair gives the
[profile](prefill-profile.md) arguments. Each arm gives the corresponding
capacity and application arguments. To reproduce the original 17 arms
and 59 pairs, request `matrix --arm batch-swiglu+pipeline+fused-reduce+direct-span`
explicitly. The matrix generator launches no workers.
Use `--mib` to choose a common budget. Both layer arms must use the same
budget. Chunked takes no budget in the capacity or application commands.
For profiles, `--arm` selects B. The control A defaults to chunked.

To isolate the host work, run `matrix --arm batch-lookup+fast-plan`.
Test each option separately and together. The trace must show zero for
each inactive path, including both counters on the chunked control. An
active path must cover every layer of every span, including a partial
final span. The checker still accepts older traces without these counters
for comparisons that use neither option. Check the two decode windows
against chunked before retaining a candidate.

Compare the combination with `--against chunked` for total prefill gain and
with `--against layer` for the gain over grouping alone. To measure the
incremental effect of one switch, remove just that switch from the candidate
and use the resulting arm as the control. The commands below compare
standalone pipeline with chunked. The original `--switch pipeline`
compares pipeline alone with layer. Keep the budget sweep separate.

## Check command grouping

Use `--against fused-reduce --arm fused-reduce+coalesce-reduce` to isolate
the effect of [grouping reduction submissions](prefill-reduce.md). To include grouping,
pass `--arm fused-reduce+coalesce-reduce` to `prefill_compare.py matrix`,
adding any other switches to the same arm. The matrix omits combinations
that would enable grouping without fusion.

Both arms dispatch once per 64 positions or remainder. The trace checker
verifies the dispatch count of each submission, including the last one
before a layer or span boundary. The grouped arm needs a span longer than
64 positions to demonstrate grouping. Only the `smoke` fixture changes
length for this comparison, using 65 tokens in a 128-position context.
Native input lengths stay fixed. The offline comparison lists submission
counts by kind alongside the dispatch counts by stage.

## Separate the span schedule from the computation

Add `span-cap=N` or `short-tail=N` to an explicit arm. Use a positive decimal
position count through 4294967295 without leading zeros. Omit a limit to
disable it. The workers clear inherited settings and record the requested
limits in each call. For a 4,096-token screen at 64 MiB, try these pairs.

| Question | `--against` | `--arm` |
| --- | --- | --- |
| How does packed SwiGLU perform at a common cap? | `span-cap=776` | `batch-swiglu+span-cap=776` |
| What does a shorter final span cost with packing enabled? | `batch-swiglu` | `batch-swiglu+short-tail=64` |

Check the actual capacities before attributing a difference to packing.
The byte budget can bind first. The final span has
`positions - (spans - 1) * span_capacity` tokens. A tail target can add
one layer pass or leave the schedule unchanged if no aligned split works.
The checker rejects a capacity above the cap and a missed target reachable
in one extra pass. Compare first and steady decode misses alongside prefill
time. See the [span planner](../../stbl/models/qwen4_moe/metal/prefill_storage.h)
for the layout costs.

## Collect and verify one pair

Use the following Bash commands with the four-layer Qwen4 CPU fixture
and libraries that support pipeline. Set `CKPT`
to the fixture beside its converted stores, `LIB` to the ordinary CPU library,
`TRACE` to its separate diagnostic build and `OUT` to an empty directory outside
the checkout. Keep each failed or flagged attempt and use fresh paths for a retry.

```bash
python3 -B "$tests/prefill_profile.py" --ckpt "$CKPT" --lib "$TRACE" --out "$OUT/trace" --matrix smoke --mode trace --timing-lib "$LIB" --against chunked --arm pipeline
for run in first repeat parity; do
  mode=time
  if [ "$run" = parity ]; then mode=parity; fi
  python3 -B "$tests/prefill_profile.py" --ckpt "$CKPT" --lib "$LIB" --out "$OUT/$run" --matrix smoke --mode "$mode" --against chunked --arm pipeline
done
python3 -B "$tests/prefill_compare.py" profile "$OUT/first" "$OUT/repeat" "$OUT/parity" "$OUT/trace" > "$OUT/comparison.json"
```

For native capture use the production checkpoint, both matching libraries
and the [profile runner's compiler and host settings](prefill-profile.md#run-a-session).
Use `screen` or `confirm` in place of `smoke`. Time the ordinary build in
A/B then B/A order and repeat the full sequence in a second session.
Parity compares both arms and forced chunked prefill within one open.
If either arm uses `fused-reduce`, the worker opens with that switch on to
load its shader, then sets it for each prefill call. The forced chunked
control turns it off.
The profile, capacity and native application comparisons require the digest
of `kernels_qwen4_prefill_reduce.metal` whenever the pair uses this switch.
Only a chunked control gets the 15% comparison. Each case keeps its own
input, context, MTP setting, repeat noise and first and steady decode windows.

The checker matches the ordinary library hash recorded at trace capture,
compiler description, host, shaders, checkpoint, input, cache policy, spans,
lookups, logits and continuation. The diagnostic library has its own digest.
Pass the ordinary build's `--compiler` text to the trace session as well. An
extra trace flag in that text makes the sessions differ.
The binary switch names detect missing options. Only the trace shows activation,
and only for its own calls. A trace from an older library can lack
`direct_span_tiles` on the earlier paths. A build exposing direct span must
report zero when it is off. Native trace differences subtract A from B.
Do not add GPU time to the exposed row, slot or
submission waits. Mixed submissions stay under `mixed`. MTP flush can include
the same intervals.

## Check capacity and application behavior

This capacity plan reads the fixture metadata without opening a library.

```sh
python3 -B "$tests/run_decode_capacity.py" --lib "$LIB" --ckpt "$CKPT" --ids "$CKPT/ids.txt" --capacities 80 --contexts 64 --layer-prefill-bytes 67108864 --arm pipeline --plan-only --json "$OUT/capacity-plan.json"
```

For a native [scan](phase5-capacity.md), use production IDs, the target capacity
and context, a 60-second VM preflight and separate JSON paths for A and B.
Omit `--plan-only` and run both MTP modes to the context limit. Pass the files
in A/B order to `prefill_compare.py capacity` with `--capacity` and `--context`.
Explicit arms use capacity schema 5. Historical schema 3 pairs remain
readable separately. A completed native pair records memory
observations with `fits: null`. Keep the original default-capacity checks
separate. They do not accept these experimental scans.

The [application probe](prefill-latency.md) uses a separate tokenizer fixture
and a mock library for this check. It runs the checkout's CLI and loopback
server, including cancellation, session restore and prefix reuse.

```bash
for i in 0 1 2 3; do
  args=(--arm chunked)
  if [ "$i" = 1 ] || [ "$i" = 2 ]; then args=(--arm pipeline --layer-bytes 67108864); fi
  python3 -B "$tests/prefill_latency.py" --mock "${args[@]}" > "$OUT/latency-$i.json"
done
python3 -B "$tests/prefill_compare.py" latency "$OUT"/latency-{0,1,2,3}.json > "$OUT/latency.json"
```

For native application runs replace `--mock` with the production `--lib` and
`--ckpt`. Keep mix, token count, context, MTP and scenario fixed for all four
runs. The checker rejects overlapping or reordered sessions and reports
call lengths by turn. With MTP off it also compares the saved session state
between processes. With MTP on that state includes draft costs measured in
each process, so use the same-open parity session. Native runs also report
first-token, first-text and cancellation times where present. Add
`--profile "$OUT/first"` to either offline comparison to check its build,
arms and budget against the ordinary native timing session. For capacity
comparisons, choose a context covered by that profile and match the cache
policy, effective slots and CRC. Application runs always open the default
cache, so their slots and CRC must match the profile's recorded policy at
the application context.

The capacity and application workers record the settings they received
and check native spans. The ordinary ABI cannot identify the selected
reduction, buffer layout or lease schedule. Activation stays unverified.
The application mock checks propagation only. A separate WSL run with
the CPU dispatcher exercised all four switches together on a four-layer
fixture. The 17-token profile matched chunked prefill and the original
layer pass with MTP off and on. A 33-token prompt at 1 MiB exercised
two 16-token spans and a one-token tail. GPU arithmetic, memory use and
speed still need verification on Apple Silicon.
