# Dependent single-input MoE windows

[MoE chain](../../stbl/models/qwen4_moe/metal/moe_chain.h) is an opt-in experiment for Qwen4 main layers. It evaluates one BF16 vector at a time against real weights, with all 256 experts of each layer resident. It uses the [experimental shader](../../stbl/metal/compute/throughput.metal). The production shader, kernel selection and default CPU routing are unchanged.

Each layer receives the result of the preceding layer. The bridge uses the Metal weighted sum with two unit weights on the input and the MoE output. The benchmark checks it independently against a host BF16 addition on the test inputs. This isolates the dependency between consecutive MoE blocks. There is no attention, normalization, embedding, KV update, sampling or streamed expert load in a timed sample. Neither the input distribution nor the bridge represents a full decoder. Window latency cannot establish tokens per second.

## Execution and safety

1. [ResidentMoeLayer](../../stbl/models/qwen4_moe/metal/moe_chain_weights.cpp) creates one slab per layer. It stores the BF16 router and shared projections followed by all F11 gate/up blocks, all down blocks and the layer's own exception list with eight guard bytes. It verifies each original packed slot against its CRC and BF16 source, relocates the row starts into the local list and binds each block with a full scan. In control mode it decodes the relocated image again and compares every word with the checkpoint. The optional raw control shares the router and shared projections.
2. Pass the ordered layer descriptors to `MoeChain::create`. The owners and dispatcher must outlive the chain. Keep the weights immutable and use a separate chain for each simultaneous caller. `run` copies one 2,048-word input. It exposes layer results only on success. The next call invalidates those results.
3. In checked device mode each group runs without an intermediate host wait. The final weighted sum of one layer writes the next router's input. The dispatcher keeps its byte-range barriers. Each layer has distinct scratch, logits and route storage. After a successful wait the host recomputes selection from each layer's device logits in dependency order. It checks expert IDs, ranks, physical indices and the BF16 weights actually consumed by the weighted sum. On disagreement it recomputes that layer and the rest of its group through the serial device-projection and CPU-selection path before continuing. GPU execution errors fail the call. The returned selections always come from the host. Unchecked GPU softmax remains experimental under the [numerical contract](numerical-contract.md).
4. The optional [dispatcher cache](../../stbl/metal/compute/dispatcher.mm) stores immutable descriptor tables by projection. A hit requires the same shape, layout, slot order, expert IDs, weight slices, exception bindings, common exception slice and strides. The dispatcher rechecks the dynamic buffers and the first projection. Rebinding a block invalidates the entire slab's cached generation, even on a failed scan. Commit checks cached generations under the same lock as in-flight admission. Reservations cover each projection's full span, including gaps. Use ordinary per-slot validation for streaming. The cache never stores routing decisions or activations.

## Controls

The [benchmark](../../metal/bench/bench_moe_chain.cpp) uses a separate serial BF16 workspace to generate a trace for every input. It verifies every path's logits, rank order, host FP32 route weights, MoE output and bridge output at every layer. Trace comparison runs outside timing. CPU re-selection and any necessary recovery run inside timing.

| Path | Route computation | Weight format | Submissions per four layers | Cached tables |
| --- | --- | --- | ---: | --- |
| `bf16` | GPU logits, CPU selection | BF16 | 8 | No |
| `gd` | GPU logits, CPU selection | F11 | 8 | No |
| `host` | CPU logits and selection | F11 | 4 | No |
| `bf16_chain` | Checked device | BF16 | 1 | Yes |
| `layer_wait` | Checked device | F11 | 4 | Yes |
| `uncached_chain` | Checked device | F11 | 1 | No |
| `pairs` | Checked device | F11 | 2 | Yes |
| `chain` | Checked device | F11 | 1 | Yes |

These counts assume no recovery. Each replayed layer adds two submissions and 25 dispatches. The GD and host controls explicitly bind dec4 words for gate/up and dec4 bytes for down on the same experimental shader as the candidate. The checked F11 path uses the routed four-word decoder for both projections. The GD row is a same-process control, separate from P2.7 qualification. Only the comparison to `layer_wait` isolates grouping and only the comparison to `uncached_chain` isolates descriptor reuse. The paired BF16 and F11 chains compare both format and decoder. The benchmark does not isolate projection ordering from the other load-time layout changes.

## M5 Pro results

The [six runs and raw samples](moe-chain-m5pro.json) on `98916b9-dirty` ([before the rebase](revisions.md)) missed the 10× target. Relative to explicit GD in the same process, the checked F11 chain improved wall p50 by 1.895–1.909× and GPU p50 by 0.999–1.010×. Relative to the previous host projection it improved wall p50 by 1.497–1.531×. Most of the wall gain came from work outside GPU execution.

All times below are microseconds for **one dependent four-layer window**. The first three time columns and the speed ratio use wall p50. Ratios use unrounded values. Order refers to the benchmark paths. Layers always run in increasing order.

| Layers | Order | GD | Host | Chain | GD / chain | GD p95 | Chain p95 | GD GPU p50 | Chain GPU p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–3 | forward | 2027.92 | 1605.19 | 1066.81 | 1.901× | 2396.91 | 1353.57 | 813.67 | 806.58 |
| 0–3 | reverse | 2020.35 | 1625.77 | 1062.71 | 1.901× | 2184.36 | 1130.56 | 812.21 | 808.60 |
| 16–19 | forward | 2021.04 | 1596.38 | 1066.56 | 1.895× | 2171.23 | 1149.83 | 810.33 | 811.08 |
| 16–19 | reverse | 2024.98 | 1619.23 | 1064.23 | 1.903× | 2590.38 | 1655.49 | 819.48 | 811.54 |
| 36–39 | forward | 2028.19 | 1601.04 | 1062.29 | 1.909× | 2459.59 | 1293.45 | 813.92 | 806.04 |
| 36–39 | reverse | 2028.25 | 1626.92 | 1062.73 | 1.909× | 2146.21 | 1134.03 | 813.85 | 807.75 |

- **Synchronization.** With the same checked kernels and cached tables, moving from one wait per layer to one wait per window cut wall p50 by 27.1–27.9%. The usual path went from eight submissions and 100 dispatches in GD to one submission and 44 dispatches in the chain.
- **Weight access.** With one wait in both paths, reusing the projection tables cut wall p50 by 14.3–15.8%. These two reductions have different baselines and cannot be added. The four-layer packed resident weights occupied about 4.60 GB per window versus 6.47 GB for BF16. With the same grouping and caching, F11 cut wall p50 by 6.36–7.46% over the BF16 chain. Its wall p95 was higher in three of six runs.
- **Remaining gap.** The 10× wall budget was 202.0–202.8 µs. Selected weights including exceptions averaged 172.19–172.38 MB per input across the four layers. These are logical bytes. A separate local read probe rotated through four disjoint synthetic regions, reading 169,410,560 bytes per submission (payload excluding exceptions) and checking the XOR result. Across 960 reads the GPU median was 585.40 µs. Across 960 empty submissions the wall median was 129.38 µs. The two probes describe specific access and submission patterns. Their times cannot be added or used as a hardware lower bound.

Four setup threads loaded and validated both formats in 8.26–8.86 s per process, outside timing. The three windows covered 3,072 expert slots and 6,144 projections. Each layer saw 256 different ordered top-eight tuples per run. All 49,152 layer comparisons across 12,288 timed calls matched serial BF16 after any required replay.

The accepted intervals ran on AC power with nominal thermal readings and zero swap activity. The final binary discarded 45 entire rounds for swap activity, 21 in the six successful processes and 24 in two processes that each reached the 12-round retry limit. The archive records both sets of exclusions. Each retry repeated warm-up and kept the first complete swap-free round. No sample was removed based on latency. These measurements describe resident execution under those conditions.

### L38 rounding and recovery

In both orders of the L36–39 window, measured input 112 (zero-based, seed `1657012352`) selected the correct experts but crossed a BF16 rounding boundary at L38. For experts 197 and 61 at zero-based ranks 4 and 5, the host weight was 0.117431648 (`0x3df1` after rounding) and the device weight was 0.117431641 (`0x3df0`). The FP32 difference was one ULP.

A separate instrumented run found 503 differing MoE words and 198 differing bridge words at L38 before recovery. At L39 the counts were 1,135 and 554 respectively, out of 2,048 words each. The four-layer chain replayed L38 and L39 with host selection, restoring bitwise equality. The per-layer wait control replayed only L38. All timed results include the checks and replay costs.

## Reproduction

Validate the archived runs from the repository root without a device or checkpoint. The shader has changed since, so the checker compares these runs with the SHA-256 of `throughput.metal` that the archive records. Adding `--require-10x` rejects this archive with `10x target missed`. `make -C stbl/metal/compute test-host` makes both checks.

```sh
python3 -B tests/metal/compute/check_moe_chain.py docs/metal/moe-chain-m5pro.json
```

Run on an idle, AC-powered Metal Mac. Both weight formats together occupy about 11 GB of device allocations during the benchmark. Each invocation validates the weights before warm-up. The real runs use 16 warm-ups followed by 256 distinct seeded inputs. All eight paths run sequentially for each input. The first path rotates. A second process reverses the path order on the same vectors.

```sh
export CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-chain
for first in 0 16 36; do
  for order in forward reverse; do
    make -C stbl/metal/compute bench-chain FIRST="$first" ORDER="$order" || exit 1
  done
done
```

The [checker](../../tests/metal/compute/check_moe_chain.py) verifies the shader hash (that of `--kernels` for a new report), checkpoint revision, sample counts, dispatches, submissions, hits, replay costs, power, thermal state and memory counters. It recomputes p50 and p95 at fractional index `q * (n - 1)`. A successful check means the run is valid. To require at least 10× on both median wall and GPU time relative to same-run GD, use the additional gate below.

```sh
python3 -B tests/metal/compute/check_moe_chain.py --require-10x stbl/build/metal/compute/moe-chain-0-forward.json
```
