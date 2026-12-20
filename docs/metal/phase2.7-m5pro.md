# Phase 2.7 — Qwen4-35B-A3B on Apple M5 Pro

Use **GD** for a single decode position with eight ready F11 K-layout experts on the qualified profile. Gate/up uses `dec4w_s0` (1,024 × 2,048) and down uses `dec4b_s0` (2,048 × 512). [F11Policy](../../stbl/models/qwen4_moe/metal/f11_policy.h) binds both variants explicitly. The [caller contract](ready-slots.md) covers slot ownership, submission and scalar rollback.

The [full sweep](phase2.7-m5pro-full.json), [forward run](phase2.7-m5pro-run1.json), [reverse run](phase2.7-m5pro-run2.json), [decision](phase2.7-m5pro-decision.json), [selected replay](phase2.7-m5pro-selected.json) and [forced scalar replay](phase2.7-m5pro-scalar.json) all used `98916b9836667f36846ef2588abe3b8451e89b2c` ([before the rebase](revisions.md)). The [manifest](phase2.7-m5pro-manifest.json) records file hashes and run IDs.

This archive replaces the first selection, which `f930494d2af824453058d189f6b98fcc299e3df1` measured with serial encoders. Since then the dispatcher encodes batches concurrently, with buffer barriers between conflicting dispatches, and route selection takes a single pass. `kernels.metal` is byte for byte the qualified source. The selection was repeated on the new dispatcher and chose GD again. The first archive remains in the git history. The [Phase 3.1 probe](phase3-probe.md) and the historical reference in the [resident throughput benchmark](moe-throughput.md) still cite its serial-dispatcher figures.

## Qualification

Seed 1 used BF16 checkpoint `c93e56b88723044caa5fb44d752795e41f7a0cc8` and version 1 stores. The [checkpoint checks](real-checkpoint.md) covered 10,496 slots and 20,992 host projection comparisons. Both F11 paths covered 20,480 main and 512 MTP projections with zero FP32, BF16, nonfinite or path mismatches. All 80 main sublayers across 40 layers ran GD together with and without tracing. All four comparisons passed under the [numerical contract](numerical-contract.md).

Each process warmed each cell for at least 50 ms, then ran 24,576 measured workloads over four pools in opposite orders. Each real-main sample used one of 384 slots or one of 48 eight-slot groups. The minimum intervening packed weights were 1,039.875 MiB for gate/up and 528.75 MiB for down. Both processes ran on AC power with nominal thermal readings at start and finish.

The ratios below divide candidate GPU latency by scalar F11 latency. Both runs must pass independently. SS uses `scalar_s256` twice. GS and SD replace one projection each. All three candidate pairs passed, so GD had priority.

| Gate | Forward | Reverse | Maximum |
|---|---:|---:|---:|
| Eight gate/up p50 | 0.6440 | 0.6413 | 0.95 |
| Eight gate/up p95 | 0.6506 | 0.6437 | 1.05 |
| Eight down p50 | 0.6916 | 0.6934 | 0.95 |
| Eight down p95 | 0.6909 | 0.6864 | 1.05 |
| Fixed routes GD p50 | 0.6746 | 0.6855 | 1.02 |

Preflight checked 98,304 gate/up and 196,608 down SIMD-groups per pool per variant. Both selected kernels read exceptions directly by design. Scalar staging overflowed in 49,152 and 98,304 groups respectively in the forced pool and zero groups in real main, Phase 0 synthetic and 10% exceptions. The full checkpoint also had zero scalar overflows.

## Real main results

Latency cells give p50 / p95 in µs. The final columns divide BF16 p50 by selected F11 p50 for each run. Each single projection has 768 samples per configuration and each other row has 96.

| Workload | Forward GPU | Reverse GPU | Forward wall | Reverse wall | BF16/F11 GPU F/R | BF16/F11 wall F/R |
|---|---:|---:|---:|---:|---:|---:|
| Single gate/up | 22.125 / 23.194 | 22.125 / 23.125 | 142.250 / 191.944 | 149.125 / 189.042 | 0.8060 / 0.7947 | 0.9663 / 0.9718 |
| Single down | 17.042 / 17.875 | 17.042 / 17.750 | 137.562 / 185.429 | 137.250 / 176.807 | 0.6235 / 0.6235 | 0.9544 / 0.9561 |
| Eight gate/up | 110.375 / 113.021 | 109.875 / 111.531 | 244.688 / 289.792 | 256.042 / 278.354 | 1.0898 / 1.0899 | 1.0362 / 1.0418 |
| Eight down | 64.750 / 66.000 | 64.750 / 65.208 | 192.937 / 239.875 | 201.145 / 236.688 | 0.9254 / 0.9247 | 0.9779 / 0.9709 |
| Fixed routes GD | 180.792 / 186.656 | 180.375 / 181.813 | 340.520 / 397.917 | 344.500 / 385.125 | 1.0211 / 1.0223 | 1.0226 / 1.0008 |
| Complete GD | 209.000 / 212.438 | 209.458 / 212.135 | 504.771 / 556.688 | 518.938 / 550.250 | 1.0357 / 1.0342 | 1.0195 / 0.9912 |
| Complete SS | 287.354 / 291.187 | 283.042 / 291.198 | 594.854 / 678.386 | 590.604 / 678.896 | — | — |
| Complete BF16 | 216.458 / 223.750 | 216.625 / 220.073 | 514.604 / 548.395 | 514.375 / 556.583 | — | — |

GD reduced complete GPU p50 by 26–27% and wall p50 by 12.1–15.1% relative to SS. Neither p95 regressed. Selected F11 beat BF16 in both runs on five rows: eight gate/up GPU and wall by 3.6–9.0%, fixed routes GD GPU and wall by 0.1–2.3%, and complete GD GPU by 3.4–3.6%. Complete GD wall beat BF16 in the forward run only. Single projections and eight down stayed slower than BF16. The margins are small and come from two runs on one machine. The 1.35–1.43× projection goal remains unmet. These preloaded measurements exclude SSD reads, initial staging and compilation. They establish no token throughput, end-to-end parity or MTP routing result.

## Phase 3 handoff

The routed chain needs 18 dispatches and 57,344 scratch bytes. A complete sublayer uses a router dispatch followed by 23 dispatches, 69,136 total scratch bytes and a separate 4,096-byte output. Two in-flight sublayers need 138,272 disjoint scratch bytes before padding. Keep both slot bindings pinned through the final reader. The shared weights remain CPU-staged.

| Complete GD stage, µs p50 / p95 | Forward | Reverse |
|---|---:|---:|
| Prepare | 0.167 / 0.385 | 0.208 / 0.458 |
| Slot lookup | 0.042 / 0.250 | 0.042 / 0.083 |
| Select routes | 1.541 / 1.875 | 1.417 / 1.500 |
| Set routes | 0.000 / 0.042 | 0.000 / 0.042 |
| Encode both batches | 21.167 / 26.718 | 21.249 / 27.261 |
| Router commit through completion | 155.416 / 195.896 | 157.520 / 182.230 |
| Both commits through completion | 480.895 / 532.261 | 494.250 / 520.822 |
| Per-sample wall minus GPU | 296.604 / 347.928 | 309.188 / 340.479 |

Commit intervals overlap GPU execution and include the router once in the total. Wall minus GPU is a signed residual. Quantiles do not add.

Both policies reproduced the explicit plans, rank maps and BF16 outputs on contiguous slots, shuffled slots with holes and split buffers. Each placement passed 28 lifetime and guard checks, including two requests committed before either wait. See the [replay commands](ready-slots.md#reproduce-the-handoff-test).

## Recompute

Run `python3 -B tests/metal/compute/check_phase27.py` at the repository root. The [checker](../../tests/metal/compute/check_phase27.py) uses only Python and the archived files. Each summary preserves 6,144 real-main events in execution order. The checker interpolates at `q × (n − 1)`, verifies both orders, thresholds and BF16 ratios, and checks the two replays.

With the original local archives, append `--runs-dir stbl/build/metal/compute/runs` to verify the raw timing hashes, all four pools and the explicit replay of all four pairs. The decision hashes the original reports. The manifest hashes the compact summaries separately.
