# Phase 2.7 — Qwen4-35B-A3B on Apple M5 Pro

Use **GD** for a single decode position with eight ready F11 K-layout experts on the qualified profile. Gate/up uses `dec4w_s0` (1,024 × 2,048) and down uses `dec4b_s0` (2,048 × 512). [F11Policy](../../stbl/models/qwen4_moe/metal/f11_policy.h) binds both variants explicitly. The [caller contract](ready-slots.md) covers slot ownership, submission and scalar rollback.

The [full sweep](phase2.7-m5pro-full.json), [forward run](phase2.7-m5pro-run1.json), [reverse run](phase2.7-m5pro-run2.json) and [decision](phase2.7-m5pro-decision.json) used `f930494d2af824453058d189f6b98fcc299e3df1`. The [selected replay](phase2.7-m5pro-selected.json) and [forced scalar replay](phase2.7-m5pro-scalar.json) used `fbc0f772034d593e42ce91e110c643c902b2cb62`. The compute change was confined to the request policy. The shader, encoding, storage and timing paths stayed fixed. The [manifest](phase2.7-m5pro-manifest.json) records file hashes and run IDs.

## Qualification

Seed 1 used BF16 checkpoint `c93e56b88723044caa5fb44d752795e41f7a0cc8` and version 1 stores. The [checkpoint checks](real-checkpoint.md) covered 10,496 slots and 20,992 host projection comparisons. Both F11 paths covered 20,480 main and 512 MTP projections with zero FP32, BF16, nonfinite or path mismatches. All 80 main sublayers across 40 layers ran GD together with and without tracing. All four comparisons passed under the [numerical contract](numerical-contract.md).

Each process warmed each cell for at least 50 ms, then ran 24,576 measured workloads over four pools in opposite orders. Each real-main sample used one of 384 slots or one of 48 eight-slot groups. The minimum intervening packed weights were 1,039.875 MiB for gate/up and 528.75 MiB for down. Both processes ran on AC power with nominal thermal readings at start and finish.

The ratios below divide candidate GPU latency by scalar F11 latency. Both runs must pass independently. SS uses `scalar_s256` twice. GS and SD replace one projection each. All three candidate pairs passed, so GD had priority.

| Gate | Forward | Reverse | Maximum |
|---|---:|---:|---:|
| Eight gate/up p50 | 0.6984 | 0.6958 | 0.95 |
| Eight gate/up p95 | 0.7030 | 0.6962 | 1.05 |
| Eight down p50 | 0.7653 | 0.7715 | 0.95 |
| Eight down p95 | 0.7750 | 0.7782 | 1.05 |
| Fixed routes GD p50 | 0.7721 | 0.7756 | 1.02 |

Preflight checked 98,304 gate/up and 196,608 down SIMD-groups per pool per variant. Both selected kernels read exceptions directly by design. Scalar staging overflowed in 49,152 and 98,304 groups respectively in the forced pool and zero groups in real main, Phase 0 synthetic and 10% exceptions. The full checkpoint also had zero scalar overflows.

## Real main results

Latency cells give p50 / p95 in µs. The final columns divide BF16 p50 by selected F11 p50 for each run. Each single projection has 768 samples per configuration and each other row has 96.

| Workload | Forward GPU | Reverse GPU | Forward wall | Reverse wall | BF16/F11 GPU F/R | BF16/F11 wall F/R |
|---|---:|---:|---:|---:|---:|---:|
| Single gate/up | 22.917 / 24.375 | 22.375 / 23.831 | 143.605 / 192.560 | 143.166 / 193.435 | 0.7727 / 0.7970 | 0.9613 / 0.9635 |
| Single down | 17.375 / 18.860 | 17.250 / 18.167 | 135.688 / 174.467 | 137.292 / 177.370 | 0.6331 / 0.6232 | 0.9538 / 0.9791 |
| Eight gate/up | 132.979 / 135.781 | 132.208 / 133.781 | 267.978 / 307.864 | 281.833 / 323.875 | 1.0002 / 0.9967 | 0.9953 / 0.9882 |
| Eight down | 100.354 / 102.802 | 101.792 / 104.771 | 236.333 / 293.042 | 239.208 / 280.854 | 0.7554 / 0.7714 | 0.8925 / 0.8830 |
| Fixed routes GD | 243.979 / 247.125 | 242.833 / 246.656 | 434.417 / 509.229 | 431.021 / 491.584 | 0.8756 / 0.8710 | 0.9159 / 0.8994 |
| Complete GD | 291.437 / 297.271 | 290.604 / 296.677 | 628.938 / 710.802 | 650.813 / 713.792 | 0.8883 / 0.8872 | 0.9080 / 0.8829 |
| Complete SS | 363.792 / 367.729 | 362.354 / 368.125 | 691.271 / 772.593 | 710.812 / 786.468 | — | — |
| Complete BF16 | 258.875 / 266.281 | 257.813 / 265.792 | 571.062 / 681.542 | 574.625 / 677.021 | — | — |

GD reduced complete GPU p50 by about 20% and wall p50 by 8.4–9.0% relative to SS. Neither p95 regressed. **No workload beat BF16 on the same metric in both runs.** The 1.35–1.43× projection goal remains unmet. These preloaded measurements exclude SSD reads, initial staging and compilation. They establish no token throughput, end-to-end parity or MTP routing result.

## Phase 3 handoff

The routed chain needs 18 dispatches and 57,344 scratch bytes. A complete sublayer uses a router dispatch followed by 23 dispatches, 69,136 total scratch bytes and a separate 4,096-byte output. Two in-flight sublayers need 138,272 disjoint scratch bytes before padding. Keep both slot bindings pinned through the final reader. The shared weights remain CPU-staged.

| Complete GD stage, µs p50 / p95 | Forward | Reverse |
|---|---:|---:|
| Prepare | 0.250 / 0.541 | 0.375 / 0.501 |
| Slot lookup | 0.042 / 0.219 | 0.042 / 0.208 |
| Select routes | 8.041 / 8.355 | 7.959 / 8.250 |
| Set routes | 0.000 / 0.042 | 0.000 / 0.042 |
| Encode both batches | 21.146 / 26.208 | 22.771 / 25.355 |
| Router commit through completion | 164.334 / 191.708 | 167.084 / 190.969 |
| Both commits through completion | 597.478 / 676.104 | 619.751 / 681.147 |
| Per-sample wall minus GPU | 333.604 / 416.166 | 356.396 / 422.136 |

Commit intervals overlap GPU execution and include the router once in the total. Wall minus GPU is a signed residual. Quantiles do not add.

Both policies reproduced the explicit plans, rank maps and BF16 outputs on contiguous slots, shuffled slots with holes and split buffers. Each placement passed 28 lifetime and guard checks, including two requests committed before either wait. See the [replay commands](ready-slots.md#reproduce-the-handoff-test).

## Recompute

Run `python3 -B tests/metal/compute/check_phase27.py` at the repository root. The [checker](../../tests/metal/compute/check_phase27.py) uses only Python and the archived files. Each summary preserves 6,144 real-main events in execution order. The checker interpolates at `q × (n − 1)`, verifies both orders, thresholds and BF16 ratios, and checks the two replays.

With the original local archives, append `--runs-dir stbl/build/metal/compute/runs` to verify the raw timing hashes, all four pools and the original explicit replay. The decision hashes the original reports. The manifest hashes the compact summaries separately.
