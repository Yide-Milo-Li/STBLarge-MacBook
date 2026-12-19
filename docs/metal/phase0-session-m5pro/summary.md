# Phase 0 session phase0-session-20261219T023525Z

- Status: **complete**
- Revision: `5128ee58d276c1a74518d4da681322ab2b640a72`
- Device: Apple M5 Pro, 48 GiB
- OS: macOS 27.3 (26C62), power source: ac_power, energy mode: high_power
- 3 runs per configuration, 15 s between runs, 2026-12-19T02:35:25Z to 2026-12-19T02:45:52Z
- A checkpoint was given, so the dispatcher's kernels ran too.

## Configurations

| Name | Arguments | Purpose |
|---|---:|---:|
| `baseline` | `--io-file-gb 8` | every suite, as the first baseline ran them |
| `gemv` | `--only gemv` | the GEMV suite alone, BF16 before F11 in every case |
| `gemv-f11-first` | `--only gemv --gemv-order f11-first` | the GEMV suite alone, F11 before BF16 |
| `gemv-warm` | `--only gemv --gemv-warmup-ms 250` | the GEMV suite alone after 250 ms of GPU warm-up per kernel |
| `gemv-safe` | `--only gemv --math-mode safe` | the GEMV suite alone, kernels compiled with MTLMathModeSafe |
| `probe` | `--only gemv_probe` | warm-up, threadgroup size and exception density, one at a time |

## Runs, in the order they ran

| # | Configuration | Status | Seconds | Thermal state, start to end |
|---|---:|---:|---:|---:|
| 1 | `baseline` run 1 | ok | 48 | nominal to nominal |
| 2 | `gemv` run 1 | ok | 4 | nominal to nominal |
| 3 | `gemv-f11-first` run 1 | ok | 4 | nominal to nominal |
| 4 | `gemv-warm` run 1 | ok | 6 | nominal to nominal |
| 5 | `gemv-safe` run 1 | ok | 4 | nominal to nominal |
| 6 | `probe` run 1 | ok | 36 | nominal to nominal |
| 7 | `probe` run 2 | ok | 36 | nominal to nominal |
| 8 | `gemv-safe` run 2 | ok | 4 | nominal to nominal |
| 9 | `gemv-warm` run 2 | ok | 6 | nominal to nominal |
| 10 | `gemv-f11-first` run 2 | ok | 4 | nominal to nominal |
| 11 | `gemv` run 2 | ok | 4 | nominal to nominal |
| 12 | `baseline` run 2 | ok | 48 | nominal to nominal |
| 13 | `baseline` run 3 | ok | 48 | nominal to nominal |
| 14 | `gemv` run 3 | ok | 4 | nominal to nominal |
| 15 | `gemv-f11-first` run 3 | ok | 4 | nominal to nominal |
| 16 | `gemv-warm` run 3 | ok | 6 | nominal to nominal |
| 17 | `gemv-safe` run 3 | ok | 4 | nominal to nominal |
| 18 | `probe` run 3 | ok | 36 | nominal to nominal |

## Results

- `baseline`: 3 runs, 3 passed, complete
- `gemv`: 3 runs, 3 passed, complete
- `gemv-f11-first`: 3 runs, 3 passed, complete
- `gemv-warm`: 3 runs, 3 passed, complete
- `gemv-safe`: 3 runs, 3 passed, complete
- `probe`: 3 runs, 3 passed, complete
- `first-baseline`: 1 runs, 1 passed, NOT complete: 1 runs that passed, 3 are needed

Each cell is the median of the runs with the smallest and the largest in brackets.

| Metric | `baseline` | `gemv` | `gemv-f11-first` | `gemv-warm` | `gemv-safe` | `first-baseline` |
|---|---:|---:|---:|---:|---:|---:|
| GPU read, shared buffer (GB/s) | 282.1 (279.9 to 294.3) | n/a | n/a | n/a | n/a | 295.3 |
| GPU copy, shared buffer (GB/s) | 269.3 (265.4 to 271.1) | n/a | n/a | n/a | n/a | 271.2 |
| lm_head, BF16 (us) | 3,391.5 (3,378.7 to 3,463.5) | 3,404.6 (3,389.7 to 3,409.0) | 3,424.4 (3,412.1 to 3,439.4) | 3,414.1 (3,410.0 to 3,445.4) | 3,406.5 (3,396.6 to 3,449.2) | 3,438.8 |
| lm_head, F11 (us) | 3,646.2 (3,642.0 to 3,917.5) | 3,649.8 (3,649.3 to 3,653.1) | 3,677.4 (3,650.8 to 4,801.2) | 3,650.4 (3,648.7 to 3,655.3) | 3,656.5 (3,650.4 to 3,660.4) | 3,649.1 |
| lm_head, BF16 time / F11 time | 0.931 (0.862 to 0.950) | 0.933 (0.929 to 0.933) | 0.928 (0.713 to 0.942) | 0.935 (0.933 to 0.944) | 0.932 (0.930 to 0.942) | 0.942 |
| lm_head, GPU warm-up before F11 (ms) | 37.0 (36.9 to 37.7) | 37.1 (37.0 to 38.2) | 46.6 (45.9 to 70.6) | 258.3 (256.2 to 264.0) | 37.0 (36.7 to 42.2) | n/a |
| 8x gate_up, BF16 (us) | 117.7 (117.1 to 119.0) | 118.5 (116.8 to 121.3) | 117.8 (117.5 to 118.2) | 119.0 (118.8 to 122.8) | 117.9 (117.6 to 122.0) | 119.9 |
| 8x gate_up, F11 (us) | 142.1 (141.4 to 142.1) | 141.8 (141.8 to 141.9) | 142.2 (141.9 to 142.2) | 142.1 (141.8 to 142.1) | 142.1 (141.7 to 142.4) | 142.1 |
| 8x gate_up, BF16 time / F11 time | 0.828 (0.825 to 0.841) | 0.836 (0.823 to 0.855) | 0.829 (0.827 to 0.833) | 0.837 (0.837 to 0.865) | 0.828 (0.828 to 0.861) | 0.844 |
| 8x gate_up, GPU warm-up before F11 (ms) | 42.3 (42.3 to 42.4) | 42.3 (42.3 to 42.3) | 51.6 (48.7 to 51.8) | 255.6 (253.8 to 281.1) | 42.4 (42.3 to 42.4) | n/a |
| 8x gate_up, ~10% exceptions, BF16 (us) | 117.7 (117.1 to 119.0) | 118.5 (116.8 to 121.3) | 117.8 (117.5 to 118.2) | 119.0 (118.8 to 122.8) | 117.9 (117.6 to 122.0) | 119.9 |
| 8x gate_up, ~10% exceptions, F11 (us) | 190.7 (189.1 to 191.3) | 190.7 (190.2 to 192.8) | 190.7 (190.4 to 190.9) | 190.5 (190.3 to 191.2) | 190.5 (190.1 to 190.6) | 190.3 |
| 8x gate_up, ~10% exceptions, BF16 time / F11 time | 0.615 (0.614 to 0.629) | 0.623 (0.606 to 0.636) | 0.618 (0.616 to 0.621) | 0.625 (0.623 to 0.643) | 0.619 (0.619 to 0.640) | 0.630 |
| 8x gate_up, ~10% exceptions, GPU warm-up before F11 (ms) | 66.1 (66.0 to 66.3) | 66.4 (66.4 to 66.5) | 63.8 (62.7 to 66.5) | 295.0 (294.0 to 297.9) | 66.4 (58.1 to 68.3) | n/a |
| 8x down, BF16 (us) | 58.4 (58.2 to 60.0) | 58.5 (58.4 to 58.9) | 58.6 (58.5 to 59.2) | 58.5 (58.5 to 59.1) | 58.5 (58.4 to 58.5) | 58.6 |
| 8x down, F11 (us) | 77.0 (76.9 to 77.4) | 77.0 (76.9 to 77.2) | 77.1 (76.8 to 77.1) | 77.0 (76.9 to 77.0) | 77.0 (77.0 to 77.1) | 77.2 |
| 8x down, BF16 time / F11 time | 0.758 (0.757 to 0.775) | 0.759 (0.757 to 0.766) | 0.763 (0.758 to 0.768) | 0.761 (0.759 to 0.768) | 0.759 (0.758 to 0.759) | 0.759 |
| 8x down, GPU warm-up before F11 (ms) | 39.3 (39.3 to 40.3) | 39.4 (39.4 to 41.1) | 48.8 (48.6 to 50.6) | 275.2 (275.1 to 279.1) | 39.4 (39.4 to 40.0) | n/a |
| dense, BF16 (us) | 89.2 (88.8 to 91.5) | 89.9 (89.5 to 90.0) | 89.7 (89.6 to 93.2) | 90.8 (90.4 to 92.0) | 89.7 (89.5 to 131.6) | 89.5 |
| dense, F11 (us) | 109.6 (109.6 to 110.2) | 109.9 (109.7 to 110.3) | 110.2 (110.0 to 110.4) | 109.7 (109.5 to 110.1) | 110.2 (109.7 to 110.3) | 109.5 |
| dense, BF16 time / F11 time | 0.814 (0.810 to 0.831) | 0.815 (0.815 to 0.820) | 0.813 (0.813 to 0.847) | 0.827 (0.821 to 0.840) | 0.818 (0.812 to 1.193) | 0.817 |
| dense, GPU warm-up before F11 (ms) | 43.5 (43.5 to 45.6) | 43.6 (43.5 to 43.7) | 53.0 (50.0 to 53.5) | 261.3 (261.1 to 268.6) | 43.7 (43.6 to 49.9) | n/a |
| Write, F_NOCACHE (GB/s) | 17.61 (14.14 to 18.58) | n/a | n/a | n/a | n/a | 11.65 |
| pread, random 2 MiB at QD16 (GB/s) | 14.04 (14.02 to 14.08) | n/a | n/a | n/a | n/a | 13.87 |
| pread, random 4.17 MiB at QD16 (GB/s) | 14.01 (13.99 to 14.12) | n/a | n/a | n/a | n/a | 13.94 |
| pread, shuffled pass (GB/s) | 14.09 (14.06 to 14.19) | n/a | n/a | n/a | n/a | n/a |
| pread, the same blocks again (GB/s) | 14.08 (14.07 to 14.19) | n/a | n/a | n/a | n/a | n/a |
| pread, 4 KiB p50 (ms) | 0.0566 (0.0558 to 0.0567) | n/a | n/a | n/a | n/a | 0.0560 |
| MTLIO, 4.17 MiB at QD16, private (GB/s) | 13.38 (11.60 to 14.01) | n/a | n/a | n/a | n/a | 12.29 |
| MTLIO, first pass (GB/s) | 13.29 (13.26 to 13.39) | n/a | n/a | n/a | n/a | 12.90 |
| MTLIO, second pass (GB/s) | 61.04 (59.17 to 68.85) | n/a | n/a | n/a | n/a | 65.49 |
| GPU kept beside pread, F11 (%) | 99.4 (99.1 to 99.4) | n/a | n/a | n/a | n/a | 101.8 |
| GPU kept beside MTLIO, F11 (%) | 93.3 (91.7 to 93.4) | n/a | n/a | n/a | n/a | 95.5 |
| GPU kept beside CPU copy, F11 (%) | 68.5 (64.9 to 69.0) | n/a | n/a | n/a | n/a | 70.6 |
| GPU kept beside pread, BF16 (%) | 93.0 (92.7 to 93.3) | n/a | n/a | n/a | n/a | 101.7 |
| Wake of a waiting thread, p50 (us) | 1.96 (1.83 to 2.15) | n/a | n/a | n/a | n/a | 1.88 |
| Commit and wait of an empty dispatch, p50 (us) | 161.9 (130.5 to 162.3) | n/a | n/a | n/a | n/a | 157.6 |
| Usable F11 expert slots | 6,857 (6,857 to 6,857) | n/a | n/a | n/a | n/a | n/a |

**Warm-up before the timed runs, `probe`**

| Cell | Warm-up (ms) | Exceptions (%) | Direct groups (%) | BF16 (us) | F11 (us) | BF16 / F11 |
|---|---:|---:|---:|---:|---:|---:|
| `warmup/lm_head/0ms` | 0.0 (0.0 to 0.0) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,399.8 (3,398.2 to 3,429.2) | 3,654.9 (3,650.3 to 3,658.5) | 0.931 (0.929 to 0.938) |
| `warmup/lm_head/10ms` | 17.4 (17.2 to 17.5) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,418.3 (3,402.8 to 3,432.0) | 3,654.4 (3,651.1 to 3,654.7) | 0.935 (0.932 to 0.939) |
| `warmup/lm_head/50ms` | 61.1 (60.6 to 62.2) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,403.8 (3,397.3 to 3,421.9) | 3,652.4 (3,652.1 to 3,654.9) | 0.932 (0.930 to 0.936) |
| `warmup/lm_head/250ms` | 260.9 (258.1 to 265.0) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,406.3 (3,400.1 to 3,411.8) | 3,651.9 (3,651.5 to 3,655.9) | 0.932 (0.931 to 0.934) |
| `warmup/gate_up/0ms` | 0.0 (0.0 to 0.0) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.7 (117.7 to 118.0) | 142.0 (141.7 to 142.1) | 0.829 (0.828 to 0.833) |
| `warmup/gate_up/10ms` | 13.3 (13.2 to 14.5) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.6 (117.0 to 118.7) | 141.9 (141.9 to 142.0) | 0.829 (0.825 to 0.836) |
| `warmup/gate_up/50ms` | 51.0 (50.6 to 51.7) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.9 (117.3 to 118.8) | 142.1 (141.6 to 142.2) | 0.830 (0.829 to 0.835) |
| `warmup/gate_up/250ms` | 251.4 (250.7 to 253.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.4 (117.3 to 117.8) | 141.9 (141.6 to 142.1) | 0.830 (0.826 to 0.830) |
| `warmup/dense/0ms` | 0.0 (0.0 to 0.0) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 89.9 (89.4 to 92.2) | 110.2 (110.1 to 110.3) | 0.815 (0.811 to 0.838) |
| `warmup/dense/10ms` | 13.4 (13.4 to 14.4) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 89.6 (89.4 to 89.9) | 110.2 (109.7 to 110.3) | 0.813 (0.812 to 0.819) |
| `warmup/dense/50ms` | 52.2 (52.0 to 52.3) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 89.6 (89.5 to 90.5) | 110.1 (110.0 to 110.2) | 0.813 (0.813 to 0.822) |
| `warmup/dense/250ms` | 251.6 (251.3 to 253.2) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 90.1 (89.6 to 91.0) | 110.2 (110.0 to 110.2) | 0.820 (0.814 to 0.825) |

**Threads in a threadgroup, `probe`**

| Cell | Warm-up (ms) | Exceptions (%) | Direct groups (%) | BF16 (us) | F11 (us) | BF16 / F11 |
|---|---:|---:|---:|---:|---:|---:|
| `threadgroup/lm_head/32` | 262.1 (261.5 to 263.3) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,443.2 (3,434.8 to 3,455.9) | 3,642.0 (3,641.8 to 3,649.0) | 0.945 (0.943 to 0.947) |
| `threadgroup/lm_head/64` | 261.2 (257.5 to 261.6) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,414.3 (3,410.6 to 3,415.2) | 3,630.7 (3,629.8 to 3,631.4) | 0.940 (0.940 to 0.940) |
| `threadgroup/lm_head/128` | 259.9 (251.3 to 264.2) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,406.6 (3,402.2 to 3,414.6) | 3,701.2 (3,697.2 to 3,703.5) | 0.920 (0.920 to 0.922) |
| `threadgroup/lm_head/256` | 252.9 (251.2 to 253.2) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,406.0 (3,402.5 to 3,413.0) | 3,880.7 (3,879.4 to 3,886.1) | 0.878 (0.877 to 0.878) |
| `threadgroup/gate_up/32` | 251.4 (250.8 to 252.4) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 119.1 (118.8 to 121.2) | 141.7 (141.3 to 141.8) | 0.841 (0.840 to 0.855) |
| `threadgroup/gate_up/64` | 251.5 (251.3 to 252.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.7 (117.5 to 119.5) | 141.2 (141.0 to 141.3) | 0.834 (0.834 to 0.846) |
| `threadgroup/gate_up/128` | 251.4 (251.0 to 252.6) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.9 (117.2 to 119.1) | 143.2 (143.0 to 143.5) | 0.821 (0.820 to 0.832) |
| `threadgroup/gate_up/256` | 251.3 (250.9 to 252.3) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.8 (117.6 to 118.2) | 149.4 (149.1 to 149.5) | 0.789 (0.788 to 0.791) |
| `threadgroup/dense/32` | 251.0 (250.8 to 252.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 92.0 (91.9 to 92.3) | 108.5 (108.3 to 108.5) | 0.849 (0.848 to 0.851) |
| `threadgroup/dense/64` | 252.5 (251.8 to 253.0) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 90.2 (90.1 to 91.7) | 108.5 (108.4 to 108.6) | 0.831 (0.831 to 0.844) |
| `threadgroup/dense/128` | 251.7 (250.5 to 252.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 89.8 (89.5 to 90.0) | 111.3 (111.1 to 111.3) | 0.806 (0.804 to 0.809) |
| `threadgroup/dense/256` | 252.0 (251.5 to 252.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 86.9 (86.8 to 87.4) | 108.6 (108.5 to 108.7) | 0.800 (0.799 to 0.805) |

**Share of exception codes, `probe`**

| Cell | Warm-up (ms) | Exceptions (%) | Direct groups (%) | BF16 (us) | F11 (us) | BF16 / F11 |
|---|---:|---:|---:|---:|---:|---:|
| `density/lm_head/1.5pct` | 259.3 (258.5 to 262.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 3,403.9 (3,403.8 to 3,417.9) | 3,650.0 (3,649.3 to 3,653.5) | 0.933 (0.933 to 0.936) |
| `density/lm_head/10pct` | 253.5 (252.2 to 258.4) | 10.00 (10.00 to 10.00) | 0.0 (0.0 to 0.0) | 3,414.0 (3,402.8 to 3,420.1) | 4,967.3 (4,963.3 to 4,971.8) | 0.687 (0.686 to 0.688) |
| `density/gate_up/1.5pct` | 252.8 (252.2 to 253.4) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 117.8 (117.5 to 118.8) | 141.9 (141.7 to 142.1) | 0.830 (0.829 to 0.837) |
| `density/gate_up/0pct` | 251.9 (251.8 to 252.1) | 0.00 (0.00 to 0.00) | 0.0 (0.0 to 0.0) | 118.1 (117.8 to 118.3) | 113.1 (113.1 to 113.4) | 1.042 (1.041 to 1.046) |
| `density/gate_up/0.5pct` | 251.6 (250.9 to 252.8) | 0.50 (0.50 to 0.50) | 0.0 (0.0 to 0.0) | 117.9 (117.8 to 118.1) | 124.5 (124.2 to 124.6) | 0.947 (0.945 to 0.951) |
| `density/gate_up/5pct` | 250.6 (250.2 to 251.5) | 5.00 (5.00 to 5.00) | 0.0 (0.0 to 0.0) | 117.9 (117.7 to 117.9) | 174.6 (174.6 to 174.7) | 0.675 (0.674 to 0.675) |
| `density/gate_up/10pct` | 251.9 (251.7 to 253.3) | 9.99 (9.99 to 9.99) | 0.0 (0.0 to 0.0) | 118.4 (117.8 to 120.1) | 190.7 (190.3 to 190.9) | 0.621 (0.619 to 0.629) |
| `density/gate_up/16pct` | 253.7 (252.7 to 254.4) | 16.00 (16.00 to 16.00) | 100.0 (100.0 to 100.0) | 117.9 (117.8 to 119.8) | 186.8 (186.8 to 187.0) | 0.631 (0.631 to 0.641) |
| `density/dense/1.5pct` | 251.5 (250.2 to 253.1) | 1.50 (1.50 to 1.50) | 0.0 (0.0 to 0.0) | 89.7 (89.5 to 93.1) | 110.2 (110.1 to 110.5) | 0.815 (0.813 to 0.843) |
| `density/dense/10pct` | 252.0 (251.9 to 253.8) | 10.00 (10.00 to 10.00) | 0.0 (0.0 to 0.0) | 89.7 (89.5 to 90.8) | 147.9 (147.6 to 148.3) | 0.608 (0.605 to 0.612) |

## Dispatcher kernels

A separate measurement: `make -C stbl/metal/compute bench` on real expert weights. It does not qualify a kernel; that is the selection's job.

3 runs, 3 passed, complete. GPU p50 per command buffer of eight projections, in microseconds.

| Kernel | GPU p50 (us) | BF16 time / kernel time |
|---|---:|---:|
| gate_up, bf16 (`bf16`) | 122.7 (122.3 to 123.0) | 1 |
| gate_up, scalar (`scalar_s256`) | 167.8 (167.7 to 167.9) | 0.731 (0.730 to 0.733) |
| gate_up, selected (`dec4w_s0`) | 100.8 (100.6 to 100.9) | 1.217 (1.216 to 1.219) |
| down, bf16 (`bf16`) | 68.7 (67.7 to 69.3) | 1 |
| down, scalar (`scalar_s256`) | 87.5 (87.4 to 87.6) | 0.787 (0.773 to 0.791) |
| down, selected (`dec4b_s0`) | 60.1 (60.1 to 60.1) | 1.144 (1.126 to 1.153) |
