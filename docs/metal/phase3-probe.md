# Phase 3.1 Probe — Qwen4-35B-A3B on Apple M5 Pro

Measured on Apple M5 Pro (`15` CPU cores: `5 Super + 10 Performance`, `48 GiB` unified memory, `16,384 B` VM pages, `maxBufferLength = 30,150,672,384 B`) at revision `d464d71` under `caffeinate -i` on `ac_power` (`high_power` mode, `nominal` thermal state at start and finish across all five probe processes). All compute dispatches used the Phase 2.7 selected **GD** pair (`dec4w_s0` + `dec4b_s0`) bound via `F11Policy::selected(device)` against `stbl/metal/compute/kernels.metal` (`sha256 = eef3a22e7a4c9853c7e58dd68903f1ba3729a41a4c49de5c99744e0eb0503d90`, MSL 3.2, `MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`). Full data and provenance live in [phase3-m5pro-probe.json](phase3-m5pro-probe.json).

## 1. Bind Cost per Real Slot (M1)

128 distinct main slots (`4,374,528 B`, `3,145,728` codes each) spread across all 40 layers. Solo GPU baseline (8-way `dec4w_s0` `gate_up` over a rotating 192-slot pool): `62,870.9 slots/s` (`182.32 GB/s` F11 DRAM, `263.70 GB/s` BF16-eq).

| Threads | `bind_f11_k_block` Solo (ms/slot \| slots/s \| GB/s) | `bind_f11_k_block` Gate C (slots/s \| GB/s \| GPU ret) | `crc32c` Solo (ms/slot \| slots/s \| GB/s) | `crc32c` Gate C (slots/s \| GB/s \| GPU ret) |
|---:|---|---|---:|---|
| 1 | `4.4086` \| `226.8` \| `0.99` | `228.2` \| `1.00` \| `95.1%` | `0.3918` \| `2,552.3` \| `11.16` | `2,567.2` \| `11.23` \| `100.0%` |
| 2 | `2.2100` \| `452.5` \| `1.98` | `458.3` \| `2.00` \| `90.2%` | `0.1943` \| `5,146.1` \| `22.51` | `5,187.0` \| `22.69` \| `99.3%` |
| 4 | `1.1453` \| `873.1` \| `3.82` | `831.5` \| `3.64` \| `88.5%` | `0.0985` \| `10,146.9` \| `44.39` | `10,233.1` \| `44.77` \| `95.2%` |
| 8 | `0.7167` \| `1,395.2` \| `6.10` | `1,355.7` \| `5.93` \| `96.2%` | `0.0507` \| `19,731.8` \| `86.32` | `18,456.1` \| `80.74` \| `85.0%` |

## 2. One Batch per Layer & Order Check (M2, M4)

40 main layers preloaded (8 fixed routed slots/layer + staged residents). Correctness check passed across all 40 layers (`0` bit mismatches, `0` nonfinite words, `sha256 = 80eb8c1d3cff8cb1...`). Each cell warmed `>= 50 ms`, then ran `320` tokens in opposite orders. P2.7 two-batch reference: `628.9 / 650.8 µs` wall and `291.4 / 290.6 µs` GPU per sublayer (`25,156 / 26,032 µs` wall and `11,656 / 11,624 µs` GPU per 40-layer token).

| Probe | Variant (Batches/tok) | Forward Wall p50/p95 (µs/tok) | Reverse Wall p50/p95 (µs/tok) | Forward GPU p50/p95 (µs/tok) | Reverse GPU p50/p95 (µs/tok) | Per-Layer Wall p50 F/R (µs) |
|---|---|---:|---:|---:|---:|---:|
| M2 | `two_batch` (80) | `24,856.8 / 26,365.2` | `24,894.2 / 27,808.8` | `11,589.4 / 13,302.8` | `12,064.4 / 15,116.6` | `621.4 / 622.4` |
| M2 | `one_batch_per_layer` (41) | `18,609.4 / 20,607.9` | `19,513.0 / 21,597.8` | `11,514.3 / 13,955.4` | `12,693.6 / 14,155.8` | `465.2 / 487.8` |
| M4 | `independent` (41) | `18,696.7 / 20,429.8` | `18,893.4 / 19,923.8` | `11,519.1 / 14,080.1` | `11,886.6 / 13,015.1` | `467.4 / 472.3` |
| M4 | `chained` (41) | `18,696.7 / 20,224.7` | `18,709.3 / 20,050.4` | `11,495.6 / 13,952.4` | `11,769.7 / 13,108.9` | `467.4 / 467.7` |

M4 GPU `chained / independent` ratios: Forward `0.9980` (`p50`) / `0.9909` (`p95`); Reverse `0.9902` (`p50`) / `1.0072` (`p95`).

## 3. Host Round Trip for One Router GEMV (M3)

Raw Metal (`kernels.metal` `gemv_bf16_k_view` `256 x 2,048` BF16; queued condition submits a 4-dispatch shared-expert chain in a following command buffer), `1,024` runs/cell after `>= 50 ms` warm-up. `cpu_spin_poll` prefilled logits with `0x7f81` and had **`0` mismatches across all `4,096` runs**.

| Mechanism | Idle p50 / p95 / p99 Fwd (µs) | Idle p50 / p95 / p99 Rev (µs) | Queued p50 / p95 / p99 Fwd (µs) | Queued p50 / p95 / p99 Rev (µs) |
|---|---:|---:|---:|---:|
| `wait_until_completed` | `121.48 / 159.40 / 175.40` | `124.87 / 170.86 / 209.40` | `121.62 / 177.50 / 270.39` | `124.40 / 164.91 / 188.75` |
| `completion_handler_semaphore` | `120.38 / 159.88 / 174.64` | `120.73 / 161.10 / 193.66` | `120.52 / 164.12 / 219.31` | `124.42 / 169.14 / 185.15` |
| `shared_event_listener` | `123.25 / 151.57 / 166.71` | `123.92 / 156.09 / 187.56` | `118.12 / 163.90 / 223.50` | `119.29 / 162.94 / 190.49` |
| `shared_event_sync` | `115.56 / 147.41 / 162.76` | `125.81 / 192.55 / 235.95` | `108.21 / 159.25 / 200.42` | `111.08 / 154.26 / 180.67` |
| `cpu_spin_poll` (`0` mismatches) | `94.85 / 157.86 / 238.65` | `98.25 / 152.33 / 227.70` | `85.15 / 133.74 / 194.94` | `86.29 / 132.17 / 195.37` |

## 4. Real-Slot `pread` Sweep (M5) & 10-Minute Residency (M6)

- **Slot contiguity**: Verified across all `10,240` main slots (`40` layers × `256` experts): every slot is **one contiguous `4,374,528 B` read** (`gate/up` at `+0`, `down` at `+2,899,968`). M5 ran first on cold `Lxx.f11` files (`F_NOCACHE=1, F_RDAHEAD=0`); UBC external delta was `-2,162,688 B` (`-2.06 MiB`).

| QD | First-Touch (GB/s \| slots/s) | First-Touch Latency p50 / p95 / p99 (ms) | Already-Touched (GB/s \| slots/s) | Already-Touched Latency p50 / p95 / p99 (ms) |
|---:|---|---:|---|---:|
| 1 | `8.087` \| `1,848.7` | `0.542 / 0.573 / 0.601` | `9.555` \| `2,184.2` | `0.457 / 0.491 / 0.527` |
| 4 | `14.583` \| `3,333.7` | `1.245 / 1.320 / 1.628` | `14.791` \| `3,381.2` | `1.234 / 1.311 / 1.377` |
| 8 | `13.683` \| `3,127.8` | `2.490 / 3.223 / 4.553` | `14.074` \| `3,217.2` | `2.494 / 2.789 / 4.597` |
| 12 | `14.251` \| `3,257.8` | `3.732 / 4.800 / 5.717` | `14.585` \| `3,334.0` | `3.720 / 3.865 / 4.099` |
| 16 | `13.893` \| `3,176.0` | `4.973 / 7.076 / 7.846` | `14.546` \| `3,325.2` | `4.953 / 5.102 / 6.990` |

- **M6 Residency (`600.01 s`, `6,857` slots = `29,996,138,496 B`)**: Allocated cleanly; initial fill + bind took `6.40 s` (`4.69 GB/s`). Over 10 minutes with `8` reader threads (`pread` + `bind_f11_k_block`) concurrent with 64-dispatch `gate_up` GEMV batches: **`993,561` slot reads** (`7.244 GB/s` SSD, `pread` p50 `603.25 µs`), **`470,256` GEMV batches** (`145.462 GB/s` F11 DRAM / `210.386 GB/s` BF16-eq, wall p50 `1,136.75 µs`, GPU p50 `1,013.25 µs`). `vm_stat` deltas: `compressions +224,817`, `decompressions +1,695,496`, `pageouts +3`, `swapins +3,384`, `swapouts +32,940` — all swap/compression settled in the first `30 s`, followed by `570 s` of `0` compressions, `0` pageouts, `0` swaps, `pressure = 1` (nominal), and `141–156.5 GB/s` steady F11 GPU bandwidth. Outliers (`> 5×` median): `181` reads, `39` batch wall, `2` batch GPU.

## 5. Decisions

- **(a) Load validation — `crc_check_needed`**: `bind_f11_k_block` peaks at `1,355.7 slots/s` (`5.93 GB/s`, 8T Gate C), below the `3,177 slots/s` (`13.9 GB/s`) drive rate. `crc32c` on 2T–4T delivers `5,187.0–10,233.1 slots/s` (`22.69–44.77 GB/s`) at `99.3%–95.2%` GPU retention, keeping pace with the drive while preserving `>= 95%` GPU retention.
- **(b) Read queue depth — `QD = 12`**: Peak `8..16` already-touched throughput (`14.585 GB/s`) and first-touch throughput (`14.251 GB/s`), with tighter `p99` latency (`4.099 ms`) than `QD=8` (`4.597 ms`) or `QD=16` (`6.990 ms`).
- **(c) Host round trip — `cpu_spin_poll` (`dispatcher_change_justified = true`, with caveat)**: Non-polling mechanisms (`completion_handler_semaphore`, `shared_event_listener`, `shared_event_sync`) do not clearly beat `waitUntilCompleted` (`115.6–125.8 µs` idle, `108.2–124.4 µs` queued vs `121.5–124.9 µs`). `cpu_spin_poll` achieved `0 / 4,096` mismatches and beat `waitUntilCompleted` by `1.27–1.28×` idle (`94.85 / 98.25 µs`) and `1.43–1.44×` queued (`85.15 / 86.29 µs`, saving `~36.5–38.1 µs`/layer), at the cost of spinning one CPU core and requiring deferred command-buffer completion/error checks.
- **(d) MoE time per token — `18,609.4 / 19,513.0 µs` wall (`11,514.3 / 12,693.6 µs` GPU)**: One-batch-per-layer (41 waits) saves **`6,247.5 / 5,381.2 µs` per token** (`21.6–25.1%`) vs two-batch (`24,856.8 / 24,894.2 µs` wall; `11,589.4 / 12,064.4 µs` GPU).

## 6. Not Measured and Why

- M1/M6 did not benchmark a `crc32c`-only `Dispatcher` bind fast-path because editing `dispatcher.{h,mm}` was forbidden; M6 still ran `bind_f11_k_block` per slot load (limiting M6 SSD loop rate to `7.24 GB/s`), and M6 GEMVs exercised `gate_up` only (`down` blocks were read into the buffer but not dispatched).
- M2/M4 used synthetic host-prepared BF16 layer inputs and fixed routes/weights rather than full-model attention/KV cache state.
- `make -C stbl/metal/cache test-host test-sanitize` failed to compile `tests/metal/cache/test_trace.cpp:201:25` on clang (`uint64_t` vs `size_t` initializer-list deduction); left unfixed per rules.

## 7. How Phase 3 Uses These Results

Added on review, after the run. The numbers are the ones above; the choices are Phase 3's.

- **Load validation.** The full scan cannot keep pace with the drive: `1,356` against `3,177 slots/s`. At a 70% hit rate a token misses about 96 slots, which is about 70 ms of scanning on 8 threads next to about 30 ms of reads. Phase 3 therefore follows the CUDA engine: the store's sample verification when the stream opens, then for every load the CRC32C on the reader threads and a bind by the row records alone (`F11KBlockCheck::kRecords`), with no certificate file. The full scan stays selectable for a run ([expert-cache.md](expert-cache.md#what-is-checked-and-when)).
- **Queue depth.** The decision above was limited to 8..16 by the probe's brief. The table shows that throughput is already at its plateau at QD 4 (`14.6–14.8 GB/s`), while the p50 latency of one read grows with the depth (`1.23 ms` at 4, `3.72 ms` at 12). The cache's reader threads also spend `0.39 ms` per slot on the CRC32C, so their count is not the I/O depth alone. The streaming replay will sweep 4, 8 and 12 reader threads and choose by token time; the cache's default stays 8.
- **Round trip.** The spin poll saves `25–38 µs` per wait, `1.0–1.6 ms` of the `18.6–19.5 ms` per token (5–8%). It keeps one core spinning and relies on GPU writes being visible to the host before the command buffer completes, which held in all `4,096` runs here but is not something Metal promises. Phase 3 keeps `waitUntilCompleted` for its baseline and treats the poll as an optional step afterwards.
- **MoE time per token at 100% hits.** One batch per layer measures `18.6–19.5 ms` wall, of which `6.8–7.1 ms` is outside the GPU (`166–173 µs` per batch). The projection was `17.8–18.5 ms`.
- **Layer inputs.** Chained and independent inputs cost the same GPU time (ratio `0.990–0.998`), so the replay's host-prepared inputs are a fair stand-in.
- **Residency.** The full `29,996,138,496 B` buffer stayed resident for the last 570 s of the run with no compression and no swap.
- **Spread.** The reverse-order process shows up to 10% more GPU time per token than the forward one (`12,693.6` against `11,514.3 µs` for one batch per layer), a larger gap than Phase 2.7 saw, with other processes active on the machine. Replay timings need the two-run agreement gate before they are quoted.
