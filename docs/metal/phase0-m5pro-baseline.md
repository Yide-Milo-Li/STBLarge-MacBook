# Phase 0 Hardware Characterization Baseline: Apple M5 Pro for Qwen4-35B-A3B (BF16 / Lossless F11)

This document records the double-checked and verified Phase 0 hardware characterization baseline measured on the local Apple Silicon machine, along with quantitative verdicts for **Decision Gates A–E**. All raw values come directly from [phase0-m5pro-results.json](phase0-m5pro-results.json), except those labelled Pass 2, whose result file is not archived.

---

## 1. Test System & Metal Capabilities

| Component | Observed Measurement |
|---|---|
| **SoC / CPU** | Apple M5 Pro, 15 logical cores (`5 Super` + `10 Performance`) |
| **GPU** | Apple M5 Pro, unified memory (`hasUnifiedMemory = true`) |
| **Physical RAM / Page Size** | `48.00 GiB` (`51,539,607,552 B`), `16,384 B` VM page |
| **Metal Working Set / Limits** | `recommendedMaxWorkingSetSize = 37.44 GiB` (`40,200,896,512 B`), `maxBufferLength = 28.08 GiB` (`30,150,672,384 B`), `maxThreadgroupMemoryLength = 32,768 B` |
| **Metal Families & Runtime** | `Apple9 = true`, `Apple10 = true`, `Metal3 = true`, `Metal4 = true`, runtime MSL 3.2 & MSL 4.0 OK, `MTLIOCommandQueue = true` |
| **Storage** | APFS (`4,096 B` block size), `687.62 GiB` free |

> **Toolchain Note:** Offline `xcrun metal` / `metallib` is absent without Xcode's `MetalToolchain` component; runtime compilation via `[MTLDevice newLibraryWithSource:options:error:]` (`MTLLanguageVersion3_2`) compiled all 6 Phase 0 kernels cleanly with zero errors.

---

## 2. Unified Memory Bandwidth (`512 MiB` Working Set, Cold DRAM)

| Workload | `StorageModeShared` | `StorageModePrivate` | Notes |
|---|---:|---:|---|
| **GPU Read (`mem_read_bw`)** | `295.29 GB/s` (p50) / `282.33 GB/s` (batched) | `296.26 GB/s` (p50) / `285.68 GB/s` (batched) | `Shared` and `Private` achieve parity at ~`296 GB/s` |
| **GPU Copy (`mem_copy_bw`)** | `271.25 GB/s` (p50) / `263.25 GB/s` (batched) | `269.59 GB/s` (p50) / `270.35 GB/s` (batched) | `2 × 256 MiB` read+write |

Persistent threadpool CPU scaling (`16 KiB` VM-page-aligned buffers, `p50` of 5 passes after warmup):

| CPU Threads | CPU Read (`GB/s`) | CPU `memcpy` (`GB/s`) |
|---:|---:|---:|
| 1T | 73.90 | 114.73 |
| 2T | 130.43 | 152.98 |
| 4T | 170.04 | 200.25 |
| 8T | 221.40 | 231.71 |
| 12T | 233.90 | 241.56 |
| 15T | 226.72 | 255.94 |

---

## 3. Lossless F11 Correctness & Qwen4-35B-A3B GEMV Performance

### 3.1 Bitwise Lossless Verification (`Suite 3A`)

| Verification Test | Exc % (`Fallback` SIMD-Groups) | GPU `f11_decode_k` Bit Mismatches | `gemv_f11_k` vs `gemv_bf16_k` Max ULP | Max Rel Err vs FP64 Ref |
|---|---:|---:|---:|---:|
| All `65,536` BF16 bit patterns (`[256, 512]`) | — | `0 / 131,072` | — | — |
| `gate_up [1024, 2048]` (`~1.5%` exc) | `1.51%` (`0 / 256`) | `0 / 2,097,152` | `0` (`abs = 0`) | `6.21e-05` |
| `gate_up [1024, 2048]` (`~16%` exc, global fallback) | `15.94%` (`256 / 256`) | `0 / 2,097,152` | `0` (`abs = 0`) | `3.76e-04` |
| `down [2048, 512]` (`~1.5%` exc) | `1.51%` (`0 / 512`) | `0 / 1,048,576` | `0` (`abs = 0`) | `4.58e-05` |

### 3.2 Cold-DRAM Pipelined Steady-State GEMV (`Suite 3B`)

| Shape | BF16 Latency (`us`) | BF16 BW (`GB/s`) | F11 Exc % | F11 Latency (`us`) | F11 DRAM (`GB/s`) | F11 BF16-Eq (`GB/s`) | Speedup vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lm_head [248320, 2048]` (`2 × 970.0 MiB`) | 3438.85 | 295.77 | 1.50% | 3649.11 | 194.81 | 278.73 | 0.942× |
| `8 × gate_up [1024, 2048]` (`192`-expert pool) | 119.92 | 279.81 | 1.50% | 142.08 | 165.05 | 236.16 | 0.844× |
| `8 × gate_up` high-exc (`9.99%` exceptions) | 119.92 | 279.81 | 9.99% | 190.26 | 130.75 | 176.36 | 0.630× |
| `8 × down [2048, 512]` (`384`-expert pool) | 58.58 | 286.40 | 1.48% | 77.23 | 154.36 | 217.24 | 0.759× |
| `dense [6144, 2048]` (`32`-matrix pool) | 89.46 | 281.31 | 1.50% | 109.51 | 160.60 | 229.79 | 0.817× |

- **F11 expert footprint**: Exact `Lxx.f11` cache/SSD slot size is **`4,374,528 B` (`4.17 MiB`)** (`30.5%` smaller than `6.00 MiB` raw BF16). With `~1.50%` synthetic exceptions in `exc.bin` (resident in memory), total payload is `4,421,449 B` (`4.22 MiB`, `-29.7%`). Real checkpoints average `~2.6%` exceptions (`~0.88 GB` across all experts).
- **Why F11 is currently `0.76×–0.94×` BF16**: BF16 GEMV already saturates `95%–100%` of the M5 Pro DRAM ceiling (`280–296 GB/s`). Our Phase 0 scalar-branch `gemv_f11_k` (`if (code == 7u)` per element) becomes ALU-bound around `154–195 GB/s` DRAM (`217–279 GB/s` BF16-equivalent).

---

## 4. Cold NVMe SSD Streaming (`Suite 4`)

### 4.1 `pread(F_NOCACHE=1, F_RDAHEAD=0)` (`8 GiB` PRNG File, `16 KiB`-Aligned Buffers)

- **Sequential 4 MiB read**: `1T = 11.97 GB/s`, `4T = 13.89 GB/s`, `8T = 13.75 GB/s`, `16T = 14.00 GB/s`.
- **`calib.cu` `D` protocol** (`2 MiB`, `QD=16`, top-2 of 5 passes): **`13.87 GB/s`** (`passes: 13.86, 13.87, 13.88, 13.87, 13.82 GB/s`).
- **Expert Block Size Sweep @ `QD=16` (`p50` of 3 passes)**:
  - `1.41 MiB` (`F11 down`): **`13.89 GB/s`**
  - `2.00 MiB` (`calib std`): **`13.84 GB/s`**
  - `2.77 MiB` (`F11 gate_up`): **`13.84 GB/s`**
  - `4.17 MiB` (`F11 expert`): **`13.83 GB/s`**
  - `6.00 MiB` (`BF16 expert`): **`13.86 GB/s`**
- **Small Random Reads & N-gram PLE**:
  - `4 KiB` 1T (`256×`): `p50 = 0.0560 ms` (`t0_ms`), `p95 = 0.0624 ms`, `p99 = 0.0652 ms` (`17,601 IOPS`).
  - `16 KiB` 1T (`256×`): `p50 = 0.0638 ms` (`p95 = 0.0707 ms`, `15,491 IOPS`).
  - **N-gram `16 × 4 KiB` concurrent batch** (`100×`): `p50 = 0.1670 ms`, `p95 = 0.2010 ms`, `p99 = 0.2305 ms`.

### 4.2 `pread(F_NOCACHE)` vs `MTLIOCommandQueue` QD Sweep (Strictly Disjoint Cold Slices)

| QD | `pread` `2.00 MiB` (`GB/s`) | `pread` `4.17 MiB` (`GB/s`) | `MTLIO` `2.00 MiB` MultiCB (`GB/s`) | `MTLIO` `4.17 MiB` MultiCB (`GB/s`) | `MTLIO` `4.17 MiB` BatchedCB (`GB/s`) |
|---:|---:|---:|---:|---:|---:|
| 1 | 7.32 | 9.84 | 6.07 | 8.86 | 8.40 |
| 2 | 13.55 | 13.87 | — | — | — |
| 4 | **13.92** | 13.91 | 13.74 | 13.11 | 11.86 |
| 8 | 13.88 | 13.91 | **14.06** | **14.04** | 12.81 |
| 16 | 13.87 | **13.94** | 14.04 | 13.95 | 13.26 |
| 32 | 13.89 | 13.82 | 12.71 | 10.40 | 11.14 |

- **`MTLIO` `StorageModePrivate` (`4.17 MiB`, `QD=16`)**: `12.29 GB/s` (observed `6.93–12.29 GB/s` across runs).
- **`MTLIO` N-gram `16 × 4 KiB` (`100×` cold)**: `p50 = 0.2375 ms`, `p95 = 0.3263 ms`, `p99 = 1.4894 ms`.
- **Empirical UBC Cache Pollution Discovery**:
  - Re-reading the same `1 GiB` slice via `MTLIOCommandQueue`: `Pass 1 = 12.90 GB/s` $\to$ `Pass 2 = 65.49 GB/s`, with **`vm.external_page_count` rising by `+1,024.0 MiB`** (`100%` of the read size!) and `phys_footprint` changing by only `+6.1 MiB`.
  - Thus `MTLIOCommandQueue` **populates the macOS Unified Buffer Cache (UBC)** 1:1 with streamed SSD bytes. Streaming a `47+ GB` model through `MTLIO` continuously fills UBC and increases swap/eviction pressure on active Unified Memory allocations, whereas `pread(F_NOCACHE=1, F_RDAHEAD=0)` added only `+11.6 MiB` (`~1.2–11.6 MiB` background OS delta over 3.0s / `~41 GiB` read).

---

## 5. Unified Memory & Cold SSD Contention (`Suite 5`, Double-Buffered GPU Worker)

| Scenario | GPU (`GB/s` BF16-eq) | GPU Retention | Competing Arm (`GB/s`) | Competing Retention | Window |
|---|---:|---:|---:|---:|---:|
| **Solo GPU BF16** (`8 × gate_up`) | 257.87 | 100.0% | — | — | `3.00s` |
| **Solo GPU F11** (`8 × gate_up`) | 227.56 | 100.0% | — | — | `3.00s` |
| **Solo SSD `pread`** (`F_NOCACHE`, 16T) | — | — | 13.77 (`dExternal = +11.6 MiB`) | 100.0% | `3.00s` |
| **Solo SSD `MTLIO`** (cold `10 GiB`, `QD=8`) | — | — | 13.71 | 100.0% | `0.783s` |
| **Solo CPU `memcpy`** (8T) | — | — | 247.12 | 100.0% | `3.00s` |
| **Overlap A (`GPU F11 + pread 16T`)** | **231.62** | **101.8%** | **13.79** | **100.1%** | `3.00s` |
| **Overlap B (`GPU F11 + MTLIO QD=8`)** | 217.24 | 95.5% | 13.54 | 98.8% | `0.793s` |
| **Overlap C (`GPU F11 + CPU 8T memcpy`)** | 160.66 | 70.6% | 159.75 | 64.6% | `3.00s` |
| **Overlap D (`GPU BF16 + pread 16T`)** | **262.16** | **101.7%** | **13.94** | **101.2%** | `3.00s` |

- **Key Result**: `pread(F_NOCACHE)` overlaps with double-buffered Metal GPU GEMV at **full SSD speed (`100.1%–101.2%`) and `~99%–100%` GPU retention** (with Pass 2 measuring `99.1%` F11 GPU / `100.1%` SSD and `88.7%` BF16 GPU / `100.2%` SSD against a higher solo BF16 sample of `274.62 GB/s`). Heavy CPU `memcpy`, by contrast, cuts GPU bandwidth to `70.1%–70.6%`, confirming we must read SSD blocks directly into page-aligned `StorageModeShared` `MTLBuffer` slots with zero intermediate CPU copies.

---

## 6. Synchronization & Metal Dispatch Overhead (`Suite 6`)

| Primitive | p50 | p95 | p99 |
|---|---:|---:|---:|
| Thread `wake_us` (200 condvar handovers) | `1.88 us` | `3.67 us` | `4.25 us` |
| Sync single `nop` CB (`commit` + `waitUntilCompleted`, 500×) | `157.60 us` | `240.64 us` | `279.00 us` |
| `MTLSharedEvent` `commit` $\to$ GPU signal $\to$ CPU wait (200×) | `136.27 us` | `214.52 us` | `240.88 us` |
| Pipelined (`p50` of 10 runs): `1 CB × 400 dispatches` | `0.516 ms` (`1.29 us/dispatch`) | — | — |
| Pipelined (`p50` of 10 runs): `40 CB × 10 dispatches` | `0.673 ms` (`1.68 us/dispatch`) | — | — |

---

## 7. Qwen4-35B-A3B Derived Parameters, Budget & Roofline (`Suite 7`)

### 7.1 `calib.h` Comparison vs DGX Spark Reference & Derived `knobs.cu`

| Metric | Apple M5 Pro (Measured) | Spark Reference (`stbl/core/calib.h`) |
|---|---:|---:|
| `disk_gbps` (`2 MiB`, `QD=16`) | **`13.87 GB/s`** | `10.72 GB/s` |
| `t0_ms` (`4 KiB` random p50) | **`0.0560 ms`** | `0.3500 ms` |
| `b_dev_gbps` (`lm_head [248320, 2048]` BF16 / F11 eq) | **`295.8 / 278.7 GB/s`** | `240 GB/s` |
| `wake_us` | **`1.88 us`** | `145.0 us` |

Derived `stbl/core/knobs.cu` parameters for Qwen4-35B-A3B F11 (`slot = 4,374,528 B = 4.17 MiB`, `D = 13.87 GB/s`):
- `STBL_SPEC_TOPK = 8`, `STBL_PREFETCH_VERIFY = 16`
- `STBL_PREFETCH = 28`
- `STBL_SPEC_CAP = 178`
- `STBL_EVICT_TAIL = 640`, `STBL_EVICT_LONG_TAIL = 2560`

### 7.2 Grounded 48 GiB Budget & Throughput Roofline

- **Working Set Budget**: `recommendedMaxWorkingSetSize = 37.44 GiB` (`maxBufferLength = 28.08 GiB`).
  - Resident (`5.00 GiB`): `f11res` (`2.51 GiB` / `2.70 GB`) + BF16 `lm_head [248320, 2048]` (`0.95 GiB` / `1.017 GB`) + global `exc.bin` (`0.82 GiB` / `0.88 GB`) + routers/norms/MTP/misc (`0.72 GiB`); `embed_tokens` row-streamed from SSD (`STBL_EMBED_RESIDENT = 0`).
  - KV Cache + GDN Recurrent State: `2.50 GiB`
  - I/O Staging + GPU Scratch + N-gram Row Cache: `2.00 GiB`
  - **Available F11 Expert Cache**: **`27.94 GiB`** (fits in a **single** `MTLBuffer` under `28.08 GiB`!) $\implies$ **`6,857 / 10,240` `Lxx.f11` expert slots (`67.0%`)**.
- **100% Cache-Hit DRAM Bandwidth Ceiling** (including `3.86 GB` BF16-eq resident linears / `2.70 GB` `f11res`, `1.017 GB` BF16 `lm_head`, `0.168 GB` routers + GDN state, and `2.013 GB` BF16 / `1.426 GB` F11 experts per token):
  - Raw BF16: **`40.2 tok/s`**
  - Phase 0 Scalar F11 (`gemv_f11_k`): **`33.8 tok/s`**
  - Phase 2 F11 BW-Bound (`95%` of `295.3 GB/s = 280.5 GB/s` DRAM): **`53.4 tok/s`**

| Expert Cache Hit Rate | F11 SSD Read / Token | F11 Solo SSD (`13.94 GB/s`) | Ph0 F11 Coupled (`13.79 GB/s` ov) | BF16 Coupled (`13.94 GB/s` ov) | Ph2 F11 BW-Bound Coupled |
|---:|---:|---:|---:|---:|---:|
| 0% | 1,399.8 MB | 10.0 tok/s | 9.9 tok/s | 6.9 tok/s | 9.9 tok/s |
| 50% | 699.9 MB | 19.9 tok/s | 19.7 tok/s | 13.9 tok/s | 19.7 tok/s |
| 70% | 420.0 MB | 33.2 tok/s | 32.8 tok/s | 23.1 tok/s | 32.8 tok/s |
| 80% | 280.0 MB | 33.8 tok/s | 33.8 tok/s | 34.6 tok/s | 49.3 tok/s |
| 85% | 210.0 MB | 33.8 tok/s | 33.8 tok/s | 40.2 tok/s | 53.4 tok/s |
| 90% | 140.0 MB | 33.8 tok/s | 33.8 tok/s | 40.2 tok/s | 53.4 tok/s |
| 95% | 70.0 MB | 33.8 tok/s | 33.8 tok/s | 40.2 tok/s | 53.4 tok/s |

---

## 8. Audit & Two-Pass Repeatability Verification

During the post-run audit, the following bugs/approximations were fixed in `metal/bench/phase0_bench.mm` before capturing the final Pass 1 and Pass 2 runs:
1. **`gen_weight_bf16` outlier overlap & fallback proof**: Removed the 25% overlap between `[108..135]` outliers and the `[118..124]` normal band; Suite 3A now verifies `256/256` SIMD-groups triggering global exception fallback (`15.94%` exceptions) with `0` bit mismatches and `0` ULP.
2. **Suite 2 persistent CPU threadpool**: Eliminated per-iteration `std::thread` spawn/join overhead inside the ~2 ms loop (`8T memcpy` calibrated cleanly; `15T` peak `255.94 GB/s`).
3. **Suite 3B full Qwen4-35B-A3B `lm_head [248320, 2048]`**: Corrected from `[151936, 2048]`, fixed `bf16_single_us` JSON forwarding on high-exc F11, and separated streamed `Lxx.f11` slot bytes (`4,374,528 B`) from resident `exc.bin` bytes.
4. **Suite 4 `pread_full`, `16 KiB` VM alignment, wave-tail rounding & `p50`-of-3**: Fixed partial-read handling, aligned buffers to `16,384 B`, rounded random `nreads` to multiples of `nthreads` (`QD=16` `6.00 MiB` recovered from `13.35` to `13.86 GB/s`), and stabilized the QD sweep with 3-pass medians.
5. **Suite 5 double-buffered GPU worker & duration transparency**: Switched to 2 CBs in flight (lifting solo F11 `220.6 -> 227.6 GB/s`, BF16 `246.7 -> 257.9 / 274.6 GB/s`) and recorded actual MTLIO half-slice durations (`0.783s / 0.793s`).
6. **Suite 6 pipelined dispatch warmup**: Added 2 warmup + 10 timed `p50` runs (`1 CB × 400 = 0.516 ms` = `1.29 us/dispatch`; `40 CB × 10 = 0.673 ms`).
7. **Suite 7 exact resident accounting & clamped coupling**: Added exact BF16 `lm_head [248320, 2048]` (`1.017 GB`), routers + GDN state (`0.168 GB`), and `f11res` (`2.70 GB` / `3.86 GB BF16-eq`), separated Phase 0 scalar vs Phase 2 bandwidth-bound F11 ceilings, used `Overlap D` retention for BF16 coupling, and clamped overlap GPU retention to `<= 1.000`.

### Pass 1 vs Pass 2 Repeatability Check (`--io-file-gb 8`)

| Metric | Pass 1 | Pass 2 | Delta |
|---|---:|---:|---:|
| GPU Read Shared `p50` (`GB/s`) | 295.29 | 294.96 | `-0.11%` |
| GPU Copy Shared `p50` (`GB/s`) | 271.25 | 271.12 | `-0.05%` |
| `lm_head [248320, 2048]` BF16 (`GB/s`) | 295.77 | 296.52 | `+0.25%` |
| `8 × gate_up` BF16 / F11-eq (`GB/s`) | 279.81 / 236.16 | 284.56 / 237.07 | `+1.70% / +0.38%` |
| `calib.cu D` top-2 (`GB/s`) | 13.87 | 14.05 | `+1.30%` |
| `pread 4 KiB` `p50` (`ms`) | 0.0560 | 0.0537 | `-4.11%` |
| `pread N-gram 16×4 KiB` `p95` (`ms`) | 0.2010 | 0.1851 | `-7.91%` |
| Overlap A GPU F11% / SSD% | 101.8% / 100.1% | 99.1% / 100.1% | `-2.65% / +0.00%` |
| `100%-hit` BF16 / Ph0 F11 / Ph2 F11 (`tok/s`) | 40.21 / 33.83 / 53.43 | 40.21 / 33.80 / 53.41 | `+0.00% / -0.09% / -0.04%` |

---

## 9. Phase 0 Decision Gates (A–E) Verdicts

1. **Gate A (SSD I/O Backend) $\to$ Use `pread(F_NOCACHE=1, F_RDAHEAD=0)` Threadpool (`QD=8–16`)**:
   - `pread(F_NOCACHE)` delivers **`13.83–13.94 GB/s`** cold NVMe random reads across all Qwen4 block sizes (`1.41–6.00 MiB`), scales flat from `QD=4` to `QD=32`, causes **minimal UBC growth** (`+11.6 MiB` over ~`41 GiB` read), and sustains **`100.1%–101.2%`** SSD speed concurrently with GPU GEMV.
   - `MTLIOCommandQueue` populates macOS UBC `+1 GiB / GiB` (`+1,024.0 MiB` on 1 GiB read) and drops past `QD=16` (`14.04` $\to$ `10.40 GB/s`).
2. **Gate B (F11 Fused Metal Compute) $\to$ Store F11 in Cache + Optimize `gemv_f11_k` in Phase 2**:
   - Bitwise lossless round-trip (including `256/256` global exception fallback SIMD-groups) and `0 ULP` parity against BF16 are verified (`0` mismatches).
   - Storing `Lxx.f11` saves **`30.5%` SSD & cache footprint** (`67.0%` vs `46.5%` model cache fit, lifting 0–70% hit-rate ceilings by **+42%**, e.g., `32.8` vs `23.1 tok/s` at 70% hit rate).
   - Because Phase 0 scalar `gemv_f11_k` is ALU-bound at `33.8 tok/s` (vs `40.2 tok/s` BF16), Phase 2 must implement branchless SIMD-group `dec4` + vectorized loads (`ushort4` / `bfloat4`) to unlock the **`53.4 tok/s`** F11 DRAM-bandwidth ceiling at $\ge 80\%$ cache hit rates.
3. **Gate C (Unified Memory Contention) $\to$ Direct-to-`MTLBuffer` Zero-Copy Streaming**:
   - `pread(F_NOCACHE)` directly into page-aligned `StorageModeShared` `MTLBuffer` slots preserves `99%–100%` F11 GPU retention and `100%` SSD throughput, whereas 8T CPU `memcpy` drops GPU throughput to `70%`.
4. **Gate D (N-gram PLE Streaming) $\to$ SSD-Backed Streaming Confirmed Viable**:
   - `16 × 4 KiB` concurrent `pread(F_NOCACHE)` completes in **`0.1670 ms` (p50) / `0.2010 ms` (p95)** (`0.1851 ms` in Pass 2)—hidden cleanly behind early-layer GPU work (~2–4 ms before the PLE layer), freeing ~`38.1 GiB` of n-gram weights from Unified Memory.
5. **Gate E (Memory & Cache Sizing) $\to$ Single `27.94 GiB` `MTLBuffer` Cache + Pipelined CBs**:
   - At `27.94 GiB` (`< maxBufferLength 28.08 GiB`), the F11 expert cache fits in a single `MTLBuffer` (`6,857` slots = `67.0%` of Qwen4's `10,240` main experts).
   - Never synchronize per layer (`157.6 us` sync overhead $\times 40$ layers = `6.3 ms/tok` wasted); pipeline layers into command buffers (`~1.29–1.68 us/dispatch`) and use `MTLSharedEvent` only at prefetch/decode boundaries.

---

## 10. Reproducible Build & Run Commands

```sh
make -C metal clean && make -C metal
make -C metal run
```

`make run` writes a new result file under `metal/runs/` on every run. [phase0-m5pro-results.json](phase0-m5pro-results.json) is the run this document reports, taken with the first version of the benchmark (`c8dfdeb`), and a run no longer writes it. [phase0-runs.md](phase0-runs.md) describes the result files, the scratch files and what later versions of the benchmark added.
