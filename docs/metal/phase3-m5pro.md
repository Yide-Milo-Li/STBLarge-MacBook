# Phase 3 — streaming MoE replay on Apple M5 Pro

With every routed expert cached, the MoE sublayers of one token take **15.5 to 15.8 ms** through the expert cache on the qualified kernel pair. With the non-MoE work of a token modeled from Phase 0, that is **31 to 35 tok/s** at 100% hits. Every replayed layer equals the Phase 2 path bit for bit, and every injected fault ends as designed. The routes are synthetic: no hit rate below describes the model, and the tok/s figures are arithmetic on a measured part and a modeled part, not a decode speed.

The [correctness runs](phase3-m5pro-replay-correct.json), the [forward](phase3-m5pro-replay-run1.json) and [reverse](phase3-m5pro-replay-run2.json) timing runs, the [fault suite](phase3-m5pro-faults.json) and the [summary](phase3-m5pro-summary.json) come from one session at `941c78d020a2f801f741b6598d74d34f29133c27` ([before the rebase](revisions.md)). The [manifest](phase3-m5pro-manifest.json) records file hashes and run IDs. The mechanics are described in [moe-replay.md](moe-replay.md) and [expert-cache.md](expert-cache.md); what Phase 4 takes over is in the [handoff](phase3-handoff.md).

## The session

Apple M5 Pro, 51,539,607,552 bytes of memory, macOS 27.3 (26C62), Apple clang 21.0.0, BF16 checkpoint `c93e56b88723044caa5fb44d752795e41f7a0cc8` with its version 1 stores, the pinned kernel file. Every timing run was on AC power with a nominal thermal reading at start and finish, and the one-minute load before a cell was between 1.6 and 2.5. The session took eleven minutes.

The cache held 6,857 slots (29,996,138,496 bytes) with LRU eviction, eight reader threads and the bind by records. Two synthetic traces of the Qwen4 shape were written with seed 1:

| Trace | Tokens (timed) | Generator | What it gives |
|---|---:|---|---|
| `hit` | 400 (320) | Zipf 1.0, reuse 1.0 | every lookup cached after the warm-up |
| `miss` | 600 (400) | Zipf 1.0, reuse 0.5, look-ahead 0.6 | 17 of a token's 320 lookups miss |

Six cells were replayed once in correctness mode and twice in timing mode, the second time in reverse order.

## Correctness

Seven runs compared 3,320 layers with the Phase 2 path (two batches, slots loaded straight from the store and bound by the full scan) and found zero differing bytes in every stage. The seventh repeats the look-ahead cell with the reads left to race the layers; the cache cancelled 18,200 reads in it.

- All five runs on the `miss` trace ended with the same output hash, and so did the qualified and the scalar pair on the `hit` trace. Neither the prefetch mode nor the kernel pair changes a bit.
- The cache's counts equal the simulator's in the six runs where every hinted read was left to land.

## Timing

Per token, forward / reverse run, in ms. "Covered" is the share of lookups that needed no demand read.

| Cell | Covered | Read per token | Wall p50 | Wall p95 | GPU p50 | Read wait p50 | Host p50 | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All hits | 100.0% | 0 | 15.81 / 15.53 | 16.23 / 16.10 | 8.47 / 8.50 | 0.00 / 0.00 | 1.31 / 1.25 | 1.82% |
| All hits, scalar pair | 100.0% | 0 | 19.70 / 19.68 | 20.13 / 20.06 | 11.84 / 11.80 | 0.00 / 0.00 | 1.52 / 1.47 | 0.09% |
| No prefetch | 94.7% | 74.5 MB | 35.66 / 37.04 | 46.13 / 46.98 | 11.57 / 12.49 | 15.64 / 16.19 | 1.91 / 1.99 | 3.86% |
| Oracle | 99.9% | 74.5 MB | 23.02 / 22.98 | 25.44 / 25.45 | 8.66 / 8.67 | 6.91 / 6.94 | 1.68 / 1.65 | 0.15% |
| Previous token's routes | 94.7% | 74.5 MB | 37.01 / 37.77 | 49.12 / 51.55 | 12.34 / 11.93 | 16.21 / 16.42 | 2.06 / 2.13 | 2.06% |
| Look-ahead, 8 guesses | 97.8% | 259.4 MB | 32.62 / 32.60 | 39.80 / 39.66 | 9.27 / 9.28 | 14.37 / 14.37 | 1.85 / 1.80 | 0.06% |

The spread is the difference of the two runs' wall p50 over the smaller one. All six cells are inside the 5% the phase asked for. The two cells that issue demand reads on the critical path differ most.

- **The qualified pair saves 3.9 to 4.2 ms a token** against the scalar pair at 100% hits. Of that, 3.3 to 3.4 ms are GPU time (8.5 against 11.8 ms).
- **Of the 15.5 to 15.8 ms, 8.5 ms are GPU time.** Another 5.8 to 6.0 ms pass between commit and completion of the 41 batches without the GPU working, and 1.3 ms are host work.
- **Seventeen misses a token cost about 20 ms.** Most of it is waiting for reads (15.6 to 16.2 ms); GPU time also rises by 3 to 4 ms, for a reason that was not measured.
- **Perfect hints one layer ahead remove about two thirds of that**, not all: the read wait falls to 6.9 ms, because a hint one layer ahead leaves a read less time than it needs.
- **Eight look-ahead guesses, of which 19% of the reads were routed, gain 3 to 4 ms** over no prefetch and read 3.5 times as many bytes.
- **The previous token's routes gain nothing on this trace.** The mode issues no read while those routes are still cached, which at this capacity is always.

## The estimate

The work of a token outside the MoE sublayers (attention, GDN, the resident linears, the output head) does not run on Metal before Phase 4. It is modeled as in the [Phase 0 baseline](phase0-m5pro-baseline.md): the bytes a token reads, at the bandwidth behind that document's 40.21 tok/s BF16 ceiling (283.8 GB/s).

Phase 0 counts every byte outside the routed experts. The replay runs each layer's router and shared expert, so its measured time already pays for them, and their bytes are taken out of the modeled part: 0.042 GB of routers and 0.252 GB of shared experts in BF16. The shared experts are resident linears. Their packed size is not read from the store; it is taken at the resident linears' own ratio of packed to BF16 bytes (2.70 to 3.86 GB), which gives 0.176 GB.

| Bound | Bytes per token in the modeled part | Modeled time |
|---|---:|---:|
| Resident linears at their packed F11 bytes | 3.667 GB | 12.92 ms |
| Resident linears at the bytes of the same weights in BF16 | 4.751 GB | 16.74 ms |

Phase 2.7 found that F11 kernels do not reach bandwidth on packed bytes, so the second bound is the likelier one.

A token is then the measured mean of the MoE sublayers and their reads plus the modeled time. Throughput follows the mean token, so the mean is used, not the median. Forward / reverse run:

| Cell | Measured: MoE and I/O, mean | tok/s, packed bound | tok/s, BF16-equivalent bound |
|---|---:|---:|---:|
| All hits | 15.80 / 15.52 ms | 34.8 / 35.2 | 30.7 / 31.0 |
| All hits, scalar pair | 19.67 / 19.68 ms | 30.7 / 30.7 | 27.5 / 27.5 |
| No prefetch, 94.7% covered | 36.32 / 37.77 ms | 20.3 / 19.7 | 18.9 / 18.3 |
| Oracle, 99.9% covered | 23.04 / 22.99 ms | 27.8 / 27.9 | 25.1 / 25.2 |
| Previous token's routes | 37.78 / 38.78 ms | 19.7 / 19.3 | 18.3 / 18.0 |
| Look-ahead, 8 guesses | 32.74 / 32.60 ms | 21.9 / 22.0 | 20.2 / 20.3 |

The first version of this report left the routers and the shared experts in the modeled part as well, which counted them twice and gave 30 to 34 tok/s at 100% hits. The summary file was written again from the archived runs with the corrected model. The run files are the session's, unchanged.

What the estimate assumes:

- **Only the first row is independent of the trace.** It is the ceiling of this structure at 100% hits: 31 to 35 tok/s. The other rows show what a given number of misses costs with these mechanics. Their hit rates are the generator's.
- **The modeled part is not measured on Metal.** It assumes the non-MoE work runs at memory bandwidth and adds no host wait of its own.
- **The two parts are added as if they did not overlap.** In a real layer the reads for the next experts would overlap the non-MoE work, which the replay does not have. That makes the rows with misses pessimistic.
- **The machine has nothing else to hold.** With 8 GiB taken by another process the same replay was 1.68 times slower ([moe-replay.md](moe-replay.md#faults-and-memory-pressure)).

The first tok/s figure based on real routes still needs a captured trace, or Phase 4.

## Faults

The suite ran in the same session with the qualified pair and the read faults in layer 20: eleven cases and nine refusals, all as [moe-replay.md](moe-replay.md#faults) lists them, with 20 earlier reports byte-identical afterwards. A failed read, a short read and a flipped bit in either block each failed the token at stage `load`, naming layer 20 expert 14, its file and its offset. A read past its 200 ms deadline failed as timed out, a cache with all 16 slots pinned failed at `acquire`, and a kernel file with one comment added was refused in both modes. The same suite on the scalar pair, and the run under memory pressure, were measured in an earlier session and are reported in [moe-replay.md](moe-replay.md#faults-and-memory-pressure).

## What this does not establish

- **Nothing about the model's routes**: no hit rate, no choice of eviction policy or prefetch mode, no answer to whether F11 storage pays for itself against BF16. No route trace has been captured.
- **No decode speed and no token parity.** Attention, state, the output head and sampling are Phase 4.
- **One session on one machine.** The same configuration measured 40.1 ms, 33.6 ms and 35.7 to 37.0 ms per token (no prefetch, p50) in three sessions. Runs of one session agree within 4%; figures of different sessions should not be compared.

## Recompute

```sh
make -C stbl/metal/cache check-phase3        # or: python3 -B tests/metal/cache/check_phase3.py --table
```

The [checker](../../tests/metal/cache/check_phase3.py) uses only Python and the archived files. The two run files hold every token's samples; the checker recomputes each cell's quantiles, the spread of the two runs and the estimate from them and requires the archived summary to be exactly that. It also checks every report against [check_replay_report.py](../../tests/metal/cache/check_replay_report.py), the equal outputs, the fault suite's cases and the manifest's hashes.

To measure again, on the device with a clean checkout and nothing else running:

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
caffeinate -i make -C stbl/metal/cache archive CKPT="$CKPT" ARCHIVE_INSTALL="$PWD/docs/metal"
```
