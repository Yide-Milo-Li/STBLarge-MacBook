# Streaming MoE replay

The [replay](../../stbl/models/qwen4_moe/metal/moe_replay.h) runs the MoE sublayer of every main layer for one position after another. The routed experts come from the [expert cache](expert-cache.md), which streams them from the F11 store, and the routes come from a [route trace](route-trace.md). It is the first place where the cache, the reader threads and the Metal kernels run together.

It covers the MoE sublayers only. Attention, norms, the residual stream and sampling are Phase 4, so a token time measured here is the MoE and I/O share of a token, not a decode speed.

## One token

A token is `layers + 1` submissions. Each is committed and waited for, so the host waits once per layer; the Phase 2 path waits twice.

| Batch | Holds |
|---|---|
| 0 | router(0), shared(0) |
| L, for 0 < L < layers | routed(L − 1), combine(L − 1), router(L), shared(L) |
| layers | routed(layers − 1), combine(layers − 1) |

For Qwen4 that is 41 batches and 960 dispatches. Between the completion of batch L and the commit of batch L + 1 the host:

1. releases the slots of layer L − 1, which batch L was the last to read;
2. runs `select_routes` on layer L's logits and discards the result. The trace supplies the routes. It holds no routing weights, so each rank takes a fixed weight (`MoeReplayConfig::rank_weights`);
3. acquires the trace's routes of layer L from the cache, which starts a read for every miss;
4. hints the prefetch mode's guess for layer L + 1;
5. waits until the layer's slots are ready, runs the loader's check on them (`ExpertStream::ready_slots`) and encodes batch L + 1.

Only one route set is pinned at a time, so the stream is opened with `pinned_routes = 1`.

Each layer reads one dense BF16 vector that is written when the replay opens. Its output goes to its own slice and is not fed forward: with no attention and no norm between layers a chain would overflow or vanish. Every layer also has its own scratch slice, so the intermediates of all layers can be read back after a token.

If `commit` refuses a batch with field `f11_binding`, a binding it was encoded against was replaced. The slots are still pinned, so the loader's check runs again and the batch is encoded once more. A second refusal fails the token. If `wait` fails, the batch's completion is uncertain and the slots it read are quarantined instead of released. Every failure names the token's position, the layer and the stage (`select`, `acquire`, `prefetch`, `load`, `slots`, `encode`, `commit`, `wait`), and the replay takes no more tokens.

## Prefetch modes

The modes are the [simulator's](cache-sim.md), and the hint for layer L + 1 comes from the simulator's own function (`prefetch_guess` in [cache_sim.h](../../stbl/metal/cache/cache_sim.h)):

| Mode | Guess for layer L + 1 |
|---|---|
| `none` | nothing |
| `oracle` | the token's true routes |
| `previous` | the previous record's routes of that layer |
| `lookahead:N` | the top N of the trace's look-ahead scores plus the router bias |

No hint crosses into the next token, so layer 0 is never prefetched.

The cache follows the simulator step for step while every hinted read lands before its layer is looked up. When a wasted guess is still being read at that point, the cache drops it and the simulator keeps it cached, so the counts drift apart from then on. The report marks this: `simulator_comparable` is true when no read was cancelled and no guess was skipped, and only then must the cache's counts equal the simulator's.

`LeasedSlot::ready` says whether a slot was ready when `acquire` returned. From it the replay counts the prefetch hits whose read had not landed yet (`late_prefetch_hits`) and the layers that had to wait for at least one slot (`stalled_layers`). A late prefetch hit avoided a demand read but still held the layer up.

## Running it

On Apple silicon, with the pinned checkpoint and its stores:

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/cache synth-trace                  # stbl/build/metal/cache/synthetic.rtrc
TRACE="$PWD/stbl/build/metal/cache/synthetic.rtrc"
caffeinate -i make -C stbl/metal/cache replay CKPT="$CKPT" TRACE="$TRACE" MODE=correct
caffeinate -i make -C stbl/metal/cache replay CKPT="$CKPT" TRACE="$TRACE" MODE=time RUN=1
```

`TRACE` is a trace file with an absolute path. `synth-trace` writes a synthetic one of the Qwen4 shape (`SYNTH_TOKENS`, `SYNTH_ZIPF`, `SYNTH_REUSE`, `SEED`). `SYNTH_LOOKAHEAD=0.6` adds look-ahead scores that rank about that share of the next layer's route on top, which `PREFETCH=lookahead:N` needs ([route-trace.md](route-trace.md)). A synthetic trace exercises the mechanics; its hit rates and token times say nothing about the model's real routes.

| Variable | Default | Meaning |
|---|---|---|
| `MODE` | `correct` | `correct` or `time` |
| `PAIR` | `selected` | `selected`: the device policy's pair, refused if the policy fell back. `scalar`: the rollback pair on purpose. `gd`: the qualified kernels by name, for a device the policy does not qualify |
| `CAPACITY` | 6,857 | cache slots; the default is the Phase 0 budget (29,996,138,496 bytes) in slots, at most one per key |
| `PREFETCH` | `none` | `none`, `oracle`, `previous` or `lookahead:N` |
| `READERS` | 8 | reader threads |
| `BLOCK_CHECK` | `records` | `records` or `full_scan`, as [expert-cache.md](expert-cache.md) describes them |
| `TOKENS` | all | decode records replayed, from the first |
| `CHECK_EVERY` | 50 | `correct`: the interval of checked tokens |
| `WARMUP` | 200 | `time`: tokens replayed before the timed ones |
| `RUN` | | labels a timing run; the report is `phase3-replay-time-run$(RUN).json` |

The report goes to `stbl/build/metal/cache/phase3-replay-$(MODE).json`, and [check_replay_report.py](../../tests/metal/cache/check_replay_report.py) then checks it on its own (`make -C stbl/metal/cache check-replay` repeats that).

The replay starts cold at the trace's first decode record, as the simulator does. Prefill records are skipped.

### `MODE=correct`

On every `CHECK_EVERY`-th token and on the last one, each layer is computed again the Phase 2 way: a router batch that is waited for, then one batch for the whole sublayer, on slots read straight from the store into a buffer of their own, bound by the full scan, with a private exception list that has no guard. Both paths read the same staged residents and the same input. Every stage is compared bit for bit: the logits, the shared expert's gate/up, mid, down and gate, each rank's gate/up, mid and down, the routed sum, the output, and any scratch byte outside those regions. The scratch and the outputs are poisoned before a checked token, so a dispatch that did not run shows.

The run fails on any differing byte, on a nonfinite output word, on a failed load, and when the cache's counts are not the simulator's. In this mode the replay waits for every read after each hint (`settle_prefetch`), so the counts are comparable whatever the timing. `REPLAY_ARGS=--no-settle` leaves the reads to race the layers as a timing run does; the comparison with the Phase 2 path still applies, and the comparison with the simulator applies if nothing was cancelled.

### `MODE=time`

The first `WARMUP` tokens run untimed. For each token after them the report holds:

| Sample | Meaning |
|---|---|
| `wall_us` | the whole token |
| `gpu_us` | GPU time of the token's command buffers |
| `batch_us` | commit through completion, summed over the batches |
| `read_wait_us` | time inside `ExpertCache::wait` |
| `host_us` | `wall_us − batch_us − read_wait_us` |
| `select_us`, `lookup_us`, `encode_us` | parts of the host time: `select_routes`; release, acquire and the hint; the loader's check and the encoding |
| `read_bytes` | bytes the reader threads read while the token ran |
| `hits`, `prefetch_hits`, `demand_misses`, `late_prefetch_hits`, `stalled_layers` | the lookups' outcomes |

The summary gives p50, p95, mean, minimum and maximum of each time, with quantiles interpolated at `q × (n − 1)`. The samples are in the report, so the checker recomputes the summary from them. The totals add the prefetch reads, the wasted ones, the cancelled reads and the evictions over the timed tokens. The report also records the power source and the thermal state at both ends of the run.

Nothing is compared in this mode. A run with `PAIR=selected` on a device or a kernel file the policy does not qualify is refused before anything is timed.

To choose the reader count, repeat a timing run with `READERS=4`, `8` and `12` and compare `wall_us`.

## Faults

```sh
make -C stbl/metal/cache test-faults CKPT="$CKPT"
```

The suite ([run_replay_faults.py](../../tests/metal/cache/run_replay_faults.py)) runs the replay eleven times in a fresh directory under `stbl/build/metal/cache/faults/`, on two synthetic traces it writes itself, with caches of `FAULT_CAPACITY` slots (64) so that every token reads. Each run carries one fault, given to the replay as `--fault`. The read faults go through [fault_source.h](../../stbl/metal/cache/fault_source.h), a byte source between the cache and the layer files that only a test arms, so the cache's own handling of a bad read is what runs.

| Case | Fault | The run must |
|---|---|---|
| `control` | none | pass |
| `read-error` | the first read layer `FAULT_LAYER` needs from token 3 on fails | fail at stage `load`: `read failed`, with the file and the slot's offset |
| `short-read` | that read ends after half a slot | fail at `load`: `short read: N of M bytes`, with the offset it stopped at |
| `flip-gate-up`, `flip-down` | one bit of that slot's gate/up or down block is flipped after the read | fail at `load`: `crc failed`, naming the block |
| `stall` | that read starts 300 ms late | pass, with the token compared, the same outputs and the same cache counts as `control` |
| `stall-past-deadline` | it starts 1,500 ms late and the layer's deadline is 200 ms (`--slot-wait-ms`) | fail at `load`: `timed out` |
| `all-pinned` | every slot of a full cache is pinned before token 2 | fail at `acquire`: `no slot can be taken` |
| `revived-read` | a look-ahead guess that its layer does not route is still being read when the next token routes it | pass, with that token compared |
| `kernel-file-time`, `kernel-file-correct` | the kernel file has one comment added; `PAIR=selected` | fail before any token: the policy fell back |

A damaged slot is caught by the reader's CRC32C before any bind, since a block bound by its records is not scanned ([expert-cache.md](expert-cache.md)).

A failing run exits 1 with exactly one failure, which names the token, the layer, the stage and the expert. Its report then shows the cache after the failure: no slot is left pinned, awaited or quarantined; a failed load left its slot free and was counted once; a read that outlived its deadline still landed as a good slot; no slot was evicted while all were pinned. The replay takes no further token after a failure, so the tool asks the cache for the same expert once more, and it must load with the store's bytes.

`revived-read` stages its race by editing the trace in memory: an expert the layer has not routed is ranked first in one token's look-ahead scores and routed by the next token, and its read is stalled across the two. The run passes only if the read began before the layer settled the guess as wasted and the cache counted it as asked for again (`revived_reads`).

The suite writes `summary.json` beside the reports. [check_fault_report.py](../../tests/metal/cache/check_fault_report.py) `SUITE_DIR` checks such a directory again from its files alone. The reports already in the build directory and the archived ones in `docs/metal/` must be byte-identical after the suite.

## Memory pressure

```sh
caffeinate -i make -C stbl/metal/cache test-pressure CKPT="$CKPT" TRACE="$TRACE"
```

[run_replay_pressure.py](../../tests/metal/cache/run_replay_pressure.py) makes five runs in a fresh directory under `stbl/build/metal/cache/pressure/`: a correctness and a timing run alone, the same two while [mem_hog](../../tests/metal/cache/mem_hog.cpp) holds `PRESSURE_GIB` GiB (8) that it filled with incompressible bytes and keeps writing, and a timing run after it is gone. Every run must pass the report checker, and the two correctness runs must end with the same output bytes. The token times are recorded, not judged: `summary.json` holds each timing run's quantiles, their ratios to the run without the hog, and the system's paging counters (`vm_stat`, swap use, the pressure level) before and after every run. The replay's other variables (`PREFETCH`, `READERS`, `CAPACITY`, `TOKENS`, `WARMUP`) apply. The run needs the machine to itself.

## The archive

```sh
caffeinate -i make -C stbl/metal/cache archive CKPT="$CKPT" ARCHIVE_INSTALL="$PWD/docs/metal"
make -C stbl/metal/cache check-phase3
```

[run_phase3_archive.py](../../tests/metal/cache/run_phase3_archive.py) makes the runs of the [Phase 3 report](phase3-m5pro.md) in one session, since timings of different sessions are not comparable. It writes two synthetic traces, replays six cells (all hits with the qualified and with the scalar pair; no prefetch, the oracle, the previous token's routes and eight look-ahead guesses on a trace that misses) once in correctness mode and twice in timing mode, the second time in reverse order, and then runs the fault suite. The raw reports and six archive files land in a fresh directory under `stbl/build/metal/cache/archive/`; `ARCHIVE_INSTALL` copies the six files once they have passed their check. The session needs a clean checkout, whose revision it records, and the machine to itself.

[check_phase3.py](../../tests/metal/cache/check_phase3.py) checks the archived files with Python alone, on any host: the manifest's hashes, every report against `check_replay_report.py` and the cell it is filed under, equal outputs for every correctness run of one trace, the fault suite's cases, the summary recomputed from the archived samples, and the agreement of the two timing runs within 5% at the p50 of a token. `--raw DIR` also compares the archive with a session's raw reports.

## Measured on the M5 Pro

The archived session with its token estimate is the [Phase 3 report](phase3-m5pro.md). The figures below are from two earlier sessions, and timings of different sessions are not comparable.

Apple M5 Pro, macOS 27.3, Apple clang 21.0.0, AC power, thermal state nominal at both ends, no other benchmark running; the real checkpoint and stores, review commit `e188a4d`. The traces are synthetic (`synth-trace` with seed 1: 600 tokens, Zipf 1.0, reuse 0.5; the look-ahead rows add `SYNTH_LOOKAHEAD=0.6`; the all-hit trace has reuse 1.0 and 400 tokens). The figures show what the mechanics cost. The hit rates are the generator's, not the model's.

Every correctness run found zero differing bytes against the Phase 2 path: the qualified pair and the scalar pair, capacities of 6,857 and 1,024 slots, every prefetch mode, the bind by records and the full scan. That includes the runs with `--no-settle` on look-ahead guesses, where the cache cancelled 4,075 to 47,951 reads that were under way when their layer routed other experts. With the reads left to land, the cache's counts were the simulator's in every run.

Timing, per token, p50 / p95 in ms over 400 timed tokens (320 for the all-hit trace) after the warm-up. The qualified pair, 8 readers and 6,857 slots unless a row says otherwise:

| Run | Wall | GPU | Read wait | Host | Read per token | Lookups without a demand read |
|---|---:|---:|---:|---:|---:|---:|
| All hits | 15.69 / 16.21 | 8.64 / 9.02 | 0.00 / 0.01 | 1.34 / 1.49 | 0 | 100% |
| All hits, second run | 15.70 / 16.23 | 8.71 / 9.01 | 0.00 / 0.01 | 1.29 / 1.44 | 0 | 100% |
| All hits, scalar pair | 19.37 / 19.85 | 12.01 / 12.12 | 0.00 / 0.01 | 1.45 / 1.61 | 0 | 100% |
| No prefetch | 40.09 / 47.96 | 14.02 / 15.59 | 17.20 / 23.81 | 2.23 / 2.52 | 74.5 MB | 94.7% |
| No prefetch, second run | 40.30 / 49.47 | 14.14 / 16.77 | 17.36 / 23.76 | 2.19 / 2.57 | 74.5 MB | 94.7% |
| No prefetch, 4 readers | 43.29 / 53.72 | 16.04 / 19.64 | 18.36 / 24.50 | 1.75 / 2.07 | 74.5 MB | 94.7% |
| No prefetch, 12 readers | 38.51 / 46.89 | 12.94 / 15.19 | 16.85 / 23.10 | 2.56 / 2.94 | 74.5 MB | 94.7% |
| Oracle | 23.42 / 25.84 | 8.86 / 9.48 | 7.15 / 9.49 | 1.69 / 1.91 | 74.5 MB | 99.9% |
| Look-ahead, 8 guesses | 32.75 / 45.16 | 9.67 / 25.51 | 14.38 / 19.90 | 1.89 / 2.32 | 259.4 MB | 97.8% |
| Look-ahead, 16 guesses | 46.60 / 54.96 | 11.68 / 14.49 | 25.37 / 31.80 | 1.77 / 2.17 | 592.6 MB | 97.8% |
| 2,048 slots, no prefetch | 64.85 / 75.17 | 11.89 / 21.82 | 42.89 / 48.00 | 1.74 / 2.12 | 296.6 MB | 78.8% |
| 2,048 slots, oracle | 40.09 / 59.48 | 15.58 / 42.00 | 14.45 / 19.20 | 1.88 / 2.39 | 296.6 MB | 99.5% |
| 2,048 slots, look-ahead, 8 guesses | 72.30 / 112.55 | 17.44 / 33.62 | 44.56 / 68.37 | 1.97 / 2.41 | 740.1 MB | 91.3% |

- **With every slot cached, the MoE sublayers of a token take 15.7 ms**: 8.6 to 8.7 ms on the GPU, 5.7 ms more between commit and completion of the 41 batches (about 139 µs a batch), and 1.3 ms on the host, of which encoding is 0.93 to 0.98 ms, the lookups 0.23 ms and route selection 0.07 ms. The scalar pair takes 19.4 ms.
- **A demand read costs about a millisecond of token time.** Seventeen misses a token add 24.4 ms. 17.2 ms of that is spent waiting for reads. GPU time also rises, from 8.6 to 14.0 ms; the cause was not measured. Per load the reader threads spent 0.77 ms in the read and 0.39 to 0.48 ms in the CRC32C.
- **A hint one layer ahead comes too late to hide a read.** With the true routes as hints, 81% of the prefetch hits (5,382 of 6,633) were still loading when their layer looked them up. Read wait fell from 17.2 to 7.2 ms, not to zero.
- **Wasted guesses are paid for in reads.** Eight look-ahead guesses a layer, of which 19% of the reads were routed, still beat no prefetch (32.8 against 40.1 ms). Sixteen read 593 MB a token and were slower than none. With 2,048 slots the eight guesses were also slower than none.
- **Reader threads**: 43.3, 40.1 to 40.3 and 38.5 ms with 4, 8 and 12 on this trace.
- **Repeatability**: the two all-hit runs agree within 0.1% at p50, the two runs without prefetch within 0.6%.
- **The bind and the encoding slow down as more slots are bound**: a load's two binds took 5 to 6 µs with 320 slots bound, 18 µs at 2,048 and 39 to 57 µs at 6,857, and encoding a token rose from 0.95 to 1.45 ms. The dispatcher's binding table is searched linearly. Small beside a read today; worth an index before Phase 4.

Six source mutants of the driver were run on the device against a 12-token correctness run. Five failed it: the routes of another layer, a missing combine, the router of layer 0, a hint for the same layer, and slots that are never released. One passed: looking a layer's keys up in reverse rank order changes neither the slots nor the output, only the order in which the cache ages them, and without prefetch that did not move a count in 12 tokens. The host runs catch it through the simulator's counts under the oracle prefetch.

### Faults and memory pressure

The same machine, review commit `bda02f9`, AC power, thermal state nominal; 51,539,607,552 bytes of memory.

The fault suite passed twice: with the qualified pair and the read faults in layer 20, and with the scalar pair in layer 39. All eleven cases and nine refusals ended as the table in [Faults](#faults) says, and each suite left the 23 earlier reports (build directory and `docs/metal`) byte-identical. In every failing case no slot stayed pinned, awaited or quarantined, the failed load was counted once and its slot was free, and the same expert then loaded with the store's bytes. The read that outlived its 200 ms deadline landed as a ready slot. The stalled token waited 363 and 348 ms for its 300 ms stall and ended with the control's outputs and cache counts. The revived read was under way before its layer settled the guess, was counted once, and the token that asked for it waited 966 and 956 ms of its 1,000 ms stall. With the pinned kernel file the control ran the qualified pair; with one comment added to the file the policy fell back and both modes refused. Five source mutants (a flip that flips nothing, a deadline that is ignored, a revived read that is not counted, one slot left unpinned, a stall that does not stall) each failed the cases meant to notice them.

The pressure run, on the 600-token trace without prefetch (6,857 slots, 8 readers, 400 timed tokens), per token, p50 / p95 in ms:

| Run | Wall | GPU | Read wait | Host | Longest token |
|---|---:|---:|---:|---:|---:|
| Alone | 33.59 / 40.03 | 10.14 / 12.76 | 15.23 / 20.58 | 1.82 / 2.10 | 44.6 |
| 8 GiB held by another process | 56.27 / 72.67 | 31.62 / 44.91 | 17.45 / 23.45 | 1.90 / 2.21 | 90.1 |
| After it ended | 40.00 / 50.51 | 13.56 / 17.82 | 17.17 / 22.88 | 2.07 / 2.41 | 75.5 |

- **The outputs did not change.** The correctness run under pressure compared 520 layers with zero differing bytes and ended with the same output hash as the run alone. No load failed in any run.
- **A token took 1.68 times as long at p50 and 1.82 times at p95**, and the time went to the GPU, not to the reads: GPU time rose 3.1 times, read wait 1.15 times. The 30 GB cache and the 8 GiB together do not fit beside the rest of this 48 GiB machine, so the system compressed and swapped pages: 31.0 GB out and 25.9 GB back in during the correctness run under pressure (which took 119 s instead of 58 s), 2.7 GB back in during the timing run, and swap use went from 4.2 to 8.9 GB. The kernels read the slots in place, so the likely cause is that a slot the system compressed or swapped is paid for inside the batch that reads it; the run does not separate that from other effects of the pressure.
- **It did not recover at once.** After the other process ended, a token still took 1.19 times as long at p50, with 6.7 GB of swap still in use.
- The system's memory pressure level read "normal" before and after every run, so it is no warning of this state.
- One run per condition, and 4.2 GB of swap were already in use when the runs began. The run alone was also faster than the same configuration in the table above (33.6 against 40.1 ms at p50), measured hours earlier; runs of one session agree within 0.6%, so the difference is between sessions, and its cause was not looked into.

For Phase 4 this bounds the budget from above: whatever the KV cache and the model's state need has to come out of the cache's 6,857 slots, not be added to them.

## What it does not show yet

- **Real routes.** The repository holds no captured trace, so no hit rate or token time from this replay describes the model. The capture recipe is in [route-trace.md](route-trace.md).
- **Faults of the device and the file system themselves.** The fault suite injects its faults between the cache and the files; a failing drive, a full disk or a GPU error was not produced. `--stale-binding TOKEN:LAYER:COUNT` (`MODE=correct`) remains the injection for a binding replaced between encode and commit: once, the batch is encoded again and the token must still match; twice, the token must fail at stage `commit`.
- **Memory pressure beyond one case.** One size of the other process, one trace, one run per condition; no run with a smaller cache that leaves the 8 GiB free.
- **The non-MoE work of a layer.** Reads overlap only the MoE compute, which is shorter than a real layer. A stand-in for the rest is an optional later step.
