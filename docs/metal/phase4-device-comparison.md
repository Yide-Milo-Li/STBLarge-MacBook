# Phase 4.2.2: capacity and readers in whole decodes

**Phase 4 kept 5,120 slots and 8 readers.** 6,144 slots were faster in every run of the three routes, by 1.9 to 3.6 ms a token at the median after warm-up, and the tails were no worse. But the system compressed memory after warm-up in 8 of the 9 runs at 6,144 slots, with 0.13 to 0.20 GiB free at the lowest point. The session's rule asks for no compression, so its verdict is "keep baseline". 4 and 12 readers gave the same times as 8. The [Phase 5 library](phase5-capacity.md#verify-the-m5-pro-scan-offline) on this 48 GiB machine now opens 4,608 slots through 16,384 positions and 4,096 above that.

The five session reports hold the numbers below: capacity on [chat](phase4-m5pro-capacity-chat.json), [code](phase4-m5pro-capacity-code.json) and the [long document](phase4-m5pro-capacity-long.json), and readers on [chat](phase4-m5pro-readers-chat.json) and [code](phase4-m5pro-readers-code.json).

## What ran

A build of `c252702` on the M5 Pro (macOS 27.3), on AC power with no other measurement running and no thermal warning, on 2026-12-22. Each run decoded one of the three [traced routes](phase4-m5pro-decode.md#the-traces) from an empty cache: the prompt and 2,048 forced tokens, with the GD pair, LRU, no prefetch and a context of 8,192. The [session script](../../tests/metal/decode/run_decode_session.py) alternated the order of the settings from round to round, with three rounds for the capacities and two for the readers.

Every run used the parallel CRC (`--slot-crc parallel`), because by default it is on only at [2,048 and 5,120 slots with 8 readers](expert-cache.md#loads-and-failures) and would have been compared along with the setting.

The windows are those of the [simulator](phase4-cache-candidates.md): *cold* is the first 512 decode tokens after the prompt, and *steady* the 1,848 tokens after the first 200.

All 30 runs predicted the traced tokens at all 2,048 positions compared. The runs of one route wrote the same digest of tokens and logits at both capacities and all three reader counts. Before the sessions, 80 positions of the chat route gave the same digest with the serial and the parallel CRC and at every setting used here, and `test-faults` passed at 6,144 slots with the parallel CRC. The reports do not hold those two checks.

## Capacity

Wall time a token in ms, as the mean of the three runs' figures. The gain is that of the median, and the spread is the largest difference between two runs of one setting:

| Route, window | Misses a token, 5,120 → 6,144 | Median | Mean | p95 | p99 | Gain | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat, cold | 8.5 → 6.7 | 41.18 → 40.59 | 43.06 → 42.44 | 54.4 → 53.9 | 66.8 → 63.5 | +0.58 | 0.32 |
| code, cold | 12.2 → 8.6 | 43.79 → 41.88 | 45.16 → 43.35 | 55.4 → 53.7 | 68.4 → 68.2 | +1.91 | 0.12 |
| long, cold | 17.4 → 10.8 | 47.41 → 43.72 | 49.08 → 45.36 | 61.8 → 56.5 | 74.5 → 69.6 | +3.69 | 0.19 |
| chat, steady | 8.3 → 4.0 | 41.75 → 39.85 | 43.00 → 40.63 | 51.4 → 46.0 | 61.0 → 51.9 | +1.90 | 0.26 |
| code, steady | 13.6 → 6.6 | 44.90 → 41.30 | 46.07 → 42.06 | 56.0 → 48.2 | 65.3 → 56.9 | +3.60 | 0.14 |
| long, steady | 10.9 → 6.2 | 44.09 → 41.54 | 45.39 → 42.70 | 57.9 → 51.2 | 72.5 → 62.0 | +2.55 | 0.45 |

In all six windows every run at 6,144 slots was faster at the median than every run at 5,120. By the mean token time, throughput rose 5.8%, 9.5% and 6.3% in the steady window of chat, code and the long document, and 1.5%, 4.2% and 8.2% in the cold one.

**The simulator had the counts right and the gain too high.** Hits, misses and stalled layers equal the [simulated ones](phase4-m5pro-cache-candidates.json) in all twelve cases. The median gained 2.68 ms in the steady window and 2.06 ms in the cold one, as means of the three routes, where 3.84 and 2.87 ms were expected. The gain comes from less waiting for reads. The mean GPU time changed by 0.14 ms or less, although the simulator had charged 0.11 ms of it to each read.

### Memory

Counters over whole runs and after the first 60 seconds. Pages are 16 KiB.

| | 5,120 slots | 6,144 slots |
|---|---:|---:|
| Least free memory in a run | 1.86 to 2.44 GiB | 0.13 to 0.20 GiB |
| Pages compressed in a run | 0 | 89,168 to 147,520 (1.4 to 2.3 GiB) |
| Pages compressed after warm-up | 0 | 0 to 24,790 (up to 387 MiB) |
| Runs that compressed after warm-up | 0 of 9 | 8 of 9 |
| Pages swapped out | 0 | 0 |

The rule holds the setting to no compression after warm-up, because a cache that fits only by compressing other programs' memory depends on what those programs do next. Because of that failure the script also reports "no window with a repeatable gain above the spread": its test for a window includes the memory rule. The gains were repeatable and above the spread.

The [earlier capacity runs](phase4-decode-loop.md#memory) saw no compression after warm-up at 6,144 slots, with 120 seconds of warm-up in place of 60, and 3.87 GiB free at 5,120. This time 5,120 slots left about 2 GiB, and what held the rest is not known. The earlier runs also gave the same median at both capacities, on another prompt and before the later changes to the decoder.

## Readers

Median wall time a token in ms at 5,120 slots, both runs:

| Route, window | 8 readers | 4 readers | 12 readers | Spread |
|---|---:|---:|---:|---:|
| chat, cold | 41.01, 41.21 | 41.18, 41.12 | 41.05, 41.27 | 0.23 |
| code, cold | 43.94, 43.84 | 43.88, 43.63 | 43.80, 43.70 | 0.25 |
| chat, steady | 41.80, 41.79 | 41.81, 41.63 | 41.72, 41.73 | 0.18 |
| code, steady | 44.90, 44.87 | 45.21, 44.75 | 44.94, 44.84 | 0.45 |

No difference exceeds the spread. The largest mean gain of a median is 0.14 ms. The "worse tail" the reports give for some of these settings is less than 0.2 ms at p95 or p99, and two runs a setting do not separate that from noise. A stalled layer of these routes waits for 1.2 to 1.3 experts on average, so more than four readers probably have little to do at once. The runs say nothing about a burst of misses such as a batched prefill makes.

## What this decides

- **8 readers stay.** Neither other count gains anything.
- **This comparison kept 5,120 slots.** 6,144 can still be asked for through `expert_slots` of `stbl_open`. In the engine library it then runs with the serial CRC, which was not measured here.
- **The gain is there if the memory is.** Making 6,144 the default would mean accepting compression on a 48 GiB machine that runs little else. Before that it needs a run beside the MTP weights and runs with memory held elsewhere, and the parallel CRC has to be enabled at that capacity.

## Limits

- Three routes, one machine, one session each, greedy tokens forced from the traces. Times do not compare with those of other sessions.
- The build is older than `9e7c455`, which runs every column projection once per position. That change does not touch the cache.
- No capacity between 5,120 and 6,144 was run.
- Which programs' memory was compressed is not known.

## Check the reports

```sh
for f in docs/metal/phase4-m5pro-capacity-{chat,code,long}.json docs/metal/phase4-m5pro-readers-{chat,code}.json; do
    python3 -B tests/metal/decode/run_decode_session.py check "$f"
done
```

It recomputes the spreads and the verdicts from the runs.
