# Phase 4.2.1: cache settings on the real routes

**One change to the decoder's cache is worth a device test: 6,144 slots in place of 5,120.** On the three captured routes the simulator expects 3.8 ms a token from it once the cache has filled and 2.9 ms over the first 512 tokens after a prompt. Another eviction policy, look-ahead prefetch and BF16 experts gain nothing at 5,120 slots or cost time. These are expected gains from a simulator, not measured token times. The defaults stay as they are: LRU, no prefetch, 5,120 slots.

The [archive](phase4-m5pro-cache-candidates.json) holds every number below unless another report is named.

## What ran

`make -C stbl/metal/cache sim-candidates` at `8c85efb` on the M5 Pro, on the chat, code and long document [traces](phase4-m5pro-decode.md#the-traces) of the decode report, found by their SHA-256. It is host work and took 32 seconds. The archive holds 981 runs.

First each trace was replayed as its capture ran, with LRU and 5,120 slots from an empty cache. The simulator's counts equal the device's:

| Trace | Positions | Misses, both | Evictions, both |
|---|---:|---:|---:|
| chat | 2,099 | 21,049 | 15,929 |
| code | 2,108 | 32,234 | 27,114 |
| long | 4,101 | 31,422 | 26,302 |

Then every policy, prefetch mode and capacity ran over two windows: *steady*, the decode tokens after the prompt and 200 more, and *cold*, the first 512 decode tokens after the prompt. A demand miss costs 0.611 ms of waiting (0.543 to 0.622 over 23 runs) and a read 0.110 ms of GPU time (0.040 to 0.206 over 7 runs), both from the decode archive. A change counts only from 1.30 ms a token, the closest that two timing runs of one configuration came.

## Results

Expected gain in ms a token against LRU without prefetch at 5,120 slots, as the mean of the three traces:

| Change | Demand misses a token, steady (chat, code, long) | Steady | Cold |
|---|---:|---:|---:|
| none | 8.3, 13.6, 10.9 | 0 | 0 |
| **6,144 slots** | 4.0, 6.6, 6.2 | **+3.84** | **+2.87** |
| tail policy | 7.7, 11.9, 14.1 | −0.22 | −0.87 |
| look-ahead, top 8 | 5.3, 9.5, 7.2 | −0.89 | −0.14 |
| look-ahead, top 8, with 6,144 slots | 2.6, 4.7, 4.2 | +2.90 | +3.18 |
| 6,857 slots | 2.4, 4.0, 4.2 | +5.34 | +3.82 |
| Belady | 3.2, 4.9, 4.2 | +4.94 | +3.94 |
| oracle prefetch | 0.2, 0.3, 0.3 | +6.52 | +7.55 |

- **Capacity.** 6,144 slots remove about half of the steady misses on every trace. 6,857 slots do not fit in memory beside the model ([capacity](phase4-decode-loop.md#memory)), so that row is a bound.
- **Policy.** The tail scan, which evicts by a decaying count of uses, helps chat and code a little (+0.43 and +1.22 ms) and costs the long document 2.31 ms. Belady knows the future and gains 4.9 ms. A policy that comes closer to it may exist, and this one does not.
- **Prefetch.** Eight look-ahead guesses avoid about a third of the steady demand misses and read 3.5 times as many experts, 29.9, 48.1 and 39.3 a token. The GPU time of those reads takes the gain back. 16 and 28 guesses cost more. Guessing the previous token's experts never issues a read at this capacity. With 6,144 slots the guesses gain 0.3 ms over capacity alone in the cold window and lose 0.9 ms in the steady one, both below the 1.30 ms limit. The [fill-only mode](expert-cache.md#prefetch) was not simulated here.
- **Storage.** An expert as BF16 takes 6,291,456 bytes against 4,374,528 as F11. The memory of 6,857 F11 slots holds 4,767 of them, which cost 11.6 ms a token more in reads than the F11 slots do. At 5,120 and 6,144 slots the difference is 20.5 and 14.8 ms. F11 stays.

## Limits

- **The gain of 6,144 slots had not shown on the device when this was written.** The [capacity runs](phase4-decode-loop.md#memory) gave the same median token at both capacities, 52.9 and 52.7 ms, on another prompt. They also left 0.21 GiB free at the lowest point with 6,144 slots, against 3.9 GiB with 5,120.
- **The costs are older than the current reader.** They come from runs before the [parallel CRC](m5pro-compute-cache.md), which makes a read cheaper. The expected gains are therefore more likely too high than too low. The parallel CRC is also enabled only at 2,048 and 5,120 slots, so 6,144 slots would lose it as the code stands.
- **Prefetch gains are upper bounds.** The model takes every guessed read to land before its layer.
- **The prompt has counts and no cost.** The captures and the simulator feed it one position at a time, and the engine library feeds up to eight in one forward. No candidate rests on it.
- Three workloads, one capture each, greedy decoding.

## What follows

The [device comparison](phase4-device-comparison.md) of P4.2.2 has since run 5,120 against 6,144 slots, and 4, 8 and 12 readers, in whole decodes. It gave the simulated misses exactly and about 70% of the expected gain, 2.7 ms a token in the steady window and 2.1 ms in the cold one. The defaults stay, because the system compressed memory at 6,144 slots.

The same Mac round also ran the streaming replay on the captured chat trace, the first version 2 trace it has read on a device. All 89 checks passed, and the 80 layers compared had no differing byte.

## Check the archive

```sh
make -C stbl/metal/cache check-sim-candidates
python3 -B tests/metal/cache/sim_candidates.py table docs/metal/phase4-m5pro-cache-candidates.json
```

The first recomputes the costs, the noise and the choice from the archived counts and the decode archive. The second prints every configuration. A new run needs the three traces: `make -C stbl/metal/cache sim-candidates TRACES="chat=FILE code=FILE long=FILE"`.
