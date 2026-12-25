# Replay Qwen4 MTP expert cache accesses

After a partial verification, the next draft sees only the retained prefix.
The expert cache still reflects **every** position in the verification batch.
[Capture](../../tests/metal/decode/mtp_cache.py) a cold CPU fixture run to
check those two histories independently. The
[offline checker](../../tests/metal/decode/check_mtp_cache.py) compares
individual leases, evictions and READY order as well as ABI counters.

## Run the fixture

Use one Linux shell from the repository root. The prerequisite is the
[four-layer CPU fixture](prefill-hybrid.md#reproduce-the-fixture-check)
with its converted F11 stores and the **object files** of its dispatcher
build. Set `CKPT` to the fixture directory, `OUT` to a fresh directory and
`O` to the absolute path of the PIC objects. The
[make fragment](../../tests/metal/decode/mtp_cache.mk) expects the engine
`API` objects by basename and `mock_dispatcher.o` there, each beside the
`.d` file that `-MMD -MP` wrote for it. The local CPU dispatcher and
fixture weights are separate prerequisites. A finished shared library
alone cannot supply the link-time probes.

The build stops if an object is missing, older than its sources or copied
from another directory. Make compares only timestamps. A `git archive` or
a copy can date changed sources before the objects. Before relying on a
capture, compile the objects from this checkout into an empty `O`.

Clear inherited `STBL_`, `P5_` and `MOCK_` variables. Keep the capture
private because it includes token IDs, expert choices and prompt logits.

```sh
tests=tests/metal/decode
make -C stbl/metal/engine -f Makefile -f ../../../tests/metal/decode/mtp_cache.mk O="$O" CXX=g++ mtp-cache-probe
LIB="$O/mtp-cache/probe.so"
python3 -B "$tests/mtp_cache.py" --ckpt "$CKPT" --lib "$LIB" --out "$OUT/chunked.json"
python3 -B "$tests/check_mtp_cache.py" "$OUT/chunked.json" > "$OUT/report.json"
python3 -B "$tests/test_mtp_cache.py" --capture "$OUT/chunked.json" --ckpt "$CKPT" --lib "$LIB"
```

The default consumes the first six IDs from `ids.txt`, uses 80 slots and
retains eight tokens in `first` and two more in `steady`. Each window
accepts 1–128 retained tokens. Context equals the prompt length plus both
windows. The optional fixture test expects the partial match described
below. Without arguments the tests skip the fixture cases. The check for
stale objects needs GNU make on Linux.

Each schedule piece makes one ABI call on the same model. These two cases
exercise pending chunked work before a layer call, a chunked suffix and
the smallest supported cache. Each capture needs a new file.

```sh
python3 -B "$tests/mtp_cache.py" --ckpt "$CKPT" --lib "$LIB" --schedule chunked:1,layer:9,chunked:1 --capacity 68 --first 2 --steady 2 --out "$OUT/hybrid.json"
python3 -B "$tests/check_mtp_cache.py" "$OUT/hybrid.json" > "$OUT/hybrid-report.json"
python3 -B "$tests/mtp_cache.py" --ckpt "$CKPT" --lib "$LIB" --schedule chunked:9,layer:10 --capacity 96 --first 1 --steady 1 --out "$OUT/layer.json"
python3 -B "$tests/check_mtp_cache.py" "$OUT/layer.json" > "$OUT/layer-report.json"
```

## What the probe observes

The [probe](../../tests/metal/decode/mtp_cache_probe.cpp) uses GNU ld
`--wrap` only when linking `probe.so`. It copies ranks from `select_routes`
for both models, captures the actual keys, slot numbers, generations and
hit flags returned by `ExpertCache::acquire`, and temporarily attaches
`set_eviction_log` for the actual ordered victims. It samples live pins
and the READY manifest after successful `wait` and after `release`.
These samples say nothing about the order in which reader threads finish.
The diagnostic requires sequential leases and one caller thread.

The same link observes `MtpDecoder::flush` and `draft`, plus the main
decoder's `step`, `forward` and `rollback`. For steps and batched
forwards it reads the decoder's returned route table by column. This
checks rank order even when swapping two later ranks would leave the
union unchanged. Layer prefill exposes the selection calls alone, so the
checker cannot confirm rank order within its rows.

The test-only `mtp_cache_events` drains numbered events at ABI boundaries.
Each record includes the call, phase, index, inputs or results, and
cumulative `stbl_stats` and `stbl_draft_stats`. It also records position,
free slots, prefetch counts and `stbl_cache_keys` in MRU order. Open and
prefill also record `stbl_metal_prefill_stats`. The ordinary library has
no probe symbols and the production ABI stays unchanged.
Copying every manifest and scanning pins makes this build unsuitable for
timing.

The checker consumes the entire `qwen4-mtp-cache-1` stream in order.
The capture prints a SHA-256 digest of the plan and records. Keep it
separately and pass it to the checker with `--sha256` to pin the recording.
The plan includes digests of the probe library, fixture IDs, config and
both store manifests. The digest detects edits against a known capture.
It cannot authenticate the producer or recover missing events. The library
digest identifies the linked binary and says nothing about which sources
its objects came from. A
[main-only RouteTrace](cache-sim.md#qwen4-layer-wise-prefill-and-decode)
lacks draft accesses and rollback boundaries and cannot be used here.

## How replay works

1. Start at position zero with an empty cache. The four main layers and
   the one draft layer share 68–159 slots. The minimum reserves two
   32-expert main unions plus four draft pins. At 160 the engine would
   preload the catalog. The checker rejects preload, restores, resets,
   prefetch, automatic drafting, extra flags and unknown events.
2. Consume a prefix of the fixture's 40 IDs. Chunked forwards use up to
   eight positions and leave the final tile pending. A layer call needs
   at least nine IDs, fits one 64 MiB split-layout span and flushes each
   head tile before returning. A flush consumes the pending true history
   without acquiring experts in this configuration.
3. Follow the [fixed proposal loop](../../tests/metal/decode/prefill_worker.py).
   Every round scores seven draft rows. Verify the greedy anchor and as
   many proposals as fit the remaining window, up to eight positions in
   all. Keep the anchor and the longest matching prefix. The first
   mismatch determines the next anchor. Full keeps need no internal
   rollback. The final state save flushes the last retained rows outside
   both windows.
4. Rebuild each main union in first-use order, including the rejected
   suffix. Layer prefill orders residents first, then descending use count
   and ascending expert ID within each set. Protect all hits before
   admitting misses. Evict the oldest unprotected key, reuse its slot
   under the next generation and check the victim sequence. Compare
   every READY snapshot, pin set and ABI boundary before continuing.

## Read the result

The checker exits zero with `cache_agreement` only after the final flush.
A failed check exits nonzero without a report. `resident_lru` runs from
oldest to newest. Both it and `victims` use `layer * 32 + expert`, with
layer 4 for MTP. The `main` and `draft` pairs give hits and misses in that
window. `rejected_only` counts main lookups whose expert appears only in
the discarded part of its layer's verification union. An expert routed
by both parts counts once in the retained prefix. These counts cannot
predict the effects of running a shorter verification.

On x86-64 WSL2 with Python 3.12.3 and g++ 13.3, the default fixture
recorded 580 events. The first round kept two of eight positions. Seven
rounds filled the first window, and two filled the next.

| Window | Main hits / misses | Draft hits / misses | Rejected-only hits / misses | Victims |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 0 / 75 | 0 / 0 | 0 / 0 | 0 |
| First | 122 / 218 | 120 / 76 | 74 / 140 | 289 |
| Steady | 20 / 25 | 49 / 7 | 6 / 7 | 32 |

The two other schedules matched through 295 and 219 events. The tests
also reversed actual victims within a lease while preserving the final
state and counts. Replay refused both main and draft mutations. This
checks only the simulated dispatcher's cache behavior. It establishes
no Metal arithmetic, device performance or default policy result.
