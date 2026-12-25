# Restoring chunked LRU after Qwen4 layer prefill

The [host prototype](../../tests/metal/cache/shadow_lru.h) reconstructs the
resident keys of one full chunked call, oldest first, from the rows available
during layer prefill. It restores that order through
[ExpertCache](../../stbl/metal/cache/expert_cache.h) before the first decode
step. [Boundary recency](prefill-retention.md) moves only resident keys.
Restoring missing keys costs reads.
At 4,608 slots the two 4,096-position examples below needed 1,768 and 589
extra loads. The second example already cost more than chunked before
alignment. In all ten rows below, the reload cost more reads than it saved
over the next 256 decode steps.

## Reproduce the comparison

Run from the repository root in one Linux or WSL shell. The private make
fragment includes the cache build rules. The ordinary test runs the small
cases and the nine combinations of three synthetic traces and three
capacities. The sanitizer target runs the small cases with ASan and UBSan.

```sh
B=$(mktemp -d)
make -j2 -C stbl/metal/cache -f ../../../tests/metal/cache/shadow_lru.mk \
    CXX=g++ BUILD_DIR="$B" test-shadow-lru test-shadow-lru-sanitize
```

To keep a complete report and check the maximum prompt length separately,
use the same build directory.

```sh
"$B/trace_tool" synth --out "$B/input.trace" --shape 40,256,8 --prefill 4096 \
    --decode 256 --seed 49 --zipf 1 --reuse 0.5
"$B/shadow_lru" --trace "$B/input.trace" --capacity 4608 --span-limit 776 > "$B/report.json"
"$B/trace_tool" synth --out "$B/long.trace" --shape 40,256,8 --prefill 32768 \
    --decode 256 --seed 1409 --zipf 1 --reuse 0.95
python3 -B tests/metal/cache/test_shadow_lru.py "$B/shadow_lru" "$B/cache_replay" "$B/trace_tool" \
    --check "$B/long.trace" --capacity 4096
```

The [driver](../../tests/metal/cache/shadow_lru.cpp) prints JSON only
after all three runs agree on the required transitions. Use the output
only after exit zero. `--window N` selects two consecutive windows of N
steps each (1–128, default 128). The span limit is in positions, before
[planner rounding](prefill-span.md). A planned capacity of zero means the
layer request fell back to chunked. The default is 776 with pipeline off,
the full expert pool and two reserved route sets.

## What the shadow records

A chunked forward acquires each layer's union once in order of first
appearance in its eight rows. All hits in that lease are protected before
any miss can evict them. After release, the LRU list consists of the newest
untouched survivors followed by the entire union in order. The lease fits
in the cache. Applying this rule from empty leaves the last C distinct
acquisitions, where C is the slot count.

For each key `layer * experts + id`, save the first occurrence in its
**last** forward. The timestamp orders occurrences by
`(position / 8, layer, position % 8, rank)` with integer division. Each
layer supplies its rows in position order. A later use within the same
tile leaves the stamp alone, even at a different rank. A duplicate ID
within one row is invalid. Absolute positions keep the tile boundaries
fixed across spans, including a partial final span. The shadow checks
every layer's position count before sorting the stamped keys and taking
the newest C in ascending order.

The trace reader validates the whole file up front. The shadow receives
one prompt row at a time and has no trace handle. The driver completes
alignment before running either decode window or the chunked control.
The [tests](../../tests/metal/cache/test_shadow_lru.py) change the second
window alone and then both windows, and compare the complete prompt
decisions, including the protection pass.

## How the cache changes

All three arms use fresh caches and the same ranked routes. The aligned
arm executes the layer schedule unmodified. The driver checks its prompt
victims, order and counts against the separate layer run. Once the last
lease drains, let R be the resident count and D the number of missing
target keys.

1. If the orders match, stop. If D is zero, skip to step 3.
2. Acquire the R − D shared keys in target order. These hits leave exactly
   the D unwanted keys at the eviction end, in their old relative order.
3. Acquire all R target keys from oldest to newest. Each miss takes an
   unwanted slot. The shared keys stay newer than every remaining unwanted
   key throughout this sweep. The final manifest must equal the target.

Each sweep splits at layer changes and at `min(experts, 8 * top_k)`.
Every batch performs one acquire, wait and release. Only one lease is live.
The driver checks READY state, key, generation and pin count while holding
the lease. It never writes an LRU list into the cache. For D > 0 the two
orders cost 2R − D lookups, D loads and D evictions. Every missing key
needs a load, so this attains the read lower bound. Lease and hit counts
can still be high. With identical membership and a different order the
cost is R hits. From a cold start a partly full cache contains every key
seen, so it cannot have a membership difference.

In `qwen4-shadow-lru` version 1, `aligned.protect` is the first sweep.
When alignment has nonzero lookups, `aligned.alignment.resident_lru` is
both the second sweep and the observed handoff. `aligned.alignment`
charges only these extra operations. `aligned.prefill` includes the
layer work. Concatenate `layer.prefill.victims` and
`aligned.alignment.victims` for the full eviction sequence. Every window
reports its own ordered victims and final LRU. The two decode windows run
without a reset. The driver requires the aligned arm to match chunked in
each window. The tests compare both controls with the unchanged LRU
policies of [cache_replay v3](prefill-retention.md) and independently
rebuild the two final orders with the Python
[victim scan](../../tests/metal/decode/prefill_cache_replay.py).

## Synthetic results

These counts came from x86-64 WSL2 on an Intel Core Ultra 9 285H with
g++ 13.3 and Python 3.12. The synthetic Qwen4-35B-A3B shape has 40 layers,
256 experts per layer and eight ranks. Each prompt has 256 continuation
steps. The 4,096-position rows use seed 49 and Zipf exponent 1. The
8,193-position rows use seed 917 and exponent 0.7. The 32,768-position
row uses seed 1409 and exponent 1. The ordered ID CRC32C values are
3073388959, 561416547, 3774991985 and 4054623400 in workload order.

The first three result columns count prefill misses. Extra loads also
count extra evictions. The last two columns give first / next 128 misses.
Chunked and aligned matched in both windows, including every victim and
the final resident order.

| Prompt | Reuse | Slots | Chunked | Layer | Aligned | Extra loads | Extra lookups | Extra leases | Chunked and aligned decode | Layer decode |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0.50 | 3840 | 176550 | 57403 | 59257 | 1854 | 5826 | 419 | 5383 / 5345 | 5973 / 5345 |
| 4096 | 0.50 | 4096 | 162976 | 57403 | 59212 | 1809 | 6383 | 479 | 5065 / 5003 | 5641 / 5003 |
| 4096 | 0.50 | 4608 | 140155 | 57403 | 59171 | 1768 | 7448 | 616 | 4402 / 4401 | 4990 / 4401 |
| 4096 | 0.95 | 3840 | 18677 | 24789 | 25618 | 829 | 6851 | 3255 | 519 / 583 | 582 / 593 |
| 4096 | 0.95 | 4096 | 17759 | 24627 | 25428 | 801 | 7391 | 3629 | 489 / 549 | 547 / 564 |
| 4096 | 0.95 | 4608 | 16029 | 22337 | 22926 | 589 | 8627 | 4480 | 435 / 486 | 476 / 508 |
| 8193 | 0.80 | 3840 | 223567 | 104584 | 106656 | 2072 | 5608 | 728 | 3434 / 3522 | 3927 / 3522 |
| 8193 | 0.80 | 4096 | 213189 | 104584 | 106670 | 2086 | 6106 | 812 | 3241 / 3316 | 3744 / 3316 |
| 8193 | 0.80 | 4608 | 187732 | 104584 | 106661 | 2077 | 7139 | 999 | 2869 / 2960 | 3366 / 2960 |
| 32768 | 0.95 | 4096 | 127653 | 197668 | 198365 | 697 | 7495 | 3793 | 492 / 518 | 535 / 534 |

Counting prefill and both decode windows, alignment added between 526 and
1,583 misses to the plain layer arm in every row. In the six rows with
reuse 0.50 or 0.80, the layer arm reached the exact chunked order by itself
within the first 128 steps. Its later misses are identical, so a longer
continuation cannot repay the reload there. In the four 0.95 rows the two
orders still differed after 256 steps.

Matching chunked can also make decode worse. The ten-position test below
has a second continuation that alternates keys 4 and 6. The layer arm
misses neither in the first window. The aligned arm has just evicted both
and misses twice, for four more reads in total.

All four 0.95 rows cost more reads than chunked. A ten-position test
shows how the handoff alone can reverse a gain. With 16 slots, layer
prefill missed 18 times and chunked missed 19 times. Alignment evicted
keys 4 and 6 to recover 5 and 7. The aligned total was 20.

The host source supplies two bytes per load and checks both block CRCs.
The report's `read_bytes` models 4,374,528 bytes per F11 slot. For the
two 4,608-slot, 4,096-position rows, alignment adds 7,734,165,504 and
2,576,596,992 modeled bytes respectively.

## Storage and refusals

For L layers and K catalog keys the running shadow requests `4 * (K + L)`
bytes for its stamps and position counters, or 41,120 bytes at this
shape. It examines every rank and sorts at most K keys once. Handoff
also requests up to `4 * K` bytes for the sort, K for duplicate checks,
`4 * C` each for the old order and protection sweep, and `12 * C` for a packed
manifest plus its decoded order. The lease batch of up to 64 expert
keys at this shape is temporary and ends before the last snapshot.
These are array payloads. They exclude allocator overhead, sort stack,
cache internals and offline evidence. The replay holds the trace, one
layer's span workspace and verification lists, including up to one
victim per rank per run. It limits the file to 32 MiB, the prompt to
32,768 positions and the shape to 40 × 256 × 8.

Use synthetic [RouteTrace v1 or v2](route-trace.md) or a v2 CPU fixture
dump carrying the synthetic flag, with no look-ahead arrays. Supply
exactly one cold call starting at position zero followed by two complete
single-step windows. The reader checks distinct ranks and CRC. The
driver checks the v2 continuation chain. Labels and IDs cannot prove
capture settings. Multiple calls, prefix restore, MTP, speculation,
prefetch, overlapping leases, concurrent cache users and preload are
outside this model. Capacity must cover two forward unions and stay
below the full catalog.

The shadow checks a whole row before recording any of it, so a refused
row leaves no stamp.
A busy, quarantined or failed cache cannot enter alignment. A failed
acquire, wait, allocation or generation check aborts the run. The host
releases any acquired lease and discards the cache, since a partial
sweep may already have evicted keys. The host tests cover a failed read
sharing a lease with a hit, stale generations, a warm cache, live pins
and quarantine.
There is no GPU submission, timeout recovery or retry in this prototype.
These checks establish cache behavior for the supplied routes only.
They establish no device timing, physical I/O, memory fit, token equality
or production policy.
