# Testing a pilot-based hybrid prefill rule

The [adaptive screen](../../tests/metal/cache/hybrid_adaptive.py) rejected
the rule below. A prompt can cover the cache several times early on,
then use just one route per layer near the end. The same pilot led to a
first-window regression on one continuation and a steady-window
regression on another. Keep chunked prefill as the control.

## Decision at position 512

Start with an empty cache. Run the first 512 prompt positions through
chunked prefill. During this call, mark each routed key
`layer * 256 + expert` in a separate set for each consecutive block of
128 positions. An implementation could use four 10,240-bit maps.
At the end of the call, before any layer pass, take these steps.

1. Count distinct keys in each block. Repeat with the union of each
   adjacent, nonoverlapping pair of blocks, then all four blocks.
2. Try 128, 256 and 512 in order. Choose the first size T for which
   **every** block of that size covered at least the cache's slot count.
   If none qualifies, feed all remaining positions through chunked prefill.
3. For a prompt of known length N, set S to `T + N % 8`. Run
   `N - 512 - S` positions through layer prefill, then S through chunked
   prefill. The suffix starts at the same eight-position tile boundary
   as in the full chunked call. The screen runs every T, so it refuses
   prompts under 1,040 positions, where T = 512 leaves no layer call.

The idea is to displace old residents with a common sequence of chunked
acquisitions. The pilot can only estimate how many different keys the
suffix will touch. The rule commits once. It cannot revisit the choice
after seeing a layer pass, the suffix, or either decode window.

The screen checks the input file separately. It gives the observer
exactly 512 records and uses only their ranked IDs. The selector takes
the seven counts and the slot count. It sees no generator settings,
labels, timestamps, scores, later routes or replay results. The
[tests](../../tests/metal/cache/test_hybrid_adaptive.py) replace routes
starting at position 512, change a generator label and change the
continuation while holding prefill fixed.

## Reproduce the screen

Run in one Bash shell from the repository root on Linux or WSL with
Python 3.12 and a C++17 compiler. The tool generates all inputs with
[trace_tool](route-trace.md#synthetic-traces). It takes no captures,
suite samples or held-out prompts.

```bash
B=$(mktemp -d)
make -j2 -C stbl/metal/cache CXX=g++ BUILD_DIR="$B" cache-replay "$B/trace_tool"
python3 -B tests/metal/cache/hybrid_adaptive.py --replay "$B/cache_replay" \
    --trace-tool "$B/trace_tool" --jobs 4 --json "$B/adaptive.json"
python3 -B tests/metal/cache/test_hybrid_adaptive.py "$B/cache_replay" "$B/trace_tool"
```

The fixed matrix contains 30 synthetic traces. Each uses the
Qwen4-35B-A3B shape of 40 layers, 256 experts and eight ranks, followed
by 256 decode records. Each trace runs at 3,840, 4,096 and 4,608 slots.
The layer span limit is 776, with no cap, short-tail target or pipeline.

| Cases | Prompt positions | Seeds | Zipf exponent | Reuse |
| --- | --- | --- | --- | --- |
| Reproduction | 4,096 | 49, 50, 51 | 1 | Each seed at 0.5, 0.85, 0.95 |
| Additional seeds | 4,096, 8,192, 16,384, 32,768 | 13007, 25013, 49157 | 1 | 0.5, 0.85, 0.95 respectively at each length |
| Skew | 4,096 | 13007 | 0, 0.5, 1.5, 2 | 0.5 |
| Partial tiles | 4,097, 8,191, 8,193 | 13007, 25013, 49157 respectively | 1 | 0.5, 0.85, 1 respectively |
| Two changes of workload | 4,096 | 49 | 1 | 0.5 before editing the routes as described below |

`--jobs` accepts 1 to 4 workers and defaults to 1. Reports keep the
matrix order. The screen compares the settings recorded in each generated
file with its case. It checks input dimensions, CRCs, replay schedules
and counts through the [existing screen](prefill-hybrid-screen.md).
It rejects missing or duplicate cases, repeated consumed routes,
incomplete comparisons, changed binaries and an existing output path.
Exit zero means the simulation completed. Read the vetoes even on success.

The cases are not independent samples. A seed fixes how popular each
expert is in each layer, so traces that share a seed share that order.
Each additional seed runs at one reuse value, so the matrix cannot
separate the two effects.

## Read a comparison

Each scenario starts the following schedules independently from empty
on exactly the same trace and capacity. C means chunked and L means
layer. Calls share the live cache within each schedule.

| Arm | Calls in order |
| --- | --- |
| `chunked` | C(N) |
| `layer` | L(N) |
| `hybrid:T` | L(N − T), C(T), including unaligned cuts |
| `pilot-chunked` | C(512), C(N − 512) |
| `pilot-layer` | C(512), L(N − 512) |
| `pilot-hybrid:T` | C(512), L(N − 512 − S), C(S) |

All three T values run with and without the pilot. `decision.admitted`
records whether the rule chose a layer pass. `decision.arm` identifies
the actual replay in `arms`, including the pilot even on fallback.
All pilot arms must agree on its counters and ordered resident digest.
The screen also checks that the aligned fallback matches full chunked
in all three windows and at the final prefill cache boundary.

`pieces` gives the individual calls. `prefill` includes all calls.
Each `vs_*` field subtracts the named control. Read the two
`vs_pilot_*` deltas for comparisons after the same pilot.
One additional miss against **full chunked** in either consecutive
128-step window vetoes that candidate across the matrix. The screen
keeps each failing trace index, capacity, arm and window in
`candidates`. It never sums differences across cases or windows.

Print the zero-based trace index, slots, choice, total prefill misses
and the two decode miss deltas against full chunked.

```bash
python3 - "$B/adaptive.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    report = json.load(f)
for i, trace in enumerate(report["traces"]):
    for row in trace["scenarios"]:
        name = row["decision"]["arm"]
        run = row["arms"][name]
        print(i, row["capacity"], name, run["prefill"]["misses"],
              run["vs_chunked"]["first_decode"]["misses"],
              run["vs_chunked"]["steady_decode"]["misses"])
PY
```

## Results on synthetic routes

On x86-64 WSL2 with an Intel Core Ultra 9 285H, g++ 13.3 and Python
3.12.3, the 4,096-position seed 49 cases at 4,608 slots gave the
following counts. The last two columns are absolute misses.

| Reuse | Arm | Prefill lookups | Prefill misses | First 128 | Next 128 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.5 | chunked | 557,285 | 140,155 | 4,402 | 4,401 |
| 0.5 | layer | 57,403 | 57,403 | 4,990 | 4,401 |
| 0.5 | hybrid:128 | 72,374 | 59,496 | 4,402 | 4,401 |
| 0.5 | pilot-layer | 118,941 | 67,492 | 5,166 | 4,401 |
| 0.5 | selected pilot-hybrid:128 | 135,823 | 72,103 | 4,402 | 4,401 |
| 0.85 | chunked | 298,564 | 43,183 | 1,283 | 1,345 |
| 0.85 | layer | 42,808 | 42,359 | 1,346 | 1,374 |
| 0.85 | hybrid:128 | 50,378 | 41,546 | 1,320 | 1,345 |
| 0.85 | pilot-layer | 74,533 | 42,822 | 1,631 | 1,413 |
| 0.85 | selected pilot-hybrid:256 | 91,141 | 42,947 | 1,283 | 1,345 |
| 0.95 | chunked | 211,620 | 16,029 | 435 | 486 |
| 0.95 | layer | 25,761 | 22,337 | 476 | 508 |
| 0.95 | hybrid:128 | 31,424 | 22,386 | 476 | 508 |
| 0.95 | pilot-layer | 48,953 | 20,371 | 436 | 491 |
| 0.95 | selected pilot-chunked | 211,620 | 16,029 | 435 | 486 |

The three pilots incurred 19,381, 7,181 and 3,741 misses respectively.
At reuse 0.85 the two 256-position blocks covered 4,614 and 4,701 keys.
At 0.95 even the entire pilot covered only 3,741.

Across 90 trace and capacity pairs, the selector chose 128, 256 and 512
in 36, 24 and 5 cases respectively and continued chunked in 25. All six
fixed variants and the adaptive rule had vetoes. Even a decode tie can
cost more prefill reads. With Zipf exponent 2 and seed 13007 the selected
512 tail added 6,661 prefill misses at 3,840 slots and 7,514 at 4,096.

### Two continuations with the same decision

The screen copies the final prompt route to the last 512 prompt
positions in traces 28 and 29. In trace 29 it also copies that route to
the first 128 decode positions. All other routes match trace 0.
Both pilots still select 128 at every capacity. These are all six
adaptive vetoes. Each cell gives the first and steady miss deltas
against full chunked.

| Trace | 3,840 slots | 4,096 slots | 4,608 slots |
| --- | ---: | ---: | ---: |
| 28, frozen tail | +608 / 0 | +635 / 0 | +707 / 0 |
| 29, frozen tail and first window | 0 / +611 | 0 / +644 | 0 / +713 |

At 4,608 slots both traces incurred 58,241 prefill misses with the rule
and 122,985 with chunked. In trace 29, repeating the final route left
other residents untouched. The different cache states still affected
misses after 128 decode steps. The prefill saving cannot offset that
regression.

### Generated routes near the threshold

The rule can also fail on unedited routes. The
[tests](../../tests/metal/cache/test_hybrid_adaptive.py) keep two
4,096-position cases from a separate search. Both miss once more than
full chunked in the first window at 4,608 slots and match it in the
second.

| Seed | Zipf exponent | Reuse | Choice | Fewest keys in a pilot block | Keys in the last T positions |
| --- | --- | --- | --- | ---: | ---: |
| 1008 | 1 | 0.7 | `pilot-hybrid:128` | 4,610 | 4,578 |
| 1011 | 0 | 0.93 | `pilot-hybrid:256` | 4,637 | 4,557 |

The search crossed seeds 1001 through 1012 with reuse 0.6, 0.65, 0.7,
0.75, 0.8, 0.83, 0.85, 0.87 and 0.9 at Zipf exponent 1, with 0.5 and 0.7
at 1.5, and with 0.9, 0.93 and 0.95 at 0. The other 502 of its 504 trace
and capacity pairs had no veto. These cases stay out of the fixed matrix
because the search picked them for their result.

This uses production LRU in [scheduled replay v2](cache-sim.md#replaying-several-prefill-calls).
Read bytes charge 4,374,528 bytes per miss. The replay omits physical
I/O, route observation overhead, extra projections and call overhead,
MTP, prefetch and failures. It cannot qualify output parity, latency,
memory fit or a device default. Those require separate
[native comparisons](prefill-hybrid-abba.md).
