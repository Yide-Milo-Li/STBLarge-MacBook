# Screening Qwen4 hybrid prefill tails offline

[hybrid_screen.py](../../tests/metal/cache/hybrid_screen.py) asks whether a
prefill schedule causes more expert misses than a single forced chunked
call on the same ordered routes. It uses
[cache_replay v2](cache-sim.md#replaying-several-prefill-calls) and the
[hybrid experiment's schedules](prefill-hybrid-abba.md). A single extra
miss in **either** of two consecutive 128-step decode windows vetoes that
candidate for the supplied traces and capacities. The report keeps
prefill costs separate. There is no timing estimate or automatic choice.

## Run the synthetic screen

Run these commands in one Bash shell from the repository root on Linux
or WSL. Keep the temporary directory for the traces, binaries and reports.
The stock replay and trace generator need a C++17 compiler. The synthetic
screen uses Python 3.12 and the standard library.

```bash
B=$(mktemp -d)
make -j2 -C stbl/metal/cache CXX=g++ BUILD_DIR="$B" cache-replay "$B/trace_tool"
for n in 4096 8192 16384 32768; do
    "$B/trace_tool" synth --out "$B/$n.trace" --shape 40,256,8 --prefill "$n" --decode 256 --seed 49
done
/usr/bin/time -v python3 -B tests/metal/cache/hybrid_screen.py --replay "$B/cache_replay" \
    --trace synthetic="$B/4096.trace" --trace synthetic="$B/8192.trace" \
    --trace synthetic="$B/16384.trace" --trace synthetic="$B/32768.trace" --json "$B/screen.json"
python3 -B tests/metal/cache/test_hybrid_screen.py "$B/cache_replay" "$B/trace_tool"
```

The default screen crosses 3,840, 4,096 and 4,608 slots with pipeline
off and on, at a span limit of 776 positions. The limit is the documented
[64 MiB split layout example](prefill-span.md). Set `--span-limit` to the
layout's position limit **before** the cap and tail target. Each screen
holds that limit fixed. If activating the planner changes the storage
allowance, verify both limits separately before comparing byte budgets.
Traces alone cannot determine a byte budget, CRC policy or cache size.
A 32,768-token prompt needs 256 more positions for these decode windows.

To isolate span changes for one trace, run a smaller screen with new
output. Zero leaves the cap off. At this limit, 783 and zero give
identical spans. With a 512 cap, a 64-position target changes the layer
plan from eight spans of 512 to eight of 504 and one of 64.

```bash
python3 -B tests/metal/cache/hybrid_screen.py --replay "$B/cache_replay" \
    --trace synthetic="$B/4096.trace" --capacities 4608 --span-caps 0,512,783 \
    --tails 64,128 --pipeline off --json "$B/caps.json"
```

## Inputs and limits

Repeat `--trace SOURCE=FILE` to include several workloads in one veto.
Use only the following [RouteTrace](route-trace.md#format) sources.

- `synthetic` requires the synthetic flag and synthetic model and workload
  labels. Use the generator above. A v2 synthetic sample must be empty
  or named `synthetic`.
- `prose` and `code` require v2 input with tokens and `--ckpt` pointing
  to the matching Qwen4 checkpoint. The script uses the project's
  `tokenizers` dependency and checks the model revision and every prompt
  ID against the ordered [training mix](../../tests/metal/decode/prefill_cases.py).
  It skips the reserved training keys and refuses a header label that
  contains `synthetic`, `simulated`, `mock`, `fixture` or `fake`, even if
  the synthetic flag is clear. Never feed suite samples to a screen.

Use a fresh prompt starting at zero, 40 main layers, 256 experts and
top-8 routes. A trace needs 9–32,768 prompt records, 256–32,768 decode
records and at least one eligible hybrid split. The first 256 decode
records must follow the prompt in order. The replay validates the entire
trace, including unused records and the v2 token chain. Neither file
hashes nor labels prove capture provenance. Record the capture settings
and use ordinary single-step continuations without drafts or restores.

`--tails`, `--capacities` and `--span-caps` take distinct comma-separated
decimal integers. Capacities must come from the default list. Tails are
positive uint32 counts. A split span must fit at least two eight-position
tiles, so use 16 or more for limits and active caps. A run accepts up to
16 traces, 16 tails and eight caps. `--pipeline` takes `off`, `on` or
`both`. The replay uses a 256-slot layer pool and two reserved route
sets. Its 64-expert acquisition limit applies in both pipeline modes.

The script snapshots one trace at a time in a private temporary directory.
It checks and strips unused look-ahead arrays one record at a time,
validating both the original CRC and the compact replay input. It checks
the ordered ID CRC against every replay, hashes the consumed routes
separately, and refuses duplicates. It reduces one v2 report at a time
before moving to the next schedule. Each child has a 300-second timeout
and its JSON must fit in 8 MiB. A failed replay, malformed input or
existing output path exits nonzero. Exit zero means that the screen
completed, including when every candidate failed.

Traces from `decode --trace` carry look-ahead scores. On the host below,
checking and stripping one score array took 17 s for 4,096 + 256
records. That time grows with the record count.

## Read the report

Each trace has its own SHA-256, ID CRC32C, skipped schedules and
`scenarios`. A scenario fixes capacity, cap and requested pipeline.
`pieces` records the actual mode, span capacity, last span, lease width,
pipeline, prefill counts and a digest of the ordered resident keys
(little-endian uint32). For chunked calls the capacity is zero and the
last span is the final forward of up to eight positions.

| Arm | What it isolates |
| --- | --- |
| `chunked` | One forced chunked call, the baseline for every veto. |
| `layer` | One layer call at the chosen limit and cap. |
| `split-layer:T` | Two layer calls of N − T and T positions. Compare with `layer` to see what splitting changes. Both calls must exceed eight positions. |
| `hybrid:T` | The same layer prefix followed by exactly T chunked positions. Compare with `split-layer:T` for the suffix alone. At T = 8 that control is unavailable, so the comparison with `layer` includes the split. |
| `split-chunked:T` | A second chunked control when the split restarts a partial tile. At a tile boundary the full chunked call already has the same route order. |
| `short-tail:T` | One layer call with a requested final span of at most T. An unmet target or unchanged span plan cannot survive as a distinct candidate. |

Read `prefill`, `first_decode` and `steady_decode` separately. Each
`vs_*` delta is arm minus control. `read_bytes` charges 4,374,528 bytes
per miss. The screen only accepts production LRU from the scheduled
replay. It never applies the hypothetical
[boundary recency pass](prefill-retention.md). The cache starts empty
and carries through both calls and both decode windows without a reset.

Each entry in `candidates` fixes arm, cap and pipeline. Its `failures`
list gives the zero-based trace index, capacity and reasons for every
veto. `survives` covers only the supplied traces and capacities.

`missing_prompt_lengths` lists the absent default lengths separately for
`synthetic`, `prose` and `code`, since one workload's lengths say nothing
about another's. `partial_matrix` is true if a supplied source lacks a
default length or the run lacks a default capacity. The last line on
stdout then says so too. Check these fields and `missing_tails` before
interpreting a subset. The screen always reports `recommendation: null`
and `default_qualified: false`.

```bash
python3 -B - "$B/screen.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    report = json.load(f)
for c in report["candidates"]:
    print(c["arm"], c["pipeline"], "failures", c["failures"])
for trace in report["traces"]:
    for s in trace["scenarios"]:
        for arm, run in s["arms"].items():
            print(trace["trace"]["prefill_records"], s["capacity"], s["span_cap"], s["pipeline"], arm,
                  *[(run[w]["misses"], run[w]["lookups"], run[w]["read_bytes"])
                    for w in ("prefill", "first_decode", "steady_decode")])
PY
```

## What the synthetic runs showed

On x86-64 WSL2 with an Intel Core Ultra 9 285H, g++ 13.3 and Python 3.12,
the Qwen4-35B-A3B shape and seed 49 above gave ID CRC32C values
3073388959, 421911757, 2395901074 and 3266456808 in increasing prompt
length order. Only `hybrid:128` matched chunked misses in both decode
windows across all lengths and capacities with either pipeline setting.
At 4,608 slots `hybrid:64` missed 2, 20, 5 and 8 more times in the
first window. Matching chunked at the other two capacities did not
cancel any of those failures.

For the 4,096-position prompt at 4,608 slots with pipeline off, the
split alone added 3,582 prefill misses to the layer call. Switching the
second call to chunked recovered 1,489 of those misses and added 11,389
lookups against the split-layer control.

| Arm | Prefill lookups | Prefill misses | First 128 misses | Next 128 misses |
| --- | ---: | ---: | ---: | ---: |
| `chunked` | 557,285 | 140,155 | 4,402 | 4,401 |
| `layer` | 57,403 | 57,403 | 4,990 | 4,401 |
| `split-layer:128` | 60,985 | 60,985 | 4,775 | 4,401 |
| `hybrid:128` | 72,374 | 59,496 | 4,402 | 4,401 |

The [tests](../../tests/metal/cache/test_hybrid_screen.py) also repeat
the final prompt route throughout the first decode window. At T = 8 both
arms then miss zero times in that window, but the next 128 steps veto
the hybrid at all three capacities, with 284, 311 and 340 extra misses
in increasing capacity order.

These results cover synthetic routes. The tests use a stub for the
training tokenizer. Replay omits MTP traffic and verification, prefetch,
load failures, physical I/O, additional projections and call overhead.
It cannot establish latency, memory fit, output equality or a device
default. Those require separate [native comparisons](prefill-hybrid-abba.md).
