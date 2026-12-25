# Qwen4 expert retention at the end of prefill

The offline [cache replay](../../stbl/models/qwen4_moe/metal/reference/cache_replay.cpp)
can isolate the effect of eviction order on decode. Give it a
[call schedule](cache-sim.md#replaying-several-prefill-calls) and
`--boundary-tails T,...`. It runs the complete prompt under the production
LRU rule, then copies the resulting cache for each comparison. The engine
and its cache have no such option.

## What changes at the boundary

For each T, visit the final T prompt positions in increasing order, then
layers and ranks in increasing order within each position. Move each
resident key to the most recently used end. Skip absent keys, even if the
last prompt position used them. This leaves untouched residents first in
their original LRU order, followed by the rest in order of last logical
use. The pass changes no membership and issues no reads. Both decode
windows then use ordinary single-step LRU without a reset.

T counts positions across the entire prompt, including across calls. The
replay applies the rule once, after the last lease drains. It consults no
decode routes or look-ahead scores for this decision. The older `recency`
rule changes eviction choices *during* prefill and can leave different keys
resident. The planner's `--short-tail` changes span lengths independently.

Supply distinct positive decimal T values up to the prompt length.
`--boundary-tails` requires `--schedule` and selects `qwen4-cache-replay`
version 3. Omitting the option keeps the
[version 1 and 2 reports](cache-sim.md#qwen4-layer-wise-prefill-and-decode).

## Run a matched comparison

Run from the repository root in one Linux or WSL shell. This example uses
synthetic Qwen4-35B-A3B dimensions and writes to a fresh directory.

```sh
B=$(mktemp -d)
make -j2 -C stbl/metal/cache CXX=g++ BUILD_DIR="$B" cache-replay "$B/trace_tool"
"$B/trace_tool" synth --out "$B/input.trace" --shape 40,256,8 --prefill 4096 --decode 256 --seed 49
"$B/cache_replay" --trace "$B/input.trace" --schedule layer:4096 --spans 776 --pipeline off \
    --capacities 4096,4608,5120 --boundary-tails 1,8,16,32,64,128 --json "$B/retention.json"
```

At each capacity the first run, `chunked_control`, uses eight-position
forwards with a fresh tile at each call boundary. It keeps every call's
length, including any partial tile, and ignores layer limits and pipeline
settings. The remaining `schedule` runs use the requested calls, one run per
span limit and pipeline setting. For mixed calls such as
`--schedule layer:4087,chunked:9`, the control uses `chunked:4087,chunked:9`.
Compare within the same trace and capacity.

- A run's `retention` and `production_retention` describe prefill. All
  policies in that run share its `prefill` counters and `pieces`. Each
  piece lists its effective plan, prefill counters and resident order
  before any boundary adjustment.
- In `policies`, `lru` with `tail_positions: 0` is the unchanged control.
  Each `schedule` also has one `boundary_recency` entry per T, in argument
  order. Only these entries have `production_retention: false`.
  `resident_lru` lists keys from oldest to newest at decode entry.
  Each key is `layer * experts + id`.
- `vs_lru` compares that order with the same run's LRU. `vs_chunked` uses
  the matching chunked control. `common`, `run_only` and `control_only`
  count keys. `common_positions_changed` counts unequal list positions
  after filtering both orders to shared keys. Both exclusive counts must
  be zero against the run's own LRU.
- Concatenate `pieces[].prefill.victims` in call order for the shared prompt
  eviction sequence. Each policy has separate `first_decode.victims` and
  `steady_decode.victims`. They list actual victims in eviction order,
  including repeats. An initially empty slot has no victim. Each window
  reports `layers` in layer order, with lookups and misses. Multiply
  misses by `slot_bytes` for modeled read bytes.

The default decode windows are consecutive groups of 128 steps. Use
`--first` and `--steady` to set their lengths. The tool streams the report
and keeps victim lists for one prompt piece or the two decode windows in
memory. Use the file only after a successful exit.

```sh
python3 - "$B/retention.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    report = json.load(f)
assert report["schema"] == "qwen4-cache-replay" and report["version"] == 3
print("slots mode T changed prefill first steady (misses, read_bytes)")
for run in report["runs"]:
    for p in run["policies"]:
        windows = run["prefill"], p["first_decode"], p["steady_decode"]
        print(run["capacity"], run["mode"], p["tail_positions"],
              p["vs_lru"]["common_positions_changed"],
              *[(w["misses"], w["read_bytes"]) for w in windows])
PY
```

## Synthetic example

On x86-64 WSL2 (Intel Core Ultra 9 285H, g++ 13.3, Python 3.12), the
example above produced route ID CRC32C 3073388959. The layer call used
five spans of 776 positions and one of 216. Counts below are misses.
All T values shared the layer prefill counts. The three T columns show
the first 128 decode steps after reordering the layer cache.

| Slots | Prefill, chunked / layer | First 128, chunked | First 128, layer LRU | T=8 | T=32 | T=128 | Next 128, all |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 162976 / 57403 | 5065 | 5641 | 5598 | 5526 | 5473 | 5003 |
| 4608 | 140155 / 57403 | 4402 | 4990 | 4928 | 4880 | 4797 | 4401 |
| 5120 | 122415 / 57403 | 3840 | 4385 | 4328 | 4278 | 4204 | 3846 |

At 4,608 slots, the layer pass held 1,768 keys absent from the chunked
control. T=128 changed 4,607 LRU positions and left that membership gap
intact. It saved 193 misses (844,283,904 modeled bytes) in the first
window against layer LRU and still missed 395 more times than chunked.
Compared with layer LRU, layer 16 had 58 fewer misses and layer 39 had
28 more, counting layers from zero.

## Scope and checks

Use a complete prompt starting at position zero and main-model steps in a
[RouteTrace v1 or v2](route-trace.md#format). Call boundaries come from
the command line. The trace cannot verify them or establish whether MTP
was enabled. The replay assumes successful loads, an empty cache, no
prefix restore, no MTP draft traffic or speculative verification, and no
prefetch. It counts first uses even when the full catalog would fit at
open. These synthetic counts establish no device timing, physical I/O,
memory fit or choice of production policy.

The [tests](../../tests/metal/cache/test_cache_replay.py) compare the
ordered victims with a Python scan and an independent stable sort of
resident keys. They also change later routes, check mixed calls and match
the unchanged controls against versions 1 and 2.

```sh
make -j2 -C stbl/metal/cache CXX=g++ BUILD_DIR="$B" test-cache-replay test-cache-replay-sanitize
```
