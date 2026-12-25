# Cross-check Qwen4 prefill cache order

Use [prefill_cache.py](../../tests/metal/decode/prefill_cache.py) to find
the first call where a cold engine and [offline replay](cache-sim.md#replaying-several-prefill-calls)
disagree. The diagnostic opens the model twice, dumps routes and copies
every READY key at each boundary. Keep it out of timing runs.

## Run the CPU fixture

Run from the repository root in one WSL shell. Set `CKPT` to the four-layer
Qwen4 fixture beside its converted F11 stores and `LIB` to a CPU dispatcher
library built with `STBL_DECODE_FIXTURE`, as in the
[hybrid test](prefill-hybrid.md#reproduce-the-fixture-check). The fixture and
library are local prerequisites. The test of the checker itself needs only
Python and the compiled replay.

```sh
B=$(mktemp -d)
tests=tests/metal/decode
make -j2 -C stbl/metal/cache CXX=g++ BUILD_DIR="$B" cache-replay
python3 -B "$tests/test_prefill_cache.py" --replay "$B/cache_replay"
head -n 37 "$CKPT/ids.txt" > "$B/input.ids"
python3 -B "$tests/prefill_cache.py" --ckpt "$CKPT" --lib "$LIB" --ids "$B/input.ids" --source fixture \
  --context 41 --capacity 80 --first 2 --steady 2 --schedule chunked:3,layer:33,chunked:1 \
  --arm pipeline+batch-lookup+fast-plan+span-cap=16 --out "$B/capture"
python3 -B "$tests/check_prefill_cache.py" "$B/capture" --replay "$B/cache_replay"
```

On x86-64 WSL2 with Python 3.12 and g++ 13.3, the four-layer CPU fixture
produced three `[hits, misses]` pairs, `[0, 42]`, `[36, 192]` and `[11, 5]`.
The middle call reported spans of 16, 16 and 1. The two decode windows
gave `[20, 12]` and `[21, 11]`. The checker also matched a 64-slot run with
`layer:17,chunked:1,layer:17`, `short-tail=1`, pipeline off and windows
of two and three steps. These checks cover the CPU dispatcher only.

## Choose calls and inputs

The schedule consumes the entire ID file in order. Each comma starts a
new call, even between two calls of the same kind. Use `chunked:N` for
short calls. A requested `layer:N` needs more than eight positions and
must actually run layer prefill. Pick an explicit slot count that covers
two simultaneous leases and leaves the cache smaller than the main
expert catalog. Both windows must fit after the prompt.

`--arm` sets the common [layer options](prefill-combinations.md), including
`pipeline`, `span-cap=N` and `short-tail=N`. The default is `layer` with
a 64 MiB byte budget. The replay needs the budget limit **in positions**
before the planner applies either span option. It defaults to the prompt
length for small fixtures and is required for training inputs. For a
budget-limited run, supply `--budget` in bytes and the matching
`--span-limit` in positions. The [planner table](prefill-span.md#how-the-planner-chooses-a-capacity)
gives 776 for `layer` and 1,080 for `batch-swiglu` at 64 MiB without a cap
or tail. The checker compares the resulting plan with each call's ABI
counters. It rejects a mismatched split, and the limit is part of the plan,
so correcting it takes a new capture.

`--source fixture` checks the ID file against the fixture's `ids.txt`.
The `prose` and `code` inputs require a Metal backend and the corresponding
[training mix](prefill-profile.md#run-a-session). The source can cycle.
Keep suite samples out of diagnostics. Use a new output directory each
time and keep it private because it contains input and continuation IDs.

## What the checker can establish

The [ABI](../../stbl/metal/engine/stbl_api.cpp) disables layer prefill when
`STBL_DUMP_ROUTES` is set. The control process forces chunked calls with
the exact requested lengths and writes `routes.bin`. A second process
runs the requested schedule with dumping off. Both start at position zero
with an empty cache and use greedy single steps for both decode windows.
The checker requires matching predictions and FP32 logit hashes at every
call and decode step, plus matching final session hashes. Only the control
exposes the individual ranks. Agreement tests whether those routes explain
the observed cache changes. The ABI cannot establish rank equality inside
a layer call or confirm activation of individual kernels and overlapping
leases.

Copy the whole capture directory to recheck it offline with
[check_prefill_cache.py](../../tests/metal/decode/check_prefill_cache.py).
No checkpoint or engine library is needed for this step. A capture of a
training input also needs a checkout with the same training prompts and
model registry revision.

- `plan.json` binds the IDs, model shape, slot size, settings, library and
  shader hashes, checkpoint metadata and store manifest hashes.
  `control.json` and `observed.json` record each boundary, effective slots
  and CRC mode, span counters, main and draft counters and prefetch activity.
  The supervisor writes `complete.json` after both workers exit successfully.
- The checker rebuilds [RouteTrace v2](route-trace.md#format) from the
  dump, ID stream and control predictions. It checks `ordered.trace` byte
  for byte, including provenance, rank order, token chain and CRC. For
  training inputs the trace records the model registry revision so that
  a screen can match it to the training mix. The plan digest binds the
  checkpoint metadata separately. A loose trace or a partial directory
  cannot pass. The hashes detect changes
  within a bundle. They do not authenticate its producer.
- The checker runs [cache_replay v3](prefill-retention.md) with
  `--boundary-tails 1` to obtain ordered victims and the matched chunked
  control. It compares only each run's unchanged LRU policy. An independent
  Python scan reconstructs leases, victims and the resident order through
  both decode windows. The ABI exposes boundary snapshots and counters.
  The victim sequence between snapshots comes from the two replays.
- `ready_mru` preserves the packed `stbl_cache_keys` order, newest first.
  The checker reverses it and converts each key to
  `layer * experts + expert` for comparison, oldest first. For example,
  `observed.steady@39.after.resident_lru[0]` identifies the next eviction
  candidate after the steady window starting at position 39. At each
  boundary the checker compares MTP and prefetch activity first, then the
  resident keys, then the counters.

A successful check prints `cache_agreement` with the observed counts and
build and trace hashes. Missing evidence, unexpected MTP or prefetch,
preload, prefix or reset histories, and the first disagreement cause a
nonzero exit. A capture alone gives no verdict. This diagnostic makes no
speed, physical I/O or default policy decision.
