# Expert cache simulator (Phase 3.3)

The simulator replays a [route trace](route-trace.md) through an expert cache of
a given size and reports what the cache would read from the SSD. It models which
experts the cache holds when each layer routes. It does not model time. The code
is in `stbl/metal/cache/`: [`cache_sim.h`](../../stbl/metal/cache/cache_sim.h)
has the model and `cache_sim_tool.cpp` the command line.

## The model

A cache key is (layer, expert) over the main MoE layers. The replay starts cold
at the first decode record and walks each token's layers in order. At layer L:

1. The prefetches issued for L settle. A routed one is a prefetch hit. An
   unrouted one is wasted and moves to the least recently used end, as the CUDA
   engine's `STBL_PF_DEMOTE` (on by default) moves it. Several move in the
   order they were issued, so the last one ends least recently used. The engine
   moves them in its job map's order, which is not specified.
2. Every routed expert already cached is a hit. It moves to the most recently
   used end and is pinned until the layer ends.
3. Under `tail` only, the routed experts' use counts grow.
4. Every routed expert not cached is a demand miss. It is read on the critical
   path, in rank order. As the CUDA engine's `expert()` does, each hit moves to
   the most recently used end again in its turn among the misses, so the
   layer's routes end there in rank order, the last rank most recent. Moving
   the hits only once, before the misses, would leave a miss more recent than
   a later-ranked hit and change which of them is evicted first.
5. Unless L is the last layer, the prefetch mode's guesses for L+1 are read.
   Each one takes a slot by the same eviction rule and stays in flight until
   L+1 routes. No prefetch crosses into the next token.

Eviction never takes a pinned, held or in-flight slot. A prefetch issued while L runs
is taken to have landed when L+1 routes.

**The prompt.** A trace's prefill records are the prompt's positions. By default
the replay skips them. The Metal engine feeds a prompt through the same cache,
so its cache is not empty at the first decode record. `run` and `sweep` replay
the prompt one position at a time, as the captures of the Metal decoder fed it.
Since `b463f62` the engine library's `stbl_prefill` takes up to eight positions
a forward, which [`forwards`](#forwards-and-drafts) models. `--prefill` chooses:

| `--prefill` | The prefill records |
|---|---|
| `skip` | Are not replayed. The cache is empty at the first decode record. |
| `warm` | Are replayed first, each like a decode record, and not counted. The warm-up follows them. |
| `count` | Are replayed and counted. The warm-up is taken from the trace's first record. |

`--prefill count --warmup 0` counts every lookup of a capture run of the Metal
decoder from an empty cache, so its misses and evictions can be compared with
the run's own. The tail policy's switch to its long parameters counts from the
first position replayed.

| Policy | Evicts |
|---|---|
| `lru` | The least recently used slot. |
| `tail` | The CUDA engine's tail scan (`core/evict_scan.cu`, `take_slot`'s loop), condition for condition. Starting from the least recently used end, it takes the lowest decayed use count among the first `tail` evictable slots. Ties go to the less recently used slot, and the scan stops at a count of 0. A use at position p adds exp((p − p0) / time constant); unrouted experts add nothing, since `STBL_HEAT_SOFT` is not modeled. After `long_after` decode positions it switches to the long tail and the long time constant, as `STBL_EVICT_LONG` does. The defaults derive from the shape as `core/knobs.cu` derives them: 640 and 2,560 for 40 × 256, with time constants 128 and 256 and a switch after 1,024 positions. |
| `belady` | The slot whose next use is farthest away. Slots never used again go first, and ties go to the less recently used. This is optimal for the demand reads of the whole replay. With no prefetch it bounds every policy when the counts start at the first record replayed (`--warmup 0` with `--prefill skip` or `count`). After a warm-up another policy can miss less in the counted part. With a prefetch mode it is a reference, not a bound. |

| Prefetch mode | Guess for L+1 while L runs |
|---|---|
| `none` | Nothing. |
| `oracle` | The token's true routes of L+1. |
| `lookahead:N` | The top N of the trace's L+1 look-ahead scores plus the router bias (`lookahead_top`). This is the guess that `STBL_PREFETCH` (28 for Qwen4) reads. |
| `previous` | The previous record's routes of L+1. |

Every mode guesses within the token, as the engine's look-ahead does, so
nothing prefetches layer 0: its misses are demand reads in every mode, the
oracle included. Its cached experts still hit.

**Held guesses.** By default, the guessed experts that are already cached are
held until L+1 routes, so that a later guess in the same round cannot evict
them. The CUDA engine's `issue()` does not hold them. With an oracle, that lets
a round evict an expert that the next layer then reads on demand.
`--evict-guesses` reproduces the engine's behavior in a run or a whole sweep, so
the two can be compared.

**Not modeled:**

- Read timing and queueing.
- `STBL_HEAT_SOFT`'s counts for unrouted experts. The trace does not hold the
  layer's own router scores. The engine turns it on by default: an unrouted
  expert at rank r from top-k + 1 to 2 × top-k (9 to 16 for Qwen4) adds
  0.5^(r − top-k) uses. The `tail` counts are therefore the engine's with
  `STBL_HEAT_SOFT=0`, not its defaults.
- The stall-time guess (`STBL_SPEC_*`).
- The L+2 prefetch (`STBL_PREFETCH2`).
- The nursery.
- Forwards of several positions, in `run` and `sweep`. `forwards` models them
  for LRU without prefetch.

**Agreement with `trace_tool stats`.** With top-1 routes, a demand-only `lru`
cache of C slots hits exactly the accesses whose reuse distance is below C. With
more than one expert per route it hits at least that many. A layer touches all
of its cached routes before it reads its misses, so one rank's miss cannot evict
another rank's hit.

The `tail` counts use `std::exp`. Another C library can round one differently
and, in a rare near-tie, change a pick.

## Running

```sh
make -C stbl/metal/cache tools
S=stbl/build/metal/cache/cache_sim
$S run --trace chat.trace --capacity 6857 --policy tail --prefetch lookahead:28
$S sweep --trace chat.trace --json chat-sim.json
```

`sweep` runs every policy, prefetch mode and capacity, by default:

- Capacities 4,000 to 8,000 in steps of 500, plus 6,857.
- The modes `none`, `oracle`, `previous`, and `lookahead:8`, `:16` and `:28`.
  The look-ahead modes run only when the trace holds L+1 scores.

The runs are spread over threads, and the report does not depend on the thread
count. Both commands replay 200 decode tokens before they start counting, as the
Phase 3 replay warms its cache (`--warmup N`).

Other options, taken by both commands:

- `--prefill skip|warm|count` replays the prompt's records (above).
- `--limit N` replays only the first N decode records, after every prefill
  record. A capture that ran on past the end of its reply can be cut there.
- `--slot-bytes N` sets the bytes of one read, for a store of another format.
  The default is a Qwen4-35B-A3B F11 slot, 4,374,528.
- `--tail T,TC,G,LT,LTC` sets the tail parameters.
- `--keep-wrong` turns the demotion off.
- `--evict-guesses` stops holding cached guesses.

### Forwards and drafts

```sh
$S forwards --trace chat.trace --capacities 5120,6144 --json chat-forwards.json
$S drafts --trace rounds.trace --capacity 5120
```

`forwards` replays the trace in windows of 1 to 8 positions at each capacity,
under LRU and without prefetch. A window stands for one forward. Each layer
acquires the experts its positions route once, in first-use order. The prompt's
records run first in windows of the same width and are not counted, and no
window holds both prompt and decode records. The report has one entry per
capacity and width:

| Field | Meaning |
|---|---|
| `windows` | The forwards counted. |
| `pairs` | The (position, rank) pairs of every layer. |
| `unique` | The experts acquired, summed over windows and layers. |
| `peak` | The most experts one layer acquired in one window. |
| `misses` | The acquired experts that were not cached. |

`drafts` replays a route file of the host decode (`host_decode --draft N --routes FILE`,
[format](phase5-host.md#p53-on-the-host)) through one LRU cache that starts
empty. The main and the draft layers share it. The report counts the hits and
misses of each. It leaves out hints.

Neither takes the options above. Without `--json` they print their report.

### Qwen4 layer-wise prefill and decode

The standalone [cache_replay](../../stbl/models/qwen4_moe/metal/reference/cache_replay.cpp)
compares prompt schedules and retention rules on the same ordered routes.
Run it on Linux or WSL without weights or a GPU.

To isolate eviction order at the start of decode, use
[`--boundary-tails` with a call schedule](prefill-retention.md). This
offline experiment reorders only the experts still resident after prefill
and compares both decode windows with the original LRU and chunked controls.

```sh
make -j2 -C stbl/metal/cache tools cache-replay
B=stbl/build/metal/cache
$B/trace_tool synth --out example.trace --shape 40,256,8 --prefill 4096 --decode 256 --seed 49
$B/cache_replay --trace example.trace --capacities 4096,4608,5120 --spans 776,1080 --json example.json
make -j2 -C stbl/metal/cache test-cache-replay test-cache-replay-sanitize
```

**Input.** Supply one [RouteTrace v1 or v2](route-trace.md#format) starting
at position zero. The header separates the complete prompt from its
continuation. The default sweep needs at least nine prompt positions.
An explicit schedule accepts one or more. Each record gives the ranked
IDs of every main layer. The reader checks positions, kinds, IDs and CRC. With v2 tokens,
each decode input must match the preceding prediction, including the first.
The tool cannot infer MTP, prefix restores or call boundaries from these IDs.
Use a single fresh prompt and ordinary main-model steps. The report assumes
no MTP, prefetch or other cache users and ignores any look-ahead scores.
Histograms and draft logs cannot supply this sequence.

**Default sweep.** Each capacity gets a cold decode control, a one-position
prompt control and the eight-position chunked control. Chunked forwards
acquire the union in first-use order. The [layer pass](device-prefill.md)
visits all layers in each span, including a short final span. For each
layer it schedules residents first, then misses. Within each set it sorts
by decreasing use count and ascending ID. A lease protects all hits before
admitting misses. LRU follows acquisition order.

The example shows the default slot and span lists. Use measured span caps
in positions. A cap above the prompt length clips to it. A split cap must
be a multiple of eight above eight. Each slot count must fit the main
catalog and cover `--pinned-routes` (default 2) times the acquisition
limit `min(experts, 8 * top_k)`. With drafts off, the engine loads the
whole catalog at open when the slots hold it and then never misses. At that
size the replay still starts empty and counts each expert's first use as a
miss.

The layer pool (`--pool`) defaults to all experts in one layer.
`--pipeline off|on|both` defaults to both. Sequential leases can use the
pool up to the acquisition limit. Overlap halves the pool per lease,
rounding down, and acquires the next batch before releasing the current
one. A single route set or pool slot forces sequential execution.

**Retention.** Each layer schedule runs four times from empty. Only `lru`
models the current cache. The other runs change which unpinned key to evict
as each group is acquired. `recency` keeps the latest logical uses by
(position, layer, rank). `frequency` counts uses and `tail` sums their
one-based prompt positions. Both keep higher scores, break ties by logical
recency and remember counts across evictions. They use only prompt routes.
This `tail` is not the simulator's [policy](#the-model) of the same name.
At the boundary each run carries its resident keys and eviction order into
ordinary single-step LRU. No extra reads restore discarded keys.

**Default output.** JSON on stdout or in `--json FILE` uses schema
`qwen4-cache-replay` version 1. The trace summary includes the CRC32C of
all packed little-endian IDs without padding. Each run records the requested
and effective span and pipeline settings, lease width, and three windows.
`prefill` starts empty. `first_decode` and `steady_decode` cover consecutive
128-step windows without a reset. For shorter traces set both lengths
explicitly, for example `--first 16 --steady 8`. Insufficient records fail.
The report counts unused trailing records separately.

- Each window gives its zero-based start, tokens, spans (forwards for
  controls and decode), rank pairs, lookups, hits, misses, evictions,
  lease counts, peak union and peak simultaneous slot reservations.
  `layers` gives lookups and misses in layer order. `read_bytes` charges
  one slot per miss (`--slot-bytes`, default 4,374,528).
- `resident_by_layer` counts slots at the end of the prompt. `resident_lru`
  lists their keys (`layer * experts + id`) from first to last to evict.

#### Replaying several prefill calls

Use `--schedule` once per invocation. Each comma-separated `layer:N` or
`chunked:N` consumes the next N prompt records in one call. Use positive
decimal lengths that add up to the prompt length. The tool rejects empty
pieces, signs, whitespace and any overlap with decode. Repeated pieces
are distinct calls. Each starts a new tile or span with the same cache.

With the example trace above, compare one layer call with two layer calls
to measure the effect of splitting the prompt. Then keep the same split
and force the last call through chunked prefill. Compare matching
`capacity`, `retention` and `pipeline_requested` runs. The fourth schedule
gives a fully chunked control. The last command changes the span plan
within a single call.

```sh
replay_schedule() {
    $B/cache_replay --trace example.trace --spans 1080 --pipeline off --json "$1" --schedule "$2"
}
replay_schedule whole.json layer:4096
replay_schedule split.json layer:4032,layer:64
replay_schedule hybrid.json layer:4032,chunked:64
replay_schedule chunked.json chunked:4096
$B/cache_replay --trace example.trace --schedule layer:4096 --spans 1080 \
    --span-cap 1024 --short-tail 64 --pipeline off --json short.json
```

For each positive `--spans` value the replay runs the schedule at that
position limit. Use the budget limit for the layout under test, before
applying the cap or tail target. The trace lacks the dimensions needed to
derive that limit from bytes. `--span-cap` and `--short-tail` take unsigned
decimal counts through 4294967295, default to zero (off) and require
`--schedule`. The
[production planner](prefill-span.md#how-the-planner-chooses-a-capacity)
clips and rounds the limit for each layer call and tries the requested
tail. With the last command it chooses four spans of 1,016 and one of 32.
Check the effective capacities against the capture's prefill stats.

A layer call of eight positions or fewer, or a planned capacity of eight
or fewer, falls back to chunked prefill. An eight-position suffix in its
own call therefore has identical scheduling in both modes. An eight-position
last span **within** a longer layer call still follows layer ordering.
Chunked calls always use one lease per layer per forward of up to eight
positions, including a final partial forward. They ignore the layer pool
and pipeline.

**Schedule output.** Check for `qwen4-cache-replay` version 2. The trace
version is independent. Each `mode: "schedule"` run gives `span_limit`,
`span_cap`, `short_tail` and `pipeline_requested`. The four retention rules
apply across the whole prompt, including chunked calls. Only `lru` has
`production_retention: true`. Each rule sees the current layer's completed
span or forward and past accesses. No later call or decode route enters
the decision. Logical positions and accumulated weights carry across
calls. The switch to single-step LRU happens once, before `first_decode`.

- Each entry in `pieces` gives `requested_mode`, effective `mode`,
  `pipeline`, `lease_width`, `span_capacity` (zero for chunked) and the
  ordered `span_lengths` (forward lengths for chunked). Its `prefill`
  window uses absolute positions. Its `resident_lru` and `resident_by_layer`
  describe the cache after that call. The key list follows the current
  policy's eviction order.
- The run's `prefill` sums the piece counters and takes the largest peaks.
  `spans` counts layer spans plus chunked forwards. The ABI reports zero
  layer spans for a chunked call. The run's resident lists match the
  last piece. Compare `misses` and `read_bytes` separately
  in `prefill`, `first_decode` and `steady_decode` to see where reads shift.

The tool validates the schedule before opening `--json`, then streams the
report. Long schedules can produce large files because every piece lists
all resident keys. Use the report only if the command exits successfully.

The [tests](../../tests/metal/cache/test_cache_replay.py) compare both
versions with an independent Python victim scan. On x86-64 WSL with g++
13.3, synthetic Qwen4 routes (40 layers, 256 experts, top-8) cover matched
suffixes of 8, 16, 32, 64 and 128 positions at 4,096, 4,608 and 5,120
slots. The replay assumes successful loads and releases. Measuring wait
times, memory pressure and speed requires a device run.

### Exit status and refusals

Exit status: 0 done, 1 refused, 2 bad usage.

The simulator refuses:

- An invalid trace.
- A capacity below top-k, or below top-k plus the guesses one prefetch round may
  read.
- A look-ahead mode on a trace without L+1 scores.
- A warm-up that leaves no token to count.
- A `--limit` above the trace's decode records.

## The report

The JSON report of `run` and `sweep` (`stbl-cache-sim`, version 1) repeats the
trace's header and lists one entry per run. The counts cover the tokens after
the warm-up. A run with `--prefill warm` or `count` names its mode in
`prefill`; a run that skips the prompt has no such field, as before:

| Field | Meaning |
|---|---|
| `hits` | The expert was cached before its layer routed, not by that layer's own prefetch. |
| `prefetch_hits` | The prefetch issued for the layer read it. |
| `demand_misses` | Read on the critical path. |
| `stalled_layers` | (Token, layer) pairs with at least one demand miss. Each one waits on a read. |
| `prefetch_reads`, `wasted_prefetches` | Reads issued for a layer, and those the layer did not route. |
| `hit_rate` | `hits / accesses`. With no prefetch this is the Phase 0 roofline's cache hit rate, whose SSD reads per token are (1 − rate) × 320 slots. A prefetch mode also reads its wasted guesses, so its SSD reads per token are (1 − rate) × 320 slots plus the wasted ones. |
| `covered_rate` | `(hits + prefetch_hits) / accesses`. These accesses did not wait on a read. |
| `ssd_bytes_per_token` | Demand and prefetch reads × the slot's bytes (`--slot-bytes`, 4,374,528 by default), per token. |
| `demand_bytes_per_token`, `wasted_bytes_per_token` | The parts on the critical path and wasted. |

Each run also lists the same counts per layer. The report names no local path.

## What is still open

The policies, prefetch modes and capacities were compared on the three real
traces of the [decode report](phase4-m5pro-decode.md#the-traces). The
[candidates report](phase4-cache-candidates.md) keeps LRU and no prefetch and
names one change to test on the device, 6,144 slots in place of 5,120. The
[device comparison](phase4-device-comparison.md) measured the simulated misses
and about 70% of the expected gain. The default stayed at 5,120 because of the
memory pressure at 6,144. The 48 GiB M5 Pro opens
[3,840 slots](phase5-capacity.md#verify-the-m5-pro-scan-offline) above 16,384 positions. Synthetic traces test the mechanics
only.

Token times on real routes are measured in the decode report. An estimate for a
configuration that was not run is built from measured stage costs, as the
[Phase 3 report](phase3-m5pro.md#the-estimate) builds its own on synthetic
traces: the MoE sublayers of a token at 100% hits, the reads that do
not overlap compute, and the modeled cost of the rest of a token at both of its
bounds. A simulator run supplies the reads: `demand_bytes_per_token` at the
measured read rate, plus one read latency per stalled layer (`stalled_layers`).
`hit_rate` alone would understate the I/O of a prefetch mode, because it leaves
out the wasted reads.

The [Phase 0 hit-rate table](phase0-m5pro-baseline.md) is no longer the place
for these runs. Its bandwidth-bound F11 column assumed kernels that reach
memory bandwidth on packed bytes (53.4 against 40.2 tok/s), and
[Phase 2.7](phase2.7-m5pro.md) measured the qualified pair within a few percent
of BF16.

## Tests

```sh
make -C stbl/metal/cache test-host test-sanitize
```

The tests cover:

- Small traces worked out by hand: LRU against Belady, the tail scan's tie and
  its tail limit, pins, the long switch, each prefetch mode, demotion, held
  guesses and the three prefill modes.
- Every refusal.
- 1,400 random runs (all policies, modes, capacities, warm-ups, prefill modes
  and tail parameters, with demotion and held guesses on and off) compared with
  a reference. The reference uses a `std::list` cache, the engine's `take_slot`
  loop and a brute-force next use. Counts and eviction order must match.
- Belady's bound over LRU and tail.
- Agreement with the reuse-distance histogram.
- A sweep report that adds up and is identical with 1 and 4 threads.
- A sweep with `--keep-wrong` and `--evict-guesses`, whose runs all report
  both off.
- A run whose report keeps its `--tail`, `--warmup` and flags, and a sweep with
  no options over a trace with look-ahead scores: the default capacities,
  modes, 200-token warm-up and derived tail parameters.
- A sweep that counts the prompt's records at another slot size, and a run on a
  cut trace.
