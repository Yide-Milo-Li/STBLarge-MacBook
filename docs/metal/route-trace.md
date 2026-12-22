# Route traces for the Phase 3 expert cache

A route trace records the routed experts of every position and main MoE layer of
one generated sequence. The Phase 3 cache simulator and streaming replay read
these traces. Real traces come from the Metal decoder (`decode --trace`, since
Phase 4) or from a converted CUDA engine capture, and the synthetic ones come
from a generator. The [decode report](phase4-m5pro-decode.md#the-traces)
describes three captures of the Metal decoder. The code lives in
`stbl/metal/cache/`, and
[`route_trace.h`](../../stbl/metal/cache/route_trace.h) defines the byte layout.

## Format

The file is little-endian binary. Version 1 is a trace without tokens, which
is all a converted CUDA log can give. Version 2 adds what a capture of the
Metal engine knows: the sample's name and each position's tokens. A trace
without tokens is still written as version 1, byte for byte as before, and
the reader takes both.

- **Header**:
  - The shape (layers, experts, top-k) and the first position.
  - Prefill and decode record counts.
  - Flags: synthetic, look-ahead L+1, look-ahead L+2.
  - Five strings: model revision, workload, source, engine revision and engine switches.
    Version 2 has a sixth, the sample's name.
  - The router bias that the look-ahead ranking adds.
- **Records**: one per position, prefill first, then decode. Each record holds:
  - The position and its kind.
  - In version 2, the token at the position and the greedy token after it, as i32
    (-1 where no prediction was computed).
  - Every layer's top-k ids in rank order, as u16.
  - Optionally, for every layer L, the scores the routers of L+1 and L+2 give on layer L's input.
- **Trailer**: a CRC32C of every byte before it.

The reader refuses a file if any of these hold:

- The magic, version or flags are unknown.
- The shape is outside the format's limits, or a string is longer than
  4,096 bytes or holds a NUL byte.
- Its size disagrees with its header.
- A record's position or kind disagrees with its index.
- Padding bytes are nonzero.
- The CRC does not match.
- An id is out of range, or appears twice in one route.
- Tokens come for some records and not all, a fed token is negative, or a
  trace without tokens names a sample.
- A score is not finite, or is nonzero past the last layer.

A refusal about a record names the record, and the layer and rank where
they apply.

`lookahead_top` gives the experts that the CUDA engine's look-ahead guess
picks. It takes the top N of score plus bias, with ties going to the lower id.

The format stores no routing weights, because the capture does not log them.

## Capturing a real trace on a CUDA host

Use the pinned checkpoint, revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`.
The capture uses the CUDA engine's `STBL_GUESS_LOG`, documented in
`stbl/model.cu`. `moe()` writes one record per MoE layer of every forward that
`stbl_step`, `stbl_step_n` or a short prompt's `stbl_prefill` runs. Each
capture is one sequence:

- Set `STBL_GUESS_LOG=FILE`. The engine completes the file in `stbl_close`;
  the converter refuses a log that ends inside a forward.
- Set `STBL_PREFETCH=28`. The L+1 scores are logged only while
  `STBL_PREFETCH` or `STBL_LOOKAHEAD` is above 0, and qwen4_exp sets both to 0
  by default when every routed expert fits in device memory. The L+2 scores
  are always logged, since `STBL_GUESS_LOG` turns on the L+2 router.
- Leave `STBL_LENS` unset or 0, qwen4_exp's default. With the lens on, the
  logged L+1 scores come from the lens input, not from layer L's FFN input.
- Leave `STBL_GRAPH_WARM` unset. Its warm-up forwards at position 0 are logged
  before the sequence, and the converter refuses the log.
- Run one prompt, then generate at least 2,000 tokens one at a time
  (`stbl_step`, or `stbl_step_n` with one token).
- Don't draft with MTP (`stbl_draft`, `stbl_draft_auto`). Their verify
  forwards route several positions after the prompt, and the converter
  refuses them.
- Don't call `stbl_reset`, `stbl_rollback` or `stbl_state_load` during the
  capture. Don't use the batched `stbl_conc_*` calls either: one of their
  forwards logs several slots' positions in one record.
- Record the prompt's token count, the engine revision and the switches that
  were set.

`stbl_prefill` runs a prompt of `STBL_PF_MIN` tokens or more (64 unless set)
layer by layer, and that path logs nothing. The trace of such a capture starts
at the prompt's end and holds decode records only. To log the prompt's routes
as prefill records on the BF16 checkpoint, open the engine with
`STBL_PREFILL_LAYERWISE=0`. The prompt then runs as forwards of 8 positions,
which route it bit for bit the same.

Capture at least three workloads: `chat`, `code` and `long-document`.

## Converting and checking

```sh
make -C stbl/metal/cache tools
T=stbl/build/metal/cache/trace_tool
$T convert --log guess.log --out chat.trace --prompt-tokens 812 \
    --model-revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --workload chat \
    --engine-revision <commit> --engine-switches "STBL_PREFETCH=28"
$T check --trace chat.trace
$T stats --trace chat.trace --json chat-stats.json
```

The converter checks that the log has the expected shape. The default shape is
40 layers, 256 experts and top-8; `--shape L,E,K` changes it. It also checks:

- Every forward routes 1 to 8 positions (the engine's `kMaxPos`) and lists
  layers 0 to L-1 in order, with the same position count and first position.
- Each forward starts where the previous one ended.
- No forward spans the end of the prompt.
- Every forward after the prompt routes exactly one position.
- The look-ahead scores are either present in every forward or absent from
  all of them.

On the first violation it stops and names the log record and its byte
offset. The log's uncached flags describe the CUDA engine's cache, not the
routes, so the converter drops them.

`stats` reports these numbers over the decode records, starting from a cold
cache:

- The distinct experts each layer uses.
- The share of a route that the previous token's route in the same layer also
  holds.
- A histogram of reuse distances. An access's reuse distance is the number of
  distinct (layer, expert) keys accessed since the same key was last accessed.
  A demand-only LRU cache of C slots hits every access whose distance is below
  C. With top-1 routes it hits only those. With top-k above 1 it can hit more:
  a layer looks all of its routes up before it reads a miss, so a later rank's
  distance also counts the same layer's earlier ranks, which cannot evict it.

The JSON names no local path.

## Synthetic traces

```sh
$T synth --out synth.trace --decode 2000 --zipf 1.0 --reuse 0.5 --seed 1
```

Each layer ranks the experts in its own random order and draws them with Zipf
popularity. Each rank first repeats an expert from the previous position's
route in the same layer, with probability `--reuse`. A synthetic trace has the
synthetic flag set, so the later Phase 3 tools can refuse to base a tok/s
estimate on it. The generator refuses more than 2^30 ids (tokens × layers ×
top-k).

By default a synthetic trace carries no look-ahead scores. `--lookahead P`
(0 to 1) adds L+1 scores as a stand-in for a look-ahead router of that
accuracy: every expert of the next layer scores uniformly in [0, 1), and each
expert of the position's true route of that layer scores 2 higher with
probability P. The top N of a layer's scores then hold about P of the next
route, for N of top-k or more, and other experts for the rest, so a look-ahead
prefetch has both hits and wasted reads to work on. The ids are the same as
without the option. The generator refuses more than 2^28 scores (tokens ×
layers × experts).

On one platform, the same options always produce the same bytes. The weights
use `std::pow`, so another C library can change a rare draw.

## Tests

```sh
make -C stbl/metal/cache test-host test-sanitize
```

`test-host` runs the unit tests in `tests/metal/cache/test_trace.cpp`. They
cover:

- Round trips.
- Truncation and CRC damage.
- Ids that are out of range or repeated.
- Headers that disagree with the body.
- Each validation and converter refusal.
- The generator's determinism and reuse.
- The reuse distances, checked against a direct count.

It then exercises the command line, including the exit status of a refusal (1)
and of bad usage (2). `test-sanitize` runs the same tests under ASan and UBSan.
