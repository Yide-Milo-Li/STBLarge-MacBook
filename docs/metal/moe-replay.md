# Streaming MoE replay

The [replay](../../stbl/models/qwen4_moe/metal/moe_replay.h) runs the MoE sublayer of every main layer for one position after another. The routed experts come from the [expert cache](expert-cache.md), which streams them from the F11 store, and the routes come from a [route trace](route-trace.md). It is the first place where the cache, the reader threads and the Metal kernels run together.

It covers the MoE sublayers only. Attention, norms, the residual stream and sampling are Phase 4, so a token time measured here is the MoE and I/O share of a token, not a decode speed.

## One token

A token is `layers + 1` submissions. Each is committed and waited for, so the host waits once per layer; the Phase 2 path waits twice.

| Batch | Holds |
|---|---|
| 0 | router(0), shared(0) |
| L, for 0 < L < layers | routed(L − 1), combine(L − 1), router(L), shared(L) |
| layers | routed(layers − 1), combine(layers − 1) |

For Qwen4 that is 41 batches and 960 dispatches. Between the completion of batch L and the commit of batch L + 1 the host:

1. releases the slots of layer L − 1, which batch L was the last to read;
2. runs `select_routes` on layer L's logits and discards the result. The trace supplies the routes. It holds no routing weights, so each rank takes a fixed weight (`MoeReplayConfig::rank_weights`);
3. acquires the trace's routes of layer L from the cache, which starts a read for every miss;
4. hints the prefetch mode's guess for layer L + 1;
5. waits until the layer's slots are ready, runs the loader's check on them (`ExpertStream::ready_slots`) and encodes batch L + 1.

Only one route set is pinned at a time, so the stream is opened with `pinned_routes = 1`.

Each layer reads one dense BF16 vector that is written when the replay opens. Its output goes to its own slice and is not fed forward: with no attention and no norm between layers a chain would overflow or vanish. Every layer also has its own scratch slice, so the intermediates of all layers can be read back after a token.

If `commit` refuses a batch with field `f11_binding`, a binding it was encoded against was replaced. The slots are still pinned, so the loader's check runs again and the batch is encoded once more. A second refusal fails the token. If `wait` fails, the batch's completion is uncertain and the slots it read are quarantined instead of released. Every failure names the token's position, the layer and the stage (`select`, `acquire`, `prefetch`, `load`, `slots`, `encode`, `commit`, `wait`), and the replay takes no more tokens.

## Prefetch modes

The modes are the [simulator's](cache-sim.md), and the hint for layer L + 1 comes from the simulator's own function (`prefetch_guess` in [cache_sim.h](../../stbl/metal/cache/cache_sim.h)):

| Mode | Guess for layer L + 1 |
|---|---|
| `none` | nothing |
| `oracle` | the token's true routes |
| `previous` | the previous record's routes of that layer |
| `lookahead:N` | the top N of the trace's look-ahead scores plus the router bias |

No hint crosses into the next token, so layer 0 is never prefetched.

The cache follows the simulator step for step while every hinted read lands before its layer is looked up. When a wasted guess is still being read at that point, the cache drops it and the simulator keeps it cached, so the counts drift apart from then on. The report marks this: `simulator_comparable` is true when no read was cancelled and no guess was skipped, and only then must the cache's counts equal the simulator's.

`LeasedSlot::ready` says whether a slot was ready when `acquire` returned. From it the replay counts the prefetch hits whose read had not landed yet (`late_prefetch_hits`) and the layers that had to wait for at least one slot (`stalled_layers`). A late prefetch hit avoided a demand read but still held the layer up.

## Running it

On Apple silicon, with the pinned checkpoint and its stores:

```sh
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/cache synth-trace                  # stbl/build/metal/cache/synthetic.rtrc
TRACE="$PWD/stbl/build/metal/cache/synthetic.rtrc"
caffeinate -i make -C stbl/metal/cache replay CKPT="$CKPT" TRACE="$TRACE" MODE=correct
caffeinate -i make -C stbl/metal/cache replay CKPT="$CKPT" TRACE="$TRACE" MODE=time RUN=1
```

`TRACE` is a trace file with an absolute path. `synth-trace` writes a synthetic one of the Qwen4 shape (`SYNTH_TOKENS`, `SYNTH_ZIPF`, `SYNTH_REUSE`, `SEED`). `SYNTH_LOOKAHEAD=0.6` adds look-ahead scores that rank about that share of the next layer's route on top, which `PREFETCH=lookahead:N` needs ([route-trace.md](route-trace.md)). A synthetic trace exercises the mechanics; its hit rates and token times say nothing about the model's real routes.

| Variable | Default | Meaning |
|---|---|---|
| `MODE` | `correct` | `correct` or `time` |
| `PAIR` | `selected` | `selected`: the device policy's pair, refused if the policy fell back. `scalar`: the rollback pair on purpose. `gd`: the qualified kernels by name, for a device the policy does not qualify |
| `CAPACITY` | 6,857 | cache slots; the default is the Phase 0 budget (29,996,138,496 bytes) in slots, at most one per key |
| `PREFETCH` | `none` | `none`, `oracle`, `previous` or `lookahead:N` |
| `READERS` | 8 | reader threads |
| `BLOCK_CHECK` | `records` | `records` or `full_scan`, as [expert-cache.md](expert-cache.md) describes them |
| `TOKENS` | all | decode records replayed, from the first |
| `CHECK_EVERY` | 50 | `correct`: the interval of checked tokens |
| `WARMUP` | 200 | `time`: tokens replayed before the timed ones |
| `RUN` | | labels a timing run; the report is `phase3-replay-time-run$(RUN).json` |

The report goes to `stbl/build/metal/cache/phase3-replay-$(MODE).json`, and [check_replay_report.py](../../tests/metal/cache/check_replay_report.py) then checks it on its own (`make -C stbl/metal/cache check-replay` repeats that).

The replay starts cold at the trace's first decode record, as the simulator does. Prefill records are skipped.

### `MODE=correct`

On every `CHECK_EVERY`-th token and on the last one, each layer is computed again the Phase 2 way: a router batch that is waited for, then one batch for the whole sublayer, on slots read straight from the store into a buffer of their own, bound by the full scan, with a private exception list that has no guard. Both paths read the same staged residents and the same input. Every stage is compared bit for bit: the logits, the shared expert's gate/up, mid, down and gate, each rank's gate/up, mid and down, the routed sum, the output, and any scratch byte outside those regions. The scratch and the outputs are poisoned before a checked token, so a dispatch that did not run shows.

The run fails on any differing byte, on a nonfinite output word, on a failed load, and when the cache's counts are not the simulator's. In this mode the replay waits for every read after each hint (`settle_prefetch`), so the counts are comparable whatever the timing. `REPLAY_ARGS=--no-settle` leaves the reads to race the layers as a timing run does; the comparison with the Phase 2 path still applies, and the comparison with the simulator applies if nothing was cancelled.

### `MODE=time`

The first `WARMUP` tokens run untimed. For each token after them the report holds:

| Sample | Meaning |
|---|---|
| `wall_us` | the whole token |
| `gpu_us` | GPU time of the token's command buffers |
| `batch_us` | commit through completion, summed over the batches |
| `read_wait_us` | time inside `ExpertCache::wait` |
| `host_us` | `wall_us − batch_us − read_wait_us` |
| `select_us`, `lookup_us`, `encode_us` | parts of the host time: `select_routes`; release, acquire and the hint; the loader's check and the encoding |
| `read_bytes` | bytes the reader threads read while the token ran |
| `hits`, `prefetch_hits`, `demand_misses`, `late_prefetch_hits`, `stalled_layers` | the lookups' outcomes |

The summary gives p50, p95, mean, minimum and maximum of each time, with quantiles interpolated at `q × (n − 1)`. The samples are in the report, so the checker recomputes the summary from them. The totals add the prefetch reads, the wasted ones, the cancelled reads and the evictions over the timed tokens. The report also records the power source and the thermal state at both ends of the run.

Nothing is compared in this mode. A run with `PAIR=selected` on a device or a kernel file the policy does not qualify is refused before anything is timed.

To choose the reader count, repeat a timing run with `READERS=4`, `8` and `12` and compare `wall_us`.

## What it does not show yet

- **Real routes.** The repository holds no captured trace, so no hit rate or token time from this replay describes the model. The capture recipe is in [route-trace.md](route-trace.md).
- **Faults.** Read errors, short reads, stalled reads and memory pressure are Phase 3.6. The one injection here is `--stale-binding TOKEN:LAYER:COUNT` (`MODE=correct`): before the commit of the batch that runs that layer's routed experts, one of its bindings is replaced, once (the batch is encoded again and the token must still match) or twice (the token must fail at stage `commit`).
- **The non-MoE work of a layer.** Reads overlap only the MoE compute, which is shorter than a real layer. A stand-in for the rest is an optional later step.
