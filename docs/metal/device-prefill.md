# Layer-wise prefill for the Qwen4 Metal decoder

`STBL_METAL_LAYER_PREFILL=1` enables a prototype in `stbl_prefill` for prompts longer than eight tokens. The library reads the switch at each call. Any other value keeps the default chunked forward. Short prompts, stream or route dumps, single steps and verification blocks keep their existing paths.

Keep chunked prefill for normal use. A faster prompt can leave the expert cache in a state that slows subsequent decode. Before adopting a layer configuration, [compare both decode windows](prefill-qualification.md) directly with chunked on the target build and cache policy. A slowdown beyond repeat noise in either window disqualifies the configuration.

## What runs on the device

The [pass](../../stbl/models/qwen4_moe/metal/layer_prefill.cpp) visits each main layer once per span. It feeds up to eight positions at a time through the existing Metal encoders. Each tile folds its GDN deltas and advances the QSA and PLE rings before the next tile uses them. Where the host selects the QSA blocks, it reads the scores only after the front submission completes. The M5 Pro's [parallel attention](m5pro-attention.md#attention) selects in the same submission. It also reads the router logits and keeps each position's ranked routes.

The [CPU scheduler](../../stbl/models/qwen4_moe/metal/reference/prefill.h) groups all tiles of the layer by expert. It orders resident keys first, then misses by decreasing use count and ascending ID. Each lease respects the cache's acquisition limit. The real cache controls slot placement and eviction in acquisition order. It does not implement the reference simulator's position-based recency or issue next-layer prefetch guesses during the pass. The last tile's MTP flush also ends inside the pass. The first draft after it is not charged for that time and, with `STBL_METAL_PREFETCH_FILL=1`, gets no expert hint.

Each lease stays pinned through the last submission that reads it. A submission holds up to eight positions' worth of routed ranks. It encodes every gate/up projection, then every SwiGLU, then every down projection, so the concurrent encoder needs two barriers rather than two per rank. Each result goes to its original position and rank. The device reduces ranks in router order, combines the shared expert and carries the residual, injection coefficients and MoE output into the next layer. By default the host copies those fields between the span and the decoder's tile buffers while both are idle. [Direct span views](prefill-direct-span.md) let the same encoders use them in place.

On the measured M5 Pro profile, a lease can now use [grouped F11 projections](forward-f11-columns.md) for up to eight uses of the same expert. Groups never cross a submission or lease boundary. The reduction submits up to 64 rows together, encoding independent sums before their dependent combines.

Prompts of at least 64 positions use the chunked path's finite-range test. On a qualified device it checks the BF16 head once per prompt and the mixer output of each intermediate tile before skipping its vocabulary projection. An outlier forces the full projection and logit scan. The last tile of the last span always runs both. With MTP enabled, each true successor completes the preceding draft row. The final streams remain in carry for the next call. The prompt has no reversible suffix.

## Overlapping expert reads

With layer-wise prefill active, `STBL_METAL_PREFILL_PIPELINE=1` starts demand reads for the next scheduled batch as soon as the current batch is ready. The reader threads can load and check those experts while the current batch runs. Only one command buffer runs at a time. The decoder waits for the next lease after the last submission using the current one completes. By default, or with any other switch value, it acquires each batch only after releasing the previous one.

The pipeline can pin two batches in the existing cache, leaving fewer slots available for eviction. It splits the layer's slot pool between them and keeps the MTP and prefetch reservations intact. A one-slot pool or a cache configured for one pinned route set keeps the sequential path. If the cache refuses the second lease, that batch is acquired after the current lease ends. This can happen near the smallest capacity while reads left by a timed-out pass still hold slots. A failed pass releases the unused lease. A late read retains its destination until it finishes.

The [`test-prefill-pipeline` target](../../tests/metal/decode/test_prefill_pipeline.cpp) ran on x86-64 WSL2 with g++ 13.3, a CPU dispatcher and the converted four-layer Qwen4 fixture. It observed a stalled read across the current submission and compared logits and saved MTP state with sequential prefill. Native Metal timing, memory pressure and demand misses during subsequent decoding still need measurement.

## Space and recovery

`STBL_METAL_LAYER_PREFILL_BYTES` sets the extra span budget in unsigned decimal bytes. The default is 64 MiB. It covers the shared buffer, route selections, expert groups, position/rank pairs and the scheduler's membership table. The existing tile buffers, cache, persistent history and state, fixed-size dispatch temporaries and allocator overhead are outside that budget. The same storage serves all layers. A span that ends before the prompt ends takes a whole number of eight-position tiles. [Span limits](prefill-span.md) can shorten the spans within this budget.

If the budget cannot hold a span longer than one tile or the initial buffer allocation fails, the decoder uses chunked prefill before committing the previous block. Zero disables the pass. Invalid byte counts fail before consuming input. Once the pass starts, a failure stops decoding until reset or state restore. If a submission loses its completion notification, the decoder retains the buffer, quarantines the lease that submission could read and requires a reopen.

## Span budgets

For the 40-layer, 256-expert checkpoint, the x86-64 host layout charges 18,537 fixed bytes and 86,200 bytes per position. One 4,096-position span needs about 337 MiB. A single 32,768-position span would need about 2.63 GiB. The byte limit bounds the extra allocation independently of the context length.

| Limit | Bytes | Full span when split | Spans for 4,096 positions |
|---:|---:|---:|---:|
| 64 MiB | 67108864 | 776 | 6 |
| 128 MiB | 134217728 | 1,552 | 3 |
| 192 MiB | 201326592 | 2,328 | 2 |
| 384 MiB | 402653184 | 4,664 | 1 |

These are layout estimates. The optional Metal function `stbl_metal_prefill_stats(model, out, count)` returns the field count and writes up to five unsigned 64-bit values in order. They give the number of completed spans, maximum positions in one span for this call, bytes of the shared Metal buffer, effective cache slots and parallel CRC flag. Host scheduler data also counts against the budget. Chunked prefill, fallback, failed prefill, reset and state restore clear the first three fields. Query the statistics outside the timed call.

For each budget and the chunked control, use a fresh process, 8,192 context positions, 5,120 slots and drafts off. Time only `stbl_prefill` and repeat in reverse order. Compare the predicted token, every bit of the last logits and the serialized session. Record lookups, misses, peak RSS and memory counter deltas. Choose candidates on independent training prompts. Check a longer prompt and a [full 32K capacity scan](phase5-capacity.md#compare-cache-sizes-and-crc-modes) with the chosen budget before drawing conclusions about speed or memory headroom.

## Verification

The [ABI comparison](../../tests/metal/decode/test_layer_prefill.py) ran on x86-64 Linux under WSL2 with g++ 13.3, a private CPU dispatcher and the converted four-layer Qwen4 fixture. It begins with three kept positions from a five-position verification block. It checks the greedy token, all output logit bits, the serialized session, fixed drafts when enabled and two more steps with their final session.

With 80 cache slots, each comparison matched bit for bit. The nine-token case uses the wide checkpoint's own `ids.txt` from `--write-mtp-fixture`. The standard fixture has different token IDs and yields different lookup counts.

| Prompt tokens | Case | Layer lookups | Chunked lookups |
|---:|---|---:|---:|
| 9 | Wide fixture, MTP, one-position tail | 87 | 97 |
| 17 | No MTP | 107 | 174 |
| 33 | MTP, cache fill enabled, 1 MiB span budget | 229 | 339 |
| 129 | MTP, selector threshold and a 128-key block boundary | 128 | 1,313 |

A one-byte budget and a switch value of `01` each reproduced the chunked counts on the 9- and 17-token cases. The 33-token case used two spans of 16 positions and a final position. The private dispatcher normally uses the ordered BF16 reference for column GEMV. A separate nine-token MTP comparison on the standard fixture also passed with its column kernel simulator. The 64-token ABI test independently counted the layer unions from the all-row route dump and checked the next step without saving first.

The [fixture test](../../tests/metal/decode/test_layer_prefill.cpp) uses a one-slot lease limit. It checks the layer unions, an F11 binding lost once or on both attempts, main and MTP row errors, a row that lands after its timeout, a failed expert load, nonfinite head output, recovery and lost completion. The `test-layer-prefill` target takes the converted `--write-fixture` directory as `CKPT`. The ABI comparison takes a library, checkpoint and token IDs through `--lib`, `--ckpt` and `--ids`. Use `--draft` for MTP and `--guards` for the fallback checks.

On the M5 Pro at `74139f3`, a 384 MiB budget held all 2,052 positions in one span with a 176,537,664-byte shared buffer. With drafts off and on, the layer pass made 8,251 expert lookups against 356,126 for chunked prefill. The ABI test directly compared the prediction, full last-row logits, session, fixed drafts when enabled, and continuation. All matched bit for bit. This test did not save individual hashes. A one-byte budget and the switch value `01` each reproduced the chunked lookup count and cleared all three span counters. The overflow refusal preserved the session and cleared the previous span statistics.

At `8e9dbb4` the M5 Pro passed the 17-, 129- and 2,052-position checks with drafts off and on. Four fresh processes ran 4,096 input positions in off/on/on/off order, with 5,120 slots and drafts off. The layer pass averaged 109.857 seconds against 100.379 seconds for chunked prefill, 9.44% longer despite fewer lookups. Lookup counts include hits.

At `a7c9d00` the six prompt and draft combinations passed again. All four 4,096-position processes produced token 6187 with identical final logits and session bytes. The chunked path made 710,843 lookups with 52,028 misses. The 64 MiB layer pass made 42,836 lookups, all misses. In the clean first pair, chunked took 100.4398 seconds and layer-wise took 84.1674 seconds, 16.20% less time. The reverse pair recorded four swap-ins during layer-wise prefill and one pageout during the chunked process. That pair fails the timing check, so the result does not establish a repeatable speedup.

## M5 Pro span measurements

**Layer-wise prefill stays opt-in with a 64 MiB budget.** Larger spans reduced expert misses. No larger budget had valid timings in both orders on the training input. The [measurement summary](phase5-m5pro-prefill.json) keeps the two builds separate and includes the individual held-out runs, peak RSS, memory counters and hashes.

The training input joined all 91 [training prompts](../../scripts/prompts_train.json) with blank lines and repeated the resulting 1,923 IDs to fill 4,096 positions. At `a7c9d00`, every run in both orders produced token 271, identical final logits and identical state. Misses fell from 47,443 at 64 MiB to 10,062 at 384 MiB. All ten processes saw system-wide compression, nine saw pageouts and one saw four swap-ins. A single pass per mode at `74139f3` confirmed the same outputs and counters. Only 64 MiB had an unflagged time in that pass. No candidate advanced to the 8,192-position prompt test.

The held-out input used the first 4,096 IDs of `lbv2-66f39aa7` for verification only. At `74139f3`, each process opened with 8,192 context positions, 5,120 slots, parallel CRC and drafts off. All ten runs returned token 6187. The complete final FP32 logits and saved state matched the hashes from `8e9dbb4`. Both inputs used the same measured span counts and shared buffer sizes.

| Mode | Spans | Shared buffer (bytes) | Lookups | Misses | Forward (s) | Reverse (s) |
|---|---:|---:|---:|---:|---:|---:|
| Chunked | 0 | 0 | 710,843 | 52,028 | 100.8898 | 100.1805† |
| 64 MiB | 6 | 66,760,832 | 42,836 | 42,836 | 84.2666 | 84.3170 |
| 128 MiB | 3 | 133,521,664 | 23,667 | 23,667 | 78.2455‡ | 78.4691‡ |
| 192 MiB | 2 | 200,282,496 | 16,345 | 16,345 | 75.4878 | 75.3825‡ |
| 384 MiB | 1 | 352,387,072 | 8,610 | 8,610 | 76.3150‡ | 75.9978 |

Only `stbl_prefill` was timed. The exit snapshot showed a busy system process in the reverse chunked run (†). System-wide compression excluded four more timings (‡). In the forward 128 and 384 MiB runs it occurred during the call. In the reverse 128 and 192 MiB runs it occurred between the end of the call and process exit. No held-out run saw pageouts or swap activity. The remaining times do not give a clean two-order comparison with chunked prefill.

At `cc35f11`, after a restart, the same input ran twice in chunked, 64 MiB, 64 MiB, chunked order. All eight runs matched the token, logits and state above. Chunked prefill took 100.02 to 101.69 seconds and the 64 MiB layer pass 84.04 to 84.66, 16.2% less on average. Every process saw compression or a pageout, six of them during the call. The two calls without any, one per mode, took 100.29 and 84.04 seconds. By the rule that a process must be clean up to its exit, no pair qualifies. The [verification archive](phase5-m5pro-verification.json) lists the counters of both intervals.
