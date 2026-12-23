# Phase 4.1.6 and 4.1.7 — the decode loop on the device

For later work on the same device, see the [post-merge comparison](m5pro-integration.md),
the [attention report](m5pro-attention.md) and the [compute and cache comparison](m5pro-compute-cache.md).
The [Phase 5 host checks](phase5-host.md) cover forwards of several positions.
The timings, submission counts and reference comparisons below describe the original loop.

**Qwen4-35B-A3B decodes token by token on Apple M5 Pro, and every operation of every checked position matches the ordered host reference.** 299 positions of the check 1 prompt (43 prompt tokens and 256 generated ones) ran with the routed experts streamed from the F11 store. 100 positions were checked operation by operation: 2.65 billion values, none unexplained. Four runs with another kernel pair, cache capacity, reader count and prefetch gave the same tokens and the same logits bit for bit.

**The tokens are the device's own, not the host decode's.** The device's `exp` is one ULP from the host's in places. The first vector that differs is one word of a GDN layer's output at position 2. From there the two runs drift apart: the device predicts the same token as the host decode at 269 of 299 positions, and it leaves the Transformers capture at the fifth generated token. The host decode agreed with that capture on all eight. This was expected of any second implementation. The [decode report](phase4-m5pro-decode.md) classifies that token.

## What was added

| File | Content |
|---|---|
| [`decoder.h`](../../stbl/models/qwen4_moe/metal/decoder.h) | `Qwen4Decoder`: open, `step(token)`, restart; the layout of every layer's vectors and of the kept state |
| [`decode.cpp`](../../tests/metal/decode/decode.cpp) | The decode test: a correct mode that checks positions, a time mode, and the runs that must give the same bits |
| [`dense_checks.h`](../../tests/metal/decode/dense_checks.h) | The checks of a site, a GDN step, a QSA step and an n-gram update, shared with the dense test |

A token is one submission a layer and one for the head, each committed and waited for:

```
batch L        routed(L - 1), combine(L - 1)                           0 < L
               the write-back of layer L - 1 with the norm of layer L  0 < L
               the n-gram update and its norm                          the n-gram layer
               mix, attention body, write-back with the norm, mix
               router(L), shared(L)
batch layers   routed, combine, the write-back with the mixer's norm, mix, lm_head
```

Between two batches the host releases the slots the finished batch read, selects the layer's routes from its logits, acquires their slots from the expert cache and waits until they are loaded. A QSA layer at a position that selects key groups takes two submissions, because the selection reads scores its first half computes. That is 41 submissions and 1,846 dispatches a token, and ten submissions more past 2,051 positions.

The token's embedding row and its sixteen n-gram rows are read from the checkpoint while the first layers run. The decoder waits for the embedding before the first batch and for the n-gram rows before the n-gram layer's.

Every layer has its own vectors and scratch in one buffer, 17.5 MB for the 40 layers. After a token every intermediate value of every layer can be read back, which is what the checks do. The kept state is 151 MB at a context of 4,096 positions. The staged weights are 4.63 GB.

A batch whose commit is refused because an F11 binding was replaced is encoded again once, against the slots checked again. A second refusal fails the token.

## How a token is judged

The comparison of a whole token with the host decode says little: after the first word that differs, everything downstream differs. So each operation is judged on its own. For a checked position the test copies the state before the step. After the step it reads the vectors the device wrote and recomputes every operation from the vectors the device read, with the checks of the [dense report](phase4-dense.md): projections exact, each `rsqrt`, `exp`, `exp2`, sigmoid and SiLU within its distance of the host's, and every value computed from them equal to the reference that starts from the device's traced value, or to its flushed execution.

The MoE sublayers run fully traced in this mode and are compared through [`sublayer_compare.h`](../../tests/metal/compute/sublayer_compare.h), the comparison of Phase 2, against a reference built from the checkpoint's words. The routes must be the reference's own selection from the device's logits. The embedding row, the n-gram rows and their table indices are compared with the checkpoint's bytes. The logits must be the reference's `lm_head` product of the device's last vector, and the prediction its first largest logit.

Three things outside a single position are checked as well. A token outside the vocabulary is refused and the sequence goes on. A second sequence after a restart gives the first one's bits. And a run without trace gives the traced run's bits.

## Results on the M5 Pro

The device ran review commits whose decoder, kernels and test are those of [`5fd75a0`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/5fd75a0), on AC power, with the GD pair, 2,048 slots and 8 readers unless a row says otherwise.

| Run | Positions | Checked | Values | Anchored | Unexplained |
|---|---:|---:|---:|---:|---:|
| Check 1 prompt and 256 generated tokens, every third position | 299 | 100 | 2,650,558,886 | 60 | 0 |
| The same, positions 0 to 2 and every seventh | 299 | 45 | 1,192,710,610 | 19 | 0 |
| 2,053 tokens of the boundary capture and 8 generated, positions 2,046 to 2,058 | 2,061 | 7 | 187,759,054 | 9 | 0 |

No value needed the underflow rule. The functions were at most 2 ULP from the host's for `exp`, the sigmoid and SiLU, 3 for `log1p` and 0 for `rsqrt`. In the MoE sublayers no gate sigmoid rounded to another word than the host's.

The third run crosses the indexer's limit. From position 2,051 on each of the ten QSA layers selected its key groups and ran as two submissions. Six of the seven checked positions are past the limit.

### The same bits

| Run | Pair | Slots | Readers | Prefetch | Trace | Tokens and logits |
|---|---|---:|---:|---|---|---|
| Correct mode | GD | 2,048 | 8 | none | full | the reference of this table |
| Time mode | GD | 2,048 | 8 | none | none | identical |
| Time mode | scalar | 1,024 | 4 | none | none | identical |
| Time mode | GD | 2,048 | 8 | the first run's routes, one layer ahead | none | identical |
| Both modes again, from another build | GD | 2,048 | 8 | none | both | identical |

Each run wrote, for all 299 positions, the token fed, the prediction and a hash of the 248,320 logits. The files are byte-identical. With the first run's routes hinted, 11,877 lookups found their slot through the hint and 542 still missed.

A binding replaced once before a commit ended in one rebuilt batch and the same bits. Replaced twice, the token failed at its commit and the decoder took no more tokens.

### Against the host decode and the Transformers capture

The host decode ran the same tokens beside the device.

| | Check 1 run | Boundary run |
|---|---:|---:|
| Positions | 299 | 2,061 |
| Same logits, all 248,320 | 5 | 5 |
| Same prediction | 269 | 1,533 |
| Largest distance of one logit | 6.1 | 22.8 |

Until the two differ they hold the same state, so the test checked every position up to there and compared every vector. The first that differs is `gdn_o` of layer 9 at position 2: one of 4,096 words. That vector is the output of the recurrence, which reads the decay `exp(g)`. The device's `exp` was 1 ULP from the host's at that position, and the reference recomputed from the device's traced decay gives the device's word. The logits stay identical through position 4 because the rounding of later stages absorbs the word. From position 5 they differ.

One word is enough for the rest. A changed word moves every projection after it a little and some outputs across a rounding boundary, the GDN state and the cached keys carry it to later positions, and a router whose scores are close picks another expert. The [host reference report](phase4-host-reference.md) describes the same course between the host decode and Transformers.

The Transformers capture of Phase 4.1.1 holds eight predictions after the prompt. The device gives the first four and another token at the fifth (3746 where the capture has 15040). The host decode gave all eight. Which operation's change reversed the two candidates, and by what margin, has not been traced. That classification is part of Phase 4.1.9.

### First timings

These are the first whole-token times. They start from an empty cache of 2,048 slots, the machine was not idle (a load average near 3), and no run was repeated in alternating order. They show the parts of a token and are not the Phase 4 result.

| Run | Wall, median | Wall, mean | GPU, median | Waiting for slots, median | Lookups that missed |
|---|---:|---:|---:|---:|---:|
| GD | 68.3 ms | 78.4 ms | 42.0 ms | 18.4 ms | 12,419 of 95,680 |
| GD, another session | 75.6 ms | 84.4 ms | 44.1 ms | 21.7 ms | 12,419 |
| GD, routes hinted a layer ahead | 52.1 ms | 53.7 ms | 42.2 ms | 2.0 ms | 542 |
| Scalar, 1,024 slots, 4 readers | 99.2 ms | 105.4 ms | 51.5 ms | 38.2 ms | 25,081 |

The host's own work is small: 2.0 ms a token to check slots and encode 41 batches, 0.4 to 0.7 ms for the cache lookups, 0.1 ms for the route selection and 0.1 ms to scan the logits. The rows took 0.18 ms at the median and at most 8.7 ms in the time runs. The run read 54.3 GB from the store, 182 MB a token.

A later session on a quiet machine did not reproduce the GPU time below: the same run with 2,048 slots read 31.5 ms at the median, and 29.3 ms with 5,120. Another session's benchmark was using the GPU during the runs of this table. The [decode report](phase4-m5pro-decode.md) has the times to use.

The GPU time is 42 to 44 ms where the Phase 4 plan expected 32 to 33 ms at full hits. The parts measured one at a time add up to about 34 ms: 15.6 ms of MoE, 9 ms of GDN bodies, 2.5 ms of QSA at a short context, 3.2 ms of sites, 3.4 ms of `lm_head`. The gap is open. A token is 41 short command buffers with the host between them, and the dense report found that GPU time reads longer when batches are separated. That is the first thing to test.

## Phase 4.1.7 — lifetimes, faults and memory

**Every injected fault ended as designed on the M5 Pro. With the whole model loaded, 5,120 slots fit with memory to spare and 6,144 fit with none.** A slot load or a row read that failed, ended short, returned other bytes or outlived its deadline failed its token with an error that names the file and the offset, and left no slot pinned. An early release was refused. A batch whose completion was not reported had its slots quarantined. A fault the run survives left the clean run's bits.

### What was added

A lease is the pin on the routed slots of one layer. The decoder records whether the batch that reads the leased slots has completed, and `release_routes` refuses before that: a released slot may be evicted and overwritten under a submission in flight. Every encode of routed experts checks the leased slots again (ready, the routed key, the leased generation), not only the encode after an `f11_binding` refusal.

Two hooks exist for tests. A wait fault reports a batch's completion as unknown, which stands for a `Dispatcher::wait` that failed. A fault source (Phase 3's, [`fault_source.h`](../../stbl/metal/cache/fault_source.h)) can sit between the row reader and the files, as it can between the expert cache and the layer files.

`make -C stbl/metal/engine test-faults` runs one fault a run over the first six tokens.

### Faults on the M5 Pro

Review commit with the decoder and test of [`dbbe98c`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/dbbe98c), real checkpoint, GD pair, 2,048 slots.

| Fault | Where | Outcome |
|---|---|---|
| Read error in a slot load | position 0, layer 17 | Token fails at `load`: `read failed for slot 136 generation 1, file L17.f11 offset 879280128: injected read error` |
| Short read in a slot load | position 0, layer 17 | Token fails at `load`, naming where the read stopped: `short read: 2187264 of 4374528 bytes` |
| One bit flipped in a slot | position 0, layer 17 | Token fails at `load`: `crc failed ... block 0 has CRC32C 2750471901, the store records 3324395406` |
| Slot load 1,500 ms late, deadline 300 ms | position 0, layer 17 | Token fails at `load`: `timed out ... still loading into slot 136 after 300 ms`. The lease is released, and the slot is ready once the read lands |
| Slot load 400 ms late, deadline 60 s | position 0, layer 17 | The token waited 537 ms. Same bits as the clean run |
| Read error in an n-gram row | position 1 | Token fails at `rows`: `read of model-00001-of-00033.safetensors failed for the row at offset 2781067920` |
| Short read in the embedding row | position 1 | Token fails at `rows`: `short read ... for the row at offset 1052723000: the file ends 3896 bytes into the block at 1052721152` |
| Row read 1,500 ms late, deadline 300 ms | position 1 | Token fails at `rows`: `timed out after 300 ms` |
| Row read 400 ms late, deadline 30 s | position 1 | The token waited 405 ms. Same bits |
| Routed slots released before their batch is committed | position 1, layer 17 | Refused. Same bits |
| Completion of the batch not reported | position 1, layer 17 | Token fails at `wait`. The eight slots the batch read are quarantined |
| The same for a batch that reads no slot | position 1, layer 0 | Token fails at `wait`. Nothing is quarantined |

After each fault that fails a token the test checks four things: the faulted load or read happened exactly once, the decoder takes no further token, the cache has drained, and no slot is pinned, awaited or held. Position 0 is used for the slot faults because no expert is cached there, so the target is certain to be read.

### After a failure

At the measured revision a decoder that had failed a token took no more until it was opened again. The current engine separates two cases:

- **Every completion was reported.** A failed, short or damaged read, a missed row or slot deadline, a refused commit and a value that is not finite end the step. The failed sequence takes no more tokens. `stbl_reset` or `stbl_state_load` makes the model usable again.
- **A completion was not reported.** The slots that batch read stay quarantined. `stbl_reset` and `stbl_state_load` fail with a message in `stbl_error`, and the model has to be opened again.

A missed row deadline ends the step at that deadline. The step does not wait for the token's other rows. The reset or load waits for a row read that is still running, up to the row deadline. If the read has not ended by then the call fails, and it can be repeated.

### Memory

Each run decoded 7,000 positions in the time mode: the 2,053 tokens of the boundary capture, then its own predictions, at a context of 8,192. It took 380 to 470 seconds. The system's counters were sampled every five seconds, and "after warm-up" starts 120 seconds in. Pages are 16 KiB. The staged weights are 4.63 GB beside the cache.

Two sessions measured it. The second, at [`38fdcdf`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/38fdcdf), had the machine to itself apart from the desktop's own processes, and its numbers are the ones to use:

| Slots | Cache | Swapped out after warm-up | Compressed after warm-up | Compressed in the whole run | Least free memory | Token wall: median, mean, 95th | Lookups that missed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,857 | 30.0 GB | 0 | 5,716 pages | 399,700 | 0.33 GiB | 55.0, 53.6, 60.1 ms | 17,165 |
| 6,144 | 26.9 GB | 0 | 0 | 5,546 | 0.21 GiB | 52.9, 52.7, 60.4 ms | 21,626 |
| 5,120 | 22.4 GB | 0 | 0 | 0 | 3.87 GiB | 52.7, 52.3, 63.7 ms | 32,116 |
| 4,096 | 17.9 GB | 0 | 0 | 0 | 7.76 GiB | 52.9, 54.3, 71.1 ms | 56,473 |
| 5,120, 8 GiB held elsewhere | 22.4 GB | 0 | 16,552 | 461,725 | 0.06 GiB | 53.1, 52.9, 64.1 ms | 32,116 |
| 4,096, 8 GiB held elsewhere | 17.9 GB | 0 | 482 | 6,323 | 0.13 GiB | 53.9, 55.3, 72.9 ms | 56,473 |

Nothing was swapped out in any run, and the 1.4 GB of swap that was in use before the session stayed as it was.

6,144 is the largest capacity with no swap-out and no compression after warm-up, which is the plan's rule. It gets there with 0.2 GiB free at the lowest point and 5,546 pages compressed while the cache filled. 5,120 is the largest that compressed nothing during the whole run, and it leaves 3.9 GiB free. 6,857 does not fit: it was still compressing after warm-up.

The engine library keeps 5,120 as its default. Phase 5 lowered it to [4,096 slots](phase5-capacity.md#verify-the-m5-pro-scan-offline) above 16,384 positions on this machine. 6,144 passes only with nothing else running, since the first session below swapped half a gigabyte out at that capacity, and it bought no token time here: the medians are 52.9 and 52.7 ms. Phase 4.2 compared both capacities on the route traces. There 6,144 was 1.9 to 3.6 ms a token faster after warm-up, and the [default stayed at 5,120](phase4-device-comparison.md#memory) because memory was compressed.

With 8 GiB held by `mem_hog` neither capacity is free of compression after warm-up, though 4,096 comes close with 482 pages. So the default assumes that the model has the machine's memory mostly to itself.

The first session, at [`3610886`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/3610886), ran beside another session's benchmark:

| Slots | Cache | Swapped out after warm-up | Compressed after warm-up | Most swap in use | Token wall: median, mean, 95th | Lookups that missed |
|---:|---:|---:|---:|---:|---:|---:|
| 6,857 | 30.0 GB | 2,025,375 pages | 29,252,933 | 9.8 GB | 57.2, 65.1, 111.6 ms | 17,165 |
| 6,144 | 26.9 GB | 33,523 | 625,703 | 5.5 GB | 54.0, 55.1, 69.8 ms | 21,626 |
| 5,120 | 22.4 GB | 0 | 19,017 | 4.3 GB | 55.3, 59.6, 85.9 ms | 32,116 |
| 4,096 | 17.9 GB | 0 | 1,623,800 | 4.2 GB | 63.2, 64.3, 92.1 ms | 56,473 |
| 5,120, 8 GiB held elsewhere | 22.4 GB | 0 | 812,245 | 10.3 GB | 55.4, 57.4, 67.5 ms | 32,116 |
| 4,096, 8 GiB held elsewhere | 17.9 GB | 0 | 13,720 | 4.8 GB | 54.2, 55.8, 72.5 ms | 56,473 |

There 6,857 slots sent 33 GB to swap after warm-up, and the mean and the tail of the token time rose. 6,144 slots still swapped half a gigabyte. No row met "no compression", and 4,096 slots compressed more than 5,120, which the cache's size cannot explain. The other benchmark ran for the whole measurement and more than 4 GB of swap stayed in use, so that session says what happens when the memory is shared and not what the decoder needs.

Capacity changed the token time little at this length in either session. The same 7,000 positions missed 2.5 lookups a token at 6,857 slots and 8.1 at 4,096. On the quiet machine the median stayed between 52.7 and 55.0 ms, and only the 95th percentile moved, from 60 ms at the two larger capacities to 71 ms at 4,096.

### Not covered

The runs above left out two cases. `make -C stbl/metal/engine test-faults` has covered both since:

- **The check before every encode.** No test made it fire. Since `e5f3d1f` the `early_release` run also encodes against another layer's lease, and since `977e332` against another position's. Both must be refused.
- **Faults with prefetch on.** The slot faults ran without hints. Since `e5f3d1f` they also run with `--oracle` and with `--prefetch-fill`.

`e5f3d1f` also added the `nonfinite` fault. It replaces a head logit with a NaN, and the token must fail at `head`.

## Host checks

The decoder ran whole tokens on the private CPU stand-in of the dispatcher. Its model is a four-layer fixture with the real sizes where the kernels need them (hidden 2,048, experts of 1,024 by 2,048 and 2,048 by 512), written by the decode test and turned into F11 stores by the real converters. 40 positions were checked operation by operation, and their logits equal the host decode's at all 40: the stand-in computes the functions with the host's library. Runs with 16, 24 and 64 slots, 2, 4 and 8 readers, hinted routes and no trace gave the same bits. 14 positions passed under ASan and UBSan.

25 mutants of the decoder ran against this setup: a wrong vector at a site, a norm in the other order, a missing n-gram norm, a position off by one, a state not zeroed at a restart, routes of another layer, a lease not released, a QSA layer not split, the last largest logit taken in place of the first, a second rebuild, a guess hinted for the wrong layer. 24 were killed. The one that survives removes the refusal of a logit that is not finite, which no test input reached then. The `nonfinite` fault now does. 14 mutants of the row reader and the row plan ran against the reader's test. Two survived the first run, which of two failed rows a ticket reports and the length check of an n-gram shard, and each got a test.

## Not covered

The [decode report](phase4-m5pro-decode.md) of Phase 4.1.8 and 4.1.9 covers what this one left open: `run.py` through the C entry points, token times from a filled cache, the GPU time, and the token that differs from the Transformers capture.

## Reproduce

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"   # with its stores beside it as $CKPT.f11 and $CKPT.f11res
# One token ID a line: the prompt, then any reference predictions. PROMPT is the prompt's length.
# make runs in stbl/metal/engine, so the paths it gets are absolute.
make -C stbl/metal/engine decode CKPT="$CKPT" IDS="$PWD/ids.txt" MODE=correct TOKENS=$((PROMPT + 256)) CHECK_EVERY=7 \
    ARGS="--forced $PROMPT --digest '$PWD/a.digest' --routes '$PWD/a.routes'"
make -C stbl/metal/engine decode CKPT="$CKPT" IDS="$PWD/ids.txt" MODE=time TOKENS=$((PROMPT + 256)) \
    ARGS="--forced $PROMPT --pair scalar --capacity 1024 --readers 4 --digest '$PWD/b.digest'"
make -C stbl/metal/engine decode CKPT="$CKPT" IDS="$PWD/ids.txt" MODE=time TOKENS=$((PROMPT + 256)) \
    ARGS="--forced $PROMPT --oracle '$PWD/a.routes' --digest '$PWD/c.digest'"
cmp a.digest b.digest && cmp a.digest c.digest
make -C stbl/metal/engine test-faults CKPT="$CKPT" IDS="$PWD/ids.txt"
c++ -O2 -std=c++17 tests/metal/cache/mem_hog.cpp -o mem_hog
python3 tests/metal/decode/run_decode_capacity.py --decode stbl/build/metal/decode/decode \
    --kernels stbl/metal/compute/kernels.metal stbl/metal/compute/kernels_dense.metal stbl/models/qwen4_moe/metal/kernels_qwen4.metal \
    --ckpt "$CKPT" --ids long.txt --forced "$(wc -l < long.txt)" --tokens 7000 --context 8192 \
    --capacities 6857 6144 5120 4096 --json capacity.json   # and again with --hog ./mem_hog --hog-gib 8
```

The correct run took 5 to 7 minutes at 29 to 32 GB, most of it the host reference; a time run takes 35 seconds at 10.6 GB. The boundary run took 27 minutes. The raw logs stay in the measuring checkout's build directory.
