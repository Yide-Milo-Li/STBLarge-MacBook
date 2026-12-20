# Phase 4.1.6 — the decode loop on the device

**Qwen4-35B-A3B decodes token by token on Apple M5 Pro, and every operation of every checked position matches the ordered host reference.** 299 positions of the check 1 prompt (43 prompt tokens and 256 generated ones) ran with the routed experts streamed from the F11 store. 100 positions were checked operation by operation: 2.65 billion values, none unexplained. Four runs with another kernel pair, cache capacity, reader count and prefetch gave the same tokens and the same logits bit for bit.

**The tokens are the device's own, not the host decode's.** The device's `exp` is one ULP from the host's in places. The first vector that differs is one word of a GDN layer's output at position 2. From there the two runs drift apart: the device predicts the same token as the host decode at 269 of 299 positions, and it leaves the Transformers capture at the fifth generated token. The host decode agreed with that capture on all eight. This was expected of any second implementation, but it has not been classified token by token yet.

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

The GPU time is 42 to 44 ms where the Phase 4 plan expected 32 to 33 ms at full hits. The parts measured one at a time add up to about 34 ms: 15.6 ms of MoE, 9 ms of GDN bodies, 2.5 ms of QSA at a short context, 3.2 ms of sites, 3.4 ms of `lm_head`. The gap is open. A token is 41 short command buffers with the host between them, and the dense report found that GPU time reads longer when batches are separated. That is the first thing to test.

## Host checks

The decoder ran whole tokens on the private CPU stand-in of the dispatcher. Its model is a four-layer fixture with the real sizes where the kernels need them (hidden 2,048, experts of 1,024 by 2,048 and 2,048 by 512), written by the decode test and turned into F11 stores by the real converters. 40 positions were checked operation by operation, and their logits equal the host decode's at all 40: the stand-in computes the functions with the host's library. Runs with 16, 24 and 64 slots, 2, 4 and 8 readers, hinted routes and no trace gave the same bits. 14 positions passed under ASan and UBSan.

25 mutants of the decoder ran against this setup: a wrong vector at a site, a norm in the other order, a missing n-gram norm, a position off by one, a state not zeroed at a restart, routes of another layer, a lease not released, a QSA layer not split, the last largest logit taken in place of the first, a second rebuild, a guess hinted for the wrong layer. 24 were killed. The one that survives removes the refusal of a logit that is not finite, which no test input reaches. 14 mutants of the row reader and the row plan ran against the reader's test. Two survived the first run, which of two failed rows a ticket reports and the length check of an n-gram shard, and each got a test.

## Not covered

- **A measured decode time.** No warm cache, no quiet machine, no repeated runs. Phase 4.1.9 measures it.
- **The 10 ms of GPU time above the estimate.** Open, as above.
- **The token that differs from the Transformers capture.** Located to the device's function values in general, not classified for that token.
- **Faults and lifetimes.** Phase 4.1.7.
- **`run.py`.** The decoder is driven by its test. The C entry points are Phase 4.1.8.

## Reproduce

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"   # with its stores beside it as $CKPT.f11 and $CKPT.f11res
# One token ID a line: the prompt, then any reference predictions. PROMPT is the prompt's length.
make -C stbl/metal/engine decode CKPT="$CKPT" IDS=ids.txt MODE=correct TOKENS=$((PROMPT + 256)) CHECK_EVERY=7 \
    ARGS="--forced $PROMPT --digest a.digest --routes a.routes"
make -C stbl/metal/engine decode CKPT="$CKPT" IDS=ids.txt MODE=time TOKENS=$((PROMPT + 256)) \
    ARGS="--forced $PROMPT --pair scalar --capacity 1024 --readers 4 --digest b.digest"
make -C stbl/metal/engine decode CKPT="$CKPT" IDS=ids.txt MODE=time TOKENS=$((PROMPT + 256)) \
    ARGS="--forced $PROMPT --oracle a.routes --digest c.digest"
cmp a.digest b.digest && cmp a.digest c.digest
```

The correct run took 5 to 7 minutes at 29 to 32 GB, most of it the host reference; a time run takes 35 seconds at 10.6 GB. The boundary run took 27 minutes. The raw logs stay in the measuring checkout's build directory.
