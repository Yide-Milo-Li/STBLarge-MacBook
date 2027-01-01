# Layer-wise prefill

`stbl_prefill` has two ways to run a prompt. In chunks, it takes eight positions at a time through all layers. Layer-wise, it takes a
longer span of the prompt through one layer, then through the next, and reads each expert of a layer once for all positions of the
span. Tokens, logits and the saved state are the same, bit for bit. Prompts of up to eight tokens always run as one chunk.

On the 48 GiB M5 Pro prompts run layer-wise, with the pipeline and the retention below, because that takes
[about half the time](results.md#layer-wise-prefill-by-default). The exception are fewer than 64 tokens that continue a sequence or
find more than half of the expert cache empty. They run in chunks, which are [faster there](results.md#short-prompts).
`STBL_METAL_LAYER_PREFILL=0` takes chunks for every prompt, and `1` has no such exception. Other machines use chunks unless
`STBL_METAL_LAYER_PREFILL=1` is set, and there the pipeline and the retention have to be turned on as well.

`STBL_METAL_LAYER_PREFILL_BYTES` is the extra memory a span may take. The default of 64 MiB holds 776 positions. If the budget does
not hold more than eight positions, the prompt runs in chunks. The library reads the switches at each call.

- `STBL_METAL_PREFILL_PIPELINE=1` starts the reads of the next group of experts while the GPU works on the current one. It pins two
  groups in the cache in place of one.
- `STBL_METAL_PREFILL_BATCH_SWIGLU=1` packs the activations of one submission into one dispatch.
  The default budget then holds 1,080 positions. This one is off by default on every machine.
- `STBL_METAL_PREFILL_RETAIN=1` ranks experts by when each layer last used them. This can avoid rereading early
  layers on the next span and on the first decode steps. It does no extra reads at the handoff.

Set retention before opening the model, especially with `--reserve`. The recency table uses eight bytes per
expert across all layers including MTP, plus four bytes per cache slot. At 2,900 slots with MTP that is
95,568 bytes. Retention cannot displace an expert slot or shorten a span. With `--kv-policy auto` and
a tiered layout, the unpacked path also counts job descriptors against the scratch limit. If space
is tight, it can store the last 64 output rows in rank storage that the first reduction has finished
reading. This requires at least 128 rows of capacity. If the table still cannot fit the existing span,
prefill skips retention.
The same fallback applies on append, with prefetch enabled, with active leases or reads, or if the cache already fits
all main experts. The policy needs room for one position across all layers beyond its live leases.

The optional `stbl_metal_expert_io` query returns slot bytes, the bytes of a resident list of all exceptions, cumulative expert read bytes
and failed loads, then the retention target and missing keys at the last prefill handoff. Read bytes include preloads
and prefetches. A missing key costs a read only if a subsequent step requests it.

To compare retention with eight-position prefill on Qwen4, use a matching library and a text file of token IDs.
The 3 MiB limit below produces two 32-position spans and a one-position tail. The test checks that retention ran
and compares the token, logits, saved session and continuation. Add `--draft` to check fixed-width MTP as well.

```sh
STBL_METAL_ROOT="$PWD/stbl" STBL_METAL_PREFILL_PIPELINE=1 STBL_METAL_PREFILL_BATCH_SWIGLU=0 \
  python3 -B stbl/metal/tests/decode/test_layer_prefill.py --retain --lib stbl/libstbl-metal-qwen4.dylib \
    --ckpt "$CKPT" --ids "$IDS" --positions 65 --capacity 512 --budget 3145728
```

## What it costs

The first 4,096 tokens of `lbv2-66f39aa7` on the M5 Pro with 48 GiB, drafts off, 4,096 slots, each setting twice. The numbers are the
means of the two runs. The last two columns give the speed of the first 128 tokens after the prompt and the next 128.
These runs predate retention and the faster decode of later builds. [Newer runs](results.md#layer-wise-prefill-by-default) compare
chunks with what is now the default.

| Setting | Prefill, s | Prefill, tok/s | First 128, tok/s | Next 128, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Chunks | 95.2 | 43.0 | 17.7 | 18.4 |
| Layer-wise, 64 MiB | 58.5 | 70.0 | 17.2 | 18.4 |
| And the pipeline | 49.7 | 82.4 | 17.3 | 18.6 |
| And the pipeline and one activation | 46.2 | 88.6 | 16.8 | 18.4 |

**All three make the first 128 tokens after the prompt slower**, by 3%, 2% and 5%. After that the difference is within 1%. Larger
budgets cost more there: with 128, 192 and 384 MiB the first 128 tokens were 11%, 17% and 21% slower. Those runs are from an earlier
session with 5,120 slots, before the [shared weight reads](results.md#shared-weight-reads).

The table is from one prompt. In that earlier session macOS compressed memory
during the longer comparisons, so the table excludes them.

## What retention changes

On a 48 GiB M5 Pro, keeping experts across spans improved prefill and the first 128 tokens of prose
relative to the same pipeline with retention off.
By tokens 129 through 256, both settings read the same number of experts in all three cases below.
The change in time in that window was smaller than the variation between repeat runs.

The table compares the same F11 pipeline with retention off and on at `3d95c416`. Each run started with an empty expert
cache of 3,072 slots, a 64 MiB span budget and an 8,192-position context. Each 4,096-token prompt repeated either
1,556 tokens of prose or 295 tokens of code. Less repetitive prompts may see less reuse.

| Input | Prefill slot reads | Prefill, tok/s | First 128, tok/s | Next 128, tok/s | Fewer logical GiB per run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 44,354 → 30,620 | 81.66 → 90.57 | 19.67 → 21.13 | 21.22 → 21.04 | 59.49 |
| Code | 35,621 → 21,351 | 82.93 → 90.29 | 18.56 → 18.78 | 19.53 → 19.28 | 59.35 |
| Prose with MTP | 44,354 → 30,620 | 81.27 → 89.79 | 35.36 → 39.04 | 37.29 → 37.25 | 59.98 |

Each row ran off, on, on, off in separate processes. Rates divide total tokens by total time for each setting.
Prompt logits, generated tokens and final saved state matched within each row. The last column counts expert slot
reads over all three phases at 4,374,528 bytes per slot. Physical SSD traffic can differ.

Two further prose comparisons without drafts held the total allowance for slots and span storage fixed.
Using the 64 MiB pipeline with retention instead of eight-position prefill with 3,087 slots raised prefill
from 36.20 to 90.50 tok/s. Decode matched the eight-position schedule within repeat variation in both windows.
Combined decode reads rose from 3,249 to 3,307 slots.

With retention on both sides, enabling `STBL_METAL_PREFILL_BATCH_SWIGLU=1` and packing the prompt into one
242 MiB span left 3,029 slots. Prefill rose from 90.56 to 94.93 tok/s, but both decode windows slowed
by more than the repeat variation. The 64 MiB budget keeps the extra 43 slots for decode.

## Segmented LRU in decode

Segmented LRU favors experts used again during decode. Hits can move into a protected segment covering at most three
quarters of the cache. The other slots absorb new reads. Both segments remain eligible for eviction.

With MTP it is on by default. Protection starts at the first decode forward that finds the expert cache full, also
after a session load or an append. The limit adapts: each miss lowers it by five slots and each hit raises it by two,
up to the three quarters. A working set that no longer matches the text gives its slots back while more than two in
seven lookups miss. Set `STBL_METAL_DECODE_SLRU=0` before opening the model to keep plain LRU.
[Measurements](results.md#segmented-lru-with-drafts) cover three texts.

Without MTP it is off by default and the limit does not adapt. It needs layer-wise prefill with retention. Set
`STBL_METAL_DECODE_SLRU=1` before opening the model and pass the whole prompt in one `stbl_prefill` call starting at
position zero. The library may split that call into several spans. Protection starts after retention succeeds.

Prefetch during fill disables segmented LRU, [guesses in decode](expert-cache.md#guesses-in-decode) do not. A reset, successful state load or another
`stbl_prefill` call clears protection. With MTP off, appending at a nonzero position does not activate it. In
particular, a server that loads a saved prefix or splits a prompt across calls can then reach decode with ordinary
LRU. The query `stbl_metal_decode_protection_limit(model)` returns the maximum protected slot count, or zero when
inactive. The number of protected keys can be smaller.

On the 48 GiB M5 Pro at `cc6668f9`, both settings used the same retained pipeline, 3,072 slots, a 64 MiB span
budget and serial CRC. Each prompt above ran with MTP off in four fresh processes, in off, on, on, off order.
The first and second windows each contain 512 generated tokens. Rates use total tokens over total time.

| Input | Decode slot reads, 1,024 tokens | First 512, tok/s | Next 512, tok/s | Overall, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Prose | 16,944 → 15,867 | 20.14 → 20.51 | 19.43 → 20.08 | 19.78 → 20.29 |
| Code | 19,592 → 17,627 | 19.24 → 19.62 | 18.99 → 19.54 | 19.11 → 19.58 |

The runs saved 4.39 GiB and 8.01 GiB of logical expert reads respectively. Prefill read counts, prompt logits,
generated tokens and final saved state matched within each comparison. Each pair of runs used the same
repeated training input. This small screen does not establish a gain for other capacities, prompts or HTTP traffic.

To check activation and continuation, use the same checkpoint and token IDs as above. Repeat with `--draft`
and without the variable to check that MTP activates protection in decode instead of at the end of the prompt.

```sh
STBL_METAL_ROOT="$PWD/stbl" STBL_METAL_PREFILL_PIPELINE=1 STBL_METAL_DECODE_SLRU=1 \
  python3 -B stbl/metal/tests/decode/test_layer_prefill.py --retain --lib stbl/libstbl-metal-qwen4.dylib \
    --ckpt "$CKPT" --ids "$IDS" --positions 65 --capacity 512 --budget 3145728
```

## Diagnostics

`stbl_metal_prefill_stats(model, out, count)` writes up to five numbers about the last prompt: spans, positions of a full span, bytes
of the shared buffer, cache slots, and whether the block checks ran in parallel. The first three are zero after a prefill in chunks.

`make -C stbl/metal/engine test-layer-prefill test-prefill-pipeline CKPT=FIXTURE` runs the failure cases on a small converted
checkpoint, and `stbl/metal/tests/decode/test_layer_prefill.py` compares both ways of prefill on a library and a checkpoint.
