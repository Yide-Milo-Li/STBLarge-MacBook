# Layer-wise prefill

`stbl_prefill` has two ways to run a prompt. In chunks, it takes eight positions at a time through all layers. Layer-wise, it takes a
longer span of the prompt through one layer, then through the next, and reads each expert of a layer once for all positions of the
span. Tokens, logits and the saved state are the same, bit for bit. Prompts of up to eight tokens always run as one chunk.

On the 48 GiB M5 Pro prompts run layer-wise, with every switch below except the packed activations, because that takes
[about a quarter of the time](results.md#overlapping-work-in-prefill). The exception are fewer than 40 tokens that continue a sequence
or find more than half of the expert cache empty. They run in chunks, which are [faster there](results.md#short-prompts).
`STBL_METAL_LAYER_PREFILL=0` takes chunks for every prompt, and `1` has no such exception. Other machines use chunks unless
`STBL_METAL_LAYER_PREFILL=1` is set, and there the other switches have to be turned on as well.

`STBL_METAL_LAYER_PREFILL_BYTES` is the extra memory a span may take. The default of 64 MiB holds 776 positions. If the budget does
not hold more than eight positions, the prompt runs in chunks. The library reads the switches at each call.

- `STBL_METAL_PREFILL_PIPELINE=1` starts the reads of the next group of experts while the GPU works on the current one. It pins two
  groups in the cache in place of one.
- `STBL_METAL_PREFILL_BATCH_SWIGLU=1` packs the activations of one submission into one dispatch.
  The default budget then holds 1,080 positions. This one is off by default on every machine.
- `STBL_METAL_PREFILL_DENSE_AHEAD=1` gives the GPU the [next dense tiles](#dense-tiles-ahead) before it has finished the ones
  before. It needs no extra memory.
- `STBL_METAL_PREFILL_WIDE=1` makes those tiles [twice as wide](#wide-tiles). It does nothing without the switch above.
- `STBL_METAL_PREFILL_EXPERTS_AHEAD=1` and `STBL_METAL_PREFILL_READS_AHEAD=1` overlap more of the work, as described
  [below](#work-ahead).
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

## Work ahead

Without these two switches the CPU waits for each submission of a layer's experts before it encodes the next. The reads of the
experts begin after the last position of the span has passed the layer's attention and router.

`STBL_METAL_PREFILL_EXPERTS_AHEAD=1` keeps two submissions of 64 expert projections on the GPU while the CPU encodes a third. They
write into one buffer, so the GPU runs them one after the other. A group of experts gives its slots back after its last submission.
Only then are slots taken for the group after the next. At most two groups are pinned, and the same experts are read and evicted as
without the switch.

`STBL_METAL_PREFILL_READS_AHEAD=1` starts the read of an expert as soon as a tile of eight positions routes to it. The read runs
beside the attention of the positions that follow. It takes the slot of an expert of another layer, because any cached expert of this
layer may still be needed. This can cost a few more reads. The first layer and the n-gram layer wait for small reads in each tile,
which would queue behind the experts, so they keep the old order. Layers with [tiered KV](tiered-kv.md) rows in the file do as well.
The switch takes 129 bytes per expert of a layer out of the span's budget, 33 KB for this model. It has no effect if that would
shorten the span.

The routes of two prompts of 4,096 tokens, recorded on the M5 Pro, were replayed on the
engine's cache, retention and scheduler. Without the switches the replay reads as many experts as the Mac did, for example 32,740 for
code with 2,935 slots. A span of 776 positions uses 190 (code) and 176 (prose) of the 256 experts of a layer:

| Tiles routed | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experts known, code | 16% | 24% | 34% | 45% | 62% | 79% |
| Experts known, prose | 18% | 25% | 36% | 50% | 67% | 79% |

| Reads ahead, with retention | Slots | Reads | Started early | Reads of the next 32 tokens |
| --- | ---: | ---: | ---: | ---: |
| Code | 2,935 | 32,740 → 32,842 | 95% | 1,383 → 1,385 |
| Code | 3,927 | 28,122 → 28,198 | 95% | 803 → 804 |
| Prose | 2,935 | 28,857 → 29,013 | 94% | 587 → 589 |
| Prose | 3,927 | 24,331 → 24,392 | 94% | 221 → 220 |

Most of a layer's experts were also used by the span before. Reading those before the first tile did not help in the replay. The ones
without a slot are the rarely used ones, and 14% to 29% of such reads were not needed. One routed tile already names more experts than
the drive can read until the next tile.

## What it costs

The first 4,096 tokens of `lbv2-66f39aa7` on the M5 Pro with 48 GiB, drafts off, 4,096 slots, each setting twice. The numbers are the
means of the two runs. The last two columns give the speed of the first 128 tokens after the prompt and the next 128.
These runs predate retention, the faster decode of later builds and the work ahead. Newer runs compare
[chunks with layer-wise prefill](results.md#layer-wise-prefill-by-default) and that with
[what is now the default](results.md#overlapping-work-in-prefill).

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

## Dense tiles ahead

A layer starts with its dense tiles: attention, router and shared expert for eight positions each. Without this switch the engine
submits one tile, waits for it, copies its results, chooses its routes and only then encodes the next, and the GPU has nothing to do
in between. `STBL_METAL_PREFILL_DENSE_AHEAD=1` puts up to four tiles into a command buffer and keeps a second one queued behind it.
The CPU takes the results of a buffer while the GPU runs the next.

- The kernels read and write the span itself, so there is nothing to copy between two tiles. The router's logits take the
  rows of the previous layer's output, which the tile has just read.
- The recurrent state of the GDN layers passes from tile to tile on the GPU, as before.
- A QSA layer runs ahead only if the GPU selects its key groups (`STBL_METAL_COMPACT_QSA`) and, with
  [tiered KV](tiered-kv.md), until the window first moves rows to the file. After that it goes tile by tile.
- The embedding and n-gram rows of a whole span are read in advance, those of the next span while the current one runs.
- The sums of the routed experts of a tile are at the head of the command buffer with that tile in the next layer.

What the CPU writes for a tile while the GPU works on earlier ones needs a place of its own. Layer-wise prefill uses
one layer's part of the decoder's work buffer for all GDN layers and one for all QSA layers, and borrows the others. So neither the
span nor the expert cache gets smaller. A layer without enough room to borrow goes tile by tile.

## Wide tiles

`STBL_METAL_PREFILL_WIDE=1` lets dense tiles ahead take sixteen positions. The speed of a dense tile depends on how fast the GPU
reads the weights, and sixteen positions share one read of each large matrix where two tiles of eight need two. Median GPU times on
the 48 GiB M5 Pro for sixteen positions, from a benchmark of the projections alone:

| Matrix | Uses in a GDN layer | Twice eight, µs | Sixteen, µs |
| --- | ---: | ---: | ---: |
| `in_proj_qkv`, 8,192 x 2,048 | 1 | 249.0 | 167.4 |
| `in_proj_z`, 4,096 x 2,048 | 1 | 130.3 | 90.9 |
| `out_proj`, 2,048 x 4,096 | 1 | 126.6 | 87.1 |
| `input_mix_weight_up`, 8,192 x 256 | 2 | 39.4 | 31.7 |
| `input_mix_weight_down`, 256 x 8,192 | 2 | 78.2 | 56.9 |
| Shared expert, gate and up, 1,024 x 2,048 | 1 | 34.6 | 24.6 |
| Shared expert, down, 2,048 x 512 | 1 | 21.6 | 14.1 |
| Router, 256 x 2,048 | 1 | 21.6 | 15.9 |
| All of them | | 819.1 | 577.2 |

A whole prompt of 4,096 tokens takes [17% less time](results.md#overlapping-work-in-prefill) with them.
`make -C stbl/metal/engine bench-bf16-tiles` measures both for every shape. The routed experts keep groups of eight: in F11 a shared
read for sixteen saved at most 7% of the GPU time.

- The other steps of a tile already took all of its positions in one dispatch each. The recurrence of a GDN layer goes through them in
  order inside its kernel, so the results do not depend on the width of a tile.
- A QSA layer takes wide tiles from the start of an index group on, and only if the GPU selects the key groups. The attention runs the
  same kernels with sixteen columns. With [tiered KV](tiered-kv.md) the tiles become narrow before the window first moves rows to the file.
- The n-gram layer, the last positions of a span and a tile without room keep eight positions.
- The memory comes from the work buffer, as before. The areas of two GDN layers in a row form one for wide tiles, and what the CPU
  writes takes the same space for half as many tiles of twice the size. Neither the span nor the expert cache gets smaller.

## Segmented LRU in decode

Segmented LRU favors experts used again during decode. Hits can move into a protected segment covering at most three
quarters of the cache. The other slots absorb new reads. Both segments remain eligible for eviction.

With MTP it is on by default, except on the 48 GiB M5 Pro, where [fading counts](#fading-counts-in-decode) take its place
unless `STBL_METAL_DECODE_SLRU` is set. Protection starts at the first decode forward that finds the expert cache full, also
after a session load or an append. The limit adapts: each miss lowers it by five slots and each hit raises it by two,
up to the three quarters. An expert that a [guess](expert-cache.md#guesses-in-decode) has read in time changes
nothing. A working set that no longer matches the text gives its slots back while more than two in seven of the other
lookups miss. Set `STBL_METAL_DECODE_SLRU=0` before opening the model to keep plain LRU.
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

## Fading counts in decode

With `STBL_METAL_DECODE_FADE=1`, set before opening the model, the cache evicts by how often an expert was used lately instead
of by its last use. This is the default on the 48 GiB M5 Pro ([measured](results.md#gated-guesses)) unless
`STBL_METAL_DECODE_SLRU` is set, and off elsewhere. It needs MTP and `STBL_METAL_PREFETCH_FILL` off, and has no effect otherwise.
With `STBL_METAL_DECODE_FADE=1` the other switch has no effect.

Every expert has a score, with a slot or without, and the lowest score among the slots goes first. At each lookup of a layer:

- The scores of its 256 experts fade to 93%.
- A routed expert gains 1. One that just missed gains up to 0.3: nothing at the 32nd logit of the layer's router, 0.3 from
  the eighth on, in its best column. An expert that came close is likely to come soon.
- No score grows above 4, and scores fade faster while more than 28% of the lookups find an expert that was not in the cache
  before. Without these two limits the experts of an old topic would outlive those of a new one.

A guess that proves wrong has a low score already and needs no rule of its own. Experts of the draft layer, if the cache holds
them, count as one more layer, without the gain for a near miss.

Counting starts at the first decode forward, from the order the prompt left: 1 for the expert used last, down to 0. Until
then, and for every prompt, the cache evicts by LRU as always. A reset, a loaded session or another prompt ends the count, and
the LRU goes on from the order of the scores. Neither change moves a slot in that order, which is also the order of the saved
cache keys. The scores themselves are not saved.

The output does not depend on the switch. `stbl_metal_decode_protection_limit` returns the same number as with segmented LRU
while uses are counted, although no slot is protected. With `STBL_METAL_WAIT_STATS=1` the engine prints the lookups it
counted and their CPU time when it closes:

```text
[metal-fade] main lookups N cpu_us_each T
```

## Diagnostics

`stbl_metal_prefill_stats(model, out, count)` writes up to five numbers about the last prompt: spans, positions of a full span, bytes
of the shared buffer, cache slots, and whether the block checks ran in parallel. The first three are zero after a prefill in chunks.

`make -C stbl/metal/engine test-layer-prefill test-prefill-pipeline test-prefill-ahead CKPT=FIXTURE` runs the failure cases on a small
converted checkpoint. The last two go through every combination of the three switches that overlap work. A checkpoint whose last layer
is a GDN layer shows more of them than one that ends with a QSA layer. With `STBL_METAL_PREFILL_WIDE=1` `test-prefill-ahead` also uses
wide tiles. That needs the larger model of `--write-deep-fixture`. `stbl/metal/tests/decode/test_layer_prefill.py` compares both ways of
prefill on a library and a checkpoint.
