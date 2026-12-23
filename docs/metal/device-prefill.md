# Layer-wise prefill for the Qwen4 Metal decoder

`STBL_METAL_LAYER_PREFILL=1` enables a prototype in `stbl_prefill` for prompts longer than eight tokens. The library reads the switch at each call. Any other value keeps the default chunked forward. Short prompts, stream or route dumps, single steps and verification blocks keep their existing paths.

## What runs on the device

The [pass](../../stbl/models/qwen4_moe/metal/layer_prefill.cpp) visits each main layer once per span. It feeds up to eight positions at a time through the existing Metal encoders. Each tile folds its GDN deltas and advances the QSA and PLE rings before the next tile uses them. Where the host selects the QSA blocks, it reads the scores only after the front submission completes. The M5 Pro's [parallel attention](m5pro-attention.md#attention) selects in the same submission. It also reads the router logits and keeps each position's ranked routes.

The [CPU scheduler](../../stbl/models/qwen4_moe/metal/reference/prefill.h) groups all tiles of the layer by expert. It orders resident keys first, then misses by decreasing use count and ascending ID. The device pass borrows at most the cache's acquisition limit at once. The real cache controls slot placement and eviction in acquisition order. It does not implement the reference simulator's position-based recency or issue next-layer prefetch guesses during the pass. The last tile's MTP flush also ends inside the pass. The first draft after it is not charged for that time and, with `STBL_METAL_PREFETCH_FILL=1`, gets no expert hint.

Each lease stays pinned through the last submission that reads it. A submission holds up to eight positions' worth of routed ranks. It encodes every gate/up projection, then every SwiGLU, then every down projection, so the concurrent encoder needs two barriers rather than two per rank. Each result goes to its original position and rank. The device reduces ranks in router order, combines the shared expert and carries the residual, injection coefficients and MoE output into the next layer. The host copies those fields between the span and the decoder's tile buffers while both are idle.

On the measured M5 Pro profile, a lease can now use [grouped F11 projections](forward-f11-columns.md) for up to eight uses of the same expert. Groups never cross a submission or lease boundary. The reduction submits up to 64 rows together, encoding independent sums before their dependent combines.

Prompts of at least 64 positions use the chunked path's finite-range test. On a qualified device it checks the BF16 head once per prompt and the mixer output of each intermediate tile before skipping its vocabulary projection. An outlier forces the full projection and logit scan. The last tile of the last span always runs both. With MTP enabled, each true successor completes the preceding draft row. The final streams remain in carry for the next call. The prompt has no reversible suffix.

## Space and recovery

`STBL_METAL_LAYER_PREFILL_BYTES` sets the extra span budget in unsigned decimal bytes. The default is 64 MiB. It covers the shared buffer, route selections, expert groups, position/rank pairs and the scheduler's membership table. The existing tile buffers, cache, persistent history and state, fixed-size dispatch temporaries and allocator overhead are outside that budget. The same storage serves all layers. A span that ends before the prompt ends takes a whole number of eight-position tiles.

If the budget cannot hold a span longer than one tile or the initial buffer allocation fails, the decoder uses chunked prefill before committing the previous block. Zero disables the pass. Invalid byte counts fail before consuming input. Once the pass starts, a failure stops decoding until reset or state restore. If a submission loses its completion notification, the decoder retains the buffer, quarantines any live lease and requires a reopen.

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

At `8e9dbb4` the M5 Pro passed the 17-, 129- and 2,052-position checks with drafts off and on. Four fresh processes ran 4,096 input positions in off/on/on/off order, with 5,120 slots and drafts off. The layer pass averaged 109.857 seconds against 100.379 seconds for chunked prefill, 9.44% longer despite fewer lookups. Lookup counts include hits. Repeat that comparison on the revised path before drawing any performance conclusion or changing the default.
