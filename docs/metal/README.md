# Qwen4-35B-A3B on Apple silicon

The Metal engine runs `Qwen/Qwen4-35B-A3B` in BF16 with its experts read from the SSD. It has the C interface of the CUDA engine
(`stbl.h`), so `stblarge run`, `stblarge serve`, `stbl/run.py` and `scripts/bench_suite.py` use it as they use CUDA. It was tested on
one machine, a Mac with an M5 Pro and 48 GiB of memory, macOS 27.3. [results.md](results.md) has the measurements.

## Install

Use native arm64 Python 3.12 or later, the Xcode command line tools and a Mac with Metal Shading Language 3.2. Follow the
[Python setup](../../README.md#use-it) through the editable install, then run this from the repository root:

```sh
make -C stbl/metal/engine install
stblarge doctor
stblarge list
```

The build installs `stbl/libstbl-metal-qwen4.dylib`, the backend `metal-qwen4` of `stbl/backends.py`, and puts the converters and the
verifier in `stbl/build/metal/weights`. Run the same command after updating the checkout.

The library compiles its shaders at each open. It looks for them beside its own file, in `metal/compute` and
`models/qwen4_moe/metal`. `STBL_METAL_ROOT` names another `stbl` directory that holds them.

## First run

```sh
stblarge run Qwen/Qwen4-35B-A3B
stblarge serve Qwen/Qwen4-35B-A3B
```

A local checkpoint directory works in place of the name. The loader takes the revision that
[model.json](../../stbl/models/qwen4_moe/model.json) pins. It knows a revision by the name and links of a Hugging Face cache snapshot,
or by the notes that `hf download --local-dir` leaves for each shard. A directory copied without those notes is refused, and
`stblarge doctor` prints the `hf download` command that checks its files and writes the notes.

The first run makes the expert store `$CKPT.f11` and the resident matrices `$CKPT.f11res` beside the checkpoint.
Their binaries take 46.85 GB and 2.58 GB respectively, including the index and exception bytes.
Both keep the exact bits of the released weights. The converters leave 100 GB of the disk free. The server answers HTTP 503 until
the stores are ready. Later starts reuse them. An interrupted conversion goes on where it stopped when the command is repeated.

Metal needs both stores, so leave `STBL_F11` and `STBL_F11_RES` unset or at `1`. The stores belong to one `config.json` and one set of
shard headers. If the load says that a store does not match, move the store away and run the command again.

F11 preserves the original BF16 words. Keep the checkpoint for verification and raw tensors. A routed expert takes
4,374,528 bytes and about 89 KB of [exceptions](expert-cache.md#exceptions) to read on a cache miss, down from
6,291,456 bytes in BF16. The index also takes space. To check the data and measure the stores, set `CKPT` to the
absolute checkpoint path and run

```sh
make -C stbl/metal/weights verify CKPT="$CKPT" MODE=full JSON="$PWD/f11-full.json"
```

Check `passed` and the coverage counts. The report's `store_bytes.expert.binary_total` includes the layers, index and
exception list. Resident matrices expand to BF16 on load, where the kernels for several positions are faster. The
[output head](results.md#output-head-in-f11) is packed again on the M5 Pro. The router and shared expert reuse the verified copies.

On the pinned checkpoint, the two stores represent 69.61 GB of BF16 data in 49.43 GB, a 28.99% reduction.
A full comparison on an M5 Pro matched all 20,992 expert blocks and 564 resident matrices word for word,
including the draft layer. The scan used a separate verifier build with page-aligned source reads. The engine
did not use that reader. The figures exclude manifests, the original checkpoint and 820 tensors outside the comparison.

On macOS, add `UNCACHED=1` to this command for a one-pass comparison with file caching and read-ahead disabled
on the weight descriptors. The verifier reports `uncached_reads: true` only after applying both settings.
This may slow a scan, especially on repeated runs. The same bytes are compared, and macOS may still compress memory.

## Memory

The experts share one buffer with 4,374,528 bytes per slot, and a second one with 116 KB per slot for their
[exceptions](expert-cache.md#exceptions). Without a cache limit, both `run` and `serve` use these defaults.

| Machine | Context | Slots | Buffer |
| --- | --- | ---: | ---: |
| M5 Pro, 48 GiB | up to 16,384 positions | 4,096, with drafts 3,927 | 17.9 and 17.2 GB |
| M5 Pro, 48 GiB | above | 3,840, with drafts 3,671 | 16.8 and 16.1 GB |
| Others | any | 5,120 | 22.4 GB |

Use `--reserve GIB` to leave more memory in the startup budget for other applications. For example,

```sh
stblarge run Qwen/Qwen4-35B-A3B --reserve 12
stblarge serve Qwen/Qwen4-35B-A3B --reserve 12
```

After loading the main weights, Metal estimates available memory from free and file-backed pages. It subtracts the
remaining decoder buffers, the engine's headroom (4 GiB plus 4 KiB per context position), the requested reserve
and any session budget. The decoder estimate includes the draft layer when enabled. With tiered KV it counts
the hot rows and shared staging buffers instead of keeping the entire KV history in memory.
Metal fits whole slots into what remains, up to the default above. A smaller cache can mean more SSD reads.
If even the [minimum set of slots](expert-cache.md#capacity) will not fit, startup fails with the required count.

A small reserve can leave the slot count unchanged, because the default slots may already leave that much. By the memory
measured on the idle 48 GiB M5 Pro, the budget starts to shrink the cache at about 8 GiB for a chat with the default
context, and at about 10 GiB for one prompt at 16,384 or 32,768 positions. A smaller `--reserve` changes nothing there.
With `--reserve 12`, one prompt had 3,551 slots at 16,384 positions and 3,432 at 32,768. When other applications
already hold memory, the cache shrinks at a smaller reserve.

On the 48 GiB M5 Pro the draft layer has [copies of weights in 4 bits](#drafts-in-4-bits). They take 739,049,536 bytes, which come
out of the default slots (169 fewer) and count as a buffer still to allocate where memory limits apply. `--experts N` keeps N slots, and
the copies come on top. Without drafts there are no copies.

The engine reports the budget and slot count at startup. It does not resize the cache later or guarantee that macOS
will keep that much memory free. Other applications and temporary allocations can still cause swapping.

- `--reserve 0` keeps the default slots unless another limit is set. `STBL_GLOBAL_RESERVE_GIB` is the reserve of a command
  without `--reserve`.
- `serve --headroom GIB` replaces the engine's own headroom. `--reserve` adds to it. A positive `--cache-max-gib GIB`
  also caps the slot buffer. When only a cap is supplied, `serve` leaves 15 GiB free, as on CUDA.
- The corresponding variables are `STBL_CACHE_HEADROOM_GIB` and `STBL_CACHE_MAX_GIB`. With limits active,
  interactive chat and the server also budget 2 GiB for sessions by default (`serve --session-budget-gib`).
  `STBL_ENGINE_RESERVE_GIB` overrides that session allowance. Use finite, nonnegative values for all budgets,
  including `--session-budget-gib` when no other limit is set.
- In `stblarge run`, `stblarge serve` and `stbl/run.py`, a positive `--experts N` fixes the slot count and takes
  precedence over automatic limits. Zero leaves sizing automatic. Each 256 slots cost 1,096 MiB.
  Rebuild an older Metal library before using limits or tiered KV.

## Options

Use `--kv-policy auto` with `run` or `serve` to budget KV and expert slots together above a 32K context.
The default keeps all rows resident. Use `--kv-policy tiered` for a fixed window or `--kv-policy resident`
to ignore an inherited window.

The experimental [tiered KV cache](tiered-kv.md) keeps recent BF16 rows in memory and reads selected older rows from
a private file. `STBL_METAL_KV_HOT` sets the window in tokens. Leave it unset for the resident cache.

`stblarge run` and `stblarge serve` draft with the checkpoint's MTP layer, as on CUDA. The output is the same with and without
drafts. The library also reads these variables. Segmented LRU is on with drafts, those marked with a star are on for the M5 Pro,
and the others are off by default.
Set to `1` they turn on, and to `0` they turn off. The output is the same either way.

| Variable | Effect |
| --- | --- |
| `STBL_METAL_LAYER_PREFILL` * | [Layer-wise prefill](prefill.md). On for the 48 GiB M5 Pro, like its parts marked with a star below |
| `STBL_METAL_LAYER_PREFILL_BYTES=N` | Its extra memory in bytes, 64 MiB when unset |
| `STBL_METAL_PREFILL_PIPELINE` * | With it: reads the next experts while the GPU works |
| `STBL_METAL_PREFILL_RETAIN` * | With layer-wise prefill, keeps recently routed experts across spans and into decode |
| `STBL_METAL_DECODE_SLRU` | [Segmented LRU](prefill.md#segmented-lru-in-decode): on by default in decode with MTP, but on the 48 GiB M5 Pro only if set. Without MTP, `1` turns it on after a single retained prefill. Needs `STBL_METAL_PREFETCH_FILL` off |
| `STBL_METAL_DECODE_FADE` * | [Fading counts](prefill.md#fading-counts-in-decode) in place of segmented LRU: evicts the expert with the fewest recent uses. Needs MTP and `STBL_METAL_PREFETCH_FILL` off |
| `STBL_METAL_PREFILL_BATCH_SWIGLU=1` | With it: one activation for a whole submission |
| `STBL_METAL_PREFILL_DENSE_AHEAD` * | With it: [the next tiles of a layer are queued](prefill.md#dense-tiles-ahead) while the GPU runs the ones before |
| `STBL_METAL_PREFILL_WIDE` * | With dense tiles ahead: [tiles of sixteen positions](prefill.md#wide-tiles) in place of eight |
| `STBL_METAL_PREFILL_EXPERTS_AHEAD` * | With it: [expert batches that follow each other](prefill.md#work-ahead) on the GPU without waiting for the CPU |
| `STBL_METAL_PREFILL_READS_AHEAD` * | With it: [reads a layer's experts](prefill.md#work-ahead) as soon as its first positions are routed |
| `STBL_METAL_PREFETCH_FILL=1` | Reads likely experts of the next layer while the cache still has free slots |
| `STBL_METAL_PREFETCH_DECODE` * | [Guesses in decode](expert-cache.md#guesses-in-decode): after the prompt, reads the likely experts of the next layer while the GPU works. On for the 48 GiB M5 Pro from 1,024 slots |
| `STBL_METAL_GUESS_GATE` * | With them: starts a guess only if its read ends [before the next lookup](expert-cache.md#guesses-in-decode), reads less likely experts, and learns for each expert what the guessed logits lack |
| `STBL_METAL_KEEP_WARM` * | Tiny submissions [keep the GPU awake](results.md#a-gpu-that-stays-awake) while a layer waits for expert reads |
| `STBL_METAL_COMPACT_QSA` * | [QSA over the selected groups](results.md#qsa-over-the-selected-groups): works on the selected groups of four positions alone and selects them on the GPU at any length, in the main layers and the draft layer |
| `STBL_METAL_EARLY_EXPERTS` * | The GPU computes a layer's [ready experts](expert-cache.md#ready-experts-first) while the others are read |
| `STBL_DRAFT_RETRY=1` | Offers a draft again some rounds after the draft rule stopped drafting |
| `STBL_METAL_BF16_TILES` * | [Shared weight reads](results.md#shared-weight-reads): each weight of a large BF16 matrix is read once for up to eight positions |
| `STBL_METAL_F11_COLUMNS` * | Positions that route to the same expert share one dispatch |
| `STBL_METAL_WAIT_STATS=1` | Prints where the time between submissions went when the engine closes, and with drafts how many were computed, offered and accepted and what one cost |
| `STBL_METAL_F11_HEAD` * | Keeps the [output head](results.md#output-head-in-f11) in F11. Needs the one above |
| `STBL_METAL_DRAFT_Q4` * | Computes [drafts in 4 bits](#drafts-in-4-bits). On for the 48 GiB M5 Pro |

### Drafts in 4 bits

The main model verifies every draft with the exact weights. So a draft can use less precise ones without a change of the output: only
the share of drafts that are right can change. On the 48 GiB M5 Pro, or with `STBL_METAL_DRAFT_Q4=1`, the engine
makes these copies when it opens, in less than a second:

- The output head, 1,152 bytes a token instead of 2,832 in F11. Its logits only name eight candidates. The CPU scores those again with
  the exact rows, so the [draft rule](../../stbl/metal/engine/draft_rule.h) learns from exact margins.
- All 256 experts of the draft layer, 1,769,472 bytes each. Up to eight threads read one each from the F11 store, and the open fails
  if an expert cannot be read or has another CRC32C.

After that a draft reads nothing but its embedding row from the drive. The GPU chooses the eight experts itself, so a draft is one batch.
The first draft of a round needs a second one where the indexer selects key groups on the CPU (`STBL_METAL_COMPACT_QSA=0`). The [expert cache](expert-cache.md) holds
main experts only, and `stbl_draft_stats` counts no lookups.

Every 32 neighbouring values of a row share one BF16 scale, an eighth of the largest of them, and keep 4 bits each
([draft_weights.h](../../stbl/models/qwen4_moe/metal/draft_weights.h)). Saved sessions do not depend on the setting. As many drafts
were right as with the exact weights ([measured](results.md#drafts-in-4-bits)). `STBL_METAL_WAIT_STATS=1` prints what a draft costs and how
many were right.

## What this engine does not have

It runs `qwen4_moe` in BF16 only. These parts of the CUDA engine are missing, and asking for one stops with a message that names it:
images, `--parallel`, `--prefill fast` (`STBL_PF_FAST`) and drafts that branch (`STBL_QW_LEAF`). An image
file that a prompt of `stblarge run` names stays text. Sampling runs on the CPU.

## The code

| Directory | Holds |
| --- | --- |
| `stbl/metal/weights` | The stores: conversion, verification, reading |
| `stbl/metal/compute` | The dispatcher, the shaders for BF16 and F11 matrices, the host reference of their arithmetic |
| `stbl/metal/cache` | The [expert cache](expert-cache.md) |
| `stbl/metal/engine` | The C interface, the draft rule, the reader of embedding rows |
| `stbl/models/qwen4_moe/metal` | The decoder and its shaders, `reference/` is a CPU decoder that the tests compare with |
| `stbl/metal/tests` | Tests |

[numerical-contract.md](numerical-contract.md) says what has to match bit for bit and where a device may round differently.

Some shaders are faster only in a form that was checked on the M5 Pro. The engine uses them when the device, its limits and the
SHA-256 of their file are those of that check, and otherwise the plain ones. Both give the same bits. The files are `kernels.metal`,
`kernels_dense.metal` and `kernels_qwen4.metal`. Only the experts' kernels, in `kernels.metal`, print a line on stderr when the plain
ones run. After an edit to one of the three, `make -C stbl/metal/compute test-kernel-pin` names the constants to change.

## Tests

These need a C++17 compiler, Python and NumPy, and no Mac:

```sh
make -C stbl/metal/weights test
make -C stbl/metal/compute test-host
make -C stbl/metal/cache test-host
make -C stbl/metal/engine test-host-all test-metal-install
```

These run on the device. `CKPT` is the checkpoint directory with its stores, `IDS` a file of token IDs, one a line:

```sh
make -C stbl/metal/weights test-metal
make -C stbl/metal/compute test-metal
make -C stbl/metal/cache test-metal CKPT="$CKPT"
make -C stbl/metal/engine test-guards test-dense test-rows test-f11-column-views test-draft-weights
make -C stbl/metal/engine test-bf16-tiles CKPT="$CKPT"
make -C stbl/metal/engine test-api test-state test-draft-q4 test-decode-fade CKPT="$CKPT" IDS="$IDS"
make -C stbl/metal/engine test-faults CKPT="$CKPT" IDS="$IDS" FORWARD=8
python3 stbl/metal/tests/decode/test_server_http.py --lib stbl/libstbl-metal-qwen4.dylib --ckpt "$CKPT"
python3 stbl/metal/tests/decode/test_server_http.py --lib stbl/libstbl-metal-qwen4.dylib --ckpt "$CKPT" --reserve 4
```
