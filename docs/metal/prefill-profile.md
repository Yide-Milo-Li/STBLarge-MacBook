# Measuring Qwen4 prefill

Use [prefill_profile.py](../../tests/metal/decode/prefill_profile.py) for a cold, synchronous `stbl_prefill` call. The [forward profiler](forward-profile.md) projects every vocabulary row. The production prefill path can skip some projections. Keep these experiments separate from the [suite](phase5-suite.md).

## Run a session

For explicit combinations, incremental comparisons and matching capacity or application runs, see [Comparing Qwen4 prefill switches](prefill-combinations.md).

Start from the repository root. Set `CKPT` to the local checkpoint beside its converted F11 stores, `LIB` to the engine library and `OUT` to a new directory outside the checkout. Set `COMPILER` to the compiler version and flags used to build the library, omitting local paths. Choose `MATRIX` and `MODE` below.

```sh
tests=tests/metal/decode
python3 -B "$tests/prefill_profile.py" --ckpt "$CKPT" --lib "$LIB" --out "$OUT" --matrix "$MATRIX" --mode "$MODE" --compiler "$COMPILER"
python3 -B "$tests/check_prefill_profile.py" "$OUT"
```

| Matrix | New tokens / context | Input and drafts |
|---|---|---|
| `screen` | 4096 / 8192 | Prose, off |
| `budgets` | 4096 / 8192 at 64, 128, 192 and 384 MiB, in order | Prose, off |
| `crossover` | 128, 256, 512, 1024, 2048 and 4096 / 8192, then 8192 / 16384 | Prose, off |
| `confirm` | 4096 / 8192, 8192 / 16384 and 8192 / 32768 | Prose and code, each off and on |
| `smoke` | 17 / 64 | Four-layer CPU fixture, off and on |

A forces chunked prefill. B enables layer prefill at 64 MiB unless `--mib` selects another listed size. The runner supplies decimal bytes. For an isolated comparison at the same budget, `--switch` with one of the four [switch names](prefill-combinations.md) makes A the unmodified layer path and enables only that switch in B. These experiments require a build containing that switch. The checker verifies the layer spans and rejects a chunked fallback. The switch name in a binary alone cannot prove that a particular kernel or lease schedule ran. Check the candidate's own diagnostics before attributing a gain to it.

[Input generation](../../tests/metal/decode/prefill_cases.py) uses only [training prompts](../../scripts/prompts_train.json). The code mix takes the `code-` prompts and the prose mix all others, except the reserved ones. Encode each string followed by two newlines with the local tokenizer, without special tokens. Repeat the concatenated cycle and truncate at the requested count. The file is short: all 91 prompts gave [1,923 IDs](device-prefill.md#m5-pro-span-measurements), so the code cycle repeats many times in a long input and reuses more experts than real code would. Each result reports its `cycle` in tokens and the number of `repeats`. The manifest records key order, reserved keys, the model registry revision, tokenizer version and file digest, cycle lengths and ID digests. Keep the reserved prompts and suite samples out of tuning.

## Pin BF16 tiles before opening the model

Use the same `--bf16-tiles` value for the control, candidate, parity,
trace and repeat. The decoder reads `STBL_METAL_BF16_TILES` when the
model opens. Changing it between calls on one model cannot switch kernels.

| Option | Worker environment | `bf16_tiles_requested` |
| --- | --- | --- |
| `--bf16-tiles 1` | `STBL_METAL_BF16_TILES=1` | `true` |
| `--bf16-tiles 0` | `STBL_METAL_BF16_TILES=0` | `false` |
| `--bf16-tiles auto` | Variable absent | `null` |

The option overrides the shell. If omitted, the runner reads the variable
once. An empty or absent value selects `auto`. Other values besides
`0` and `1` are rejected. Use `1` to establish the M5 Pro baseline on a
build that supports the tiles. Measure `0` in a separate session.

The [matrix generator](prefill-combinations.md), hybrid runners,
cross-build comparison, cache capture, capacity scan (`--lib`) and
CLI/HTTP probe accept the same option. Explicit requests require the
switch in each supplied library, including the ordinary companion to a
trace. Cross-build runs also require matching tile support.

Profile schema 4 records the request in the plan and jobs. Each worker
checks its environment before open and saves the observed request.
The summary and joined reports carry it forward. The checker rejects
mixed settings even when outputs match. Schemas 1–3 lack this evidence.
Keep those archives separate from new sessions, including `auto`.

The Qwen4 CPU fixture on x86-64 WSL exercised both values with MTP off
and on. The checks run outside the prefill timer. The recorded request
does not establish which projections used a tiled kernel or how fast
they ran on Metal.

## Choose the evidence

- `time` starts four processes per case in A/B then B/A order. Each opens once at position zero with an empty expert cache. IDs and the last-row FP32 buffer are ready before the timer. The worker reads the counters and hashes the logits after return. Open time and open-to-first-token time are separate. The latter includes ABI setup between open and prefill. It excludes application startup, tokenization and streaming.
- `parity` uses one open per case to hold the draft price fixed. It compares forced chunked with the candidate and, for a switch, its layer parent. It checks the next token, all logit bits, committed position, rollback refusal, fixed drafts, two continuation steps and serialized state by SHA-256. A second pass saves and reloads before continuing because saving itself can flush pending work.
- `trace` runs A then B with a separate diagnostic library. The `prefill-trace` target in [prefill_profile.mk](../../tests/metal/decode/prefill_profile.mk) takes the engine Makefile as its base and builds `stbl/build/metal/decode/libstbl-prefill-trace.dylib` with `STBL_METAL_PREFILL_TRACE`. It leaves the installed library alone. This build requires the worker's `STBL_METAL_PREFILL_TRACE_FILE`. It adds timers, route counting and JSONL writes during prefill. Use the ordinary library for timing and parity.

Each timed worker continues greedily for two windows of 128 retained tokens. Drafts use seven fixed proposals and keep the matching prefix. The fixture uses two tokens per window. The raw output keeps snapshots and deltas for main and draft hits and misses and the nine `stbl_timing` slots in [TIMING order](../../tests/metal/decode/prefill_cases.py). Lookups include cache hits. Each report also records the observed slot count, parallel CRC mode, span size, process peak RSS and VM counter changes. The manifest pins the build's eight-reader default. Trace mode checks it against the live stream.

On the 48 GiB M5 Pro the requested context selects the cache size, even for short prompts. The checker requires a zero slot argument and verifies the effective slots and CRC against the recorded schema. On other devices it requires 5,120 slots. A confirmation must use the same schema across sessions.

| Profile | Through 16,384 positions | Above 16,384 positions |
| --- | --- | --- |
| `stbl-metal-prefill-4` (current) | 4,608, serial CRC | 3,840, serial CRC |
| `stbl-metal-prefill-3` | 4,608, serial CRC | 3,840, serial CRC |
| `stbl-metal-prefill-2` | 4,608, serial CRC | 4,096, serial CRC |
| `stbl-metal-prefill-1` | 5,120, parallel CRC | 4,096, serial CRC |

Each trace line gives one submission's dispatch count and host encode, commit, wait and GPU microseconds. A submission covering several stages is `mixed`. The last line gives stage encoding costs, exposed row and slot waits, route and QSA selection, lookup and head costs, logical tiles, spans, the group-size histogram and job totals in layer-major expert order. Stage costs leave out opening each batch and any attempt dropped for a lost binding. Copy bytes cover embedding replication, span transfers, the final layer-path logit move and MTP carry transfers. They exclude ring updates, device memory traffic and format conversion. MTP flush includes its own submissions. Chunked prefill can leave the final tile pending until the next call. Never add GPU, host wait and MTP intervals together.

For layer-wise traces, `rank_swiglu` counts one dispatch per routed pair and `batch_swiglu` counts one per completed routed batch. The checker compares the active stage with the requested switch and checks the dispatch count against the job count or `routed_batches`. The `routed` stage holds the projections and their host setup. A rebuilt attempt contributes no extra batch.

With `--switch pipeline`, the candidate trace must show at least one successful early lease acquisition (`ahead_leases`). The checker rejects a sequential fallback or an input too short to exercise the pipeline. `deferred_leases` counts early attempts that had to wait until the current lease was released. An early lease can consist entirely of hits. Measure exposed read wait separately to assess I/O overlap.

## Read the results

Native timing uses the shared Metal benchmark lock, suite host checks, a clean checkout, AC power and a 60-second VM preflight before each worker. OS file cache state is uncontrolled. The checkpoint identity combines the config and store manifest hashes with a metadata fingerprint of the files, avoiding a full read of the weights. Keep the entire session directory private, including logs. A failed or flagged timing stops the sweep. Keep its evidence and rerun the sequence in a fresh directory.

The offline checker recomputes the order, hashes, counters, outputs and summary. Add `--require-timing` to reject mock, trace or parity evidence. On a first timing directory, `--confirm REPEAT PARITY` also checks a second independent timing directory and the matching same-open parity directory. Use the same build and experiment settings throughout.

For each case the gain is `1 - B / A` in adjacent pairs. Each report names its `baseline`. The 15% rule requires a chunked control, so `meets_15_percent` is null for a layer or switch parent. Divide each arm's range by its median and take the larger ratio as repeat noise. Throughput uses input length divided by median seconds. The report gives the saving needed for each target as `median_seconds - positions / target_rate`.

Each timed case lists `decode_regressions` by session and window. The budget screen first excludes any budget that slows the first or next 128 decode tokens beyond noise, loses a run order or fails to beat prefill noise. With `--confirm`, each session and the pooled measurements must pass. Of the remaining budgets, `screen_budget_bytes` picks the smallest within the fastest one's repeat noise, or returns `null` if none pass. The checker verifies archived summaries against the original measurements and recomputes the selection even for older captures.

`--require-timing` verifies the evidence format. Use [the qualification report](prefill-qualification.md) for the verdict across inputs and MTP modes. A budget screen alone cannot establish memory fit, decode safety or a new default.

## Follow-up checks

| Question | Check |
| --- | --- |
| Did a rebuild slow down chunked prefill or decode with the switches off? | [Compare two builds](prefill-cross-build.md) at matching slots and CRC. Check each 128-token decode window separately. |
| Do the routes explain a change in cache misses? | [Compare the engine with replay](prefill-cache-crosscheck.md) in separate diagnostic processes. The chunked control supplies the ranked routes. |
| Which tail lengths warrant a device run? | [Screen hybrid schedules](prefill-hybrid-screen.md) against full chunked prefill. A single extra miss in either window rules out a candidate for that workload. |
| Can the first 512 positions predict a safe tail? | [Compare prompts with the same pilot](prefill-hybrid-adaptive.md). Later routes can cause extra misses in either decode window. |
| Would restoring the chunked cache order pay off? | [Count the reloads](prefill-shadow-lru.md) along with the misses in both decode windows. |
| Does a single hybrid call preserve the two-call result? | [Check the split and MTP state](prefill-hybrid-single.md) in the separate experimental build. |
| Which cache accesses survive an MTP rollback? | [Replay the CPU fixture leases](prefill-mtp-cache.md). Rejected positions can evict experts even though the decoder discards those positions. |
| How does expert reuse affect projection replay? | [Model Wide F11 leases in production order](wide-f11-pool.md#model-production-lease-order). The weights are synthetic even when the expert IDs come from a capture. |

## Host coverage

```sh
python3 -B tests/metal/decode/test_prefill_profile.py
make -C stbl/metal/engine CXX=g++ -f ../../../tests/metal/decode/prefill_profile.mk test-prefill-profile
make -s -n -C stbl/metal/engine -f ../../../tests/metal/decode/prefill_profile.mk prefill-trace
```

The offline checks ran on Windows and WSL. The second command adds a WSL test of how the trace divides a submission among its stages. The last one prints the trace build recipe. Omit `-n` on an Apple Silicon build host to compile it. The capture commands above ran in WSL with the four-layer Qwen4 CPU simulator, `smoke`, and local fixture IDs. The simulator checks both paths, the evidence format and failure handling. Native Apple Silicon correctness, memory fit and speed require separate device runs.
