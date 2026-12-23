# Phase 5.6 Metal decode capacity

[run_decode_capacity.py](../../tests/metal/decode/run_decode_capacity.py) uses a fresh process per context, slot count and MTP setting. The `--lib` mode calls the [Metal C API](../../stbl/metal/engine/stbl_api.cpp). The existing `--decode` mode still runs the standalone timing tool. Its `--draft` switch requires a correctness run and cannot be added to a timing command.

## Plan a scan

From the repository root, set `CKPT` to a Qwen4 MoE BF16 checkpoint, `IDS` to a file of whitespace-separated token IDs and `SLOTS` to a candidate slot count. Use the converted stores beside the checkpoint at `$CKPT.f11` and `$CKPT.f11res`. The expert store needs both the main layers and one MTP layer. The plan reads the config, safetensors headers and F11 metadata without loading weights or opening the library.

```sh
python3 -B tests/metal/decode/run_decode_capacity.py \
  --lib stbl/build/metal/decode/libstbl_metal.so --ckpt "$CKPT" --ids "$IDS" \
  --capacities "$SLOTS" --prefetch-fill --plan-only --json capacity-plan.json
```

For an Apple Silicon run, build the `../../build/metal/decode/libstbl_metal.so` target in `stbl/metal/engine`. The probe defaults to the kernels in this checkout's `stbl` directory. If set, `STBL_METAL_ROOT` must point to matching sources. Remove `--plan-only` and use a new output path. Each scan reserves its JSON file and replaces it after each case. Keep other memory-intensive jobs off the machine.

* The default contexts are 4096, 8192, 16384 and 32768. Use `--contexts` for a subset. Each run fills its context. For a shorter probe, `--tokens` limits total positions, including prefill, to a value between 16 and the smallest context.
* Supply one or more integers after `--capacities`. The scan tries distinct capacities in ascending order, then ascending contexts, with MTP off first. `--most-slots` sets a hard ceiling. Omit `--prefetch-fill` for a separate scan with fill disabled.
* `--max-seconds` limits each child process, including model open and prefill. The default is 1800 seconds. Long contexts can require a larger limit. A short probe can still read an entire cache of experts.

## What a case exercises

The [worker](../../tests/metal/decode/capacity_probe.py) sets `STBL_DSPARK` and `STBL_METAL_PREFETCH_FILL` before open. It cycles the IDs through a width-eight prefill, leaving eight positions for greedy decoding. If the prompt leaves unoccupied slots, `stbl_cache_warm` fills them from the enabled groups. A cancelled prefetch read releases its slot only when it lands, so the worker repeats the call until every slot is ready. After decoding it holds the full cache and context for 2.5 seconds, long enough for a live sample. The worker exits if the scan that started it dies.

The control requires the no-head error from `stbl_draft` and runs single steps. With MTP enabled, each fixed draft returns seven proposals. The worker verifies the anchor and as many proposals as still fit, rolls back the rejected suffix and checks the retained position. The parent compares continuation hashes across runs of the same context.

The [budget](../../tests/metal/decode/capacity_model.py) reserves two main leases of `min(num_experts, 8 * num_experts_per_tok)` slots each. MTP adds one token's pins. Prefetch adds one shared round of the same size. For 256 experts per layer and top eight, the minimum is 128 without either feature, 136 with one and 144 with both. These are allocation constraints. A device can still run out of memory above the minimum.

One pool holds both groups. Full residency needs `num_experts * (num_hidden_layers + int(mtp))` slots. At that size the ABI preloads during open. The worker checks the ready inventory and requires zero subsequent demand misses. The `main` and `mtp` counters are deltas since open, including prefill.

A lookup count does not show that the verifier saw a proposal, so the scan also checks `draft_rounds` against `verified_proposals`. The first round has eight positions left and verifies seven proposals. Each round keeps at least its anchor, so every later round verifies fewer than the one before. One round must therefore report 7 proposals, four rounds 10 to 22 and eight rounds 28. The control must report zero for both.

## Read the report

* `estimated_bytes` covers the shared F11 pool and exception list, staged BF16 tensors, main and MTP attention state, GDN state, PLE rings, MTP carry, logits and prefetch scores. The MTP layout reserves six extra attention positions. The subtotal omits other scratch space, temporary staging, runtime overhead and driver allocations. For the production shape the layouts put the decoder scratch at 0.13 GB for 4096 positions and 0.16 GB for 32768, MTP included. If these selected buffers alone reach physical memory, the child never starts.
* `measured` records positions, proposal counts, cache activity, ready experts by group and the continuation digest. `slots_argument` is the value the worker passed to `stbl_open`, where 0 selects the automatic policy. `at_open` and `at_end` hold the ready and free slot counts that the library returned after open and after decoding. On macOS, `process_peak_rss_bytes` is the worker's peak RSS through decoding. It includes Python and does not measure Metal allocations separately. `vm` holds system-wide samples and counter changes. Other processes can affect them.
* `measured.backend` is `metal` only on macOS with a library that links the Metal framework. Any other run is `simulated`. It can complete and check parity, but it is never a `fit`.
* A `fit` requires the Metal backend, the full context, a full cache, valid execution evidence and a clean memory interval. The parent samples before launch, about once a second and after exit. It stops on elevated pressure, swap-in, swap-out, rising swap use or compression after warm-up. The default `--warm-seconds 0` includes model open. A positive value allows initial compression only. Missing or reset counters, an incomplete warm-up, timeout, worker error or mismatched continuation also stop the sweep. Later runnable cases become `aborted`. If the worker fails by itself, the status names its error even when the sample after its exit shows pressure.
* `inputs_changed` means that the library or `config.json` no longer matched the report's hashes just before or after a case. The scan stops there and leaves `fits: null`. `changed_inputs` gives the new hash of each changed file, or null if it cannot be read. If the case ran, `probe_status` keeps its own outcome.
* `largest_fit` gives the largest passing tested capacity per context and mode. Plans, short probes, simulated runs, skipped cases, pressure before a launch and inconclusive runs have `fits: null`. `above_store` avoids the ABI's silent clamp. `above_limit` respects the requested ceiling. `below_minimum` records a failed capacity without launching it. Exit status 1 means a failure or no eligible case. Status 2 indicates an input or setup error. A plan or short probe can exit successfully without establishing a fit.

## Verify the M5 Pro scan offline

At `8e9dbb4`, 5,120 slots on the 48 GiB M5 Pro triggered 2,637 compressions after warm-up with MTP off. The worker stopped before completing the context. MTP on did not run. The revised automatic policy reserves an extra 4.17 GiB on that device profile by selecting 4,096 slots above 16,384 positions. Shorter contexts retain 5,120 slots. The reduction can increase expert reads. A positive slot request still takes precedence.

For the paired suite, use its installed library and default prefetch setting. Give the scan a fresh output file and leave `--tokens` unset. With `--expect-default` the probe passes zero to `stbl_open`, checks the actual slot count before prefill and verifies the full inventory after decoding. An explicit request for 4,096 slots leaves the same cache but does not test the policy.

```sh
python3 -B tests/metal/decode/run_decode_capacity.py \
  --lib stbl/libstbl-metal.dylib --ckpt "$CKPT" --ids "$IDS" \
  --contexts 32768 --capacities 4096 --expect-default --warm-seconds 60 --max-seconds 5400 --json "$OUT/capacity.json"
```

The [paired archive check](phase5-suite.md#verify-a-pair-of-archives-on-windows-or-linux) accepts this report with `--capacity-report`. It distinguishes the automatic 4,096-slot result from the explicit 5,120-slot control. It rechecks both full-context fits, slot budgets, the slots argument, initial and final slot counts, draft totals, continuation hashes and the stored memory samples and peaks. The report retains the start, warm and end samples, so the offline check cannot replay every observation the supervisor made.

Scans now write `schema_version` 2, which requires the slots argument, both inventories and both hashes. The supervisor applies the same cache and draft checks before it records a fit. Schema 1 scans recorded neither the slots argument nor the free counts. The verifier still accepts their explicit results after checking the ready count at open, the ready experts by group and the draft totals. It rejects an automatic result from schema 1, because nothing in the file shows that the worker passed zero. Run that scan again.

Scans record the library and model config hashes before planning and check both files around every case. The verifier compares them with the suite and rejects a mismatch or a missing member of the pair. Older scans with neither hash are identified separately. They can show a fit on that machine but cannot tie it to the suite build.

## Host coverage

`make -C stbl/metal/engine test-capacity-script` runs the legacy tests and the paired scan tests with Python stand-ins. WSL also exercised the ABI with the simulated Metal dispatcher and a four-layer synthetic checkpoint. With prefetch enabled, 16 positions gave matching continuation hashes at 72 and 128 slots in both modes and at 160 slots with MTP. The two full caches, 128 slots without MTP and 160 with it, were ready at open and had no demand misses afterward. An automatic run with MTP passed 0 and got all 160 slots. The offline check accepted the explicit worker data once it was relabelled as a Mac result, and rejected it when `expect_default` was switched to true. The scan labels these runs `simulated`. The memory samples in that integration check were mocked. These checks establish no Mac capacity or throughput result.
