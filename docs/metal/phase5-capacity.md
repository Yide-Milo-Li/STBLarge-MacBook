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

* The default contexts are 4096, 8192, 16384 and 32768. Use `--contexts` to select lengths from 16 through 65536. Each run fills its context. For a shorter probe, `--tokens` limits total positions, including prefill, to a value between 16 and the smallest context.
* Supply one or more integers after `--capacities`. The scan tries distinct capacities in ascending order, then ascending contexts, with MTP off first. `--most-slots` sets a hard ceiling. Omit `--prefetch-fill` for a separate scan with fill disabled.
* `--max-seconds` limits each child process, including model open and prefill. The default is 1800 seconds. Long contexts can require a larger limit. A short probe can still read an entire cache of experts.
* By default the worker forces chunked prefill, even if the parent shell enables layer-wise prefill. For a separate [layer-wise scan](device-prefill.md#span-budgets), pass `--layer-prefill-bytes` with a positive byte count. The plan adds that entire budget to the subtotal. The scan requires more than 16 total positions and rejects a missing diagnostic, a chunked fallback or inconsistent span counts. Use a separate JSON path for each budget.

The worker clears the inherited [prefill switches](prefill-combinations.md) and trace path before opening the library. Without `--arm`, a layer-wise scan measures the original workspace layout, sequential leases, split reductions and tile copies. It cannot establish memory fit for an experimental path.

## What a case exercises

The [worker](../../tests/metal/decode/capacity_probe.py) sets `STBL_DSPARK` and `STBL_METAL_PREFETCH_FILL` before open. It cycles the IDs through a width-eight prefill, leaving eight positions for greedy decoding. If the prompt leaves unoccupied slots, `stbl_cache_warm` fills them from the enabled groups. A cancelled prefetch read releases its slot only when it lands, so the worker repeats the call until every slot is ready. After decoding it holds the full cache and context for 2.5 seconds, long enough for a live sample. The worker exits if the scan that started it dies.

The control requires the no-head error from `stbl_draft` and runs single steps. With MTP enabled, each fixed draft returns seven proposals. The worker verifies the anchor and as many proposals as still fit, rolls back the rejected suffix and checks the retained position. The parent compares continuation hashes across runs of the same context.

The [budget](../../tests/metal/decode/capacity_model.py) reserves two main leases of `min(num_experts, 8 * num_experts_per_tok)` slots each. MTP adds one token's pins. Prefetch adds one shared round of the same size. For 256 experts per layer and top eight, the minimum is 128 without either feature, 136 with one and 144 with both. These are allocation constraints. A device can still run out of memory above the minimum.

One pool holds both groups. Full residency needs `num_experts * (num_hidden_layers + int(mtp))` slots. At that size the ABI preloads during open. The worker checks the ready inventory and requires zero subsequent demand misses. The `main` and `mtp` counters are deltas since open, including prefill.

A lookup count does not show that the verifier saw a proposal, so the scan also checks `draft_rounds` against `verified_proposals`. The first round has eight positions left and verifies seven proposals. Each round keeps at least its anchor, so every later round verifies fewer than the one before. One round must therefore report 7 proposals, four rounds 10 to 22 and eight rounds 28. The control must report zero for both.

## Read the report

* `estimated_bytes` covers the shared F11 pool and exception list, staged BF16 tensors, main and MTP attention state, GDN state, PLE rings, MTP carry, logits and prefetch scores. The MTP layout reserves six extra attention positions. The subtotal omits other scratch space, temporary staging, runtime overhead and driver allocations. For the production shape the layouts put the decoder scratch at 0.13 GB for 4096 positions and 0.16 GB for 32768, MTP included. If these selected buffers alone reach physical memory, the child never starts.
* `measured` records positions, proposal counts, cache activity, ready experts by group and the continuation digest. `slots_argument` is the value the worker passed to `stbl_open`, where 0 selects the automatic policy. `at_open` and `at_end` hold the ready and free slot counts that the library returned after open and after decoding. On macOS, `process_peak_rss_bytes` is the worker's peak RSS through decoding. It includes Python and does not measure Metal allocations separately. `vm` holds system-wide samples and counter changes. Other processes can affect them.
* On an instrumented build, `measured.prefill` reports completed spans, positions per full span, shared buffer bytes, effective cache slots and whether CRC ran in parallel. The first three fields are zero for chunked prefill. Both MTP modes must report the same settings at a given context and slot count. Older libraries support only the chunked control.
* `measured.backend` is `metal` only on macOS with a library that links the Metal framework. Any other run is `simulated`. It can complete and check parity, but it is never a `fit`.
* A `fit` requires the Metal backend, the full context, a full cache, valid execution evidence and a clean memory interval. The parent samples before launch, about once a second and after exit. It stops on elevated pressure, swap-in, swap-out, rising swap use or compression after warm-up. The default `--warm-seconds 0` includes model open. A positive value allows initial compression only. Missing or reset counters, an incomplete warm-up, timeout, worker error or mismatched continuation also stop the sweep. Later runnable cases become `aborted`. If the worker fails by itself, the status names its error even when the sample after its exit shows pressure.
* `inputs_changed` means that the library or `config.json` no longer matched the report's hashes just before or after a case. The scan stops there and leaves `fits: null`. `changed_inputs` gives the new hash of each changed file, or null if it cannot be read. If the case ran, `probe_status` keeps its own outcome.
* `largest_fit` gives the largest passing tested capacity per context and mode. Plans, short probes, simulated runs, skipped cases, pressure before a launch and inconclusive runs have `fits: null`. `above_store` avoids the ABI's silent clamp. `above_limit` respects the requested ceiling. `below_minimum` records a failed capacity without launching it. Exit status 1 means a failure or no eligible case. Status 2 indicates an input or setup error. A plan or short probe can exit successfully without establishing a fit.

## Verify the M5 Pro scan offline

On the 48 GiB M5 Pro, the Metal library selects **4,608 slots through 16,384 positions and 3,840 above that**. Both sizes use serial CRC. Other devices keep the 5,120-slot default. A positive slot request takes precedence. The cache never exceeds the number of enabled experts.

At 4,374,528 bytes per slot, the two sizes save 2.09 GiB and 5.21 GiB relative to 5,120 slots. The [training comparison and suite results](phase5-suite.md#4608-slots-on-the-48-gib-m5-pro) cover the trade-off between throughput and memory pressure. The [parallel CRC policy](expert-cache.md#loads-and-failures) still applies to eligible 2,048- and 5,120-slot configurations.

`ab5826e` used 4,096 slots at every context length. That build passed strict timing in the second of two full sessions, but short contexts lost [7 to 11% of their throughput](phase5-suite.md#throughput-against-f0a7f9b). `ec842dd` returned to 5,120 slots there and kept the uncached staging described below. Its [short suite](phase5-suite.md#5120-slots-again-at-ec842dd) passed strict timing at the speed of `f0a7f9b`.

On the same M5 Pro profile, the library asks macOS to skip file caching and read-ahead on the weight store descriptors before verifying and staging weights. The store still checks the same source words and block CRCs. This can increase cold load time. A repeated open can no longer rely on the file cache for these reads. The open log records the effective slot count and context. The standalone decoder's explicit settings are unchanged.

At `8e9dbb4`, 5,120 slots on the 48 GiB M5 Pro triggered 2,637 compressions after warm-up with MTP off. The worker stopped before completing the context. MTP on did not run. That run led to the previous default of 4,096 slots above 16,384 positions.

The [run command](../../stbl/cli.py) defaults to 32,768 positions. The [server](../../stbl/serve.py) defaults to 65,536. Both select 3,840 slots on this profile. **65,536 positions remain unqualified.** The default sweep stops at 32,768.

At `a7c9d00`, fresh opens on the same machine confirmed 5,120 automatic slots at 16,384 positions and 4,096 at 32,768. An explicit request for 5,120 at 32,768 still opened 5,120. **The automatic 32K run did not pass.** After the 60-second warm-up, four system-wide swap-ins stopped the MTP-off worker at 239.429 seconds. There were no compressions, pageouts or swap-outs, and pressure stayed at level 1. The counters cannot identify which process caused the swap-ins. MTP on and both larger candidate sizes were skipped. Opening the cache alone does not establish a fit.

**At `cc35f11` the automatic 32K run passed with MTP off and on**, after a restart of the machine. Both cases filled 32,768 positions with 4,096 slots, in 659.0 and 660.2 seconds, and gave the same continuation digest. Compressions, pageouts, swap-ins, swap-outs and swap in use did not change between launch and exit, and pressure stayed at level 1. The worker's peak RSS was 23.8 and 23.9 GB. With MTP on the scan verified 14 proposals in four rounds. This is one scan on one machine with little else open. The [verification archive](phase5-m5pro-verification.json) holds the counters.

**At `f0a7f9b` neither scan completed.** The first MTP-off probe stopped at 371.815 s after four system-wide swap-ins. After the suite and recovery tests, the Mac recorded 603 s of stable idle counters. A second probe with the same library, config, input IDs and limits stopped at 654.542 s after eight swap-ins. In both cases pressure stayed at level 1, swap use held at 1.19 MiB and there were no swap-outs, compressions or pageouts after warm-up. The first probe recorded two pageouts during warm-up.

The [recorded counters](phase5-m5pro-f0a7f9b.json) show that the guard stopped both workers before they returned a final inventory or continuation. MTP on never started. The counters cannot identify the process responsible. The earlier fit at `cc35f11` remains specific to that build and run.

**At `ab5826e` both 32K probes passed.** The [first pair](phase5-m5pro-ab5826e.json) finished in 686.276 s with MTP off and 665.402 s with MTP on. Both reached 32,768 positions with all 4,096 slots ready and the same continuation hash as `cc35f11`. MTP verified 14 proposals in four rounds. The off probe recorded 1,390 compressions during warm-up. Neither probe recorded compression after warm-up, pageouts or swap activity.

The machine started with zero swap in use. Each probe waited for 60 seconds of stable VM counters before launch. The earlier scans at `f0a7f9b` already used 4,096 slots at 32K. Uncached weight staging, the preflight and a fresh boot all differ from those attempts. A separate short probe honored an explicit 5,120-slot request without testing 32K at that size.

For the paired suite, use its installed library and default prefetch setting. Give the scan a fresh output file and leave `--tokens` unset. With `--expect-default` the probe passes zero to `stbl_open`, checks the actual slot count before prefill and verifies the full inventory after decoding. An explicit request for 3,840 slots leaves the same cache but does not test the policy.

For an idle start, add [`--vm-quiet-seconds 60`](phase5-suite.md#run-on-apple-silicon) to a live ABI scan. The supervisor checks each mode separately before it launches a worker. A `vm_not_quiet` result records a preflight failure with no capacity verdict. The warm-up clock starts at launch. Any swap-in during the scan still stops it.

```sh
python3 -B tests/metal/decode/run_decode_capacity.py \
  --lib stbl/libstbl-metal.dylib --ckpt "$CKPT" --ids "$IDS" \
  --contexts 32768 --capacities 3840 --expect-default --vm-quiet-seconds 60 --warm-seconds 60 --max-seconds 5400 --json "$OUT/capacity.json"
```

The [paired archive check](phase5-suite.md#verify-a-pair-of-archives-on-windows-or-linux) accepts this report with `--capacity-report`. It requires the 32K pair and a passing pair at every longer context in the report. An explicit scan can also cover other sizes, but only its 5,120-slot pairs count. It distinguishes the current automatic 3,840-slot result from historical automatic 4,096-slot results and the explicit 5,120-slot control. It rechecks both full-context fits, slot budgets, the slots argument, initial and final slot counts, draft totals, continuation hashes and the stored memory samples and peaks. The report retains the start, warm and end samples, so the offline check cannot replay every observation the supervisor made.

New scans write `schema_version` 4 for ordinary probes and 5 for experimental arms. Both record the chip, contexts and capacities alongside the slots argument, inventories and hashes. The checker reconstructs the planned MTP pairs and requires serial CRC evidence for automatic M5 Pro opens on this profile. An automatic scan on any other device must show 5,120 slots. Versions 2 and 3 predate the new long-context policy. Their reports lack a chip and sweep plan. Only ordinary scans can establish a fit. Schema 1 scans recorded neither the slots argument nor the free counts. The verifier still accepts their explicit results after checking the ready count at open, the ready experts by group and the draft totals. It rejects an automatic result from schema 1, because nothing in the file shows that the worker passed zero. Run that scan again.

Scans record the library and model config hashes before planning and check both files around every case. The verifier compares them with the suite and rejects a mismatch or a missing member of the pair. Older scans with neither hash are identified separately. They can show a fit on that machine but cannot tie it to the suite build.

## Why the long-context cache changed

The measurements recorded for `eb7af586` on the 48 GiB M5 Pro showed memory pressure at 32,768 positions with 4,096 slots. The MTP-off probe completed in the first session. The MTP-on probe stopped after 1,985 compressions and two pageouts after warm-up. After a restart, MTP off stopped when 16 pages swapped out during warm-up.

The same session after the restart also tested **explicit** requests for 3,840 slots. MTP off and on completed in 683.5 and 689.5 seconds without compression, pageouts or swap activity. These runs motivated the extra 1.04 GiB of headroom. They do not verify automatic selection, performance or memory fit on this build.

## Include the server context

To test 65,536 positions, include both contexts in a fresh scan. A 64K pair alone cannot satisfy the paired suite's 32K requirement. The ABI probe does not exercise the server's saved sessions.

```sh
python3 -B tests/metal/decode/run_decode_capacity.py \
  --lib stbl/libstbl-metal.dylib --ckpt "$CKPT" --ids "$IDS" \
  --contexts 32768 65536 --capacities 3840 --expect-default --vm-quiet-seconds 60 \
  --warm-seconds 60 --max-seconds 7200 --json "$OUT/capacity-64k.json"
python3 -B tests/metal/decode/run_suite_session.py check-capacity "$OUT/capacity-64k.json" \
  --capacity 3840 --context 65536
```

## M5 Pro cache and CRC results

**Keep serial CRC at 4,096 slots.** The [six runs](phase5-m5pro-crc.json) at `74139f3` agreed on every token and logit digest. The session runner returned `keep baseline` for both alternatives. The 4,096-slot parallel runs were clean, but their steady median gain of 0.3188 ms per token was smaller than the 0.4347 ms spread between runs. In the cold window the parallel median increased by 0.2094 ms per token.

The standalone decoder used eight readers and an 8,192-position context on a 48 GiB M5 Pro. Each process started with an empty cache and the same 40 forced IDs from the chat rendering of [training prompt](../../scripts/prompts_train.json) `code-c-1`, then generated 2,048 greedy tokens. The first round ran the three settings in table order and the second reversed them. All six open records confirmed the requested settings. The separate 80-position serial and parallel digests matched each other and the first 80 rows of all six full runs.

The figures below are **diagnostic only**. Each percentile is the mean of the two per-run wall-time percentiles, in ms per token. The cold window covers positions [40, 552) and the steady window covers [240, 2088). They overlap.

| Window | Slots | CRC | Misses/token | p50 | p95 | p99 |
|---|---:|---|---:|---:|---:|---:|
| Steady | 4,096 | Serial | 21.304 | 49.42 | 66.57 | 82.84 |
| Steady | 4,096 | Parallel | 21.304 | 49.10 | 65.86 | 81.75 |
| Steady | 5,120 | Serial | 11.868 | 44.24 | 55.76 | 69.35 |
| Cold | 4,096 | Serial | 21.512 | 50.05 | 64.03 | 70.50 |
| Cold | 4,096 | Parallel | 21.512 | 50.26 | 63.77 | 69.06 |
| Cold | 5,120 | Serial | 13.803 | 45.68 | 58.79 | 70.29 |

With CRC fixed to serial, reducing the cache from 5,120 to 4,096 slots added 9.436 steady misses per token on this trace. The observed median difference was 5.1812 ms per token. Both 5,120-slot runs recorded compression after the 60-second warm-up (1,554 and 3,051 compressions). The reverse 4,096-slot serial run recorded four swap-ins after warm-up. These events invalidate the timing comparison. The cost at 32K remains unknown. The explicit 5,120-slot serial control also differs from the automatic parallel CRC policy at that size.

`test-faults` passed at 4,096 slots with eight readers and parallel CRC. All 26 opens confirmed the setting. The clean, restarted, fault-injected and rebuilt digests were identical. Replacing a binding twice triggered the expected refusal. The [archive](phase5-m5pro-crc.json) retains the digest hashes and the process and post-warm-up memory deltas. Its five-second RSS samples give lower bounds on peak process RSS.

## Compare cache sizes and CRC modes

At 4,374,528 bytes per expert, 4,608 slots save 2.09 GiB relative to 5,120, and 4,864 save 1.04 GiB. For a 32K scan, start with both automatic 3,840-slot probes. If both fit, try 4,096, then 4,608 and 4,864, stopping at the first failure. For each step repeat the command above with the explicit count, omit `--expect-default` and choose a fresh output file. Keep the same IDs, CRC mode and memory limits. Check a proposed layer budget separately at the selected size with `--layer-prefill-bytes`. The paired suite accepts only the chunked control as evidence for the default.

The [historical archive](phase5-m5pro-draft-length.json) gives a rough estimate of the cost of a miss. Across 44 runs without speculation, a linear fit of generation time per token against main cache misses per token gives 39.13 ms plus 0.621 ms per miss. The [8.3](phase4-device-comparison.md) and [16.4](phase4-suite.md) misses per token came from different sessions. Their projected difference of about 5 ms per token does not measure the effect of changing the slot count.

For a direct comparison, use the same forced training trace, eight readers, the same CRC mode and identical timing windows at all three sizes. Record misses per token and median, p95 and p99 wall time per token in both orders. Compare serial and parallel CRC separately at each candidate size. The [session runner](../../tests/metal/decode/run_decode_session.py) checks the requested slots, readers and CRC against the decoder's open line during collection and offline verification. Require matching token and logit digests and run the fault tests before considering parallel CRC for the automatic policy.

```sh
make -C stbl/metal/engine test-faults CKPT="$CKPT" IDS="$IDS" \
  ARGS="--capacity $SLOTS --readers 8 --slot-crc parallel"
```

To verify a 32K pair independently of Checks 1–3, use the command below with the tested slot count. Omit `--layer-report` to check just one scan. With both reports the verifier requires matching library, config and input hashes, model, host memory size, cache selection, CRC, prefetch and time limits. It checks both MTP pairs and compares their continuation hashes. This does not verify the full logits or serialized state. Use the [ABI comparison](device-prefill.md#verification) for those.

```sh
python3 -B tests/metal/decode/run_suite_session.py check-capacity "$OUT/capacity.json" \
  --capacity "$SLOTS" --context 32768 --layer-report "$OUT/capacity-layer.json"
```

## Host coverage

The four-layer WSL fixture also ran with 80 slots and 32,768 reserved positions. It consumed only 25 prompt positions and eight continuation positions. With a 1 MiB budget, the layer pass reported two spans, a capacity of 16 and a 917,760-byte shared buffer. Chunked and layer-wise prefill produced the same continuation hash with MTP off and on.

`make -C stbl/metal/engine test-capacity-script` runs the legacy tests and the paired scan tests with Python stand-ins. WSL also exercised the ABI with the simulated Metal dispatcher and a four-layer synthetic checkpoint. With prefetch enabled, 16 positions gave matching continuation hashes at 72 and 128 slots in both modes and at 160 slots with MTP. The two full caches, 128 slots without MTP and 160 with it, were ready at open and had no demand misses afterward. An automatic run with MTP passed 0 and got all 160 slots. The offline check accepted the explicit worker data once it was relabelled as a Mac result, and rejected it when `expect_default` was switched to true. The scan labels these runs `simulated`. The memory samples in that integration check were mocked. These checks establish no Mac capacity or throughput result.
