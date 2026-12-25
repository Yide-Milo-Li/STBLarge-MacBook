# Phase 5 host checks

The Qwen4 Metal decoder and CPU reference can draft seven tokens, verify up to eight positions per forward and drop a suffix of the last forward. The Metal C API ran under WSL with a CPU dispatcher and a converted synthetic checkpoint. The [retired two-position verifier](speculative.md) measured a different drafter and cache layout. The [Phase 5 handoff](phase5-handoff.md) separates these host tests from the M5 Pro measurements and lists the remaining checks.

## What the drivers need

- [The CUDA entry points](../../stbl/core/engine_api.cu) limit `stbl_step_n` to eight positions. [The rollback](../../stbl/core/engine_rollback.cu) trims the last batch, the pending recurrence and the token history. [A save](../../stbl/core/state.cu) folds pending positions and flushes the drafter. Loading clears the rollback window.
- [The draft rule](../../stbl/core/spec.cu) starts with zero drafts. It can stop there. In tests, [run.py](../../stbl/run.py), [bench_suite.py](../../scripts/bench_suite.py) and [serve.py](../../stbl/serve.py) each verified one position and advanced even when the stand-in returned zero. The default contexts in `run.py` and `stblarge run` are 4,096 and 32,768.
- `DraftCal` compiled and ran in a C++17 translation unit with `<algorithm>` and `<math.h>`. The full `Drafter` interface depends on engine types including `ExpertGroup`. Its defining header also declares functions with `cudaStream_t`. The calibration can be reused independently.
- The Python server uses full logits for seeded sampling. The library returns zero from `stbl_head_screen_mode`. An image request and `--parallel 2` are refused, as are `STBL_QW_LEAF`, `STBL_PF_FAST` and `STBL_DRAFT_TOPK` at open. On a host without procfs, the existing unavailable RSS value is zero.

## Draft inventory and cost

[The inventory](../../stbl/models/qwen4_moe/metal/model_shape.cpp) follows the BF16 loader in [mtp.cu](../../stbl/models/qwen4_exp/mtp.cu). The host fixture predicts 31 tensors under `mtp.`, including two expert tensors. The other 29 occupy 106,636,800 bytes. Adding eight F11 slots of 4,374,528 bytes and one 4,096-byte embedding row gives 141,637,120 bytes per step if each is read once. Scoring adds 4,096 bytes per BF16 vocabulary row, up to 1,017,118,720 bytes. These are weight counts. Traffic also depends on reuse and attention length.

For a draft layer retaining raw index keys, each position adds 2,048 bytes for K and V and 256 for its raw key. Each completed group of four adds 256 bytes for its pooled key. That averages 2,368 bytes per position before alignment. The current single-step Metal decoder instead holds the index projections in a four-row ring.

[The cost calculator](../../tests/metal/decode/forward_cost.py) takes milliseconds. For a width of n, the forward costs fixed overhead + dense[n] + head[n] + pair cost × routed pairs + miss cost × demand misses. Each of the n − 1 draft steps adds its own cost. A final short window uses its actual width. A rejected suffix still incurs its compute and read costs. These scenarios assume the captured sequence's routes, so they cannot predict cache pollution from different rejected tokens.

If each draft is accepted with conditional probability p, expected tokens per full round are 1 + p + … + pⁿ⁻¹. A round pays only below that number times the single-step time on the same machine. Using 44 ms as a rounded [Phase 4 warm Pro baseline](phase4-m5pro-decode.md), a full eight-position round must finish below 62.85 ms at p = 0.3, 108.15 ms at 0.6 or 250.59 ms at 0.9. With all experts preloaded set the miss price to zero and multiply the machine's own single-step time by 1.4285, 2.4580 or 5.6953. No multi-column timing or acceptance rate has been measured here.

## P5.3 on the host

[The reference decoder](../../stbl/models/qwen4_moe/metal/reference/host_decode.cpp) keeps the four streams from the last main layer before the final mixer. A committed token at position p completes the draft cache row at p − 1. The flush writes K, V and index keys and can issue a router hint without reading experts. The anchor pairs the last streams with the caller's token. It selects attention positions once. Each later prediction appends one position to that selection and writes temporary K and V. Returning from the round trims all temporary rows. A verified forward retains only the streams of its kept prefix.

On the BF16 checkpoint the CUDA engine runs the whole draft layer for the rows a flush writes, and its expert lookups keep the draft experts in the cache (`kv_only` in [mtp.cu](../../stbl/models/qwen4_exp/mtp.cu)). The host writes only the cache rows and can pass the routes on as a hint. `cache_sim drafts` therefore replays the acquisitions of draft steps alone, and its draft hits and misses are not the CUDA engine's.

The BF16 feedback uses a single variance across streams by default. `STBL_QW_MTP_HNORM=1` uses one per stream. The host scores a prefix of the shared BF16 head, rounded up in blocks of one eighth of the ordinary vocabulary rounded up to 1,024 rows. The prefix expands to the entire vocabulary when it reaches the special tokens. `STBL_QW_DRAFT_ROWS=0` always uses the full head. The main model always scores the full vocabulary.

The [independent fixture](../../tests/metal/decode/decode.cpp) has 143 tensors. The staging test checks all 29 resident MTP tensors and rejects invalid input before publishing a new set. With the CPU dispatcher stand-in, `test_api --mtp-store` compared each group's first slot with its own converted F11 bytes while both slots were leased. Cache manifests number group 1 after all main layers. Main-only caches still reject group 1.

The four-layer fixture repeats each output row twice to test tie-breaking. Both seven-draft rounds after its 16 input IDs gave zero margins, as expected. The separate five-layer fixture in the driver tests has distinct output rows and exercises nonzero margins.

For a checkpoint and a file of prompt IDs, run the following from the repository root after building the host tests. Use fresh output paths. Add `--any-shape` for the small fixture.

```sh
B=stbl/build/metal
"$B/decode/host_decode" --ckpt "$CKPT" --ids "$IDS" --out prefix.stages --forward 8 --draft 3 --routes rounds.trace
"$B/cache/cache_sim" drafts --trace rounds.trace --capacity 5120
```

`--draft 3` runs three full rounds, printing each proposal, margin, accepted count and next main token. The stage file covers the prompt. The route file starts with `STBLDRAFT1 layers experts`. Each line that follows names `main` or `mtp`, a group-local layer and the expert IDs acquired together in first-use order. The last line is `end` and the number of those lines; `cache_sim drafts` refuses a file without it as cut short. The simulator replays prompt, verify and draft acquisitions through one cold LRU and reports each group's hits and misses. It excludes hints and I/O timing. Existing fixed-width route files still use `cache_sim forwards`.

### Against Transformers

[The reference check](../../tests/metal/decode/test_draft_reference.py) runs Transformers' `MtpModel` on a five-layer random model with an index budget of 8 and groups of 4. `MtpModel` drafts one token with its one layer. The check repeats that layer for seven drafts as the CUDA engine does. The capture ran on Windows with Transformers 5.27.1 and torch 2.16.0, the comparison in WSL against `host_decode --eager`. Over 18 prompts of two to four tokens and both norm layouts, 240 of 252 drafts were equal to Transformers', 180 of them with the same top-two gap. Six rounds stopped at a near tie, a gap under 0.0625 on one side, which left 12 drafts uncompared. With the draft mixer replaced by the main model's, the same check found no equal gap and failed.

Transformers norms each hidden stream on its own before the feedback, which is `--stream-norm` in the tool and `STBL_QW_MTP_HNORM=1`. The single variance used by default here is the CUDA recipe's choice for this model.

Transformers runs the row made from the main streams of position p at position p + 1. The host and the CUDA engine run it at p. While the indexer attends to every row this only moves rounding, and the drafts above were compared at the host's positions. Past that range the groups and the tail shift by one. With the test's budget, Transformers at a prompt of 11 tokens keeps 8 entries where the host attends to all 11 rows, and for prompts of 9 to 14 it keeps what the host keeps one token later. On the real model the range ends at 2,051 visible positions. Drafts never change the output, so the difference can only change how many are accepted. Which convention the checkpoint was trained with has not been established here, and Transformers is no bitwise reference for drafts past that range.

## P5.4 on the host

[DraftRule](../../stbl/metal/engine/draft_rule.h) follows the serial path in `core/spec.cu`. It can skip the head entirely. It stops when another draft would no longer improve the expected cost. `STBL_DRAFT_RETRY=1` lets it [try one draft](phase5-draft-length.md#trying-again-stbl_draft_retry1) after a long run of rounds without any. The default is 0, and opening the model refuses any value but these two. It uses the existing `DraftCal` fit and labels only the verified prefix and first rejection. A client can keep fewer tokens than the verify confirmed, at a token cap, an end or stop token or the thinking budget. `stbl_rollback_path` reports the drafts that matched, so the labels follow the verify and the rate follows the tokens kept. `stbl_rollback` reports only the tokens kept and takes the round as not cut. An outcome that contradicts the verified round is refused before anything is dropped. Reset restores the opening priors. A save folds the kept rows, then stores the MTP cache, last streams, costs and fit. The host rejects sessions with a different norm layout and preserves the current sequence if loading fails.

[The test adapter](../../tests/metal/decode/host_draft_api.cpp) implements the draft calls, verification, rollback, state and separate route counters for a small CPU model. It derives its opening prices from tensor sizes, F11 slots and a local host memory read. The forward's fixed part leaves the output head out, as `qw_rule_defaults` does on CUDA. It publishes `STBL_VPRIOR_AS`, `STBL_VPRIOR_SCALE`, `STBL_VCOST_CARRY` and `STBL_DRAFT_CAL` only when unset and removes its own defaults on close. These prices exercise the C environment consumed by Python. Device prices still need a Metal bandwidth measurement. The build leaves `host_draft.so` under the test output directory.

[The driver test](../../tests/metal/decode/test_draft_entry.py) uses synthetic weights, prompts and a tokenizer stub. It checks full CLI logits and IDs, the suite's `ids.json` for single-turn and multi-turn samples, and streamed and seeded server turns across session switches. It runs the server defaults and also injects a low extra-position price to force nonzero verification. The fixture tests both full and automatic blocks. Its acceptance and CPU timing have no bearing on the Mac defaults.

## Host verification

Run the five Phase 5 checks together from the repository root with Python 3.12, the runtime packages and a C++17 compiler. The HTTP test binds a temporary loopback port. The suite tests start child processes and use a temporary Git repository.

```sh
make -C stbl/metal/engine CXX=g++ test-phase5-host
make -C stbl/metal/engine CXX=g++ test-prefill-sanitize
```

| Check | What the host tests exercise |
| --- | --- |
| [HTTP server](phase5-server-http.md) | Streaming, reconnects, saved sessions and seeded output with drafts off and on |
| [Draft experiment](phase5-draft-experiment.md) | Acceptance by depth, logit bits, state and the cost of verification |
| [Layer-wise prefill](phase5-prefill.md) | CPU reference and slot simulation against forwards of eight |
| [Capacity scan](phase5-capacity.md) | Main and MTP slot budgets, pressure signals and stop conditions |
| [Paired suite](phase5-suite.md) | Check 2 and all 13 Check 3 samples with a stand-in engine, including interrupted runs |

On Apple Silicon, `make -C stbl/metal/engine check3 CKPT="$CKPT" BENCH="$BENCH" FULL_SESSION="$FULL"` runs the full paired suite and requires valid timing. Use absolute paths to the local checkpoint, prepared inputs and a new output directory. See the [suite instructions](phase5-suite.md) for installation, timing exclusions and resume. Host timings do not establish Metal throughput.

### Individual checks

Run from the repository root with C++17, Python and the project's Python runtime dependencies. These ran on Linux under WSL with g++ 13. The cache Makefile builds with `clang++` unless `CXX` is given. The [post-merge comparison](m5pro-integration.md) ends at `fcfeb78`. Later M5 Pro runs measured [grouped forwards](forward-f11-columns.md) and [MTP drafts](phase5-draft-width.md).

```sh
make -C stbl/metal/cache CXX=g++ test-host test-sanitize
make -C stbl/metal/engine CXX=g++ test-host test-sanitize test-reference test-reference-sanitize
make -C stbl/metal/engine CXX=g++ test-stage test-stage-sanitize test-draft-entry
make -C stbl/metal/engine CXX=g++ test-rows test-rows-sanitize test-suite-entry test-server-entry test-suite-session
CXX=g++ python3 tests/metal/decode/test_draft_mutations.py
```

The Transformers check ran in two parts, since torch is installed on Windows and the tool is built in WSL. The first line ran with the interpreter of the environment that holds torch. `make -C stbl/metal/engine test-draft-reference` does both on one machine and has not run here.

```sh
python tests/metal/decode/test_draft_reference.py --capture "$REF"
python3 tests/metal/decode/test_draft_reference.py stbl/build/metal/decode/host_decode --reference "$REF"
```

- [The reference test](../../tests/metal/decode/test_host_decode.cpp) compares every recorded stage of 40 positions across widths 1 through 8 on a five-layer fixture. It checks every two-part split and all 264 combinations of width, retained count and six starting positions. Dropped inputs differ from the continuation. The checks cross the index budget, pooled group boundaries and both ring wraps. A save after a partial rollback folds only the surviving GDN inputs. A load that follows a forward ends it: a rollback is then refused.
- The draft test recomputes every stage of each draft step from the draft layer's own tensors: the rows a flush wrote, the anchor's selection past the index budget, the later steps on that selection, the experts, the draft mixer and the head. It does so in both norm layouts. A second fixture with 2,304 vocabulary rows scores drafts on 1,024, 2,048 and all rows. The test forces a mismatch at each depth, plus full acceptance and rollback to zero. It compares kept logits, subsequent logits, prefetch hints and serialized state with single-step execution.
- The rule is compared with the loop of `core/spec.cu` written out in the test, in all three modes with and without margins, over 384 combinations of prices and step times of six rounds each. A scripted clock checks the flush, step and round times the decoder hands the rule. A restart is compared with a decoder that never drafted, and a state size taken before the first flush with the save that follows. The mutation test changes one operation at a time in 50 isolated copies.
- [The cache test](../../tests/metal/cache/test_cache.cpp) holds two disjoint sets of 64 experts and eight additional pins. It checks quarantine and tests manifest order, duplicates, invalid keys, cold insertion, CRC failure and a full cache. The default stream still budgets one position per route.
- [The server test](../../tests/metal/decode/test_server_entry.py) runs `serve.Engine` over a stand-in whose available symbols come from the Metal source. It exercises streamed tokens, a session switch, seeded sampling and a manifest round trip. Removing each new binding in turn fails construction before open.
- [The C API test](../../tests/metal/decode/test_api.cpp) ran with a CPU stand-in for Metal and a four-layer converted fixture. Snapshots at positions 3 and 13 straddle its indexer budget of 8. The test compares continued tokens, full logits and serialized state, including reload into a different fitting context. A second model that never ran the sequence loads the session, takes one step and saves the same bytes as the first, which covers the blocks one step's logits do not read. Before the reload the first model feeds another token at position 0, so every saved row is overwritten, and a rollback is refused after the reset and after the load. The test checks that a malformed file leaves the current sequence intact. The Metal format uses a layout checksum, catalog identity and CRC32C. It rejects CUDA sessions and omits future rows. The reference uses a separate layout.
- All 21 [no-GPU commands](../../CONTRIBUTING.md#tests) at `8e9dbb4` passed in WSL. The Qwen and Mistral registry tests need `HF_HUB_OFFLINE` unset to exercise their download stubs. The optional checks for real tokenizers and Mistral image pixels skipped because the files or OpenCV were unavailable. In an earlier run, passing an ignored SIGINT into the old test children reproduced the seven interrupt failures, including the download stub falling through to `KeyError: 'sleep'`. Both CLI suites passed with that same inherited disposition after restoring the handler in the children.

To reproduce the synthetic route check, run the following with seeds 1, 2 and 3. The prompt warms the cache separately. The output counts the union of experts per layer in first-use order and all pairs in the non-overlapping decode windows, including the short tail.

```sh
B=stbl/build/metal/cache
for seed in 1 2 3; do
    "$B/trace_tool" synth --out "$B/$seed.trace" --shape 40,256,8 --prefill 43 --decode 2048 --seed "$seed" --reuse 0.4
    "$B/cache_sim" forwards --trace "$B/$seed.trace" --capacities 2048,3072,4096,5120,6144,6857,10240 --json "$B/$seed.json"
done
```

These synthetic runs exercised 168 width and capacity combinations. At width eight each layer had 64 pairs and averaged 30.42 to 30.51 distinct experts. The simulator models LRU without prefetch. A cache with 10,240 slots still has to load a key the first time it appears.

These traces check the simulator and are no input for the cost model. At 5,120 slots and width one they miss 35.8 to 36.1 lookups a token, where the [device missed 9.9](phase4-m5pro-decode.md) on real routes. The shared experts per layer follow from the `--reuse` value chosen here. Both numbers have to come from the three captured traces.

To price a run, supply a JSON file with `step`, `fixed`, `pair`, `miss` and `draft` in milliseconds and arrays `dense` and `head` of eight times each, in width order.

```sh
python3 tests/metal/decode/forward_cost.py "$B/1.json" prices.json
```

## Multi-column dense operations

The [column projection](../../stbl/metal/compute/kernels_columns.metal) and the [Qwen4 kernels](../../stbl/models/qwen4_moe/metal/kernels_qwen4_columns.metal) use separate libraries so the measured single-column shaders keep their hashes. Each SIMD group reads one weight row and maintains 32 FMA chains per input. The [encoders](../../stbl/models/qwen4_moe/metal/gated_residual_columns.h) share weights across positions. Each scratch field holds contiguous vectors in position order. A mix takes five dispatches at any width, or four for the final mixer, which has no inject projection.

At each width from 1 through `COLUMNS`, [test_dense](../../tests/metal/decode/test_dense.cpp) compares the BF16 outputs and FP32 traces bit for bit with separate single-position calls. It checks both norm orders, the mix and its intermediate vectors, the write-back and the fused write-back with the next norm. The test uses distinct inputs per position and checks the unused output space. A restricted head is compared with the same rows of the full single-position logits.

Under WSL the CPU dispatcher ran the shader sources on a five-layer synthetic checkpoint. All 11 sites and 85 checkpoint matrices matched at widths 1 through 8. Three additional synthetic matrices and a five-row prefix of one of them brought the projection count to 89. The [mutation test](../../tests/metal/decode/test_column_mutations.py) caught all eleven changes, including an exchange of the two norm sum orders and a reversed reduction in the column projection.

Run the following on a Mac from the repository root. The first command uses the checkpoint weights with generated inputs at every site and projection, including the routers and output head. Passing `IDS` also runs the separate host-decode comparison on prompt vectors. Each `timing columns` line gives the median GPU time of 200 batches after 96 warm-up batches, for one operation over n positions (`together`) and for n single-position dispatches of it (`single`). The two kinds of batch alternate. The residual operations are timed on synthetic inputs with 2,048 hidden values and a low rank of 256, the projections once per matrix shape of the checkpoint. At `fcfeb78` the Mac compared the column projections of the production checkpoint at all eight widths ([649 matrices](m5pro-integration.md#verification-and-limits), three of them synthetic). The committed reports hold no such result for the residual operations and no GPU timing of either.

```sh
make -C stbl/metal/engine test-dense CKPT="$CKPT" COLUMNS=8
python3 tests/metal/decode/test_column_mutations.py stbl/build/metal/decode/test_dense
```

## Forward and session checks on the host

The engine Makefile routes `decode` with `FORWARD`, `ROLLBACK` or `DRAFT` to the [C API check](../../tests/metal/decode/check_forward.py). It takes `CKPT` and `IDS`. The supplied IDs are the prompt and `TOKENS` includes that prompt. The check generates any remaining positions with single steps. It compares each retained prediction and full logit row, then the serialized state, after replaying the sequence through the same library. `ROLLBACK=random` changes the dropped inputs. `DRAFT=1` measures fixed-block acceptance by depth. The check cannot tell a loop of single steps from a fused forward with the same outputs.

The [Metal decoder](../../stbl/models/qwen4_moe/metal/decoder.cpp) retains the original `step` path for comparison. A forward queues one embedding and 16 n-gram rows per position. It acquires each layer's union of experts once, runs each selected pair with the configured F11 kernels and reduces each column in rank order. A layer uses one submission, split into two when QSA needs host selection. The head adds one more. On the qualified M5 Pro profile, a block whose positions all lie in 256 through 32,767 runs the [parallel attention](m5pro-attention.md#attention) for each column and selects in the same submission. The columns share the barriers between its stages, so each needs its own block partials, trace and gate. At a context of 32,768 that workspace takes about 52 MB, shared by all layers. There, every BF16 projection of a forward also runs once per column, because a shared weight read took longer than separate dispatches. Other devices keep the shared read. On the four-layer fixture, two blocks of eight took 11 submissions. Only the second block crossed the indexer's budget.

On the 48 GiB M5 Pro, `c59be8c` was compared with `e3e1dc8`, which lacks the parallel columns and the separate mixer projections. Both prefilled the same 4,096 LongBench tokens in blocks of eight from an empty cache, in the order base, new, new, base. All four runs gave the same token, logits and session.

| Measurement | `e3e1dc8` | `c59be8c` |
|---|---:|---:|
| Prefill of 4,096 tokens, both runs (s) | 157.89, 157.79 | 121.42, 121.20 |
| Block of eight, positions 256 to 2,039 (ms) | 320.6 | 267.5 |
| Block of eight, positions 2,056 to 4,095 (ms) | 358.8 | 265.2 |
| GPU time in QSA layers, positions 2,056 to 4,095 (ms) | 112.4 | 45.9 |
| GPU time in GDN layers, positions 2,056 to 4,095 (ms) | 143.0 | 119.3 |
| Submissions per block past the indexer's budget | 51 | 41 |

The rows for blocks come from one profiled pass per build. The full 16,652 tokens took 501.7 s on `c59be8c`. The width sweep at `2a2f646` took 778.7 and 779.5 s in blocks and 773.3 s in single steps, in a different session. The C API check also passed at width eight with random rollback through 2,120 positions.

At width eight, the shared weight read was slower than eight separate dispatches for every BF16 matrix timed, including the vocabulary head (31.2 against 26.9 ms). `c59be8c` avoided it in the mixer only.

`9e7c455` applies separate dispatches to every projection. It was compared with `14d92b9`, the merge of the changes above, with the same input and order. The four 4,096-token runs again gave the same token, logits and session. All 650 BF16 matrices matched their single projections at widths one through eight with both encoders. For every timed shape and width the shared read was slower, by 1.16 times at the least (the head at width eight). [Newer shared kernels](bf16-tiles.md) are faster for the large matrices and now replace separate dispatches there.

| Measurement | `14d92b9` | `9e7c455` |
|---|---:|---:|
| Prefill of 4,096 tokens, both runs (s) | 121.71, 121.68 | 104.20, 104.22 |
| Prefill of 16,652 tokens, one run (s) | 501.7 on `c59be8c` | 432.6 |
| Block of eight, positions 2,056 to 4,095 (ms) | 265.0 | 225.4 |
| GPU time of that block (ms) | 198.0 | 157.0 |
| Encoding time of that block (ms) | 8.8 | 9.9 |
| Warm block of 2, 4 and 8 positions (ms) | 85.8, 144.0, 264.6 | 71.0, 121.0, 224.9 |

Warm blocks are means over the second and third pass of the same 304 tokens. A single step took 45.1 ms there.

[Grouped F11 columns](forward-f11-columns.md#results-on-the-m5-pro) are now the default on the M5 Pro. They took the same 4,096-token prefill from 105.1 to 100.2 s on average.

The [fold](../../stbl/models/qwen4_moe/metal/forward.cpp) commits just the retained GDN deltas and ring rows. QSA can leave rejected K/V and pooled rows allocated because subsequent attention and session writes stop at the live prefix. A new forward folds into its first submission. Saving or drafting can submit the fold on its own. `stbl_step_n` chunks inputs above eight and only its final chunk remains reversible. A final chunk of two to eight positions rolls back to any prefix. A chunk of one position runs the single-step path. On the M5 Pro that path has the [parallel attention](m5pro-attention.md#attention) and takes one submission a layer. `stbl_rollback(0)` after it is refused. `stbl_prefill` commits the prompt in blocks of eight and returns the last prediction. A leaf is refused.

The [standalone decoder](../../tests/metal/decode/decode.cpp) checks the number and order of submissions, counts distinct experts independently, and compares layer outputs, BF16 logits and hashes of live state against single steps. It checks each intermediate fold after the next forward has run, changes rejected inputs and poisons future QSA rows before reuse. The C API check opens a fresh model for replay and restores the empty session to preserve the starting price estimates. Timed forwards require all input IDs up front so generating them cannot warm the same routes.

With `--forward 8 --rollback random`, a 16-position run dropped 16 inputs across five blocks. A width-seven run matched serial execution through 133 positions, crossing the 128-key boundary. The [mutation test](../../tests/metal/decode/test_forward_mutations.py) caught 14 changes to the fold, masks, rings, expert ranks, rollback and lease handling. With `FORWARD=8`, `faults-run` passed 21 expected failures and four recoverable cases. All four output digests matched the clean run. The target now also starts over after each failure that a reset can follow and compares the new sequence with the clean run, and it replaces a binding a second time, which must fail the token. Both hold for single steps and for `FORWARD=8` on the CPU dispatcher. A separate `score_nan` injection failed at host selection in the final column of a split QSA layer. Its block counts are recorded per column and host selection time goes to `select_us`.

A step or forward that fails after all its completions were reported ends its sequence. `stbl_reset` or `stbl_state_load` then makes the model usable again. After a completion that was not reported, both fail with a message in `stbl_error` and the model has to be opened again. A missed row deadline ends the step without waiting for its other rows. The [decode loop report](phase4-decode-loop.md#after-a-failure) lists the cases.

The Metal C API passed `check_forward.py` with random rollback at all eight widths over 24 positions. It also passed a 64-token prefill and continuation, plus saves and reloads on both sides of the fixture's first index selection at 12 visible rows. Most decoder runs used the ordered CPU GEMV reference for column projections. A separate eight-position C API run used the simulated column shader, as did the dense checks above. The production shape requires saves at 2,051 and 2,052 positions.

For the production geometry the cache reserves two 64-expert main leases, plus eight pins when MTP is enabled. A prefetch round needs another eight slots. Hit and miss counts reflect distinct leased experts in each block. Route dumps still contain every position's ranked list.

### MTP through the Metal API

When cache fill and drafts are both enabled, only the newest flushed successor can issue a draft hint. The hint expires when the draft call ends, including a round that makes no proposals. This leaves the shared prefetch budget available to the next main layer. The regression runs with fewer slots than the number of experts so preloading cannot hide stale holds.

The `--write-mtp-fixture` variant has 4,096 untied head rows. After conversion, `test-mtp-decoder` compared 1,024- and 3,072-row scoring, a draft crossing the 128-key boundary and calibration on a positive gap with the host reference. The `--mtp` mutation suite caught a missing mask extension, unrestricted scoring and a discarded margin.

Set `STBL_DSPARK=1` before open to load the [MTP layer](../../stbl/models/qwen4_moe/metal/mtp_decoder.cpp). It shares the embedding, BF16 head and expert cache. Its group 1 experts have separate counters. A flush pairs each retained main output with the next true token. Two to eight pairs share one request for their embedding rows and one submission. A hint needs the routes of the newest successor, so with hints enabled that pair goes alone. The newest output waits for its successor. Only the anchor selects key groups. Later drafts extend its mask without recomputing the index. The [head test](../../tests/metal/decode/test_mtp_decoder.cpp) compared tokens, runner-up IDs and logit gaps at all seven depths against the CPU reference in both norm layouts.

`decode --draft` prints each round's tokens, gaps and accepted prefix. With nine forced inputs and 17 positions, all eight rounds preserved the serial logits and folded state. The fixture repeats adjacent head rows and produced zero gaps. None of the seven tested first proposals matched. This run exercises rejection and gives no estimate of production acceptance.

At open the library times a second column projection over the full head after a warm-up and prices reads using the model's byte counts. It publishes the same environment defaults as the host adapter. The mock's timing is synthetic. The [ABI test](../../tests/metal/decode/test_device_draft.py) checked a zero-draft decision, a full block, conditional labels, state restore, user-supplied prices and the seven output slots used by Python. Its `--cli` mode ran `run.py` with a tokenizer stub and compared every output ID and logit bit with fixed, automatic and disabled drafts.

With `--all-keeps` the same test saved the sequence after 13 inputs, then compared all 44 width and prefix combinations with serial snapshots, including the MTP rows and carry. It changed every rejected input. All saved bytes matched. A block of one position now stays, which leaves 43 combinations. The CPU dispatcher also passed the forward and draft checks with ASan and UBSan. ASan reported limited support for the simulator's user-space context switches.

The [suite runner](../../tests/metal/decode/run_suite_session.py) runs without drafts by default. `ARGS=--compare-drafts` selects the paired mode for `check1` and `check2`. Check 1 compares prompt IDs, generated IDs and every logit bit, excluding draft metadata. Check 2 reverses the order of the sample and mode pairs in the second round, keeps each mode's files separately and requires equal `ids.json` contents across both modes and rounds. It reports the spread for each mode, the rate difference and the number of drafts verified. A zero count means the rule never verified a proposal. The host tests exercise the schedule and archive checks with stand-ins, including a signed-zero logit change that leaves the tokens alone.

## Repeat on a candidate Mac build

Verify the real MTP inventory with `make -C stbl/metal/engine test-mtp-headers CKPT="$CKPT"`. Match all three original trace files to the SHA-256 values in the [decode archive](phase4-m5pro-decode.json) before running the same simulator command on each. Run `make -C stbl/metal/engine test-draft-reference` where torch and the tool share a machine. Measure the column kernels, the restricted head and the full forward before choosing the order of draft and prefill work.

Run `make -C stbl/metal/engine test-state CKPT="$CKPT" IDS="$IDS"` with at least 16 token IDs and repeat the CLI tests on macOS. Both passed in the [Phase 4 suite session](phase4-suite.md#host-tests-on-the-mac) at `84d7c7b`. The [F11 comparison](forward-f11-columns.md#results-on-the-m5-pro) covered random rollback at width eight. Run all eight widths, fault recovery and the [HTTP test](phase5-server-http.md) against the library used for the paired suite.

Run `make -C stbl/metal/engine test-mtp-store CKPT="$CKPT"` on the Mac with both converted stores. Compare acceptance at each depth on check 1 and the three trace prompts, in both norm layouts. Measure it on a prompt past 2,051 tokens as well before deciding whether draft rows should sit at Transformers' positions.

The [draft measurement](phase5-draft-width.md) compared IDs, full logits and times with drafts disabled. Drafts gained 11 to 12% on short prompts and lost on a prompt of 2,200 tokens, whose answer had only 24 tokens. With 256-token answers, [14 prompts of 2,513 to 7,993 tokens](phase5-draft-length.md) all gained, 12% together, so no length limit was added.
