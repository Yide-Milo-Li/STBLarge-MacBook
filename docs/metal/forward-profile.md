# Qwen4 Metal forward profiles

[forward_profile.py](../../tests/metal/decode/forward_profile.py) feeds fixed token IDs to the standalone [decoder](../../tests/metal/decode/decode.cpp) in time mode. The profile uses the existing submissions, routed leases and full vocabulary projection. It adds host clocks, dispatch counts, cache snapshots, logit hashes and JSONL output. Those observations cost time and can change the spacing between blocks. Use the regular benchmark for acceptance.

## Capture

Supply the path to a profile-capable `decode` binary with `--a`, the checkpoint with its adjacent stores with `--ckpt`, a decimal ID file with `--ids` and a new directory with `--out`. The normal Metal build target in [the engine Makefile](../../stbl/metal/engine/Makefile) is `../../build/metal/decode/decode` relative to the engine directory. Use custom prompts or training prompts for experiments. Keep the benchmark samples out of tuning.

- Each round runs serial `step()` (recorded as `forward: 0`) and `forward()` at widths 1 through 8. `--widths` selects a subset and always includes the serial control. Width 1 still uses the column path. `--tokens` limits the input prefix. The final block can be shorter than requested.
- Add `--b` for a second binary. Point `--root-a` and `--root-b` to the corresponding shader checkouts. Both default to the checkout containing the runner. Use an even `--rounds` count for A/B. Each width runs A then B on odd rounds and B then A on even rounds. The sweep also reverses direction. The default is two rounds.
- Each process starts with a fresh decoder and cache. `--passes` defaults to two sequences in that process. The decoder restarts between passes and retains cached experts. Pass 1 includes demand loads unless `--preload` filled the cache. Later passes can still miss. The OS file cache is uncontrolled. Match `--context`, `--capacity`, `--readers` and `--pair` across builds.
- Use `--f11-columns a`, `b` or both to run those builds with `STBL_METAL_F11_COLUMNS=1`. The others run with `0`, since the M5 Pro groups by default. The same binary can serve as A and B. The plan then holds the hash of `kernels_f11_columns.metal` for that build, and every raw header names the library its process loaded. The capture stops if the checkout lacks the source or a binary ignores the option. `--pair scalar` runs without grouped columns, so the runner and the analyzer refuse it together with `--f11-columns`. Serial steps never load it. The runner refuses an inherited `STBL_METAL_F11_COLUMNS` and keeps every other `STBL_METAL_*` variable from the decoder.
- The decoder acquires its usual exclusive measurement lock. The default is to fail immediately on contention. `--lock-wait` allows a bounded wait in seconds per invocation after a busy refusal, before the capture file exists. Inspect the corresponding log for refusals.
- The runner stores binary and shader hashes in `plan.json`, a log and raw JSONL per invocation, and an ordered list of raw file checksums in `completed.json`. The analyzer produces `summary.json` only after validation. Raw files include token IDs and predictions. Use inputs suitable for sharing if you intend to share those files.

For a single raw file, the standalone decoder accepts `--mode time --forward-profile FILE` with fixed input, optionally `--forward N` and `--passes P`. It refuses an existing output, fault injection, random rollback, draft, prefetch, trace and separate digest or route outputs. The directory analyzer needs the runner's manifests.

## Reading a block

Times with the suffix `_us` are microseconds. The first record identifies the device, model, execution mode and shape. Each block records its pass, starting position, actual width, layer and submission arrays, and one row per position containing the input, prediction and FNV-1a hash of the complete BF16 logits. An end record closes each pass.

| Field | Scope |
| --- | --- |
| `wall_us` | Decoder block including any previous retained fold. Excludes logging, digesting, restart and model setup. |
| `layers[].entry`, `exit` | Host encoding and dispatch counts for gated residual operations. Entry includes `ple` on its layer. Exit includes `router_shared` for router and shared expert projections and activation. |
| `layers[].attention` | GDN or QSA projections and body, including both halves for split QSA. A serial dense-mask list built inside the encoder belongs here. |
| `layers[].routed` | Slot validation, planning, routed GEMVs, activation, reduction and combine for that layer. `pairs` counts ranks across columns. `unique` counts distinct expert IDs leased. |
| `route_us`, `qsa_select_us`, `lookup_us`, `ready_us` | Host route selection and union, QSA lists built outside encoding, previous lease release plus current acquisition, and ready-slot checks. The block lookup total includes the final release at the head. |
| `slot_wait_us`, `row_wait_us` | Elapsed host calls waiting for expert slots and embedding or n-gram rows. Reader-thread times in `cache` are summed nanoseconds and can overlap one another and decoder work. |
| `head`, `head_us` | Encoding of the final write-back, mixer and vocabulary projection, then the separate host scan of all logits. |
| `fold` | Encoding of the GDN state fold for the preceding forward, in the first submission of this block. Zero for serial steps and for the first block of a pass. |
| `submits[]` | One command buffer each. Part 0 is a whole submission, parts 1 and 2 are QSA front and back. Layer index equal to the layer count denotes the head. `done_us` is cumulative from block start. |
| `final_commit_us` | Separate wall time to fold the last forward at pass end. Serial has no pending forward. No GPU breakdown is attributed to this final fold. |

A layer's first submission also runs the preceding layer's routed work. The head submission reads the last routed lease. The first submission of a later forward can fold the previous block. The GPU clock covers the entire command buffer. Per-kernel GPU times for dense projections, PLE, expert GEMVs and the head are unavailable.

## Analysis

[forward_profile_analysis.py](../../tests/metal/decode/forward_profile_analysis.py) verifies file order and hashes, model and device identity, full pass and tail coverage, route and dispatch counts, nested clocks, submission order and monotonic completion. Every build, width and pass must reproduce the serial input IDs, predictions and logit hashes. A hash comparison cannot replace the existing full correctness and rollback tests.

`total_us` sums block walls and the final commit. `host_us` partitions that elapsed time, including measured commit and wait calls, ready-slot checks separated from encoding, and an unclassified remainder. These are elapsed intervals on the driving thread. `encode_detail_us` breaks down a subset of encoding, subtracting the nested PLE and router/shared scopes from the dense residual scopes. The command buffer's `batch_us` runs from commit to completion, inside the host commit and wait calls. Its `gpu_us` is nested again. Never add these device clocks or reader times to the host total.

For an interval of length X in a pass of length T, the ideal limit is T / (T − X) if all other work stays fixed. `host_speedup_limits` uses individual host intervals. `stage_speedup_limits` uses each stage's host encoding, the host intervals outside encoding that go away with it (`stage_host_us`) and the **entire GPU duration of every submission that contains it** (`gpu_envelope_us`). The host intervals are the logit scan for the head, the block lists for QSA, route selection for the router, selection with lookup, slot wait and ready checks for the routed experts, row waits on the PLE layer, and the final commit for GDN. GDN also includes the fold. The limits keep the number of submissions, their scheduling gaps and the unclassified host work, such as the ring copies before a fold, unchanged. These deliberately loose bounds overlap. Removing a stage rarely saves its whole envelope. A null limit means no finite bound. The A/B ratio is A time divided by B time, paired by width, round and cache pass. Values above one favor B.

The draft scenario uses [expected_tokens](../../tests/metal/decode/forward_cost.py) and [compare_price](../../tests/metal/decode/draft_experiment_analysis.py). It charges every proposed position, including rejected ones, and clips the last block. The defaults assume free proposals and complete acceptance. Set `--draft-ms` per proposal and `--acceptance` for the same conditional probability at every depth. Break-even tokens equal average round cost divided by the corresponding serial cost per token. The conditional threshold is null when no proposals fit or even full acceptance falls short. `can_beat_serial` requires a strict gain. This fixed-input estimate excludes rollout-dependent route changes, rollback and draft state costs beyond the supplied price.

## Host checks

The offline tests use synthetic records. The WSL integration used g++ and Python 3.12 with a CPU dispatcher and a four-layer Qwen4 fixture. Mock captures store null device timings and suppress speedups. These checks provide no Metal performance measurements.

```bash
python3 -B tests/metal/decode/test_forward_profile.py
```

For the fixture run, set `DECODE` to the mock binary, `CKPT` to the fixture, `IDS` to its ID file and `OUT` to a new directory. The driver uses the same interface for device captures with production inputs and without `--mock`.

```bash
python3 tests/metal/decode/forward_profile.py --a "$DECODE" --ckpt "$CKPT" --ids "$IDS" \
    --out "$OUT" --rounds 1 --passes 2 --tokens 13 --context 64 --capacity 96 --lock-wait 600 --mock
python3 tests/metal/decode/forward_profile_analysis.py "$OUT" --draft-ms 0 --acceptance 1
```
