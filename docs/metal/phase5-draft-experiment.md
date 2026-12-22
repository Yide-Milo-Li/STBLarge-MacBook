# Qwen4 draft experiment

[Capture](../../tests/metal/decode/draft_experiment.py) compares greedy generation through the Metal C API. [Analysis](../../tests/metal/decode/draft_experiment_analysis.py) reads the saved JSON with Python alone. Use independent prompts or [training prompts](../../scripts/prompts_train.json) for experiments. Keep the 13 speed-check samples out of parameter selection.

## Run a comparison

Start at the repository root. Set `CKPT` to the checkpoint directory, `LIB` to the library and `BACKEND` to `host` for the CPU adapter, `mock` for the Metal API with a CPU dispatcher, or `metal` for the device. The capture checks the Metal label against the platform and library linkage using the [capacity probe](../../tests/metal/decode/capacity_probe.py). It records hashes of the library, config and prompt IDs. Keep the checkout revision and machine details with the capture.

For Apple Silicon, the [engine Makefile](../../stbl/metal/engine/Makefile) target `../../build/metal/decode/libstbl_metal.so` builds the library under `stbl/build/metal/decode`. Set `STBL_METAL_ROOT` to the absolute path of `stbl` for that build. The checkpoint needs both converted stores with MTP weights. Leave dump options unset. The tool opens a fresh model nine times per prompt, one at a time. `--capacity` sets expert slots for every open and defaults to the library's choice.

Set `SHORT` and `LONG` to files of whitespace-separated token IDs for this checkpoint. Repeat `--ids` for more prompts. [prompt_ids.py](../../tests/metal/decode/prompt_ids.py) accepts custom text with `--prompt`. To test the transition, supply prefixes with 2,051 and 2,052 tokens for the production shape. The first selective anchor has `(budget // ratio + 1) * ratio` visible rows. Each round records its starting position. `anchors_at_or_past_selection` counts positions at or above that threshold even if the rule skips the head.

Use fresh output paths. These commands also run with the CPU adapter and a synthetic checkpoint.

```sh
D=tests/metal/decode
OUT=$(mktemp -d)
python3 -B "$D/draft_experiment.py" --backend "$BACKEND" --lib "$LIB" --ckpt "$CKPT" \
    --ids "$SHORT" --ids "$LONG" --steps 32 --out "$OUT/capture.json"
python3 -B "$D/draft_experiment_analysis.py" "$OUT/capture.json" --out "$OUT/analysis.json"
```

`--steps` counts consumed positions after prefill. Each run continues through EOS to the same position. The last prompt prediction supplies the first anchor. Each round consumes that anchor plus the longest agreeing draft prefix. The next prediction becomes the following anchor. The comparison includes the last prompt prediction and the prediction after every retained position, including the final continuation.

## What must match

The baseline opens with `STBL_DSPARK=0` and calls `stbl_step`. For each value of `STBL_QW_MTP_HNORM` (0 for one variance, 1 for one per stream), four runs open with MTP enabled.

| Mode | Operation |
| --- | --- |
| serial | Single steps to establish the MTP state for this layout |
| fixed | `stbl_draft` with seven proposals |
| auto | `stbl_draft_auto` with the library's margin rule, calibration and dynamic cost, plus [VerifyCost](../../stbl/run.py) fitted afresh to this run's verification calls |
| zero | `stbl_draft_auto` with dynamic cost disabled and only a marginal verification price, forcing zero proposals and no draft expert lookups |

The three drafting modes always call `stbl_step_n` and `stbl_rollback`, including a one-position verification when no proposal survives. An ordinary auto round can read experts and then decline to verify a proposal.

Every run must match the baseline hashes of greedy token IDs, full FP32 logit bits and live main state, including history. The [session](../../stbl/metal/engine/session_state.h) starts with a layout-specific header. The baseline determines the length of the common main payload. The experiment compares the model identity and that payload, then checks the MTP cache and carry against the serial run of the same norm. The trailing [draft rule](../../stbl/metal/engine/draft_rule.h) prices and fit vary with timing and labels. Each run separately reloads the entire snapshot, validating its checksum and rule, and must save identical bytes again. No snapshot leaves memory.

## Read the measurements

The capture keeps the proposed count before clipping. Verification takes at most the remaining budget including the anchor. Clipping avoids a false rejection at the end. When clipping changes an auto block, the ABI skips its calibration verdict because the block differs from the proposal. The analysis still scores the observable prefix. `calibration_labels` is the number of verdicts in the saved fit. The analysis requires it to equal the number implied by the unclipped auto rounds, and zero for the other MTP runs.

At depth `d` from 1 through 7, `eligible` counts rounds with room for the anchor and `d` proposals. Of these, `offered` counts rounds proposing at least `d`, `reached` counts those matching the first `d - 1`, and `accepted` counts those matching all `d`. The report divides `accepted` by `reached` for conditional acceptance, by `offered` for cumulative acceptance and by `eligible` for yield including policy stops. A zero denominator gives `null`. Earlier rejections leave later conditional outcomes unknown.

`verified_positions` counts all main rows evaluated, including discarded rows. `verified_tokens` counts retained anchors and accepted drafts. Dividing that count by rounds gives `tokens_per_round`. Measured round time sums the wall times of the draft, verification and rollback calls. Serial time uses the single-step call. Both include returning logits. They exclude loading, prefill, Python checks and the final save, which folds any last pending rows. These fixed-order diagnostics do not measure end-to-end throughput or control for OS file caching.

- Draft call time includes any pending fold and flush. The ABI exposes no separate per-round flush timer, so `flush_ms` is `null`. Auto and zero snapshots supply `flush_ema_ms`, the rule's final moving average, initialized at zero and updated with 10% of the latest observation. The device observes [MTP flush](../../stbl/models/qwen4_moe/metal/mtp_decoder.cpp) and the CPU adapter observes the host fold. The first observation can include work for the prompt. The analysis rejects an average above the same average of the draft calls, which contain every flush. Never add this average to the measured total.
- `counters` subtracts the post-prefill values from the pre-save values of `stbl_stats`, `stbl_draft_stats` and the populated main-model slots of `stbl_timing`. The CPU adapter replays routes through an LRU and has no component timings, so they are `null`. The analysis refuses a `mock` or `metal` capture without them. With `STBL_METAL_PREFETCH_FILL=1`, experts read ahead of their use count as hits, so misses no longer cover every read. Component times can overlap. The API exposes neither per-draft margins nor separate GPU times for each sublayer.
- For a serial cost of `S` ms per token, a round taking `T` ms needs more than `T / S` tokens to win. With `K` retained tokens per round, the time budget is `K * S` and the speed ratio is `K * S / T`. Comparisons use the same prompt's MTP-disabled baseline.
- `verify_prior_s` holds the auto run's opening intercept and slope in seconds, and `options` the overrides set by the caller (`null` for the library's default).

## Try different costs offline

Set `PRICES` to a JSON file containing an array of scenarios. This example uses arbitrary test inputs in milliseconds.

```json
[
  {"name": "captured prefixes", "verify_ms": [2,3,4,5,6,7,8,9], "draft_ms": 0.5, "flush_ms": 1},
  {"name": "assumed probabilities", "verify_ms": [2,3,4,5,6,7,8,9], "draft_ms": 0.5, "flush_ms": 1,
   "acceptance": [0.5,0.25,0,0,0,0,0], "serial_ms": 4}
]
```

```sh
python3 -B "$D/draft_experiment_analysis.py" "$OUT/capture.json" \
    --scenarios "$PRICES" --out "$OUT/scenarios.json"
```

Each norm's fixed run gives estimates at depths 0 through 7. Price one verification including rollback at the corresponding width, plus one flush and the per-proposal price times depth. Include expert read costs in those inputs only once. Omit `serial_ms` to compare with measured serial steps.

Without `acceptance`, the tool caps the observed retained lengths at each proposed width and averages over the same fixed rounds with room for eight positions. Without full rounds, estimates above depth zero are `null`. Supplying seven conditional probabilities uses [the expected prefix length](../../tests/metal/decode/forward_cost.py) instead. These scenarios hold the sample fixed. They cannot predict new round boundaries, changes to the online fit or cache pollution.

## Reproduce the host checks

The five-layer synthetic checkpoint has an index budget of eight and a group size of four. The host test exercises both layouts, two prompts, clipped tails, calibration verdicts, the verification prices passed to the library, invalid captures and a logit change that preserves the token. It ran under WSL with g++ and Python 3.12. `make test-host` runs only its offline part, without NumPy or a checkpoint.

```sh
D=tests/metal/decode
B=stbl/build/metal/decode
CKPT=$(mktemp -d)
make -C stbl/metal/engine CXX=g++ test-host ../../build/metal/decode/host_draft.so ../../build/metal/decode/test_host_decode
"$B/test_host_decode" --draft "$CKPT"
python3 -B "$D/test_draft_experiment.py" --lib "$B/host_draft.so" --ckpt "$CKPT"
```
