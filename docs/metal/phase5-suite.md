# Metal draft checks

The [session runner](../../tests/metal/decode/run_suite_session.py) compares drafts off and on at one revision. Checks 1 and 2 can share a directory. Give Check 3 its own directory. Follow [CONTRIBUTING](../../CONTRIBUTING.md#checks-before-you-open-a-pull-request) for comparisons against another revision on the same machine. Keep the 13 samples out of tuning.

## 4,608 slots on the 48 GiB M5 Pro

The [library default](phase5-capacity.md#verify-the-m5-pro-scan-offline) uses 4,608 slots through 16,384 positions and 3,840 above that. The short-context choice came from two [training prompts](../../scripts/prompts_train.json), `code-c-1` and `en-story-2`, at an 8,192-position context on `60c1254`. Each size ran twice in opposite order with drafts off and on. The 4,608-slot runs beat the matching 4,096-slot runs in all eight cases. Both sizes had eight valid timings. At 5,120 slots, pageouts or compression flagged five of eight timings. Only that size used parallel CRC. In a separate standalone decoder test, one of two 4,608-slot runs recorded compression after warm-up.

The candidate `0f4659a4` still used 4,096 slots above 16K. It ran the unmodified suite with a 60-second VM preflight per cold process. Check 1 matched all 256 IDs and every FP32 logit across draft modes. The IDs and stored top-two arrays from all 34 speed runs matched `ab5826e` and `f0a7f9b`. Both speed checks passed strict timing.

| Check | Slots | Cold runs | Verified drafts | Drafts off, tok/s | Drafts on, tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | 4,608 | 8 | 1,182 | 22.053 | 25.431 |
| 3 | Both sizes | 26 | 12,526 | 20.761 | 23.571 |
| 3, up to 16K | 4,608 | 20 | 8,907 | 21.560 | 24.708 |
| 3, above 16K | 4,096 | 6 | 3,619 | 18.095 | 19.780 |

Check 2 ran 2.6% slower with drafts off and 3.4% slower with drafts on than the 5,120-slot session at `ec842dd`. In Check 3 the ten shorter prompts each ran faster in both modes than in the 4,096-slot confirmation at `ab5826e`. The two length groups contain different prompts. The longest context was 23,552 positions. This run did not test 32K capacity.

## 5,120 slots again at `ec842dd`

`ec842dd` opens 5,120 slots up to 16,384 positions and keeps the uncached weight reads of `ab5826e`. [Checks 1 and 2](phase5-m5pro-ec842dd.json) ran five and a half hours after the last restart, after ten minutes without other work, with `--vm-quiet-seconds 60`. **Check 2 passed strict timing at the speed of `f0a7f9b`:**

| Revision | Slots | Weight reads | Flagged runs | Drafts off, tok/s | Drafts on, tok/s |
| --- | ---: | --- | ---: | ---: | ---: |
| `f0a7f9b` | 5,120 | File cache | 3/8 | 22.617 | 26.316 |
| `ab5826e` | 4,096 | Uncached | 0/8 | 21.262 | 24.122 |
| `ec842dd` | 5,120 | Uncached | 0/8 | 22.649 | 26.339 |

All token IDs and stored top-two arrays equal those of the other two sessions, and Check 1 gave the same 256 IDs and FP32 logits. Misses per token are those of `f0a7f9b`, 12.21 on `c-hashtable` and 6.24 on `en-story` with drafts off. The two rounds differ by at most 2.1%.

Memory stays tight at this size. At least 25.9 GiB were free before each run of Check 2 and 0.24 GiB at the lowest point. Check 1, which is not timed, recorded 83,151 compressions, 40 pageouts and 16 swap-outs in its first run and 5,887 compressions and 2 pageouts in the second. The runs of Check 2 recorded none. The preflight and the staging differ from `f0a7f9b`, and the record does not hold the swap or compressor use at the start, so the session does not show what kept the timing clean. Free memory at the start averaged 26.9 GiB in both sessions. Check 3 and the 32K scan were not repeated on this build.

## M5 Pro retest at `ab5826e`

The [retest](phase5-m5pro-ab5826e.json) passed the automatic 32K scan and strict Check 2. The first Check 3 session failed strict timing on one run. A separate run of all 13 pairs passed strict timing together with the original short session and capacity report.

The 48 GiB M5 Pro had just restarted and swap use was zero. The library opened 4,096 slots in every speed check and requested uncached weight reads. The first session required 15 seconds of stable VM counters before each cold process. The confirmation used the same library, sample order, caps, pauses and timed intervals.

| Check | Flagged runs | Verified drafts | Drafts off, tok/s | Drafts on, tok/s |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0/8 | 1,172 | 21.262 | 24.122 |
| 3, first session (diagnostic) | 1/26 | 12,706 | 20.072 | 22.642 |
| 3, independent confirmation | 0/26 | 12,448 | 20.117 | 22.699 |

The first session recorded 2,653 system-wide compressions during `tau-airline-113` with drafts off. The counters cannot identify which process caused them. No speed run recorded pageouts or swap activity.

Before the confirmation the Mac stayed on AC for ten minutes with normal pressure, stable counters and zero swap use. Free memory stayed above 25 GiB. The runner then required `--vm-quiet-seconds 60` before each of the 26 cold starts. None recorded new compressions. The minimum sampled free memory across Check 3 rose from 9,610 to 38,404 pages of 16 KiB each. One passing session cannot establish how often the longer wait helps.

Both full sessions produced 24,746 tokens per mode. Windows verified all 143 files in each manifest and reproduced both strict verdicts. The short session and capacity report were byte-identical between archives. All 34 ID files and their stored top-two logit arrays in each archive matched `f0a7f9b`. Check 1 matched all 256 generated IDs and the full FP32 logits across modes and revisions.

### Throughput against `f0a7f9b`

Check 2's maximum spread was 0.17% with drafts off and 0.25% with drafts on. The observed rates fell 6.0% and 8.3% from `f0a7f9b`. Without drafts, cache misses per token rose from 12.21 to 19.50 on `c-hashtable` and from 6.24 to 8.93 on `en-story`. The cold load logs showed nine seconds, up from eight in the earlier short session. The earlier timing was flagged, and the slot count, CRC policy, read mode and machine state changed together. This comparison cannot isolate their individual costs.

The confirmation averaged 6.6% less throughput with drafts off and 7.8% less with drafts on than the flagged full session at `f0a7f9b`. Throughput also fell in every pair where both runs had valid timing. The table matches each run to `f0a7f9b` by check, sample, round, context and draft mode. It weights each pair equally. Both archives contain the same Check 2 runs, so their pair counts overlap. These subsets help diagnose the cost of the smaller pool. They do not replace the verdicts for the complete sessions.

| Archive | Context | Slots before and after | Drafts | Pairs | Mean change in misses per token | Mean change in tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: |
| First | Up to 16K | 5,120 to 4,096 | Off | 10 | +5.45 | −7.1% |
| First | Up to 16K | 5,120 to 4,096 | On | 4 | +7.88 | −10.7% |
| First | Above 16K | 4,096 in both | Both modes | 5 | +0.004 | −2.1% |
| Confirmation | Up to 16K | 5,120 to 4,096 | Off | 10 | +5.45 | −6.6% |
| Confirmation | Up to 16K | 5,120 to 4,096 | On | 4 | +7.89 | −10.7% |
| Confirmation | Above 16K | 4,096 in both | Both modes | 6 | −0.027 | −1.6% |

## M5 Pro results at `f0a7f9b`

The [acceptance record](phase5-m5pro-f0a7f9b.json) covers one clean build on a 48 GiB M5 Pro with the BF16 Qwen4-35B-A3B checkpoint. **Checks 1–3 passed for output equality. Neither speed check passed strict timing.** The [32K scan](phase5-capacity.md#verify-the-m5-pro-scan-offline) stopped twice with MTP off.

Check 1 matched the prompt, 256 generated IDs and every bit of the 256 × 248,320 FP32 logits across draft modes. The two NPZ files had different hashes. The Mac compared the arrays directly and kept them with the raw evidence. Both modes also matched the corresponding outputs at `cc35f11`. The two revisions recorded different draft pass counts.

Each row below covers a complete session without retries. Compression or pageouts invalidated the timing comparison in both sessions. **The rates are diagnostic only.**

| Check | Cold runs | Flagged runs | Verified drafts | Drafts off, tok/s | Drafts on, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 8 | 3 | 1,193 | 22.617 | 26.316 |
| 3 | 26 | 11 | 12,852 | 21.531 | 24.614 |

Check 2 had a maximum spread of 1.95% with drafts off and 1.08% with drafts on. Check 3 generated 24,746 tokens per mode at the original caps. All 13 pairs of ID files matched byte for byte, including the 22-turn airline sample. Windows also compared the stored FP16 top-two logits for each turn. All 34 pairs matched.

The Mac and Windows both accepted the portable pair with `check-phase5`. Adding `--require-valid-timing` rejected it. Adding either capacity report to the plain check also failed. Windows verified the archive hash and all 144 files listed in its manifest. The record above contains hashes, per-run measurements and exit codes. The portable bundle stays separate from the repository.

## Run on Apple Silicon

Use a clean checkout, AC power and a quiet machine. Install the Metal engine with the `install` target in [stbl/metal/engine](../../stbl/metal/engine/Makefile). The runner selects `STBL_BACKEND=metal` on macOS and records the hash of `stbl/libstbl-metal.dylib`, falling back to `stbl/libstbl.so` for an older install. Check 1 uses the backend selected by `stbl/run.py`. The suite gets the corresponding relative path through `--lib`.

Set `CKPT` to the Qwen4-35B-A3B checkpoint with the converted stores and MTP weights. Set `BENCH` to the directory prepared for this checkpoint by the upstream [fetch and build steps](../../CONTRIBUTING.md#2-the-speed-short-check). Set `SHORT` and `FULL` to fresh directories for this revision. Run the checks from the repository root.

To wait for memory activity to settle, add `--vm-quiet-seconds 15` to `check1`, `run` and `check3`. The option accepts 0 (off, the default) through 600 seconds. Before each cold process, the runner samples memory pressure and waits for level 1 with stable compression, pageout, swap-in, swap-out and swap usage counters. It records the interval in `vm_preflight`. Missing counters or a wait longer than ten minutes or twice the requested interval, whichever is greater, stop the launch. The runner rechecks competing processes after the wait. No samples from the measured process are discarded.

```sh
runner=tests/metal/decode/run_suite_session.py
python3 -B "$runner" check1 --compare-drafts --out "$SHORT" --model "$CKPT"
python3 -B "$runner" run --compare-drafts --out "$SHORT" --bench "$BENCH" --model "$CKPT"
python3 -B "$runner" check "$SHORT" --require-valid-timing
python3 -B "$runner" check3 --out "$FULL" --bench "$BENCH" --model "$CKPT"
python3 -B "$runner" check "$FULL" --require-valid-timing
```

Check 1 compares prompt IDs, generated IDs and logit bits. Check 2 runs `c-hashtable` and `en-story` twice with `--tokens 512`. The second round reverses the sample and mode order. Omit `--compare-drafts` from both commands to repeat the no-draft checks. Custom short runs still accept `--samples`, `--tokens` and `--rounds`. A run from a changed checkout (`--allow-changes`) is reported as a custom short run with local changes.

When Checks 1 and 2 share a directory, `check` compares the revision, library, checkpoint metadata and config hash. Older Check 1 reports lack the last two fields and cannot establish checkpoint identity.

Check 3 runs the [upstream suite](../../scripts/bench_suite.py) once per mode in suite1 order, alternating off then on for each sample. Each of the 26 invocations starts a fresh process with an empty expert cache. The runner sets `SUITE_NOSPEC=1 STBL_DSPARK=0` for off and `SUITE_NOSPEC=0 STBL_DSPARK=1` for on. Clear other engine and suite overrides before Check 3, including empty ones and Metal's `MTL_*` and `METAL_*` variables. The suite reads an empty `STBL_PREFILL_LAYERWISE` as off. Check 3 has no `--allow-changes`. Both speed checks refuse warm starts and replay.

The full command omits `--tokens`. The runner checks the prepared inputs against suite1 before starting. The five original prompts have a cap of 1,024 tokens per turn. The three BFCL tasks, the airline trajectory and both LongBench v2 inputs have a cap of 512. The two LongBench-Write outputs have a cap of 8,192. EOS can end a turn early.

## Read the results

`session.md` lists the settings and the number of attempts that were run again. It includes the short check's original result lines or the two tables printed by `bench_suite.py summary`. The suite excludes the first token of each turn from decode time and gives each sample with a decode rate one vote in the mean. An immediate EOS on every turn leaves no decode rate. A zero verified-draft count means the policy verified no proposals.

`session.json` records the order, revision, host, settings, input hashes, run measurements and timing flags. Each `run-N` directory holds the no-draft results and `run-N-draft` holds the paired results. Keep each sample's `.json`, `.ids.json`, `.top.npz` and `.log`. Any byte difference in a sample's `.ids.json` across rounds or modes fails the session, including differences in decoded text or line endings. The separate `parity` command still accepts CUDA files.

The runner samples macOS VM counters and swap usage before launch, every five seconds and after exit. Swap activity, growing compression or pageout counters, missing counters, battery power, thermal warnings, an unreadable power source or thermal state, a competing process observed at launch or a missing rate invalidate timing. The counters cover the whole machine. A flag alone cannot identify the process that caused it.

Plain `check` verifies the recorded files, order, counts, rates, summaries, flags and Markdown. It can succeed with flagged timings. Use `--require-valid-timing` to reject flagged sessions and older reports without this evidence. Use `archive DIR DEST` to copy and verify the successful runs and reports. Check 1 arrays, failed attempts and lock files stay local. Inspect logs for machine-specific paths before sharing.

## Verify a pair of archives on Windows or Linux

Run these commands on the measuring Mac to make two portable copies. Use fresh destinations. Copy both directories and the [capacity report](phase5-capacity.md) as binary files. For a Git archive, keep both directories under `docs/metal/phase5-suite-m5pro/` so a Windows checkout preserves the bytes of the logs and token files.

```sh
python3 -B "$runner" archive "$SHORT" "$OUT/short"
python3 -B "$runner" archive "$FULL" "$OUT/full"
```

From the receiving checkout, with the three files or directories under `results`, run the following in PowerShell. The verifier reads the stored results without opening a model or loading Metal.

```powershell
python -B tests/metal/decode/run_suite_session.py check-phase5 results/short results/full --require-valid-timing --capacity-report results/capacity.json
```

`check-phase5` expects the paired 256-token Check 1, eight Check 2 runs and 26 Check 3 runs. It checks the revision, library and checkpoint metadata across the three checks and compares the suite and settings hashes across the speed checks. Matching hardware, OS and Python fields establish the same recorded configuration. They cannot identify a particular physical machine. The two shared samples must use identical inputs and generate the same first 512 tokens, or the same shorter answer through EOS. A run with zero verified drafts provides no evidence of a successful draft verification.

Omit `--capacity-report` to check the suite alone. Omit `--require-valid-timing` to investigate correctness when timing is flagged. The latter keeps the timing warnings visible. The [Phase 4 archive](phase4-suite.md) used drafts off throughout and remains readable with `check`.

### Compare a CUDA run

Collect CUDA outputs separately for the short and full lengths. Import each into the corresponding archive with `parity DIR --cuda CUDA_OUT`. An import validates the incoming samples before copying them and keeps previously imported samples that are absent from the new directory. Use fresh archives when changing CUDA builds. The comparison stops at the first differing input or generated token, including on later turns. It compares token IDs only.

Missing CUDA results stay pending. Add `--require-cuda` to `check DIR` or `check-phase5 SHORT FULL` to require a match for every sample. The default lets the Metal checks proceed while a CUDA capture is unavailable.

## Resume an interruption

Repeat the same `run` or `check3` command with `--resume`. A writer lock protects the output directory. The engine compiles its kernels from the checkout at every start, so the runner checks the tracked files before and after each sample and runs a sample again if they changed. The runner checkpoints before launch and after validation, checks the completed runs again, moves the interrupted attempt's files into a `failed-*` directory and starts that sample in a fresh process. A failure during summary collection needs no new decodes.

Resume requires a clean checkout at the same revision, matching recorded host properties, settings, inputs, suite and library. The checkpoint identity covers the path, config hash and file metadata for the checkpoint and converted stores. It avoids reading all weight bytes into the file cache and ignores hidden files such as `.DS_Store`. Use a fresh directory after changing any of these, after a completed parity failure or to repeat a flagged measurement. Version 1 and 2 sessions remain readable.

## Host coverage

The [integration test](../../tests/metal/decode/test_suite_check3.py) ran on WSL with Python 3.12, NumPy, synthetic inputs, a stand-in engine and a synthetic clock. It exercises the unmodified upstream CLI, including both summaries, a capped multi-turn trajectory, first-token EOS, failure recovery and corrupt artifacts. It supplies no Metal performance data. The [guard test](../../tests/metal/decode/test_suite_guards.py) covers sources edited between runs, hidden overrides, a stale Check 1, the default busy pattern and missing timing evidence. All three host tests run from the repository root.

```sh
python3 -B tests/metal/decode/test_suite_session.py --tmp "$(mktemp -d)/suite"
python3 -B tests/metal/decode/test_suite_check3.py
python3 -B tests/metal/decode/test_suite_guards.py
```
