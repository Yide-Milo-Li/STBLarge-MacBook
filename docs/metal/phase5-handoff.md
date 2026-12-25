# Qwen4 Metal acceptance and upstream handoff

The [Mac installation guide](metal-install.md) covers the BF16 Qwen4-35B-A3B checkpoint, the two converted stores and the separate Metal library. Each result below belongs to the revision that ran it.

## What the M5 Pro runs establish

| Revision | Evidence | Limits |
| --- | --- | --- |
| `84d7c7b` | [Checks 1 and 2](phase4-suite.md) reproduced 256 generated tokens and their logits. The two short samples averaged 22.47 tokens/s with drafts off. | This predates grouped F11 as the default. |
| `8c98f6e` | [Grouped F11](forward-f11-columns.md) reduced the average 4,096-token prefill from 105.1 to 100.2 seconds. Token, logits and session matched. | One document. The full 16,652 positions were not timed on that path. |
| `cac6b3e` | [Draft comparison](phase5-draft-width.md) reproduced the tokens and logits in all modes and checked that grouped F11 loads by default on the measured configuration. | Up to seven drafts helped on six short prompts in aggregate. The only long prompt produced 24 tokens. The run cannot establish a general length threshold. |
| `a7c9d00` | Both [native GPU routing checks](gpu-routing.md#evidence-and-acceptance) matched the CPU on 161 cases. Checks 1 and 2 matched the earlier outputs at `8e9dbb4`, including the complete Check 1 logits. | Routing remains a standalone experiment. All eight Check 2 timings were flagged. Check 3 was deferred for the final build. |
| `74139f3` | The [prefill comparison](device-prefill.md#m5-pro-span-measurements) matched the final logits and state in all ten held-out runs. The [CRC comparison](phase5-capacity.md#m5-pro-cache-and-crc-results) matched all six digests and passed fault recovery at 4,096 slots. | Neither experiment qualified a new default. The CRC session reserved 8,192 positions. |
| `e0c7545` | [Block flushes of the draft layer](phase5-draft-length.md#blocks-of-eight) took 2.55 ms for eight positions against 4.79 ms at `f3f0b95`. Logits, 64 generated tokens and the saved state matched, apart from the draft price measured at open. | Two runs per build for the flush, one prefill per prompt and mode. Only the draft layer was tested on this build. |
| `cc35f11` | [The archive](phase5-m5pro-verification.json) covers a native build, rollback, fixed drafts, saved sessions at 2,051 and 2,052 positions, layer-wise prefill, faults at width eight, the HTTP server and `run.py --spec` at the end of the context. All passed. Checks 1 and 2 gave the same tokens and top-two logits as `a7c9d00`. The 32K scan fitted. | Memory activity flagged four of the eight Check 2 timings. With drafts off both samples were 4 to 5% slower than at `8e9dbb4` with equal misses, also in runs without a flag. The code is an unlikely cause: `f0a7f9b`, which adds one host-side line to this engine, reached 21.97 and 23.68 tokens/s on them in runs without a flag, against 21.90 and 23.70 at `8e9dbb4`. Check 3 was not run. |
| `f0a7f9b` | The native late-row regression, draft and random rollback checks passed. All four width-eight recovery digests matched. [Checks 1–3](phase5-suite.md#m5-pro-results-at-f0a7f9b) agreed across modes, including all 13 full-length ID pairs. | Strict timing failed for both sessions. Two 32K scans stopped on swap-ins before the MTP-on probe. |
| `ab5826e` | The [memory retest](phase5-suite.md#m5-pro-retest-at-ab5826e) passed the 32K pair and strict short timing. An independent full session passed the combined strict check. All IDs and stored logits matched `f0a7f9b`. | The first full session had one memory flag. The confirmation used a longer VM preflight. Throughput fell relative to the earlier flagged sessions. |
| `ec842dd` | [5,120 slots at short contexts](phase5-suite.md#5120-slots-again-at-ec842dd) with uncached staging. Checks 1 and 2 matched `f0a7f9b`. Check 2 passed strict timing at its speed. | Check 3 and the 32K scan were not repeated. The 32K policy and code are those of `ab5826e`. |
| `b793a09` | The [draft retry](phase5-draft-length.md#measured-on-the-m5-pro), `STBL_DRAFT_RETRY=1`, was measured on an equal engine. Tokens matched in all 52 answers. No answer had more than 37 rounds without a draft, against up to 138 without the setting. | Off by default. The gain rests on few answers. Text whose drafts mostly fail, sampling and longer answers were not measured. |
| `0f4659a4` | [Checks 1–3](phase5-suite.md#4608-slots-on-the-48-gib-m5-pro) passed with 4,608 slots through 16,384 positions and 4,096 above. All 34 timings were valid. | This build did not repeat the 32K scan. |

The [capacity and reader comparison](phase4-device-comparison.md) kept 5,120 slots and eight readers at a context of 8,192. The [current M5 Pro policy](phase5-capacity.md#verify-the-m5-pro-scan-offline) uses 4,608 slots up to 16,384 positions and 3,840 above on the 48 GiB profile, both with serial CRC. The automatic 3,840-slot policy still needs a full 32K scan on this build. The automatic 32K scan with 4,096 slots passed in both modes at `cc35f11` and `ab5826e` after restarts. Swap-ins stopped the scans at `a7c9d00` and `f0a7f9b`. The server default of 65,536 positions remains untested.

## What the host tests cover

The [WSL checks](phase5-host.md#host-verification) exercised all 264 rollback and continuation cases, HTTP streaming and session restore over loopback, cache recovery and the benchmark runner. With a four-layer synthetic checkpoint and CPU dispatcher, a 17-position prefill with MTP made 107 expert lookups in layer order and 174 in chunks. Both produced the same token, logits, saved state and continuation. Grouped F11 and layer-wise prefill also matched the serial control together. The lookup counts include cache hits and do not measure Apple GPU speed.

Windows Python checked synthetic short and full archives generated in WSL, including a simulated capacity report. The comparison rejected a different library hash and identified an older report with no build hashes. Windows then [rechecked the portable archives](phase5-suite.md#verify-a-pair-of-archives-on-windows-or-linux) from the M5 Pro at `f0a7f9b` and `ab5826e` and reproduced the Mac verdicts for output equality, timing and capacity.

## Evidence to collect on one build

1. Record the clean revision, installed library hash and checkpoint. Run the [CLI smoke test](metal-install.md#first-run), then the [loopback server test](phase5-server-http.md) with the installed library. Include stream cancellation, resumed conversations, seeded sampling, cache warmup and unsupported requests.
2. Compare forward widths one through eight with single steps. Test random rollback, fixed drafts, saved sessions around positions 2,051 and 2,052 and width-eight faults. Save the first failing command and mismatch, including the retained prefix.
3. Keep [layer-wise prefill](device-prefill.md) opt-in during parity and timing comparisons. Measure the same prompt with both modes in both orders. Report [GPU route selection](gpu-routing.md) separately. The decoder still selects routes on the CPU.
4. Run the [paired suite](phase5-suite.md) and the [32K capacity scan](phase5-capacity.md#verify-the-m5-pro-scan-offline). Keep the original files. Report flagged timings separately from token equality. Check 3 takes its lengths from the 13 prepared samples. Use the training prompts for tuning.
5. Run [the offline comparison](phase5-suite.md#verify-a-pair-of-archives-on-windows-or-linux) on the transferred archives. Record the per-mode rate, spread and verified draft count. Review logs for local paths before sharing them.

The [CUDA comparison and M5 Ultra runs](phase4-suite.md#pending) remain separate. The Ultra run should include the 10,240-slot main model with zero demand misses after preload. An M5 Pro trial at a smaller capacity cannot establish full residency.

## Suggested review order

Start with the Metal backend registration, build and checkpoint conversion. Review the numerical contract, expert cache and single-step decoder next. Then review block forwards, rollback and saved state before the MTP rule and Python entry points. Keep optional performance experiments separate so reviewers can reproduce the default configuration.

For an upstream submission follow [Changes for other hardware](../../CONTRIBUTING.md#changes-for-other-hardware). Include the branch's raw sample JSON and ID files when upstream cannot run on the same device. Identify missing comparisons explicitly. The current Metal path serves text one sequence at a time. It lacks image inputs, parallel serving, fast prefill via `STBL_PF_FAST`, leaf verification, head screening and GPU sampling. The Python server samples from the returned logits.
