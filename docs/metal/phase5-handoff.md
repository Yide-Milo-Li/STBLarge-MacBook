# Qwen4 Metal acceptance and upstream handoff

The [Mac installation guide](metal-install.md) covers the BF16 Qwen4-35B-A3B checkpoint, the two converted stores and the separate Metal library. The evidence below covers the branch through `8e9dbb4`. Each result belongs to the revision that ran it.

## What the M5 Pro runs establish

| Revision | Evidence | Limits |
| --- | --- | --- |
| `84d7c7b` | [Checks 1 and 2](phase4-suite.md) reproduced 256 generated tokens and their logits. The two short samples averaged 22.47 tokens/s with drafts off. | This predates grouped F11 as the default. |
| `8c98f6e` | [Grouped F11](forward-f11-columns.md) reduced the average 4,096-token prefill from 105.1 to 100.2 seconds. Token, logits and session matched. | One document. The full 16,652 positions were not timed on that path. |
| `cac6b3e` | [Draft comparison](phase5-draft-width.md) reproduced the tokens and logits in all modes and checked that grouped F11 loads by default on the measured configuration. | Up to seven drafts helped on six short prompts in aggregate. The only long prompt produced 24 tokens. The run cannot establish a general length threshold. |

The [capacity and reader comparison](phase4-device-comparison.md) retained 5,120 slots and eight readers. A separate run must establish whether the full 32,768-position context fits with MTP enabled.

## What the host tests cover

The [WSL checks](phase5-host.md#host-verification) exercised all 264 rollback and continuation cases, HTTP streaming and session restore over loopback, cache recovery and the benchmark runner. With a four-layer synthetic checkpoint and CPU dispatcher, a 17-position prefill with MTP made 107 expert lookups in layer order and 174 in chunks. Both produced the same token, logits, saved state and continuation. Grouped F11 and layer-wise prefill also matched the serial control together. The lookup counts include cache hits and do not measure Apple GPU speed.

Windows Python checked synthetic short and full archives generated in WSL, including a simulated capacity report. The comparison rejected a different library hash and identified an older report with no build hashes. The [archive instructions](phase5-suite.md#verify-a-pair-of-archives-on-windows-or-linux) apply to the real M5 Pro results when available.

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
