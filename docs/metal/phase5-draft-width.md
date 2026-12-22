# MTP drafts on the M5 Pro

**Drafts made short prompts faster and the one long prompt slower. The defaults stay as they are.** Over six short prompts, the rule with up to seven drafts generated 11 to 12% more tokens a second than single steps. One draft a round gained 7 to 9%. After a prompt of 2,200 tokens every draft mode lost 8 to 15%, on an answer of only 24 tokens. [Longer answers to 14 long prompts](phase5-draft-length.md) later showed a gain instead. Every mode gave the same tokens and logits.

[The archive](phase5-m5pro-draft-width.json) holds all 122 runs.

## What ran

Revision `cac6b3e` on 2026-12-22, on a 48 GiB Apple M5 Pro with AC power, 5,120 expert slots and greedy decoding through the C API. Six prompts came from the [training prompts](../../scripts/prompts_train.json): `code-py-1`, `math-1`, `extract-1`, `en-essay-1`, `science-1` and `chat-4`. The long prompt is the first 2,200 tokens of the LongBench input of the [width sweep](phase5-host.md). A run stopped at 256 tokens or the end of the answer, which came after 53 tokens for `extract-1` and 24 for the long prompt.

| Mode | A round |
|---|---|
| Single steps | `stbl_step`, opened with `STBL_DSPARK=0` |
| Always one | One draft from `stbl_draft`, with `STBL_MTP_DRAFTS=1` |
| Rule, at most one | `stbl_draft_auto` with the prices of `run.py`, with `STBL_MTP_DRAFTS=1` |
| Rule, at most seven | The same with `STBL_MTP_DRAFTS=7`, the default |

Each run opened the model with an empty expert cache, answered once (cold), was reset and answered again (warm). The modes ran in one order and then in reverse, except always one on the long prompt, which ran once. Times cover drafting, verification and rollback. They exclude the prompt.

## Generation

Milliseconds a token:

| Prompt | Cache | Single steps | Always one | Rule, at most one | Rule, at most seven |
|---|---|---:|---:|---:|---:|
| `code-py-1` | cold | 48.58 | 42.87 | 42.68 | 39.33 |
| | warm | 47.32 | 41.67 | 41.48 | 37.76 |
| `math-1` | cold | 45.63 | 38.80 | 38.64 | 36.86 |
| | warm | 44.98 | 38.49 | 38.14 | 36.10 |
| `extract-1` | cold | 47.73 | 40.52 | 40.56 | 35.16 |
| | warm | 43.51 | 36.55 | 36.53 | 31.73 |
| `en-essay-1` | cold | 44.81 | 43.80 | 42.41 | 42.28 |
| | warm | 42.27 | 41.28 | 39.89 | 40.12 |
| `science-1` | cold | 44.84 | 43.20 | 43.51 | 44.09 |
| | warm | 41.64 | 40.28 | 40.72 | 41.12 |
| `chat-4` | cold | 45.79 | 45.40 | 44.66 | 45.41 |
| | warm | 43.37 | 43.30 | 41.93 | 42.78 |
| **Six short prompts** | cold | 46.00 | 42.72 | 42.31 | **41.34** |
| | warm | 43.90 | 40.83 | 40.28 | **39.26** |
| **Long prompt** | cold | **49.34** | 55.03 | 53.86 | 58.03 |
| | warm | **49.67** | 54.12 | 54.31 | 57.00 |

- **Several drafts win where the text is predictable.** On code, math and extraction the rule at seven was the fastest. On `science-1` and `chat-4` the rule at one was faster by 0.4 to 0.9 ms.
- **The first draft was right 74% of the time** when always offered on the short prompts, from 60% on `en-essay-1` to 96% on `extract-1`. A warm round spent 5.8 ms on the draft and 65.3 ms on the block of two, against 43.9 ms for a single step. That breaks even at about 62%.
- **The long prompt needs more and got less.** The draft took 10.5 ms and the block 76.1 ms, against 49.7 ms for a step, so it breaks even at about 74%. 9 of 15 first drafts were right.
- **The other norm layout changed little.** `STBL_QW_MTP_HNORM=1` accepted 75.1% of first drafts instead of 74.3%. It ran once.

## The prompt

With the draft layer open, every prompt position also passes through it. On the short prompts this cost at most 0.12 s. On the long prompt the mean rose by 0.8 to 1.5 s, or 1 to 3%.

## Decision

Before the run, one draft was to become the default if it beat single steps on every kind of prompt, cold and warm, without slowing the long one, and if it also beat the limit of seven. It failed on both the long prompt and the limit of seven. Nothing changed:

- The library and `run.py` load no draft layer unless asked.
- `serve.py` and `bench_suite.py` set `STBL_DSPARK=1` by default and use the rule with up to seven drafts. These results support that for short prompts. For long ones they suggested a loss, which the [later measurement](phase5-draft-length.md) did not confirm.

## Checks and limits

- `test-forward-f11-columns` passed in the same session. It confirmed that the [grouped expert kernels](forward-f11-columns.md) load by default on this device. The C API check with drafts passed over 75 positions.
- No thermal or performance warning. Swap stayed at 868.81 MB with no swapouts. The compressor went from 52,914 to 55,674 pages.
- The long prompt gave 24 tokens a run, all from one document. That is too few to put a number on the loss or to show how the rule adapts.
- Six prompts with one greedy answer each. Sampling and concurrent requests were not measured. Acceptance varies widely with the text.
- The rounds behind each run are not in the archive. It keeps the SHA-256 of that file.
