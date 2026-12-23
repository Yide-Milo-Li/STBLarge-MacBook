# MTP drafts after long prompts on the M5 Pro

**Drafts stayed faster after long prompts, so nothing disables them by length.** With prompts of about 2,600, 4,500 and 8,000 tokens, the default rule generated 12% more tokens a second than the same model without drafts. All 14 long prompts gained, from 2.4% to 31%. The loss after one long prompt in the [first comparison](phase5-draft-width.md) came from an answer of 24 tokens and did not repeat here.

[The archive](phase5-m5pro-draft-length.json) holds all 82 runs.

## What ran

Revision `8e9dbb4` on 2026-12-22, on a 48 GiB Apple M5 Pro with AC power, 5,120 expert slots and greedy decoding through the C API. Each prompt is the start of one or more files of this repository, cut at a line, followed by a task:

| Task | Files |
|---|---|
| `summary`: summarize in English | `docs/server.md`, `images.md`, `docker.md`, `doctor.md`, `README.md` |
| `zh`: explain in Chinese | `docs/server.zh-CN.md`, `images.zh-CN.md` |
| `explain`: explain code | `stbl/serve_conc.py` |
| `edit`: repeat a file with type hints | `stbl/run.py` |
| `translate`: into Chinese | `docs/nemochonk.md`, `README.md` |
| `essay`: an original essay | `docs/metal/phase5-host.md` |

The target lengths were 1,200, 2,600 and 4,500 tokens, and 8,000 for `summary` and `edit`. The actual prompts have 1,068 to 7,993 tokens. `zh` has no 1,200 version because its cut fell too far below the target. Every answer reached the limit of 256 tokens.

Each prompt was fed once with the draft layer loaded and its state was saved. Four runs then started from that state: two with the rule of `serve.py` (up to seven drafts) and two that never asked for a draft. The order was off, rule, rule, off or its reverse, alternating between prompts. Three prompts also ran twice in a model opened without the draft layer.

## Generation

Milliseconds a token without and with drafts, and the gain in tokens a second:

| Task | 1,200 | 2,600 | 4,500 | 8,000 |
|---|---:|---:|---:|---:|
| `edit` | 51.35 → 39.05, +31.5% | 50.94 → 39.76, +28.1% | 52.42 → 40.02, +31.0% | 53.81 → 46.53, +15.7% |
| `translate` | 47.58 → 40.20, +18.4% | 50.05 → 41.79, +19.8% | 48.33 → 40.87, +18.3% | |
| `summary` | 44.46 → 40.47, +9.9% | 46.52 → 39.79, +16.9% | 46.04 → 41.53, +10.9% | 45.26 → 43.68, +3.6% |
| `zh` | | 44.72 → 42.06, +6.3% | 45.55 → 42.39, +7.5% | |
| `essay` | 42.53 → 39.10, +8.8% | 44.44 → 43.35, +2.5% | 44.42 → 43.12, +3.0% | |
| `explain` | 44.46 → 43.08, +3.2% | 46.26 → 45.18, +2.4% | 45.22 → 43.98, +2.8% | |
| **All** | 46.08 → 40.38, +14.1% | 47.16 → 41.99, +12.3% | 47.00 → 41.98, +11.9% | 49.54 → 45.10, +9.8% |

The task matters more than the length. Text that repeats or translates the prompt gains the most. The gain shrinks a little with length, but the 8,000 column has only two tasks.

## The prompt costs more

Every prompt position also passes through the draft layer. At 2,600 tokens, one prefill each:

| Prompt | Without the layer | With it | Extra | Answer that repays it |
|---|---:|---:|---:|---:|
| `edit` | 80.09 s | 82.24 s | 2.15 s | about 175 tokens |
| `summary` | 73.59 s | 75.42 s | 1.84 s | about 280 tokens |
| `essay` | 69.55 s | 70.95 s | 1.40 s | about 1,200 tokens |

At this revision a short answer to a long new prompt therefore takes slightly longer in total, by up to 2 or 3%. Skipping drafts during generation would not recover this, because the layer has already seen the prompt. Having the layer loaded without asking it for drafts cost nothing measurable per token.

### Blocks of eight

The layer now takes up to eight committed positions in one submission instead of one each. This reduced the extra time on all three prompts. Revision `f3f0b95` was compared with its merge of the change, `e0c7545`, again with one prefill each:

| Prompt | Without the layer | One at a time | In blocks | Extra before | Extra now |
|---|---:|---:|---:|---:|---:|
| `edit` | 79.36 s | 82.02 s | 79.98 s | 2.67 s | 0.62 s |
| `summary` | 73.33 s | 74.64 s | 73.61 s | 1.31 s | 0.28 s |
| `essay` | 69.95 s | 70.54 s | 70.29 s | 0.59 s | 0.34 s |

The time to fold and flush the kept positions of one forward, as the mean of two runs' medians:

| Positions | One at a time | In a block |
|---:|---:|---:|
| 1 | 0.46 ms | 0.54 ms |
| 2 | 1.62 ms | 1.41 ms |
| 4 | 2.70 ms | 1.74 ms |
| 8 | 4.79 ms | 2.55 ms |

A single position keeps its old path. The two old runs took 0.39 and 0.54 ms and the two new ones 0.54 ms, so its difference is within the spread. With 256 tokens fed repeatedly, the median of the later passes was 7.03 s without the layer, 7.10 s one at a time and 7.02 s in blocks.

Logits and 64 generated tokens were equal in all three modes. The saved states of 14 sequences were equal byte for byte between old and new, except for the draft price that opening the model measures. They cover prompts of 2 to 2,588 tokens and forwards of 1, 3 and 8 positions. `test-mtp-decoder` passed on the device. There was no thermal warning and no swapout. [The archive](phase5-m5pro-draft-flush.json) holds the runs.

## The rule can stop trying

In one of the two `edit-8000` runs the rule offered no draft for 121 rounds in a row and generated at 51.53 ms a token. The other run took 41.52 ms for the same text. Ten other runs had 12 to 28 such rounds in a row. In the long streak the rule spent almost no time drafting, so it gave up before the first projection and had no new evidence to change its mind. The cause was not isolated.

## Decision

Before the run, drafts were to be disabled past 2,051 positions if the default rule was slower there overall and on most tasks. It was faster on all of them. The defaults stay as they are.

Feeding prompt positions to the draft layer [in blocks](#blocks-of-eight) has since removed most of the extra prompt time. Making the rule try a draft again after a long streak without one has not been tried.

## Checks and limits

- Tokens and logits were equal in every run of a prompt, with drafts, without them and without the layer.
- No thermal or performance warning. Swap stayed at 860.81 MB with no swapouts. The compressor went from 49,012 to 59,969 pages.
- One greedy answer for each prompt, all from this repository's files. Sampling, concurrent requests, longer answers and prompts past 8,000 tokens were not measured.
- The prefill comparison has one sample for each entry.
- The rounds behind each run are not in the archive. It keeps the SHA-256 of that file.
