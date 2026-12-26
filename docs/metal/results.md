# Measurements

One machine: M5 Pro, 48 GiB of memory, macOS 27.3, page size 16384, AC power. `Qwen/Qwen4-35B-A3B` in BF16, greedy.
The slot counts are the defaults of the [README](README.md#memory).

## Output

- Drafts on and off give the same 256 tokens for the prompt of check 1 in [CONTRIBUTING.md](../../CONTRIBUTING.md), and the same
  bits in every logit.
- Two CPU runs of the official implementation, one that takes the prompt in one pass and one that takes it token by token, against
  each other and against this engine, by `scripts/compare.py`:

| Pair | First token that differs | Largest logit distance | Largest KL |
| --- | ---: | ---: | ---: |
| One pass, token by token | 3 | 3.99 | 0.166 |
| One pass, Metal | 3 | 3.66 | 0.283 |
| Token by token, Metal | 4 | 4.18 | 0.125 |

Metal is further from the official runs than they are from each other in two numbers: the logit distance at step 0 (4.18 against
3.99) and the KL at step 2 (0.283 against 0.166). Both official runs use the eager attention and the eager expert loop that Transformers
runs on a CPU. The engine rounds these two operations where Transformers rounds them on a GPU. The reference decoder of this
repository computes both forms on one CPU:

| Pair | Logit distance, step 0 | KL, step 2 |
| --- | ---: | ---: |
| Engine forms, eager forms | 4.28 | 0.478 |
| One pass, engine forms | 3.82 | 0.365 |
| One pass, eager forms | 4.27 | 0.044 |
| Token by token, engine forms | 3.66 | 0.176 |
| Token by token, eager forms | 5.02 | 0.231 |

Changing nothing but the two forms moves both numbers by more than Metal's distance from the official runs. Against the one-pass
run, the eager forms bring the KL at step 2 down from 0.365 to 0.044. They do not bring the logits of step 0 closer to either run.

## Speed

`scripts/bench_suite.py`, its 13 samples, one cold start for each run. Drafts come from the checkpoint's MTP layer.

| Sample | Drafts off, tok/s | Drafts on, tok/s |
| --- | ---: | ---: |
| `c-hashtable` | 20.88 | 27.18 |
| `py-lru` | 20.31 | 24.49 |
| `en-story` | 23.69 | 24.18 |
| `zh-essay` | 23.27 | 23.03 |
| `chat` | 22.54 | 24.62 |
| `bfcl-simple_python_0` | 20.35 | 26.32 |
| `bfcl-multiple_0` | 17.85 | 22.99 |
| `bfcl-parallel_0` | 20.18 | 26.97 |
| `tau-airline-113` * | 18.88 | 21.17 |
| `lbv2-66f39aa7` * | 17.77 | 17.82 |
| `lbv2-66fcf2f2` * | 16.43 | 18.38 |
| `lbw-en-98` | 23.79 | 24.16 |
| `lbw-zh-95` | 22.86 | 22.73 |
| Mean | 20.67 | 23.39 |

- The three samples marked with a star need more than 16,384 positions, so they run with 3,840 slots. They were run in a
  session of their own, twice in each mode, and the table has the first run. The second was within 2.6%.
- The other ten ran once in each mode, with 4,608 slots.
- macOS compressed memory during the drafts runs of `lbw-en-98` and `lbw-zh-95`, 288 and 4,172 pages. No other run in the table was
  flagged for memory pressure or heat.
- Drafts make most samples faster and two of them slower. The tokens are the same in all 13.
- The table was measured before the kernels of the next section and has not been repeated with them.

## Shared weight reads

A forward of two to eight positions multiplies each BF16 matrix by one input a position. The kernels of
[kernels_bf16_tiles.metal](../../stbl/metal/compute/kernels_bf16_tiles.metal) read each weight once for all of them and keep the order
of the additions, so the bits are those of one projection a position. `selects_bf16_tiles` in
[dense.cpp](../../stbl/metal/compute/dense.cpp) gives them the large matrices. Small ones are faster as separate dispatches.

Four processes, in the order off, on, on, off (`STBL_METAL_BF16_TILES`), each with drafts and 4,608 slots, every prompt from an
empty cache:

| Measurement | Off, both runs | On, both runs | Change |
| --- | ---: | ---: | ---: |
| Prefill of 4,080 tokens (s) | 137.6, 137.1 | 109.4, 110.0 | -20% |
| The same prompt, [layer-wise](prefill.md) (s) | 88.3, 87.8 | 62.0, 61.6 | -30% |
| Decode, code edit after that prompt (tok/s) | 22.7, 22.8 | 28.5, 28.6 | +25% |
| Decode, `c-hashtable` (tok/s) | 26.9, 27.1 | 35.4, 35.5 | +31% |
| Decode, `en-story` (tok/s) | 24.3, 24.0 | 25.9, 25.9 | +7% |
| Decode, `chat` (tok/s) | 24.6, 24.4 | 27.2, 27.2 | +11% |

- Tokens and the top logits were equal in all four, and every logit and the saved state in runs of their own.
- Drafts are verified more often once wide forwards are cheaper, 3.9 instead of 3.2 a round for `c-hashtable`. The decode gains
  include that. Without drafts the decode does not change.
- macOS compressed memory in all four, much less in the last two, which gave the same gains. A repeat with 512 tokens in the same order
  had no compression: `c-hashtable` ran 26% faster and `en-story` 10%.
- The GPU time of the BF16 projections of eight positions fell from 94.9 to 21.1 ms with the vocabulary head and from 67.9 to 17.6 ms
  without it. `make -C stbl/metal/engine bench-bf16-tiles` measures that for every shape. The limits in `selects_bf16_tiles` come from it.
  The table is from a session that still ran three more shapes as separate dispatches from width five, up to 0.7 ms a forward.

## Memory

Each run fills its context, one mode after the other. A run passes if macOS swaps nothing and compresses nothing after the first 60
seconds.

| Context | Slots | Drafts | Seconds | Main experts read | Least free memory, GiB |
| ---: | ---: | --- | ---: | ---: | ---: |
| 16,384 | 4,608 | Off | 304.9 | 17,088 | 0.13 |
| 16,384 | 4,608 | On | 313.1 | 17,148 | 0.12 |
| 32,768 | 3,840 | Off | 682.8 | 113,189 | 5.26 |
| 32,768 | 3,840 | On | 686.8 | 113,604 | 4.82 |
| 65,536 | 3,840 | Off | 2,934.2 | 247,550 | 3.99 |
| 65,536 | 3,840 | On | 2,946.9 | 248,636 | 3.56 |

All six passed, once each, and at each context both modes gave the same tokens. The least free memory depends on what else the Mac
is doing: in an earlier session 32,768 positions with 3,840 slots passed with 0.60 GiB. 4,096 slots failed at that context in two
sessions, so the default above 16,384 positions is lower. The server also keeps saved sessions in memory, up to 2 GiB by default,
and these runs do not cover them.
