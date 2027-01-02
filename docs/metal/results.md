# Measurements

One machine: M5 Pro, 48 GiB of memory, macOS 27.3, page size 16384, AC power. `Qwen/Qwen4-35B-A3B` in BF16, greedy.
Unless a section names another number, the slot counts are the defaults of the [README](README.md#memory).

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

`scripts/bench_suite.py` at `ea0ea50f` with the defaults, its 13 samples, one cold start for each run, once in each mode. Drafts come from
the checkpoint's MTP layer. The numbers are decode speeds.

| Sample | Drafts off, tok/s | Drafts on, tok/s | Change |
| --- | ---: | ---: | ---: |
| `c-hashtable` | 22.59 | 53.53 | +137% |
| `py-lru` | 22.42 | 47.27 | +111% |
| `en-story` | 24.39 | 29.81 | +22% |
| `zh-essay` | 23.95 | 28.21 | +18% |
| `chat` | 23.85 | 34.05 | +43% |
| `bfcl-simple_python_0` | 22.16 | 50.53 | +128% |
| `bfcl-multiple_0` | 21.18 | 41.60 | +96% |
| `bfcl-parallel_0` | 22.26 | 55.86 | +151% |
| `tau-airline-113` * | 21.44 | 39.03 | +82% |
| `lbv2-66f39aa7` * | 21.37 | 35.37 | +66% |
| `lbv2-66fcf2f2` * | 20.45 | 37.04 | +81% |
| `lbw-en-98` | 23.47 | 31.78 | +35% |
| `lbw-zh-95` | 22.92 | 29.49 | +29% |
| Mean | 22.50 | 39.51 | +76% |

- The three samples marked with a star need more than 16,384 positions, so they run with 3,840 slots, with drafts 3,671. The other ten
  run with 4,096, with drafts 3,927.
- Every sample gives the same tokens and the same top logits with and without drafts.
- At `2becebb8`, before F11 and everything below except the shared weight reads, the means were 19.63 and 26.14. The output was the same.
- The two long inputs of 16,652 and 22,900 tokens were read in 70.5 and 97.4 seconds with drafts, at `2becebb8` in 437.3 and 575.6.
- During the runs macOS compressed no memory, wrote no pages out and swapped nothing.

## Shared weight reads

A forward of two to eight positions multiplies each BF16 matrix by one input a position. The kernels of
[kernels_bf16_tiles.metal](../../stbl/metal/compute/kernels_bf16_tiles.metal) read each weight once for all of them and keep the order
of the additions, so the bits are those of one projection a position. `selects_bf16_tiles` in
[dense.cpp](../../stbl/metal/compute/dense.cpp) gives them the large matrices. Small ones are faster as separate dispatches.

Four processes, in the order off, on, on, off (`STBL_METAL_BF16_TILES`), each with drafts and 4,608 slots, the default at that
time, every prompt from an empty cache:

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

## F11 columns, output head and exceptions

Three changes that leave every bit of the output as it was. All numbers are from the 48 GiB M5 Pro.

### F11 for five to eight positions

Positions that route to the same expert share one dispatch of
[kernels_f11_columns.metal](../../stbl/metal/compute/kernels_f11_columns.metal). For more than four positions it now decodes the weights
in tiles, eight rows for each thread group. Median GPU time of one projection of an expert, in two sessions of a kernel benchmark:

| Projection | Positions | Before, µs | Now, µs |
| --- | ---: | ---: | ---: |
| Gate or up | 6 | 41.1 | 23.5 |
| Gate or up | 8 | 50.9 | 22.3 |
| Down | 6 | 21.6 | 20.5 |
| Down | 8 | 26.5 | 18.2 |

The GPU ran slower in the second session: the unchanged kernel for one position took 23.5 µs there and 13.5 µs in the first. The
table therefore understates the gain.

Layer-wise prefill of 4,096 tokens fell from 45.4 and 45.1 s to 38.6 and 38.5 s for prose, and from 46.7 and 46.3 s to 40.3 and
40.2 s for code. Decode did not change by more than the spread between runs.

### Output head in F11

`lm_head` is packed when the model opens. That saves about 0.3 GB, which is 67 to 69 expert slots. It uses the kernels of the routed
experts, which are faster than the BF16 ones up to four positions:

| Positions | 1 | 2 | 3 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16, ms | 3.37 | 4.17 | 4.18 | 4.20 | 3.44 | 3.50 |
| F11, ms | 2.63 | 2.86 | 3.27 | 3.81 | 3.96 | 4.57 |

The other resident matrices stay in BF16. In F11 they would take 45% to 48% more GPU time at six and eight positions, and 84% more
at one.

### Exceptions with the slots

One list of the [exceptions](expert-cache.md#exceptions) of all experts takes 935 MB. Keeping them with the slots buys 131 to 133
more slots at 2,900. Each load then has a second, small read. Done after the slot's read, it cost more than the extra slots saved, so
the reader now does both at once and checks all parts at once.

### Together

The [segmented LRU](#segmented-lru-with-drafts) texts and settings: 4,096 tokens, then 1,024 generated with adaptive drafts, resident
KV, a peak footprint of 17.85 to 17.87 GiB in every run. Each run is a fresh process. The test build also split large reads, which made no
stable difference and is not in the engine.

| Text | `06dd9fb2`, 2,900 slots, tok/s | Test build, 3,100 slots, tok/s | Change | Main expert misses | Expert wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 20.75, 20.61 | 22.09, 21.83 | +6.2% | 40,109 → 35,680 | 17.07 → 15.32 |
| Code | 19.57, 19.38 | 21.64, 21.32 | +10.3% | 55,859 → 47,057 | 21.67 → 18.79 |

The engine as committed (`87373e77`), two runs of each configuration and text in the orders of the table and back:

| Configuration | Slots | Prose, tok/s | Code, tok/s | Main expert misses, prose and code | Read, GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `06dd9fb2` | 2,900 | 20.83, 20.74 | 19.61, 19.59 | 39,770 and 55,697 | 180.0 and 250.7 |
| F11 columns and parallel loads | 2,900 | 21.08, 21.07 | 19.89, 19.61 | 39,993 and 55,550 | 181.0 and 250.1 |
| Also the F11 output head | 2,969 | 21.49, 21.42 | 20.51, 20.31 | 38,407 and 53,513 | 173.8 and 240.9 |
| Also exceptions with the slots, the defaults | 3,100 | 22.15, 22.06 | 21.76, 21.39 | 35,686 and 46,544 | 165.3 and 214.2 |

Together that is 6.3% for prose and 10.1% for code. The prompt took 38.4 to 38.5 s instead of 45.4 s for prose, and 40.0 to 40.2 s
instead of 46.4 s for code.

A context of 65,536 positions, filled from position zero as in [Resident or windowed KV at 64K](#resident-or-windowed-kv-at-64k), took
786.2 s for the prompt and decoded at 21.81 tok/s with 2,943 slots, which take the memory of 2,739 before. The earlier run with resident
KV took 915.8 s and decoded at 20.36 tok/s. That is one run each, in different sessions: a run of `06dd9fb2` beside the new one stopped when
the Mac reported a raised thermal state.

All runs of a text gave the same tokens, and none had compression, pageouts or swap activity. The default slot counts of the
[README](README.md#memory) have not been measured with these changes.

## Guesses in decode

[Guesses in decode](expert-cache.md#guesses-in-decode) read likely experts of the next layer while the GPU works. Before them the
decoder waited for expert reads during 30% to 40% of the decode time on the 48 GiB M5 Pro.

Recorded routes and router logits of three texts, 2,048 generated tokens each, show how well the next layer's router ranks its
experts on an earlier input. The replay runs the segmented LRU with 2,900 slots and four positions a round, reads at most what the drive
manages in the GPU time of a layer, and counts the wait for the rest and for wasted reads:

| Input of the next router | Wait saved, 1.4 ms a layer | Wait saved, 2.8 ms a layer |
| --- | ---: | ---: |
| This layer's MoE input | 4% to 12% | 8% to 15% |
| The streams after this layer's attention | 12% to 24% | 20% to 31% |

A layer takes about 1.4 ms of GPU time at 4K and 2.8 ms at 64K. The input after this layer's experts would rank better still, but
leaves less time for the reads. The experts that the last occurrence of the same token used added about 2% and are not used.

### Speed

Each run is a fresh process with resident KV. 4K runs read 4,096 tokens and generate 1,024 as in
[Segmented LRU with drafts](#segmented-lru-with-drafts), or 512 without drafts. 64K runs restore a saved session of 65,280 tokens, refill
the cache from its keys and generate 256. "Awake" is the [next section](#a-gpu-that-stays-awake). All tok/s:

| Input | Slots | Off | Guesses | Guesses and awake | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose, 4K | 3,840 | 25.17, 25.18 | 27.28, 27.74 | 28.42, 28.43 | +12.9% |
| Code, 4K | 3,840 | 25.11, 25.42 | 28.35, 28.34 | 29.79, 29.62 | +17.6% |
| Prose, 4K, no drafts | 3,100 | 18.91, 18.89 | 20.46, 20.56 | 20.74, 20.73 | +9.7% |
| Prose, 4K | 3,100 | 22.12, 22.20 | 25.11 | 26.30, 26.27 | +18.6% |
| Code, 4K | 3,100 | 21.13, 20.67 | 24.14, 24.37 | 25.67, 24.61 | +20.3% |
| 64K | 2,943 | 21.51 | 24.62, 24.10 | 26.21 | +21.8% |

In the last three rows "off" is the commit before the guesses (`87373e77`) and the last column is the finished code with its default
settings, side by side. The column between them is from other sessions. The 64K values are means of four runs, 21.49 to 21.56 and 25.99 to
26.42.

With 3,840 slots and guesses the misses of the main layers fell from 23,971 to 14,033 for prose and from 30,415 to 18,223 for code.
The experts read grew from 111 to 165 GB and from 140 to 219 GB. Up to eight guesses instead of six read more without being faster.

The first version read guesses beside the reads that a layer waits for. It avoided 37% of the misses for code but only 14% of the wait,
and gained 5%. Since guesses start only on an idle drive, they gain 13% to 15% with 3,100 slots. Reading a guess in pieces of 1 MiB, to
stop once it proved wrong, gained 1.4% to 3% at 4K and nothing at 64K, and is not in the engine.

### Gated guesses

`STBL_METAL_GUESS_GATE=1` starts a guess [only if it ends in time](expert-cache.md#guesses-in-decode) and learns what the guessed logits lack.
`STBL_METAL_DECODE_FADE=1` evicts by a [fading count of uses](prefill.md#fading-counts-in-decode). Both are on by default on the 48 GiB
M5 Pro, like the [overlapping work](#overlapping-work-in-prefill) of prefill and its tiles of sixteen positions. Rows show all of these
off → on at `ea0ea50f`, as means of two runs each in mirrored order, with a minute of pause before each run. Without the pause the Mac gets up
to 10% slower after some minutes of load. The prompts have 4,096 tokens, the chat 400, and the 64K row starts from a saved session of 65,280.
Each run generates 512 tokens with drafts, at 64K 256. The output of a text was the same in all runs.

| Text | Slots | Prefill, s | First 128, tok/s | Next 128, tok/s | All tokens, tok/s | Wait for experts, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 3,927 | 37.8 → 17.8 (-53%) | 38.3 → 42.1 | 35.9 → 38.3 | 38.2 → 40.7 (+7%) | 4.21 → 3.13 |
| Prose | 3,927 | 36.6 → 17.4 (-52%) | 29.5 → 30.7 | 30.3 → 31.2 | 29.6 → 30.7 (+4%) | 2.62 → 1.71 |
| Code | 2,935 | 38.3 → 17.8 (-54%) | 30.1 → 36.7 | 30.4 → 33.9 | 31.4 → 36.0 (+15%) | 6.87 → 5.09 |
| Chat | 3,927 | 5.2 → 3.2 (-39%) | 30.5 → 32.0 | 27.0 → 27.9 | 32.1 → 33.6 (+5%) | 3.18 → 2.27 |
| 64K | 2,778 | | 41.3 → 44.1 | 43.9 → 56.8 | 42.5 → 49.5 (+16%) | 2.83 → 2.01 |

In earlier versions of this code, on code with 2,935 slots, the fading counts alone gave 32.9 tokens per second and the gated guesses alone
34.5, against 31.9 with neither and 36.0 with both. With three to six guesses under way at once the speed differed by about 1% at most, so the
limit stays at four. Reading ahead between two forwards what the drafted tokens had routed before did not help: 41.2 and 30.9 tokens per
second for code and prose in place of 41.3 and 30.9. It is not in the engine.

### A GPU that stays awake

A batch usually starts about 80 µs after its commit. Once the GPU of the M5 Pro had no work for more than about 1.5 ms, it takes 490 to
730 µs. A layer that waits for expert reads often gets there. With `STBL_METAL_KEEP_WARM` a thread submits a filler of about 2 µs each
time the GPU had no work for 100 µs, but only during such a wait. In a benchmark with batches of 1 ms, 300 for each line:

| CPU wait between batches | Commit to start, µs | With fillers, µs | GPU time of the batch, µs | With fillers, µs |
| ---: | ---: | ---: | ---: | ---: |
| 0.77 ms | 77 | 75 | 1,037 | 1,004 |
| 1.5 ms | 491 | 64 | 1,102 | 1,004 |
| 3.0 ms | 726 | 75 | 1,181 | 1,003 |

At 64K the mean time from commit to start fell from 263 to 147 µs with guesses. The fillers took 0.2% to 0.4% of the GPU time and their
thread 1% to 3% of one core. Alone, without guesses, they gained 6.0% for prose and 7.2% for code with 3,100 slots.

All runs of a text gave the same tokens, and none had compression, pageouts or swap activity.

## Attention, drafts and ready experts

Three changes to decode, each with a switch: [QSA over the selected groups](#qsa-over-the-selected-groups),
[drafts in 4 bits](#drafts-in-4-bits) and [ready experts first](#ready-experts-first). Before them the decode time of the 48 GiB M5 Pro, with the
GPU time split by stage, was:

| Share of decode | 64K | Code, 4K |
| --- | ---: | ---: |
| QSA, main and draft layers | 30% | 10% |
| Waits for expert reads | 27% | 36% |
| Routed experts | 13% | 14% |
| Output head | 4% | 10% |
| Other GPU work | 11% | 16% |
| Between batches, outside the GPU time | 5% | 5% |
| Work of the CPU | 10% | 9% |

Each run is a fresh process with the inputs of [Guesses in decode](#speed-1), resident KV and equal memory: 2,943 slots at 64K and 3,100 at 4K,
165 fewer with 4-bit drafts. All tok/s, means with the number of runs:

| Input | Before | All three | Change |
| --- | ---: | ---: | ---: |
| 64K | 26.3 (5) | 42.9 (5), 41.4 to 43.9 | +63% |
| Code, 4K | 25.5 (2) | 31.4 (2) | +23% |
| Prose, 4K | 26.3 (2) | 31.2 (2) | +19% |

| Alone | 64K | Prose, 4K | Code, 4K |
| --- | ---: | ---: | ---: |
| QSA over the selected groups | 36.4 (+38%) | 27.0 (+2%) | 26.4 (+2%) |
| Ready experts first | 28.0 (+6%) | 28.2 (+7%) | 26.7 (+3%) |
| Drafts in 4 bits | 26.6 (+1%) | 27.9 (+6%) | 27.9 (+7%) |

The second table has two runs at 64K, one for prose and two for code. Two runs of code with the same settings differ by up to 8%, since the
draft rule follows measured times. One of the two was in a group that other processes disturbed.

All runs of a text gave the same tokens, and the runs at 64K and of the first table had no compression, pageouts or swap activity. Waits for
expert reads are the largest part again: 46% at 64K, 48% for code and 33% for prose.

The finished commits with their defaults against the commit before them, in a later session with the same inputs:

| Input | Slots, before and now | Before | Now | Change |
| --- | ---: | ---: | ---: | ---: |
| 64K | 2,943 and 2,778 | 26.2 (3) | 42.0 (3) | +60% |
| Code, 4K | 3,100 and 2,935 | 25.9 (2) | 31.2 (2) | +20% |
| Prose, 4K | 3,100 and 2,935 | 25.8 (2) | 31.1 (2) | +21% |
| Code, 4K, default slots | 4,096 and 3,927 | 30.7 (2) | 41.4 (2) | +35% |
| Prose, 4K, 512 tokens without drafts | 3,100 and 3,100 | 20.6 (2) | 20.9 (3) | +1% |

With the default slots the process has a footprint of 22.1 GiB before and now. A run that began with 22.7 GiB of free memory compressed
some of it and is not in the table, those that began with 25 GiB or more did not. The five runs without drafts come from two groups that
ended early when the Mac lost external power. The run that was cut short is left out.

### QSA over the selected groups

A query attends to at most 512 groups of four positions. At 64K they can lie in 512 blocks of 128 positions, and the earlier kernels work on
whole blocks. The draft layer used the serial kernel, which took 5.1 ms for a draft at 64K where the main layers took 0.8 ms for one
position. The new kernels take a list of the selected groups, serve all positions of a forward at once and select on the GPU at any length,
which saves a submission for each QSA layer above 32,768 positions. `make -C stbl/metal/engine bench-compact-qsa` compares them, GPU time
in ms:

| Selected groups | Positions of a forward | 4K, before | 4K, now | 64K, before | 64K, now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scattered | 1 | 0.19 | 0.26 | 1.59 | 0.39 |
| Scattered | 4 | 0.65 | 0.39 | 6.16 | 0.52 |
| Scattered | 8 | 1.27 | 0.63 | 12.34 | 0.77 |
| The most recent | 1 | 0.19 | 0.26 | 0.17 | 0.33 |
| The most recent | 4 | 0.61 | 0.39 | 0.66 | 0.45 |
| The most recent | 8 | 1.17 | 0.64 | 1.31 | 0.71 |
| Draft after the first | 1 | 1.07 | 0.25 | 8.15 | 0.28 |

Real selections lie between the two: eight positions took 4.2 ms at 64K before. A single position is slower where the selection is dense, as
in short contexts without drafts. The output of every case has the same bits. The workspace shrank from 51.9 to 2.0 MB.

### Drafts in 4 bits

A draft took 6.3 ms for code and 4.7 ms for prose at 4K. With [4-bit weights](README.md#drafts-in-4-bits) it takes 3.3 and 2.8 ms, and 2.3 and
1.8 ms with the new QSA as well. As many of the offered drafts were right as before: 88% instead of 89% for code and 83% instead of 82% for
prose. Making the copies takes 0.85 s at open.

### Ready experts first

83% to 86% of the experts of a layer are ready when its wait begins. They need 14 µs of GPU time for each position that uses one, 1.0 s in a
64K run and 3.8 s for code, and [now run during the wait](expert-cache.md#ready-experts-first). The gain is smaller than that time. The batches
after the wait are shorter, so the [guesses](#guesses-in-decode) have less time to read and each miss costs 5% to 12% more.

### Not in the engine

- **Drafts copied from the context**: where the newest tokens occurred before, the tokens that followed there were drafts without the MTP
  layer. With the three changes above this gave 42.4 tok/s at 64K, 31.4 for code and 30.6 for prose, no better than without.
- **The neural accelerators of the GPU**: Metal's `matmul2d` took 179 µs for eight columns of an 8,192 x 2,048 BF16 matrix. The
  [tile kernel](#shared-weight-reads) takes 125 µs, which is 268 GB/s of weights, near the 307 GB/s of the memory.

## Layer-wise prefill by default

[Layer-wise prefill](prefill.md) with the pipeline and retention replaced prefill in chunks of eight positions as the default on the
48 GiB M5 Pro. By now [overlapping work and wider tiles](#overlapping-work-in-prefill) have more than halved the times at 4,096 tokens again. Each run is a fresh process with resident KV that reads a prompt and generates 512 tokens, with drafts unless the row
says otherwise. At equal memory the chunks have 15 more expert slots, which is the 64 MiB of a span. Rows show chunks → layer-wise as
the means of two runs each, in mirrored order. The row of code with 4,096 tokens has the medians of six runs each, and the one with
32,000 tokens has one run each.

| Input, tokens | Prefill, s | Change | First 128, tok/s | Next 128, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Code, 512 | 10.4 → 5.7 | -45% | 30.3 → 30.0 | 32.3 → 32.4 |
| Prose, 4,096 | 85.4 → 36.5 | -57% | 27.9 → 27.9 | 27.3 → 28.4 |
| Code, 4,096 | 83.8 → 38.4 | -54% | 30.1 → 29.9 | 30.9 → 30.6 |
| Prose, 4,096, no drafts | 78.1 → 36.3 | -54% | 21.2 → 21.0 | 21.5 → 21.4 |
| Code, 4,096, no drafts | 78.5 → 37.8 | -52% | 17.6 → 17.6 | 18.2 → 18.2 |
| Prose, 8,192 | 168.1 → 72.2 | -57% | 26.0 → 25.7 | 36.5 → 39.5 * |
| Code, 8,192 | 171.6 → 74.9 | -56% | 36.3 → 36.4 | 47.6 → 47.0 |
| Prose, 32,000 | 702.6 → 282.9 | -60% | 24.9 → 24.8 | 23.6 → 28.1 |
| Prose, 3,072, then 1,024 appended | 85.3 → 38.3 | -55% | 28.0 → 26.0 | 28.4 → 28.7 |
| Code, 4,032, then 64 appended | 84.6 → 39.7 | -53% | 28.5 → 31.0 * | 27.4 → 30.7 * |
| Code, 4,096, default slots | 63.8 → 37.9 | -41% | 36.6 → 39.7 | 35.3 → 35.0 |

All runs of a prompt gave the same tokens, and none had compression, pageouts or swap activity. With the default 3,927 slots on both sides
the footprint of the process rose from 22.00 to 22.07 GiB.

- **Appended text costs a little decode speed.** Retention only works for a prompt that starts at position zero. After the 1,024 appended
  tokens the first 128 tokens took 0.35 s longer in both pairs. The appended tokens themselves took 10.7 s instead of 19.6 s.
- **Some runs were slow for a while.** In nine of the 54 runs one or more windows were at least 9% slower than in the fastest run with the same
  settings, five times with chunks and four times layer-wise. They read about as many experts and waited longer for them. The rows with a star
  have such a run with chunks. In the groups of code with 4,096 tokens it hit the first 128 tokens of two layer-wise runs (19.3 and
  20.8 tok/s) and of one with chunks (24.8), so the means there are 29.3 and 26.6 tok/s.
- **The slow runs may come from the reads before them.** In chunks a prompt of 4,096 tokens of code reads 650 GB of experts, layer-wise 143 GB.
  Four layer-wise runs in a row, without chunks between them, had no slow window: 29.9 to 30.0 tok/s in the first 128 tokens and 30.6 to 30.7 in
  the next. That is one group, so it does not prove the cause.

The groups of the first session ran the code of `e07b8d89` with the switches set. The one with 32,000 tokens and the later ones with 4,096
tokens of code ran `5c10da8e`, where the pipeline and retention are on without a switch. A group of code with 32,000 tokens did not finish.
Not compared here are more than 32,000 tokens, and more than 4,096 without drafts.

### Overlapping work in prefill

While a prompt of 4,096 tokens of code took 38.4 s, the GPU worked for 19.9 s and waited for 18.5 s. Three switches, on by default on the 48 GiB
M5 Pro, [give it the next work in advance](prefill.md#work-ahead). With them it works for 20.1 s and waits for 1.2 s. Rows show the switches
off → on, in mirrored order, as means of two runs each or medians of three. The slots are those of the runs above, where the row does not say otherwise.

| Input, tokens | Prefill, s | Change | First 128, tok/s | Next 128, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Code, 512 | 5.6 → 2.9 | -49% | 30.0 → 30.3 | 30.5 → 30.5 |
| Code, 4,096 | 38.1 → 21.3 | -44% | 30.0 → 30.1 | 29.2 → 29.3 * |
| Prose, 4,096 | 36.4 → 21.0 | -42% | 27.9 → 27.9 | 27.6 → 27.6 |
| Prose, 4,096, no drafts | 36.0 → 20.6 | -43% | 21.1 → 21.1 | 21.5 → 21.5 |
| Prose, 3,072, then 1,024 appended | 38.3 → 21.7 | -43% | 26.1 → 26.1 | 27.9 → 27.7 |
| Code, 8,192 | 74.6 → 42.2 | -43% | 36.5 → 36.6 | 46.1 → 46.4 |
| Code, 4,096, default slots | 37.8 → 21.1 | -44% | 39.9 → 36.7 | 33.7 → 33.5 |
| Prose, 4,096, default slots | 36.6 → 21.0 | -43% | 29.7 → 29.4 | 29.4 → 29.2 |

All runs of a prompt gave the same tokens, logits and saved state. The star marks a row in which one of the three runs had a slow window (24.3 tok/s).

- **Each switch helps, and together they help most.** One run each of the 4,096 tokens of code took 37.7 s without them, 29.3 s with
  dense tiles ahead, 25.7 s with experts ahead added, 26.3 s with reads ahead added instead, and 22.0 s with all three.
- **The 8% at the default slots come from the depth of the drafts.** That rule has two stable states for this text, 73 to 75 rounds for the
  256 tokens at 40 tok/s, or 82 to 84 rounds at 36.7. Small differences in time decide between them. Other runs without the switches
  landed in the slower state too. The output is the same in both.

[Tiles of sixteen positions](prefill.md#wide-tiles) came later and are also on by default there. Two runs each at `ea0ea50f`, tiles of
eight → sixteen, with everything else at its default and a minute of pause before each run:

| Input, tokens | Slots | Prefill, s | Change | First 128, tok/s | Next 128, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code, 4,096 | 3,927 | 21.6 → 17.8 | -17% | 42.3 → 42.1 | 38.0 → 38.3 |
| Prose, 4,096 | 3,927 | 21.1 → 17.4 | -17% | 30.7 → 30.7 | 31.2 → 31.2 |
| Code, 4,096 | 2,935 | 21.3 → 17.8 | -17% | 36.6 → 36.7 | 33.9 → 33.9 |

In the second and the third row the guard flagged one of the two runs with eight positions for memory pressure. Their prefill took as
long as in the other run, within 0.1 s.

Code with 8,192 tokens and the default slots was not compared. The guard excluded those runs three times, for the CPU load of other programs and for swapins.

### Short prompts

Through the HTTP server with the default slots and drafts, with the engine of `7625a27c`. Each row has two runs a setting, in the order layer-wise,
chunks, chunks, layer-wise, with the same replies. New tokens are those that are not in the saved conversation yet. The expert cache was empty for
the first message after a start. The others found the experts of the messages before them.

| Message | New tokens | Chunks, s | Layer-wise, s | Change |
| --- | ---: | ---: | ---: | ---: |
| First after a start | 29 | 1.41 | 1.67 | +19% |
| | 57 | 2.07 | 2.38 | +15% |
| | 69 | 2.52 | 2.52 | 0% |
| | 82 | 2.82 | 2.74 | -3% |
| Continues a conversation | 34 | 0.71 | 0.87 | +23% |
| | 52 | 0.94 | 1.12 | +19% |
| | 63 | 1.13 | 1.29 | +15% |
| | 82 | 1.48 | 1.44 | -3% |
| | 111 | 2.29 | 2.17 | -5% |
| | 122 | 2.57 | 2.18 | -15% |
| Starts a conversation | 43 | 0.92 | 0.90 | -2% |
| | 58 | 1.33 | 1.14 | -14% |
| | 95 | 2.13 | 1.44 | -32% |
| | 204 | 4.25 | 2.37 | -44% |
| | 408 | 7.80 | 3.85 | -51% |

So the default used chunks for fewer than 64 new tokens if they continued a conversation or if more than half of the cache was empty. Not in the
table are messages with similar results and two, of 51 and 75 tokens, where one of the four runs took 0.6 s longer. These runs had no memory
guard. In the two of three sessions where it was counted, macOS compressed memory and wrote 13 pages out, without swapouts.

With this rule, at `3044cbfa`, another session compared chunks, layer-wise and the default on ten messages of 34 to 112 new tokens, two runs each.
On no message was the default more than 0.03 s slower than the faster of the two.

With [overlapping work](#overlapping-work-in-prefill) the limit is 40 tokens. Times through the library with the default slots and drafts, in
seconds. Rows that continue a sequence are medians of eight prompts, the others show both runs:

| Prompt | New tokens | Chunks | Layer-wise before | With overlapping work |
| --- | ---: | ---: | ---: | ---: |
| Continues a sequence | 12 | 0.20 | 0.31 | 0.31 |
| | 24 | 0.35 | 0.49 | 0.41 |
| | 36 | 0.52 | 0.67 | 0.51 |
| | 48 | 0.83 | 0.75 | 0.64 |
| | 64 | 1.15 | 1.27 | 1.07 |
| | 96 | 1.80 | 1.95 | 1.39 |
| First after a start | 24 | 1.23, 1.23 | 1.47, 1.49 | 1.39, 1.40 |
| | 48 | 1.66, 1.67 | 1.90, 2.22 | 1.74, 1.73 |
| | 96 | 3.14, 2.59 | 2.48, 2.49 | 2.02, 2.04 |

The first prompt after a start would still gain 0.08 s from chunks at 48 tokens. One limit for both cases is simpler.

## Memory

Each run fills its context, one mode after the other. A run passes if macOS swaps nothing and compresses nothing after the first 60
seconds.

| Context | Slots | Drafts | Seconds | Main experts read | Least free memory, GiB |
| ---: | ---: | --- | ---: | ---: | ---: |
| 16,384 | 4,096 | Off | 217.7 | 52,321 | 3.00 |
| 16,384 | 4,096 | On | 220.6 | 52,321 | 2.74 |
| 32,768 | 3,840 | Off | 445.2 | 79,439 | 1.78 |
| 32,768 | 3,840 | On | 448.9 | 79,439 | 1.60 |
| 65,536 | 3,840 | Off | 2,934.2 | 247,550 | 3.99 |
| 65,536 | 3,840 | On | 2,946.9 | 248,636 | 3.56 |

All six passed, and at each context both modes gave the same tokens. The runs at 65,536 positions are from an earlier session, before
the [shared weight reads](#shared-weight-reads), which make the prompt faster.

The least free memory depends on what else the Mac is doing. 32,768 positions with 3,840 slots passed in two more sessions, once with
0.60 GiB and once with 4.82 GiB. The runs at 65,536 positions are from the second of these, so expect less there on a busier Mac.

With 4,608 slots a filled context of 16,384 positions passed with 0.45 GiB, but in one of eight shorter runs macOS compressed memory,
so the default there is 4,096. 4,096 slots failed at 32,768 positions in two sessions, so the default above 16,384 positions is lower
still. The server also keeps saved sessions in memory, up to 2 GiB by default, and these runs do not cover them.

## Optional tiered KV

For the Check 1 prompt with `--experts 1024`, a four-position window forced cold reads during prefill.
Resident and tiered runs with drafts off and on matched the original engine on the prompt, the 256 generated
IDs and every exported logit. The default-slot speed suite above belongs to the earlier resident engine.
The available memory during these tests was too low to repeat that suite safely.

These [engine probes](tiered-kv.md#repeat-the-64k-fill) used an independent sequence of survey records, an empty
expert cache in each process, chunked prefill and no tracing. Each process filled 65,536 positions with 65,280
input IDs and 256 more steps. Both modes used the same library and shaders. Each pair ran the 32,768-position
window first and resident K/V second. The slot counts below are explicit overrides on the 48 GiB M5 Pro.

| Slots | Drafts | KV | Prefill s | Decode tok/s | Peak footprint MiB | Peak RSS MiB | Least free GiB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2,304 | Off | Tiered | 2,612.65 | 11.42 | 16,242 | 15,920 | 1.32 |
| 2,304 | Off | Resident | Excluded | Excluded | 16,850 | 15,270 | 0.10 |
| 1,792 | On | Tiered | 3,121.28 | 14.25 | 14,283 | 13,950 | 2.06 |
| 1,792 | On | Resident | 4,273.23 | 9.12 | 14,955 | 13,236 | 0.30 |

All four continuations matched. The resident run at 2,304 slots had 4,955 compressions and 23 pageouts after
the first minute. It failed the capacity check. The other three had no new compression, pageouts or swap activity.
Free memory after the last pair left little headroom for another resident run, so the draft-off pair at 1,792
slots was deferred. A previous 3,840-slot tiered run with only 32,784 inputs also had compression and pageouts.

The window reduced peak process footprint by 607 MiB without drafts and 671 MiB with drafts. In the same
pairs, peak RSS rose by 650 and 714 MiB. Cached file pages count toward system memory use. Free memory also
reflects other programs. A smaller allocation alone cannot predict whether macOS will compress pages.

At 1,792 slots the tiered and resident runs used 50 and 44 adaptive verification rounds respectively.
The tiered decoder can still process gathered blocks in parallel beyond the resident path's 32,768-position
parallel limit. A single pair with different draft decisions cannot establish a repeatable speedup.

Short contexts can favor resident K/V. In a separate test with 4,096 input IDs, 256 steps, an 8,192-position
context, 2,304 slots and drafts off, median decode speed was 11.09 tok/s resident and 10.49 tok/s with
2,048 hot positions. Each median covers four fresh processes in two balanced sessions. All outputs matched.

### Resident or windowed KV at 64K

Twelve runs of a test build on the 48 GiB M5 Pro compared two ways to spend the same memory at a context of 65,536: every KV
row in memory with 2,739 expert slots, or a 32,768-position window with 2,900. Each process restored the same
65,280-position session, refilled the expert cache from its saved keys and decoded 256 tokens with drafts on.
The adaptive runs let the draft rule choose the depth, in balanced order. The fixed runs drafted seven tokens
every round, so all four had one schedule. Every run produced the output of the
[64K fill](tiered-kv.md#repeat-the-64k-fill). None had compression, pageouts or swap activity.

| KV | Decode eviction | Adaptive depth, tok/s | Fixed depth, tok/s | Main expert misses | Expert wait s |
| --- | --- | ---: | ---: | ---: | ---: |
| Resident | LRU | 18.45, 18.54 | 19.27 | 14,175 to 14,441 | 5.13 to 5.24 |
| Resident | [Segmented LRU](prefill.md#segmented-lru-in-decode) | 20.50, 20.23 | 20.00 | 11,190 to 13,117 | 4.19 to 4.71 |
| 32,768 | LRU | 17.71, 17.90 | 18.46 | 13,059 to 13,834 | 4.85 to 4.94 |
| 32,768 | Segmented LRU | 20.07, 19.69 | 19.93 | 9,354 to 10,836 | 3.67 to 3.99 |

The 161 extra slots saved 0.2 to 0.7 seconds of expert waits. Selection, gathers and encoding for the cold rows
cost 0.8 to 0.9 seconds, so resident KV was faster in all six pairs, by 0.3% to 4.4%. If the savings grow in
proportion to the slots, a window pays for itself at about 8% more slots with segmented LRU and 17% with LRU.
`--kv-policy auto` asks for one eighth. Other slot counts and machines were not measured.

Two runs of commit `b634f22c` filled the context from position zero, with segmented LRU, adaptive drafts and layer-wise
prefill with pipeline and retention:

| KV | Slots | Prefill of 65,280 positions, s | Decode, tok/s |
| --- | ---: | ---: | ---: |
| Resident | 2,739 | 915.8 | 20.36 |
| 32,768 | 2,900 | 942.6 | 19.89 |

Both gave the output above without compression, pageouts or swap activity. With one run each, the 2.8% between the prefills
only shows that resident KV did not slow the prompt down. The measurement guard stopped an earlier windowed run
because a system process used the CPU.

### Segmented LRU with drafts

[Segmented LRU](prefill.md#segmented-lru-in-decode) at `b634f22c` on the 48 GiB M5 Pro, against plain LRU: the first 4,096 tokens
of the Markdown files of this directory and of `stbl_api.cpp`, then 1,024 generated tokens with adaptive drafts. Context 8,192,
2,900 slots, resident KV, layer-wise prefill with pipeline and retention. Each text ran in four fresh processes in the order
LRU, segmented, segmented, LRU.

| Text | LRU, tok/s | Segmented LRU, tok/s | Change | Main expert misses | Expert wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 20.10, 20.06 | 20.65, 20.69 | +2.9% | 43,359 → 40,105 | 18.26 → 17.09 |
| Code | 18.72, 18.62 | 19.67, 19.76 | +5.6% | 61,953 → 55,004 | 23.58 → 21.39 |

Misses and waits are means of two runs. All four runs of a text gave the same tokens, and none had compression, pageouts or
swap activity. An earlier start of the prose group is not counted: another process used the CPU in its second run and the
measurement guard stopped it. At 64K the gain was 10% to 12% with adaptive drafts (table above). A change of topic during decode
was only simulated. There the adaptive limit cost at most 292 reads more than LRU.

### Restoring a saved session

An engine with 768 expert slots, drafts off and 32,768 hot positions saved the same 65,280-position prefix
in 2.06 seconds. The named session occupied 1,443,788,836 bytes.
Four fresh processes reopened it with 256 slots. The resident control and all three windows below reproduced
the original state, the next 256 steps of logits and IDs and the final saved state byte for byte.

Separate timing runs used the server's session code, no HTTP and no tokenization. The expert cache started
empty and missed on all 81,920 expert lookups in each continuation. The KV file pages had just been written
at restore. The server had zero RAM budget for idle sessions and 8 GiB of disk space for them.

| Hot positions | Import and switch s | Decode tok/s | Import, switch and 256 steps s | Peak footprint MiB | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Resident | 0.70 | 4.15 | 62.45 | 9,736 | 9,513 |
| 32,768 | 1.72 | 4.97 | 53.23 | 7,752 | 7,810 |
| 16,384 | 1.91 | 4.95 | 53.57 | 7,431 | 7,488 |
| 8,192 | 2.01 | 4.95 | 53.74 | 7,274 | 7,331 |

Each value is a median over four processes in two balanced sessions. Times exclude opening the engine.
All 16 timing runs passed the memory, power and thermal checks. At 32,768 hot positions, decode throughput
rose 19.9% and peak footprint fell by 1,983 MiB. This includes the cost of importing 1.34 GiB of session
data in RAM in the resident control. The tiered server staged it on disk. Import and switch took about
one second longer. The 8,192-position window needed roughly twice as many logical KV reads as the
32,768-position window. Their measured throughput differed by less than 0.5%.

The largest verified full-model context here is 65,536 positions. An attempt to extend the saved prefix to
131,072 stopped when the machine returned to interactive use. It did not complete prefill.
