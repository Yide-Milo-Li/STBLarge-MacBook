# 9. What limits prefill speed on two machines (measurements, not a feature)

The goal set for this work was 1,000 prompt tokens a second. The best verified figure is **516 to 521 tokens/s** for a
15,834-token prompt on two machines in fast mode (374 in exact mode; 252 on one machine before any of this). This document
records what was measured about the remaining distance, so that the next attempt starts from the binding constraints.
All runs: DeepSeek-V4.1-Flash-1017, context 262,144, the setup of the [index](README.md).

## The 13 samples, four configurations

`scripts/bench_suite.py`, cold start a sample. Decode in tokens/s, prefill in seconds for the first turn (all turns summed
for tau-airline-113). "Split" is the split prefill of document 7.

| Sample | Prompt tokens | Decode: one | two | two, split exact | two, split fast | Prefill s: one | two | two, split exact | two, split fast |
|---|---|---|---|---|---|---|---|---|---|
| c-hashtable | 37 | 28.30 | 43.20 | 41.70 | 41.43 | 5.1 | 3.1 | 3.3 | 3.3 |
| py-lru | 31 | 23.94 | 37.93 | 36.70 | 36.07 | 4.6 | 2.9 | 3.0 | 3.0 |
| bfcl-simple_python_0 | 365 | 21.12 | 29.12 | 27.79 | 31.77 | 15.4 | 15.4 | 15.4 | 15.7 |
| bfcl-parallel_0 | 357 | 19.78 | 29.57 | 28.21 | 27.01 | 15.9 | 15.9 | 15.9 | 16.0 |
| bfcl-multiple_0 | 685 | 19.56 | 27.22 | 32.36 | 35.26 | 18.9 | 18.8 | 13.2 | 13.9 |
| tau-airline-113 | 5,267 | 19.46 | 29.62 | 28.85 | 29.02 | 63.3 | 53.1 | 47.9 | 47.1 |
| chat | 28 | 19.38 | 24.36 | 24.02 | 23.99 | 4.1 | 2.4 | 2.5 | 2.5 |
| lbv2-66fcf2f2 | 22,435 | 18.45 | 26.07 | 26.46 | 24.70 | 91.5 | 90.9 | 61.3 | 45.9 |
| lbv2-66f39aa7 | 15,834 | 17.69 | 23.91 | 25.79 | 24.97 | 62.8 | 62.8 | 42.4 | 30.7 |
| lbw-en-98 | 15 | 17.15 | 23.91 | 23.40 | 23.50 | 3.1 | 2.0 | 2.1 | 2.1 |
| lbw-zh-95 | 40 | 17.15 | 21.85 | 21.60 | 21.56 | 5.0 | 3.0 | 3.1 | 3.1 |
| zh-essay | 24 | 17.00 | 21.31 | 21.10 | 21.09 | 4.0 | 2.4 | 2.5 | 2.5 |
| en-story | 29 | 16.52 | 21.13 | 20.93 | 20.90 | 4.4 | 2.8 | 2.9 | 2.9 |
| **Mean decode** | | **19.65** | **27.63** | **27.61** | **27.79** | | | | |

The two split columns were run again on the final library (after the fixes of document 5 and the sequence-epoch guard of
document 7): mean decode 27.66 (exact) and 28.00 (fast) tokens/s, prefill 42 s / 31 s (373 / 513 tok/s) for the
15,834-token sample and 61 s / 46 s for the 22,435-token one, every figure within run-to-run noise of the table.

The generated tokens of "two, split exact" are identical to the one-machine run's on all 13 samples, in both runs. The fast column's
tokens differ from the exact ones where fast prefill moves a near-tie ([fast prefill](../fast-prefill.md)); its decode figures are therefore over
slightly different texts.

## Constraint 1: short and multi-turn prompts wait for the drive, not the GPU

A prompt of a few hundred tokens routes to most of the model's experts, each of which serves only a few rows:

- bfcl-simple_python_0, 365 tokens, two machines, fast: the pass took 15.6 s, of which the host **waited 14.14 s for
  expert reads** (8,690 experts, 163.4 GB, at the drive's 11.6 GB/s). All GPU stages together: about 1.3 s. That is why
  the four columns above agree to 0.3 s on the 357- and 365-token samples.
- tau-airline-113: turn 0 (3,823 tokens) 16.3 s; turns 2 and 10 (359 and 592 tokens) 9.4 and 9.8 s, each reading about
  5,000 experts (95 GB, 8 s of the drive) that the cache did not hold; the other 19 turns (13 to 42 tokens) 0.3 to 1.0 s
  each. The read wait itself was measured only on the 365-token sample above; for these turns the drive is the inferred
  cause (the bytes read at the drive's rate account for the time, and exact and fast modes take the same 47 to 48 s).

The floor is set by memory: 15,360 experts are 289 GB; the worker holds about 4,690 (82 GiB) and the head's cache about
4,940 to 5,370, so about a third of the experts are on the drive at any time and a prompt that touches them all reads
about 100 GB (8.5 s at 11.76 GB/s) however fast the GPUs are. Only three things move that floor: more memory, a faster
drive, or a second drive read in parallel (see "Not done").

Note for anyone repeating the cold-start figures: a cache warmed from a key list (`SUITE_WARM`, the server's manifest)
does not lower a long prefill's reads: 9,554 experts read with 4,302 warmed, against 10,112 without. My reading of
`core/prefill_pass.cu` is that the warmed experts have no use count yet, so the pass takes their slots as cold ones first
(the log line counts "4302 of them cold"); I did not test that explanation further. On the 15,834-token prompt this costs nothing
(the host waited 0.00 s for reads either way: 30.4 s warm, 30.7 s cold); it matters for short prompts right after a start.

## Constraint 2: long prompts are bound by the total GPU work

For the 15,834-token prompt in fast mode the stages sum to 41.6 GPU-seconds on one machine ([fast prefill](../fast-prefill.md#speed-by-part)). Split in two, the
work grows by the context the worker recomputes (1.0 s) and the packing and transfers (about 4 s), to about 46.5
GPU-seconds: **23 s (about 680 tokens/s) is the best a perfect two-way balance could give with today's kernels**. The
measured 30.4 s has the worker idle for about 10 s of the pass. 1,000 tokens/s (15.8 s) would need both a perfect balance
and a third less total work.

Where the imbalance comes from, per layer, at the worker's share of rows 0.4. These are the pass's stage totals (the
head's `STBL_PF_TIMING` line and the worker's lap timers) divided by 40 layers, not per-layer measurements, and the time
the worker waits for the layer's input was not timed: the 50 ms is 650 MB at the link's measured 109 Gb/s.

| Phase | Head | Worker |
|---|---|---|
| front half | its 9,472 rows: about 443 ms | waits for the layer's input (650 MB by RDMA, about 50 ms on one link function, plus the copy off the GPU), context 25 ms, its 6,362 rows 290 ms, packing and write back 49 ms |
| routed experts and back half | experts 210 ms, sum and back half about 60 ms | experts 125 ms, write back 28 ms, then idle about 117 ms |

Each phase ends when the slower side ends, so the layer costs about 443 + 270 = 713 ms. What was tried:

| Worker's share of rows | Pass (with `STBL_PF_TIMING=1`) | Head waited for the worker's rows |
|---|---|---|
| 0.3 (earlier build) | slower than 0.4 | |
| **0.4 (default)** | **28.7 s** (that run had the head's cache warmed; 30.4 s for the whole prefill) | 0.4 s |
| 0.5 | 32.6 s | 6.7 s |
| 0.56 | 34.0 s | 9.3 s |

The wait column means what it says only with `STBL_PF_TIMING=1`, which synchronises the GPU at every stage: without it
the head's own queued kernels are still running when the host starts waiting, and the same counter reads 6.6 to 7.0 s at
share 0.4 (15 s in exact mode) while the pass takes the same 29 to 30 s.

A larger share makes the worker the slower side of the front half (it starts each layer only after the layer's input has
arrived) while the head stays the slower side of the second phase, which no share of rows changes: the head holds 58.5 %
of the routed pairs and the worker's memory cannot hold more experts.

Other things measured:

- **A single pass in place of two** (`STBL_PREFILL_MAX=32768` on both machines, 22,435 tokens): 44.2 s against 46.2 s,
  logits bitwise equal. The second pass of 6,051 rows costs 13.6 s mostly because it reads its experts again. Not made the
  default: the larger buffers take about 260 expert slots from the worker's cache.
- **Tensor-core sparse attention** (document 8): no gain.
- **The expert kernels** were not changed. They already run one FP8 MMA a block (`STBL_PF_XSUM_FP8`); by arithmetic
  (3.8 million pairs of three 5,120 x 2,304 matrices in 11.9 s) that is about 22 TFLOP/s over the pass. How much faster
  they could be on this GPU was not measured: the only tensor-core rates I have are cuBLAS BF16 GEMMs at the attention's
  shapes (19 and 39 TFLOP/s, document 8), which are not the experts' shapes.

## Through the server

`PF_FAST=2 scripts/cluster/cluster.sh start` (fast prefill, usage split, head cache from the manifest), requests over the HTTP API from the
worker machine, time to the first streamed token:

| Request | Prompt tokens | First token after | |
|---|---|---|---|
| first long prompt after a start | 12,391 | 24.3 s | 510 tok/s |
| another text | 11,518 | 22.7 s | 507 tok/s |
| a longer one (two passes) | 18,920 | 44.1 s | 429 tok/s |
| second turn of the 11,518-token conversation | 11,623 | 0.6 s | the session is continued |
| the same single message sent again, or with its end edited | 11,518 / 18,924 | 22.7 s / 43.8 s | prefilled again: `serve.py` continues a kept session only when the new prompt's tokens start with that session's tokens, answer included (its header, "Sessions") |

In exact mode (`scripts/cluster/cluster.sh start`, the default) on the final library: 11,518 tokens 30.7 s (375 tok/s), its second turn
0.6 s, another conversation of 10,005 tokens 26.8 s (373 tok/s), both passes split. Going back to the first conversation
with a 1,300-token message (the session restored from its saved state) took 17.6 s on the head alone: a restored sequence
is not one the worker followed, so that pass is not split (document 7, "Limits").

## Not done, with the expected effect

1. **The worker finishing its own rows** (it adds the experts' outputs and runs the back half of rows `[M, n)` itself, so
   the head sends only its own rows' input and the experts' outputs the worker lacks). Removes most of the per-layer
   export and moves about 24 ms a layer of the second phase to the idle side. My estimate: 2 to 3 s of the 30 s pass.
2. **Both link functions for the bulk transfers** (196 Gb/s measured against 109 Gb/s on one). My estimate: about 1.5 s.
3. **Experts read by the worker during the second phase** (from the head's drive through `expertd`, which has spare
   bandwidth: the head reads 180 GB in a 29 s pass) to even out the 270 ms / 153 ms split. Larger change; my estimate: up
   to 2 s.
4. **A second copy of the experts that fit in neither memory on the worker's own drive.** The only change that raises the
   read bandwidth (about 6 GB/s more on a PCIe 4.0 drive), so the only one that moves constraint 1: the 9 to 15 s of the
   359- to 685-token prompts would drop by about a third. Not done because it puts about 100 to 190 GB back on a drive
   that was cleared on purpose.

With 1 to 3 together the 15,834-token pass would be at about 24 to 26 s (610 to 660 tokens/s). None of these estimates is
measured. Beyond that the remaining lever is fewer multiply-adds per token, which is a change to the kernels of both the
attention and the experts, not to the cluster code.
