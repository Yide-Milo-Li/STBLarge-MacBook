# Fast prefill (`STBL_PF_FAST`)

## What it is

A switch that moves the layer-wise prefill's matrix products onto the GPU's tensor cores, in steps from mode 1 to mode 12.
The output is **not bit for bit the decode path's**, which is the property the exact prefill kernels exist to keep, so it is
off unless asked for:

```bash
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214 --prefill fast
STBL_PF_FAST=10 stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214
```

| Setting | Effect |
|---|---|
| `STBL_PF_FAST=0` (default) | the exact kernels: each output bit for bit what decoding that position gives |
| `STBL_PF_FAST=1` to `12` | a fast mode ([below](#the-modes)); another value stops with an error |
| `stblarge serve --prefill exact\|fast` | sets `STBL_PF_FAST` to 0 or 2 for the server; without it the environment decides |
| `stbl_prefill_fast(m, mode)` | the same at run time, between prefills; returns the mode in use, or -1 (`stbl_error` says why) |
| `STBL_PF_FAST_GIB` (default 2) | the arena for a layer's converted weights |

In every mode, a prompt of fewer than 64 positions (`STBL_PF_MIN`), the few new tokens of a turn, and every decoded token
go through the decode path in the exact arithmetic. The same text can therefore give slightly different values depending on
how it is fed.

## The modes

Each mode is the one before it and one part more.

| Mode | What it adds | Models |
|---|---|---|
| 1 | the FP8 linears (and DeepSeek's grouped attention output projection) as BF16 GEMMs | DeepSeek-V4.1, Qwen3.8's NVFP4 weights (their MXFP8 projections), NemoChonk-Nano |
| 2 | the BF16 and F32 linears as FP32 GEMMs | all |
| 3 | the BF16 matrices (BF16, wv12, F11) as BF16 GEMMs in place of FP32 ones | all |
| 4 | the attention and the routed experts on the tensor cores | DeepSeek-V4.1, Hy4, Qwen3.8, Qwen4-35B-A3B |
| 5 | the product that gives the mHC mixing coefficients, as a strict FP32 GEMM | DeepSeek-V4.1 |
| 6 | the attention indexer's scores on FP4 MMAs, from the 4-bit codes of its queries and keys; on a long prompt, the layers that score only chosen blocks of positions use BF16 MMAs | DeepSeek-V4.1 |
| 7 | the FP8 linears on block-scaled FP8 MMAs, from the weights' own codes and scales | DeepSeek-V4.1 |
| 8 | the mHC product and its sum of squares in the pass over the residual stream | DeepSeek-V4.1 |
| 9 | the attention as an online softmax | DeepSeek-V4.1 |
| 10 | each layer's router as a GEMM (BF16, or FP32 for an F32 router); a near-tie can route to another expert | every MoE model |
| 11 | fewer routed experts a position | every MoE model |
| 12 | fewer indexed positions a query | DeepSeek-V4.1 |

A model without a mode's part runs that mode as the one before it; from mode 7 on, the longer sub-chunks and the GEMMs on
short passes ([below](#limits)) can still change its last bits. What modes 1 to 4 do on NemoChonk-Nano-95B-A7B-Preview, and its
speeds, are in [nemochonk.md](nemochonk.md#stbl_pf_fast).

- **Modes 1 to 10 compute the same terms** as the exact kernels, added in another order, with some values rounded to BF16
  on the way; only mode 10's near-ties can bring in another expert.
- **Modes 11 and 12 leave terms out.** In mode 11 a position keeps its top 2 routed experts, and of its other experts those that
  the pass reads anyway: the ones in some position's top 2, or used by the prompt's last 32 or the context's first 32
  positions, which keep all of theirs. The kept experts are weighted as the position routes them, and the weight of the
  others is dropped. The pass then reads fewer experts from the drive. In mode 12 the attention takes the indexer's top 256
  positions (`STBL_PF_IDX_TOPK`) in place of the model's own count. Because the experts kept depend on the pass, the output of
  both modes follows the passes' length: 16,384 positions (with `STBL_PREFILL_MAX=auto` too), or `STBL_PREFILL_MAX`'s number. A prompt whose
  pass the expert cache has no room for is refused; `auto` takes free memory outside the cache for it, or, where that does not hold
  it either, runs shorter passes, and the output is then another.

### `STBL_PF_FAST=4`

| Model | Part | How |
|---|---|---|
| DeepSeek-V4.1 | sparse attention (scores and output) | BF16 MMAs (`ops/pf_attn32.cu`, `ops/pf_tc.cu`); the query and the rows are BF16 values, the exponentials are rounded to BF16 as the exact kernels round them |
| DeepSeek-V4.1 | routed experts | block-scaled FP8 MMAs on the experts' own codes (`kernels_pftcx.cu`) |
| Hy4 | attention | its dense products as BF16 GEMMs, its scores and weighted sums on BF16 MMAs (`prefill_tc.cu`); a sequence with images keeps the exact attention |
| Hy4 | routed experts (gate_up, down) | one BF16 GEMM an expert on its slot's BF16 weights (`pf_gather16.cu`); with a packed `.f12` copy, an expert of more than 64 pairs is decoded to BF16 first and the others keep that copy's exact kernels |
| Qwen3.8, Qwen4-35B-A3B | attention of the full-attention layers | BF16 MMAs over the tokens each position selects, a block a position and KV head (`qw_pftc.cu`); the linear-attention layers keep their exact recurrence, and a sequence with images keeps the exact attention |
| Qwen3.8 (BF16), Qwen4-35B-A3B | routed experts (gate_up, down) | one BF16 GEMM an expert, on its BF16 weights or on its `.f11` block decoded to them; experts that run from a packed `.f12` copy keep that copy's exact kernels |
| Qwen3.8's NVFP4 weights | routed experts (gate, up, down) | one BF16 GEMM a projection: a 4-bit code times its block's scale is a BF16 value, for the weights and for the inputs, which the model's own rule quantizes |

### Parts that change no output bit

Every mode, mode 0 included, takes a set of parts that give the mode's own output bit for bit. Each part acts in the modes whose
kernels it builds on. On DeepSeek-V4.1 every mode makes fewer passes over the residual stream, reads each distinct
Engram row once, and reads embedding rows on several threads. A layer can also compute only the rows that a later layer,
the state or the heads read. Modes 11 and 12 always do so; modes 0 to 10 do so once the request has used at least as
many experts as the expert cache has slots. Until then they compute every row, so that the experts of all rows stay
cached for the decoding.
Modes 0 to 3 take a faster kernel for the exact attention; faster kernels for the routed experts come
in from mode 4, for the FP8 linears from mode 7, and for the attention from mode 9. Hy4 takes the Engram part, and every MoE
model picks its experts on host threads while the GPU runs on.

| Setting | Effect |
|---|---|
| `STBL_PF_PLAIN=LETTERS` | leaves single parts out, to take a mode apart; the letters are at the top of `stbl/core/pf_fast.cu` |

## Why the exact prefill is slower

The exact kernels reproduce the decode path's arithmetic: every dot product is 32 FMA chains over the values l, l + 32,
... in order and a fixed butterfly of the 32 partial sums, in FP32 on the ordinary cores (`k_pf_strided`, the block trees
of `stbl_pf_tree`). On DeepSeek-V4.1 only the routed experts' MXFP4 products run on the tensor cores, through an integer
formulation that is provably exact (`STBL_PF_XSUM`). On a GB10, one shared expert (5120 to 2304 to 5120) over 16,384
positions:

| Method | Time | Throughput |
|---|---|---|
| cuBLAS FP32 GEMM | 77 ms | 14 TFLOP/s |
| cuBLAS GEMM, BF16 operands, FP32 accumulation and output | 14 ms | 82 TFLOP/s |

(measured on 2026-12-09 and 2026-12-10 with `gemm.cu` and `gemm2.cu` in `scripts/cluster/spike/`; at a sub-chunk of 256 positions the BF16 GEMM gives
56 TFLOP/s). The exact kernels' whole dense group took about 630 ms a layer for 15,834 positions.

## Why BF16 operands lose nothing for the FP8 linears

- An FP8 weight is an E4M3 value times a power of two (one E8M0 scale per 32 x 32 block). Every such value is a BF16
  value, so the BF16 copy of the weights is exact (`k_pff_fp8_bf16`).
- The model quantizes the input of every FP8 linear to FP8 by its own rule before the product (`stbl_act_quant_fp8`,
  `pf_linear`'s `xq`). Those are BF16 values too, so the BF16 copy of the input is exact.
- The GEMM accumulates in FP32 and writes FP32, which is then rounded to BF16 where the exact path rounds (`round_out`).

So the fast path multiplies the same numbers and adds the same products; only the order of the additions differs. From mode
7 the FP8 linears skip the BF16 copies: the MMAs take the FP8 codes and the scales as they are.

In mode 2 the BF16 weights are widened to F32 (exact) and the F32 inputs are used as they are, in an FP32 GEMM. In mode 3
the weights stay BF16 and the inputs are rounded to BF16, which changes nothing where they already hold BF16 values;
`STBL_PF_FAST_XCHECK=1` prints, for each product, how many do not.

## Measured difference from the exact path

These figures are of mode 2 with DeepSeek-V4.1-Flash-1017, measured on 2026-12-09 and 2026-12-10 on the setup of
[the cluster overview](cluster/README.md#test-setup).

**Per linear.** `STBL_PF_FAST_CHECK=N` runs the first N linears through mode 2's path into scratch as well and prints how the
two outputs differ; the exact outputs are used. With `N=40` on a 685-token prompt, 40 FP8 linears of six shapes (512 x 5120 to 32768 x 1280),
outputs rounded to BF16:

- mean |difference| / mean |output|: 1e-11 to 7.7e-7 (typically 2e-7 to 5e-7);
- outputs that differ: under 0.05% in every linear (printed as 0.0%);
- largest single difference: one BF16 step of the output's magnitude (for example 0.0156 at an output of 90.5).

**Last-position logits.** After the 15,834-token prompt of `lbv2-66f39aa7`, fast against exact: largest logit difference 2.3
to 2.5 and KL 6e-3 to 8.5e-2 over the runs (2.45 and 8.5e-2 in the last run), and the top token at the last position differs
(a near-tie). On a 365-token tool-call prompt the first generated token differed too.

**The generated text can change.** On the two long-document samples the first generated tokens differed from the exact
run's (from token 0 on one, token 6 on the other; all outputs read as sensible answers). The model re-quantizes activations
to FP8 at many points, which turns a one-step difference into a different code now and then; the report's Appendix A shows
the official implementation differing from itself by a comparable amount when only its chunking changes. What is measured here
is the difference between the outputs, not the quality of the answers.

**Another cuBLAS version can change the outputs.** cuBLAS gives bit-for-bit the same results only for the same toolkit
version on GPUs of the same architecture and number of SMs (NVIDIA's cuBLAS documentation); the
exact kernels do not use cuBLAS.

## Speed by part

One machine, DeepSeek-V4.1-Flash-1017, context 262,144, `lbv2-66f39aa7` (15,834 tokens), measured on 2026-12-09 and
2026-12-10. Both columns are without the [parts that change no output bit](#parts-that-change-no-output-bit).
Seconds by part (`STBL_PF_TIMING=1`, whose marks synchronize the stream, so the parts add up to slightly more than an untimed
run):

| Part | Exact | Mode 2 |
|---|---|---|
| Engram, mHC | 2.86 | 2.88 |
| Attention products (wq_a, wkv, wq_b, compressor and index products) | 8.44 | 3.01 |
| Compressor, indexer | 1.36 | 1.36 |
| Sparse attention | 12.55 | 12.54 |
| Attention output (wo_a, wo_b), hc_post, mixes, FFN input | | 6.81 |
| Routers | | 0.91 |
| Shared expert | | 1.48 |
| MoE sum, back half | | 1.73 |
| (the four rows above, one group in the exact run) | 25.28 | 10.93 |
| Routing, reads queued | 0.35 | 0.36 |
| Routed experts | 11.91 | 11.95 |
| **Prefill** | **62.8 s (252 tok/s)** | **43.1 s (368 tok/s)** |

`lbv2-66fcf2f2` (22,435 tokens) took 91.5 s exact and 65.2 s in mode 2.

## Where the code is

| File | What it holds |
|---|---|
| `stbl/core/pf_fast.cu` | the modes and their parts (`pff_set`, `pff_mode`, `pff_parts`), the arena (`pff_layer`, `pff_take`), the products (`pff_linear`, `pff_grouped_fp8`, `pff_bf16`, `pff_wv12`, `pff_f11`, `pff_mx8`), the check (`pff_check`) |
| `stbl/core/prefill.cu`, `stbl/core/prefill_pass.cu` | the pass: `pf_linear` asks `pff_linear` first; the routers, mode 11's routing (`pf_route_less`), the rows each layer needs |
| `stbl/models/deepseek_v41/prefill_dense.cu`, `prefill_index.cu`, `kernels_pf*.cu`; `stbl/ops/pf_*.cu`, `stbl/pf_*.cu` | DeepSeek-V4.1's parts and their kernels |
| `stbl/models/hy_v4_flash/prefill.cu`, `prefill_tc.cu`, `res_copy_pf.cu`, `res2_copy_pf.cu` | Hy4: its BF16 and wv12 products (`hy_pff`), mode 4's attention and experts |
| `stbl/models/glm5_next/prefill.cu`, `res_copy_pf.cu` | GLM: the KDA projections' BF16 and wv12 products (`glm_pf_gemv`) |
| `stbl/models/qwen4_exp/prefill_fast.cu` | Qwen3.8 and Qwen4-35B-A3B: the prefill's copies of a sub-chunk's steps (`qw_pf_lin`, `qw_pf_lin_group`); the decode path's functions are not touched |
| `stbl/models/qwen4_exp/prefill_tc.cu`, `stbl/qw_pftc.cu` | the same models: mode 4's attention and experts, and their kernels |
| `stbl/models/inkling2/prefill.cu`, `stbl/models/mistral_large5/prefill_fast.cu` | Inkling 2 and NemoChonk-Nano |
| `stbl/core/optlib.h`, `stbl/core/optlib.cu` | cuBLAS as an optional library |

## Limits

- **cuBLAS is optional.** Nothing is linked: `libstbl.so` depends on the CUDA driver only. If `cublas_v2.h` is
  there at build time, the fast modes are compiled in and `libcublas.so.13` (about 690 MB with `libcublasLt.so.13`) is
  opened with `dlopen` the first time a fast mode is selected, from beside `libstbl.so` or from the system's library path;
  on a machine without it, asking for a fast mode stops with an error that names the library. If the header is not
  there (or with `-DSTBL_NO_CUBLAS`) the fast modes are compiled out and asking for one fails the prefill with "this
  build has no fast prefill". The exact prefill runs either way.
- **Memory.** The arena (2 GiB by default) and an input buffer are allocated outside the expert cache's accounting, the
  first time a fast mode is used. If the arena cannot be allocated, asking for a fast mode stops with that reason. With
  `STBL_PF_FAST` set when the model loads (`stblarge serve --prefill fast` sets it), the load keeps the arena plus 1.75 GiB out of
  the expert cache, and from mode 4 on DeepSeek-V4.1 also the attention rows' BF16 copies, which grow with the context.
  A fast mode switched on later (`stbl_prefill_fast`) has no such room unless `STBL_CACHE_RESERVE_GIB` leaves it.
- **Set modes 7 and up when the model loads.** Their sub-chunk of 2,048 positions (`STBL_PF_SUB`) is chosen at the load; a mode
  switched on later runs with the sub-chunk of the load. Inkling 2's fast prefill needs the setting at the load too.
- **What stays exact.** GLM-5.3-Flash's FP8 linears keep their exact tensor-core GEMM. In modes 1 to 6 a pass of fewer than 32
  positions takes the exact kernels for its dense linears and mHC mixes, and in every mode for its routers. A linear whose
  converted weights do not fit the arena, and an FP8 shape that is not a multiple of 32, take the exact kernels.
- **Two machines.** A prefill split between two machines ([cluster/07-split-prefill.md](cluster/07-split-prefill.md)) takes modes
  0, 1 and 2. In a higher mode the head runs the prefill alone and says so.
- **Not bit for bit**, by construction; the engine's test scripts that compare prefill with decode token for token will
  reject it.
