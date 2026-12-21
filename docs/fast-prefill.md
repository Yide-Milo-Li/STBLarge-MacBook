# 6. Fast dense prefill (`STBL_PF_FAST`)

## What it is

A switch that sends the layer-wise prefill's dense linears through cuBLAS GEMMs on the tensor cores. It is **not bit for
bit the decode path**, which is the property the exact prefill kernels exist to keep, so it is off unless asked for.

| Setting | Effect |
|---|---|
| `STBL_PF_FAST=0` (default) | the exact kernels: each output bit for bit what decoding that position gives |
| `STBL_PF_FAST=1` | the FP8 linears (and DeepSeek's grouped attention output projection) through GEMMs |
| `STBL_PF_FAST=2` | also the BF16 / F32 linears, as FP32 GEMMs |
| `STBL_PF_FAST=3` | as 2, with the BF16 matrices (BF16, wv12, F11) as BF16 GEMMs |
| `STBL_PF_FAST=4` | as 3, and DeepSeek-V4.1's sparse attention and routed experts and Hy4's routed experts on the tensor cores ([below](#stbl_pf_fast4)) |
| `stblarge serve --prefill exact\|fast` | sets `STBL_PF_FAST` to 0 or 2 for the server; without it the environment decides |
| `stbl_prefill_fast(m, mode)` | the same at run time, between prefills; returns the mode in use, or -1 (`stbl_error` says why) |
| `STBL_PF_FAST_GIB` (default 2) | the arena for a layer's converted weights |
| `STBL_PF_FAST_CHECK=N` | the first N linears also run the fast path into scratch and print how the two outputs differ; the exact outputs are used |

NemoChonk-Nano-95B-A7B-Preview: what each mode does on it and its speeds are in [nemochonk.md](nemochonk.md#stbl_pf_fast).

## Why the exact prefill is slow

The exact kernels reproduce the decode path's arithmetic: every dot product is 32 FMA chains over the values l, l + 32,
... in order and a fixed butterfly of the 32 partial sums, in FP32 on the ordinary cores (`k_pf_strided`, the block trees
of `stbl_pf_tree`). Only the routed experts' MXFP4 products run on the tensor cores, through an integer formulation that
is provably exact (`STBL_PF_XSUM`). On a GB10, one shared expert (5120 to 2304 to 5120) over 16,384 positions:

| Method | Time | Throughput |
|---|---|---|
| cuBLAS FP32 GEMM | 77 ms | 14 TFLOP/s |
| cuBLAS GEMM, BF16 operands, FP32 accumulation and output | 14 ms | 82 TFLOP/s |

(measured with `scripts/cluster/spike/gemm.cu`; at the prefill's sub-chunk of 256 positions the BF16 GEMM gives 56 TFLOP/s). The
exact kernels' whole dense group took about 630 ms a layer for 15,834 positions.

## Why BF16 operands lose nothing for the FP8 linears

- An FP8 weight is an E4M3 value times a power of two (one E8M0 scale per 32 x 32 block). Every such value is a BF16
  value, so the BF16 copy of the weights is exact (`k_pff_fp8_bf16`).
- The model quantizes the input of every FP8 linear to FP8 by its own rule before the product (`stbl_act_quant_fp8`,
  `pf_linear`'s `xq`). Those are BF16 values too, so the BF16 copy of the input is exact.
- The GEMM accumulates in FP32 and writes FP32, which is then rounded to BF16 where the exact path rounds (`round_out`).

So the fast path multiplies the same numbers and adds the same products; only the order of the additions differs. For
`STBL_PF_FAST=2` the BF16 weights are widened to F32 (exact) and the F32 inputs are used as they are, in an FP32 GEMM.

## Measured difference from the exact path

`STBL_PF_FAST_CHECK=40` on a 685-token prompt, 40 FP8 linears of six shapes (512 x 5120 to 32768 x 1280), outputs rounded
to BF16:

- mean |difference| / mean |output|: 1e-11 to 7.7e-7 (typically 2e-7 to 5e-7);
- outputs that differ: under 0.05% in every linear (printed as 0.0%);
- largest single difference: one BF16 step of the output's magnitude (for example 0.0156 at an output of 90.5).

**The generated text can still change.** On the two long-document samples the fast prefill's first generated tokens
differed from the exact run's (from token 0 on one, token 6 on the other; all outputs read as sensible answers). The model
re-quantizes activations to FP8 at many points, which turns a one-step difference into a different code now and then;
the report's Appendix A shows the official implementation differing from itself by a comparable amount when only its
chunking changes. **No quality evaluation of fast against exact prefill has been run**: the evidence here is the
per-linear comparison above, the logits below and a reading of a few outputs.

**Last-position logits** after the 15,834-token prompt of `lbv2-66f39aa7`, fast (`=2`) against exact, on the setup of
[the cluster overview](cluster/README.md#test-setup): largest logit difference 2.3 to 2.5 and KL 6e-3 to 8.5e-2 over the runs (2.45 and 8.5e-2 in the
last run), and the top token at the last position differs (a near-tie). On a 365-token tool-call prompt the first
generated token differed too.

**Another cuBLAS version can change the outputs.** cuBLAS gives bit-for-bit the same results only for the same toolkit
version on GPUs of the same architecture and number of SMs (NVIDIA's cuBLAS documentation); the
exact kernels do not use cuBLAS.

## Result

One machine, context 262,144, `lbv2-66f39aa7` (15,834 tokens), seconds by part (`STBL_PF_TIMING=1`, whose marks
synchronize the stream, so the parts add up to slightly more than an untimed run):

| Part | Exact | Fast (`=2`) |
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

`lbv2-66fcf2f2` (22,435 tokens) went from 91.5 s to 70.5 s with the FP8 and BF16 linears converted and before the grouped
attention output projection was; it was not re-run after.

What is left is mostly not a dense linear: the sparse attention (12.5 s), the routed experts (11.9 s, already on the
tensor cores), and 6.8 s of mHC mixes, RoPE, quantization and conversions around the attention output.

## Changes, by file

| File | Change |
|---|---|
| `stbl/core/pf_fast.cu` (new) | the mode and its arena (`pff_set`, `pff_mode`, `pff_layer`, `pff_take`); `pff_linear`; `pff_grouped_fp8`; `pff_check`; four small conversion kernels |
| `stbl/core/prefill.cu`, `pf_linear` | asks `pff_linear` first; `pff_check` after the exact kernels |
| `stbl/models/deepseek_v41/prefill_dense.cu`, `pf_front` | the grouped `wo_a` product asks `pff_grouped_fp8` first |
| `stbl/core/prefill_pass.cu` | `pff_layer` at each layer (the arena is emptied once the stream is idle); four more timing marks |
| `stbl/core/prefill.h` | `PfState::t2`: the same time by 21 finer parts, printed on a line of its own |
| `stbl/core/engine_api.cu`, `stbl/stbl.h` | `stbl_prefill_fast` |
| `stbl/serve.py` | `--prefill exact\|fast` |
| `stbl/core/pf_fast.cu` (other models) | `pff_bf16`, `pff_wv12`, `pff_f11`, `pff_mx8`; the conversion kernels `k_pff_wv12_f32`, `k_pff_mx8_bf16` |
| `stbl/models/hy_v4_flash/prefill.cu`, `res_copy_pf.cu`, `res2_copy_pf.cu` | `hy_pff`, `hy_pf_bf16`: the BF16 and wv12 products of the layer-wise prefill ask the fast path first |
| `stbl/models/glm5_next/prefill.cu`, `res_copy_pf.cu` | `glm_pf_gemv`: the KDA projections' BF16 products, and the wv12 ones, ask the fast path first |
| `stbl/models/qwen4_exp/prefill_fast.cu` (new), `prefill.cu`, `model.cuh` | the prefill's copies of a sub-chunk's steps, whose products (`qw_pf_lin`, `qw_pf_lin_group`) ask the fast path first; the decode path's functions are unchanged |
| `stbl/core/optlib.h`, `stbl/core/optlib.cu` (new), `stbl/model.cu`, `stbl/prefill.cuh` | cuBLAS as an optional library: found by its header at build time, opened at run time (see Limits); the includes. The Makefile is unchanged |

## `STBL_PF_FAST=4`

The parts a recipe moves onto the tensor cores, on top of mode 3's dense linears:

| Model | Part | How |
|---|---|---|
| DeepSeek-V4.1 | sparse attention (scores and output) | BF16 MMAs, one block a query and 64 heads (`ops/pf_tc.cu`); the query and the rows are BF16 values, the exps rounded to BF16 as the exact kernels round them |
| Hy4 | routed experts (gate_up, down) | one BF16 GEMM an expert on its slot's BF16 weights, the inputs rounded to BF16 (`pf_gather16.cu`) |

Each product is the exact kernels' product; the order of the additions differs, so the outputs are not bit for bit the decode path's. A prompt shorter than 64 positions, and the few new tokens of a turn, go through the decode path in the exact arithmetic: the same text can give slightly different values depending on how it is fed. The other models get mode 3's dense linears.

## Limits

- **cuBLAS is optional.** Nothing is linked: `libstbl.so` depends on the CUDA driver only, as before. If `cublas_v2.h` is
  there at build time, the fast modes are compiled in and `libcublas.so.13` (about 690 MB with `libcublasLt.so.13`) is
  opened with `dlopen` the first time a fast mode is selected, from beside `libstbl.so` or from the system's library path;
  on a machine without it, asking for a fast mode stops with an error that names the library, and with the switch off the
  prefill runs as always. If the header is not
  there (or with `-DSTBL_NO_CUBLAS`) the fast modes are compiled out and `STBL_PF_FAST=1|2` fails the prefill with "this
  build has no fast prefill". Checked both ways: exact prefill bitwise equal to the reference in either build, nothing of
  cuBLAS mapped after loading the library, fast mode bitwise equal to the linked build's.
- **Memory:** the arena (2 GiB by default) and an input buffer are allocated outside the expert cache's accounting, the
  first time a fast mode is used. If the arena cannot be allocated, asking for a fast mode stops with that reason. With
  `STBL_PF_FAST` set when the model loads (`serve.py --prefill fast` sets it), the load keeps the arena plus 1.75 GiB out of
  the expert cache: on a 128 GB DGX Spark the fast prefill took about 2.3 GiB of
  free memory and up to 1.3 GiB of the engine was swapped out without that room. A fast mode switched on later
  (`stbl_prefill_fast`) has no such room unless `STBL_CACHE_RESERVE_GIB` leaves it.
- **Modes:** `STBL_PF_FAST` takes 0, 1 or 2; another value stops the prefill with an error.
- **Models.** DeepSeek-V4.1-Flash sends its FP8 and BF16 linears (`pf_linear`, `pff_grouped_fp8`); Hy4-flash and
  GLM-5.3-Flash their BF16 linears (BF16 or wv12, the wv12 decoded to F32 in the arena); the Qwen recipe its MXFP8
  projections (mode 1 on, as BF16 GEMMs on the exact BF16 values of the weights and of the inputs quantized by the model's
  own rule) and its BF16, F11 and wv12 matrices (mode 2). GLM-5.3-Flash's FP8 linears keep their exact tensor-core GEMM.
- **The routers, the mHC mixes and the direct `stbl_pf_strided` calls** other than `wo_a` still use the exact kernels.
- **A pass of fewer than 32 positions**, a linear whose converted weights do not fit the arena, and FP8 shapes that are
  not multiples of 32 take the exact kernels.
- **Not bit for bit**, by construction; the engine's test scripts that compare prefill with decode token for token will
  reject it.
