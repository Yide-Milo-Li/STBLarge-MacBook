# Fast prefill (`--prefill fast`)

This page describes what `stblarge serve --prefill fast` adds on top of the [default prefill](default.md) for **DeepSeek-V4.1-Flash-1214** on a single NVIDIA DGX Spark. The `--prefill fast` option is available on `stblarge serve` only, not `stblarge run`.

```bash
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214 --prefill fast
```

Everything not listed below works the same as in [default.md](default.md), including layer-by-layer execution, pass splitting at 16,384 positions, short prompts under 64 tokens taking the decoding path, next-layer prefetching, and cache eviction order.

> **Other models and two machines.** This page covers DeepSeek-V4.1-Flash-1214 on a single DGX Spark only. On every other model, and on DeepSeek-V4.1 across [two machines](../cluster/README.md), `--prefill fast` sends only the dense matrix products through cuBLAS (different addition order) and keeps 3.75 GiB out of the expert cache.

## How it differs from the default

The default mode already runs expert multiplications on tensor cores when each block's sum is exact. Fast mode adds two groups of changes. Group A computes the same formulas with faster math or lower precision. Group B leaves some terms or rows out.

### A. Same formulas, different math or precision

These changes compute every term, so differences come from addition order or rounding inputs to BF16.

1. **All expert multiplications on tensor cores.** Instead of checking each block and sending wide blocks to regular cores, fast mode runs every expert block on tensor cores and accumulates block sums in FP32.
2. **Other large matrix products on tensor cores.** Eight-bit weights go into tensor cores in 8 bits directly, without converting to 16 bits first. BF16 weights round their inputs to BF16 and run through cuBLAS. The router matrix runs this way too, so an occasional position can select a different expert than in the default mode.
3. **Attention on tensor cores with fused accumulation.** Attention computes scores in BF16 with FP32 accumulation, 32 rows at a time, and accumulates immediately without writing the score matrix back to memory.
4. **Distant-position scoring on 4-bit tensor cores.** Before picking earlier positions to attend to outside the local window, the scorer uses 4-bit tensor-core instructions.
5. **Fused layer-mixing sums.** DeepSeek-V4.1 mixes residual streams between sublayers. Fast mode folds those sums into existing passes, which changes the addition order.
6. **Larger block (2,048 positions) and fewer intermediate conversions.** The attention/routing block increases from 256 positions (default) to 2,048 positions, and intermediate results stay in the format the next step reads to avoid extra conversion passes.

### B. Terms or rows left out

These changes drop work rather than only changing rounding or addition order.

7. **Fewer routed experts per position.** Each position normally selects 6 routed experts. Fast mode always keeps each position's top 2. Of the other 4, a position keeps only the ones that are already being read for this pass, either because another position in the pass put that expert in its top 2 or because a key position uses it. The key positions (the first 32 positions of the whole conversation and the last 32 positions of the whole prompt) always keep all 6 experts. Kept experts keep their original weights; the weights of dropped experts are not redistributed. Because whether an expert is kept depends on the other tokens in the same pass, splitting a streamed request with `--prefill-chunk-s` can also change the output.
8. **Fewer distant positions in attention.** Beyond the local window, the model normally attends to the 512 highest-scoring earlier positions. Fast mode keeps the 256 highest-scoring positions. When at most 256 earlier positions are available, all of them are kept. Decoding still attends to 512 positions.
9. **Always skipping trailing-unreachable rows.** In the default mode, skipping earlier rows from layer 21 onward turns on only when the distinct experts seen so far reach the cache capacity. Fast mode always turns it on. Because fewer rows run, fewer experts are loaded into the pass for step 7, so this change also affects the output.

## What changes in the output

Generated text can differ from the default mode.

Fast mode simplifies only the prefill pass. Prompts shorter than 64 tokens, the few new tokens of a later conversation turn, and every generated token are still computed with the default math. Differences in generated text come from the state that fast prefill leaves behind.

## Cost

- **Decoding after it is slower on DeepSeek-V4.1.** On one DGX Spark, for the same text, decoding is 0.9% slower than after the default prefill (0.2% to 1.6%, 95% range over 16 documents).
- **Extra reserved memory.** DeepSeek-V4.1 on one machine keeps 1.80 GiB out of the expert cache (0.05 GiB workspace plus 1.75 GiB reserved for cuBLAS and input buffers), plus 1 KiB for each position of `--ctx` (0.06 GiB at the default 65,536). On other models and on two machines, it keeps 3.75 GiB out of the expert cache.
- **Larger borrowed prefill buffers.** Like the default, a pass borrows up to one quarter of the expert cache and returns it afterward. Because fast mode uses larger blocks, its buffers are larger.
- **cuBLAS required.** Fast prefill needs NVIDIA's cuBLAS (`cublas_v2.h` at build time, and `libcublas.so.13` with `libcublasLt.so.13` at run time).

## When it is refused

- **No cuBLAS.** Without `libcublas.so.13` (about 690 MB together with `libcublasLt.so.13`) beside `libstbl.so` or on the system library path, the server stops at load and reports what is missing. The default mode needs neither.
- **Not enough memory at load.** If the working memory cannot be allocated, the server stops at load with that reason.
- **Expert cache too small for the prompt.** Same one-quarter limit as [default.md](default.md). Because fast mode's buffers are larger on DeepSeek-V4.1 on one machine, a prompt can hit this limit sooner than in the default mode.
