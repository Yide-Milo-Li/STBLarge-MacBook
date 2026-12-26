# Fast prefill

`stblarge serve` reads a prompt in one of two ways:

| Option | What it does | Output |
|---|---|---|
| `--prefill exact` (the default) | takes the speedups that leave the output unchanged | each position's values are bit for bit what decoding that position gives |
| `--prefill fast` | also takes the speedups that change the output, and is faster on long prompts | can differ from the default's |

```bash
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214 --prefill fast
```

## Speed

With `--prefill fast` on one DGX Spark, DeepSeek-V4.1-Flash-1214 reads a 15,834-token document at 918 tok/s right after
the start, and a 31,798-token repetitive text at 3,844 tok/s when it reads it a second time.

The default reads the 15,834-token document at 451 tok/s right after the start, and at 514 tok/s when it reads it a second
time.

## What changes in the output

- **DeepSeek-V4.1**: the prompt's matrix products run on the GPU's tensor cores, which add the same terms in another order and
  round some values to BF16. It also leaves terms out: a prompt position can use fewer routed experts, and attends to fewer of the
  indexed positions.
- **Every other model, and DeepSeek-V4.1 on [two machines](cluster/README.md)**: only the dense matrix products go
  through cuBLAS. They add the same terms in another order.

The generated text can therefore differ from the default's. A prompt of fewer than 64 tokens, the few new tokens of a turn, and
every generated token are computed as in the default, so the same text can give slightly different values depending on how it
is fed. On DeepSeek-V4.1 the experts a position keeps also depend on the tokens read with it, so feeding a streamed
request's prompt in pieces (`--prefill-chunk-s`) can change the output too.

## What it costs

- **Decoding after it can be slower.** The reply can be a different text, with its drafts accepted at a different rate.
  Where experts are read from the drive, more of them can be read while the answer is written: the expert cache is smaller,
  and on DeepSeek-V4.1 the prefill reads fewer experts.
- **Memory.** The load keeps 3.75 GiB out of the expert cache. DeepSeek-V4.1 on one machine keeps out 1.80 GiB instead, and
  1 KiB more for each position of `--ctx` (0.06 GiB at the default 65,536).

## When it is refused

- **No cuBLAS.** Fast prefill needs NVIDIA's cuBLAS: `cublas_v2.h` when the engine is built, and `libcublas.so.13` (about 690 MB
  with `libcublasLt.so.13`) beside `libstbl.so` or on the system's library path when it runs. Without either, the server
  stops at the load and says which is missing. The default needs neither.
- **No room at the load.** If its working memory (2 GiB, or 0.05 GiB for DeepSeek-V4.1 on one machine) cannot be allocated, the
  server stops at the load with that reason.
- **An expert cache too small for the prompt.** On DeepSeek-V4.1, GLM-5.3-Flash and some other models, a prefill borrows up to
  a quarter of the expert cache for its buffers, and a request that needs more fails with an error that gives the cache size it
  needs. The default has the same limit. With DeepSeek-V4.1 on one machine the fast prefill's buffers are larger.
