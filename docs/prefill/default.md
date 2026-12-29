# Default prefill (`--prefill exact`)

This page describes how `stblarge serve` reads a prompt by default (the same as passing `--prefill exact`) for **DeepSeek-V4.1-Flash-1214** on a single NVIDIA DGX Spark.

| Option | What it does | Output |
|---|---|---|
| `--prefill exact` (the default) | uses speedups that keep the output unchanged | each position matches decoding that position bit for bit |
| `--prefill fast` | uses further speedups that can change the output ([fast.md](fast.md)) | can differ from the default |

The default keeps the output identical to decoding the prompt token by token, including the saved state left for generation. It does use the GPU's tensor cores, but only for expert multiplications where the block sum stays exact.

## How it works

### 1. Layer by layer, not token by token

During generation, one token runs through every layer before the next token starts. During prefill, every position in the current pass runs through layer 1 first, then through layer 2, and so on.

Because the routed experts live on the SSD and do not all fit in memory, running layer by layer lets each expert be read once for all positions in the pass that select it. Running many positions together also keeps the GPU busier.

### 2. Attention first, then experts

Within each layer, the pass runs attention, the shared expert, and routing in blocks of 256 positions. Routing picks experts on the CPU while the GPU keeps working on the next block.

After the whole pass is routed, positions are grouped by the expert they selected so each expert runs once for its group. Experts already in the cache run first while missing experts are still being read from the SSD.

### 3. Pass length and short prompts

One pass processes at most 16,384 positions. Longer prompts run as a sequence of passes. A prompt (or a new turn in a conversation) with fewer than 64 tokens skips the prefill path and goes through the decoding path instead, 8 positions at a time.

Each pass borrows temporary working memory from the expert cache and returns it when the pass ends. The server can borrow up to one quarter of the cache.

Note that `--prefill-chunk-s` is separate. On streamed requests, it breaks a long prompt into smaller pieces so a disconnected client stops sooner. It defaults to 0 (off). With the default prefill, splitting a prompt with `--prefill-chunk-s` produces the same output.

### 4. Skipping rows that nothing later reads

Two kinds of rows are skipped without changing the output.

- **Last layer.** Only the final position is needed to generate the next token, so the last layer computes experts and the output projection only for that position. Experts used by up to the last 64 positions are still read into the cache so decoding starts warmer. This is always on.
- **Later layers (from layer 21 onward).** Each layer from layer 21 onward only needs a trailing slice of the pass for later layers to reach the final position, from 2,477 rows at layer 21 down by 127 rows per layer to 191 rows at the last layer. Earlier rows are skipped only when the prompt has already used at least as many distinct experts as the cache holds before reaching layer 21. When all experts used so far fit in the cache, every row is computed instead so those experts stay in the cache for decoding.

### 5. Priority reads and prefetching the next layer

For passes of at least 512 positions, the engine runs the next layer's router weights on the current layer's activations to predict which experts the next layer will use, ordered by how many positions want each expert.

Reads use Linux `io_uring` with at most 6 experts in flight at once. Demand reads for the current layer go ahead of predicted reads, and predicted reads can use at most half the in-flight slots. If a predicted expert is actually selected, it moves to the demand queue. If it is not selected and has not started reading, it is canceled. Prediction changes only read order, never which experts run.

### 6. Cache eviction order

When the expert cache is full, the engine prefers empty slots first, then evicts from layers that have already finished. It evicts experts used by neither this prompt nor decoding since the previous prefill first, then experts used only by this prompt, and last the experts used by decoding since the previous prefill or by the end of the prompt. Within each group, less-used experts leave first. Experts needed by the current layer or the next layer are protected.

Experts read during prefill stay in the cache for decoding.

### 7. Exact tensor-core sums for experts

Tensor cores are fast matrix-multiplication units whose addition order is fixed by hardware. In floating point, changing addition order can change rounding in the last bits.

In the default mode, only the routed-expert multiplications run on tensor cores, and only where the sum cannot lose precision. The weights are 4-bit and the quantized activations are 8-bit, grouped into blocks of 32 terms. Before multiplying a block, the engine bounds the largest magnitude its sum can reach from the activations. If the intermediate sums stay exact without rounding, addition order cannot change the answer, and the block runs on tensor cores. Blocks outside that bound run on regular cores using the decoding summation tree. Groups where no expert is used by more than 16 positions also run on regular cores with the same result.

On a DGX Spark, this path matched the exact summation tree on the tested blocks.

### 8. Batched dense math and attention with the same addition order

Other matrix multiplications and attention run across many positions together while preserving the same addition order as decoding. Weights and inputs are staged in on-chip memory ahead of use, and adjacent pairs of positions share reads of common attention rows.

### 9. Fewer memory passes and deduplicated Engram reads

Small adjacent operations are fused to cut extra memory reads and writes. The Engram lookup tables live on the SSD; duplicate rows within a prompt are read only once, using multiple reader threads.

## Output

Every position's values match what the decoding path produces for that position bit for bit, and the saved conversation state matches as well.

## When a request fails

- **Expert cache too small for the prompt.** A prefill pass can borrow up to one quarter of the expert cache for temporary buffers. A request that needs more fails with an error reporting the cache size required. The default and `--prefill fast` share this limit.
