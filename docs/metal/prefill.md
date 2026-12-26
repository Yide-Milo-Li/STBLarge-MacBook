# Layer-wise prefill

By default `stbl_prefill` runs the prompt eight positions at a time through all layers. With `STBL_METAL_LAYER_PREFILL=1` it takes a
longer span of the prompt through one layer, then through the next, and reads each expert of a layer once for all positions of the
span. Tokens, logits and the saved state are those of the default, bit for bit. Prompts of up to eight tokens keep the default.

`STBL_METAL_LAYER_PREFILL_BYTES` is the extra memory a span may take. The default of 64 MiB holds 776 positions. If the budget does
not hold more than eight positions, the prompt runs the default way. The library reads the switches at each call.

- `STBL_METAL_PREFILL_PIPELINE=1` starts the reads of the next group of experts while the GPU works on the current one. It pins two
  groups in the cache in place of one.
- `STBL_METAL_PREFILL_BATCH_SWIGLU=1` packs the activations of one submission into one dispatch.

## What it costs

One prompt of 4,096 tokens on the M5 Pro with 48 GiB, drafts off. It ran with 5,120 slots, more than the engine takes there now, and
before the [shared weight reads](results.md#shared-weight-reads), with which both ways are faster:

| Setting | Prefill, tok/s |
| --- | ---: |
| Default | 41.33 |
| Layer-wise, 64 MiB | 48.46 |
| And the pipeline | 53.31 |
| And the pipeline and one activation | 56.42 |

**The last setting makes the decode that follows slower**, by 7.5% over the first 128 tokens and by 1.4% after that. Larger
budgets do so too: with 128, 192 and 384 MiB the first 128 tokens were 11%, 17% and 21% slower. All of this is off by default. The
pipeline was timed on this one prompt length only.

`stbl_metal_prefill_stats(model, out, count)` writes up to five numbers about the last prompt: spans, positions of a full span, bytes
of the shared buffer, cache slots, and whether the block checks ran in parallel. The first three are zero after a default prefill.

`make -C stbl/metal/engine test-layer-prefill test-prefill-pipeline CKPT=FIXTURE` runs the failure cases on a small converted
checkpoint, and `stbl/metal/tests/decode/test_layer_prefill.py` compares both ways of prefill on a library and a checkpoint.
