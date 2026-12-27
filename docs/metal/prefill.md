# Layer-wise prefill

By default `stbl_prefill` runs the prompt eight positions at a time through all layers. With `STBL_METAL_LAYER_PREFILL=1` it takes a
longer span of the prompt through one layer, then through the next, and reads each expert of a layer once for all positions of the
span. Tokens, logits and the saved state are those of the default, bit for bit. Prompts of up to eight tokens keep the default.

`STBL_METAL_LAYER_PREFILL_BYTES` is the extra memory a span may take. The default of 64 MiB holds 776 positions. If the budget does
not hold more than eight positions, the prompt runs the default way. The library reads the switches at each call.

- `STBL_METAL_PREFILL_PIPELINE=1` starts the reads of the next group of experts while the GPU works on the current one. It pins two
  groups in the cache in place of one.
- `STBL_METAL_PREFILL_BATCH_SWIGLU=1` packs the activations of one submission into one dispatch.
  The default budget then holds 1,080 positions.

## What it costs

The first 4,096 tokens of `lbv2-66f39aa7` on the M5 Pro with 48 GiB, drafts off, 4,096 slots, each setting twice. The numbers are the
means of the two runs. The last two columns are the speed of the first 128 tokens after the prompt and of the 128 after those:

| Setting | Prefill, s | Prefill, tok/s | First 128, tok/s | Next 128, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Default | 95.2 | 43.0 | 17.7 | 18.4 |
| Layer-wise, 64 MiB | 58.5 | 70.0 | 17.2 | 18.4 |
| And the pipeline | 49.7 | 82.4 | 17.3 | 18.6 |
| And the pipeline and one activation | 46.2 | 88.6 | 16.8 | 18.4 |

**All three make the first 128 tokens after the prompt slower**, by 3%, 2% and 5%. After that the difference is within 1%. Larger
budgets cost more there: with 128, 192 and 384 MiB the first 128 tokens were 11%, 17% and 21% slower. Those runs are from an earlier
session with 5,120 slots, before the [shared weight reads](results.md#shared-weight-reads).

All of this is off by default. The table is from one prompt. Longer comparisons on more prompts gave no valid result, because macOS
compressed memory during them.

`stbl_metal_prefill_stats(model, out, count)` writes up to five numbers about the last prompt: spans, positions of a full span, bytes
of the shared buffer, cache slots, and whether the block checks ran in parallel. The first three are zero after a default prefill.

`make -C stbl/metal/engine test-layer-prefill test-prefill-pipeline CKPT=FIXTURE` runs the failure cases on a small converted
checkpoint, and `stbl/metal/tests/decode/test_layer_prefill.py` compares both ways of prefill on a library and a checkpoint.
