# Phase 4.1.1 — ordered host reference and host decode for Qwen4

**The host reference decodes whole tokens and agrees with Transformers up to single rounded words.** On Apple M5 Pro it was compared stage by stage with Transformers 5.27.1 on the real checkpoint: 50 positions one token at a time, 5 positions behind a prompt of 2,047 tokens, and 8 positions inside that prompt. Every prediction and every indexer selection matched. The [archive](phase4-m5pro-host-reference.json) holds the per-layer and per-stage results. No CUDA capture exists, and the two forms the engine decodes with have no outside reference on a CPU.

## What was added

| File | Content |
|---|---|
| [`dense_ref.h`](../../stbl/models/qwen4_moe/metal/reference/dense_ref.h) | The gated residual, Gated DeltaNet, QSA with its indexer and the n-gram update, one position at a time |
| [`host_decode.h`](../../stbl/models/qwen4_moe/metal/reference/host_decode.h) | A decode that keeps a sequence's state, built from those and the existing GEMV, MoE and route references |
| [`host_decode.cpp`](../../tests/metal/decode/host_decode.cpp) | A tool that runs it over a checkpoint directory and writes every stage to a file |
| [`compare_reference.py`](../../tests/metal/decode/compare_reference.py), [`stage_reference.py`](../../tests/metal/decode/stage_reference.py) | Comparisons with Transformers by stream and by stage |

Each operation keeps the order and the rounding points of the CUDA engine's BF16 path (`stbl/models/qwen4_exp/kernels_*.cu` with the `kQwRoundHf` table). Where CUDA runs a tensor-core MMA the reference runs one FMA chain in the same element order. `exp`, `exp2`, `log1p`, `rsqrt`, `cos` and `sin` are the exact value rounded once. The comments in `dense_ref.h` give every sum order.

The product of two BF16 values is exact in FP32. Wherever both factors are BF16 words, a fused and a separate multiply-add give the same bits. This covers every GEMV, the attention scores and both convolutions.

The decode reads the checkpoint's BF16 tensors through a memory mapping and no converted store. `model_shape` keeps the sizes of Qwen4-35B-A3B for the engine. `config_shape` reads the same configuration at any size, for small test models.

## Two forms of two operations

A Transformers capture on a CPU runs the eager experts and the eager attention. The engine follows the forms Transformers defaults to on a GPU. They round at different points:

| Operation | Engine form | Eager form |
|---|---|---|
| Routed experts | Weighted outputs summed in FP32, one rounding | Added one by one into a BF16 sum, by ascending expert |
| QSA attention | Key blocks of 128, FP32 output between blocks | BF16 logits, one FP32 softmax, BF16 probabilities |

`DecodeForms` selects them, and the tool's `--eager` sets both. The comparisons below use the eager forms. The engine forms are checked by the host tests only, against the CUDA kernels' layout and the CUDA engine's own host-buildable attention header.

## Host tests

```sh
make -C stbl/metal/engine test-reference test-reference-sanitize
```

`test_dense_ref` checks every operation two ways at the production sizes and at a small shape. The first lays the sums out over threads and lanes as the CUDA kernels do and requires the same bits, including the FP32 values a BF16 output hides. The second computes the plain form in double precision. `test_host_decode` decodes 40 positions of a five-layer model held in memory and recomputes every recorded stage from the stages before it, with its own copy of the sequence state. It also reads the model back from a checkpoint directory, through the stage file and through the tool, and checks the tool's partial forcing (`--force-layers`), its `--at` positions and the line that says which positions it forced. Both pass under ASan and UBSan with g++ 13 on Linux and Apple clang on the M5 Pro.

## Comparison with Transformers

`stage_reference.py` hooks the modules of every Transformers layer, including the steps inside the gated residual and the shared expert. The host decode then starts every layer from the Transformers stream, so each layer is measured on its own. A layer position is identical in every recorded stage, or it has a first stage that differs.

### What rounding does

The two implementations add in different orders. About 2 of 100,000 projection outputs round to the neighbouring BF16 word. One such word spreads. The dense projections after it move every output a little and some of them across a rounding boundary. The layer also keeps it: the GDN state and the key and value rows carry it to later positions.

The five-layer synthetic model shows the mechanism, because rounding is rare at its size:

| Layer | Type | First differences in 27 positions |
|---|---|---|
| 0 | GDN | One, in the attention output: 1 word, 1 unit |
| 1 | GDN with n-gram update | One, in a projection: 1 word, 1 unit |
| 2 | QSA | A mix at position 7 (5 words), then the attention at 10 later positions and one projection word |
| 3 | GDN | One, in the attention output: 1 word, 1 unit |
| 4 | QSA | A mix at position 2 (7 words), then the attention at 16 later positions |

In layers 2 and 4 the attention differs exactly at the positions that attend to the token whose rows changed. The indexer keeps two groups there. At the positions where it drops that token's group, the layer is identical again. All 27 predictions match and their logits are identical. One selection differs, between two groups of equal score. The table is from the comparison before it recorded the steps inside a mix, so it names a mix by its output.

### The real checkpoint, one token at a time

50 positions (the 43 prompt IDs and seven greedy IDs of the capture) by 40 layers give 2,000 layer positions.

| First difference | Layer positions | Words differing there: median per layer type, largest | Largest distance in units |
|---|---:|---|---:|
| None: identical in every stage | 209 | | |
| A projection (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `q_proj`, `k_proj`, `v_proj`, `index_qk_proj`) | 353 | 1, at most 3 | 1 |
| An attention output projection | 36 | 1 | 1 |
| A mix's norm | 108 | 1, at most 5 of 8,192 | 1, and 3 in the layer with the n-gram update |
| A mix's low-rank projection down | 6 | 1 of 256 | 1 |
| A mix's low-rank projection up | 298 | 1, at most 2 of 8,192 | 1 |
| A projection of the shared expert | 15 | 1, at most 2 | 1 |
| The routed experts' sum, same routes | 14 | 1 to 12, at most 273 of 2,048 | 48 |
| The GDN output before its projection | 731 | 26 to 62, at most 1,057 of 4,096 | 214 |
| The attention before its projection | 176 | 8, at most 662 of 4,096 | 73 |
| Another route set | 54 | | |

A unit is the BF16 spacing of the larger of the two values, at least that of a 64th of the stream's RMS. The largest distances come from words near zero and from positions whose kept state an earlier difference changed.

Inside a gated residual every first difference is a few rounded words of the norm or of a low-rank projection. No layer position has its first difference in the low-rank activation, the mix, the injection weights, the shared expert's activation or gate, or the MoE's final sum. An earlier comparison recorded a mix at its output only. It counted 95 first differences there, of up to 420 words, and 312 identical layer positions.

The routed experts' sum is the one stage outside the kept state whose first differences run to many words. Transformers runs the experts in a loop inside one module, so no hook separates an expert's projections from the weighting and the BF16 sum.

Layer 0 reads the token's embedding alone. Its norm is the first difference at 9 of the 50 positions, against 4.3% in the other layers. That rate is not explained. Each of the nine is at most 5 words, one unit away. Five tokens occur at more than one of the 50 positions, and each side gives each of them the same words in every step of layer 0's mix at each occurrence. The comparison fails otherwise.

The last two stages read kept state. A GDN layer's recurrent state is FP32, and the two sides multiply and add it in different orders from the first position on. They are judged by how much they move:

- At position 0 nothing was kept, so a first difference there must be a rounded word: at most 16 words and 4 units. Five GDN layers have their first difference in the GDN output at position 0, and all five are within it.
- Later each may move at most half of its words at one layer position, and a median of a tenth over all layer positions of its type. The real checkpoint moved at most 26% and a median of at most 1.5%.

Two mutants of the host reference show that these bounds catch a wrong operation that the forced comparison otherwise hides. Over 16 positions without the GDN decay, layer 0's GDN output differs in 2,846 to 3,718 of its 4,096 words at the first seven positions reported, from position 1. With the sign of the rotary sine flipped, layer 3's attention differs in 2,697 to 3,806 words at the first seven reported, from position 2. Both pass the comparison of `e892d52` ([before the rebase](revisions.md)), which counted these stages without judging them, because the next layer starts from the forced stream and every prediction stays the same.

A third mutant does the same for the steps inside a mix. With the low-rank activation's input scaled by 0.5 in place of 0.25, 611 of the 640 layer positions over 16 positions have their first difference in the activation, in all 256 words, and the comparison fails. The other 29 differ first in the norm before it.

All 50 predictions match. Their logits are identical except at position 43, where 99.99% of the words are.

338 layer positions route to another set of experts. Counted as pairs of experts the two sides order differently, 1,560 of the 1,591 lie between experts whose BF16 logits are equal: `torch.topk` on a CPU does not order ties the way the CUDA engine does. The other 31 are at most one unit apart. Every forced layer makes the capture's decisions at 36 or more of the 50 positions.

### Behind a prompt of 2,047 tokens

The indexer attends to every token up to 2,051 and drops its first group at position 2,051. Transformers took the first 2,047 tokens in one forward and the next five one by one. The host decode was forced at all 2,052.

All ten QSA layers selected the same tokens at all five positions, including the group dropped at 2,051. The five predictions match. Their logits are identical except at position 2,049, where 96.9% of the words are. No layer position is identical in every stage, as expected after 2,047 positions of kept state. Every first difference in a projection is 1 or 2 words, one unit away. Every first difference in a step of a mix is 1 or 2 words as well. The GDN output moved a median of 116 and at most 567 of its 4,096 words, the attention a median of 53 and at most 778.

An earlier run forced only the last five positions. Seven of the ten QSA layers then dropped another group at 2,051, because the host decode had built its own key rows over the prompt. That run says nothing about the selection.

`--prefix-sample 8` also compares eight positions inside the prompt (0, 292, 585, 877, 1,169, 1,461, 1,754 and 2,046), which Transformers computed in its one forward: 320 layer positions. Seven are identical in every stage, all at position 0. Every first difference in a projection or in a step of a mix is 1 or 2 words, at most one unit away. The ten QSA layers selected the same tokens at all eight positions, and the prediction at 2,046 matches with identical logits. 69 layer positions route to another set. The GDN output moved a median of 129 and at most 643 of its 4,096 words, the attention a median of 59 and at most 299. Inside a prompt Transformers computes the GDN by chunks and the attention for all positions at once, so these two stages are counted there and not judged by their share. The archive does not list the eight positions.

### Free running

Without forcing, differences accumulate over 40 layers: in the last layer about 2% of the words match the capture. On the capture's token IDs the host decode in the eager forms predicts the capture's token at 7 of 8 positions. At position 45 it predicts 314 where the capture has 579. The capture's margin there is 1.0 and the largest logit difference 2.30. The Transformers batch capture of Phase 4.0 also predicted 314 at that position.

The free run leaves the capture at the first layer position. At position 0, layer 0 picks another expert where the two sides order equal or neighbouring logits differently, and 26% of that layer's output words stay within one unit. In the last layer 1% to 27% of the words are within one unit, depending on the position.

`compare_reference.py --trace` narrows the changed prediction down by taking part of the run from the capture and bisecting, in 11 probes. Layers count from 0.

- With every layer forced before position 12 the host decode still predicts 314. Forced through position 12 it predicts 579.
- From position 12 on, forcing the inputs of layers 1 to 10 still gives 314. Forcing the input of layer 11 as well gives 579.

So the change needs no difference before position 12 and none below layer 10. It needs what layer 10 computes from the capture's stream from position 12 on, and it needs position 12. Layer 10 is a GDN layer. At position 12 its first difference from the capture is the GDN output before its projection, the stage that reads the FP32 state, and the stage comparison found it within its bounds there. The remaining 29 layers and 33 positions carry that difference to a margin of 1.0. The bisection assumes that forcing more never brings the change back, and the 11 probes agree with that.

The engine forms against the same eager capture, with every layer forced: at positions with the same route set, the first nine layers match 62% to 86% of the capture's words. That gap is what the two forms differ by.

## Not covered

- **CUDA.** No capture was requested or received. The recipe is in the [groundwork report](phase4-groundwork.md).
- **The engine forms.** The block-wise attention and the single-rounding expert sum have no outside reference on a CPU. They rest on the host tests.
- **Ties.** Where two experts or two groups score equally, the reference follows the CUDA engine's order. Transformers on a CPU may choose the other, and the layer then differs in most words.
- **Long sequences.** On the real model the two stateful stages differ at most positions once a sequence is a few tokens long. `stage_reference.py` bounds how much they move, which catches an operation that is wrong everywhere but not one that is slightly off. The synthetic model, where rounding is rare, checks them by the order of the differences (its sharp attention can move a whole head for one changed key row, so the share bounds are off there).
- **Inside the routed experts.** The experts' sum is compared as a whole. With the same routes it differed first at 14 layer positions, in up to 273 words.
- **The norm after the n-gram embedding.** In the layer with the n-gram update the first mix's norm differs by up to 3 units in 2 words, at 4 layer positions. It reads the stream after the n-gram embedding is added, which the comparison does not record, so the 3 units are not traced further.
- **Layer 0's norm.** It is the first difference more often than in the other layers, and the rate is not explained.
- **Inside the prompt.** The two stateful stages are counted there and not judged.

## Reproduce

The Transformers side needs torch and a Transformers release with `qwen4_moe`. The measurements used macOS 27.3, Python 3.15, torch 2.15.0, Transformers 5.27.1 and NumPy 2.5.4, offline, at revision `8e1aeec` of a review branch ([before the rebase](revisions.md)). Its tool and its four comparison scripts (`compare_reference.py`, `stage_reference.py`, `test_reference_compare.py`, `summarize_reference.py`) are those of the commit before the one that added this archive. Its host reference lacks two later changes, `8eeec68` and `7430078`, which split the QSA reference and the n-gram update into steps for the device comparison. The host tests pass with them; the comparison with Transformers was not run again.

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/engine test-reference test-reference-sanitize
TOOL=stbl/build/metal/decode/host_decode
export HF_HUB_OFFLINE=1
make -C stbl/metal/engine test-reference-compare
out=$(mktemp -d stbl/build/metal/decode/reference.XXXXXX)
for mode in serial boundary; do
  python3 ref/run_ref_qwen4_moe_cpu.py --ckpt "$CKPT" --mode "$mode" --out "$out/$mode.npz"
done
python3 tests/metal/decode/compare_reference.py --npz "$out/serial.npz" --tool "$TOOL" --ckpt "$CKPT" \
  --work "$out/serial" --trace --report "$out/serial.json"
python3 tests/metal/decode/stage_reference.py --npz "$out/serial.npz" --tool "$TOOL" --ckpt "$CKPT" \
  --work "$out/serial_stage" --report "$out/serial_stage.json"
python3 tests/metal/decode/stage_reference.py --npz "$out/boundary.npz" --prefix 2047 --prefix-sample 8 --tool "$TOOL" --ckpt "$CKPT" \
  --work "$out/boundary_stage" --report "$out/boundary_stage.json"
python3 tests/metal/decode/summarize_reference.py --out "$out/archive.json" --revision "$(git rev-parse HEAD)" \
  --compare "$out/serial.json" --stages "$out/serial_stage.json" "$out/boundary_stage.json" \
  --inputs "$out/serial.npz" "$out/boundary.npz"
```

The serial capture takes about 5 minutes and the boundary capture about 5 minutes at 26.5 GB. The host decode takes about 0.25 s a position on eight threads. The capture comparison with its trace took 4 minutes at 27 GB. The stage comparison took 4 minutes for the 50 positions at 28 GB. Behind the prompt, with the eight positions inside it, it took 18 minutes at 37.3 GB.

`compare_reference.py` compares the streams of a saved capture: free running, forced, and forced in the engine forms. It judges a capture that starts at position 0 and reports one that starts later. The raw reports stay in the measuring checkout's build directory. The archive keeps their SHA-256, the limits the tools judged with, the per-layer and per-stage tables, every decision, where each run departs and the trace.
