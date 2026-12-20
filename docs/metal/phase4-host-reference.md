# Phase 4.1.1 — ordered host reference and host decode for Qwen4

**The host reference decodes whole tokens and agrees with Transformers up to single rounded words.** On Apple M5 Pro it was compared stage by stage with Transformers 5.27.1 on the real checkpoint: 50 positions one token at a time, and 5 positions behind a prompt of 2,047 tokens. Every prediction and every indexer selection matched. The [archive](phase4-m5pro-host-reference.json) holds the per-layer and per-stage results. No CUDA capture exists, and the two forms the engine decodes with have no outside reference on a CPU.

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

`test_dense_ref` checks every operation two ways at the production sizes and at a small shape. The first lays the sums out over threads and lanes as the CUDA kernels do and requires the same bits, including the FP32 values a BF16 output hides. The second computes the plain form in double precision. `test_host_decode` decodes 40 positions of a five-layer model held in memory and recomputes every recorded stage from the stages before it, with its own copy of the sequence state. It also reads the model back from a checkpoint directory, through the stage file and through the tool. Both pass under ASan and UBSan with g++ 13 on Linux and Apple clang on the M5 Pro.

## Comparison with Transformers

`stage_reference.py` hooks the modules of every Transformers layer. The host decode then starts every layer from the Transformers stream, so each layer is measured on its own. A layer position is identical in every recorded stage, or it has a first stage that differs.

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

In layers 2 and 4 the attention differs exactly at the positions that attend to the token whose rows changed. The indexer keeps two groups there. At the positions where it drops that token's group, the layer is identical again. All 27 predictions match and their logits are identical. One selection differs, between two groups of equal score.

### The real checkpoint, one token at a time

50 positions (the 43 prompt IDs and seven greedy IDs of the capture) by 40 layers give 2,000 layer positions.

| First difference | Layer positions | Words differing there: median per layer type, largest | Largest distance in units |
|---|---:|---|---:|
| None: identical in every stage | 312 | | |
| A projection (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `q_proj`, `k_proj`, `v_proj`, `index_qk_proj`) | 406 | 1, at most 3 | 1 |
| An attention output projection | 41 | 1, at most 2 | 1 |
| A gated-residual mix | 95 | 3 to 22, at most 420 of 2,048 | 34 |
| The MoE output, same routes | 22 | 1 to 4, at most 241 of 2,048 | 64 |
| The GDN output before its projection | 856 | 25 to 64, at most 1,156 of 4,096 | 214 |
| The attention before its projection | 205 | 7, at most 662 of 4,096 | 73 |
| Another route set | 63 | | |

A unit is the BF16 spacing of the larger of the two values, at least that of a 64th of the stream's RMS. The largest distances come from words near zero and from positions whose kept state an earlier difference changed. The mix maxima are not traced to one operation: the comparison has no hooks inside the gated residual, and layer 0 has its first difference in a mix at 9 of the 50 positions, against about 4% in the other layers.

The last two stages read kept state. A GDN layer's recurrent state is FP32, and the two sides multiply and add it in different orders from the first position on. They are judged by how much they move:

- At position 0 nothing was kept, so a first difference there must be a rounded word: at most 16 words and 4 units. Six GDN layers have their first difference in the GDN output at position 0, and all six are within it.
- Later each may move at most half of its words at one layer position, and a median of a tenth over all layer positions of its type. The real checkpoint moved at most 28% and a median of at most 3%.

Two mutants of the host reference show that these bounds catch a wrong operation that the forced comparison otherwise hides. Over 16 positions without the GDN decay, layer 0's GDN output differs in 2,846 to 3,718 of its 4,096 words at the first seven positions reported, from position 1. With the sign of the rotary sine flipped, layer 3's attention differs in 2,697 to 3,806 words at the first seven reported, from position 2. Both pass the comparison of `e892d52`, which counted these stages without judging them, because the next layer starts from the forced stream and every prediction stays the same.

All 50 predictions match. Their logits are identical except at position 43, where 99.99% of the words are.

338 layer positions route to another set of experts. Counted as pairs of experts the two sides order differently, 1,560 of the 1,591 lie between experts whose BF16 logits are equal: `torch.topk` on a CPU does not order ties the way the CUDA engine does. The other 31 are at most one unit apart. Every forced layer makes the capture's decisions at 36 or more of the 50 positions.

### Behind a prompt of 2,047 tokens

The indexer attends to every token up to 2,051 and drops its first group at position 2,051. Transformers took the first 2,047 tokens in one forward and the next five one by one. The host decode was forced at all 2,052.

All ten QSA layers selected the same tokens at all five positions, including the group dropped at 2,051. The five predictions match. Their logits are identical except at position 2,049, where 96.9% of the words are. No layer position is identical in every stage, as expected after 2,047 positions of kept state. Every first difference in a projection is 1 or 2 words, one unit away. The GDN output moved a median of 119 and at most 567 of its 4,096 words, the attention a median of 53 and at most 778.

An earlier run forced only the last five positions. Seven of the ten QSA layers then dropped another group at 2,051, because the host decode had built its own key rows over the prompt. That run says nothing about the selection.

### Free running

Without forcing, differences accumulate over 40 layers: in the last layer about 2% of the words match the capture. On the capture's token IDs the host decode in the eager forms predicts the capture's token at 7 of 8 positions. At position 45 it predicts 314 where the capture has 579. The capture's margin there is 1.0 and the largest logit difference 2.30. The Transformers batch capture of Phase 4.0 also predicted 314 at that position.

The engine forms against the same eager capture, with every layer forced: at positions with the same route set, the first nine layers match 62% to 86% of the capture's words. That gap is what the two forms differ by.

## Not covered

- **CUDA.** No capture was requested or received. The recipe is in the [groundwork report](phase4-groundwork.md).
- **The engine forms.** The block-wise attention and the single-rounding expert sum have no outside reference on a CPU. They rest on the host tests.
- **Ties.** Where two experts or two groups score equally, the reference follows the CUDA engine's order. Transformers on a CPU may choose the other, and the layer then differs in most words.
- **Long sequences.** On the real model the two stateful stages differ at most positions once a sequence is a few tokens long. `stage_reference.py` bounds how much they move, which catches an operation that is wrong everywhere but not one that is slightly off. The synthetic model, where rounding is rare, checks them by the order of the differences (its sharp attention can move a whole head for one changed key row, so the share bounds are off there).
- **The mix.** The gated-residual mix is compared at its output only.

## Reproduce

The Transformers side needs torch and a Transformers release with `qwen4_moe`. The measurements used macOS 27.3, Python 3.15, torch 2.15.0, Transformers 5.27.1 and NumPy 2.5.4, offline, at revision `b832278` of a review branch. Its four comparison scripts (`compare_reference.py`, `stage_reference.py`, `test_reference_compare.py`, `summarize_reference.py`) are those of the commit that added the archive. Its host reference is that of `6f952de`; `9fdea19` later split the gated residual into steps for the device comparison.

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/engine test-reference test-reference-sanitize
TOOL=stbl/build/metal/decode/host_decode
export HF_HUB_OFFLINE=1
python3 tests/metal/decode/test_reference_compare.py "$TOOL"
out=$(mktemp -d stbl/build/metal/decode/reference.XXXXXX)
for mode in serial boundary; do
  python3 ref/run_ref_qwen4_moe_cpu.py --ckpt "$CKPT" --mode "$mode" --out "$out/$mode.npz"
done
python3 tests/metal/decode/compare_reference.py --npz "$out/serial.npz" --tool "$TOOL" --ckpt "$CKPT" \
  --work "$out/serial" --report "$out/serial.json"
python3 tests/metal/decode/stage_reference.py --npz "$out/serial.npz" --tool "$TOOL" --ckpt "$CKPT" \
  --work "$out/serial_stage" --report "$out/serial_stage.json"
python3 tests/metal/decode/stage_reference.py --npz "$out/boundary.npz" --prefix 2047 --tool "$TOOL" --ckpt "$CKPT" \
  --work "$out/boundary_stage" --report "$out/boundary_stage.json"
python3 tests/metal/decode/summarize_reference.py --out "$out/archive.json" --revision "$(git rev-parse HEAD)" \
  --compare "$out/serial.json" --stages "$out/serial_stage.json" "$out/boundary_stage.json" \
  --inputs "$out/serial.npz" "$out/boundary.npz"
```

The serial capture takes about 5 minutes and the boundary capture about 5 minutes at 26.5 GB. The host decode takes about 0.25 s a position on eight threads. The stage comparison took 4 minutes for the 50 positions at 28 GB. Behind the prompt it took 12 minutes at 33.7 GB in one run and 17 minutes at 35.4 GB in the next.

`compare_reference.py` compares the streams of a saved capture: free running, forced, and forced in the engine forms. It judges a capture that starts at position 0 and reports one that starts later. The raw reports stay in the measuring checkout's build directory. The archive keeps their SHA-256, the limits the tools judged with, the per-layer and per-stage tables and every decision.
