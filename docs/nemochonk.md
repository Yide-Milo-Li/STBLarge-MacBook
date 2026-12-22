<!-- AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5, at the author's direction; "AI use" below says how. -->
# NemoChonk-Nano-95B-A7B-Preview

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (revision
`734979e`, model_type `mistral_large5`) runs from its Mistral native checkpoint (`params.json`, `tekken.json`,
`consolidated-*.safetensors`) as it is published: no conversion, and no `mistral_common` at run time.

```bash
stblarge run mistralai/NemoChonk-Nano-95B-A7B-Preview     # or: stblarge serve mistralai/NemoChonk-Nano-95B-A7B-Preview
```

Every number below was measured on one GB10 (the DGX Spark's chip), CUDA 13.0, with this checkpoint at revision `734979e`.

## What runs

- Text chat, reasoning (`[THINK]`; `reasoning_effort` low, high (the default) or max), tool calls, and the HTTP API of
  `stblarge serve`. A layer-wise prefill reads each layer's experts once for a whole prompt. The model's MTP draft head
  proposes up to three tokens a forward (on by default; greedy output is the same token for token with it off,
  `STBL_DSPARK=0`).
- Images: PNG, JPEG, GIF or WebP in a user's or a tool's message, through `stblarge serve` and the chat, with the official
  preprocessing and the checkpoint's Pixtral vision tower on the GPU (`pip install -e ".[mistral-images]"`; details and
  limits in [images.md](images.md#nemochonk-nano)).
- `--parallel` is not supported: `stblarge serve` stops at start when it is above 1, and says why.
- Speed, greedy, on the 13 samples of the README's speed chart (reasoning effort high): 34.7 tok/s of decode on average
  with the draft head, and 349 tok/s of prefill over all the samples' prompts (about 500 tok/s on the 16K and 22K-token
  prompts). Without the draft head, decode was 23.1 tok/s on the same samples with an earlier build; the draft head was
  1.06x to 1.82x faster a sample, never slower.
- Prefill is exact by default: each position's values are bit for bit what decoding it gives (the routed experts run on
  the tensor cores through exact integer sums). `STBL_PF_FAST` trades that for speed ([below](#stbl_pf_fast)).

## Weights

Used as published, with one exception to CONTRIBUTING.md's "same weights": the trunk weights that carry a `qscale_weight`
(attention wq / wk / wv / wo, indexer `wq_b`, dense FFN and shared expert, about 1.2B parameters) are stored in BF16 with a
per-block scale, and the official implementation (Mistral's vLLM fork) rounds them to FP8 (e4m3) with that scale at load
and quantizes their inputs to MXFP8. The engine does the same, so that its output follows the official one. The routed
experts (MXFP4) and every other weight keep their published bits.

## Checked against

- A PyTorch transcription of the official implementation (`ref/run_ref_nemochonk.py`): within the spread that reference
  shows between its own two ways of running, also past 2048 positions, where the DSA indexer starts to choose.
- The official implementation itself (Mistral's vLLM fork, run on the same machine): within that fork's own run-to-run
  spread. Images too: the preprocessing's pixels bit for bit the official ones, and the output through serve within the
  official implementation's own run-to-run spread.

## Everyday settings

| Setting | What it does | Cost |
|---|---|---|
| `STBL_URING=0 STBL_CALIB=0` | For a container whose seccomp profile blocks io_uring: `STBL_URING=0` reads without io_uring, `STBL_CALIB=0` skips the start-up read calibration (which uses it). | Every number in this file was measured with these two set (the test machine's container blocks io_uring). |
| `STBL_DSPARK=0` | Turns the MTP draft head off (`stblarge run`, `serve` and `scripts/bench_suite.py` load it by default). | Decode 23.1 tok/s on average on the 13 speed samples (an earlier build, without the head), against 34.7 with it; greedy output the same token for token. Saves the head's memory (one layer). |
| `STBL_MTP_DRAFTS=N` | Drafts proposed per verify step, 1 to 7 (default 3, as the official `num_speculative_tokens`). | The speeds in this file are with the default, 3. |
| `STBL_PF_FAST=1\|2\|3\|4`, `stblarge serve --prefill fast` (mode 2) | The fast prefill ([below](#stbl_pf_fast)). Off by default. | Output no longer bit for bit the exact path's. |

## `STBL_PF_FAST`

The opt-in fast prefill ([cluster/06-fast-dense-prefill.md](cluster/06-fast-dense-prefill.md)), on this model's
layer-wise prefill:

| Mode | What goes through cuBLAS GEMMs on the tensor cores |
|---|---|
| 1 | The MXFP8 trunk weights (attention wq / wk / wv / wo, indexer wq_b, dense FFN and shared expert w1 / w2, and the draft head's mtp_linear): their served values (exact in BF16) as a BF16 GEMM, their inputs MXFP8-quantized by the model's own rule. |
| 2 | Also the BF16 matrices (GDP in-proj and wo, latent down / up, indexer wk / weights_proj) as FP32 GEMMs on the weights widened to FP32. |
| 3, 4 | Those as BF16 GEMMs (their inputs are BF16 values). Mode 4 is mode 3 here: the routed experts are already on the tensor cores in the exact path. |

- A pass of fewer than 32 positions (a short prompt, a turn's few new tokens) and a weight that the arena
  (`STBL_PF_FAST_GIB`) cannot hold take the exact kernels. The attention, the DSA indexer and the routed experts always
  keep their exact kernels.
- Speed with the draft head on: 16K positions in 15.5 s in mode 3 (1,031 tok/s) against 30.3 s exact (526 tok/s); 8K
  positions 8.0 s against 15.7 s; 2K positions 2.2 s against 4.1 s. Modes 1 and 2 lie between (measured before the draft
  head's prompt pass was made faster: 520 and 590 tok/s at 16K against 450 exact).
- The output then can differ from the exact path, first at near ties.
- `STBL_PF_FAST_CHECK=N`: the first N products also run the fast path into scratch, and a line says how the two outputs
  differ; the exact outputs are used.

## For checks only

These keep every output bit for bit the same as the default, unless the row says otherwise. They exist to compare paths
and are slower.

| Setting | What it does |
|---|---|
| `STBL_ML5_PF_XTC=0\|1\|2` | The exact prefill's routed experts on the tensor cores (exact integer sums, `kernels_ml5_xtc.cu`): 1 (default) when a batch has 12 pairs or more an expert on average, 0 never, 2 always, with a line a batch comparing them with the CUDA-core kernel. |
| `STBL_ML5_PF_X=0` | The prefill's routed experts with the decode path's kernel (8 columns a matrix). |
| `STBL_ML5_PF_G=0` | The prefill's resident matrices with strided kernels, 8 columns a launch. |
| `STBL_ML5_MTP_PF=0` | The draft head's prompt pass the old way: every layer step over the prompt in rows of 8, as a decode flush (about 5 s more at 16K positions). |
| `STBL_PREFILL_LAYERWISE=0` | The shared switch: prompts as forwards of 8 positions instead of the layer-wise prefill (same values, far slower). |
| `STBL_ML5_MTP_INDUCTOR=1` | The draft head's norms in the form the official fork's compiled (Inductor) graph rounds them. The drafts can change; the greedy output does not. |
| `STBL_ML5_DUMP=FILE` | Each block's residual streams of position 0 to FILE, in one-position forwards; CUDA graphs off. |
| `STBL_ML5_MTP_TRACE=FILE` | Every draft-head row to FILE; the prompt pass then takes the 8-row path. |

## Images

- `pip install -e ".[mistral-images]"` adds Pillow and OpenCV (`opencv-python-headless`), the official processor's libraries.
- `STBL_IMAGE_BACKEND` is checked (another value than `torchvision` or `pil` is an error) but changes nothing here: the
  official processor has one path.
- The vision tower (3.11 GiB of weights) opens on the first image, about 7 s through `stblarge serve`; free memory drops
  about 3.3 GiB. Encoding takes 65 ms at 448 x 448 and 1.11 s at 1540 x 1540 (311 MiB of workspace).

## Licenses and sources

- The model is under Mistral's own license, the Mistral 5 Ecosystem Open-Weight License (a copy, with the model's
  `params.json`, in `stbl/testdata/NemoChonk-Nano-95B-A7B-Preview/`). Its section 2: an organization whose revenue exceeds
  US$1 billion over 12 months, or one that operates a "Model as a Service" business (giving third parties access to the
  model in a way that lets them exercise meaningful control over the inputs or parameters, for instance through an API),
  must enter into a separate commercial license with Mistral before using the model for any purpose. Section 2 leaves out
  end-user products with the model's capabilities embedded only within specific features and the mere relaying of
  requests to models hosted by others; section 3, temporary internal testing that makes the model available to no third
  party. The license text decides; this is a summary.
- Sources this port follows (Apache License 2.0, text in `stbl/models/mistral_large5/LICENSE-Apache-2.0.txt`; neither has a NOTICE file):
  mistral_common (github.com/mistralai/mistral-common, Mistral AI), from which `stbl/tekken.py` and
  `stbl/models/mistral_large5/chat.py` are rewritten; Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @
  16916ca, Copyright contributors to the vLLM project), whose `MistralLarge5ForCausalLM` arithmetic `ref/run_ref_nemochonk.py`
  and the recipe follow, whose parsers `stbl/models/mistral_large5/tools.py` follows, and whose Pixtral arithmetic the
  vision tower (`vision.h`, `kernels_vision.cu`, `vision_tower.cpp`) follows; `stbl/models/mistral_large5/vision_pre.py`
  follows both. Each of those files says so at its top; they are distributed under AGPL-3.0 with the rest of the repository.

## AI use

Written following the American Physical Society's policy on the appropriate use of AI tools (tool and version, how it
assisted, how its output was directed and verified). An AI tool is not an author: the author of the commits is accountable
for this work.

- **Tool and version:** Claude Code (Anthropic), command-line agent, with the model Claude Opus 5.5 (`claude-opus-5-5`),
  in December 2026. Its subagents ran the same model.
- **How it assisted:** it wrote the code and text of this port: the new files, the hooks in shared files, the tests, this file and the commit
  messages. That includes code
  generation and debugging that affect results: the CUDA kernels, the layer-wise prefill, the MXFP8 weight storage, the
  tokenizer and the chat encoding. It also read the official implementation (Mistral's vLLM fork) and wrote its arithmetic
  out in PyTorch (`ref/run_ref_nemochonk.py`).
- **How it was directed:** the author set the scope and made the decisions: text only first, the MTP draft head after the trunk, in stages, then images;
  verification on the author's machine with the downloaded weights; MXFP8 trunk weights rounded as the official
  implementation does (an exception to CONTRIBUTING.md's "same weights", see [Weights](#weights)); the layer-wise prefill and positions past 2048
  before the FP8 weight storage; norms rounded as the official implementation's served kernels round them; a layout that keeps the changes to shared files to short hooks.
- **How the output was verified:** by runs on the machine, not by proof. The tokenizer matched mistral_common on about 14M
  tokens and the chat encoding on 28 cases. The engine matched the PyTorch reference within the reference's own spread
  (first difference at a near tie; max |Δlogit| 2.51 and KL 2.0e-2 at 64 tokens; all 12 tokens the same past 2048
  positions). The layer-wise prefill and the FP8 weight storage gave bit-identical token ids and logits to the paths they
  replace. The tests listed in CONTRIBUTING.md pass. Those that fail when run as root were run under a non-root
  account and pass, except `test_cli_run`'s locked-memory check, which needs a hard `RLIMIT_MEMLOCK` above 64 MiB (the
  test machine's container allows 8 MiB) and fails there on main too. The reference is itself a transcription by the same tool, checked against the official source by reading.
  The official implementation (Mistral's vLLM fork with the one sm_121 dispatch patch of tonyd2wild's DGX Spark recipe,
  Apache-2.0) was later run on the same machine: the engine's top-20 logprobs differ from it by as much as two of its own
  runs differ from each other (mean about 0.2). With the MTP draft head on, greedy output equals the output without it on
  the 13 speed samples at full length, rollback and session state are byte-identical to runs that never drafted, and the
  engine's drafts match the reference MTP head given the same inputs (argmax 99-100%). Images: the preprocessing's BF16
  pixels and token layouts match the fork's on 665 generated images; the vision tower's stages differ from the fork's by
  about as much as the fork's own two attention backends differ; end to end through serve on six image cases, 4 of 6
  have no differing token in 64 and top-1 agrees on 238 of 240, against 2 of 6 and 183 of 187 for the fork's rerun of
  itself. Later trunk numbers after the norm
  change: max |Δlogit| 1.42, KL 1.12e-2 at 64 tokens against the stepwise reference; 2.00, 1.36e-2 past 2048 positions.
