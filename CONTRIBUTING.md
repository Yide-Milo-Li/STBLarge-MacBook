# Contributing

Thanks for your interest in contributing to STBLarge! Bug fixes, new models, support for other hardware, and documentation improvements are all very welcome. If you are unsure about a bigger idea, feel free to open an issue first to talk about it.

The engine is worth using only if its output and its measured speed can be trusted, on any machine and for any supported model. To keep that true, every change follows a few ground rules by default.

**The output and the speed**

- **Same output.** This rule is for quality. The engine makes a model faster without lowering the quality of what it writes, and the way to be sure of that is that the output does not change. For a supported model, a change does not alter the tokens that `main` produces with the default settings. The output is not token-identical to that of the official implementation. A new model is compared with its official implementation, and with how much the official implementation differs from itself, as Section 5.6 of the [technical report](docs/STBLarge-technical-report.pdf) describes.
- **Fixes that change the output.** A fix that brings a model's output closer to its official implementation is the one change that can alter the tokens of `main`, and it can change an existing kernel. Please open an issue first, and paste the comparison with the official implementation before and after the fix.
- **Same weights.** The weights that compute the output keep the exact bits of the released weights. They can be repacked, but not quantized or tuned.
- **Not slower.** No supported model gets slower by more than the short check below can detect.
- **Same measurement.** The speed check stays as it is. That covers the 13 samples, their lengths, the cold start, what is timed, and how the average is taken. To propose a change to it, please open an issue.
- **No tuning on the 13 samples.** Do not use them to choose or tune a number in the code. Use the prompts in `scripts/prompts_train.json` for that.

**Any machine, any model**

- **No machine-specific numbers.** A constant tuned on one machine is scaled by what the engine measures when it loads, or its comment says which machine it was tuned on. Sizes and switches come from the checkpoint, its config, or what the engine measures on the machine when it loads. Nothing needs root. Support for other machines is welcome. See [Changes for other hardware](#changes-for-other-hardware) below.
- **Model-specific code stays with its model.** A new model goes in its own directory under `stbl/models/`. New code and C functions that serve only one model go there too, with names that say which model they serve, not in shared directories such as `stbl/core/`. Layer counts, expert counts, and sizes come from the model's config.
- **Existing kernels stay as they are.** A change that adds a model or an optional feature leaves the existing kernels unchanged. If it needs different behavior, it adds a new kernel.
- **Model fields stay in the model's state.** A field that only one model needs goes in that model's own state, such as `DsState`, not in a shared struct.

New kernels go in a new `kernels_*.cu` file in the model's directory, and new host-only state in a new `.cpp` file there. `stbl/Makefile` compiles each of these as a unit of its own, so that the existing kernels compile as before. Before we merge a pull request that adds a model or an optional feature, we compare the built library with that of `main`, function by function. The decoding path and the existing kernels must come out unchanged, so that every other model keeps its output and its speed.

**Compatibility, safety, and options**

- **No renames.** Keep the existing options, environment variables, C entry points, and log lines as they are. Add new ones beside them.
- **Nothing on the network by default.** This rule is for safety. Apart from downloading weights, a feature that listens beyond this machine or connects to another machine is off by default. Its documentation says whether it authenticates clients.
- **New dependencies.** We keep the runtime lightweight, so please open an issue to discuss before adding a new dependency.
- **Options with a cost.** An optional feature can relax one of these rules, such as a faster approximation that changes the output. It must be off by default. Its documentation says what it costs.
- **Clear errors.** When something a feature needs is missing, such as a library, a package, a weight, or a config key, the message names what is missing. A feature that is asked for stops with that message, and a feature that is on by default turns itself off with a one-line reason. It does not fall back to other weights or another computation.
- **Input from a request.** A feature that takes images or files in a request checks each one before decoding it. The format must be one that the feature lists, and the size must be within its limit. Anything else gets a clear error.

## Before you open a pull request

The checks go from light to heavy.

**For every change to the code, please run the tests.** They are in the [Tests](#tests) section below, and they need no GPU and no weights. A change to the documentation alone can skip them.

**If you have a machine that can run a model, please also run checks 1 and 2 below, and check 3 when it applies.** Testing with one model you already have is plenty. We will run the remaining models on a DGX Spark before merging. If you don't have such a machine, that is no problem at all. Just run the tests and mention it in your pull request.

Run these checks on `main` and on your branch, on the same machine, one after the other. Paste the results into the pull request. Build each side with `make -C stbl`, and install the test tools once with `pip install -e ".[dev]"`. `MODEL` is the model's directory, as `stblarge list` shows it.

### 1. The output is the same

Run the first line on `main`, and again on your branch with `branch.npz` in place of `main.npz`. Then compare:

```bash
python3 stbl/run.py main.npz --model MODEL --tokens 256 --prompt "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
python3 scripts/compare.py main.npz branch.npz
```

The last line must start with `same`.

For DeepSeek-V4.1-Flash-1214, you can also compare with the official implementation. Run `STBL_OFFICIAL=MODEL python3 ref/run_ref.py ref.pt` with the same `--prompt` and `--tokens`, then `python3 scripts/compare.py ref.pt branch.npz`. This comparison is not expected to print `same`. It prints the first token that differs and how close the logits are before it.

For a new model, or a new kind of input such as images, compare your branch with the official implementation, and also compare the official implementation with itself with only the order or the chunking of its computation changed, as Appendix A of the [technical report](docs/STBLarge-technical-report.pdf) does. For DeepSeek-V4.1-Flash-1214 with text only, `ref/run_ref.py --stepwise` feeds the prompt one token at a time, which changes the chunking. Paste both comparisons. Where the engine's difference exceeds the official implementation's own, say at which token and why.

### 2. The speed, short check

Run this alongside check 1. It runs two samples, cut at 512 tokens, twice on each side. One model takes about 15 to 25 minutes on one DGX Spark.

First prepare the samples, once for each model. `MODEL_NAME` is a short name that you choose for this model's sample directory, such as `deepseek`. Use one directory per model, because `build` encodes the prompts for that model.

```bash
python3 scripts/bench_suite.py fetch --bench bench/MODEL_NAME
python3 scripts/bench_suite.py build --bench bench/MODEL_NAME --model MODEL
```

Then run the two samples.

```bash
for i in 1 2; do for s in c-hashtable en-story; do
  python3 scripts/bench_suite.py run out-main-$i $s --tokens 512 --bench bench/MODEL_NAME --model MODEL
done; done
```

On your branch, write to `out-branch-1` and `out-branch-2`. Each run ends with a line `suite: NAME decode N tok/s …`. Paste the four lines of each side. The two runs of one side show the noise on your machine. A slowdown larger than that noise is real. The short check does not cover long prompts, tool calls, or long documents.

### 3. The speed, full check

Run this too when your change touches the kernels, the reads from the drive, the expert cache, or the drafts. `scripts/bench_suite.py` runs the 13 samples of the README's speed chart. See the [technical report](docs/STBLarge-technical-report.pdf) for how speed is measured. It uses the sample directory that check 2 prepared.

```bash
for s in c-hashtable py-lru en-story zh-essay chat bfcl-simple_python_0 bfcl-multiple_0 bfcl-parallel_0 tau-airline-113 lbv2-66f39aa7 lbv2-66fcf2f2 lbw-en-98 lbw-zh-95; do
  python3 scripts/bench_suite.py run out-main $s --bench bench/MODEL_NAME --model MODEL
done
python3 scripts/bench_suite.py summary out-main
```

On your branch, write to `out-branch` instead. Paste both tables. On one DGX Spark, one pass takes from about half an hour (DeepSeek-V4.1-Flash-1017) to about an hour (GLM-5.3-Flash). The same runs also check the output. The next line prints nothing when all 13 outputs are the same.

```bash
for f in out-main/*.ids.json; do cmp "$f" "out-branch/${f##*/}"; done
```

In your pull request, please also note the commit and the full commands of each side, which models you tested, along with your machine, its kernel (`uname -r`), its GPU driver (`nvidia-smi`), and its page size (`getconf PAGESIZE`). This helps a lot when reading the speed numbers.

## Changes for other hardware

We'd love to see STBLarge run on more hardware! We cannot test every machine ourselves before each release. For a change that only other hardware can test, such as several machines or another GPU, attach the raw data from both sides, which is each sample's `NAME.ids.json` and `NAME.json` from the output directories. If `main` does not run on that hardware yet, attach the data from your branch alone.

## Tests

These need no GPU, no weights, and no download. Run them from the top of the repository.

```bash
python3 stbl/test_testdata.py
python3 stbl/test_cli_args.py
python3 stbl/test_cli_errors.py
python3 stbl/test_qwen_base.py --cpu
python3 stbl/test_qwen_chat.py
python3 stbl/test_constraints.py
python3 stbl/test_serve.py
python3 stbl/test_serve_conc.py
python3 stbl/test_cli_run.py
python3 stbl/test_vision.py
python3 stbl/test_vision_serve.py
python3 stbl/test_cli_images.py
python3 stbl/test_doctor.py
python3 stbl/test_cluster_key.py
```

Each must exit with status 0. A fix in code that the tests reach comes with a test that fails without the fix and passes with it. For a fix on the GPU path, which the tests do not reach, checks 1 and 2 show that the output and the speed stay as they were. A new feature comes with tests for it.

## Commits and pull requests

- Commit messages are in English, as `type(scope): subject`, with `type` one of feat, fix, docs, style, refactor, perf, test, build, revert, or chore. Describe the final change, not the trial-and-error history.
- One pull request does one thing. A fix goes in its own pull request, apart from a feature, and each change goes in the pull request that it belongs to. For a stacked series, say the order.
- The author name and email of each commit become public. You can use your GitHub noreply address.
- Code, comments, and commit messages contain no local paths, host names, or personal details. Comments describe the code and where its constants come from, not the history of what was tried.
- A new option is described in the matching file under `docs/`, or in a new file there, with the models and machines it was tested on and what it costs. We update `README.md` ourselves, including the credit for your work.
- Numbers in the documentation, such as memory, times, and speedups, are measured. Say which machine and which model they were measured on.
- A mark in a model's `model.json` that says something was checked against the official implementation, such as `images_checked`, goes in a commit of its own. We keep it once we have checked it on a DGX Spark.
- By contributing, you agree that your contributions are licensed under the [GNU Affero General Public License v3.0](LICENSE), the license of this project.

If you run into trouble with any of these steps, feel free to open a draft pull request or ask in an issue. We are happy to help.
