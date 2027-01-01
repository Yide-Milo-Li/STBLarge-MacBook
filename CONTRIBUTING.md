# Contributing

Thanks for your interest in contributing to STBLarge! Bug fixes, new models, support for other hardware, and documentation improvements are all very welcome. If you are unsure about a bigger idea, feel free to open an issue first to talk about it.

The engine is worth using only if its output and its measured speed can be trusted, on any machine and for any supported model. To keep that true, every change follows a few ground rules by default. You don't need to learn every rule at once. Read the part that fits your change, and we can sort out the rest in the pull request.

## Ground rules

**The output and the speed**

- **Same output.** This rule is for quality. The engine makes a model faster without lowering the quality of what it writes, and the way to be sure of that is that the output does not change. For a supported model, a change does not alter the tokens that `main` produces with the default settings. The engine's output is not token-identical to that of the official implementation. A new model is compared with its official implementation, and with how much the official implementation differs from itself, as Section 5.6 of the [technical report](docs/STBLarge-technical-report.pdf) describes.
- **Fixes that change the output.** A fix that brings a model's output closer to its official implementation is the one change that can alter the tokens of `main`, and it can change an existing kernel. Please open an issue first, and paste the comparison with the official implementation before and after the fix.
- **Same weights.** The weights that compute the output keep the exact bits of the released weights. They can be repacked, but not quantized or tuned. When the official implementation converts some weights as it loads them, the engine follows that same computation.
- **Not slower.** No supported model gets slower by more than the short check below can detect.
- **Same measurement.** The speed check stays as it is. That covers the 13 samples, their lengths, the cold start, what is timed, and how the average is taken. To propose a change to it, please open an issue.
- **No tuning on the 13 samples.** To keep the speed check fair, please don't use them to choose or tune a number in the code. Use the prompts in `scripts/prompts_train.json` instead.

**Any machine, any model**

- **No machine-specific numbers.** A constant tuned on one machine is scaled by what the engine measures when it loads, or its comment says which machine it was tuned on. Sizes and switches come from the checkpoint, its config, or what the engine measures on the machine when it loads. Nothing needs root. Support for other machines is welcome. See [Changes for other hardware](#changes-for-other-hardware) below.
- **Model-specific code stays with its model.** A new model goes in its own directory under `stbl/models/`. New code and C functions that serve only one model go there too, with names that say which model they serve, not in shared directories such as `stbl/core/`. Layer counts, expert counts, and sizes come from the model's config.
- **Existing kernels stay as they are.** A change that adds a model or an optional feature leaves the existing kernels unchanged. If it needs different behavior, it adds a new kernel.
- **New top-level files and folders.** New files and folders at the top of the repository, and renaming or merging folders, are discussed in an issue first.
- **Model fields stay in the model's state.** A field that only one model needs goes in that model's own state, the struct in its `state.h` that derives from `RecipeState`, not in a shared struct.

New kernels go in a new `kernels_*.cu` file in the model's directory, and new host-only state in a new `.cpp` file there. `stbl/Makefile` compiles each of these as a unit of its own, so that the existing kernels compile as before. Before we merge a pull request that adds a model or an optional feature, we compare the built library with that of `main`, function by function. The decoding path and the existing kernels must come out unchanged, so that every other model keeps its output and its speed.

**Compatibility, safety, and options**

- **No renames.** Keep the existing options, environment variables, C entry points, and log lines as they are. Add new ones beside them.
- **Nothing on the network by default.** This rule is for safety. Apart from downloading weights, a feature that listens beyond this machine or connects to another machine is off by default. Its documentation says whether it authenticates clients.
- **New dependencies.** We keep the runtime lightweight, so please open an issue to discuss before adding a new dependency. Without the optional libraries and packages, the engine still builds and runs. Give each dependency a lower bound that you have tested and an upper bound below the next major version, such as `pillow>=12.3.0,<13`.
- **Options with a cost.** An optional feature can relax one of these rules, such as a faster approximation that changes the output. It must be off by default. Its documentation says what it costs.
- **Clear errors.** When something a feature needs is missing, such as a library, a package, a weight, or a config key, the message names what is missing. A feature that is asked for stops with that message, and a feature that is on by default turns itself off with a one-line reason. It does not fall back to other weights or another computation.
- **Input from a request.** A feature that takes images or files in a request checks each one before decoding it. The format must be one that the feature lists, and the size must be within its limit. Anything else gets a clear error.
- **The user's files.** The engine deletes only its own cache files that the current version cannot read. It says so in one line and has an option to keep them. It does not delete weights, converted copies, or files the user saved.

## What your change needs

### A new model

- **Its directory.** The model goes in `stbl/models/NAME/`, where `NAME` is the `model_type` in the checkpoint's `config.json`. The directory holds:
  - `model.json`, with `architecture`, `dir`, `repo`, `revision`, and `download`, and `efforts` if the model has thinking levels. The existing models show the optional keys.
  - `chat.py`, whose `Chat` class turns the messages into the prompt, with the tools and the thinking modes.
  - `tools.py`, whose `Tools` class parses the reply into text, reasoning, and tool calls.
  - `model.cuh`, which registers the model and its subclass of `Recipe` (`stbl/core/recipe.h`).
- **The tables that name each model.** Add the model to `MODEL_PINS` in `stbl/test_cli_run.py`. If it has no variants, add it to the list of models without variants in `stbl/test_qwen_base.py`. If it supports `--parallel`, add it to `SLOTS_MODELS` in `stbl/serve_conc.py`. If it takes images, add its packages to the image extras in `pyproject.toml`.
- **The common features.** Every model in the engine supports these. If one of them cannot work on your model, please say which and why in the pull request.
  - The server's endpoints, with streaming.
  - The chat template: system messages, several turns, tool results, assistant messages with tool calls, and the end-of-turn token. `chat.py` renders them.
  - The thinking modes and their levels: `chat.py` renders them, and a request with a level it does not know gets a 400 error. `tools.py` splits the reasoning from the answer.
  - Tool calls: `chat.py` puts the `"tools"` of the first system message into the prompt, and `tools.py` returns the calls it parses from the reply.
- **Optional features.** A model can also have these.
  - A draft head: the recipe's `drafter()`, and `draft.py`, which says which draft heads it loads. `stblarge run` and `stblarge serve` use it by default. Without one, or with a draft head that `draft.py` does not know, the model decodes one token at a time.
  - Saved conversation states: `chat.py`'s `history` and `prefix` let the server keep checkpoints at message boundaries and snapshots of the system prompt. Continuing a conversation works without them, but a history that was changed in the middle is then prefilled from the start.
  - Layer-wise prefill: the recipe's `pf_layerwise()`. When it returns false, the prompt goes in a few positions at a time, with the same result but slower.
  - Images: `vision_serve.py`, and `"images_checked": true` in `model.json`. Image support does not need PyTorch at run time; its Python packages go in an optional extra in `pyproject.toml`, which `stblarge run` installs the first time it starts the model. Without them, a request with an image gets a 400 error that says why.
  - `--parallel`: a batched forward (`ConcOps`), and the model's name in `SLOTS_MODELS`. Without them, the server stops at start when `--parallel` is above 1, and says why.
  - Fast prefill (`STBL_PF_FAST`), as [docs/prefill/fast.md](docs/prefill/fast.md) describes, and `"fast_prefill": true` in `model.json`. Without it, `--prefill fast` prints one line and reads the prompt as usual.
- **The checks.** `main` does not have the model, so all three checks run on your branch alone. In check 1, compare the model with its official implementation, as that check describes. The checks also run on a model without a draft head.

We check ourselves that the existing models stay unchanged, and the README credits the model to you with your numbers.

### Changes for other hardware

We'd love to see STBLarge run on more hardware! But we cannot test every machine ourselves before each release. For changes that only other hardware can test, such as several machines or another GPU, attach the raw data from `main` and from your branch, which are each sample's `SAMPLE.ids.json` and `SAMPLE.json` from the output directories. If `main` does not run on that hardware yet, attach the data from your branch alone.

A port to another machine works there the way the engine works on a DGX Spark: after the install steps in the README, one `stblarge run MODEL` or `stblarge serve MODEL` downloads the model and runs it.

- The packages that the machine needs come with the install. Packages that only that machine needs go in an optional extra, with the version bounds that **New dependencies** describes.
- Any file that the engine needs besides the download, such as a converted or packed copy of the weights, is made by `stblarge run` and `stblarge serve` the first time, in the place where they look for it. Later runs start from it.
- The port is a library under `stbl/`, named `stbl/libstbl-BACKEND.so` (`.dylib` on macOS) and built with one make command. It does not write `stbl/libstbl.so`, and it builds beside the other libraries without overwriting their intermediate files.
- The library exports the required functions of `stbl/stbl.h`, with the same prototypes, which are the ones that `stbl/serve.py` loads. A function that the port adds of its own is optional, so that the server works without it, as it does without the optional functions already there.
- Files that the library reads at run time, such as shaders, are found from the library file's own location, not from the current directory or the source tree.
- The port adds one row for its backend to `BACKENDS` in `stbl/backends.py`: its name, the library's file name, the command that builds it, the models it runs, a probe, and its lines in `stblarge doctor`. `stblarge run` and `stblarge serve` pick the library from that table, and `--backend NAME` or `STBL_BACKEND=NAME` picks one by hand.
- The probe answers within a few seconds whether the device is there, and why not, without starting the GPU in the `stblarge` process.
- `stblarge doctor` shows a line for the GPU (the device, the driver, the minimum it needs, and how to fix it), and the checks that this kind of machine needs.
- The row lists the models that the port runs, so that `stblarge run` stops before the download for any other model. When the library is asked to open a model it does not run, its error names the ones it runs.
- `stblarge doctor` and `stblarge list` work on that machine too.

If one of these cannot work on your machine, please say which and why in the pull request.

A feature that can only work inside the decoding path, such as handing experts to another machine, can change it, as long as, with the feature off, the output is bit-identical to that of `main` and the full check shows no slowdown.

### A bug fix

A fix in code that the tests reach comes with a test that fails without the fix and passes with it. For a fix on the GPU path, which the tests don't reach, checks 1 and 2 show that output and speed remain unchanged. A fix that changes the output also follows the rule **Fixes that change the output** above.

## Checks before you open a pull request

**For every change to the code, please run the tests.** They are listed under [Tests](#tests) below, and they need no GPU and no weights. A change to the documentation alone can skip them.

**If you have a machine that can run a model, please also run checks 1 and 2 below, and check 3 when it applies.** Testing with one model you already have is plenty. We will run the remaining models on a DGX Spark before merging. If you don't have such a machine, that is no problem at all. Just run the tests and mention it in your pull request. A new model needs a machine that runs it, because you are the one who compares it with its official implementation.

Run checks 1 to 3 on `main` and on your branch, on the same machine, one after the other. Paste the results into the pull request. Build each side with `make -C stbl`, and install the test tools once with `pip install -e ".[dev]"`. `MODEL` is the directory that holds the model's weights, as `stblarge list` shows it.

### Tests

These need no GPU, no weights, and no download. Run them from the top of the repository. One command runs all 22 of them:

```bash
python3 stbl/test_all.py
```

It runs several at a time (`--jobs 1`: one after the other) and prints the output of those that fail, with the command that runs each of them again. The longest ones are split into groups: `--list` prints the groups of `test_serve.py`, `test_serve_conc.py` or `test_cli_run.py`, and `--only GROUP` runs one.

Or run them individually:

```bash
python3 stbl/test_testdata.py
python3 stbl/test_cli_args.py
python3 stbl/test_cli_errors.py
python3 stbl/test_switches.py
python3 stbl/test_qwen_base.py --cpu
python3 stbl/test_qwen_chat.py
python3 stbl/test_constraints.py
python3 stbl/test_serve.py
python3 stbl/test_serve_conc.py
python3 stbl/test_serve_security.py
python3 stbl/test_cli_run.py
python3 stbl/test_vision.py
python3 stbl/test_vision_serve.py
python3 stbl/test_cli_images.py
python3 stbl/test_doctor.py
python3 stbl/test_cluster_key.py
python3 stbl/test_backends.py
python3 stbl/test_mistral_chat.py
python3 stbl/test_mistral_native.py
python3 stbl/test_mistral_security.py
python3 stbl/test_mistral_serve.py
python3 stbl/test_mistral_images.py
```

A test passes when it exits with status 0. A new feature comes with tests for it, and a fix with the test that [A bug fix](#a-bug-fix) describes. Please don't add a test that depends on the wording of `README.md`, because we edit that file by hand.

### 1. The output is the same

Run the first line on `main`, and again on your branch with `branch.npz` in place of `main.npz`. Then compare:

```bash
python3 stbl/run.py main.npz --model MODEL --tokens 256 --prompt "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
python3 scripts/compare.py main.npz branch.npz
```

The check passes when the last line that `compare.py` prints starts with `same`. That means your branch gives the same tokens as `main`.

For a new model, or a new kind of input such as images, `main` has nothing to compare with. Please compare your branch with the official implementation instead:

```bash
python3 scripts/compare.py official.npz branch.npz
python3 scripts/compare.py official.npz official2.npz
```

- `branch.npz` is your branch's run, from the first command above.
- `official.npz` is a run of the official implementation: greedy decoding of the same prompt, saved as a `.npz` (NumPy) or `.pt` (PyTorch) file that holds `prompt_ids` and `ids` (the token ids of the prompt and of the reply) and `logits` (one row of vocabulary-size logits per generated token).
- `official2.npz` is a second run of the official implementation that computes in a different order, for example token by token instead of in one pass, or in chunks of a different size.

Floating-point sums depend on the order in which they are added, so these runs do not match exactly. Each command prints the first token that differs and how close the logits are before it. Please paste both outputs into the pull request. If your branch differs from the official run by more than the two official runs differ from each other, please say at which token and why.

### 2. The speed, short check

Run this whenever you run check 1. It runs two samples, cut at 512 tokens, twice on each side. One model takes about 15 to 25 minutes on one DGX Spark.

First prepare the samples, once for each model. `MODEL_NAME` is a short name that you choose for this model's sample directory, such as `mymodel`. Use one directory per model, because `build` encodes the prompts for that model.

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

On your branch, write to `out-branch-1` and `out-branch-2`. Each run ends with a line `suite: SAMPLE decode N tok/s …`. Paste the four lines of each side. The two runs of one side show the noise on your machine. A slowdown larger than that noise is real. The short check does not cover long prompts, tool calls, or long documents.

### 3. The speed, full check

Run this too when your change touches the kernels, the reads from the drive, the expert cache, or the drafts. `scripts/bench_suite.py` runs the 13 samples of the README's speed chart. See the [technical report](docs/STBLarge-technical-report.pdf) for how speed is measured. This check uses the sample directory that check 2 prepared.

```bash
for s in c-hashtable py-lru en-story zh-essay chat bfcl-simple_python_0 bfcl-multiple_0 bfcl-parallel_0 tau-airline-113 lbv2-66f39aa7 lbv2-66fcf2f2 lbw-en-98 lbw-zh-95; do
  python3 scripts/bench_suite.py run out-main $s --bench bench/MODEL_NAME --model MODEL
done
python3 scripts/bench_suite.py summary out-main
```

On your branch, write to `out-branch` instead. Paste both tables. The same runs also check the output. The next line prints nothing when all 13 outputs are the same.

```bash
for f in out-main/*.ids.json; do cmp "$f" "out-branch/${f##*/}"; done
```

In your pull request, please also note the commit and the full commands of each side, which models you tested, along with your machine, its kernel (`uname -r`), its GPU driver (`nvidia-smi`), and its page size (`getconf PAGESIZE`). This helps a lot when reading the speed numbers.

## Commits and pull requests

- Commit messages are in English, as `type(scope): subject`, with `type` one of feat, fix, docs, style, refactor, perf, test, build, revert, or chore. Describe the final change, not the trial-and-error history.
- One pull request does one thing. A fix goes in its own pull request, apart from a feature, and each change goes in the pull request that it belongs to. For a stacked series, say the order.
- The author name and email of each commit become public. You can use your GitHub noreply address.
- Code, comments, and commit messages contain no local paths, host names, or personal details. Comments describe the code and where its constants come from, not the history of what was tried.
- Please rebase your branch on the current `main` before you open the pull request.
- A new option is described in the matching file under `docs/`, or in a new file there, with the models and machines it was tested on and what it costs. We update `README.md` ourselves, including the credit for your work.
- Numbers in the documentation, such as memory, times, and speedups, **are measured**. Say which machine and which model they were measured on.
- Documentation says only what was checked: "X is not supported" or "tested only on Y" is fine, "not tested yet" or "should work" is not. Every command in it has been run as written.
- Probes and tools you used only for your own testing stay out of the pull request.
- A mark in a model's `model.json` that says something was checked against the official implementation, such as `images_checked`, goes in a commit of its own, with the comparison that backs it.
- By contributing, you agree that your contributions are licensed under the [GNU Affero General Public License v3.0](LICENSE), the license of this project.

If you run into trouble with any of these steps, feel free to open a draft pull request or ask in an issue. We are happy to help.
