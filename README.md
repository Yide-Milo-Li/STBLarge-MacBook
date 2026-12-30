<!-- README.zh-CN.md is this page in 简体中文: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD-streaming inference engine that eliminates waiting on the disk and pushes the machine to its limit.</b></p>

<p align="center">
  <a href="docs/STBLarge-technical-report.pdf"><img src="https://img.shields.io/badge/docs-Technical_report-blue" alt="docs: Technical report"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-green" alt="License: AGPL-3.0"></a>
</p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

**Single NVIDIA DGX Spark • 131 GB memory • single stream • cold start • greedy decode**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="Speed of each sample and the average, for DeepSeek-V4.1-Flash-1214, Qwen3.8-Flash-Next, and Qwen4-35B-A3B on one DGX Spark" width="880">
  </picture>
</p>

<details>
<summary>NemoChonk-Nano-95B-A7B-Preview (by <a href="https://github.com/yhayato">yhayato</a>)</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-nemo-dark.png">
    <img src=".github/assets/speed-nemo.png" alt="Speed of each sample and the average, for NemoChonk-Nano-95B-A7B-Preview on one DGX Spark" width="880">
  </picture>
</p>
</details>

<details>
<summary>Previously supported older models (DeepSeek-V4.1-Flash-1017, Hy4-flash, GLM-5.3-Flash)</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-old-dark.png">
    <img src=".github/assets/speed-old.png" alt="Speed of each sample and the average, for DeepSeek-V4.1-Flash-1017, Hy4-flash, and GLM-5.3-Flash on one DGX Spark" width="880">
  </picture>
</p>
</details>

<p align="center">If you find STBLarge useful, a star helps more people find it. ⭐️</p>

## Beyond the Single DGX Spark

The engine is mainly developed and tested on only one NVIDIA DGX Spark. If you have other machines, I would be glad to work with you to bring this method to them, and what you built will be shown below:

<details>
<summary>NVIDIA DGX Spark + ASUS Ascent GX10 connected by 200G DAC cable</summary>

By [azampatti](https://github.com/azampatti) with DeepSeek-V4.1-Flash-1017, from main's `bench_suite.py` at its default settings, on a kernel with 64K pages:

| Sample | Two machines, decode tokens/s |
|---|---|
| c-hashtable | 42.65 |
| py-lru | 37.16 |
| bfcl-simple_python_0 | 29.63 |
| bfcl-parallel_0 | 30.17 |
| bfcl-multiple_0 | 33.04 |
| tau-airline-113 | 29.60 |
| chat | 24.06 |
| lbv2-66fcf2f2 | 27.09 |
| lbv2-66f39aa7 | 24.26 |
| lbw-en-98 | 23.94 |
| lbw-zh-95 | 21.76 |
| zh-essay | 21.02 |
| en-story | 20.99 |

Decode **28.1 tokens/s** on average, **up to 42.7**. Prefill **368 tokens/s**. The output tokens are the same as on one machine. To set it up, see [docs/cluster](docs/cluster/README.md).

</details>

<details>
<summary>Two NVIDIA DGX Sparks connected by ConnectX-7 at 200 Gb/s</summary>

By [hiboute](https://github.com/hiboute) with DeepSeek-V4.1-Flash-1214, with the experts split between the two machines by usage, on 7 samples cut at 1,024 tokens:

| Sample | Two machines, decode tokens/s |
|---|---|
| c-hashtable | 41.27 |
| py-lru | 36.49 |
| en-story | 21.57 |
| zh-essay | 21.09 |
| chat | 25.24 |
| bfcl-simple_python_0 | 29.34 |
| bfcl-multiple_0 | 36.47 |

Decode **30.2 tokens/s** on average, **up to 41.3**. The output tokens are the same as on one machine. How it was measured is in [docs/cluster/04-usage-split.md](docs/cluster/04-usage-split.md).

</details>

Before you open a pull request, please read [CONTRIBUTING.md](CONTRIBUTING.md).

## Philosophy

The quality of the model output is always the first priority. We speed models up through GPU engineering, I/O scheduling, and runtime design, instead of quantizing them and trading quality for speed. (Quantized checkpoints are welcome too, but the official weights always come first.)

Quality is measured by math, not benchmarks: the weights that compute each token keep the exact bits of the released weights, and the output is compared with the official implementation position by position.

Everything is built from scratch, from first principles, staying as faithful to the official computation and output as floating-point math allows.

With our [core techniques](docs/STBLarge-technical-report.pdf) and ongoing research, we believe limited RAM shouldn't force a trade-off—everyone should be able to run large models fast at their full quality!

## Use it

It needs an NVIDIA DGX Spark (CUDA 13) and Python 3.12 or later.

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

`stblarge doctor` checks whether the machine has what the engine needs ([docs/doctor.md](docs/doctor.md)).

`stblarge run MODEL` does everything in one step. The first time, it downloads the model and converts it if the model needs that, and then it opens a chat. Later runs start from what is already on the machine, and a download or a conversion that was stopped goes on from where it stopped.

`stblarge serve MODEL` starts an HTTP API server on port 8008. It has `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`, with streaming and tools. Its options are under "Server parameters" below.

**[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214
```

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (360 GB download and a one-time conversion; about 646 GB of free space in all)

```bash
stblarge run Qwen/Qwen3.8-Flash-Next
```

**[Qwen3.8-Flash-Next, NVFP4 weights](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)** (106 GB download; 4-bit weights published by a third party)

```bash
stblarge run local-inference-lab/Qwen3.8-Flash-Next-NVFP4
```

The [abliterated version](https://huggingface.co/huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated) (106 GB download):

```bash
stblarge run huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated
```

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (114 GB download and a one-time conversion; about 264 GB of free space in all)

```bash
stblarge run Qwen/Qwen4-35B-A3B
```

**[NemoChonk-Nano-95B-A7B-Preview, MXFP4 weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (63 GB download)

```bash
stblarge run mistralai/NemoChonk-Nano-95B-A7B-Preview
```

<details>
<summary>Previously supported older models (DeepSeek-V4.1-Flash-1017, Hy4-flash, GLM-5.3-Flash)</summary>

These older models are kept here for reference. They are no longer actively maintained and may have bugs, so I suggest using the currently supported models above instead.

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)** (441 GB download; the one-time conversion takes about 4 minutes; about 776 GB of free space in all)

```bash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (328 GB download; the one-time conversion takes about 30 minutes; about 954 GB of free space in all, of which 257 GB is an intermediate copy that can be deleted afterwards)

```bash
stblarge run zai-org/GLM-5.3-Flash
```

</details>

`stblarge run` checks the free space before it starts. `stblarge list` shows the models on this machine and the path of that intermediate copy. For a model that needs conversion, `stblarge convert MODEL` downloads and converts it without opening a chat.

<details>
<summary>Launch parameters</summary>

### `stblarge run`

`stblarge run MODEL` downloads the model and makes its converted copies when they are missing, then opens a chat in the terminal. With a prompt after the model, with `-p`, or with text from a pipe, it prints one answer and exits. Piped text goes before the prompt. When the copies cannot be made or used, it runs from the original weights, more slowly, and says why each time it starts. With `HF_HUB_OFFLINE=1`, nothing is downloaded.

- `-p, --prompt TEXT`: one prompt; the answer is printed and the command exits.
- `-n, --max-tokens N`: tokens per answer at most (default 4096).
- `--system TEXT`: system prompt.
- `--thinking[=LEVEL]`: thinking mode; the reasoning is printed too. `LEVEL` is an effort the model takes, such as `low`, or `off`. (`--think` still works.)
- `--hidethinking`: do not print the reasoning.
- `--verbose`: after each answer, print the time to the first token and the prefill and generation speeds.
- `--log`: show the engine's own lines in the terminal. Without it, on a terminal, they go to `run.log` beside the history file (`~/.local/state/stblarge/`), and after an error, the last 12 lines are printed.
- `--format json`: answer in JSON.
- `--ctx N`: context length in tokens (default 32768).
- `--reserve GIB`: memory left to other programs (default `STBL_GLOBAL_RESERVE_GIB`, else 0, the fastest). The answers stay the same.
- `--prefill-chunk-s S`: in the chat, feed a long prompt in pieces, so Ctrl+C stops it when the current piece is done. A smaller S gives shorter pieces. With the default prefill, the answer is the same as when the prompt goes in at once, but the prefill is slower. The default is 0: the prompt goes in at once, and Ctrl+C stops only after the whole prompt is read. A prompt given with `-p`, after the model, or from a pipe always goes in at once.
- `--revision REV`: revision of the Hugging Face repo (default: the revision this release was checked with; when only another complete revision is on this machine, that one is used, with a note, and nothing is downloaded; a newer upstream revision is only reported).
- `--state-dir DIR`: where the engine keeps its measurements of the machine (default `~/.cache/stblarge`).

In the chat, `/?` lists every command.

- `/set temperature|top_k|top_p|seed VALUE`: sampling settings.
- `/set think [on|off|EFFORT]`, `/set nothink`: thinking mode.
- `/set system TEXT`: system prompt (`"""` for several lines).
- `/set accept R`: `draft_accept_ratio` (see [docs/server.md](docs/server.md)).
- `/set format json`, `/set noformat`: answer in JSON, or freely.
- `/set verbose`, `/set quiet`: print the speeds after each answer, or not.
- `/set hidethinking`, `/set showthinking`: hide or show the reasoning.
- `/set contextshift on|off`: `context_shift` (see [docs/server.md](docs/server.md)).
- `/set history`, `/set nohistory`: keep typed lines in the input history, or not.
- `/show info|parameters|system|context`: the model, the settings, the system prompt, or how much of the context is used.
- `/save NAME`, `/load NAME`: save or load the conversation, with its engine state, in the same files as `/slots` (see [docs/server.md](docs/server.md)). A file saved by another engine build loads the conversation only, and the next message prefills all of it again.
- `/clear`: clear the conversation. `/bye`, `/quit`, `/exit`: exit.
- `"""` starts a message of several lines. Ctrl+C stops the current answer; at the prompt, Ctrl+C twice in a row exits, as Ctrl+D does.

### `stblarge list`

`stblarge list` shows the models on this machine: where each one is, its size, its converted copies, and whether it can run.

</details>

<details>
<summary>Server parameters</summary>

### `stblarge serve`

`stblarge serve MODEL` serves an HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`), with streaming and tools. It also answers `/v1/models`, `/health`, `/metrics`, and `POST /slots/{id}`. Without `--parallel`, it serves one request at a time; with `--parallel N`, it serves N at once, on Qwen3.8-Flash-Next with NVFP4 weights only. A request is decoded greedily unless it sets `temperature` above 0. With `temperature` above 0, it is sampled, and `top_p`, `top_k`, and `seed` apply. Like `stblarge run`, it downloads and converts what the model needs. Meanwhile, the port is already open, and every endpoint answers 503 until the model is loaded. When a client disconnects, its generation stops at the next step.

- `--host ADDR`: address to listen on (default 127.0.0.1; 0.0.0.0 for all interfaces).
- `--port N`: port (default 8008).
- `--api-key KEY`: require this key on every endpoint except `/health`.
- `--allow-host HOST`: without `--api-key` on a loopback `--host`, also take requests whose `Host` is this name; other names except `localhost` and IP addresses are a 403. Give it once per name; `HOST:PORT` takes that port only (default: none).
- `--max-n N`: the most answers one request can ask for with `n` (default 32).
- `--max-body-mib MIB`: a request body above this is a 413 (default 256).
- `--socket-timeout-s S`: close a connection when one send or receive on it stalls this long; time spent on prefill or generation does not count (default 300; 0: never).
- `--ctx N`: context length in tokens (default 65536).
- `--parallel N`: requests served at once, each in its own slot of `--ctx` tokens (default 1, from 1 to 64). Each request's output is the same as when it runs alone (greedy, or sampled with a `seed`). Prefills are not batched; they take turns with the other requests' generation. When several prompts wait together, the one with the least remaining goes first, and a long one is split into smaller pieces, which slows it down. N above 1 works only on Qwen3.8-Flash-Next with NVFP4 weights, and only when every expert is held in memory and the N − 1 extra slots fit in the memory left free after the model loads, with 1 GiB to spare. When the model does not support it or a condition is not met, the server exits and says why. An engine library built before this release must be built again (`make -C stbl`).
- `--max-queue N`: with `--parallel`, a request that finds every slot busy waits its turn; one that finds N requests already waiting gets a 503 (default 0, no limit). A waiting stream still gets its heartbeat lines.
- `--reserve GIB`: memory left to other programs (default `STBL_GLOBAL_RESERVE_GIB`, else enough to leave 15 GiB free in all).
- `--headroom GIB`: memory left free when the expert cache is sized, in place of the engine's own headroom (`--reserve` adds to it).
- `--served-model-name NAME`: model name in `/v1/models` and in responses.
- `--cache-max-gib GIB`: upper bound of the expert cache.
- `--session-budget-gib GIB`: memory for the saved states of other conversations (default 2).
- `--max-prefixes N`, `--prefix-min N`: how many system-prompt prefixes are kept (default 8), and the shortest one worth keeping in tokens (default 64).
- `--no-warm`: do not reload the expert cache of the last run at start.
- `--default-chat-template-kwargs JSON`: thinking settings for requests that do not set them (default: no thinking).
- `--override-generation-config JSON`: `temperature`, `top_k`, `top_p`, `min_p`, and the XTC and mirostat settings for requests that do not set them (default: none, so those requests are greedy). The defaults in a model's `generation_config.json` are not used.
- `--thinking-budget N`, `--draft-accept-ratio R`, `--context-shift`: defaults for the request parameters `thinking_budget`, `draft_accept_ratio`, and `context_shift` (default: no budget, 1, and off).
- `--context-shift-ratio F`: with context shift on, turns are dropped until the prompt fills at most 1 − F of the context (default 0.25).
- `--repetition-stop PERIOD,SPAN`: end a generation once its last SPAN tokens repeat a stretch of at most PERIOD tokens; `finish_reason` is then `length` (default 64,1024; 0 turns it off).
- `--heartbeat-s S`: while a stream waits, send a comment line every S seconds (default 15).
- `--mid-system inline|merge|reject`: a system message in the middle of a conversation stays where it is (as a user message inside `<system-reminder>` tags when the chat template cannot place it there), goes into the first system message, or is a 400 (default inline).
- `--prefill-chunk-s S`: feed a streamed request's long prompt in pieces, so a client that disconnects stops it at the next piece. A smaller S gives shorter pieces. With the default prefill, the output is the same, but the prefill is slower. A request without `stream` goes in at once, except with `--parallel` above 1 while another request needs the engine, when it is split into smaller pieces (default 0, off).
- `--no-prompt-checkpoint`: do not save a conversation's state where each prompt's history ends (saved by default).
- `--message-checkpoints`: also save a conversation's state at earlier message boundaries, so a history changed in the middle is prefilled again only from the last boundary before the change. They share `--session-budget-gib`. The first one also measures the state's size; when the budget cannot hold three states of a full context, no more are saved, and the log says so (default off).
- `--responses-store N`: keep the last N responses of `/v1/responses` in memory, for `previous_response_id` and `GET /v1/responses/{id}`. The least recently used go first, and all are lost at a restart (default 256; 0 keeps none).
- `--responses-strict-tools`: on `/v1/responses`, a hosted tool is a 400 instead of being skipped (default off).
- `--slot-save-path DIR`: the folder where `/slots` saves and restores files (default: none, and save and restore answer 501).
- `--revision REV`, `--state-dir DIR`: as above.

Endpoints and request parameters: [docs/server.md](docs/server.md).

</details>

<details>
<summary>Docker</summary>

To run the server in Docker, with a model directory `M` already on the machine ([docs/docker.md](docs/docker.md) explains each flag):

```bash
docker build -f docker/Dockerfile -t stblarge . && mkdir -p ~/.cache/stblarge
docker run --rm --gpus all --init --hostname stblarge --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1 --security-opt seccomp=docker/seccomp-io_uring.json \
  -p 127.0.0.1:8008:8008 -v "$M:$M:ro" -v ~/.cache/stblarge:/home/stbl/.cache/stblarge -e HF_HUB_OFFLINE=1 \
  stblarge serve "$M" --host 0.0.0.0 --port 8008
```

</details>

## Why convert?

The weights are repacked, not quantized. The converted files decode to the exact bits of the released weights. Because they are packed smaller, less is read from the SSD and more experts fit in memory. The output is the same as with the original files.

## Does it wear out the SSD?

No, because streaming only **reads** the weights, and reading wears an SSD very little; writing is what wears it.

The internal SSD of my DGX Spark has read more than **8.8 PB**, over 2,000 times its capacity. Its own log shows **0%** of its life used, no media errors, and no time at its warning temperature.

## In Progress

- Faster multi-turn agent sessions
- Context memory that grows with the conversation
- Hy4.1-flash
- Inkling 2 Small with its official weights, on a single DGX Spark
- GLM-5.3-Flash with NVFP4 weights
- AMD and macOS ports, by the community
- Kimi K3.1 Pro with its official weights, on four DGX Sparks, by the community

## License

STBLarge is licensed under the [GNU Affero General Public License v3.0](LICENSE). I am open to commercial partnerships.

## Contact

Email: joyzhang144@gmail.com<br>
Discord: `joyzhang14`
