<!-- README.md 是这一页的英文版: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD 串流推理引擎，消除等盘时间，把机器性能拉到极限。</b></p>

<p align="center">
  <a href="docs/STBLarge-technical-report.pdf"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-blue" alt="文档：技术报告"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-AGPL--3.0-green" alt="许可证：AGPL-3.0"></a>
</p>

<p align="center"><sub><a href="README.md">English</a>&ensp;·&ensp;<b>简体中文</b></sub></p>

**单台 NVIDIA DGX Spark • 131 GB 内存 • 单流 • 冷启动 • 贪心解码**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.zh-CN.png">
    <img src=".github/assets/speed.zh-CN.png" alt="DeepSeek-V4.1-Flash-1214、Qwen3.8-Flash-Next 与 Qwen4-35B-A3B 在一台 DGX Spark 上每个样本的速度与平均" width="880">
  </picture>
</p>

<details>
<summary>NemoChonk-Nano-95B-A7B-Preview（由 <a href="https://github.com/yhayato">yhayato</a> 贡献）</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-nemo-dark.zh-CN.png">
    <img src=".github/assets/speed-nemo.zh-CN.png" alt="NemoChonk-Nano-95B-A7B-Preview 在一台 DGX Spark 上每个样本的速度与平均" width="880">
  </picture>
</p>
</details>

<details>
<summary>之前支持的旧模型（DeepSeek-V4.1-Flash-1017、Hy4-flash、GLM-5.3-Flash）</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-old-dark.zh-CN.png">
    <img src=".github/assets/speed-old.zh-CN.png" alt="DeepSeek-V4.1-Flash-1017、Hy4-flash 与 GLM-5.3-Flash 在一台 DGX Spark 上每个样本的速度与平均" width="880">
  </picture>
</p>
</details>

<p align="center">如果 STBLarge 对你有用，点个 star 能让更多人看到它。⭐️</p>

## 单台 DGX Spark 之外

引擎主要在一台 NVIDIA DGX Spark 上开发和测试。我很乐意和有其他机器的人合作，把这套方法用到别的机器上，你做出来的成果会展示在下面：

<details>
<summary>NVIDIA DGX Spark + ASUS Ascent GX10，用 200G DAC 线连接</summary>

由 [azampatti](https://github.com/azampatti) 用 DeepSeek-V4.1-Flash-1017 测得，用的是 main 的 `bench_suite.py` 默认设置，内核为 64K 页：

| 样本 | 两台，解码 tokens/s |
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

解码平均 **28.1 tokens/s**，**最高 42.7**。预填 **368 tokens/s**。输出的 token 与一台时相同。设置方法见 [docs/cluster](docs/cluster/README.md)。

</details>

<details>
<summary>两台 NVIDIA DGX Spark，用 ConnectX-7 以 200 Gb/s 连接</summary>

由 [hiboute](https://github.com/hiboute) 用 DeepSeek-V4.1-Flash-1214 测得，专家按使用频率分配到两台机器，7 个样本，各截到 1,024 个 token：

| 样本 | 两台机器，解码 tokens/s |
|---|---|
| c-hashtable | 41.27 |
| py-lru | 36.49 |
| en-story | 21.57 |
| zh-essay | 21.09 |
| chat | 25.24 |
| bfcl-simple_python_0 | 29.34 |
| bfcl-multiple_0 | 36.47 |

解码平均 **30.2 tokens/s**，**最高 41.3**。输出的 token 与一台时相同。测法见 [docs/cluster/04-usage-split.md](docs/cluster/04-usage-split.md)。

</details>

提 PR 前，请先读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 理念

模型输出的质量永远是第一位的。我们靠 GPU 工程、I/O 调度和运行时设计来提速，而不是把模型量化、拿质量换速度。（也欢迎量化的权重，但官方权重永远优先。）

质量靠数学衡量，而不是跑分：算每个 token 用的权重与官方发布的逐位相同，输出与官方实现逐位置对比。

一切从零写起、从第一性原理出发，在浮点运算允许的范围内尽量忠实于官方的计算与输出。

凭借我们的[核心技术](docs/STBLarge-technical-report.pdf)和持续的研究，我们相信内存有限不该逼人做取舍——每个人都应该能以完整的质量快速运行大模型！

## 用法

需要一台 NVIDIA DGX Spark（CUDA 13）和 Python 3.12 或更高版本。

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

`stblarge doctor` 检查这台机器有没有引擎要的东西（[docs/doctor.md](docs/doctor.md)）。

`stblarge run 模型` 一步到位。第一次运行时，它先下载模型，需要转换的就转换，然后进入对话。以后再运行，直接用本机已有的；下载或转换中途停下，再运行会接着做。

`stblarge serve 模型` 起一个 HTTP 接口服务，端口 8008。接口有 `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`，支持流式输出和工具调用。参数见下面的「服务参数」。

**[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**（下载 510 GB）

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214
```

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**（下载 360 GB，转换只做一次；盘上一共要有约 646 GB 空闲）

```bash
stblarge run Qwen/Qwen3.8-Flash-Next
```

**[Qwen3.8-Flash-Next，NVFP4 权重](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)**（下载 106 GB；第三方发布的 4 位权重）

```bash
stblarge run local-inference-lab/Qwen3.8-Flash-Next-NVFP4
```

[去审查版](https://huggingface.co/huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated)（下载 106 GB）：

```bash
stblarge run huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated
```

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**（下载 114 GB，转换只做一次；盘上一共要有约 264 GB 空闲）

```bash
stblarge run Qwen/Qwen4-35B-A3B
```

**[NemoChonk-Nano-95B-A7B-Preview，MXFP4 权重](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**（下载 63 GB）

```bash
stblarge run mistralai/NemoChonk-Nano-95B-A7B-Preview
```

<details>
<summary>之前支持的旧模型（DeepSeek-V4.1-Flash-1017、Hy4-flash、GLM-5.3-Flash）</summary>

这些旧模型留在这里供参考，不再积极维护，可能会有 bug，建议运行上面正在支持的模型。

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**（下载 510 GB）

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)**（下载 441 GB；转换只做一次，约 4 分钟；盘上一共要有约 776 GB 空闲）

```bash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**（下载 328 GB；转换只做一次，约 30 分钟；盘上一共要有约 954 GB 空闲，其中 257 GB 是中间副本，做完可以删掉）

```bash
stblarge run zai-org/GLM-5.3-Flash
```

</details>

`stblarge run` 开始前会先检查盘上的空闲空间。`stblarge list` 列出本机已有的模型，以及那份中间副本的路径。对需要转换的模型，`stblarge convert 模型` 只下载和转换，不进入对话。

<details>
<summary>启动参数</summary>

### `stblarge run`

`stblarge run 模型` 会下载模型、做好转换后的副本（缺的才做），然后在终端里进入对话。模型后面写了提示词、用了 `-p` 或从管道读入文字时，只打印这一个回答就退出。管道里的文字放在提示词前面。副本做不了或用不上时，就用原始权重运行，较慢，每次启动都会说明原因。设了 `HF_HUB_OFFLINE=1` 时不下载。

- `-p, --prompt TEXT`: 只问这一句，打印回答后退出。
- `-n, --max-tokens N`: 每次回答最多生成多少 token（默认 4096）。
- `--system TEXT`: 系统提示词。
- `--thinking[=LEVEL]`: 思考模式，推理过程也会打印。`LEVEL` 是模型接受的思考力度，比如 `low`，或 `off`。（`--think` 仍可用。）
- `--hidethinking`: 不打印推理过程。
- `--verbose`: 每次回答后打印首个 token 的等待时间，以及预填和生成速度。
- `--log`: 把引擎自己的日志行打在终端上。不加时，在终端里这些行写进历史文件旁边的 `run.log`（`~/.local/state/stblarge/`）；出错退出时会打出最后 12 行。
- `--format json`: 用 JSON 回答。
- `--ctx N`: 上下文长度，单位 token（默认 32768）。
- `--reserve GIB`: 给别的程序留多少内存（默认 `STBL_GLOBAL_RESERVE_GIB`，没设时为 0，最快）。回答不变。
- `--prefill-chunk-s S`: 对话里的长提示词分块预填，按 Ctrl+C 后，手上这一块做完就停。S 越小每块越短。用默认的预填时，回答与一次喂完相同，但预填更慢。默认 0：一次喂完，按 Ctrl+C 要等整段提示词读完才停。用 `-p`、写在模型后面或从管道读入的提示词总是一次喂完。
- `--revision REV`: Hugging Face 仓库的版本（默认是这一版引擎检查过的版本；本机只有另一个完整版本时，直接用那一份并打一行提示，不下载；上游有新版本时只提示）。
- `--state-dir DIR`: 引擎存放本机测量结果的目录（默认 `~/.cache/stblarge`）。

对话里输入 `/?` 列出全部命令。

- `/set temperature|top_k|top_p|seed 值`: 采样设置。
- `/set think [on|off|力度]`、`/set nothink`: 思考模式。
- `/set system 文字`: 系统提示词（多行用 `"""`）。
- `/set accept R`: `draft_accept_ratio`（见 [docs/server.zh-CN.md](docs/server.zh-CN.md)）。
- `/set format json`、`/set noformat`: 用 JSON 回答，或自由回答。
- `/set verbose`、`/set quiet`: 每次回答后打印速度，或不打印。
- `/set hidethinking`、`/set showthinking`: 隐藏或显示推理过程。
- `/set contextshift on|off`: `context_shift`（见 [docs/server.zh-CN.md](docs/server.zh-CN.md)）。
- `/set history`、`/set nohistory`: 输入过的行记入输入历史，或不记。
- `/show info|parameters|system|context`: 显示模型信息、当前设置、系统提示词，或对话用了多少上下文。
- `/save 名字`、`/load 名字`: 保存或读回对话，连同引擎状态，文件与 `/slots`（见 [docs/server.zh-CN.md](docs/server.zh-CN.md)）是同一种。别的引擎构建存的文件只读回对话，下一句会把整段对话重新预填。
- `/clear`: 清空对话。`/bye`、`/quit`、`/exit`: 退出。
- 以 `"""` 开头写多行消息。Ctrl+C 停下当前这个回答；在提示符处连按两次 Ctrl+C 退出，Ctrl+D 也退出。

### `stblarge list`

`stblarge list` 列出本机的模型：各在哪里、多大、转换后的副本，以及能不能运行。

</details>

<details>
<summary>服务参数</summary>

### `stblarge serve`

`stblarge serve 模型` 提供 HTTP 接口（`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`），支持流式输出和工具调用。另有 `/v1/models`、`/health`、`/metrics`、`POST /slots/{id}`。不带 `--parallel` 时一次处理一个请求；带 `--parallel N` 时同时处理 N 个，只有 NVFP4 权重的 Qwen3.8-Flash-Next 支持。请求里的 `temperature` 大于 0 时按采样生成，`top_p`、`top_k`、`seed` 同时生效；其余情况（不带 `temperature` 或为 0）用贪心解码。与 `stblarge run` 一样，它会下载并转换模型需要的文件。这期间端口已经打开，模型载入完成前所有接口返回 503。客户端断开时，生成在下一步就停下。

- `--host ADDR`: 监听地址（默认 127.0.0.1；0.0.0.0 表示所有网卡）。
- `--port N`: 端口（默认 8008）。
- `--api-key KEY`: 除 `/health` 外的接口都要带这个密钥。
- `--allow-host HOST`: 没设 `--api-key` 且 `--host` 为回环地址时，`Host` 为这个名字的请求也照收；除 `localhost` 与 IP 地址外，别的名字返回 403。一个名字写一次；`HOST:PORT` 只收那个端口（默认：无）。
- `--max-n N`: 一个请求用 `n` 最多能要几个回答（默认 32）。
- `--max-body-mib MIB`: 请求体超过这个大小返回 413（默认 256）。
- `--socket-timeout-s S`: 连接上一次收或发卡住这么久就关闭；预填与生成花的时间不算（默认 300；0 为不限）。
- `--ctx N`: 上下文长度，单位 token（默认 65536）。
- `--parallel N`: 同时处理几个请求，每个请求占一个 `--ctx` 个 token 的槽（默认 1，取值 1 到 64）。每个请求的输出与它单独跑时相同（贪心，或带 `seed` 的采样）。预填不合批，与别的请求的生成轮流进行；几条提示词同时在等时，剩得最少的先读，长的会被切小块、速度会慢一些。N 大于 1 只有 NVFP4 权重的 Qwen3.8-Flash-Next 支持，并且要所有专家都在内存里、多出的 N − 1 个槽在模型载入后的空闲内存里放得下（另留 1 GiB）。模型不支持或条件不满足时，服务退出并说明原因。这一版之前编译的引擎库要重新编译（`make -C stbl`）。
- `--max-queue N`: 配合 `--parallel`：所有槽都忙时，新请求排队等候；排队的已有 N 个时，新请求返回 503（默认 0，不限）。排队中的流式请求照常收到心跳行。
- `--reserve GIB`: 给别的程序留多少内存（默认 `STBL_GLOBAL_RESERVE_GIB`，没设时服务一共留出 15 GiB）。
- `--headroom GIB`: 定专家缓存大小时留出的空闲内存，替代引擎自己的留白（`--reserve` 在它之上再加）。
- `--served-model-name NAME`: `/v1/models` 和响应里显示的模型名。
- `--cache-max-gib GIB`: 专家缓存的上限。
- `--session-budget-gib GIB`: 其他对话的存档可用的内存（默认 2）。
- `--max-prefixes N`, `--prefix-min N`: 保留多少个系统提示词前缀（默认 8），以及值得保留的最短长度，单位 token（默认 64）。
- `--no-warm`: 启动时不读回上次运行的专家缓存。
- `--default-chat-template-kwargs JSON`: 请求没写思考设置时用的默认值（默认不思考）。
- `--override-generation-config JSON`: 请求没写 `temperature`、`top_k`、`top_p`、`min_p` 以及 XTC、mirostat 的设置时用的默认值（默认不设，这类请求用贪心解码）。模型自带的 `generation_config.json` 里的默认值不生效。
- `--thinking-budget N`、`--draft-accept-ratio R`、`--context-shift`: 请求参数 `thinking_budget`、`draft_accept_ratio`、`context_shift` 的默认值（默认分别为不限、1、关）。
- `--context-shift-ratio F`: 开了 context shift 时，丢掉早先的轮次，直到提示词最多占上下文的 1 − F（默认 0.25）。
- `--repetition-stop PERIOD,SPAN`: 生成的最后 SPAN 个 token 在重复一段不超过 PERIOD 个 token 的内容时就停止，此时 `finish_reason` 为 `length`（默认 64,1024；0 表示关闭）。
- `--heartbeat-s S`: 流式输出等待期间，每 S 秒发一行注释（默认 15）。
- `--mid-system inline|merge|reject`: 对话中途的 system 消息留在原处（聊天模板放不下时改成原处的 user 消息，包在 `<system-reminder>` 标签里）、并进开头的 system 消息，或返回 400（默认 inline）。
- `--prefill-chunk-s S`: 流式请求的长提示词分块预填，客户端断开时在下一块就停下。S 越小每块越短。用默认的预填时，输出不变，但预填更慢。不带 `stream` 的请求一次喂完；开了 `--parallel`（大于 1）且有别的请求要用引擎时会切小块读（默认 0，不分块）。
- `--no-prompt-checkpoint`: 不在每段提示词的历史末尾保存对话状态（默认保存）。
- `--message-checkpoints`: 在更早的消息边界上也保存对话状态，这样改了中段历史时，只从改动之前最近的边界起重新预填。它与会话共用 `--session-budget-gib`。第一份同时用来量状态大小；预算放不下三份满上下文的状态时，之后不再存，日志会写明（默认关）。
- `--responses-store N`: 在内存里保留 `/v1/responses` 最近的 N 个回答，供 `previous_response_id` 与 `GET /v1/responses/{id}` 使用。最久没用的先丢，重启后全部丢失（默认 256；0 表示不留）。
- `--responses-strict-tools`: 在 `/v1/responses` 上，托管工具返回 400，而不是跳过（默认关）。
- `--slot-save-path DIR`: `/slots` 存盘与读回文件用的目录（默认不设，此时存盘与读回返回 501）。
- `--revision REV`、`--state-dir DIR`: 同上。

各接口与请求参数：[docs/server.zh-CN.md](docs/server.zh-CN.md)。

</details>

<details>
<summary>Docker</summary>

要在 Docker 里起服务：模型目录 `M` 已在本机时（每个参数的作用见 [docs/docker.md](docs/docker.md)）：

```bash
docker build -f docker/Dockerfile -t stblarge . && mkdir -p ~/.cache/stblarge
docker run --rm --gpus all --init --hostname stblarge --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1 --security-opt seccomp=docker/seccomp-io_uring.json \
  -p 127.0.0.1:8008:8008 -v "$M:$M:ro" -v ~/.cache/stblarge:/home/stbl/.cache/stblarge -e HF_HUB_OFFLINE=1 \
  stblarge serve "$M" --host 0.0.0.0 --port 8008
```

</details>

## 为什么要转换？

权重只是重新打包，没有量化。转换后的文件解码出来与官方权重逐位相同。文件更小，所以从 SSD 读得更少，内存里能放更多专家。输出与用原始文件时相同。

## 会损耗 SSD 吗？

不会，因为流式读取只**读**权重，而读对 SSD 的磨损很小，磨损主要来自写。

我这台 DGX Spark 的内置 SSD 已经读了超过 **8.8 PB**，是它容量的 2,000 多倍。盘自己的记录显示寿命用掉 **0%**，没有介质错误，也从未到过警告温度。

## 进行中

- 多轮 agent 会话更快
- 随对话增长的上下文内存
- Hy4.1-flash
- Inkling 2 Small，官方权重，单台 DGX Spark
- GLM-5.3-Flash，NVFP4 权重
- AMD 与 macOS 端的适配，社区在做
- Kimi K3.1 Pro，官方权重，四台 DGX Spark，社区在做

## 许可证

STBLarge 以 [GNU Affero 通用公共许可证第 3 版](LICENSE)（AGPL-3.0）发布。欢迎商业合作。

## 联系

邮箱：joyzhang144@gmail.com<br>
Discord：`joyzhang14`
