# 各接口与请求参数

## 各接口

- `/v1/completions` 不接受输出约束。带约束的请求（JSON 的 `response_format`、`structured_outputs`、`guided_choice`、正则或文法）返回 400，报错里说明改把提示词发到 `/v1/chat/completions`。`echo` 把提示词放在正文前面返回；同时带 `logprobs` 时也给出提示词的对数概率，提示词长时较慢。`suffix` 给出光标后面的文字，让模型补中间那段；只有 DeepSeek-V4.1 支持，在别的模型上、和 `echo` 同用，或值不是字符串时返回 400。`suffix` 要以光标后的换行符开头，和代码编辑器一样：模型不会自己补换行，不带的话它写的最后一行可能和 `suffix` 的第一行连在一起。
- `/v1/responses` 是 Responses 接口。输入可以是字符串或消息、工具调用、工具结果、思考项；输出是 reasoning、message、function_call 项，流式事件照该接口的格式。`previous_response_id` 接着一个存下的回答继续；`GET`、`DELETE /v1/responses/{id}` 读取或删除一个；`"store": false` 的回答不存。工具可以是 `function`、`custom`（以 `custom_tool_call` 返回）或 `namespace`（其中的函数以 `<namespace>__<name>` 交给模型）。托管工具（如 `web_search`、`file_search`、`mcp`）会被跳过并记日志。`background`、`conversation`、`prompt`、`tool_choice` 里的 `allowed_tools`、`input_file` 返回 400。JSON 格式可以写在 `text.format` 里（`json_object` 或 `json_schema`），`structured_outputs` 与 `guided_choice` 在这里同样可用。
- `/v1/messages`（Messages 接口）接受 `thinking`（`{"type": "enabled", "budget_tokens": N}` 思考满 N 个 token 就收尾作答；`adaptive` 开思考；`disabled` 关思考）、`tool_choice`（`auto`、`any`、`tool` 或 `none`）与 `disable_parallel_tool_use`、`stop_sequences`（此时 `stop_reason` 为 `stop_sequence`）、`temperature`、`top_p`、`top_k`。`budget_tokens` 至少 1024、`temperature` 至多 1 这些限制不强制。流式输出时，`message_start` 里的 usage 给出真实的输入 token 数。只给了由 Anthropic 服务器执行的工具（如 `web_search`）时返回 400；和别的工具一起给时略去它们。
- `/v1/responses` 与 `/v1/messages` 也接受 `/v1/chat/completions` 的这些参数，名字与校验都相同：`seed`、`top_k`、`min_p`、`stop_token_ids`、三种惩罚、`logit_bias`、`min_tokens`、`bad_words`、DRY、XTC、mirostat、`draft_accept_ratio`、`context_shift`，以及用于输出约束的 `structured_outputs` 和 `guided_choice`。`/v1/responses` 另接受 `stop`、`chat_template_kwargs`、`thinking_budget`；在 `/v1/messages` 上，这些由 `stop_sequences` 与 `thinking` 来表达。没给端点自己的字段（`max_output_tokens`、`max_tokens`）时，两个端点都把 `max_completion_tokens` 当输出上限。
- `POST /slots/{会话 id}?action=save|restore|erase` 把一个会话的引擎状态存进文件、从文件读回，或丢掉。存盘与读回要带 `{"filename": 名字}`，并要开 `--slot-save-path`；丢掉不需要。名字只能用字母、数字、`.`、`_`、`-`，最多 64 个字符，不以 `.` 开头。文件只能在同一个引擎构建、同一个模型上读回；别的构建存的文件（包括上一版发布的）返回 400。文件不存在或读不了时返回 404 或 400 并说明原因，会话保持原样。带 `--parallel` 时，这个请求要等到有空槽、且这个会话上正在跑的请求做完。存档里还有最后一句提问结束处的检查点，所以读回后接得上的 token 和存以前一样多；文件约大一倍。旧版本存的文件里可能留有别的对话的内容，升级后可以删掉。
- `/health` 在模型载入期间返回 503，载入完成后返回 `{"status": "ok", "ok": true}`。`stblarge serve` 少了模型需要的某份转换副本时（空闲空间不够、目录写不了、副本和检查点对不上、另一个 `stblarge` 正在做、设了 `STBL_CONVERT=0`，或转换中途停了），运行会比有副本时慢，`/health` 会多一个 `warning` 字段，写明是哪些副本和各自的原因。
- `/metrics` 以 Prometheus 文本格式输出。新增直方图，前缀为 `stblarge:`：首个 token 的等待时间、排队时间、端到端时间、每轮的预填与解码时间和速度、每轮的提示与生成 token 数、每次验证确认的 token 数。另有投机解码的计数：草稿数、草稿 token 数、接受的 token 数，以及各草稿位置的接受数与接受率。原有的行保留前缀 `stblarge_`；带 `--parallel` 时多一行 `stblarge_requests_running`。
- DeepSeek-V4.1 在一台机器上第一次启动、以及更新引擎后的第一次启动，要多等一会 `/health` 才返回 200：服务要先量一次验证前向的耗时，存进 `--state-dir` 下的 `verify.json`，再重新载入一次模型。想重量，启动时设 `STBL_CALIB=redo`；`STBL_CALIB=0` 什么都不量。
- 限制：请求体超过 `--max-body-mib` 返回 413；不给这个选项时上限是 256 MiB，`--ctx` 的最长提示写成 JSON 更大时随之放宽，空闲内存放不下这么大的请求体读入与解析时随之收紧。提示的文字比 `--ctx` 个 token 能覆盖的还长，或分词要的内存超过空闲内存，都在分词之前返回 400。连接上一次收或发卡住 `--socket-timeout-s` 秒（默认 300；0 为不限）就关闭，预填与生成花的时间不算；`n` 最多 `--max-n`（默认 32）；`stop` 和 `bad_words` 各最多 1024 个字符串。没有 `--api-key` 时，来自别的网站页面的请求（`Origin` 不是其 `Host`）返回 403；`--host` 为回环地址时，用别的主机名发来的请求也是 403：`localhost` 与 IP 地址照收，`--allow-host 名字`（可重复；`名字:端口` 只收那个端口）放行反向代理转来的那个名字。
- 各接口都不接受 PDF、Word 等文件，带文件的请求返回 400。

## 请求之间留着的会话与前缀

- 空闲会话的引擎状态留在主机内存里，最多 `--session-budget-gib`（默认 2）。超出时，最久没用的那个会话写到 `--state-dir` 下的盘上：它的状态，和它的提示词存档（上一段提示词的历史末尾处的状态），各一个文件。两个都算在 `--session-disk-gib`（默认 16）里。放不下时，先丢提示词存档，再丢最久没用的会话。会话接着问时，只读回新提示词接得上的那一份，两个文件都删掉。`--session-disk-gib 0` 时、以及 `--parallel` 大于 1 时，它改为丢掉，会话接着问时整段重新喂。`--parallel` 大于 1 时，超出预算的会话要是还占着空闲槽，就只丢存档：新提示词接得上槽里的状态，就从那里接着走；接不上，就整段重新喂。`--parallel` 大于 1 时把 `--session-disk-gib` 设成大于 0，启动就拒。
- 新会话的第一条消息是 system 消息（连同它的工具）时，读回这段前缀存下的状态，它跨重启留在 `--state-dir` 里。存下的状态只属于它的引擎构建、检查点的权重与配置，以及存它时的 `STBL_*` 变量；`STBL_VISION`，和只管文件放哪、专家缓存占多少与留多少内存的那几个，不算在内。启动时，同一模型、同一组变量下别的引擎构建存的前缀快照会被删掉，并打一行说明几份、多大、在哪个目录；`--keep-old-prefixes` 留着它们。
- 前缀快照与 `/slots` 存档写盘时带校验值。前缀快照对不上校验值就删掉，这段前缀下次重新预填。`/slots` 存档对不上校验值返回 400，会话保持原样；有校验值之前存的存档照原样读回，并打一行。

## 请求里可带的参数

`thinking_mode`、`thinking_budget`、`draft_accept_ratio`、`context_shift`、`conversation_id` 是本引擎自己的。

有些请求生成得较慢，输出不变。GLM-5.3-Flash 上采样较慢；`top_k` 大于 128，或 `top_p` 小于 1 而不带 `top_k` 时，采样也较慢。要 `logprobs`、输出约束、强制调用工具、`min_p`、惩罚类参数、DRY、XTC、mirostat、`logit_bias`、`min_tokens` 或 `bad_words` 时，生成也会变慢。

**采样。** `top_k`、`top_p`、`min_p`、`seed`、XTC、mirostat 只在采样时起作用；其余情况下只检查取值，不起作用。`repetition_penalty`、`frequency_penalty`、`presence_penalty`、`logit_bias`、`min_tokens`、`bad_words`、DRY 在贪心解码时也起作用。DRY、XTC、mirostat 只在给了各自的参数时起作用。

| 参数 | 作用 | 不带时 |
|---|---|---|
| `temperature` | 大于 0：按这个温度采样。0：贪心。 | 贪心，或 `--override-generation-config` 的值 |
| `top_k` | 只在概率最高的 K 个 token 里采样；-1 或 0 表示不限。 | 不限 |
| `top_p` | 在概率最高的 token 里采样，累计概率到 P 为止，取值 (0, 1]。 | 1 |
| `min_p` | 去掉概率低于「最高者 × `min_p`」的 token；取值 [0, 1]。 | 0 |
| `seed` | 同一个 seed 得到同样的输出。 | 每次新取一个，响应里的 `stbl.seed` 给出用的是哪个 |
| `n` | 回答的个数，依次生成（最多 `--max-n`）。 | 1 |
| `repetition_penalty` | 提示词或输出里出现过的 token：正的 logit 除以 r，负的乘以 r。 | 1 |
| `frequency_penalty`、`presence_penalty` | 减去 f ×（该 token 在输出里出现的次数）+ p ×（出现过为 1）。 | 0 |
| `logit_bias` | `{token id: 值}`，把值加到该 token 的 logit 上。 | 无 |
| `min_tokens` | 生成满 N 个 token 之前不会结束。 | 0 |
| `bad_words` | 不生成这些词。 | 无 |
| `dry_multiplier`、`dry_base`、`dry_allowed_length`、`dry_penalty_last_n`、`dry_sequence_breakers` | DRY：会把「与前文重复的一段」再延长的 token 在 n ≥ a 时被罚 m × b^(n − a)，其中 m 是 `dry_multiplier`，b 是 `dry_base`（须大于 1），n 是这一段的长度，a 是 `dry_allowed_length`。`dry_penalty_last_n` 是只看最后多少个 token（-1：整个上下文）；重复的一段不跨过 `dry_sequence_breakers` 里的字符串。 | 关（`dry_multiplier` 为 0）；1.75、2、-1、`["\n", ":", "\"", "*"]` |
| `xtc_probability`、`xtc_threshold` | XTC：以概率 p 去掉概率不低于阈值的 token，只留其中最不可能的那个。与小于 1 的 `draft_accept_ratio` 同用时返回 400。 | 关（`xtc_probability` 为 0）；0.1 |
| `mirostat`、`mirostat_tau`、`mirostat_eta` | Mirostat 1 或 2：截断候选，让意外度保持在目标 τ 附近，按速率 η 调整。与 `top_k`、小于 1 的 `top_p`、`min_p`、`xtc_probability`、小于 1 的 `draft_accept_ratio` 或输出约束同用时返回 400。 | 关（`mirostat` 为 0）；5.0、0.1 |

**输出与工具。** 一个请求最多带一种输出约束：`response_format`、强制调用的 `tool_choice`，或 `structured_outputs` 的一种（或对应的 `guided_*` 写法）。两种同用时返回 400。

| 参数 | 作用 | 不带时 |
|---|---|---|
| `max_tokens` | 最多生成多少 token。 | 上下文剩下的长度（`/v1/models` 里的 `max_model_len` 是 `--ctx` 减 8） |
| `stop`、`stop_token_ids` | 遇到其中任何一个就停；停止字符串可以跨 token。停止字在思考里不算，思考以外都算。写在工具调用里时，回复到那里停下，没写完的调用不返回。`finish_reason` 为 `stop`，`stop_reason` 给出命中的那个。 | 无 |
| `logprobs`、`top_logprobs` | 每个输出 token 的对数概率，取模型在温度之前的原值；`top_logprobs` 最多 20。`/v1/completions` 也接受 `logprobs`。 | 无 |
| `response_format` | `json_object` 或 `json_schema`：内容限定在 schema 允许的 JSON 里。schema 用了不支持的关键字时返回 400；支持哪些见 `stbl/json_constraint.py`。思考模式下从思考结束处开始约束。接着写最后一条时，只约束新写的部分，它自成一段完整的 JSON。同时给了工具时，模型也可以改为调用工具。 | 不约束 |
| `structured_outputs.json`、`guided_json`、`json_schema` | 内容限定在这个 schema 允许的 JSON 里；空 schema 表示任意对象。 | 无 |
| `structured_outputs.json_object` | `true`：内容是一个 JSON 对象。 | 无 |
| `structured_outputs.choice`、`guided_choice` | 回答限定为给出的几个字符串之一。 | 无 |
| `structured_outputs.regex`、`guided_regex`、`regex` | 整个回答匹配这个正则表达式（Rust 风格；`.` 也匹配换行；首尾的 `^`、`$` 会被去掉）。反向引用、前后断言、`\b`、`(?i)` 这类行内修饰等不支持的写法返回 400，并点名是哪一处。 | 无 |
| `structured_outputs.grammar`、`guided_grammar`、`grammar`、`ebnf` | 回答遵循一份 GBNF 或 EBNF 文法，从 `root` 开始。直接左递归可以用。Lark 文法、lookahead、间接左递归等不支持的写法返回 400，并点名是哪一处。 | 无 |
| `tool_choice` | `auto`、`none`、`required` 或指定一个函数。后两种按工具的 schema 把回答限定为 JSON，作为 `tool_calls` 返回。 | `auto` |
| `parallel_tool_calls` | `false`：强制调用工具时只出一个调用。 | — |
| 工具调用的参数 | 类型按工具的 schema 定；流式输出时，一个调用写完整了才一次送出。 | — |
| `continue_final_message` | 在 DeepSeek-V4.1、Qwen3.8 和 Qwen4-35B-A3B 上，最后一条是不带工具调用的 assistant 消息时，把它当作回答的开头接着写，只返回新写的部分；带工具调用的那条，写了 `true` 才接着写。最后一条是用户或工具结果时写 `true` 返回 400。`false`：保留那条消息作上文，另起一个回答。空的 assistant 消息在不写或 `true` 时丢掉，`false` 时保留。不写本字段时，那条消息上的 `"prefix": true` 等效于 `true`。在 Qwen3.8 和 Qwen4-35B-A3B 上，对话模板会去掉那条消息末尾的空白。 | 最后一条是不带工具调用的 assistant 消息时开，其余关 |

**思考与引擎选项。**

| 参数 | 作用 | 不带时 |
|---|---|---|
| `chat_template_kwargs.enable_thinking`、`chat_template_kwargs.thinking`、`thinking`、`reasoning`、`reasoning_effort`、`thinking_mode` | 思考开关与力度，按各模型聊天模板接受的写法。`reasoning_effort` 写在请求顶层也认。也接受 `thinking: {"type": ...}`、`reasoning: {"effort": ..., "enabled": ...}`、`chat_template_kwargs.thinking`。写法互相矛盾时，依次听 `chat_template_kwargs`、`thinking`、`reasoning`、`reasoning_effort`；对思考开关和力度，请求里写的先于启动时的设置。 | 不思考，或 `--default-chat-template-kwargs` 的值 |
| `thinking_budget` | 思考满 N 个 token 就收尾，接着生成回答。 | 不限，或 `--thinking-budget` 的值 |
| `draft_accept_ratio` | 小于 1 时，草稿 token（引擎猜的、由模型核对的 token）的概率不低于最高者的 R 倍也会被接受。这时输出可能与模型自己的不同；`usage.lenient_tokens` 给出这样接受的 token 数。贪心解码下实测更快；采样（`temperature` 0.7 或 1.0，4 位的 Qwen3.8-Flash-Next）时实测慢约 4%。等于 1 时输出不变。 | 1，或 `--draft-accept-ratio` 的值 |
| `context_shift` | `true`：对话放不下时丢掉最早的几轮（系统提示词和工具保留），而不是返回 400。此时的回答针对的是缩短后的对话。 | 关，或 `--context-shift` |
| `conversation_id`（或请求头 `X-Conversation-Id`） | 接着这个对话的引擎状态继续。不带时，引擎从与提示词开头相符的最长已存会话接着做。 | — |
