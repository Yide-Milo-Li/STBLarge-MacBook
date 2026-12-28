# Endpoints and request parameters

## Endpoints

- `/v1/completions` takes no output constraint. A request with one (a JSON `response_format`, `structured_outputs`, `guided_choice`, a regex, or a grammar) is a 400 that says to send the prompt to `/v1/chat/completions` instead.
- `/v1/responses` is the Responses API. Its input is a string or messages, tool calls, tool results, and reasoning items; its output is reasoning, message, and function_call items, and its stream events follow that API's. `previous_response_id` continues a stored response, and `GET` and `DELETE /v1/responses/{id}` read and remove one; `"store": false` keeps a response out of the store. Tools can be `function`, `custom` (answered as `custom_tool_call`), or `namespace` (its functions reach the model as `<namespace>__<name>`). Hosted tools, such as `web_search`, `file_search`, and `mcp`, are skipped and logged. `background`, `conversation`, `prompt`, `allowed_tools` in `tool_choice`, and `input_file` are a 400. A JSON format can be set in `text.format` (`json_object` or `json_schema`), and `structured_outputs` and `guided_choice` work here too.
- `/v1/messages` (the Messages API) takes `thinking` (`{"type": "enabled", "budget_tokens": N}` closes the thinking after N tokens and answers; `adaptive` turns thinking on; `disabled` turns it off), `tool_choice` (`auto`, `any`, `tool`, or `none`) with `disable_parallel_tool_use`, `stop_sequences` (`stop_reason` is then `stop_sequence`), `temperature`, `top_p`, and `top_k`. The limits `budget_tokens` of at least 1024 and `temperature` of at most 1 are not enforced. In a stream, the usage in `message_start` gives the real number of input tokens.
- `/v1/responses` and `/v1/messages` also take these parameters of `/v1/chat/completions`, with the same names and checks: `seed`, `top_k`, `min_p`, `stop_token_ids`, the three penalties, `logit_bias`, `min_tokens`, `bad_words`, DRY, XTC, mirostat, `draft_accept_ratio`, `context_shift`, and, for output constraints, `structured_outputs` and `guided_choice`. `/v1/responses` also takes `stop`, `chat_template_kwargs`, and `thinking_budget`; on `/v1/messages`, `stop_sequences` and `thinking` do these jobs. `max_completion_tokens` is the output limit on both when the endpoint's own field (`max_output_tokens`, `max_tokens`) is not given.
- `POST /slots/{conversation id}?action=save|restore|erase` saves a conversation's engine state to a file, restores it, or drops it. Save and restore take `{"filename": NAME}` and need `--slot-save-path`; erase does not. A name has letters, digits, `.`, `_`, and `-`, up to 64 characters, and does not start with `.`. A file restores only on the same engine build and model; a file from another build, including the previous release, is a 400. A missing or unreadable file is a 404 or a 400 that gives the reason, and the conversation stays as it was. With `--parallel`, the request waits for a slot and for the conversation's running request to finish. A save also holds the checkpoint at the end of the conversation's last question, so a restored conversation goes on from as many tokens as before; the file takes about twice the space. Files saved by an older version may hold parts of another conversation. You can delete them after you update.
- `/health` answers 503 while the model loads, then `{"status": "ok", "ok": true}`. When `stblarge serve` runs without some of the model's converted copies (too little free space or a directory that cannot be written to make them, a copy that does not fit the checkpoint, another `stblarge` making them, a copy's switch set to 0, or a conversion stopped part of the way), it is slower than with them, and `/health` adds a `warning` that names those copies and each reason.
- `/metrics` answers in the Prometheus text format. It adds histograms with the prefix `stblarge:`: time to the first token, time in the queue, end-to-end time, prefill and decode time and speed per turn, prompt and generated tokens per turn, and tokens confirmed per verification. It also counts speculative decoding: drafts, draft tokens, accepted tokens, and acceptances and acceptance rate at each draft position. The older lines keep the prefix `stblarge_`, and with `--parallel`, `stblarge_requests_running` is added.
- DeepSeek-V4.1's first start on a machine, and the first after an engine update, takes longer before `/health` answers 200: the server measures how long a verify forward takes, keeps the times in `verify.json` in `--state-dir`, and loads the model once more. `STBL_CALIB=redo` measures again at that start; `STBL_CALIB=0` measures nothing.
- Limits: a request body above `--max-body-mib` is a 413. Without it the limit is 256 MiB, or more for a `--ctx` whose longest prompt takes more in JSON, and less while the free memory does not hold that much read and parsed. A prompt whose text is longer than `--ctx` tokens can cover is a 400 before it is tokenized, and so is one that takes more memory to tokenize than is free. A connection is closed when one send or receive on it stalls for `--socket-timeout-s` seconds (default 300; 0: never), and time spent on prefill or generation does not count; `n` is at most `--max-n` (default 32); `stop` and `bad_words` take at most 1024 strings each. Without `--api-key`, a request from another site's web page (an `Origin` other than its `Host`) is a 403, and so is one under another host name on a loopback `--host`: `localhost` and IP addresses are taken, and `--allow-host NAME` (repeatable; `NAME:PORT` for that port only) takes a name that a reverse proxy passes on.

## Conversations and prefixes kept between requests

- Idle conversations' engine states are kept in host memory, up to `--session-budget-gib` (default 2). Past it, the least recently used conversation goes to disk in `--state-dir`: its state and its prompt checkpoint (the state where its last prompt's history ends), one file each. Both count toward `--session-disk-gib` (default 16). When there is not enough room, prompt checkpoints are dropped first, then the least recently used conversations. When the conversation goes on, the one its new prompt continues from is read back, and both files are removed. With `--session-disk-gib 0`, and with `--parallel` above 1, it is dropped instead, and the conversation is fed whole again when it goes on. With `--parallel` above 1, a `--session-disk-gib` above 0 is refused at start.
- A new conversation whose first message is a system message (with its tools) restores a saved state of that prefix, kept across restarts in `--state-dir`. A saved state belongs to its engine build, its checkpoint's weights and config, and the `STBL_*` variables it was made with. At start, the prefix snapshots another engine build of the same model and variables saved are removed, with a line that says how many, how large and where; `--keep-old-prefixes` keeps them.
- Prefix snapshots and `/slots` saves are written with a checksum. A prefix snapshot that does not match its checksum is removed and the prefix is prefilled again. A `/slots` save that does not match its checksum is a 400, and the conversation stays as it was; a save written before checksums is restored as it is, with a line.

## Parameters in a request

`thinking_mode`, `thinking_budget`, `draft_accept_ratio`, `context_shift`, and `conversation_id` are this engine's own.

Some requests are generated more slowly, with the same output. Sampling is slower on GLM-5.3-Flash, and with a `top_k` above 128 or a `top_p` below 1 without a `top_k`. Asking for `logprobs`, an output constraint, a forced tool call, `min_p`, a penalty, DRY, XTC, mirostat, `logit_bias`, `min_tokens`, or `bad_words` also slows generation.

**Sampling.** `top_k`, `top_p`, `min_p`, `seed`, XTC, and mirostat act only when the request is sampled; otherwise, they are checked and ignored. `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `min_tokens`, `bad_words`, and DRY apply to greedy decoding too. DRY, XTC, and mirostat act only when their parameters are given.

| Parameter | What it does | Not set |
|---|---|---|
| `temperature` | Above 0: sample at this temperature. 0: greedy. | Greedy, or `--override-generation-config` |
| `top_k` | Sample only among the K most likely tokens; -1 or 0 means no limit. | No limit |
| `top_p` | Sample among the most likely tokens up to a total probability of P, in (0, 1]. | 1 |
| `min_p` | Drop tokens whose probability is below `min_p` times the top token's; in [0, 1]. | 0 |
| `seed` | The same seed gives the same output. | A new seed each time, returned in the response's `stbl.seed` |
| `n` | Number of answers, generated one after another (at most `--max-n`). | 1 |
| `repetition_penalty` | For tokens in the prompt or the output, divides a positive logit by r and multiplies a negative one by r. | 1 |
| `frequency_penalty`, `presence_penalty` | Subtract f × (times the token is in the output) + p × (1 if it is in the output). | 0 |
| `logit_bias` | `{token id: value}`; the value is added to that token's logit. | None |
| `min_tokens` | The answer cannot end before N tokens. | 0 |
| `bad_words` | These words are never generated. | None |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | DRY: a token that would extend a stretch repeating earlier text is penalized by m × b^(n − a) when n ≥ a, where m is `dry_multiplier`, b is `dry_base` (above 1), n is the stretch's length, and a is `dry_allowed_length`. `dry_penalty_last_n` is how many of the last tokens it looks at (-1: the whole context), and a stretch does not run across a `dry_sequence_breakers` string. | Off (`dry_multiplier` 0); 1.75, 2, -1, and `["\n", ":", "\"", "*"]` |
| `xtc_probability`, `xtc_threshold` | XTC: with probability p, drop every token whose probability is at least the threshold, except the least likely of them. With `draft_accept_ratio` below 1, it is a 400. | Off (`xtc_probability` 0); 0.1 |
| `mirostat`, `mirostat_tau`, `mirostat_eta` | Mirostat 1 or 2: cut the candidates to keep the surprise near the target τ, adjusting at rate η. With `top_k`, a `top_p` below 1, `min_p`, `xtc_probability`, a `draft_accept_ratio` below 1, or an output constraint, it is a 400. | Off (`mirostat` 0); 5.0, 0.1 |

**Output and tools.** A request takes one output constraint at most: `response_format`, a forced `tool_choice`, or one kind of `structured_outputs` (or its `guided_*` form). Two together are a 400.

| Parameter | What it does | Not set |
|---|---|---|
| `max_tokens` | Tokens to generate at most. | The rest of the context (`max_model_len` in `/v1/models` is `--ctx` minus 8) |
| `stop`, `stop_token_ids` | Generation stops at any of these; a stop string may span tokens. A stop string does not count in the reasoning; it counts everywhere else. In a tool call it ends the reply there, and the unfinished call is not returned. `finish_reason` is `stop`, and `stop_reason` gives the match. | None |
| `logprobs`, `top_logprobs` | The log probability of each output token, from the model before temperature; `top_logprobs` is at most 20. `/v1/completions` takes `logprobs` too. | None |
| `response_format` | `json_object` or `json_schema`: the content is JSON that the schema allows. A schema keyword that is not supported is a 400; `stbl/json_constraint.py` lists the supported ones. In thinking mode, the constraint starts where the thinking ends. | Free text |
| `structured_outputs.json`, `guided_json`, `json_schema` | The content is JSON that this schema allows; an empty schema allows any object. | None |
| `structured_outputs.json_object` | `true`: the content is a JSON object. | None |
| `structured_outputs.choice`, `guided_choice` | The answer is one of the given strings. | None |
| `structured_outputs.regex`, `guided_regex` | The whole answer matches this regular expression (Rust style; `.` matches a newline; `^` and `$` at the ends are dropped). Back-references, lookaround, `\b`, inline flags such as `(?i)`, and other features it lacks are a 400 that names them. | None |
| `structured_outputs.grammar`, `guided_grammar`, `grammar` | The answer follows a GBNF or EBNF grammar, starting from `root`. Direct left recursion works. Lark grammars, lookahead, indirect left recursion, and other features it lacks are a 400 that names them. | None |
| `tool_choice` | `auto`, `none`, `required`, or a named function. With the last two, the reply is JSON that the tool's schema allows, returned as `tool_calls`. | `auto` |
| `parallel_tool_calls` | `false`: a forced tool call gives only one call. | — |
| Tool-call arguments | Their types follow the tool's schema. In a stream, each call is sent whole, once it is complete. | — |
| `continue_final_message` | The last assistant message is the start of the answer, and the model continues it. | Off |

**Thinking and engine options.**

| Parameter | What it does | Not set |
|---|---|---|
| `chat_template_kwargs.enable_thinking`, `reasoning_effort`, `thinking_mode` | Thinking on or off, and its effort, as each model's chat template takes them. `reasoning_effort` also works at the top level of the request. | No thinking, or `--default-chat-template-kwargs` |
| `thinking_budget` | After N thinking tokens, the thinking is closed and the answer is generated. | No limit, or `--thinking-budget` |
| `draft_accept_ratio` | Below 1, a draft token (a guess that the model checks) is also accepted when its probability is at least R times the top token's. The output may then differ from the model's own; `usage.lenient_tokens` counts such tokens. It was measured faster with greedy decoding, and about 4% slower with sampling (`temperature` 0.7 or 1.0, on the 4-bit Qwen3.8-Flash-Next). At 1, the output is unchanged. | 1, or `--draft-accept-ratio` |
| `context_shift` | `true`: a conversation that does not fit drops its earliest turns (the system prompt and tools stay) instead of returning a 400. The answer is then to the shorter conversation. | Off, or `--context-shift` |
| `conversation_id` (or the `X-Conversation-Id` header) | Continues this conversation's engine state. Without it, the engine resumes from the longest saved session that matches the start of the prompt. | — |
