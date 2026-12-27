"""OpenAI's Responses API on serve.py's chat path: POST /v1/responses, GET and DELETE /v1/responses/{id}.

A request becomes a chat request (to_chat) and runs as one (Engine.chat: the same sessions, sampling, constraints and tool
parsing); its completion comes back as Response output items (reasoning, message, function_call), streamed as the API's events.

Request fields taken:
  input                 a string (one user message) or items: message (role user / assistant / system / developer; content a
                        string or parts input_text / output_text / input_image), function_call, function_call_output, reasoning
                        (its content / summary text becomes the next assistant message's reasoning)
  instructions          a system message first (not carried over to a later response, as the API has it)
  previous_response_id  the stored conversation of that response (its input and output) goes first
  store                 (default true) keep this response for previous_response_id and GET; false: not kept
  tools                 function; custom (a function of one string "input"; calls come back as custom_tool_call); namespace
                        (its functions as "<namespace>__<name>"); the tools the API's own servers run are skipped (ToolMap)
  tool_choice           "auto", "none", "required", {"type": "function" / "custom", "name"}
  parallel_tool_calls   false: a forced call ("required") is one call
  reasoning             effort: the chat template's reasoning effort; "none": no thinking. summary: echoed (the reasoning
                        comes back whole, as reasoning_text)
  text.format           text, json_object, json_schema (name, schema, strict): serve's response_format
  max_output_tokens, temperature, top_p, top_logprobs (with include "message.output_text.logprobs" or alone)
  truncation            "auto": serve's context shift; "disabled": a prompt that does not fit is a 400
  stream                the events of a response (created, in_progress, output_item.added, content_part.added, *.delta,
                        *.done, output_item.done, completed / incomplete; error then failed for an error after the start)
  metadata, user, prompt_cache_key, safety_identifier, service_tier, include, stream_options: taken, echoed or ignored
serve's own keys go through as on chat (seed, top_k, min_p, stop, penalties, DRY / XTC / mirostat, logit_bias,
chat_template_kwargs, structured_outputs, guided_*, grammar, json_schema, ...: CHAT_KEYS). The keys of other APIs with a field
here (response_format, logprobs, max_tokens, reasoning_effort, stop_sequences) and n above 1 are a 400 that says what to send
(REFUSED); max_completion_tokens (chat's) is the output limit when max_output_tokens is not given; a key none of these tables
knows is ignored.
A 400 names what is not taken: tool_choice allowed_tools and the built-in tools' forms, background, conversation, prompt,
input_file parts, item types without a chat form (built-in tool calls in the input are history only: skipped).
"""

import json
import threading
import time
import uuid
from collections import OrderedDict

CHAT_KEYS = ("seed", "top_k", "min_p", "stop", "stop_token_ids", "repetition_penalty", "frequency_penalty", "presence_penalty",
             "logit_bias", "min_tokens", "bad_words", "chat_template_kwargs", "thinking_budget", "draft_accept_ratio",
             "context_shift", "guided_choice", "structured_outputs", "dry_multiplier", "dry_base", "dry_allowed_length",
             "dry_penalty_last_n", "dry_sequence_breakers", "xtc_probability", "xtc_threshold", "mirostat", "mirostat_tau",
             "mirostat_eta", "guided_regex", "guided_grammar", "guided_json", "grammar", "json_schema")
NOT_TAKEN = ("background", "conversation", "prompt")
# The keys /v1/responses and /v1/messages know beyond their own fields: each one acts or is a 400 that says what to send. A key
# none of these tables names is ignored, as OpenAI-compatible servers do (a client library that adds a field keeps working).
#   CHAT_KEYS                passed to the chat path as they are, on both endpoints
#   MAPPED[endpoint]         read by that endpoint's own code into the chat request (serve.py messages())
#   REFUSED[endpoint][key]   (the values that change nothing and are let through, what the endpoint takes instead)
MAPPED = {"responses": (), "messages": ("response_format", "reasoning_effort", "output_format", "output_config")}
NO_LOGPROBS = 'returns no log probabilities: ask /v1/chat/completions, or /v1/responses with include ["message.output_text.logprobs"]'
REFUSED = {
    "responses": {
        "response_format": (({"type": "text"},), 'takes the output format as text.format: {"text": {"format": {"type": "json_object"}}}, '
                            'or {"text": {"format": {"type": "json_schema", "name": NAME, "schema": {...}}}}; send it there'),
        "logprobs": ((False, 0), 'gives log probabilities with include ["message.output_text.logprobs"] and top_logprobs; send those'),
        "n": ((1,), "gives one response; send n requests, or ask /v1/chat/completions for n choices"),
        "max_tokens": ((), "takes the output limit as max_output_tokens; send it there"),
        "reasoning_effort": ((), 'takes the effort as reasoning {"effort": ...}; send it there'),
        "stop_sequences": (([],), "takes stop strings as stop; send them there"),
    },
    "messages": {
        "stop": (([],), "takes stop strings as stop_sequences; send them there"),
        "chat_template_kwargs": (({},), 'sets the thinking with thinking {"type": "enabled" | "adaptive" | "disabled"} and its effort '
                                 "with reasoning_effort; send those"),
        "thinking_budget": ((), 'takes a thinking budget as thinking {"type": "enabled", "budget_tokens": N}; send it there'),
        "logprobs": ((False, 0), NO_LOGPROBS),
        "top_logprobs": ((0,), NO_LOGPROBS),
        "n": ((1,), "gives one message; send n requests, or ask /v1/chat/completions for n choices"),
        "parallel_tool_calls": ((True,), 'takes it as tool_choice {"type": "auto" | "any" | "tool", "disable_parallel_tool_use": true}; '
                                "send it there"),
    },
}


def out_limit(req):
    """A Responses request's output limit: max_output_tokens, else chat's max_completion_tokens (None: neither)."""
    return req.get("max_output_tokens") if req.get("max_output_tokens") is not None else req.get("max_completion_tokens")


def refuse_known(endpoint, req):
    """ValueError (a 400) for the first key of REFUSED[endpoint] that req gives with a value that changes something."""
    for k, (neutral, what) in REFUSED[endpoint].items():
        v = req.get(k)
        if v is not None and not any(v == x and isinstance(v, bool) == isinstance(x, bool) for x in neutral):
            raise ValueError(f"{k} {json.dumps(v)}: /v1/{endpoint} {what}")
CUSTOM_INPUT = "input"  # a custom tool's text, as the one string parameter of its function shim (vLLM's key)
CUSTOM_PARAMS = {"type": "object", "properties": {CUSTOM_INPUT: {"type": "string", "description": "The freeform text payload for this tool."}},
                 "required": [CUSTOM_INPUT]}
HISTORY_ONLY = ("web_search_call", "file_search_call", "image_generation_call", "code_interpreter_call")


class Store:
    """Responses kept for previous_response_id and GET, least recently used dropped past `cap` (0: none kept). Each keeps its
    response object and its conversation (the messages of its input, after its previous response's, and of its output; not
    its instructions) as a list of references to message dicts shared with the responses before it."""

    def __init__(self, cap):
        self.cap, self.items, self.lock = cap, OrderedDict(), threading.Lock()

    def put(self, rid, resp, msgs):
        if self.cap <= 0:
            return
        with self.lock:
            self.items[rid] = (resp, msgs)
            self.items.move_to_end(rid)
            while len(self.items) > self.cap:
                self.items.popitem(last=False)

    def get(self, rid):
        with self.lock:
            v = self.items.get(rid)
            if v is not None:
                self.items.move_to_end(rid)
            return v

    def delete(self, rid):
        with self.lock:
            return self.items.pop(rid, None) is not None


def _parts(content, where):
    """Chat content of a Responses message content: a string; text parts alone joined into one string; with images, a list of
    chat parts (text, image_url)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"{where}.content must be a string or a list of content parts")
    out = []
    for i, p in enumerate(content):
        t = p.get("type") if isinstance(p, dict) else None
        if t in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            out.append({"type": "text", "text": p.get("text") or ""})
        elif t == "refusal":
            out.append({"type": "text", "text": p.get("refusal") or ""})
        elif t == "input_image":
            if not p.get("image_url"):
                raise ValueError(f"{where}.content[{i}]: input_image by file_id is not supported (image_url is)")
            out.append({"type": "image_url", "image_url": {"url": p["image_url"]}})
        else:
            raise ValueError(f"{where}.content[{i}]: content type {t!r} is not supported")
    if all(p["type"] == "text" for p in out):
        return "".join(p["text"] for p in out)
    return out


def to_messages(items, dev="system"):
    """Chat messages of Responses input items. A reasoning item opens an assistant turn; an assistant message and the
    function_call items after it (with nothing but reasoning between) are one assistant message with tool_calls. A developer
    message takes the role dev: "developer" where the model's chat template takes it (serve.keeps_developer), else "system"."""
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    if not isinstance(items, list):
        raise ValueError("input must be a string or a list of items")
    msgs = []

    def turn():  # the assistant message items go into: the last one while it is open (no user / tool message after it)
        if msgs and msgs[-1]["role"] == "assistant" and msgs[-1].get("_open"):
            return msgs[-1]
        msgs.append({"role": "assistant", "content": "", "_open": True})
        return msgs[-1]
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"input[{i}] must be an object")
        t = it.get("type") or ("message" if "role" in it else None)
        if t == "message":
            role = it.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ValueError(f"input[{i}].role {role!r}: user, assistant, system or developer")
            c = _parts(it.get("content"), f"input[{i}]")
            if role == "assistant":
                a = turn()
                if a.get("tool_calls"):  # text after the calls: a new assistant message
                    a.pop("_open")
                    a = turn()
                text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c)
                a["content"] = (a["content"] + "\n\n" + text) if a["content"] else text
            else:
                msgs.append({"role": dev if role == "developer" else role, "content": c})
        elif t == "reasoning":
            src = it.get("content") or it.get("summary") or []
            r = "".join(p.get("text", "") for p in src if isinstance(p, dict))
            a = turn()
            if a["content"] or a.get("tool_calls"):  # reasoning after this turn's text: the next turn's
                a.pop("_open")
                a = turn()
            a["reasoning_content"] = a.get("reasoning_content", "") + r
        elif t in ("function_call", "custom_tool_call"):
            if not isinstance(it.get("name"), str) or not isinstance(it.get("call_id"), str):
                raise ValueError(f"input[{i}]: a {t} needs name and call_id")
            args = it.get("arguments") or "{}" if t == "function_call" else json.dumps({CUSTOM_INPUT: it.get("input") or ""}, ensure_ascii=False)
            turn().setdefault("tool_calls", []).append(
                {"id": it["call_id"], "type": "function", "function": {"name": flat(it.get("namespace"), it["name"]), "arguments": args}})
        elif t in ("function_call_output", "custom_tool_call_output"):
            if not isinstance(it.get("call_id"), str):
                raise ValueError(f"input[{i}]: a {t} needs call_id")
            out = it.get("output")
            msgs.append({"role": "tool", "tool_call_id": it["call_id"],
                         "content": out if isinstance(out, str) else _parts(out or [], f"input[{i}].output")})
        elif t in HISTORY_ONLY:  # a built-in tool's call, run by the API's own servers: history metadata (Ollama's reading)
            continue
        else:
            raise ValueError(f"input[{i}]: item type {t!r} is not supported (message, function_call, function_call_output, "
                             "custom_tool_call, custom_tool_call_output, reasoning are)")
    for m in msgs:
        m.pop("_open", None)
    return msgs


def lead_system(msgs):
    """The leading system messages (instructions first; developer messages where they are system messages: to_messages) as one
    system message: the chat templates take one, first."""
    k = 0
    while k < len(msgs) and msgs[k]["role"] == "system":
        k += 1
    if k <= 1:
        return msgs
    texts = [m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"]) for m in msgs[:k]]
    return [{"role": "system", "content": "\n\n".join(t for t in texts if t)}] + msgs[k:]


def flat(namespace, name):
    """A namespace's function as one chat function name (vLLM's flattening)."""
    return f"{namespace}__{name}" if namespace else name


def _function(t, name, where):
    if not isinstance(t.get("name"), str):
        raise ValueError(f"{where}: a function tool needs a name")
    f = {"name": name, "description": t.get("description") or "", "parameters": t.get("parameters") or {"type": "object", "properties": {}}}
    if t.get("strict") is not None:
        f["strict"] = t["strict"]
    return {"type": "function", "function": f}


class ToolMap:
    """The request's tools as the chat path's function tools, and the way back for the calls:
      function    as it is
      custom      (freeform text input) a function of one required string "input" (vLLM's shim); a call comes back as a
                  custom_tool_call with that string. A grammar format is not enforced (the text is the model's own)
      namespace   its function tools, each named "<namespace>__<name>" (vLLM's flattening); a call comes back as a
                  function_call with name and namespace
      other       (web_search, file_search, code_interpreter, image_generation, mcp, computer use, local_shell, shell,
                  apply_patch, tool_search, ...: tools the API's own servers run) skipped and logged, as vLLM and llama.cpp
                  skip them; they are not echoed in the response's tools. strict (--responses-strict-tools): a 400 instead
    """

    def __init__(self, tools, strict=False):
        self.chat, self.kept, self.skipped, self.custom, self.ns = [], [], [], set(), {}
        if tools is None:
            return
        if not isinstance(tools, list):
            raise ValueError("tools must be a list")
        for i, t in enumerate(tools):
            typ = t.get("type") if isinstance(t, dict) else None
            if typ == "function":
                self.chat.append(_function(t, t.get("name"), f"tools[{i}]"))
            elif typ == "custom":
                if not isinstance(t.get("name"), str):
                    raise ValueError(f"tools[{i}]: a custom tool needs a name")
                self.custom.add(t["name"])
                self.chat.append({"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                                                   "parameters": CUSTOM_PARAMS}})
            elif typ == "namespace" and isinstance(t.get("tools"), list):
                for j, c in enumerate(t["tools"]):
                    if isinstance(c, dict) and c.get("type") == "function" and isinstance(c.get("name"), str):
                        self.ns[flat(t.get("name"), c["name"])] = (t.get("name"), c["name"])
                        self.chat.append(_function(c, flat(t.get("name"), c["name"]), f"tools[{i}].tools[{j}]"))
            else:
                if strict:
                    raise ValueError(f"tools[{i}]: tool type {typ!r} is not supported (function, custom, namespace are)")
                self.skipped.append(typ)
                continue
            self.kept.append(t)

    def item(self, call):
        """The output item of a chat tool call {"id", "function": {"name", "arguments"}}."""
        name, args = call["function"]["name"], call["function"]["arguments"]
        if name in self.custom:
            try:
                v = json.loads(args).get(CUSTOM_INPUT, "")
            except (ValueError, AttributeError):
                v = args
            return {"type": "custom_tool_call", "id": "ctc_" + uuid.uuid4().hex[:24], "call_id": call["id"], "name": name,
                    "input": v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}
        it = {"type": "function_call", "id": "fc_" + uuid.uuid4().hex[:24], "call_id": call["id"], "name": name, "arguments": args,
              "status": "completed"}
        if name in self.ns:
            it["namespace"], it["name"] = self.ns[name]
        return it


def tool_choice_of(tc):
    if tc is None or tc in ("auto", "none", "required"):
        return tc
    if isinstance(tc, dict) and tc.get("type") in ("function", "custom") and isinstance(tc.get("name"), str):
        return {"type": "function", "function": {"name": flat(tc.get("namespace"), tc["name"])}}
    raise ValueError(f"tool_choice {json.dumps(tc)} is not supported (\"auto\", \"none\", \"required\", {{\"type\": \"function\" or "
                     "\"custom\", \"name\": ...}} are)")


def format_of(text):
    """serve's response_format of text.format (None: plain text)."""
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ValueError("text must be an object")
    f = text.get("format")
    if f is None or (isinstance(f, dict) and f.get("type") == "text"):
        return None
    if isinstance(f, dict) and f.get("type") == "json_object":
        return {"type": "json_object"}
    if isinstance(f, dict) and f.get("type") == "json_schema":
        if not isinstance(f.get("schema"), dict):
            raise ValueError("text.format json_schema needs a schema")
        return {"type": "json_schema", "json_schema": {"name": f.get("name") or "response", "schema": f["schema"],
                                                       **({"strict": f["strict"]} if f.get("strict") is not None else {})}}
    raise ValueError(f"text.format {json.dumps(f)} is not supported (text, json_object, json_schema are)")


def to_chat(req, store, tm, dev="system"):
    """(chat request, the conversation before its instructions: previous response's and this input's messages); tm: the
    request's ToolMap; dev: a developer message's role (to_messages)."""
    for k in NOT_TAKEN:
        if req.get(k):
            raise ValueError(f"{k} is not supported")
    refuse_known("responses", req)
    prev = []
    if req.get("previous_response_id") is not None:
        got = store.get(req["previous_response_id"])
        if got is None:
            raise ValueError(f"Previous response with id '{req['previous_response_id']}' not found.")
        prev = got[1]
    conv = prev + to_messages(req.get("input") if req.get("input") is not None else [], dev)
    if not conv:
        raise ValueError("input is required")
    instr = req.get("instructions")
    if instr is not None and not isinstance(instr, str):
        raise ValueError("instructions must be a string")
    msgs = lead_system(([{"role": "system", "content": instr}] if instr else []) + conv)
    chat = {"messages": msgs, "tools": tm.chat or None}
    tc = tool_choice_of(req.get("tool_choice"))
    if tc is not None:
        chat["tool_choice"] = tc
    if req.get("parallel_tool_calls") is not None:
        chat["parallel_tool_calls"] = bool(req["parallel_tool_calls"])
    rf = format_of(req.get("text"))
    if rf is not None:
        chat["response_format"] = rf
    r = req.get("reasoning")
    if r is not None:
        if not isinstance(r, dict):
            raise ValueError("reasoning must be an object")
        e = r.get("effort")
        if e == "none":
            chat["chat_template_kwargs"] = {"enable_thinking": False}
        elif e is not None:
            chat["reasoning_effort"] = e
    for k, v in (("max_tokens", out_limit(req)), ("temperature", req.get("temperature")), ("top_p", req.get("top_p"))):
        if v is not None:
            chat[k] = v
    k = req.get("top_logprobs")
    if k is not None or "message.output_text.logprobs" in (req.get("include") or []):
        chat["logprobs"], chat["top_logprobs"] = True, k or 0
    if req.get("truncation") is not None:
        if req["truncation"] not in ("auto", "disabled"):
            raise ValueError("truncation must be \"auto\" or \"disabled\"")
        chat["context_shift"] = req["truncation"] == "auto"
    for k in CHAT_KEYS:
        if req.get(k) is not None and k not in chat:
            chat[k] = req[k] if k != "chat_template_kwargs" else {**req[k], **chat.get(k, {})}
    if isinstance(chat.get("chat_template_kwargs"), dict) and r is not None and r.get("effort") == "none":
        chat["chat_template_kwargs"]["enable_thinking"] = False
    return chat, conv


def reasoning_tokens(out, think_end, thinking):
    if not thinking:
        return 0
    return out.index(think_end) if think_end in out else len(out)


class Events:
    """A response's stream events (each with its sequence_number) and its output items, built as the completion grows."""

    def __init__(self, h, resp, tm):
        self.h, self.resp, self.seq, self.items, self.open, self.tm = h, resp, 0, [], None, tm  # open: the item being streamed
        self.cbuf = ""  # a custom call's arguments so far

    def send(self, typ, **fields):
        self.h.event(typ, {"type": typ, "sequence_number": self.seq, **fields})
        self.seq += 1

    def start(self):
        self.send("response.created", response=self.resp)
        self.send("response.in_progress", response=self.resp)

    def item(self, kind, **extra):
        """Opens a new output item (closing the open one)."""
        self.close()
        oi = len(self.items)
        name = extra.get("name")
        if kind == "function_call" and name in self.tm.custom:  # a custom tool's call: its input comes whole at the end
            kind, self.cbuf = "custom_tool_call", ""
        iid = {"reasoning": "rs_", "message": "msg_", "function_call": "fc_", "custom_tool_call": "ctc_"}[kind] + uuid.uuid4().hex[:24]
        if kind == "reasoning":
            it = {"type": "reasoning", "id": iid, "summary": [], "content": [], "status": "in_progress"}
        elif kind == "message":
            it = {"type": "message", "id": iid, "status": "in_progress", "role": "assistant", "content": []}
        elif kind == "custom_tool_call":
            it = {"type": "custom_tool_call", "id": iid, "call_id": extra["call_id"], "name": name, "input": ""}
        else:
            it = {"type": "function_call", "id": iid, "call_id": extra["call_id"], "name": name, "arguments": "", "status": "in_progress"}
            if name in self.tm.ns:
                it["namespace"], it["name"] = self.tm.ns[name]
        self.items.append(it)
        self.open = it
        self.send("response.output_item.added", output_index=oi, item=json.loads(json.dumps(it)))
        if kind in ("reasoning", "message"):
            part = {"type": "reasoning_text", "text": ""} if kind == "reasoning" else {"type": "output_text", "text": "", "annotations": []}
            self.send("response.content_part.added", item_id=iid, output_index=oi, content_index=0, part=part)
            it["content"].append(dict(part))
        return it

    def delta(self, kind, text, logprobs=None):
        """Text of the open reasoning / message item (a new one when the open item is another), as the parsed message has it
        (the stream's Streamer takes off the chat template's white space, Format.edges)."""
        if not text:
            return
        it = self.open if self.open is not None and self.open["type"] == kind else None
        if it is None:
            it = self.item(kind)
        oi = len(self.items) - 1
        if kind == "reasoning":
            it["content"][0]["text"] += text
            self.send("response.reasoning_text.delta", item_id=it["id"], output_index=oi, content_index=0, delta=text)
        else:
            it["content"][0]["text"] += text
            self.send("response.output_text.delta", item_id=it["id"], output_index=oi, content_index=0, delta=text,
                      logprobs=logprobs or [])

    def args(self, piece):
        it = self.open
        if it["type"] == "custom_tool_call":
            self.cbuf += piece
            return
        it["arguments"] += piece
        self.send("response.function_call_arguments.delta", item_id=it["id"], output_index=len(self.items) - 1, delta=piece)

    def close(self, status="completed"):
        it, self.open = self.open, None
        if it is None:
            return
        oi = self.items.index(it)
        if it["type"] == "reasoning":
            t = it["content"][0]["text"]
            self.send("response.reasoning_text.done", item_id=it["id"], output_index=oi, content_index=0, text=t)
            self.send("response.content_part.done", item_id=it["id"], output_index=oi, content_index=0, part=it["content"][0])
        elif it["type"] == "message":
            p = it["content"][0]
            self.send("response.output_text.done", item_id=it["id"], output_index=oi, content_index=0, text=p["text"],
                      logprobs=p.get("logprobs") or [])
            self.send("response.content_part.done", item_id=it["id"], output_index=oi, content_index=0, part=p)
        elif it["type"] == "custom_tool_call":
            it["input"] = self.tm.item({"id": it["call_id"], "function": {"name": it["name"], "arguments": self.cbuf}})["input"]
            if it["input"]:
                self.send("response.custom_tool_call_input.delta", item_id=it["id"], output_index=oi, delta=it["input"])
            self.send("response.custom_tool_call_input.done", item_id=it["id"], output_index=oi, input=it["input"])
        else:
            self.send("response.function_call_arguments.done", item_id=it["id"], output_index=oi, arguments=it["arguments"])
        if it["type"] != "custom_tool_call":
            it["status"] = status if it["type"] != "reasoning" else "completed"
        self.send("response.output_item.done", output_index=oi, item=it)


def output_items(msg, finish, lp_entries, tm):
    """The output items of a final chat message (not streamed)."""
    items = []
    if msg.get("reasoning_content"):
        items.append({"type": "reasoning", "id": "rs_" + uuid.uuid4().hex[:24], "summary": [],
                      "content": [{"type": "reasoning_text", "text": msg["reasoning_content"]}], "status": "completed"})
    if msg.get("content") or not msg.get("tool_calls"):
        part = {"type": "output_text", "text": msg.get("content") or "", "annotations": []}
        if lp_entries is not None:
            part["logprobs"] = lp_entries
        items.append({"type": "message", "id": "msg_" + uuid.uuid4().hex[:24], "status": "incomplete" if finish == "length" else "completed",
                      "role": "assistant", "content": [part]})
    items += [tm.item(c) for c in msg.get("tool_calls") or []]
    return items


def assistant_of(items):
    """The chat message a response's output items stand for (the stored conversation's next message)."""
    m = {"role": "assistant", "content": ""}
    for it in items:
        if it["type"] == "reasoning":
            m["reasoning_content"] = "".join(p["text"] for p in it["content"])
        elif it["type"] == "message":
            m["content"] = "".join(p.get("text", "") for p in it["content"])
        elif it["type"] in ("function_call", "custom_tool_call"):
            args = it["arguments"] if it["type"] == "function_call" else json.dumps({CUSTOM_INPUT: it["input"]}, ensure_ascii=False)
            m.setdefault("tool_calls", []).append({"id": it["call_id"], "type": "function",
                                                   "function": {"name": flat(it.get("namespace"), it["name"]), "arguments": args}})
    return m


def shell(req, rid, created, model, tm):
    """The response object's fields that echo the request (status in_progress, no output yet; the tools taken)."""
    return {"id": rid, "object": "response", "created_at": created, "status": "in_progress", "error": None, "incomplete_details": None,
            "instructions": req.get("instructions"), "max_output_tokens": out_limit(req), "model": model,
            "output": [], "parallel_tool_calls": req.get("parallel_tool_calls", True), "previous_response_id": req.get("previous_response_id"),
            "reasoning": {"effort": (req.get("reasoning") or {}).get("effort"), "summary": (req.get("reasoning") or {}).get("summary")},
            "store": req.get("store", True), "temperature": req.get("temperature"), "text": req.get("text") or {"format": {"type": "text"}},
            "tool_choice": req.get("tool_choice") or "auto", "tools": tm.kept, "top_p": req.get("top_p"),
            "truncation": req.get("truncation") or "disabled", "usage": None, "user": req.get("user"), "metadata": req.get("metadata") or {}}


def handle(h, S, req, sid, stream, given):
    """POST /v1/responses on Handler h (serve module S), inside the engine's exclusive section."""
    eng = h.eng
    tm = ToolMap(req.get("tools"), h.strict_tools)
    try:
        chat, conv = to_chat(req, h.resp_store, tm, "developer" if eng.dev_keeps else "system")
    except S.SHAPE_ERRORS as e:
        raise ValueError(f"input: not a Responses request ({type(e).__name__}: {e})") from None
    if tm.skipped:
        S.log(f"{sid} response: tools skipped (run by the API's own servers, not here): {', '.join(map(str, tm.skipped))}")
    rid, created = "resp_" + uuid.uuid4().hex[:24], int(time.time())
    resp = shell(req, rid, created, S.served_name(req), tm)
    think = eng.think_of(chat)
    tools, calls = chat.get("tools"), S.tool_choice(chat)
    forced = S.gen_opts.forced_tools(tools, chat.get("tool_choice"), chat.get("parallel_tool_calls", True))
    emit, ev = None, None
    if stream:
        ev = h.resp_events = Events(h, resp, tm)
        sm = S.Streamer(eng, think, tools, calls, eng.stopper_of(chat, think), edges=True)
        lp_sent = [0]

        def emit(out):
            if sm.first:
                sm.first = False
                ev.start()
            ch = eng.last_choice
            lp = None
            if ch is not None and ch.k is not None and len(ch.lp) > lp_sent[0]:
                lp = S.logprob_entries(eng.tok, ch.lp[lp_sent[0]:])
                lp_sent[0] = len(ch.lp)
            for k, v in sm.deltas(out):
                if k == "reasoning_content":
                    ev.delta("reasoning", v)
                elif not forced:
                    ev.delta("message", v, lp)
                    lp = None
            for tc in sm.tool_deltas(out):
                if "id" in tc:
                    ev.item("function_call", call_id=tc["id"], name=tc["function"]["name"])
                if tc["function"].get("arguments"):
                    ev.args(tc["function"]["arguments"])
    chat["stream"] = stream  # the request's own: a stream's long prefill goes in pieces (Engine.turn)
    out, st = eng.chat(chat, sid, emit, given, h.alive)
    ch = eng.last_choice
    lp = ch.lp if ch is not None and ch.k is not None else None
    msg = eng.parse(out, think, tools, calls, st["stop_reason"], eng.stops_after(chat, think))
    if forced:  # the JSON reply read as the calls (none when it was cut short)
        msg["tool_calls"] = S.gen_opts.forced_calls(msg.get("content") or "", forced[1])
        for j, c in enumerate(msg["tool_calls"]):
            c["id"], c["index"] = f"call_{uuid.uuid4().hex[:24]}", j
        if msg["tool_calls"]:
            msg["content"] = ""
    finish = "tool_calls" if msg.get("tool_calls") else ("stop" if st["eos"] or st["stop_reason"] is not None else "length")
    S.log(f"{st['conversation_id']} response {st['how']}: {json.dumps(st)}")
    te = eng.think_end_id() if eng.E.thinks(think) else None
    usage = {"input_tokens": st["prompt_tokens"], "input_tokens_details": {"cached_tokens": st["cached_tokens"]},
             "output_tokens": st["gen_tokens"], "output_tokens_details": {"reasoning_tokens": reasoning_tokens(out, te, te is not None)},
             "total_tokens": st["prompt_tokens"] + st["gen_tokens"]}
    if "lenient_tokens" in st:
        usage["lenient_tokens"] = st["lenient_tokens"]
    if not stream:
        items = output_items(msg, finish, S.logprob_entries(eng.tok, lp) if lp is not None else None, tm)
    else:
        for k, v in sm.deltas(out + ([] if out[-1] in eng.eos_ids else [eng.eos])):  # what was held back, now final
            if k == "reasoning_content":
                ev.delta("reasoning", v)
            elif not forced:
                ev.delta("message", v)
        if forced and not msg["tool_calls"] and msg.get("content"):  # cut short: the JSON so far, as text
            ev.delta("message", msg["content"])
        for tc in sm.final_tool_deltas(msg):
            if "id" in tc:
                ev.item("function_call", call_id=tc["id"], name=tc["function"]["name"])
            if tc["function"].get("arguments"):
                ev.args(tc["function"]["arguments"])
        if forced:
            for c in msg["tool_calls"]:
                ev.item("function_call", call_id=c["id"], name=c["function"]["name"])
                ev.args(c["function"]["arguments"])
        if not any(it["type"] in ("message", "function_call", "custom_tool_call") for it in ev.items):  # an empty answer: an empty message, as not streamed
            ev.item("message")
        if lp is not None and ev.open is not None and ev.open["type"] == "message":
            ev.open["content"][0]["logprobs"] = S.logprob_entries(eng.tok, lp)
        ev.close("incomplete" if finish == "length" else "completed")
        items = ev.items
    resp.update(status="incomplete" if finish == "length" else "completed", output=items, usage=usage,
                incomplete_details={"reason": "max_output_tokens"} if finish == "length" else None,
                stbl={**st, "skipped_tools": tm.skipped} if tm.skipped else st)
    resp["completed_at"] = int(time.time()) if finish != "length" else None
    if req.get("store", True):
        h.resp_store.put(rid, resp, conv + [assistant_of(items)])
    if not stream:
        return h.reply(200, resp)
    ev.send("response.incomplete" if finish == "length" else "response.completed", response=resp)


def stream_error(h, code, msg):
    """An error after the stream started: the error event, then response.failed (of a response with no output when the stream
    started before it: a keep-alive line while the request waited or its prompt was prefilled)."""
    ev = getattr(h, "resp_events", None)
    if ev is None:
        ev = h.resp_events = Events(h, {"id": "resp_" + uuid.uuid4().hex[:24], "object": "response", "created_at": int(time.time()),
                                        "status": "in_progress", "error": None, "output": []}, None)
    ev.send("error", code=str(code), message=msg, param=None)
    ev.resp.update(status="failed", error={"code": "server_error" if code >= 500 else "invalid_request_error", "message": msg})
    ev.send("response.failed", response=ev.resp)
