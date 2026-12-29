"""DeepSeek-V4.1's chat format (models/deepseek_v41/chat.py, tools.py) against the checkpoint's own encoding/encoding.py: the
reasoning efforts as encode_messages renders them; the histories serve.py keeps a checkpoint at, each the start of its prompt and
of every later prompt of the conversation (as text, and as ids with the checkpoint's tokenizer.json); the request's tools, as
DeepSeek's own conversion library writes them; the tool calls of a growing completion. Then serve.py on test_serve.py's stand-in
library with this encoding: requests with each effort, Anthropic's output_config.effort, a conversation resumed at its history
checkpoints and at a message checkpoint, streamed tool calls.

No GPU, no weights, no port. Each check prints PASS / FAIL; a counter-example (the earlier code or a broken variant) must make its
check fail ("caught"). Exit status 0 only when every check passes and every counter-example is caught.
usage: test_ds_chat.py [CHECKPOINT_DIR]   (encoding/encoding.py, tokenizer.json; default STBL_DS or ~/models/DeepSeek-V4.1-Flash-1214)
"""

import contextlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as T  # noqa: E402  (its stand-in library, say / caught)
import tool_calls  # noqa: E402

say, caught = T.say, T.caught
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("STBL_DS", "~/models/DeepSeek-V4.1-Flash-1214"))


def load(name):
    spec = importlib.util.spec_from_file_location(f"ds_{name}", os.path.join(HERE, "models", "deepseek_v41", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if not os.path.isfile(os.path.join(CKPT, "encoding", "encoding.py")):
    print("SKIP every check: no official encoding", flush=True)
    sys.exit(f"{CKPT}: no encoding/encoding.py (the DeepSeek-V4.1 checkpoint directory)")
C, TL = load("chat"), load("tools")
chat = C.Chat(CKPT)
tools = TL.Tools(chat)
E = chat.E
FORMAT = types.SimpleNamespace(read=lambda text, how, *a: tool_calls.read(tools, text, how, *a))
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "the weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "ns::lookup", "description": "a namespaced tool", "parameters": {"type": "object"}}}]
SYS = {"role": "system", "content": "You are a careful assistant. Answer briefly."}


def u(t):
    return {"role": "user", "content": t}


def a(t, r=None, calls=None):
    m = {"role": "assistant", "content": t}
    if r is not None:
        m["reasoning_content"] = r
    if calls:
        m["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(x)}} for i, (n, x) in enumerate(calls)]
    return m


def tool(i, t):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": t}


CALLS = [("get_weather", {"city": "Paris", "days": 3}), ("ns::lookup", {"q": "x"})]
CONVS = {
    "plain": [SYS, u("first question"), a("first answer", "thought one"), u("second"), a("second answer", "thought two"), u("third")],
    "no_system": [u("hello"), a("hi there", "greet"), u("and now?")],
    "tools": [{**SYS, "tools": TOOLS}, u("weather in Paris?"), a("Let me look.", "need the tool", CALLS), tool(0, "sunny"), tool(1, "found"),
              a("It is sunny.", "read the results"), u("tomorrow?")],
    "tool_then_user": [{**SYS, "tools": TOOLS}, u("weather in Paris?"), a("Let me look.", "need the tool", CALLS), tool(0, "sunny"), tool(1, "found"),
                       u("never mind, tell me a joke"), a("Knock knock.", "a joke"), u("who is there?")],
    "mid_system": [SYS, u("one"), a("ans one", "r1"), {"role": "system", "content": "be terse"}, u("two")],
}
MODES = ["chat", "thinking", "thinking:low", "thinking:high", "thinking:max", "thinking:60"]


def official(msgs, mode):
    """encode_messages with the mode's effort ("thinking:<effort>": reasoning_effort, digits as an integer)."""
    base, _, eff = mode.partition(":")
    eff = int(eff) if eff.isdigit() else eff or None
    return E.encode_messages(msgs, thinking_mode=base, **({"reasoning_effort": eff} if eff is not None else {}))


def prompts(conv):
    """The prompts of a conversation: its messages up to each user (or tool-result) message that an answer follows."""
    return [conv[:j + 1] for j, m in enumerate(conv) if m["role"] in ("user", "tool") and (j + 1 == len(conv) or conv[j + 1]["role"] == "assistant")]


def check_efforts():
    rows, bad = [], []
    for name, conv in CONVS.items():
        for mode in MODES:
            ok = all(chat.encode(p, mode) == official(p, mode) for p in prompts(conv))
            rows.append(f"{name} {mode}")
            bad += [] if ok else [f"{name} {mode}"]
    say("effort.as_official", not bad, f"{len(rows)} cases; differ: {bad}")
    p = CONVS["plain"]
    levels = {mode: chat.encode(p, mode).count(f"Reasoning Effort: {n} ") for mode, n in
              (("thinking", 75), ("thinking:low", 50), ("thinking:high", 75), ("thinking:max", 100), ("thinking:60", 60))}
    say("effort.rendered", all(v == 1 for v in levels.values()) and "Reasoning Effort" not in chat.encode(p, "chat")
        and chat.encode(p, "thinking") == E.encode_messages(p, thinking_mode="thinking"), f"{levels}")
    errs = {}
    for mode in ("thinking:medium", "thinking:0", "thinking:101", "thinking:", "chat:low", "thinking:-5", "nothing"):
        try:
            chat.encode(p, mode)
            errs[mode] = "rendered"
        except ValueError as e:
            errs[mode] = f"ValueError {str(e)[:40]}"
        except Exception as e:  # noqa: BLE001
            errs[mode] = type(e).__name__
    say("effort.bad_values", all(v.startswith("ValueError") for v in errs.values()), f"{errs}")
    try:  # the reproduction: the earlier chat.py passed the engine's "thinking:<effort>" to encode_messages as its thinking_mode
        E.encode_messages(p, thinking_mode="thinking:low")
        old = "rendered"
    except AssertionError as e:
        old = f"AssertionError {e}"
    caught("effort.earlier_passes_level_as_mode", old.startswith("AssertionError"), old)


def check_parts():
    """The content parts encoding.py reads, each prompt as it writes it; every other type a ValueError that names it."""
    img = "data:image/png;base64,iVBORw0KGgo="
    src = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    text, url = {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": img}}
    own = [text, url, {"type": "image_url", "image_url": img}, {"type": "image", "source": src}, {"type": "image", "url": img}, {"type": "image", "data": "iVBORw0KGgo="}]
    result = lambda *p: {"type": "tool_result", "tool_use_id": "c0", "content": list(p)}  # noqa: E731
    used = [u("go"), a("", None, CALLS[:1])]
    same = [[u([text, p])] for p in own] + [used + [u([result(text, p), text])] for p in own] + [used + [{**tool(0, ""), "content": [text, p]}] for p in own] + \
        [used + [u([{**result(), "content": "sunny"}])], [{"role": "system", "content": [text]}, u("x")], [u("x"), a([text, text]), u([text])]]
    bad = [i for i, m in enumerate(same) for mode in ("chat", "thinking") if chat.encode(m, mode) != E.encode_messages(m, thinking_mode=mode)]
    say("parts.as_official", not bad, f"{len(same)} conversations, 2 modes; differ: {bad}")
    short = [({"image": img}, own[4]), ({"type": "image", "image": img}, own[4]), ({"image_url": {"url": img}}, url), ({"text": "look"}, text)]
    bad = [p for p, w in short if chat.encode([u([text, p])]) != E.encode_messages([u([text, w])], thinking_mode="chat")]
    say("parts.short_forms", not bad, f"{len(short)} forms; differ: {[str(p)[:60] for p in bad]}")
    other = [{"type": "document", "source": {"type": "text", "data": "the file"}}, {"type": "file", "file": {}}, {"type": "input_file", "file_data": "x"}, {"type": "input_text", "text": "x"}, {"type": "made_up"}, {"x": 1},
             {"type": "video", "video": "x"}, {"type": "input_audio", "input_audio": {}}]

    def taken():
        out = []
        for p in other:
            for where, m in (("user", [u([text, p])]), ("system", [{"role": "system", "content": [text, p]}, u("x")]), ("assistant", [u("x"), a([text, p]), u("y")]),
                             ("tool_result", used + [u([result(text, p)])]), ("tool", used + [{**tool(0, ""), "content": [text, p]}])):
                try:
                    out.append((where, p.get("type"), "Unsupported" in chat.encode(m)))
                except ValueError as x:
                    if f"{p.get('type') or 'untyped'} parts: the server takes" not in str(x):
                        out.append((where, p.get("type"), str(x)))
        return out
    bad = taken()
    say("parts.refused", not bad, f"{len(other)} types, 5 places; {bad}")
    with T.put(C, _normalize_blocks=lambda blocks, results: blocks):
        bad = taken()
    caught("parts.unsupported_in_the_prompt", len(bad) == 5 * len(other) and sum(x[2] is True for x in bad) == 3 * len(other), f"{len(bad)} taken, {sum(x[2] is True for x in bad)} as [Unsupported ...]")


def check_parse():
    done = "plan it" + E.thinking_end_token + "The answer." + E.eos_token
    same = {m: tools.parse(done, m) == tools.parse(done, "thinking") for m in ("thinking:low", "thinking:max", "thinking:60")}
    say("parse.levels_as_thinking", all(same.values()) and tools.parse(done, "thinking")["reasoning_content"] == "plan it", f"{same}")
    try:
        r = E.parse_message_from_completion_text(done, "thinking:low")  # counter-example: the level passed on as the mode
        old = r["reasoning_content"] == "plan it"
    except AssertionError:
        old = False
    caught("parse.earlier_level_as_mode", not old, "the encoder reads thinking:low as not thinking")


def ids_of():
    path = os.path.join(CKPT, "tokenizer.json")
    if not os.path.isfile(path):
        return None
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(path)
    return lambda s: t.encode(s, add_special_tokens=True).ids


def check_history():
    ids, native = ids_of(), hasattr(chat, "history_ids")  # native: the encoder makes the ids, a history's end where any message may follow
    rows, bad, bad_ids, none = 0, [], [], []
    for name, conv in CONVS.items():
        for mode in MODES:
            texts = [chat.encode(p, mode) for p in prompts(conv)]
            tids = [chat.encode_ids(p, mode) for p in prompts(conv)] if native else [ids(t) for t in texts] if ids else None
            for j in range(1, len(conv) + 1):
                h = chat.history(conv[:j], mode)
                later = [k for k, p in enumerate(prompts(conv)) if len(p) >= j]
                if h is None:
                    none.append((name, mode, j)) if any(m["role"] == "user" for m in conv[:j]) else None
                    continue
                rows += 1
                if not all(texts[k].startswith(h) and len(texts[k]) > len(h) for k in later):
                    bad.append((name, mode, j))
                if ids and (native or not (j < len(conv) and {conv[j]["role"], conv[j - 1]["role"]} <= {"user", "tool"})):  # (else a tool
                    hi = chat.history_ids(conv[:j], mode) if native else ids(h)  # result's block goes on as text: no checkpoint there)
                    if not all(tids[k][:len(hi)] == hi for k in later):
                        bad_ids.append((name, mode, j))
    say("history.starts_every_later_prompt", rows > 0 and not bad and not none,
        f"{rows} histories (every boundary after a user message), not the start of a later prompt: {bad[:4]}; none: {none[:4]}")
    say("history.ids", ids is not None and not bad_ids, "no tokenizer.json" if ids is None else f"tokenized: not a prefix {bad_ids[:4]}")
    # counter-examples: the prompt itself (its generation prompt kept), and an answer's history as the encoder renders it
    # without a later message (the thinking mode keeps that answer's reasoning, which a later prompt drops)
    p = CONVS["plain"]
    gen = chat.encode(p[:2], "thinking")
    caught("history.with_generation_prompt", not chat.encode(p[:4], "thinking").startswith(gen), "the prompt's <think> is not in the next one")
    caught("history.answer_as_rendered_alone", not chat.encode(p[:4], "thinking").startswith(E.encode_messages(p[:3], thinking_mode="thinking")),
           "the answer's reasoning is dropped later")


# ---- the tools as deepseek-recipe writes them, the conversion library DeepSeek publishes (version 0.2.0): in
# deepseek-recipe-encoding/src/v4/mod.rs, tool_definition_json,
#   46: fn tool_definition_json(tool: &ToolDefinition) -> serde_json::Value {
#   47:     serde_json::json!({
#   48:         "name": tool.name,
#   49:         "description": tool.description.as_deref().unwrap_or_default(),
#   50:         "parameters": tool.parameters,
#   51:     })
#   52: }
# in deepseek-recipe/src/protocol/client_tools.rs, "parameters: parameters.unwrap_or_else(|| serde_json::json!({}))" (78), and in
# deepseek-recipe-core/src/json.rs, stringify_python_style (", ", ": ", text not escaped to ASCII). What is expected is written out.
W = '{"type": "object", "properties": {"city": {"type": "string"}}}'
P = json.loads(W)
D = '{"name": "f", "description": "d", "parameters": ' + W + "}"
WS = '{"type": "object", "properties": {"city": {"type": "string"}}, "additionalProperties": false, "required": ["city"]}'  # strict true
DS = '{"name": "f", "description": "d", "parameters": ' + WS + "}"
RECIPE = {  # case: (the request's function, its line in the prompt)
    "three": ({"name": "f", "description": "d", "parameters": P}, D),
    "strict_false": ({"name": "f", "description": "d", "parameters": P, "strict": False}, D),
    "strict_first": ({"strict": False, "name": "f", "description": "d", "parameters": P}, D),
    "other_order": ({"parameters": P, "description": "d", "name": "f"}, D),
    "other_fields": ({"name": "f", "description": "d", "parameters": P, "cache_control": {"type": "ephemeral"}, "title": "F"}, D),
    "no_description": ({"name": "f", "parameters": P}, '{"name": "f", "description": "", "parameters": ' + W + "}"),
    "null_description": ({"name": "f", "description": None, "parameters": P}, '{"name": "f", "description": "", "parameters": ' + W + "}"),
    "no_parameters": ({"name": "f", "description": "d"}, '{"name": "f", "description": "d", "parameters": {}}'),
    "null_parameters": ({"name": "f", "description": "d", "parameters": None}, '{"name": "f", "description": "d", "parameters": {}}'),
    "strict_true": ({"name": "f", "description": "d", "parameters": P, "strict": True}, DS),
    "strict_no_parameters": ({"name": "f", "description": "d", "strict": True},
                             '{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}, "additionalProperties": false, "required": []}}'),
    "name_only": ({"name": "f"}, '{"name": "f", "description": "", "parameters": {}}'),
    "keys_and_text": ({"name": "f", "description": 'a/b \\ "q"\n\t\x01 \u4e2d\u6587', "parameters": {"z": 1.0, "a": [True, None, 1e-05, {}, []], "type": "object"}},
                      '{"name": "f", "description": "a/b \\\\ \\"q\\"\\n\\t\\u0001 \u4e2d\u6587", "parameters": {"z": 1.0, "a": [true, null, 1e-05, {}, []], "type": "object"}}'),
}
# Not as the library, on purpose: its JSON reader rounds a float of 16 or 17 digits and an integer past 64 bits; here they are as sent.
OURS = {
    "long_float": ({"name": "f", "description": "d", "parameters": {"type": "object", "default": 96759732.47741477}},
                   '{"name": "f", "description": "d", "parameters": {"type": "object", "default": 96759732.47741477}}'),  # its: ...476
    "long_integer": ({"name": "f", "description": "d", "parameters": {"type": "object", "default": 18446744073709551616}},
                     '{"name": "f", "description": "d", "parameters": {"type": "object", "default": 18446744073709551616}}'),  # its: 1.8446744073709552e+19
}


# The parameters of a tool with "strict": true: what the library's json_schema.rs, compiled as it is, writes for them.
OB = lambda props, **k: {"type": "object", "properties": props, **k}  # noqa: E731
STRICT = {
    "order_and_keywords": (
        {"title": "T", "description": "o", "required": ["b", "a"], "$defs": {"x": {"type": "null"}}, "properties": {
            "b": {"minLength": 1, "enum": ["x", "\u4e2d"], "format": "uuid", "pattern": "^a", "default": "x", "description": "s", "type": "string"},
            "a": {"items": {"type": "integer", "multipleOf": 2, "maximum": 9, "minimum": -1, "default": 3, "const": 4, "enum": [1], "description": "i"},
                  "minItems": 1, "description": "l", "type": "array"}}, "type": "object"},
        '{"type": "object", "properties": {"b": {"type": "string", "description": "s", "pattern": "^a", "format": "uuid", "enum": ["x", "\u4e2d"]}, '
        '"a": {"type": "array", "items": {"type": "integer", "description": "i", "const": 4, "default": 3, "minimum": -1, "maximum": 9, "multipleOf": 2}, '
        '"description": "l"}}, "additionalProperties": false, "required": ["b", "a"], "description": "o"}'),
    "nested": (
        OB({"o": OB({"n": {"exclusiveMaximum": 1.5, "exclusiveMinimum": 0, "type": "number"}}, additionalProperties=False), "t": {"type": ["string", "null"], "enum": ["a"]},
            "u": {"description": "u", "anyOf": [{"type": "boolean"}, OB({"z": {"type": "null", "description": None}})]}, "r": {"$ref": "#/$def/k", "description": "r"}},
           **{"$def": {"k": OB({"q": {"type": "string"}})}, "required": None}),
        '{"type": "object", "properties": {"o": {"type": "object", "properties": {"n": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1.5}}, '
        '"additionalProperties": false, "required": ["n"]}, "t": {"type": ["string", "null"]}, "u": {"anyOf": [{"type": "boolean"}, {"type": "object", '
        '"properties": {"z": {"type": "null"}}, "additionalProperties": false, "required": ["z"]}], "description": "u"}, "r": {"$ref": "#/$def/k"}}, '
        '"additionalProperties": false, "required": ["o", "t", "u", "r"], "$def": {"k": {"type": "object", "properties": {"q": {"type": "string"}}, '
        '"additionalProperties": false, "required": ["q"]}}}'),
    "empty": ({"type": "object"}, '{"type": "object", "properties": {}, "additionalProperties": false, "required": []}'),
}
REFUSED = {  # case: (parameters the library refuses too, the place named)
    "required_missing": (OB({"a": {"type": "string"}, "b": {"type": "string"}}, required=["a"]), "parameters.required"),
    "required_unknown": (OB({"a": {"type": "string"}}, required=["z"]), "parameters.required"),
    "required_twice": (OB({"a": {"type": "string"}}, required=["a", "a"]), "parameters.required"),
    "additional_true": (OB({"o": OB({"a": {"type": "string"}}, additionalProperties=True)}), "parameters.properties.o.additionalProperties"),
    "additional_schema": (OB({"a": {"type": "string"}}, additionalProperties={"type": "string"}), "parameters.additionalProperties"),
    "inner_empty": (OB({"l": {"type": "array", "items": {"type": "object"}}}), "parameters.properties.l.items"),
    "no_type": (OB({"a": {"description": "x"}}), "parameters.properties.a"),
    "bad_type": (OB({"a": {"type": "date"}}), "parameters.properties.a"),
    "type_list_object": (OB({"a": {"type": ["object", "null"]}}), "parameters.properties.a.type"),
    "format": (OB({"a": {"type": "string", "format": "date-time"}}), "parameters.properties.a.format"),
    "enum_number": (OB({"a": {"type": "string", "enum": ["x", 1]}}), "parameters.properties.a.enum"),
    "integer_bound": (OB({"a": {"type": "integer", "minimum": 0.5}}), "parameters.properties.a.minimum"),
    "no_items": (OB({"a": {"type": "array"}}), "parameters.properties.a"),
    "any_of_ref": (OB({"a": {"anyOf": [{"type": "string"}, {"$ref": "#"}]}}), "parameters.properties.a.anyOf[1]"),
    "not_an_object": ({"type": "string"}, "parameters"), "top_any_of": ({"anyOf": [OB({"a": {"type": "string"}})]}, "parameters"),
    "empty_schema": ({}, "parameters"),
}


def tool_lines(encode, fns, mode="chat", **top):
    """The tools' lines in the prompt encode makes for a request with the functions fns."""
    text = encode([{**SYS, "tools": [{"type": "function", "function": f, **top} for f in fns]}, u("q")], mode)
    return text.split("### Available Tool Schemas\n\n")[1].split("\n\nYou MUST strictly follow")[0].split("\n")


def check_strict():
    """ "strict": true: the parameters as the library writes them, and a 400 that names the tool and the place where it refuses them,
    on /v1/chat/completions and /v1/responses; /v1/messages does not read a tool's strict, as there. With tool_choice "none" no tool
    is looked at, as there. A forced call is held to the
    parameters in the prompt, so a keyword the library leaves out (minLength) is no 400 of ours."""
    line = lambda w: '{"name": "f", "description": "d", "parameters": ' + w + "}"  # noqa: E731
    fn = lambda p, **k: {"name": "f", "description": "d", "parameters": p, **k}  # noqa: E731
    before = json.dumps(STRICT)
    bad = [k for k, (p, w) in STRICT.items() for m in MODES if tool_lines(chat.encode, [fn(p, strict=True)], m) != [line(w)]]
    say("strict.as_the_recipe", not bad and before == json.dumps(STRICT), f"{len(STRICT)} schemas; differ: {bad}")
    got = {k: T.run(lambda: tool_lines(chat.encode, [fn(p, strict=True)])) for k, (p, _) in REFUSED.items()}
    bad = {k: got[k] for k, (_, at) in REFUSED.items() if not (isinstance(got[k], str) and got[k].startswith(f"ValueError: tools.f.{at}: "))}
    say("strict.refused", not bad, f"{len(REFUSED)} schemas, each named at its place; not: {bad}")
    plain = [k for k, (p, _) in {**STRICT, **REFUSED}.items() for x in ({}, {"strict": False}, {"strict": None})
             if tool_lines(chat.encode, [fn(p, **x)]) != [line(json.dumps(p, ensure_ascii=False))]]
    say("strict.only_when_true", not plain, f"strict not given, false, null: as sent; differ: {plain}")
    deep = {"type": "string"}
    for _ in range(4000):
        deep = {"type": "array", "items": deep}
    r = T.run(lambda: C._tool({"function": fn(OB({"a": deep}), strict=True)}))
    say("strict.too_deep", isinstance(r, str) and r.startswith("ValueError: tools.f.parameters"), f"{str(r)[:90]}")
    d = standin()
    with T.special_tokens(DS_SPECIALS, (1,)):
        import serve
        e, seen, held, real_enc, real_force = T.make_engine(d), [], [], serve.Engine.enc, serve.gen_opts.forced_tools
        serve.Engine.enc = lambda self, msgs, think: (lambda t: (seen.append(t), t)[1])(real_enc(self, msgs, think))
        serve.gen_opts.forced_tools = lambda tools, *a: (held.append(json.dumps(tools)), real_force(tools, *a))[1]
        h = T.Http(e)

        def ask(path, p, strict, choice=None):  # -> (status, the tool's line in the prompt, the error's text)
            seen.clear()
            f = {**fn(p), "strict": strict}
            if path == "/v1/messages":
                body = {"model": "m", "max_tokens": 4, "messages": [u("q")], "tools": [{"name": "f", "description": "d", "input_schema": p, "strict": strict}]}
            elif path == "/v1/responses":
                body = {"input": "q", "max_output_tokens": 16, "tools": [{"type": "function", **f}]}
            else:
                body = {"messages": [u("q")], "max_tokens": 4, "tools": [{"type": "function", "function": f}]}
            c, r = h.post(path, {**body, **({"tool_choice": choice} if choice else {})})
            return c, next((ln for ln in (seen[0] if seen else "").split("\n") if ln.startswith('{"name": "f"')), None), (r.get("error") or {}).get("message", "")
        paths = ("/v1/chat/completions", "/v1/responses", "/v1/messages")
        try:
            on, off = ({x: ask(x, P, s) for x in paths} for s in (True, False))
            no = {x: ask(x, REFUSED["required_missing"][0], True) for x in paths}
            none = {x: ask(x, REFUSED["required_missing"][0], True, "none") for x in paths[:2]}
            more = OB({"city": {"type": "string", "minLength": 1}}, title="T", **{"$defs": {}})
            forced = [h.post(paths[0], {"messages": [u("q")], "max_tokens": 4, "tool_choice": "required",
                                        "tools": [{"type": "function", "function": fn(more, strict=s)}]})[0] for s in (True, False)]
        finally:
            serve.Engine.enc, serve.gen_opts.forced_tools = real_enc, real_force
            h.close()
    say("strict.endpoints", [on[x][:2] for x in paths] == [(200, DS), (200, DS), (200, D)] and all(off[x][:2] == (200, D) for x in paths), f"{on} {off}")
    say("strict.endpoints_400", all(no[x][0] == 400 and "tools.f.parameters.required: " in no[x][2] for x in paths[:2])
        and no["/v1/messages"][0] == 200, f"{no}")
    say("strict.none_is_not_looked_at", all(none[x][:2] == (200, None) for x in none), f"tool_choice none, a tool the library refuses: {none}")
    say("strict.forced_as_in_the_prompt", forced[0] == 200 and any(WS in x for x in held) and forced[1] == 400, f"{forced}; the same not strict: our 400 for minLength, as before")
    caught("strict.not_rewritten", tool_lines(official, [fn(P)]) != [DS], "the parameters as sent")


def check_tools():
    import serve
    for name, cases in (("tools.as_the_recipe", RECIPE), ("tools.as_sent_on_purpose", OURS)):
        before = json.dumps([f for f, _ in cases.values()])
        bad = [k for k, (f, want) in cases.items() for mode in MODES if tool_lines(chat.encode, [f], mode) != [want]]
        bad += [] if tool_lines(chat.encode, [f for f, _ in cases.values()]) == [w for _, w in cases.values()] else ["together"]
        bad += [] if before == json.dumps([f for f, _ in cases.values()]) else ["the request was changed"]
        say(name, not bad, f"{len(cases)} tools, {len(MODES)} modes; differ: {bad}")
    old = [k for k, (f, want) in {**RECIPE, **OURS}.items() if tool_lines(official, [f]) != [want]]
    caught("tools.earlier_as_sent", old == [k for k in (*RECIPE, *OURS) if k not in ("three", "keys_and_text", "long_float", "long_integer")], f"{old}")
    # a tool with the three fields in this order, and a request without tools: the prompt is the encoder's own, as before
    conv = [{**SYS, "tools": [{"type": "function", "function": RECIPE[k][0]} for k in ("three", "keys_and_text")]}, *CONVS["tools"][1:]]
    say("tools.others_unchanged", all(chat.encode(p, m) == official(p, m) for c in (conv, CONVS["plain"], CONVS["no_system"]) for p in prompts(c) for m in MODES),
        "three fields in order, no tools")
    # a namespace, beside the function or in it: encoding.py's name and description, as before
    f, spaces = RECIPE["three"][0], ("ns", {"name": "ns", "description": "about ns"})
    got = [(tool_lines(chat.encode, [f], namespace=n), tool_lines(chat.encode, [{**f, "namespace": n}])) for n in spaces]
    want = [(tool_lines(official, [f], namespace=n), tool_lines(official, [{**f, "namespace": n}])) for n in spaces]
    say("tools.namespace", got == want and all('"name": "ns::f"' in x[0] and '"namespace"' not in x[0] for g in got for x in g), f"{got[1][0]}")
    d = standin()
    with T.special_tokens(DS_SPECIALS, (1,)):
        e, seen, real_enc = T.make_engine(d), [], serve.Engine.enc
        serve.Engine.enc = lambda self, msgs, think: (lambda t: (seen.append(t), t)[1])(real_enc(self, msgs, think))
        tool_of = lambda p: {"type": "function", "function": {"name": "f", "description": "d", "parameters": p, "strict": True}}  # noqa: E731
        try:
            r = [T.run(lambda: T.chat(e, {"messages": [u("q")], "tools": [tool_of(p)], "max_tokens": 4})) for p in (P, {"type": "object", "properties": 3})]
        finally:
            serve.Engine.enc = real_enc
    say("tools.strict_still_checked", not isinstance(r[0], str) and DS in seen[0] and '"strict"' not in seen[0] and isinstance(r[1], str) and "tools.f.parameters" in r[1],
        f"strict true: not in the prompt; parameters that are no schema: {r[1][:60] if isinstance(r[1], str) else 'taken'}")
    # counter-examples: only "strict" left out, a namespace left out with the rest, the check given the tools as the prompt has them
    names = lambda fn: [k for k, (f, w) in RECIPE.items() if tool_lines(lambda m, mode: official([{**m[0], "tools": [fn(t) for t in m[0]["tools"]]}, *m[1:]], mode), [f]) != [w]]  # noqa: E731
    only = names(lambda t: {**t, "function": {k: v for k, v in t["function"].items() if k != "strict"}})
    caught("tools.only_strict_left_out", only and not names(C._tool), f"{only}")
    bare = [{"type": "function", "function": {k: v for k, v in C._tool({"function": {**f, "namespace": "ns"}})["function"].items() if k != "namespace"}}]
    caught("tools.namespace_left_out", '"ns::f"' not in official([{**SYS, "tools": bare}, u("q")], "chat"), "the name without it")
    caught("tools.check_of_the_prompts_tools", not isinstance(T.run(lambda: serve.gen_opts.check_schemas([C._tool(tool_of(OB({"a": {"type": "string", "pattern": "("}})))])), str)
           and isinstance(T.run(lambda: serve.gen_opts.check_schemas([tool_of(OB({"a": {"type": "string", "pattern": "("}}))])), str), "not refused")


# ---- a growing completion's tool calls: each is given once it is whole, as the parser has it
def completion(mode, msg):
    """The model's text for an answer msg: the encoder's own rendering of it."""
    return E.render_message(1, [u("q"), msg], thinking_mode=mode, drop_thinking=False)


VALUES = {"city": "Paris 中文\nnext \"line\"", "n": 3, "x": 2.5, "ok": True, "none": None, "list": [1, "a", {"b": False}], "obj": {"k": [1, 2]}}


def grow(text):
    """(whether every start of the answer text gives the first of the parser's own calls, whole; all given with the last one; how many)"""
    want = [(c["function"]["name"], c["function"]["arguments"]) for c in tools.parse(text, "thinking" if E.thinking_end_token in text else "chat")["tool_calls"]]
    ok, got = T.calls_grow(FORMAT, text.partition(E.thinking_end_token)[2] or text, want)
    return ok, got == want, want


def check_stream():
    cases = {"one_call": a("Let me check.", "need it", [("get_weather", VALUES)]),
             "two_calls": a("", "both", CALLS + [("get_weather", {})]),
             "no_content": a("", None, [("get_weather", {"city": "Rome"})])}
    rows = {(name, mode): grow(completion(mode, msg)) for name, msg in cases.items() for mode in ("chat", "thinking")}
    say("stream.the_parsers_calls", all(x and y and z for x, y, z in rows.values()), f"{({k: len(z) for k, (_, _, z) in rows.items()})}")
    # a value not written as its JSON (no space after the colon) is given as written
    text = completion("chat", a("", None, [("get_weather", VALUES)]))
    odd = text.replace(json.dumps(VALUES["obj"], ensure_ascii=False), '{"k":[1,2]}')
    ok, whole, want = grow(odd)
    say("stream.as_written", odd != text and ok and whole and '{"k":[1,2]}' in want[0][1], f"{want[0][1][-30:]!r}")
    # a call the parser refuses (a parameter's name twice) does not take the one after it along; its text stays
    two = completion("chat", a("Now.", None, [("get_weather", VALUES), ("get_weather", {"city": "Oslo"})]))
    dup = two.replace("</｜DSML｜ invoke>", '<｜DSML｜ parameter name="n" string="false">4</｜DSML｜ parameter>\n</｜DSML｜ invoke>', 1)
    refused, parts = T.run(lambda: tools.parse(dup, "chat")), FORMAT.read(dup.removesuffix(E.eos_token), "ended")
    say("stream.refused_alone", isinstance(refused, str) and [k for k, _ in parts] == ["content", "content", "tool_calls"] and parts[2][1]["function"]["arguments"] == '{"city": "Oslo"}'
        and parts[1][1].count('name="n"') == 2, f"the parser: {refused if isinstance(refused, str) else 'took it'}; {[k for k, _ in parts]}")


# ---- serve.py with this encoding (test_serve's stand-in library; the stand-in tokenizer with DeepSeek's special strings)
DS_SPECIALS = [E.bos_token, E.eos_token, E.USER_SP_TOKEN, E.ASSISTANT_SP_TOKEN, E.SYSTEM_SP_TOKEN, E.thinking_start_token, E.thinking_end_token,
               E.dsml_token, E.LATEST_REMINDER_SP_TOKEN]


def standin():
    d = os.path.join(tempfile.mkdtemp(prefix="stbl-test-ds-"), "deepseek_v41")
    os.makedirs(os.path.join(d, "encoding"))
    json.dump({"model_type": "deepseek_v41"}, open(os.path.join(d, "config.json"), "w"))
    shutil.copy(os.path.join(CKPT, "encoding", "encoding.py"), os.path.join(d, "encoding", "encoding.py"))
    sys.modules.pop("encoding", None)
    return d


def check_serve():
    import serve
    d = standin()
    with T.special_tokens(DS_SPECIALS, (1,)):
        e = T.make_engine(d)
        texts, real_enc = [], serve.Engine.enc
        serve.Engine.enc = lambda self, msgs, think: (lambda t: (texts.append(t), t)[1])(real_enc(self, msgs, think))
        res = {}
        try:
            for eff in (None, "low", "high", "max", "60", "medium"):
                texts.clear()
                req = {"messages": [SYS, u("count to three")], "max_tokens": 6, **({"reasoning_effort": eff} if eff else {"chat_template_kwargs": {"enable_thinking": True}})}
                r = T.run(lambda: T.chat(e, req))
                res[eff] = (r if isinstance(r, str) else "ok", next((t.split("Reasoning Effort: ")[1].split(" ")[0] for t in texts if "Reasoning Effort: " in t), None))
        finally:
            serve.Engine.enc = real_enc
        want = {None: ("ok", "75"), "low": ("ok", "50"), "high": ("ok", "75"), "max": ("ok", "100"), "60": ("ok", "60")}
        say("serve.reasoning_effort", all(res[k] == v for k, v in want.items()) and res["medium"][0].startswith("ValueError"), f"{res}")
        old = Earlier(e, True)  # the reproduction on serve: the earlier chat.py
        r = T.run(lambda: T.chat(e, {"messages": [SYS, u("count")], "max_tokens": 6, "reasoning_effort": "low"}))
        old.undo()
        caught("serve.earlier_effort_not_a_400", isinstance(r, str) and not r.startswith("ValueError"), f"{r[:80] if isinstance(r, str) else r}")
        # Anthropic's output_config.effort: the encoding's level of that name, else the next higher, else its highest
        got = [serve.anthropic_request(e, {"messages": [u("x")], "max_tokens": 4, "thinking": {"type": "adaptive"}, "output_config": {"effort": x}})[1]
               for x in serve.ANTHROPIC_EFFORTS]
        levels = tuple(sorted(E.REASONING_EFFORT_MAPPINGS, key=serve.ANTHROPIC_EFFORTS.index))
        say("serve.anthropic_effort", got == ["thinking:low", "thinking:high", "thinking:high", "thinking:max", "thinking:max"]
            and tuple(serve.model_registry.MODELS["deepseek_v41"]["efforts"]) == levels, f"{got}; the encoding's levels {levels}")
        check_resume(d)
        check_marks(d)
        check_streamer(d)


def check_stop_at_end():
    """A stop string made of the end token's own characters, or the end token as a stop token: the reply is the one without it (this
    encoding's parse, streamed or not, with thinking and without)."""
    import serve
    d = standin()
    with T.special_tokens(DS_SPECIALS, (1,)):
        def ask(think, stop, stream):
            e = T.make_engine(d)
            h = T.Http(e)
            try:
                T.script(e, ("I add two and two." + E.thinking_end_token + "\n\n" if think else "") + "Four.")
                req = {"messages": [SYS, u("2 + 2?")], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": think}, **({"stop_token_ids": stop} if isinstance(stop, list) else {"stop": stop} if stop else {})}
                if not stream:
                    c = h.post("/v1/chat/completions", req)[1]["choices"][0]
                    return c["message"].get("reasoning_content") or "", c["message"]["content"], c["finish_reason"], c["stop_reason"]
                ch = [x["choices"][0] for x in h.stream(req)[1] if isinstance(x, dict) and x.get("choices")]
                return (*("".join(c["delta"].get(k) or "" for c in ch) for k in ("reasoning_content", "content")), ch[-1]["finish_reason"], ch[-1]["stop_reason"])
            finally:
                h.close()

        def differ():
            rows = {(t, s, w): (ask(t, list(s) if isinstance(s, tuple) else s, w), ask(t, None, w)) for t in (True, False) for s in (E.eos_token, "end", "<", (1,)) for w in (False, True)}
            return {k: a for k, (a, b) in rows.items() if a != b or a[2:] != ("stop", None) or "Four." not in a[1]}
        bad = differ()
        say("serve.stop_at_the_end_token", not bad, f"16 cases; differ: {bad}")
        real = serve.Stopper.cut

        def cut(self, out, new):  # counter-example: the end token's characters count
            self.ends = frozenset()
            return real(self, out, new)
        serve.Stopper.cut = cut
        try:
            bad = differ()
        finally:
            serve.Stopper.cut = real
        caught("serve.stop_counts_in_the_end_token", (True, E.eos_token, False) in bad, f"{len(bad)} differ: {list(bad.items())[:1]}")
        init = serve.Stopper.__init__

        def with_the_end(self, tok, strings, ids, *a):  # counter-example: the end token as one of the stop tokens
            init(self, tok, strings, ids, *a)
            self.ids = frozenset(ids)
        serve.Stopper.__init__ = with_the_end
        try:
            bad = differ()
        finally:
            serve.Stopper.__init__ = init
        caught("serve.end_token_counted_as_a_stop_token", bad.get((True, (1,), False), (None,) * 4)[3] == 1, f"{len(bad)} differ: {list(bad.items())[:1]}")


class Earlier:
    """Engine e's chat.py as before (a counter-example): no history(); encode (old_encode) passing the thinking_mode on as is."""

    def __init__(self, e, old_encode=False):
        self.e, self.c, self.old_encode = e, e.E.chat, old_encode
        e.E.chat = self

    def encode(self, msgs, thinking_mode="chat"):
        return self.c.E.encode_messages(msgs, thinking_mode=thinking_mode) if self.old_encode else self.c.encode(msgs, thinking_mode)

    def __getattr__(self, name):
        if name == "history":
            raise AttributeError(name)
        return getattr(self.c, name)

    def undo(self):
        self.e.E.chat = self.c


def converse(e, turns, sid):
    """A named conversation: each request the messages so far, the answers sent back as the parsed messages (reasoning
    included, which the encoder drops in the thinking mode). (how, held at the answer's start, out) per turn."""
    msgs, rows = [], []
    for text, extra, scr in turns:
        msgs = msgs + [u(text)]
        e.model.script = scr
        out, st, held, back = T.held_turn(e, {"messages": [SYS] + msgs, "max_tokens": 30, **extra}, sid)
        e.model.script = None
        rows.append((st["how"], held, out))
        msgs = msgs + [back]
    return rows


def check_resume(d):
    """Two conversations, each in one thinking mode (another effort renders another first turn: a new sequence): answers whole,
    cut by a stop string, cut in the reasoning by max_tokens."""
    tok = T.FakeTok()
    end = E.thinking_end_token
    hows, old_hows, same = [], [], True
    for mode in ("thinking", "thinking:max"):
        turns = [("hello there", {"thinking_mode": mode}, tok.encode("say hi" + end + "Fine, thanks.") + [1]),
                 ("count", {"thinking_mode": mode, "stop": ["two"]}, tok.encode("count up" + end + "one two three") + [1]),
                 ("count to ten", {"thinking_mode": mode, "max_tokens": 4}, None),
                 ("how many?", {"thinking_mode": mode}, tok.encode("plan" + end + "Three.") + [1]), ("bye", {"thinking_mode": mode}, None)]
        rows = converse(T.held_engine(d, ctx=16384), turns, "conv")
        e2 = T.held_engine(d, ctx=16384)
        old = Earlier(e2)
        old_rows = converse(e2, turns, "conv")
        old.undo()
        hows.append([r[0] for r in rows])
        old_hows.append([r[0] for r in old_rows])
        same &= [r[1:] for r in rows] == [r[1:] for r in old_rows]
    say("serve.history_checkpoints", all(h == "resumed at checkpoint" for x in hows for h in x[1:]), f"{hows}")
    say("serve.history_same_output", same, "the answers and the tokens held at each answer's start as without the checkpoints")
    caught("serve.earlier_no_history", not all(h.startswith("resumed") for x in old_hows for h in x[1:]), f"{old_hows}")


def check_marks(d):
    e = T.held_engine(d, ctx=16384, marks=True)
    msgs = [SYS, u("a first question")]
    for t in ("b", "c", "d", "e"):
        out, st, held, back = T.held_turn(e, {"messages": msgs, "max_tokens": 8, "thinking_mode": "thinking"}, "mk")
        msgs = msgs + [back, u(t)]
    s = e.store.get("mk")
    marks = [list(mk[0]) for mk in (s.marks if s else [])]
    j = 3  # the second user message written anew
    edit = msgs[:j] + [{**msgs[j], "content": "written anew"}] + msgs[j + 1:]
    out, st, held, _ = T.held_turn(e, {"messages": edit, "max_tokens": 8, "thinking_mode": "thinking"}, "mk")
    f = T.held_engine(d, ctx=16384)
    fo, _, fheld, _ = T.held_turn(f, {"messages": edit, "max_tokens": 8, "thinking_mode": "thinking"}, "new")
    say("serve.message_checkpoints", e.mark_on and len(marks) >= 2 and st["how"] == "resumed at message checkpoint" and held == fheld and out == fo,
        f"{len(marks)} marks; message {j} changed: {st['how']}, held and answer as a new request {held == fheld and out == fo}")


def check_merge():
    """test_serve.py's merge_rows with this checkpoint's own encoder and tokenizer.json."""
    if not hasattr(chat, "history_ids"):
        print("SKIP serve.merge: this checkpoint's encoding makes no ids of its own (tokenize_prompt, tokenizer.json)", flush=True)
        return
    sys.modules.pop("encoding", None)
    eos = chat.prompt_ids(E.encode_messages([u("a"), a("b")], thinking_mode="chat"))[-1]
    tk = chat._fast.backend_tokenizer

    class Tok(T.FakeTok):  # the checkpoint's own tokenizer, so that an answer sent back has the ids it was generated with
        eos_token_id, eos_ids = eos, frozenset([eos])

        def encode(self, text, add_special_tokens=True):
            return tk.encode(text, add_special_tokens=False).ids

        def decode(self, ids):
            return tk.decode(list(ids), skip_special_tokens=False)

    def new(**kw):
        e = T.held_engine(CKPT, ctx=16384, prefix_min=10 ** 6, **kw)
        e.tok = Tok()
        return e
    say_k = lambda k: Tok().encode(str(k)) + [eos]  # noqa: E731  (a digit: an id the stand-in model's vocabulary has)
    # an agent's turn cut off: the calls' results, then the user's next message instead of an answer, the tools and the thinking on
    rows = []
    for mk in (new, lambda: T.earlier_history(new())):
        e, conv = mk(), [SYS] + CONVS["tool_then_user"][1:]
        req = [{"messages": conv[:k], "tools": TOOLS, "max_tokens": 8, "thinking_mode": "thinking"} for k in (5, 6)]
        T.held_turn(e, req[0], "conv")
        out, st, held, _ = T.held_turn(e, req[1], "conv")
        fo, _, fheld, _ = T.held_turn(new(), req[1], "new")
        rows.append((st["how"], st["prefill_tokens"], st["prompt_tokens"], held == fheld and out == fo))
    say("serve.tool_then_user", rows[0][0] == "resumed at checkpoint" and rows[0][1] < 30 and rows[0][3],
        f"{rows[0][0]}, {rows[0][1]} of {rows[0][2]} tokens read, the tokens held and the answer as without a checkpoint {rows[0][3]}")
    caught("serve.earlier_tool_then_user", rows[1][0] != "resumed at checkpoint" and rows[1][3], f"{rows[1][:3]}")
    for name, ok, detail in T.merge_rows(new, lambda: T.earlier_history(new()), u, lambda t: tool(0, t), say_k):
        (caught if name[0] == "!" else say)("serve.merge." + name.lstrip("!"), ok, detail)


def check_streamer(d):
    import serve
    e = T.make_engine(d)
    msg = a("Checking.", None, [("get_weather", {"city": "Rome", "days": 2}), ("ns::lookup", {"q": "ab", "deep": {"k": [1, 2]}})])
    text = completion("chat", msg)
    n, got, want = T.calls_streamed(e, T.FakeTok().encode(text), "chat", TOOLS)
    say("serve.stream_tool_calls", n == 2 and got == want and len(want) == 2, f"{n} calls before the end; the message's {got == want}")


def check_reasoning():
    """The checkpoint's own parser refuses a reply whose reasoning has one of its markers: serve reads the rest without it."""
    import serve
    d = standin()
    with T.special_tokens(DS_SPECIALS, (1,)):
        e = T.make_engine(d)
        rows = lambda: (T.quoting_differ(e, T.quoting_cases(e)), T.quoting_random(e, 300, 7))  # noqa: E731
        bad, rand = rows()
        say("serve.reasoning", not bad and not rand, f"{len(T.quoting_cases(e))} replies, 300 random; differ: {len(bad)}, {len(rand)} {(bad + rand)[:1]}")
        with T.put(serve.Engine, parse=T.refused_whole(serve.Engine.parse)):
            bad, rand = rows()
            caught("serve.reasoning_refused", len(bad) > 10 and len(rand) > 100, f"{len(bad)}, {len(rand)} differ")


def main():
    with contextlib.redirect_stderr(open(os.devnull, "w")):  # serve's log lines
        for fn in (check_efforts, check_parts, check_parse, check_history, check_tools, check_strict, check_stream, check_serve, check_stop_at_end, check_merge, check_reasoning):
            r = T.run(fn)
            if isinstance(r, str):  # a check that could not run
                say(fn.__name__, False, r)
    print(f"test_ds_chat: {T.RESULTS['fail']} failed, {T.RESULTS['uncaught']} counter-examples not caught")
    sys.exit(1 if T.RESULTS["fail"] or T.RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
