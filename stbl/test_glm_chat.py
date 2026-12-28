"""GLM-5.3-Flash's hand-written chat encoder (models/glm5_next/chat.py) against the checkpoint's chat_template.jinja, rendered
with jinja2 the way transformers' apply_chat_template renders it (ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks,
loopcontrols, its tojson filter and raise_exception), on conversations covering the template's text branches; then the
tool-call parser (tools.py) on the template's own rendering of assistant turns.

No GPU, no weights. Needs jinja2 (test only; the engine does not).
usage: test_glm_chat.py [CHECKPOINT_DIR or chat_template.jinja]   (default: STBL_GLM or ~/models/GLM-5.3-Flash)
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(f"glm_{name}", os.path.join(HERE, "models", "glm5_next", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, T = load("chat"), load("tools")
arg = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("STBL_GLM", "~/models/GLM-5.3-Flash"))
path = arg if arg.endswith(".jinja") else os.path.join(arg, "chat_template.jinja")

import jinja2  # noqa: E402
import jinja2.ext  # noqa: E402
import jinja2.sandbox  # noqa: E402


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):  # transformers' chat-template tojson
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
template = env.from_string(open(path).read())


def official(msgs, tools=None, effort=None, add_generation_prompt=True, **kw):
    if effort is not None:
        kw["reasoning_effort"] = effort
    return template.render(messages=msgs, tools=tools, add_generation_prompt=add_generation_prompt, **kw)


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "天气 / weather",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                       "days": {"type": "integer"}},
                                                     "required": ["city"]}, "strict": True}},
    {"type": "function", "function": {"name": "search", "description": "web search", "parameters": {"type": "object"},
                                      "defer_loading": True}},
    {"name": "bare_tool", "description": "no function wrapper", "parameters": {}},
]
CALLS = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 3}}},
         {"id": "c2", "type": "function", "function": {"name": "bare_tool", "arguments": {"q": ["a", 1, {"b": None}], "s": "x y"}}}]
CASES = [
    ("user only", [{"role": "user", "content": "你好，介绍一下自己。"}], None, None),
    ("system + user", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None, None),
    ("effort low", [{"role": "user", "content": "Hi"}], None, "low"),
    ("effort high", [{"role": "user", "content": "Hi"}], None, "high"),
    ("tools", [{"role": "user", "content": "weather?"}], TOOLS, None),
    ("tools + system", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], TOOLS, None),
    ("multi-turn with reasoning", [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning_content": "easy"},
        {"role": "user", "content": "and 2+2?"},
        {"role": "assistant", "content": "  4  "},
        {"role": "user", "content": "<think> in text"},
        {"role": "assistant", "content": "<think>inline</think>5"},
    ], None, None),
    ("tool round trip, responses reordered", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "calling", "reasoning_content": "think first", "tool_calls": CALLS},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"},
        {"role": "tool", "tool_call_id": "c1", "content": "R1"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "again"},
    ], TOOLS, None),
    ("tool responses without ids", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "x"}'}}]},
        {"role": "tool", "content": [{"type": "text", "text": "R"}]},
    ], TOOLS, None),
    ("content parts", [{"role": "user", "content": [{"type": "text", "text": "a"}, "b"]}], None, None),
]
bad = 0
for name, msgs, tools, effort in CASES:
    msgs_off = [dict(m, tool_calls=[dict(tc, function=dict(tc["function"], arguments=json.loads(tc["function"]["arguments"])))
                                    if isinstance(tc.get("function", {}).get("arguments"), str) else tc for tc in m["tool_calls"]])
                if m.get("tool_calls") else m for m in msgs]
    want = official(msgs_off, tools, effort)
    got = C.encode(msgs, tools=tools, effort=effort)
    if got != want:
        bad += 1
        i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
        print(f"DIFF {name}: at {i}\n  want {want[max(0, i - 40):i + 60]!r}\n  got  {got[max(0, i - 40):i + 60]!r}")
    else:
        print(f"ok   {name} ({len(want)} chars)")
chat = C.Chat(os.path.dirname(path))
p = chat.encode([{"role": "user", "content": "Hi"}], "chat")
assert p.endswith("<|assistant|><think></think>"), p
assert chat.encode([{"role": "user", "content": "Hi"}], "thinking").endswith("<|assistant|><think>")
# the parser on the template's rendering of an assistant turn with tool calls
turn = official([{"role": "user", "content": "go"}, {"role": "assistant", "content": "calling", "reasoning_content": "r",
                                                     "tool_calls": CALLS}], TOOLS, None, add_generation_prompt=False)
text = turn.split("<|assistant|>", 1)[1].removeprefix("<think>") + "<|observation|>"
r = T.Tools(chat).parse(text, "thinking")
want_calls = [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for c in CALLS]
if r["tool_calls"] != want_calls or r["content"] != "calling" or r["reasoning_content"] != "r":
    bad += 1
    print("DIFF parser:", r)
else:
    print("ok   parser")
# the multi-turn replay's segments (scripts/bench_suite.py build): every history extends the last, and the role token after an
# assistant turn (the model's own end-of-turn token) is left out of the next segment
traj = [{"role": "system", "content": "sys", "tools": TOOLS}, {"role": "user", "content": "go"},
        {"role": "assistant", "content": " calling ", "tool_calls": CALLS}, {"role": "tool", "tool_call_id": "c1", "content": "R1"},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"}, {"role": "assistant", "content": "done"},
        {"role": "user", "content": "thanks"}]
prev, segs = "", []
for i in [k for k, m in enumerate(traj) if m["role"] == "assistant"]:
    full = chat.encode(traj[:i], "chat")
    if not full.startswith(prev):
        bad += 1
        print(f"DIFF replay: turn at {i} does not extend the history")
    segs.append(chat.segment(prev, full) if prev else full)
    prev = chat.encode(traj[:i + 1], "chat")
if segs[1].startswith("<|observation|>") or not segs[1].startswith("<tool_response>") or not segs[0].endswith("<think></think>"):
    bad += 1
    print("DIFF replay segments:", [s[:40] for s in segs])
else:
    print("ok   replay segments")
# serve.py's prompt for a request with tools: with no system message the template renders no system turn (Engine.with_tools
# carries the tools on a "tools_only" message), with one the client sent, even an empty one, its own turn
sys.path.insert(0, HERE)
from serve import Engine  # noqa: E402
ask = {"role": "user", "content": "weather?"}
for name, msgs in (("no system", [ask]), ("empty system", [{"role": "system", "content": ""}, ask])):
    for mode, end in (("thinking", ""), ("chat", C.THINK_END)):
        want = official(msgs, TOOLS) + end
        got = chat.encode(Engine.with_tools(msgs, TOOLS)[0], mode)
        if got != want:
            bad += 1
            print(f"DIFF serve's tools, {name}, {mode}:\n  want {want[-120:]!r}\n  got  {got[-120:]!r}")
        else:
            print(f"ok   serve's tools, {name}, {mode}")
plain = [{**m, "tools_only": False} for m in Engine.with_tools([ask], TOOLS)[0]]  # counter-example: the carrier rendered as a system turn
if chat.encode(plain, "thinking") == official([ask], TOOLS):
    bad += 1
    print("NOT CAUGHT serve's tools: the carrier rendered as a system turn gives the template's text")
else:
    print("caught serve's tools: the carrier rendered as a system turn adds a <|system|>")
# serve.py's prompt for developer messages and later system messages (Engine.placed, its default --mid-system inline): the
# template's text of the messages as sent (it drops a developer message and renders a later system turn where it stands); with
# the checkpoint's tokenizer, apply_chat_template's ids too
import serve  # noqa: E402
import types  # noqa: E402
fmt = types.SimpleNamespace(encode=chat.encode)
eng = types.SimpleNamespace(dev_keeps=serve.keeps_developer(fmt)[0], mid_keeps=serve.keeps_mid_system(fmt), mid_system="inline")
ROLE_CASES = [("developer first", [{"role": "developer", "content": "Be terse."}, ask], None),
              ("developer later", [{"role": "system", "content": "S"}, ask, {"role": "assistant", "content": "x"},
                                   {"role": "developer", "content": "Note."}, {"role": "user", "content": "b"}], None),
              ("system later", [{"role": "system", "content": "S"}, ask, {"role": "assistant", "content": "x"},
                                {"role": "system", "content": "Note."}, {"role": "user", "content": "b"}], None),
              ("developer first, tools", [{"role": "developer", "content": "Use tools."}, ask], TOOLS)]
for name, msgs, tools in ROLE_CASES:
    for mode, end in (("thinking", ""), ("chat", C.THINK_END)):
        want = official(msgs, tools) + end
        got = chat.encode(Engine.with_tools(Engine.placed(eng, msgs), tools)[0], mode)
        if got != want:
            bad += 1
            print(f"DIFF serve's {name}, {mode}:\n  want {want[-160:]!r}\n  got  {got[-160:]!r}")
        else:
            print(f"ok   serve's {name}, {mode}")
as_sys = types.SimpleNamespace(dev_keeps=False, mid_keeps=eng.mid_keeps, mid_system="inline")  # counter-example: developer as system
if chat.encode(Engine.placed(as_sys, ROLE_CASES[0][1]), "thinking") == official(ROLE_CASES[0][1]):
    bad += 1
    print("NOT CAUGHT serve's developer: as a system message it gives the template's text")
else:
    print("caught serve's developer: as a system message it adds a system turn")
# serve.py's history checkpoint and prefix snapshot: history() is the template's text without the generation prompt, the start
# of the prompt and of every later prompt of the conversation; prefix() is the start every conversation with the same leading
# system message (and tools) shares, cut where a role token begins; none without a leading system message
ROLE_TOKENS = (C.USER, C.SYSTEM, C.ASSISTANT, C.OBSERVATION)


def off_args(msgs):  # tool call arguments as the template takes them (a mapping)
    return [dict(m, tool_calls=[dict(tc, function=dict(tc["function"], arguments=json.loads(tc["function"]["arguments"])))
                                if isinstance(tc.get("function", {}).get("arguments"), str) else tc for tc in m["tool_calls"]])
            if m.get("tool_calls") else m for m in msgs]


hist_cases = [(n, m, t, e) for n, m, t, e in CASES if m[-1]["role"] != "assistant"] + [(n, m, t, None) for n, m, t in ROLE_CASES]
for name, msgs, tools, effort in hist_cases:
    placed = Engine.with_tools(Engine.placed(eng, msgs), tools)[0]
    for mode in ("chat", "thinking") if effort is None else (f"thinking:{effort}",):
        want, h, full = official(off_args(msgs), tools, effort, add_generation_prompt=False), chat.history(placed, mode), chat.encode(placed, mode)
        ok = h == want and full.startswith(h) and len(full) > len(h)
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} history {name}, {mode}: {'= the template without the generation prompt' if ok else repr(h[-80:])}")
answer = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "look it up"}
called = {"role": "assistant", "content": "", "tool_calls": [CALLS[0]]}
conv = [{"role": "system", "content": "sys"}, {"role": "user", "content": "weather?"}]
for name, more in (("answer with reasoning", [answer, {"role": "user", "content": "and tomorrow?"}]),
                   ("answer sent back without its reasoning", [{"role": "assistant", "content": "It is sunny."}, {"role": "user", "content": "ok"}]),
                   ("tool call and result", [called, {"role": "tool", "tool_call_id": "c1", "content": "R1"}])):
    for mode in ("chat", "thinking"):
        M1, M2 = Engine.with_tools(conv, TOOLS)[0], Engine.with_tools(conv + more, TOOLS)[0]
        ok = chat.encode(M2, mode).startswith(chat.history(M1, mode))
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} history {name}, {mode}: the next prompt starts with it")
prefixes = {}
for name, msgs, tools in (("system", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None),
                          ("system, tools", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], TOOLS),
                          ("tools only", [{"role": "user", "content": "weather?"}], TOOLS),
                          ("system, later turns", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "a"}, answer,
                                                   {"role": "system", "content": "Note."}, {"role": "user", "content": "b"}], None)):
    for mode in ("chat", "thinking:low"):
        M = Engine.with_tools(msgs, tools)[0]
        p, full = chat.prefix(M, mode), chat.encode(M, mode)
        ok = p is not None and full.startswith(p) and full[len(p):].startswith(ROLE_TOKENS) and p == chat.prefix(M[:1], mode)
        prefixes[(name, mode)] = p
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} prefix {name}, {mode}: {'starts the prompt, a role token after it' if ok else repr(p)}")
same = prefixes[("system", "chat")] == prefixes[("system, later turns", "chat")] != prefixes[("system", "thinking:low")]
none = chat.prefix([{"role": "user", "content": "Hi"}], "chat") is None
bad += not (same and none)
print(f"{'ok  ' if same and none else 'DIFF'} prefix: the same system message the same prefix, another effort another; none without one")
if not chat.encode(conv[:1], "chat") != prefixes[("system", "chat")]:  # counter-example: the system message encoded alone (its generation prompt)
    bad += 1
    print("NOT CAUGHT prefix: the system message's own encoding")
else:
    print("caught prefix: the system message's own encoding ends with the generation prompt, not the start of the prompt")
# the arguments typed by the tool's schema (vLLM's glm47 parser and its ParserEngine._fix_arg_types @ 926d5b1; this table its
# typings, tuples as JSON arrays), streamed in pieces (serve.Streamer on stream_calls) that add up to the final arguments
PROPS = {"s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"}, "o": {"type": "object"},
         "a": {"type": "array"}, "u": {"type": ["integer", "null"]}, "e": {"enum": [1, "a"]}, "x": {"description": "no type"},
         "r": {"$ref": "#/$defs/n"}, "w": {"anyOf": [{"type": "boolean"}, {"type": "string"}]}}
TYPED = [{"type": "function", "function": {"name": "typed", "parameters": {"type": "object", "properties": PROPS, "$defs": {"n": {"type": "integer"}}}}}]
VALS = ["123", "1.50", "1e2", "true", "0", "null", "[1, 2]", "{\"k\": 1}", "abc", "(1, 2)"]
S = list(VALS)
OFFICIAL = {"s": S, "i": [123, 1.5, 100.0, True, 0, None, [1, 2], {"k": 1}, "abc", "(1, 2)"],
            "n": [123, 1.5, 100, True, 0, None, [1, 2], {"k": 1}, "abc", "(1, 2)"], "b": [123, 1.5, 100.0, True, False, None, [1, 2], {"k": 1}, "abc", "(1, 2)"],
            "o": [123, 1.5, 100.0, True, 0, None, [1, 2], {"k": 1}, "abc", "(1, 2)"], "a": [123, 1.5, 100.0, True, 0, None, [1, 2], {"k": 1}, "abc", "(1, 2)"],
            "u": [123, 1.5, 100.0, True, 0, None, [1, 2], {"k": 1}, "abc", "(1, 2)"], "e": [123, "1.50", "1e2", "true", 0, "null", "[1, 2]", "{\"k\": 1}", "abc", "(1, 2)"],
            "x": S, "r": S, "w": ["123", "1.50", "1e2", True, False, "null", "[1, 2]", "{\"k\": 1}", "abc", "(1, 2)"], "zz": S}
tl = T.Tools(chat)
wrong = []
for j, v in enumerate(VALS):
    text = C.TOOLCALL_BEGIN + "typed" + "".join(C.ARGKEY_BEGIN + k + C.ARGKEY_END + C.ARGVALUE_BEGIN + v + C.ARGVALUE_END for k in OFFICIAL) \
        + C.TOOLCALL_END + C.OBSERVATION
    got = tl.parse(text, "chat", tools=TYPED)["tool_calls"][0]["function"]["arguments"]
    wrong += [(k, v, got[k]) for k in OFFICIAL if json.dumps(got[k]) != json.dumps(OFFICIAL[k][j])]
    other = tl.parse(text.replace("typed", "other", 1), "chat", tools=TYPED)["tool_calls"][0]["function"]["arguments"]
    wrong += [("other tool", k, v, other[k]) for k in OFFICIAL if other[k] != v]
bad += bool(wrong)
print(f"{'ok  ' if not wrong else 'DIFF'} arguments by the schema: {12 * len(VALS)} typings as vLLM's glm47 {wrong[:4]}")
plain = tl.parse(C.TOOLCALL_BEGIN + "f" + C.ARGKEY_BEGIN + "i" + C.ARGKEY_END + C.ARGVALUE_BEGIN + "123" + C.ARGVALUE_END + C.TOOLCALL_END, "chat")
bad += plain["tool_calls"][0]["function"]["arguments"] != {"i": 123}
print(f"{'ok  ' if plain['tool_calls'][0]['function']['arguments'] == {'i': 123} else 'DIFF'} arguments without the tools: JSON when it parses, as before")
untyped = types.SimpleNamespace(parse=lambda text, mode, tools=None: T.Tools(chat).parse(text, mode))  # counter-example: tools not used
caught = json.dumps(untyped.parse(text.replace("(1, 2)", "123"), "chat", TYPED)["tool_calls"][0]["function"]["arguments"]["s"]) != json.dumps("123")
print(f"{'caught' if caught else 'NOT CAUGHT'} arguments: typed without the schema, a string parameter's \"123\" is a number")
bad += not caught


def stream(tl, completion, tools, pieces):
    """The tool call deltas serve.Streamer sends for completion, grown piece by piece, and its final message's calls."""
    E = types.SimpleNamespace(stream_calls=getattr(tl, "stream_calls", lambda text, tools=None: None), edges=("", "", ""),
                              tool_stops=tl.stops, eos_token=chat.eos_token, thinks=lambda mode: False)
    sm = serve.Streamer(types.SimpleNamespace(E=E, tok=types.SimpleNamespace(decode="".join)), "chat", tools)
    early = [d for k in range(1, len(pieces) + 1) for d in sm.tool_deltas(pieces[:k])]
    msg = tl.parse(completion, "chat", tools=tools)
    for c in msg["tool_calls"]:
        c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
    return early, sm.final_tool_deltas(msg), msg["tool_calls"]


specials = sorted((v for k, v in vars(C).items() if k.isupper() and isinstance(v, str) and v.startswith(("<", "["))), key=len, reverse=True)


def pieces_of(text):  # a special string one piece (one token), other text a character each
    out, i = [], 0
    while i < len(text):
        s = next((s for s in specials if text.startswith(s, i)), text[i])
        out.append(s)
        i += len(s)
    return out


two = (C.TOOLCALL_BEGIN + "get_weather" + C.ARGKEY_BEGIN + "city" + C.ARGKEY_END + C.ARGVALUE_BEGIN + "北京 \"x\"" + C.ARGVALUE_END
       + C.ARGKEY_BEGIN + "days" + C.ARGKEY_END + C.ARGVALUE_BEGIN + "3" + C.ARGVALUE_END + C.TOOLCALL_END
       + C.TOOLCALL_BEGIN + "bare_tool" + C.TOOLCALL_END + C.OBSERVATION)
completion = "Calling." + two
early, final, calls = stream(tl, completion, TOOLS, pieces_of(completion))
sent = {}
for d in early + final:
    sent[d["index"]] = sent.get(d["index"], "") + d["function"].get("arguments", "")
names = [d["function"]["name"] for d in early if "name" in d["function"]]
ok = (names == ["get_weather", "bare_tool"] and [sent[i] for i in range(len(calls))] == [c["function"]["arguments"] for c in calls]
      and sum(1 for d in early if d["function"].get("arguments")) >= 3 and json.loads(calls[0]["function"]["arguments"]) == {"city": "北京 \"x\"", "days": 3})
bad += not ok
print(f"{'ok  ' if ok else 'DIFF'} streamed arguments: {len(early)} deltas before the end, names {names}, the pieces add up to the final arguments")
early0, _, _ = stream(types.SimpleNamespace(parse=T.Tools(chat).parse, stops=tl.stops), completion, TOOLS, pieces_of(completion))
print(f"{'caught' if not early0 else 'NOT CAUGHT'} streamed arguments: without stream_calls nothing comes before the end")
bad += bool(early0)
# serve.py on test_serve's stand-in library (one id per character, the special strings one id each) with this chat.py: each
# request held the tokens a new engine prefills for it (serve_checks)
import test_serve  # noqa: E402
GLM_SPECIALS = ["<|system|>", "<|endoftext|>", "<|user|>", "<|assistant|>", "<|observation|>", "[gMASK]", "<sop>", "<think>", "</think>",
                "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_response>", "</tool_response>"]
for what, ok, detail in test_serve.serve_checks("glm5_next", GLM_SPECIALS, (1, 2, 4), 2):
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} serve {what}: {detail}")
if os.path.exists(os.path.join(os.path.dirname(path), "tokenizer.json")):
    from transformers import AutoTokenizer  # noqa: E402
    from run import Tok  # noqa: E402  (what run.py, serve.py and scripts/bench_suite.py tokenize with)
    tok, mine = AutoTokenizer.from_pretrained(os.path.dirname(path)), Tok(os.path.dirname(path))
    for name, msgs, tools in ROLE_CASES:
        want = list(tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"])
        got = mine.encode(chat.encode(Engine.with_tools(Engine.placed(eng, msgs), tools)[0], "thinking"))
        bad += list(got) != want
        print(f"{'ok  ' if list(got) == want else 'DIFF'} serve's {name}: ids {'=' if list(got) == want else '!='} apply_chat_template's ({len(want)})")
    # the history's and the prefix's ids: apply_chat_template's without the generation prompt, and the start of the prompt's ids
    for name, msgs, tools, effort in hist_cases:
        placed = Engine.with_tools(Engine.placed(eng, msgs), tools)[0]
        kw = {} if effort is None else {"reasoning_effort": effort}
        mode = "thinking" if effort is None else f"thinking:{effort}"
        want = list(tok.apply_chat_template(off_args(msgs), tools=tools, add_generation_prompt=False, tokenize=True, return_dict=True, **kw)["input_ids"])
        h, full = mine.encode(chat.history(placed, mode)), mine.encode(chat.encode(placed, mode))
        p = chat.prefix(placed, mode)
        p = mine.encode(p) if p else []
        ok = list(h) == want and list(full[:len(h)]) == list(h) and list(full[:len(p)]) == list(p)
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} ids of history {name} = apply_chat_template's ({len(want)}), history and prefix ({len(p)}) start the prompt's")
else:
    print("serve's ids: no tokenizer.json beside the template, skipped")
print("errors:", bad)
sys.exit(1 if bad else 0)
