"""Hy4-flash's hand-written chat encoder (models/hy_v4_flash/chat.py) against the checkpoint's chat_template.jinja, rendered
with jinja2 the way transformers' apply_chat_template renders it (ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks,
loopcontrols, its tojson filter and raise_exception), on conversations covering the template's branches; then the tool-call
parser (tools.py) on the template's own rendering of assistant turns. With the tokenizer files present and transformers
importable it also checks that tokenizing the text gives apply_chat_template's ids (no special tokens added twice).

No GPU, no weights. Needs jinja2 (test only; the engine does not).
usage: test_hy4_chat.py [CHECKPOINT_DIR or chat_template.jinja]   (default: STBL_HY4 or ~/models/Hy4-flash)
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(f"hy4_{name}", os.path.join(HERE, "models", "hy_v4_flash", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, T = load("chat"), load("tools")
arg = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("STBL_HY4", "~/models/Hy4-flash"))
ckpt = os.path.dirname(arg) if arg.endswith(".jinja") else arg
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


def official(msgs, effort, tools=None, add_generation_prompt=True, **kw):
    return template.render(messages=msgs, tools=tools, add_generation_prompt=add_generation_prompt, reasoning_effort=effort, **kw)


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
    ("user only", [{"role": "user", "content": "你好，介绍一下自己。"}], None, {}),
    ("system + user", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None, {}),
    ("tools, no system", [{"role": "user", "content": "weather?"}], TOOLS, {}),
    ("tools + system", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], TOOLS, {}),
    ("tools + empty system", [{"role": "system", "content": ""}, {"role": "user", "content": "weather?"}], TOOLS, {}),
    ("multi-turn with reasoning", [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning_content": "easy"},
        {"role": "user", "content": "and 2+2?"},
        {"role": "assistant", "content": "4", "reasoning": "also easy"},
    ], None, {}),
    ("tool round trip, responses reordered", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "calling", "reasoning_content": "think first", "tool_calls": CALLS},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "R1 part"}, " more"]},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "thanks"},
    ], TOOLS, {}),
    ("tool ids incomplete: no reorder", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": CALLS[0]["function"]}, CALLS[1]]},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"},
        {"role": "tool", "content": "R?"},
    ], TOOLS, {}),
    ("tool search output", [
        {"role": "user", "content": "find"},
        {"role": "assistant", "content": "", "tool_calls": [CALLS[0]]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "tool_search_output", "tools": TOOLS[:2]},
                                                           {"type": "text", "text": "after"}, {"output": "out!"}]},
    ], TOOLS, {}),
    ("list content, other role", [
        {"role": "developer", "content": "dev note"},
        {"role": "user", "content": [{"type": "text", "text": "part 1, "}, {"type": "text", "text": "part 2"}]},
    ], None, {}),
    ("last assistant (no generation prompt)", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], None, {}),
    ("raw last assistant", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "partial"}], None,
     {"raw_last_assistant": True}),
    ("preserved thinking off with tools", [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "r1"},
        {"role": "user", "content": "c"},
    ], TOOLS, {"preserved_thinking": False}),
    ("images: the part forms", [
        {"role": "user", "content": [{"type": "text", "text": "look: "}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                                     {"type": "image", "image": "AA"}, {"image": "AA"}, {"image_url": "data:image/png;base64,AA"},
                                     " which?"]},
    ], None, {}),
    ("images: two turns, system with an image", [
        {"role": "system", "content": [{"type": "text", "text": "S "}, {"type": "image", "image": "AA"}]},
        {"role": "user", "content": [{"type": "image", "image": "AA"}, {"type": "text", "text": "q1"}]},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": [{"type": "text", "text": "q2"}, {"type": "image", "image": "AA"}]},
    ], None, {}),
]

fails = 0
n = 0
for name, msgs, tools, kw in CASES:
    for effort in ("no_think", "high", "max"):
        for agp in (True, False):
            n += 1
            want = official(msgs, effort, tools, add_generation_prompt=agp, **kw)
            got = C.encode(msgs, effort, tools=tools, add_generation_prompt=agp, **kw)
            if got != want:
                fails += 1
                i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                print(f"FAIL {name} / {effort} / agp {agp}: first difference at {i}\n  want {want[max(0, i - 40):i + 60]!r}\n"
                      f"  got  {got[max(0, i - 40):i + 60]!r}")
# the engine's entry point: thinking_mode chat = no_think, tools from the leading system message (serve.py's with_tools)
chat = C.Chat(ckpt)
n += 2
if chat.encode([{"role": "user", "content": "hi"}], "chat") != official([{"role": "user", "content": "hi"}], "no_think"):
    fails += 1
    print("FAIL Chat.encode chat mode")
sys_tools = [{"role": "system", "content": "", "tools": TOOLS}, {"role": "user", "content": "weather?"}]
if chat.encode(sys_tools, "chat") != official([{"role": "system", "content": ""}, {"role": "user", "content": "weather?"}],
                                                "no_think", TOOLS):
    fails += 1
    print("FAIL Chat.encode tools in the system message")
# serve.py's prompt for a request with tools (Engine.with_tools: on the system message, or on a "tools_only" one when there is
# none): the template's text of the same messages and tools
sys.path.insert(0, HERE)
from serve import Engine  # noqa: E402
ask = {"role": "user", "content": "weather?"}
for name, msgs in (("no system", [ask]), ("empty system", [{"role": "system", "content": ""}, ask])):
    for mode, effort in (("chat", "no_think"), ("thinking", "high")):
        n += 1
        if chat.encode(Engine.with_tools(msgs, TOOLS)[0], mode) != official(msgs, effort, TOOLS):
            fails += 1
            print(f"FAIL serve's tools, {name}, {mode}")
# serve.py's prompt for developer messages and later system messages (Engine.placed, its default --mid-system inline): the
# template's text of the messages as sent (a developer turn, a system turn where it stands)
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
    for mode, effort in (("chat", "no_think"), ("thinking", "high")):
        n += 1
        if chat.encode(Engine.with_tools(Engine.placed(eng, msgs), tools)[0], mode) != official(msgs, effort, tools):
            fails += 1
            print(f"FAIL serve's {name}, {mode}")
as_sys = types.SimpleNamespace(dev_keeps=False, mid_keeps=eng.mid_keeps, mid_system="inline")  # counter-example: developer as system
if chat.encode(Engine.placed(as_sys, ROLE_CASES[0][1]), "chat") == official(ROLE_CASES[0][1], "no_think"):
    fails += 1
    print("NOT CAUGHT serve's developer: as a system message it gives the template's text")
n += 1
try:  # a video part is refused (the engine takes images, not videos)
    C.encode([{"role": "user", "content": [{"type": "video", "video": "x"}]}], "high")
    fails += 1
    print("NOT CAUGHT a video part rendered")
except NotImplementedError:
    pass
# an image_url part without its image_url: the template renders it as an image (an image pad with no picture behind it); the
# encoder refuses it first, naming the message and the part
bare = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
        {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url"}]}]
n += 2
if C.IMAGE_PAD not in official(bare, "high"):
    fails += 1
    print("CHANGED the template no longer renders a bare image_url part as an image")
try:
    C.encode(bare, "high")
    fails += 1
    print("NOT CAUGHT a bare image_url part rendered")
except ValueError as e:
    if "message 2, part 1" not in str(e):
        fails += 1
        print(f"FAIL the bare image_url part's error does not name message 2, part 1: {e}")
print(f"encoder: {n - fails} of {n} renderings equal to chat_template.jinja")

# the parser on the template's own rendering of assistant turns (the completion: what follows the generation prompt)
tools = T.Tools(chat)
pfails = 0
for effort, reasoning in (("no_think", ""), ("high", "let me think")):
    msg = {"role": "assistant", "content": "calling now", "reasoning_content": reasoning, "tool_calls": CALLS}
    full = official([{"role": "user", "content": "go"}, msg], effort, TOOLS, add_generation_prompt=False, preserved_thinking=True)
    prompt = official([{"role": "user", "content": "go"}], effort, TOOLS, add_generation_prompt=True)
    assert full.startswith(prompt[:-len(C.THINK_BEGIN + (C.THINK_END if effort == "no_think" else ""))])
    completion = full[len(prompt):]
    got = tools.parse(completion, "chat" if effort == "no_think" else "thinking")
    want_calls = [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                  for c in CALLS]
    ok = got["content"] == "calling now" and got["reasoning_content"] == reasoning and got["tool_calls"] == want_calls
    if not ok:
        pfails += 1
        print(f"FAIL parse ({effort}): {got}")
plain = tools.parse("Just text." + C.END, "chat")
if plain != {"role": "assistant", "content": "Just text.", "reasoning_content": "", "tool_calls": []}:
    pfails += 1
    print(f"FAIL parse plain: {plain}")
print(f"parser: {3 - pfails} of 3 completions parsed back")

# serve.py's history checkpoint and prefix snapshot: history() is the template's text without the generation prompt, the start
# of the prompt and of every later prompt of the conversation; prefix() is the leading system turn every conversation with the
# same system message (and tools) starts with; none without a leading system message
nfails = 0


def check(ok, what):
    global nfails
    nfails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {what}")


MODES = (("chat", "no_think"), ("thinking", "high"), ("thinking:max", "max"))
hist_cases = [(n, m, t) for n, m, t, kw in CASES if not kw and m[-1]["role"] != "assistant"] + list(ROLE_CASES)
for name, msgs, tls in hist_cases:
    placed = Engine.with_tools(Engine.placed(eng, msgs), tls)[0]
    for mode, effort in MODES:
        h, full = chat.history(placed, mode), chat.encode(placed, mode)
        check(h == official(msgs, effort, tls, add_generation_prompt=False) and full.startswith(h) and len(full) > len(h),
              f"history {name}, {mode}: the template without the generation prompt")
answer = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "look it up"}
conv = [{"role": "system", "content": "sys"}, {"role": "user", "content": "weather?"}]
for name, more in (("answer with reasoning", [answer, {"role": "user", "content": "and tomorrow?"}]),
                   ("answer sent back without its reasoning", [{"role": "assistant", "content": "It is sunny."}, {"role": "user", "content": "ok"}]),
                   ("tool call and result", [{"role": "assistant", "content": "", "tool_calls": [CALLS[0]]},
                                             {"role": "tool", "tool_call_id": "c1", "content": "R1"}])):
    for tls in (None, TOOLS):
        for mode, _ in MODES:
            M1, M2 = Engine.with_tools(conv, tls)[0], Engine.with_tools(conv + more, tls)[0]
            check(chat.encode(M2, mode).startswith(chat.history(M1, mode)), f"history {name}, tools {bool(tls)}, {mode}: the next prompt starts with it")
prefixes = {}
for name, msgs, tls in (("system", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None),
                        ("system, tools", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], TOOLS),
                        ("tools only", [{"role": "user", "content": "weather?"}], TOOLS),
                        ("system, later turns", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "a"}, answer,
                                                 {"role": "system", "content": "Note."}, {"role": "user", "content": "b"}], None)):
    for mode, effort in MODES:
        M = Engine.with_tools(msgs, tls)[0]
        p, full = chat.prefix(M, mode), chat.encode(M, mode)
        prefixes[(name, mode)] = p
        check(p is not None and p.endswith(C.END) and p.count(C.END) == 1 and full.startswith(p) and full[len(p):].startswith(C.START),
              f"prefix {name}, {mode}: the leading system turn, the start of the prompt")
check(prefixes[("system", "chat")] == prefixes[("system, later turns", "chat")] != prefixes[("system", "thinking")]
      and chat.prefix([{"role": "user", "content": "Hi"}], "chat") is None,
      "prefix: the same system message the same prefix, another effort another; none without one")
caught = not chat.encode(conv[:1], "chat") == prefixes[("system", "chat")]  # counter-example: the system message encoded alone
print(f"{'caught' if caught else 'NOT CAUGHT'} prefix: the system message's own encoding ends with the generation prompt")
nfails += not caught

# the arguments typed by the tool's schema (vLLM's hy_v4 parser _parse_value @ 926d5b1; this table its typings, tuples as JSON
# arrays), streamed in pieces (serve.Streamer on stream_calls) that add up to the final arguments
PROPS = {"s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"}, "o": {"type": "object"},
         "a": {"type": "array"}, "u": {"type": ["integer", "null"]}, "e": {"enum": [1, "a"]}, "x": {"description": "no type"},
         "r": {"$ref": "#/$defs/n"}, "w": {"anyOf": [{"type": "boolean"}, {"type": "string"}]}}
TYPED = [{"type": "function", "function": {"name": "typed", "parameters": {"type": "object", "properties": PROPS, "$defs": {"n": {"type": "integer"}}}}}]
VALS = ["123", "1.50", "1e2", "true", "0", "null", "[1, 2]", "{\"k\": 1}", "abc", "(1, 2)"]
S = list(VALS)
NUM = [123, 1.5, 100.0, True, 0, None, [1, 2], {"k": 1}, "abc", [1, 2]]
OFFICIAL = {"s": S, "i": NUM, "n": NUM, "b": NUM, "o": NUM, "a": NUM, "u": NUM, "e": S, "x": S, "r": NUM,
            "w": ["123", "1.50", "1e2", True, "0", "null", "[1, 2]", "{\"k\": 1}", "abc", "(1, 2)"], "zz": S}
wrong = []
for j, v in enumerate(VALS):
    text = C.TOOLCALLS_BEGIN + C.TOOLCALL_BEGIN + "typed" + "".join(C.ARGKEY_BEGIN + k + C.ARGKEY_END + C.ARGVALUE_BEGIN + v + C.ARGVALUE_END
                                                                   for k in OFFICIAL) + C.TOOLCALL_END + C.TOOLCALLS_END + C.END
    got = tools.parse(text, "chat", tools=TYPED)["tool_calls"][0]["function"]["arguments"]
    wrong += [(k, v, got[k]) for k in OFFICIAL if json.dumps(got[k]) != json.dumps(OFFICIAL[k][j])]
    other = tools.parse(text.replace("typed", "other", 1), "chat", tools=TYPED)["tool_calls"][0]["function"]["arguments"]
    wrong += [("other tool", k, v, other[k]) for k in OFFICIAL if other[k] != v]
check(not wrong, f"arguments by the schema: {12 * len(VALS)} typings as vLLM's hy_v4 {wrong[:4]}")
plain = tools.parse(C.TOOLCALLS_BEGIN + C.TOOLCALL_BEGIN + "f" + C.ARGKEY_BEGIN + "i" + C.ARGKEY_END + C.ARGVALUE_BEGIN + "123" + C.ARGVALUE_END
                    + C.TOOLCALL_END + C.TOOLCALLS_END, "chat")
check(plain["tool_calls"][0]["function"]["arguments"] == {"i": 123}, "arguments without the tools: JSON when it parses, as before")
s123 = text.replace("(1, 2)", "123")
caught = json.dumps(T.Tools(chat).parse(s123, "chat")["tool_calls"][0]["function"]["arguments"]["s"]) != json.dumps("123")  # counter-example: no schema
print(f"{'caught' if caught else 'NOT CAUGHT'} arguments: typed without the schema, a string parameter's \"123\" is a number")
nfails += not caught


def stream(tl, completion, tls, pieces):
    """The tool call deltas serve.Streamer sends for completion, grown piece by piece, and its final message's calls."""
    E = types.SimpleNamespace(stream_calls=getattr(tl, "stream_calls", lambda text, tools=None: None), edges=("", "", ""),
                              tool_stops=tl.stops, eos_token=chat.eos_token, thinks=lambda mode: False)
    sm = serve.Streamer(types.SimpleNamespace(E=E, tok=types.SimpleNamespace(decode="".join)), "chat", tls)
    early = [d for k in range(1, len(pieces) + 1) for d in sm.tool_deltas(pieces[:k])]
    msg = tl.parse(completion, "chat", tools=tls)
    for c in msg["tool_calls"]:
        c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
    return early, sm.final_tool_deltas(msg), msg["tool_calls"]


specials = sorted((v for k, v in vars(C).items() if k.isupper() and isinstance(v, str) and v.startswith("<")), key=len, reverse=True)


def pieces_of(text):  # a special string one piece (one token), other text a character each
    out, i = [], 0
    while i < len(text):
        s = next((s for s in specials if text.startswith(s, i)), text[i])
        out.append(s)
        i += len(s)
    return out


completion = (C.THINK_BEGIN + C.THINK_END + "Calling." + C.TOOLCALLS_BEGIN + C.TOOLCALL_BEGIN + "get_weather" + C.ARGKEY_BEGIN + "city"
              + C.ARGKEY_END + C.ARGVALUE_BEGIN + "北京 \"x\"" + C.ARGVALUE_END + C.ARGKEY_BEGIN + "days" + C.ARGKEY_END + C.ARGVALUE_BEGIN + "3"
              + C.ARGVALUE_END + C.TOOLCALL_END + C.TOOLCALL_BEGIN + "bare_tool" + C.TOOLCALL_END + C.TOOLCALLS_END + C.END)
early, final, calls = stream(tools, completion, TOOLS, pieces_of(completion))
sent = {}
for d in early + final:
    sent[d["index"]] = sent.get(d["index"], "") + d["function"].get("arguments", "")
names = [d["function"]["name"] for d in early if "name" in d["function"]]
check(names == ["get_weather", "bare_tool"] and [sent[i] for i in range(len(calls))] == [c["function"]["arguments"] for c in calls]
      and sum(1 for d in early if d["function"].get("arguments")) >= 3 and json.loads(calls[0]["function"]["arguments"]) == {"city": "北京 \"x\"", "days": 3},
      f"streamed arguments: {len(early)} deltas before the end, names {names}, the pieces add up to the final arguments")
early0, _, _ = stream(types.SimpleNamespace(parse=T.Tools(chat).parse, stops=tools.stops), completion, TOOLS, pieces_of(completion))
print(f"{'caught' if not early0 else 'NOT CAUGHT'} streamed arguments: without stream_calls nothing comes before the end")
nfails += bool(early0)
# serve.py on test_serve's stand-in library (one id per character, the special strings one id each) with this chat.py: each
# request held the tokens a new engine prefills for it (serve_checks)
import test_serve  # noqa: E402
for what, ok, detail in test_serve.serve_checks("hy_v4_flash", test_serve.HY_SPECIALS, (1,), 1):
    check(ok, f"serve {what}: {detail}")

# the engine's tokenization (model_registry.tokenizer: the tokenizers package on tokenizer.json) of the text vs
# apply_chat_template's ids (transformers 5, e.g. the hy4-ref venv; needs the tokenizer files)
tfails = 0
if os.path.exists(os.path.join(ckpt, "tokenizer.json")):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("tokenizer: transformers not importable, skipped")
    else:
        sys.path.insert(0, HERE)
        from run import Tok  # what run.py, serve.py and scripts/bench_suite.py tokenize with
        tok, mine_tok = AutoTokenizer.from_pretrained(ckpt), Tok(ckpt)
        for name, msgs, tls, kw in CASES[:7]:
            ids = tok.apply_chat_template(msgs, tools=tls, add_generation_prompt=True, reasoning_effort="no_think", tokenize=True,
                                          return_dict=True)["input_ids"]
            mine = mine_tok.encode(C.encode(msgs, "no_think", tools=tls))
            if list(ids) != list(mine):
                tfails += 1
                print(f"FAIL tokenizer {name}: apply_chat_template {list(ids)[:8]}... vs tok.encode {list(mine)[:8]}...")
        for name, msgs, tls in ROLE_CASES:  # serve's placement of developer and later system messages, as ids
            ids = tok.apply_chat_template(msgs, tools=tls, add_generation_prompt=True, reasoning_effort="no_think", tokenize=True,
                                          return_dict=True)["input_ids"]
            mine = mine_tok.encode(chat.encode(Engine.with_tools(Engine.placed(eng, msgs), tls)[0], "chat"))
            if list(ids) != list(mine):
                tfails += 1
                print(f"FAIL tokenizer serve's {name}: apply_chat_template {list(ids)[:8]}... vs serve's {list(mine)[:8]}...")
        print(f"tokenizer: {7 + len(ROLE_CASES) - tfails} of {7 + len(ROLE_CASES)} prompts tokenize as apply_chat_template does")
        # the history's and the prefix's ids: apply_chat_template's without the generation prompt, and the start of the prompt's ids
        for name, msgs, tls in hist_cases:
            placed = Engine.with_tools(Engine.placed(eng, msgs), tls)[0]
            for mode, effort in MODES:
                want = list(tok.apply_chat_template(msgs, tools=tls, add_generation_prompt=False, reasoning_effort=effort, tokenize=True,
                                                    return_dict=True)["input_ids"])
                h, full = list(mine_tok.encode(chat.history(placed, mode))), list(mine_tok.encode(chat.encode(placed, mode)))
                p = chat.prefix(placed, mode)
                p = list(mine_tok.encode(p)) if p else []
                check(h == want and full[:len(h)] == h and full[:len(p)] == p,
                      f"ids of history {name}, {mode} = apply_chat_template's ({len(want)}); history and prefix ({len(p)}) start the prompt's")
else:
    print(f"tokenizer: no {ckpt}/tokenizer.json, skipped")
print(f"history, prefix, arguments: {nfails} failed")
sys.exit(1 if fails or pfails or tfails or nfails else 0)
