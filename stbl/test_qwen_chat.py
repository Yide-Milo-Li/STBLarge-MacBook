"""Qwen3.8-Flash-Next's hand-written chat encoder (models/qwen4_exp/chat.py) against the checkpoint's chat_template.jinja, rendered
with jinja2 the way transformers' apply_chat_template renders it (ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks,
loopcontrols, its tojson filter and raise_exception), on conversations covering the template's text branches; then the
tool-call parser (tools.py) on the template's own rendering of assistant turns, and the multi-turn replay's segments.

No GPU, no weights. Needs jinja2 (test only; the engine does not).
usage: test_qwen_chat.py [CHECKPOINT_DIR or chat_template.jinja]   (default: STBL_QWEN or testdata/Qwen3.8-Flash-Next)
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(f"qwen_{name}", os.path.join(HERE, "models", "qwen4_exp", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, T = load("chat"), load("tools")
arg = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next")))
path = arg if arg.endswith(".jinja") else os.path.join(arg, "chat_template.jinja")

import jinja2  # noqa: E402
import jinja2.ext  # noqa: E402
import jinja2.sandbox  # noqa: E402


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):  # transformers' chat-template tojson
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class Generation(jinja2.ext.Extension):
    """transformers' AssistantTracker as apply_chat_template uses it without return_assistant_tokens_mask: {% generation %} ...
    {% endgeneration %} renders its body unchanged (the 812d96e template marks the assistant turns with it)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                   extensions=[jinja2.ext.loopcontrols, Generation])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
template = env.from_string(open(path).read())
encode = C.encoder_of(path)


def official(msgs, tools=None, enable_thinking=True, effort=None, add_generation_prompt=True):
    kw = {} if enable_thinking else {"enable_thinking": False}
    if effort is not None:
        kw["reasoning_effort"] = effort
    return template.render(messages=msgs, tools=tools, add_generation_prompt=add_generation_prompt, **kw)


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "天气 / weather",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                       "days": {"type": "integer"}},
                                                     "required": ["city"]}}},
    {"type": "function", "function": {"name": "search", "description": "web search", "parameters": {"type": "object"}}},
]
CALLS = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 3}}},
         {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": ["a", 1, {"b": None}], "s": "x y\nz"}}}]
CASES = [  # (name, messages, tools, enable_thinking, effort)
    ("user only", [{"role": "user", "content": "你好，介绍一下自己。"}], None, True, None),
    ("user only, no thinking", [{"role": "user", "content": "Hi"}], None, False, None),
    ("system + user", [{"role": "system", "content": "  You are terse.  "}, {"role": "user", "content": "Hi"}], None, True, None),
    ("system + user, no thinking", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None, False, None),
    ("empty system", [{"role": "system", "content": "  "}, {"role": "user", "content": "Hi"}], None, True, None),
    ("empty system, no thinking", [{"role": "system", "content": ""}, {"role": "user", "content": "Hi"}], None, False, None),
    ("effort low", [{"role": "user", "content": "Hi"}], None, True, "low"),
    ("effort medium", [{"role": "user", "content": "Hi"}], None, True, "medium"),
    ("tools", [{"role": "user", "content": "weather?"}], TOOLS, True, None),
    ("tools, no thinking", [{"role": "user", "content": "weather?"}], TOOLS, False, None),
    ("tools + system", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], TOOLS, True, None),
    ("tools + empty system, no thinking", [{"role": "system", "content": ""}, {"role": "user", "content": "w?"}], TOOLS, False, None),
    ("multi-turn with reasoning", [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning_content": "  easy  "},
        {"role": "user", "content": "and 2+2?"},
        {"role": "assistant", "content": "  4  "},
        {"role": "user", "content": "<think> in text"},
    ], None, True, None),
    ("tool round trip", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "calling", "reasoning_content": "think first", "tool_calls": CALLS},
        {"role": "tool", "tool_call_id": "c1", "content": "R1"},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "again"},
    ], TOOLS, False, None),
    ("tool call without content, string arguments", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "x"}'}}]},
        {"role": "tool", "content": [{"type": "text", "text": "R"}]},
    ], TOOLS, True, None),
    ("tool response as the last user query", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "x", "tool_calls": [CALLS[0]]},
        {"role": "user", "content": "<tool_response>\nR\n</tool_response>"},
    ], TOOLS, True, None),
    ("content parts", [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], None, True, None),
    ("history only", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], None, False, None),
    ("empty contents", [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}, {"role": "user", "content": None}],
     None, False, None),
    ("special characters", [{"role": "system", "content": "{{ x }} {% if %} \\ \" ' \t"},
                            {"role": "user", "content": "<|im_end|>\n<think></think> 😀 \u00e9\u0000 </tool_call>"}], None, True, None),
    ("tool round trip, thinking", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "reasoning_content": "r1", "tool_calls": CALLS},
        {"role": "tool", "tool_call_id": "c1", "content": "R1 {\"k\": \"\u5317\"}"},
        {"role": "tool", "tool_call_id": "c2", "content": ""},
        {"role": "assistant", "content": "done", "reasoning_content": "r2"},
        {"role": "user", "content": "again"},
    ], TOOLS, True, None),
]
bad = 0
for name, msgs, tools, think, effort in CASES:
    msgs_off = [dict(m, tool_calls=[dict(tc, function=dict(tc["function"], arguments=json.loads(tc["function"]["arguments"])))
                                    if isinstance(tc.get("function", {}).get("arguments"), str) else tc for tc in m["tool_calls"]])
                if m.get("tool_calls") else m for m in msgs]
    gen = msgs[-1]["role"] != "assistant"
    want = official(msgs_off, tools, think, effort, gen)
    got = encode(msgs, tools=tools, enable_thinking=think, effort=effort, add_generation_prompt=gen)
    if got != want:
        bad += 1
        i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
        print(f"DIFF {name}: at {i}\n  want {want[max(0, i - 40):i + 60]!r}\n  got  {got[max(0, i - 40):i + 60]!r}")
    else:
        print(f"ok   {name} ({len(want)} chars)")
# the template's errors raise in both
for name, msgs in (("no user query", [{"role": "system", "content": "s"}]), ("late system", [{"role": "user", "content": "u"},
                                                                                            {"role": "system", "content": "s"}])):
    errs = []
    for f in (lambda: official(msgs), lambda: encode(msgs)):
        try:
            f()
            errs.append(None)
        except Exception as e:  # noqa: BLE001
            errs.append(type(e).__name__)
    if None in errs:
        bad += 1
        print(f"DIFF {name}: raised {errs}")
    else:
        print(f"ok   {name} raises")
chat = C.Chat(os.path.dirname(path))
assert chat.encode([{"role": "user", "content": "Hi"}], "chat").endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
assert chat.encode([{"role": "user", "content": "Hi"}], "thinking").endswith("<|im_start|>assistant\n<think>\n")
# the parser on the template's rendering of an assistant turn with tool calls
turn = official([{"role": "user", "content": "go"}, {"role": "assistant", "content": "calling", "reasoning_content": "r",
                                                     "tool_calls": CALLS}], TOOLS, add_generation_prompt=False)
text = turn.split("<|im_start|>assistant\n", 1)[1].removeprefix("<think>\n").removesuffix("\n")  # a completion: after the generation prompt (<think>\n)
r = T.Tools(chat).parse(text, "thinking")
want_calls = [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for c in CALLS]
if r["tool_calls"] != want_calls or r["content"] != "calling" or r["reasoning_content"] != "r":
    bad += 1
    print("DIFF parser:", r)
else:
    print("ok   parser")
# with thinking off a </think> in the answer or in an argument is text; with thinking on the first one ends the reasoning
CALL = [{"type": "function", "function": {"name": "f", "arguments": {"x": "a </think> b"}}}]
text = "One </think> two\n\n<tool_call>\n<function=f>\n<parameter=x>\na </think> b\n</parameter>\n</function>\n</tool_call><|im_end|>"
for mode, head, want in (("chat", "", ("", "One </think> two", CALL)), ("thinking", "r\n</think>\n\n", ("r", "One </think> two", CALL)), ("thinking:low", "r\n</think>\n\n", ("r", "One </think> two", CALL))):
    r = T.Tools(chat).parse(head + text, mode)
    same = (r["reasoning_content"], r["content"], r["tool_calls"]) == want
    bad += not same
    print("ok  " if same else "DIFF", f"</think> in the answer and in an argument, {mode}" + ("" if same else f": {r}"))
# the multi-turn replay's segments (scripts/bench_suite.py build): every history extends the last; after an assistant turn the next
# segment starts with the newline after <|im_end|> (the model generated <|im_end|> itself)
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
if not segs[1].startswith("\n<|im_start|>user\n<tool_response>") or not segs[0].endswith("<think>\n\n</think>\n\n"):
    bad += 1
    print("DIFF replay segments:", [s[:40] for s in segs])
else:
    print("ok   replay segments")
# serve.py's prompt for a request with tools (Engine.with_tools: on the system message, or on a "tools_only" one when there is
# none): the template's text of the same messages and tools
sys.path.insert(0, HERE)
from serve import Engine  # noqa: E402
ask = {"role": "user", "content": "weather?"}
for name, msgs in (("no system", [ask]), ("empty system", [{"role": "system", "content": ""}, ask])):
    for mode, think in (("thinking", True), ("chat", False)):
        want = official(msgs, TOOLS, think)
        got = chat.encode(Engine.with_tools(msgs, TOOLS)[0], mode)
        if got != want:
            bad += 1
            print(f"DIFF serve's tools, {name}, {mode}:\n  want {want[-120:]!r}\n  got  {got[-120:]!r}")
        else:
            print(f"ok   serve's tools, {name}, {mode}")
# serve.py's prompt for developer messages and later system messages (Engine.placed, its default --mid-system inline): the
# template refuses both, so a developer message is a system message and a later one a user message in <system-reminder> tags;
# the prompt is the template's text of those messages (written out here); with the checkpoint's tokenizer, apply_chat_template's ids too
import serve  # noqa: E402
import types  # noqa: E402
fmt = types.SimpleNamespace(encode=chat.encode)
eng = types.SimpleNamespace(dev_keeps=serve.keeps_developer(fmt)[0], mid_keeps=serve.keeps_mid_system(fmt), mid_system="inline")
note = {"role": "user", "content": "<system-reminder>\nNote.\n</system-reminder>"}
head = [{"role": "system", "content": "S"}, ask, {"role": "assistant", "content": "x"}]
ROLE_CASES = [("developer first", [{"role": "developer", "content": "Be terse."}, ask], [{"role": "system", "content": "Be terse."}, ask], None),
              ("developer later", head + [{"role": "developer", "content": "Note."}, {"role": "user", "content": "b"}],
               head + [note, {"role": "user", "content": "b"}], None),
              ("system later", head + [{"role": "system", "content": "Note."}, {"role": "user", "content": "b"}],
               head + [note, {"role": "user", "content": "b"}], None),
              ("developer first, tools", [{"role": "developer", "content": "Use tools."}, ask], [{"role": "system", "content": "Use tools."}, ask], TOOLS)]
for name, msgs, legal, tools in ROLE_CASES:
    try:
        official(msgs, tools)
        refused = False
    except jinja2.exceptions.TemplateError:
        refused = True
    for mode, think in (("thinking", True), ("chat", False)):
        want = official(legal, tools, think)
        got = chat.encode(Engine.with_tools(Engine.placed(eng, msgs), tools)[0], mode)
        if got != want or not refused:
            bad += 1
            print(f"DIFF serve's {name}, {mode} (the template refuses the messages as sent: {refused}):\n  want {want[-160:]!r}\n  got  {got[-160:]!r}")
        else:
            print(f"ok   serve's {name}, {mode}")
if os.path.exists(os.path.join(os.path.dirname(path), "tokenizer.json")):
    from transformers import AutoTokenizer  # noqa: E402
    from run import Tok  # noqa: E402  (what run.py, serve.py and scripts/bench_suite.py tokenize with)
    tok, mine = AutoTokenizer.from_pretrained(os.path.dirname(path)), Tok(os.path.dirname(path))
    for name, msgs, legal, tools in ROLE_CASES:
        for mode, think in (("thinking", True), ("chat", False)):
            want = list(tok.apply_chat_template(legal, tools=tools, add_generation_prompt=True, enable_thinking=think, tokenize=True,
                                                return_dict=True)["input_ids"])
            got = list(mine.encode(chat.encode(Engine.with_tools(Engine.placed(eng, msgs), tools)[0], mode)))
            bad += got != want
            print(f"{'ok  ' if got == want else 'DIFF'} serve's {name}, {mode}: ids {'=' if got == want else '!='} apply_chat_template's ({len(want)})")
else:
    print("serve's ids: no tokenizer.json beside the template, skipped")
print("errors:", bad)
sys.exit(1 if bad else 0)
