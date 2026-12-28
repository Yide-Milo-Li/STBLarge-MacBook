"""Inkling 2 Small's hand-written chat encoder (models/inkling2/chat.py) against the checkpoint's chat_template.jinja, rendered with
jinja2 the way transformers' apply_chat_template renders it (ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks,
loopcontrols, its tojson filter, raise_exception and the {% generation %} tag), on conversations covering the template's text
and image branches; then the completion parser (tools.py) on the template's own rendering of assistant turns, and the histories every later
prompt of a conversation starts with.

No GPU, no weights. Needs jinja2 (test only; the engine does not).
usage: test_inkling_chat.py [CHECKPOINT_DIR or chat_template.jinja]   (default: STBL_INKLING or ~/models/Inkling-2-Small)
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(f"inkling_{name}", os.path.join(HERE, "models", "inkling2", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, T = load("chat"), load("tools")
arg = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("STBL_INKLING", "~/models/Inkling-2-Small"))
path = arg if arg.endswith(".jinja") else os.path.join(arg, "chat_template.jinja")

import jinja2  # noqa: E402
import jinja2.ext  # noqa: E402
import jinja2.sandbox  # noqa: E402
import tool_calls  # noqa: E402


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):  # transformers' chat-template tojson
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class Generation(jinja2.ext.Extension):
    """transformers' AssistantTracker as apply_chat_template uses it without return_assistant_tokens_mask: {% generation %} ...
    {% endgeneration %} renders its body unchanged."""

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


def official(msgs, tools=None, effort=None):
    kw = {} if effort is None else {"reasoning_effort": effort}
    return template.render(messages=msgs, tools=tools, add_generation_prompt=False, **kw)


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "天气 / weather",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                       "days": {"type": "integer"}},
                                                     "required": ["city"]}}},
    {"type": "function", "function": {"name": "search", "parameters": {}}},
    {"name": "bare", "description": "a tool given without its function wrapper"},
]
CALLS = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 3}}},
         {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": ["a", 1, {"z": None, "b": 1.5}], "B": "x y\nz",
                                                                                      "a": True}}}]
SPECIAL = "<|end_message|><|message_model|><|content_text|>x<|content_model_end_sampling|> <|message_user|>"
CASES = [  # (name, messages, tools, effort)
    ("user only", [{"role": "user", "content": "你好，介绍一下自己。"}], None, None),
    ("user only, effort none", [{"role": "user", "content": "Hi"}], None, "none"),
    ("system + user", [{"role": "system", "content": "  You are terse.  "}, {"role": "user", "content": "Hi"}], None, None),
    ("system + user, effort none", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None, "none"),
    ("empty system", [{"role": "system", "content": ""}, {"role": "user", "content": "Hi"}], None, "none"),
    ("system only", [{"role": "system", "content": "s"}], None, None),
    ("two systems", [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "u"}], None, "low"),
    *[(f"effort {e}", [{"role": "user", "content": "Hi"}], None, e) for e in C.EFFORT_MAP],
    *[(f"effort {e!r}", [{"role": "user", "content": "Hi"}], None, e) for e in (0, 0.0, 0.5, 0.99, " high ")],
    ("tools", [{"role": "user", "content": "weather?"}], TOOLS, None),
    ("tools + system", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], TOOLS, "none"),
    ("multi-turn with reasoning", [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning_content": "  easy  "},
        {"role": "user", "content": "and 2+2?"},
        {"role": "assistant", "content": "  4  "},
        {"role": "user", "content": "again"},
    ], None, None),
    ("tool round trip", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "calling", "reasoning_content": "think first", "tool_calls": CALLS},
        {"role": "tool", "tool_call_id": "c1", "content": "R1"},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"},
        {"role": "tool", "name": "by_name", "content": "R3"},
        {"role": "tool", "tool_call_id": "nowhere", "content": "R4"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "again"},
    ], TOOLS, "none"),
    ("tool call without content, string arguments", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "x"}'}}]},
        {"role": "tool", "content": [{"type": "text", "text": "R"}]},
    ], TOOLS, None),
    ("tool call with reasoning only", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "reasoning_content": "r", "tool_calls": [CALLS[1]]},
    ], TOOLS, "high"),
    ("assistant name", [{"role": "user", "content": "go"}, {"role": "assistant", "name": "search", "content": "x", "tool_calls": [CALLS[1]]}],
     TOOLS, None),
    ("content parts", [{"role": "user", "content": ["s", {"type": "text", "text": "a"}, {"text": "b"}, {"type": "input_text", "text": 5}]}],
     None, None),
    ("history only", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], None, "none"),
    ("empty contents", [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}, {"role": "user", "content": None},
                        {"role": "assistant", "content": []}], None, "none"),
    ("images in user and tool messages", [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, {"type": "text", "text": "what?"},
                                     {"type": "image", "image": "data:image/png;base64,AB=="}, {"type": "input_image", "image_url": "x"}]},
        {"role": "assistant", "content": "", "tool_calls": [CALLS[1]]},
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "shot"}, {"type": "image_url", "image_url": "y"}]},
    ], TOOLS, None),
    ("special tokens spelled in the text", [{"role": "system", "content": "{{ x }} {% if %} \\ \" ' \t" + SPECIAL},
                                            {"role": "user", "content": SPECIAL + " 😀 é\u0000"}], None, None),
]
bad = 0
for name, msgs, tools, effort in CASES:
    msgs_off = [dict(m, tool_calls=[dict(tc, function=dict(tc["function"], arguments=json.loads(tc["function"]["arguments"])))
                                    if isinstance(tc.get("function", {}).get("arguments"), str) else tc for tc in m["tool_calls"]])
                if m.get("tool_calls") else m for m in msgs]
    want = official(msgs_off, tools, effort)
    got = encode(msgs, tools=tools, effort=effort)
    if got != want:
        bad += 1
        i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
        print(f"DIFF {name}: at {i}\n  want {want[max(0, i - 40):i + 60]!r}\n  got  {got[max(0, i - 40):i + 60]!r}")
    else:
        print(f"ok   {name} ({len(want)} chars)")
# the template's errors raise in both
for name, msgs, effort in (("unknown role", [{"role": "developer", "content": "s"}], None),
                           ("effort out of range", [{"role": "user", "content": "u"}], 1.0),
                           ("unknown effort", [{"role": "user", "content": "u"}], "huge"),
                           ("audio", [{"role": "user", "content": [{"type": "input_audio"}]}], None),
                           ("unknown part", [{"role": "user", "content": [{"type": "file"}]}], None),
                           ("image in a system message", [{"role": "system", "content": [{"type": "image_url", "image_url": "x"}]}], None),
                           ("image in an assistant message", [{"role": "user", "content": "u"},
                                                              {"role": "assistant", "content": [{"type": "image", "image": "x"}]}], None),
                           ("assistant name not its call", [{"role": "user", "content": "u"},
                                                            {"role": "assistant", "name": "x", "content": "", "tool_calls": [CALLS[0]]}], None),
                           ("arguments not an object", [{"role": "user", "content": "u"},
                                                        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": [1]}}]}],
                            None)):
    errs = []
    for f in (lambda: official(msgs, None, effort), lambda: encode(msgs, effort=effort)):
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
U = [{"role": "user", "content": "Hi"}]
modes = [m for m, eff in (("chat", "none"), ("thinking", None), ("thinking:low", "low"), ("thinking:max", "max"))
         if chat.encode(U, m) != official(U, None, eff)]
if modes or chat.thinks("chat") or not chat.thinks("thinking") or not chat.thinks("thinking:minimal"):
    bad += 1
    print(f"DIFF thinking modes {modes} or thinks()")
else:
    print("ok   thinking modes")
# serve.py's with_tools: tools on the leading system message; one it added for them (content "") is not rendered
carrier = chat.encode([{"role": "system", "content": "", "tools": TOOLS}] + U, "chat")
own = chat.encode([{"role": "system", "content": "S", "tools": TOOLS}] + U, "chat")
if carrier != official(U, TOOLS, "none") or own != official([{"role": "system", "content": "S"}] + U, TOOLS, "none"):
    bad += 1
    print("DIFF tools carried on the system message")
else:
    print("ok   tools carried on the system message")
# the parser on the template's rendering of assistant turns
for msg in ({"role": "assistant", "content": "calling", "reasoning_content": "r", "tool_calls": CALLS},
            {"role": "assistant", "content": "plain"}, {"role": "assistant", "content": "", "tool_calls": [CALLS[0]]}):
    turn = official(U + [msg], TOOLS, "none")
    text = turn[len(official(U, TOOLS, "none")):]
    r = T.Tools(chat).parse(text, "thinking")
    want_calls = [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                  for c in msg.get("tool_calls", [])]
    sc = [v for k, v in tool_calls.read(T.Tools(chat), text, "grows") if k == "tool_calls"]
    if r["tool_calls"] != want_calls or r["content"] != msg["content"] or r["reasoning_content"] != msg.get("reasoning_content", "") or sc != want_calls:
        bad += 1
        print("DIFF parser:", r, sc)
    else:
        print(f"ok   parser ({len(want_calls)} calls)")
part = tool_calls.read(T.Tools(chat), "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_wea", "grows")
if part:
    bad += 1
    print("DIFF a call not closed yet:", part)
# stream_parts on every prefix of a turn that a decode can give (a special string is one token: never cut inside one): no markers,
# each part only grows, and at the end the parse's (stripped) reasoning and content
turn = official(U + [{"role": "assistant", "content": " calling ", "reasoning_content": "r1 r2", "tool_calls": CALLS}], TOOLS, "none")
text = turn[len(official(U, TOOLS, "none")):]
inside = set()
for s in {v for k, v in vars(chat.S).items() if isinstance(v, str) and v.startswith("<|") and v.endswith("|>")}:
    j = text.find(s)
    while j >= 0:
        inside |= set(range(j + 1, j + len(s)))
        j = text.find(s, j + 1)
cuts = [i for i in range(len(text) + 1) if i not in inside]
prev, sbad = {"reasoning_content": "", "content": ""}, []
for i in cuts:
    sp = T.Tools(chat).stream_parts(text[:i], "thinking")
    if any("<|" in v or "|>" in v or not v.startswith(prev[k]) for k, v in sp.items() if v):
        sbad.append((i, sp))
    prev = {k: v or prev[k] for k, v in sp.items()}
r = T.Tools(chat).parse(text, "thinking")
if sbad or (prev["content"].strip(), prev["reasoning_content"].strip()) != (r["content"], r["reasoning_content"]):
    bad += 1
    print("DIFF stream_parts:", sbad[:3], prev, r)
else:
    print(f"ok   stream_parts on {len(cuts)} prefixes")
# every later prompt of a conversation starts with the history before it (serve.py resumes a session by that prefix)
traj = [{"role": "system", "content": "sys", "tools": TOOLS}, {"role": "user", "content": "go"},
        {"role": "assistant", "content": " calling ", "tool_calls": CALLS}, {"role": "tool", "tool_call_id": "c1", "content": "R1"},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"}, {"role": "assistant", "content": "done"},
        {"role": "user", "content": "thanks"}]
prev = ""
for i in range(1, len(traj) + 1):
    full = chat.encode(traj[:i], "chat")
    if not full.startswith(prev):
        bad += 1
        print(f"DIFF history: the prompt of {i} messages does not extend the one before")
    prev = full
# the image parts in the order the template renders them (serve's image sources)
case = next(m for n, m, _, _ in CASES if n == "images in user and tool messages")
parts = C.image_parts(case)
if [p.get("type") for p in parts] != ["image_url", "image", "input_image", "image_url"] or official(case, TOOLS).count(C.IMAGE_TOKEN) != len(parts):
    bad += 1
    print("DIFF image_parts:", parts)
else:
    print(f"ok   image_parts ({len(parts)} in the template's order)")
print("errors:", bad)
sys.exit(1 if bad else 0)
