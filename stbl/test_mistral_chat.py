# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""NemoChonk-Nano-95B-A7B-Preview's chat encoder (models/mistral_large5/chat.py) against mistral_common's ids of the same
conversations (testdata/NemoChonk-Nano-95B-A7B-Preview/chat_ids.json, written by scripts/gen_mistral_chat_fixtures.py): plain,
system messages, several turns, each reasoning effort, tools, tool calls and their results, the assistant's reasoning, scripts and
emoji, numbers, white space, control tokens' text in a message, images (each image's rows of [IMG], [IMG_BREAK] and [IMG_END]
where mistral_common puts them; vision_pre's layout, the sizes from the PNG headers). Then the completions' reader (tools.py:
parse, stream_parts, stream_calls) on the official rendering of assistant turns, the histories and prefixes serve.py keeps, the
multi-turn replay's segments, serve.py's placing of tools, and stbl/tekken.py with run.py's Tok on a small tekken.json made here.

No GPU, no weights, no mistral_common. Without tekken.json chat.py tokenizes through the fixture's record of each text's official
ids (a text it asks for that is not there is a difference); with the checkpoint's tekken.json (its directory as the argument, or
STBL_MISTRAL) the same checks run through stbl/tekken.py too.
usage: test_mistral_chat.py [CHECKPOINT_DIR]
"""
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "testdata", "NemoChonk-Nano-95B-A7B-Preview")


def load(name):
    spec = importlib.util.spec_from_file_location(f"mistral_{name}", os.path.join(HERE, "models", "mistral_large5", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, T = load("chat"), load("tools")
VP = load("vision_pre")  # the image layout (no image library needed: the sizes come from the PNG headers)
FIX = json.load(open(os.path.join(DATA, "chat_ids.json"), encoding="utf-8"))
ckpt = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STBL_MISTRAL", "")
ckpt = os.path.expanduser(ckpt)

from serve import Engine  # noqa: E402  (importing serve loads no library)
import serve  # noqa: E402

bad = 0


def say(name, ok, detail=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name}" + (f": {detail}" if detail else ""))


class Recorded:
    """The official tokenizer as far as the fixture saw it: each text mistral_common tokenized, with its ids."""

    def __init__(self, fix):
        self.pieces, self.special_ids = fix["pieces"], fix["special"]
        self.model_settings_builder = fix["model_settings_builder"]
        self.asked = set()

    def encode_plain(self, text):
        self.asked.add(text)
        if text not in self.pieces:
            raise KeyError(f"chat.py tokenized {text[:60]!r}, a text the official encoder did not")
        return list(self.pieces[text])


def engine_msgs(case):
    """The case's messages as serve.py hands them to chat.py: the request's tools on the system message, else on a carrier."""
    return Engine.with_tools(case["messages"], case["tools"])[0]


def expanded(chat, msgs, ids):
    """ids with each image's one [IMG] expanded to its rows (vision_pre.expand), the grids from the parts' PNG headers, in
    chat.image_parts' order; ids as they are for a conversation without images"""
    parts = chat.image_parts(msgs)
    if not parts:
        return ids
    import base64
    cfg = VP.Config(FIX["image"], FIX["special"])
    grids = []
    for p in parts:
        u = p.get("image_url") if p.get("type") == "image_url" else p.get("image")
        u = u.get("url") if isinstance(u, dict) else u
        w, h = VP.header_size(base64.b64decode(u.partition(",")[2]))
        grids.append(VP.grid_of(h, w, cfg))
    return VP.expand(ids, grids, cfg)[0]


def chats():
    rec = C.Chat(DATA)
    rec._tok = Recorded(FIX)
    out = [("recorded", rec)]
    if ckpt and os.path.isfile(os.path.join(ckpt, "tekken.json")):
        out.append(("tekken.json", C.Chat(ckpt)))
    else:
        print("tekken.json: no checkpoint given (argument or STBL_MISTRAL), the checks through stbl/tekken.py skipped")
    return out


# ---- the official ids, case by case
for label, chat in chats():
    rows, diffs = 0, []
    for case in FIX["cases"]:
        rows += 1
        try:
            got, text = chat.encode_ids(engine_msgs(case), case["thinking_mode"]), chat.encode(engine_msgs(case), case["thinking_mode"])
            if chat.image_parts(engine_msgs(case)):  # the official text has each image's rows: compared through the ids
                got, text = expanded(chat, engine_msgs(case), got), case["text"]
        except (ValueError, KeyError) as e:
            if "error" not in case:
                diffs.append(f"{case['name']}: raised {type(e).__name__}: {e}")
            continue
        if "error" in case:
            diffs.append(f"{case['name']}: no error, the official encoder's: {case['error'][:80]}")
        elif got != case["ids"] or text != case["text"]:
            k = next((j for j, (x, y) in enumerate(zip(got, case["ids"])) if x != y), min(len(got), len(case["ids"])))
            diffs.append(f"{case['name']}: ids differ at {k} ({got[k:k + 4]} vs {case['ids'][k:k + 4]}); text {'=' if text == case['text'] else '!='}")
    say(f"{label}: official ids", not diffs, f"{rows} cases" + ("; " + "; ".join(diffs[:5]) if diffs else ""))
    if label == "recorded":
        unused = set(FIX["pieces"]) - chat.tok.asked
        say("recorded: every text the official encoder tokenized, chat.py tokenized too", not unused, f"{len(unused)} not")
    # the start of every prompt: histories (each message boundary) and the prefix serve.py snapshots
    hist_bad, pre_bad, n = [], [], 0
    for case in FIX["cases"]:
        if "error" in case:
            continue
        M, mode = engine_msgs(case), case["thinking_mode"]
        full = chat.encode_ids(M, mode)
        for j in range(1, len(M) + 1):
            if j < len(M) and M[j]["role"] == M[j - 1]["role"]:
                continue  # (messages of one role in a row are one message: its history is the group's, the results in call order)
            try:
                h = chat.history_ids(M[:j], mode)
            except (ValueError, KeyError):
                continue
            n += 1
            if full[:len(h)] != h:
                hist_bad.append(f"{case['name']}[:{j}]")
        p = chat.prefix_ids(M, mode)
        if p is not None:
            k = next((i for i, m in enumerate(M) if m.get("role") != "system"), len(M))
            other = M[:k] + [{"role": "user", "content": "another question"}]
            if full[:len(p)] != p or (k < len(M) and M[k]["role"] == "user" and label != "recorded"
                                      and chat.encode_ids(other, mode)[:len(p)] != p) or len(p) >= len(full):
                pre_bad.append(case["name"])
    say(f"{label}: history_ids start the prompt", not hist_bad, f"{n} histories" + (f"; {hist_bad[:4]}" if hist_bad else ""))
    say(f"{label}: prefix_ids start the prompt (and another question's)", not pre_bad, f"{pre_bad[:4]}" if pre_bad else "")

chat = C.Chat(DATA)
chat._tok = Recorded(FIX)
tools = T.Tools(chat)
S = chat.S

# ---- thinking modes and efforts
levels = tuple(FIX["model_settings_builder"]["reasoning_effort"]["values"])
default = FIX["model_settings_builder"]["reasoning_effort"]["default"]
say("efforts: the tokenizer's levels, model.json's", chat.levels() == levels == ("low", "high", "max")
    and tuple(serve.model_registry.MODELS["mistral_large5"]["efforts"]) == tuple(sorted(levels, key=serve.ANTHROPIC_EFFORTS.index)),
    f"{chat.levels()} / {serve.model_registry.MODELS['mistral_large5'].get('efforts')}")
say("efforts: Anthropic's effort to the next level up", [serve.template_effort("mistral_large5", x) for x in serve.ANTHROPIC_EFFORTS]
    == ["thinking:low", "thinking:high", "thinking:high", "thinking:max", "thinking:max"])
modes = {m: chat.encode([{"role": "user", "content": "x"}], m) for m in ("chat", "thinking", "thinking:low", "thinking:high", "thinking:max")}
say("efforts: chat and thinking are the request without one (the default, high)", default == "high"
    and modes["chat"] == modes["thinking"] == modes["thinking:high"] and all(f'"reasoning_effort": "{x}"' in modes[f"thinking:{x}"] for x in levels))
say("thinks: the thinking modes", [chat.thinks(m) for m in modes] == [False, True, True, True, True])
refused = []
for m in ("thinking:medium", "thinking:xhigh", "chat:low", "fast"):
    try:
        chat.encode([{"role": "user", "content": "x"}], m)
    except ValueError:
        refused.append(m)
say("efforts: a level the tokenizer does not list is refused", len(refused) == 4, f"{refused}")

# ---- serve.py's placing: tools on the system message or a carrier, developer and later system messages
ask = {"role": "user", "content": "weather?"}
tl = FIX["cases"][7]["tools"]
carrier = Engine.with_tools([ask], tl)[0]
say("serve: the tools carrier is no message", chat.encode(carrier, "chat") == chat.encode([{"role": "system", "content": "", "tools": tl},
                                                                                           ask], "chat").replace("[SYSTEM_PROMPT][/SYSTEM_PROMPT]", ""))
fmt = type("F", (), {"encode": staticmethod(chat.encode)})
say("serve: a developer message is refused (serve makes it a system message)", serve.keeps_developer(fmt)[0] is False)
say("serve: a later system message is rendered where it stands", serve.keeps_mid_system(fmt) is True)

# ---- the completions: the official rendering of assistant turns, read back
def completion(case):
    """The official text of the case's last assistant turn: after the last [/INST] or [/TOOL_RESULTS]."""
    t = case["text"]
    return t[max(t.rindex(S.INST_END) + len(S.INST_END), t.rfind(S.RESULTS_END) + len(S.RESULTS_END)):]


def want_msg(m):
    calls = [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]
                                               if isinstance(c["function"]["arguments"], dict) else json.loads(c["function"]["arguments"])}}
             for c in m.get("tool_calls") or []]
    return {"role": "assistant", "content": (m.get("content") or "").strip(), "reasoning_content": (m.get("reasoning_content") or "").strip(),
            "tool_calls": calls}


rows, diffs = 0, []
for case in FIX["cases"]:
    if "error" in case or case["messages"][-1]["role"] != "assistant":
        continue
    text = completion(case)
    for mode in ("chat", "thinking"):
        rows += 1
        got, want = tools.parse(text, mode), want_msg(case["messages"][-1])
        if got != want:
            diffs.append(f"{case['name']} {mode}: {got}")
    # streaming: what a client sees grows only, and ends as the parsed message (stripped); the calls' argument text is the start
    # of the final one at every length
    final = tools.parse(text, "thinking")
    fin_args = [json.dumps(c["function"]["arguments"], ensure_ascii=False) for c in final["tool_calls"]]
    seen, last = {"reasoning_content": "", "content": ""}, None
    inside = {i for tk_ in vars(S).values() if isinstance(tk_, str) and tk_.startswith(("[", "<"))
              for at in range(len(text)) if text.startswith(tk_, at) for i in range(at + 1, at + len(tk_))}  # (a token is whole)
    for n in range(0, len(text) + 1):
        if n in inside:
            continue
        p = tools.stream_parts(text[:n], "thinking")
        if p is not None:
            for k in seen:
                if not p[k].startswith(seen[k]):
                    diffs.append(f"{case['name']}: {k} shrank at {n}")
                seen[k] = p[k]
        sc = tools.stream_calls(text[:n])
        got_t = [("{" + ", ".join(f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}" for k, v in x["params"])
                  if x["params"] else "") + ("}" if x["closed"] and x["params"] else "{}" if x["closed"] else "") for x in sc]
        if len(got_t) > len(fin_args) or not all(w.startswith(g) for g, w in zip(got_t, fin_args)):
            diffs.append(f"{case['name']}: stream_calls at {n}: {got_t}")
        last = (sc, got_t)
    if seen["content"].strip() != final["content"] or seen["reasoning_content"].strip() != final["reasoning_content"]:
        diffs.append(f"{case['name']}: streamed parts {seen} != parsed")
    if last[1] != fin_args or [x["name"] for x in last[0]] != [c["function"]["name"] for c in final["tool_calls"]]:
        diffs.append(f"{case['name']}: streamed calls {last[1]} != {fin_args}")
say("tools: parse, stream_parts and stream_calls on the official assistant turns", not diffs, f"{rows} parses" + ("; " + "; ".join(diffs[:4]) if diffs else ""))
cases = {
    "cut in the reasoning": ("[THINK]still thinking", "chat", "", "still thinking", []),
    "no [THINK] (a thinking turn's text)": ("plan[/THINK]Done.</s>", "thinking", "Done.", "plan", []),
    "no reasoning at all": ("Plain answer.</s>", "chat", "Plain answer.", "", []),
    "calls straight from the reasoning": ("[THINK]r[TOOL_CALLS]now[ARGS]{}</s>", "chat", "", "r", [("now", {})]),
    "white space before the calls": ("[THINK]r[/THINK]\n\n[TOOL_CALLS]search[ARGS]{\"q\": \"x\"} trailing</s>", "chat", "", "r", [("search", {"q": "x"})]),
    "a call without [ARGS]": ("[TOOL_CALLS]search{\"q\": 1}</s>", "chat", "", "", [("search", {"q": 1})]),
    "arguments that are no JSON": ("[TOOL_CALLS]search[ARGS]{oops</s>", "chat", "", "", [("search", "{oops")]),
}
for name, (text, mode, content, reasoning, calls) in cases.items():
    r = tools.parse(text, mode)
    say(f"tools: {name}", r["content"] == content and r["reasoning_content"] == reasoning
        and [(c["function"]["name"], c["function"]["arguments"]) for c in r["tool_calls"]] == calls, f"{r}")
say("tools: stream_parts leaves a text without [THINK] to serve", tools.stream_parts("Plain", "chat") is None
    and tools.stream_parts("", "chat") == {"reasoning_content": "", "content": ""}
    and tools.stream_parts("[THINK]ab[/THINK] cd[TOOL_CALLS]x", "chat") == {"reasoning_content": "ab", "content": "cd"})
say("tools: a call is closed by the end token", tools.stream_calls("[TOOL_CALLS]now[ARGS]</s>") == [{"name": "now", "params": [], "closed": True}]
    and tools.stream_calls("[TOOL_CALLS]now") == [] and tools.stream_calls("[TOOL_CALLS]now[ARGS]{\"a\"") == [{"name": "now", "params": [], "closed": False}])

# ---- the multi-turn replay (scripts/bench_suite.py build): each history extends the last
case = next(c for c in FIX["cases"] if c["name"] == "long_multi")
M = engine_msgs(case)
prev, ok, segs = [], True, []
for i in [k for k, m in enumerate(M) if m["role"] == "assistant"]:
    full = chat.encode_ids(M[:i], "chat")
    ok &= full[:len(prev)] == prev
    segs.append(chat.segment_ids(prev, full) if prev else full)
    prev = chat.encode_ids(M[:i + 1], "chat")
say("replay: each turn extends the history, its segment the rest (from the user's [INST], the model wrote </s>)",
    ok and len(segs) == 4 and all(s_[0] == FIX["special"]["[INST]"] for s_ in segs[1:]))

# ---- stbl/tekken.py and run.py's Tok on a small tekken.json (its pattern the checkpoint's, a vocab of the bytes and a few merges)
import base64  # noqa: E402
import tekken  # noqa: E402
from run import Tok  # noqa: E402
import json_constraint  # noqa: E402
work = tempfile.mkdtemp(prefix="stbl-test-tekken-")
merged = [b"he", b"ll", b"hell", b"hello", b" w", b"or", b" wor", b"ld", b" world", b"\xe6\x97", b"\xe6\x97\xa5"]
vocab = [bytes([i]) for i in range(256)] + merged
named = {t: i for t, i in FIX["special"].items() if i < 40}
spec = {"config": {**FIX["config"], "default_vocab_size": 40 + len(vocab), "default_num_special_tokens": 40},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode(), "token_str": b.decode("latin-1")} for i, b in enumerate(vocab)],
        "special_tokens": [{"rank": i, "token_str": t, "is_control": True} for t, i in sorted(named.items(), key=lambda x: x[1])]}
json.dump(spec, open(os.path.join(work, "tekken.json"), "w"))
tk, tok = tekken.Tekken(os.path.join(work, "tekken.json")), Tok(work)
n = 40
ids = tk.encode_plain("hello world 日")
say("tekken: BPE merges by rank, a whole piece as one token", ids == [n + 256 + 3, n + 256 + 8, n + ord(" "), n + 256 + 10], f"{ids}")
say("tekken: a special token's text is plain text in encode_plain, the token in encode",
    tk.encode_plain("</s>") == [n + b for b in b"</s>"] and tk.encode("x</s>[/THINK]", add_special_tokens=False) == [n + ord("x"), 2, named["[/THINK]"]]
    and tk.encode("x") == [1, n + ord("x")])
say("tekken: decode keeps the special tokens, bad bytes as U+FFFD", tk.decode([1, n + 256 + 3, named["[THINK]"], n + 0xe6]) == "<s>hello[THINK]\ufffd")
say("tekken: <SPECIAL_k> for the special tokens the file does not list", tk.decode([39]) == "<SPECIAL_39>" or "<SPECIAL_39>" not in tk.special_ids
    and tk.special[39] == "<SPECIAL_39>")
say("Tok: tekken.json without tokenizer.json", tok.eos_token_id == 2 and tok.eos_ids == frozenset([2]) and tok.encode("[/THINK]", add_special_tokens=False)
    == [named["[/THINK]"]] and tok.decode(tok.encode("hello")) == "<s>hello" and tok.convert_tokens_to_ids("[INST]") == named["[INST]"]
    and tok.convert_tokens_to_ids("hello") == n + 256 + 3)
say("Tok: token_bytes for the constraints (none for a special token)", json_constraint.token_bytes(tok, n + 256 + 8) == b" world"
    and json_constraint.token_bytes(tok, 2) is None)
say("tekken: one build per file", tekken.load(os.path.join(work, "tekken.json")) is tekken.load(os.path.join(work, ".", "tekken.json")))
broken = os.path.join(work, "broken")
os.makedirs(broken)
json.dump({**spec, "special_tokens": [t for t in spec["special_tokens"] if t["token_str"] != "</s>"]}, open(os.path.join(broken, "tekken.json"), "w"))
try:
    tekken.Tekken(os.path.join(broken, "tekken.json"))
    msg = ""
except SystemExit as e:
    msg = str(e)
say("tekken: a file without </s> names what is missing", "</s>" in msg, msg)

print("errors:", bad)
sys.exit(1 if bad else 0)
