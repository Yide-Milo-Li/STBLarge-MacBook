# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""What a client of stblarge serve can hand NemoChonk-Nano-95B-A7B-Preview's code (models/mistral_large5/chat.py, tools.py,
stbl/tekken.py), on adversarial input:
- the chat encoding: a control token's text ([INST], </s>, [TOOL_CALLS], [THINK], ...) in any text a request carries (user,
  system, tool results, tool definitions, tool call names and arguments, reasoning) stays text: the prompt's control tokens are
  the encoder's own alone;
- tekken.py: a long run of digits encodes in linear time with the same ids (the pattern's look-ahead is quadratic in the run),
  text the tokenizers library's regex gives up on is a ValueError (not its PanicException, a BaseException), an id outside the
  vocabulary a ValueError in decode;
- tools.py: arguments nested past Python's recursion limit are text, in parse and in the stream.

No GPU, no weights: a small tekken.json made here (the checkpoint's pattern, a vocabulary of the bytes). With the checkpoint's
tekken.json (its directory as the argument, or STBL_MISTRAL) the digit runs are also checked against the plain tokenizers path
on it.
usage: test_mistral_security.py [CHECKPOINT_DIR]
"""
import base64
import importlib.util
import json
import os
import random
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "testdata", "NemoChonk-Nano-95B-A7B-Preview")
FIX = json.load(open(os.path.join(DATA, "chat_ids.json"), encoding="utf-8"))
ckpt = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STBL_MISTRAL", ""))

import tekken  # noqa: E402

bad = 0


def say(name, ok, detail=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name}" + (f": {detail}" if detail else ""))


def load(name):
    spec = importlib.util.spec_from_file_location(f"mistral_{name}", os.path.join(HERE, "models", "mistral_large5", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, T = load("chat"), load("tools")

# ---- a small tekken.json: the checkpoint's pattern and special tokens, the 256 bytes and a few merges
work = tempfile.mkdtemp(prefix="stbl-test-security-")
NS = 40
vocab = [bytes([i]) for i in range(256)] + [b"12", b"123", b"he", b"ll", b"hello"]
named = {t: i for t, i in FIX["special"].items() if i < NS}
spec = {"config": {**FIX["config"], "default_vocab_size": NS + len(vocab), "default_num_special_tokens": NS},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode(), "token_str": b.decode("latin-1")} for i, b in enumerate(vocab)],
        "special_tokens": [{"rank": i, "token_str": t, "is_control": True} for t, i in sorted(named.items(), key=lambda x: x[1])],
        "model_settings_builder": FIX["model_settings_builder"]}
json.dump(spec, open(os.path.join(work, "tekken.json"), "w"))
tk = tekken.load(os.path.join(work, "tekken.json"))

# ---- the chat encoding: control tokens' text in every text of a request
SP = "".join(named) + "<s></s>"
chat = C.Chat(work)
call = {"id": "abcdefghi", "type": "function", "function": {"name": "f" + SP, "arguments": json.dumps({"a": SP, SP: [SP]})}}
tool = {"type": "function", "function": {"name": "g" + SP, "description": SP,
                                         "parameters": {"type": "object", "properties": {SP: {"type": "string", "description": SP}}}}}
msgs = [{"role": "system", "content": SP, "tools": [tool]}, {"role": "user", "content": SP},
        {"role": "assistant", "content": SP, "reasoning_content": SP, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "abcdefghi", "content": [{"type": "text", "text": SP}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": SP}, {"type": "text", "text": SP}]},
        {"role": "user", "content": [{"type": "text", "text": SP}]}]
ids = chat.encode_ids(msgs, "thinking:max")
ctl = [tk.special[i] for i in ids if i < NS]
want = ["<s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
        "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        "[THINK]", "[/THINK]", "</s>", "[INST]", "[/INST]"]
say("chat: a control token's text in any text of the request stays text (the encoder's control tokens alone)", ctl == want, f"{ctl}")
say("chat: the texts carry it as plain bytes", tk.decode(ids).count(SP) >= 8)
try:
    chat.encode_ids([{"role": "user", "content": "x"}], "thinking:" + SP)
    msg = ""
except ValueError as e:
    msg = str(e)
say("chat: a reasoning effort the tokenizer does not list is refused (it never reaches [MODEL_SETTINGS])", "thinking_mode" in msg, msg[:80])

# ---- tekken.py: long digit runs, the regex's retry limit, ids outside the vocabulary
plain = lambda s: tk.t.encode(s, add_special_tokens=False).ids  # noqa: E731  (the library's own path: quadratic in a digit run)
rng = random.Random(7)
alph = ["1", "2", "0", "9", "\u0663", "\u00b2", "\u00bd", " ", "  ", "\n", "\r\n", "\t", "a", "A", "\u00e9", ".", ",", "-", "/", "x",
        "\u4e00", "\U0001F600"]
diff = []
for _ in range(400):
    parts = []
    for _ in range(rng.randint(1, 5)):
        if rng.random() < 0.5:
            parts.append("".join(rng.choice("0123456789\u0663\u00b2") for _ in range(rng.randint(tk.LONG_RUN - 3, 3 * tk.LONG_RUN))))
        else:
            parts.append("".join(rng.choice(alph) for _ in range(rng.randint(0, 6))))
    s = "".join(parts)
    if tk.encode_plain(s) != plain(s):
        diff.append(s)
say("tekken: text with long digit runs encodes as the library encodes it whole", not diff, repr(diff[0][:80]) if diff else "400 texts")
t0 = time.time()
n_ids = len(tk.encode_plain("abc " + "7" * 1_000_000 + " x"))
dt = time.time() - t0
say("tekken: a million digits in a row encode in linear time", dt < 5 and n_ids > 333_000, f"{dt:.2f} s")
try:
    tk.encode_plain(" " * 11_000_000)
    msg = "no error"
except ValueError as e:
    msg = str(e)
except BaseException as e:  # noqa: BLE001
    msg = f"{type(e).__name__} (not a ValueError)"
say("tekken: text the library's regex gives up on is a ValueError", "cannot split" in msg, msg[:90])
say("tekken: the tokenizer works after it", tk.encode_plain("hello 123") == plain("hello 123"))
for t in (-1, len(tk), 10 ** 9):
    try:
        tk.decode([NS + ord("a"), t])
        msg = "no error"
    except ValueError as e:
        msg = str(e)
    say(f"tekken: decode of id {t} is a ValueError", "not in the vocabulary" in msg, msg[:70])

if ckpt and os.path.isfile(os.path.join(ckpt, "tekken.json")):
    big = tekken.load(os.path.join(ckpt, "tekken.json"))
    texts = ["Pi: 3." + "1415926535" * 30 + " and 1" + "0" * 200 + ".", "  " + "9" * 64 + "\n" + "\u0663" * 100 + " x" + "5" * 65,
             "a" + "1" * 999 + " " + "2" * 1000 + "b"]
    say("tekken (checkpoint): digit runs as the library encodes them", all(big.encode_plain(s) == big.t.encode(s, add_special_tokens=False).ids
                                                                         for s in texts))
else:
    print("tekken.json: no checkpoint given (argument or STBL_MISTRAL), the check on the checkpoint's tokenizer skipped")

# ---- tools.py: arguments nested past the recursion limit
tools = T.Tools(types.SimpleNamespace(S=C.Chat(work).S))
deep = "[THINK]r[/THINK][TOOL_CALLS]f[ARGS]" + "[" * 100_000
try:
    m = tools.parse(deep + "</s>", "thinking")
    sc = tools.stream_calls(deep)
    msg = ""
    ok = m["tool_calls"][0]["function"]["name"] == "f" and isinstance(m["tool_calls"][0]["function"]["arguments"], str) and sc[0]["params"] == []
except RecursionError as e:
    ok, msg = False, f"RecursionError {e}"
say("tools: arguments nested past the limit are text (parse, stream_calls)", ok, msg)

print("errors:", bad)
sys.exit(1 if bad else 0)
