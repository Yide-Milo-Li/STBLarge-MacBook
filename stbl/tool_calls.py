"""Which of a model's text is a tool call: read() says it, the same for a reply and for its stream.

What follows the thinking is text and tool calls. A call is given only when it is whole: every argument written, and the
marker that ends the call (not the one that ends a block of calls). The rest is by how the text ended:
  "ended"  the model ended it: what is no whole call is text, as it stands
  "cut"    by max_tokens, a stop string or a stop token: a call it leaves unfinished is dropped, no text either
  "grows"  a stream's text so far: what may still become a call, or a marker, waits
A string that opens a call is only text where the model does not go on as it does to call a tool ("the <tool_call> tag").
A call with another one written in an argument (an example in a file) cannot be read when that one's markers end the argument early.

What the calls look like is in the model's tools.py: `opens`, the string a call starts with, and call_at(text, i, tools, over),
what is at the one at text[i]:
  False                 no call: `opens` is text there
  None                  the text ends before that is known
  (items, end, half)    items [(start, end, call)] one after the other, call None for one that is closed but cannot be read; end:
                        up to where text is theirs; half: the text ends within a call, or before it is known whether another follows
call: {"type": "function", "function": {"name", "arguments"}}, the arguments an object or its JSON. over: the text does not grow.
Optional: `sure`, the least of `opens` that nothing else begins with (where it takes several tokens); plain(text), the text a client
sees of a stretch without calls (a model that writes markers around its text), and `marks`, those markers."""

import json
import re


def held(text, marks):
    """text less an unfinished character at its end and the most of its end that one of marks may begin with."""
    text = text.rstrip("\ufffd")
    return text[:len(text) - max((overlap(text, m) for m in marks), default=0)]


def overlap(text, mark):
    """How many characters at the end of text are the start of mark (not all of it)."""
    return next((n for n in range(min(len(mark) - 1, len(text)), 0, -1) if text.endswith(mark[:n])), 0)


def follows(text, at, *steps):
    """Where text goes on after steps, one after the other from `at` on (None: any white space); -1: it has something else there;
    None: it ends before that is known."""
    for s in steps:
        if s is None:
            at = re.compile(r"\s*").match(text, at).end()
        elif text.startswith(s, at):
            at += len(s)
        else:
            return None if s.startswith(text[at:]) else -1
    return at


def call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def arguments_text(c):
    """A call's arguments as the APIs give them: JSON."""
    a = c["function"]["arguments"]
    return a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)


def function_name(text, i):
    """(NAME, the place after it) of Qwen's <tool_call> <function=NAME> at text[i]; False, None: as call_at."""
    at = follows(text, i, "<tool_call>", None, "<function=")
    if at is None or at < 0:
        return None if at is None else False
    m = re.compile(r"[^<>\n]*").match(text, at)
    if m.end() == len(text):
        return None
    return (m[0].strip(), m.end() + 1) if text[m.end()] == ">" and m[0].strip() else False


CALL = re.compile(r"(<tool_call>\s*<function=[^<>\n]+>)|</tool_call>")  # Qwen's: the opening of a call, or its end


def closing(text, at, mark, deep=1):
    """The end of what is open at text[at] (deep: how many are), what is written in it closed first; None: not in the text. mark: an
    opening, its group 1, or a closing."""
    for m in mark.finditer(text, at):
        deep += 1 if m[1] else -1
        if not deep:
            return m.end()


def unread(text, i, at, deep=1):
    """call_at's answer for Qwen's call at text[i] that cannot be read, `deep` calls open at text[at]."""
    end = closing(text, at, CALL, deep)
    return ([(i, end, None)], end, False) if end else ([], i, True)


def example(text, i, a, b):
    """unread when the argument text[a:b] of Qwen's call at text[i] has the opening of another call, else None."""
    m = next((m for m in CALL.finditer(text, a, b) if m[1]), None)
    return m and unread(text, i, m.end(), 2)


def message(fmt, text, tools=None):
    """(content, calls) of a reply the model ended."""
    parts = read(fmt, text, "ended", tools)
    return "".join(v for k, v in parts if k == "content"), [v for k, v in parts if k == "tool_calls"]


def block(text, at, one, opening, close, gap=None):
    """call_at's answer for the calls from `at` on in a block that `close` ends, `gap` between them (None: white space), each
    starting with `opening`. one(text, at): (its end, the call; None: it cannot be read), None: not finished, False: no call."""
    items = []
    while True:
        got = one(text, at)
        if not got:
            end = items[-1][1] if items else at
            return (items, end, True) if got is None else (items, end, False) if items else False
        items.append((at, *got))
        end = got[0]
        over, more = follows(text, end, gap, close), follows(text, end, gap, opening)
        if over is not None and over >= 0:
            return items, over, False
        if more is None or more < 0:
            return items, end, over is None or more is None
        at = more - len(opening)


def read(fmt, text, how, tools=None, on=True, seen=None):
    """[("content", text) or ("tool_calls", call)] of what follows a model's thinking, in its order (fmt: its tools.py's Tools).
    how: see above. on False (tool_choice "none"): no calls, all of it text. seen: a cut text with what the model wrote after the
    cut (the rest of a stop string): a marker the cut runs through is known by it."""
    plain, seen = getattr(fmt, "plain", None), text if seen is None else seen
    if not on and plain is None:
        return [("content", text)] if text else []
    for m in getattr(fmt, "marks", ()) if len(seen) > len(text) else ():  # the cut runs through a marker
        if 0 <= (i := seen.find(m, max(0, len(text) - len(m) + 1))) < len(text):
            text = text[:i]
    op, edge, parts = fmt.opens, getattr(fmt, "edges", ("", "", ""))[2], []
    at = look = 0  # read up to `at`; the next opening is looked for from `look` on

    def add(s, raw=False):
        s = plain(s) if plain and not raw else s
        if plain and not any(k == "content" for k, _ in parts):
            s = s.lstrip()
        if s and (s.strip() or not parts or parts[-1][0] == "content"):  # (not the white space after a call)
            parts.append(("content", s))
    while 0 <= (i := seen.find(op, look)) < len(text):
        got = fmt.call_at(text, i, tools, how != "grows")
        if got is None and len(seen) > len(text) and fmt.call_at(seen, i, tools, True) is False:
            got = False
        items, end, half = got or ([], i, got is None)
        calls = [x for x in items if x[2]]
        if got is False or not calls and not half or not calls and how == "ended":  # text, all of it
            look = len(text) if half else end if items else i + len(op)  # (nothing in a call that was not finished is one)
            continue
        if not on:
            add(text[at:i])
            end = len(text) if half else end
            if got is not None:
                add(text[i:end], raw=True)
            at = look = end
            continue
        if calls or not items:
            add(text[at:i].removesuffix(edge))
        elif how == "cut":  # closed calls that cannot be read, then one that is cut
            add(text[at:end])
        else:
            add(text[at:i].removesuffix(edge))  # what a call after them leaves of the block is not known yet
            return parts
        for a, b, c in items if calls else ():
            if c:
                parts.append(("tool_calls", c))
            else:
                add(text[a:b], raw=True)
        at, look = end, len(text) if half else end
        if half and how != "ended":
            return parts
    if how == "grows":
        add(held(text[at:], [edge + op, op, *getattr(fmt, "marks", ())]))
    else:
        n = overlap(seen, op) if how == "cut" and on else 0  # an opening that takes several tokens, cut
        part = n >= len(getattr(fmt, "sure", op)) and len(seen) - n < len(text)
        add(text[at:max(at, len(seen) - n)] if part else text[at:])
    return parts


def read_whole(fmt, text, how, tools=None, on=True, end=""):
    """read for a tools.py without call_at: its parse, stream_calls and (where it has them) stream_parts say what a call is. The text
    before the first call, and the calls; `end`: the end of the thinking."""
    op, own = fmt.stops[0], fmt.stream_parts(text, "thinking") if hasattr(fmt, "stream_parts") else None
    if not on:
        body = text.partition(end)[2] if own is not None and end in text else "" if own is not None else text
        return [("content", body)] if body else []
    body = own["content"] if own is not None else text.partition(op)[0]
    if how == "grows" and op not in text:
        body = held(body, [op])
    calls = []
    for c in (fmt.stream_calls(text, tools) or [] if hasattr(fmt, "stream_calls") else []):
        if not c["closed"]:
            break
        calls.append(call(c["name"], dict(c["params"])))
    if how == "ended":
        try:
            calls = [call(c["function"]["name"], c["function"]["arguments"]) for c in fmt.parse(text, "chat", tools=tools)["tool_calls"]]
        except Exception:  # noqa: BLE001  (not the model's format: the raw text)
            body, calls = text, []
    return ([("content", body)] if body else []) + [("tool_calls", c) for c in calls]
