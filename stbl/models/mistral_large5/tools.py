# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
# Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
# Apache License 2.0: its Mistral reasoning and tool-call parsers' reading of a completion, rewritten;
# this file is distributed under AGPL-3.0 with the rest of the repository.
"""NemoChonk-Nano-95B-A7B-Preview's completions: [THINK] reasoning [/THINK], the answer, then its tool calls as
[TOOL_CALLS]name[ARGS]{arguments JSON} each, the turn ending with </s> (the form chat.py encodes an assistant turn in). Read as
the official vLLM fork's Mistral parser reads them (--reasoning-parser mistral, --tool-call-parser mistral): the reasoning is
what is between [THINK] and [/THINK] (a [TOOL_CALLS] also ends it), the content what is after it up to the first [TOOL_CALLS]
(white space alone before the calls is no content); a call's name is what is up to its [ARGS] (or up to a "{" without one), its
arguments the first JSON value after it (a value that does not parse is kept as its text).

The completion starts with the model's own [THINK]; serve.py's thinking modes may also hand a text whose [THINK] is not there (a
turn cut short, a prompt that ends inside the reasoning): its reasoning then is what is before [/THINK].
"""

import json


def _strip_end(C, text):
    for end in C.END_TOKENS:
        if text.endswith(end):
            return text[:-len(end)]
    return text


def split(C, text):
    """(reasoning, content, calls text) of a completion: calls text from its first [TOOL_CALLS] on ("" when none)."""
    reasoning = ""
    if text.startswith(C.THINK_BEGIN):
        body = text[len(C.THINK_BEGIN):]
        r, sep, rest = body.partition(C.THINK_END)
        if not sep:  # not closed: the reasoning up to a tool call, else all of it
            r, sep, rest = body.partition(C.TOOL_CALLS)
            rest = sep + rest
        reasoning, text = r, rest
    elif C.THINK_END in text:
        reasoning, _, text = text.partition(C.THINK_END)
    content, sep, calls = text.partition(C.TOOL_CALLS)
    return reasoning, content, sep + calls


def _args(raw):
    """(value, complete): the first JSON value of raw (the vLLM parser's _extract_args_json); raw stripped when it is none."""
    s = raw.strip()
    if not s:
        return {}, False
    try:
        v, _ = json.JSONDecoder().raw_decode(s)
        return v, True
    except (ValueError, RecursionError):  # RecursionError: nested past Python's limit (the model may write "[[[[..."), as text
        return s, False


def calls_of(C, block):
    """[(name, raw arguments, closed)] of the calls text ([TOOL_CALLS]... [TOOL_CALLS]...); closed: the next call or the end of
    the text follows it (a growing text's last call is closed once its arguments are one whole JSON value)."""
    out = []
    parts = block.split(C.TOOL_CALLS)[1:]
    for i, p in enumerate(parts):
        if C.ARGS in p:
            name, _, raw = p.partition(C.ARGS)
            named = True
        elif "{" in p:
            k = p.index("{")
            name, raw, named = p[:k], p[k:], True
        else:
            name, raw, named = p, "", False
        out.append((name.strip(), raw, named, i < len(parts) - 1))
    return out


class Tools:
    def __init__(self, chat):
        self.C = chat.S  # chat.py's special strings
        self.stops = [self.C.TOOL_CALLS]  # where streamed text turns into tool calls
        self.trims = True  # a reply's texts are given without the white space around them

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with </s>
        when the model ended it)."""
        C = self.C
        reasoning, content, block = split(C, _strip_end(C, text))
        calls = []
        for name, raw, _, _ in calls_of(C, block):
            v, _ = _args(raw)
            calls.append({"type": "function", "function": {"name": name, "arguments": v}})
        return {"role": "assistant", "content": content.strip(), "reasoning_content": reasoning.strip(), "tool_calls": calls}

    def stream_parts(self, text, thinking_mode):
        """{"reasoning_content", "content"} of a growing completion that starts with [THINK] (the tool calls are stream_calls'):
        each only grows as text grows, parse's are these stripped. None for one that does not start with it (serve.py splits it
        at [/THINK] by the thinking mode, as for the other models); nothing yet while the text is empty."""
        C = self.C
        text = _strip_end(C, text)
        if not text:
            return {"reasoning_content": "", "content": ""}
        if not text.startswith(C.THINK_BEGIN):
            return None
        reasoning, content, _ = split(C, text)
        return {"reasoning_content": reasoning.lstrip(), "content": content.lstrip()}

    def stream_calls(self, text, tools=None):
        """[{"name", "params": [(key, value)], "closed"}] of a growing completion: a call once its [ARGS] is there, its arguments
        once they are one whole JSON object (a call after it, or </s>, closes it too)."""
        C = self.C
        ended = any(text.endswith(e) for e in C.END_TOKENS)
        _, _, block = split(C, _strip_end(C, text))
        out = []
        for name, raw, named, followed in calls_of(C, block):
            if not named:
                break
            v, whole = _args(raw)
            closed = whole or followed or ended
            params = list(v.items()) if whole and isinstance(v, dict) else []
            out.append({"name": name, "params": params, "closed": closed})
        return out
