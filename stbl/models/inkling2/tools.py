"""Inkling 2 Small's completions in the form its chat template writes an assistant turn: messages
<|message_model|>[NAME]<|content_KIND|>BODY<|end_message|>, the turn ending with <|content_model_end_sampling|>. KIND thinking is
the reasoning, text the content, invoke_tool_json a tool call: NAME the tool, BODY {"name": NAME, "args": {...}} (JSON, so the
arguments come typed as the model wrote them).
"""

import json
import re

import tool_calls


def messages(C, text):
    """[(header, kind, body, closed)] of the messages in text (kind: the content marker, "" when none yet); text before the first
    <|message_model|> is a message of kind text."""
    out = []
    pieces = text.split(C.MESSAGE_MODEL)
    if pieces[0]:
        out.append(("", C.CONTENT_TEXT, pieces[0].partition(C.END_MESSAGE)[0], C.END_MESSAGE in pieces[0]))
    for p in pieces[1:]:
        kind = min((k for k in (C.CONTENT_TEXT, C.CONTENT_THINKING, C.CONTENT_INVOKE_TOOL_JSON) if k in p), key=p.index, default="")
        head, _, rest = p.partition(kind) if kind else (p, "", "")
        body, end, _ = rest.partition(C.END_MESSAGE)
        out.append((head, kind, body, bool(end)))
    return out


class Tools:
    def __init__(self, chat):
        self.C = chat.S  # chat.py's special strings
        self.stops = [self.C.CONTENT_INVOKE_TOOL_JSON]  # where text turns into tool calls
        self.opens, self.marks = self.C.MESSAGE_MODEL, (self.C.END_MESSAGE,)  # a call is a message of its own
        self.trims = True  # a reply's texts are given without the white space around them
        # what the model writes before an answer or a tool call's arguments, after its thinking or without any
        self.answer_open = re.compile(f"{re.escape(self.C.CONTENT_TEXT)}|{re.escape(self.C.MESSAGE_MODEL)}[^<]*{re.escape(self.C.CONTENT_INVOKE_TOOL_JSON)}")

    def _strip(self, text):
        for end in self.C.END_TOKENS:
            if text.endswith(end):
                return text[:-len(end)]
        return text

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with the end
        token when the model ended it)."""
        text = self._strip(text)
        content, calls = tool_calls.message(self, text)
        return {"role": "assistant", "content": content.strip(), "reasoning_content": self.stream_parts(text, thinking_mode)["reasoning_content"].strip(),
                "tool_calls": calls}

    def stream_parts(self, text, thinking_mode):
        """{"reasoning_content", "content"} of a growing completion as a client sees them: the bodies of its thinking and text
        messages, without the markers. Each only grows as text grows; parse's are these, stripped."""
        C, parts = self.C, {"reasoning_content": "", "content": ""}
        for _, kind, body, _ in messages(C, self._strip(text)):
            if kind == C.CONTENT_THINKING:
                parts["reasoning_content"] += body
            elif kind == C.CONTENT_TEXT:
                parts["content"] += body
        return {k: v.lstrip() for k, v in parts.items()}

    def plain(self, text):
        """What a client sees of a stretch of messages that are no calls: the text messages' bodies; one that opens as a call and is none, as it
        stands."""
        C = self.C
        return "".join(body if kind == C.CONTENT_TEXT else C.MESSAGE_MODEL + head + kind + body + C.END_MESSAGE * closed if kind == C.CONTENT_INVOKE_TOOL_JSON else ""
                       for head, kind, body, closed in messages(C, text))

    def call_at(self, text, i, tools, over):
        """tool_calls.read's: <|message_model|>NAME<|content_invoke_tool_json|>{"name": NAME, "args": {...}}<|end_message|>."""
        C = self.C
        at = i + len(C.MESSAGE_MODEL)
        if len(text) < at:
            return None
        head = re.compile(r"[^<]*").match(text, at)[0]
        at = tool_calls.follows(text, at + len(head), C.CONTENT_INVOKE_TOOL_JSON, None, "{")
        if at is None or at < 0:
            return None if at is None else False
        end, new = text.find(C.END_MESSAGE, at), text.find(C.MESSAGE_MODEL, at)
        if 0 <= new and not 0 <= end < new:  # the next message, without the end of this one
            return [(i, new, None)], new, False
        if end < 0:
            return [], i, True
        try:
            j = json.loads(text[at - 1:end])
            whole = tool_calls.call(j.get("name") or head, j.get("args", {})) if isinstance(j.get("args", {}), dict) and (j.get("name") or head) else None
        except ValueError:
            whole = None
        end += len(C.END_MESSAGE)
        return [(i, end, whole)], end, False
