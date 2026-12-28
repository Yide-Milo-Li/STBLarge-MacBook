"""Inkling 2 Small's completions in the form its chat template writes an assistant turn: messages
<|message_model|>[NAME]<|content_KIND|>BODY<|end_message|>, the turn ending with <|content_model_end_sampling|>. KIND thinking is
the reasoning, text the content, invoke_tool_json a tool call: NAME the tool, BODY {"name": NAME, "args": {...}} (JSON, so the
arguments come typed as the model wrote them).
"""

import json
import re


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
        self.stops = [self.C.CONTENT_INVOKE_TOOL_JSON]  # where streamed text turns into tool calls
        # what the model writes before an answer or a tool call's arguments, after its thinking or without any
        self.answer_open = re.compile(f"{re.escape(self.C.CONTENT_TEXT)}|{re.escape(self.C.MESSAGE_MODEL)}[^<]*{re.escape(self.C.CONTENT_INVOKE_TOOL_JSON)}")

    def _strip(self, text):
        for end in self.C.END_TOKENS:
            if text.endswith(end):
                return text[:-len(end)]
        return text

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with the end
        token when the model ended it). A tool call whose body is not the template's JSON raises (the caller keeps the raw text)."""
        C, content, reasoning, calls = self.C, [], [], []
        for head, kind, body, _ in messages(C, self._strip(text)):
            if kind == C.CONTENT_THINKING:
                reasoning.append(body)
            elif kind == C.CONTENT_INVOKE_TOOL_JSON:
                j = json.loads(body)
                if not isinstance(j, dict) or not isinstance(j.get("args", {}), dict):
                    raise ValueError(f"tool call body {body[:80]!r}: not {{\"name\", \"args\"}}")
                calls.append({"type": "function", "function": {"name": j.get("name", head), "arguments": j.get("args", {})}})
            else:
                content.append(body)
        return {"role": "assistant", "content": "".join(content).strip(), "reasoning_content": "".join(reasoning).strip(),
                "tool_calls": calls}

    def stream_parts(self, text, thinking_mode):
        """{"reasoning_content", "content"} of a growing completion as a client sees them: the bodies of its thinking and text
        messages, without the markers (tool call messages are stream_calls'). Each only grows as text grows; parse's are these,
        stripped."""
        C, parts = self.C, {"reasoning_content": "", "content": ""}
        for _, kind, body, _ in messages(C, self._strip(text)):
            if kind == C.CONTENT_THINKING:
                parts["reasoning_content"] += body
            elif kind == C.CONTENT_TEXT:
                parts["content"] += body
        return {k: v.lstrip() for k, v in parts.items()}

    def stream_calls(self, text, tools=None):
        """The calls of a growing completion so far: a call's name once its <|content_invoke_tool_json|> is there, its arguments
        once its <|end_message|> is (they are one JSON object)."""
        C, out = self.C, []
        for head, kind, body, closed in messages(C, self._strip(text)):
            if kind != C.CONTENT_INVOKE_TOOL_JSON:
                continue
            args = {}
            if closed:
                try:
                    args = json.loads(body).get("args") or {}
                except (ValueError, AttributeError):
                    args = {}
            out.append({"name": head, "params": list(args.items()) if isinstance(args, dict) else [], "closed": closed})
        return out
