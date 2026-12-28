"""Qwen4-35B-A3B's completions: reasoning, content and tool calls, read with the official encoder's own tool-call markup rules
(encoding_qwen4.py: _TOOLCALL_RE, _parse_parameters; a parameter value is JSON when it parses, else the raw string). The text is
the completion after the prompt (the prompt ends in an open <think>, or <think></think> with thinking off); the turn ends with
<|im_end|> (or <|endoftext|>). The ids form of the same reading is the encoder's parse_assistant_response_ids.
"""

import re

import tool_calls

VALUE_END = re.compile(r"\n</parameter>|<parameter=|</function>\s*</tool_call>")  # (the last two: within a value)


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.official = chat.official
        self.stops, self.opens = [C.TOOLCALL_BEGIN], C.TOOLCALL_BEGIN  # where text turns into tool calls
        self.trims = True  # a reply's texts are given without the white space around them

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion; with thinking off a </think> in it is text."""
        C = self.C
        for end in C.END_TOKENS:
            if text.endswith(end):
                text = text[:-len(end)]
                break
        reasoning = ""
        if (thinking_mode or "chat").partition(":")[0] == "thinking" and C.THINK_END in text:
            reasoning, _, text = text.partition(C.THINK_END)
            reasoning = reasoning.removeprefix(C.THINK_BEGIN)
        content, calls = tool_calls.message(self, text)
        return {"role": "assistant", "content": content.strip(), "reasoning_content": reasoning.strip(), "tool_calls": calls}

    def call_at(self, text, i, tools, over):
        """tool_calls.read's, by _TOOLCALL_RE; a call whose text ends after its </function> is whole too."""
        at = tool_calls.function_name(text, i)
        if not at:
            return at
        first = min((k for s in ("<parameter=", "</function>") if (k := text.find(s, at[1])) >= 0), default=len(text))
        if 0 <= text.find(self.opens, at[1]) < first:  # another one before this one has a parameter: the first was only mentioned
            return False
        O, end = self.official, "</function>"
        m, j = O._TOOLCALL_RE.match(text, i), text.rfind(end)
        if not m and over and j >= 0 and tool_calls.follows(text, j + len(end), None, self.C.TOOLCALL_END) is None:
            m = O._TOOLCALL_RE.match(text[:j + len(end)] + "\n" + self.C.TOOLCALL_END, i)
        if not m:
            return [], i, True
        p, end = at[1], min(m.end(), len(text))
        while (p := text.find("<parameter=", p, end)) >= 0:  # each argument: closed, and not by a call written in it
            v = VALUE_END.search(text, p + 1, end)
            if not v:
                return [], i, True
            if v[0] != "\n</parameter>" and (odd := tool_calls.example(text, i, p, v.start()) or v[0].startswith("</function>") and tool_calls.unread(text, i, v.end())):
                return odd
            p = v.start()
        return [(i, end, tool_calls.call(m["name"], O._parse_parameters(m["body"])))], end, False
