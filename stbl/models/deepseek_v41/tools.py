"""DeepSeek-V4.1's completions: reasoning, content and DSML tool calls, by the checkpoint's own parser
(encoding.parse_message_from_completion_text).

A call that is not finished, or that the parser refuses, is not to take the others with it: call_at finds where each one ends by
the parser's own rules (parse_tool_calls: its tags, ">\\n" between them) and gives it to the parser alone."""

import re

import tool_calls


class Tools:
    def __init__(self, chat):
        self.E = chat.E
        E = self.E
        self.stops = [f"\n\n<{E.dsml_token}{E.tool_calls_block_name}"]  # where the tool calls block starts
        self.opens, self.sure = self.stops[0], "\n\n<"
        call, par = (getattr(E, n, "") for n in ("tool_call_tag_name", "tool_parameter_tag_name"))
        if not call:  # (an encoder that does not name its tags: its parser reads the reply as a whole)
            self.call_at = None
        self.call_o, self.call_c, self.block_c = f"<{E.dsml_token}{call}", f"</{E.dsml_token}{call}>", f"</{E.dsml_token}{E.tool_calls_block_name}>"
        self.par_c, par_o = f"</{E.dsml_token}{par}>", re.escape(f"<{E.dsml_token}{par}")
        self.tag, self.par = re.compile(f"{par_o}|{re.escape(self.call_c)}"), re.compile(f'({par_o} name="[^"\\n]*" string="(?:true|false)">)|{re.escape(self.par_c)}')

    def parse(self, text, thinking_mode):
        return self.E.parse_message_from_completion_text(text, (thinking_mode or "chat").partition(":")[0])

    def call_at(self, text, i, tools, over):
        """tool_calls.read's: the block's tag, then the calls, each after a new line, then its closing tag."""
        at = tool_calls.follows(text, i, self.opens, ">\n", self.call_o, ' name="')
        if at is None or at < 0:
            return None if at is None else False
        return tool_calls.block(text, i + len(self.opens) + 2, self._call, self.call_o, self.block_c, "\n")

    def _call(self, text, at):
        """The call that starts with the tag at text[at], as the parser reads it."""
        E, m, odd = self.E, self.tag.search(text, at + len(self.call_o)), False
        while m and m[0] != self.call_c:  # a parameter: its value is all up to its closing tag, unless one is written in it
            first = text.find(self.par_c, m.end())
            end = first + len(self.par_c) if first >= 0 else None
            if first >= 0 and text.find(self.call_o + ' name="', m.end(), first) >= 0:  # a call is written in it
                end = tool_calls.closing(text, m.end(), self.par)
                odd |= end != first + len(self.par_c)
            m = self.tag.search(text, end) if end else None
        if not m or odd:
            return m and (m.end(), None)
        try:
            got = E.parse_message_from_completion_text(f"{self.opens}>\n{text[at:m.end()]}\n{self.block_c}{E.eos_token}", "chat")["tool_calls"]
        except Exception:  # noqa: BLE001  (the parser's own refusal)
            got = []
        return m.end(), got[0] if len(got) == 1 and got[0]["function"]["name"] else None
