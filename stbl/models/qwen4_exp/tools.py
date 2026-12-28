"""Qwen3.8-Flash-Next's completions: reasoning, content and tool calls in the form its chat template asks for (the Qwen3-Coder
XML form, as vLLM's qwen3_coder parser reads it): <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n...
</function>\\n</tool_call>, one or more after the content; the turn ends with <|im_end|> (or <|endoftext|>).

A parameter value (one newline trimmed at each end) is typed by the type the tool's JSON schema declares for it, as vLLM's
qwen3_coder parser does (convert): "null" is null; string types stay strings; integer types int(), number types float() (an
integral one as an int), boolean types true / false, object / array types JSON, anything else a Python literal; a value that
does not convert, a parameter the schema does not name, and a call of a tool not in the list stay strings. Without the tools
(tools None) a value is taken as JSON when it parses and as the raw string otherwise.

A call is whole with its </function> (or </tool_call>): </tool_call> only closes what is around it.
"""

import ast
import json
import re

import tool_calls


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def convert(v, name, props):
    """vLLM qwen3_coder's _convert_param_value: the value v of parameter `name` by its schema in props (the tool's
    parameters.properties)."""
    if v.lower() == "null":
        return None
    if name not in props:
        return v
    spec = props[name]
    t = str(spec["type"]).strip().lower() if isinstance(spec, dict) and "type" in spec else "string"
    if t in ("string", "str", "text", "varchar", "char", "enum"):
        return v
    if t.startswith(("int", "uint", "long", "short", "unsigned")):
        try:
            return int(v)
        except ValueError:
            return v
    if t.startswith(("num", "float")):
        try:
            f = float(v)
            return f if f - int(f) != 0 else int(f)
        except (ValueError, OverflowError):
            return v
    if t in ("boolean", "bool", "binary"):
        return v.lower() == "true"
    if t in ("object", "array", "arr") or t.startswith(("dict", "list")):
        try:
            return json.loads(v)
        except ValueError:
            pass
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return v


def _props(tools, name):
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name:
            p = (f.get("parameters") or {}).get("properties")
            return p if isinstance(p, dict) else {}
    return {}


MARK = re.compile(r"<parameter=|</function>|</?tool_call>")
VALUE_END = re.compile(r"</parameter>|<parameter=|</function>\s*</tool_call>")  # (the last two: the model left </parameter> out)


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.stops, self.opens = [C.TOOLCALL_BEGIN], C.TOOLCALL_BEGIN  # where text turns into tool calls
        # the white space the chat template writes around an answer's parts (<think>\n R \n</think>\n\n C \n\n<tool_call>): before
        # the end of the thinking, after it, before the first tool call; taken off the parts, the rest of their white space kept
        self.edges = ("\n", "\n\n", "\n\n")

    def _split(self, text, thinks):
        """(reasoning, text after it) of a completion, without its end token; thinks False: a </think> in it is text."""
        C = self.C
        for end in C.END_TOKENS:
            if text.endswith(end):
                text = text[:-len(end)]
                break
        reasoning = ""
        if thinks and C.THINK_END in text:
            reasoning, _, text = text.partition(C.THINK_END)
            if reasoning.startswith(C.THINK_BEGIN):  # the template writes <think>\n
                reasoning = reasoning[len(C.THINK_BEGIN):].removeprefix("\n")
        return reasoning, text

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with one of
        the end tokens when the model ended it); tools: the request's, to type the arguments."""
        thinks = (thinking_mode or "chat").partition(":")[0] == "thinking"
        closed = thinks and self.C.THINK_END in text
        reasoning, text = self._split(text, thinks)
        if closed:
            reasoning, text = reasoning.removesuffix(self.edges[0]), text.removeprefix(self.edges[1])
        content, calls = tool_calls.message(self, text, tools)
        return {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}

    def call_at(self, text, i, tools, over):
        """tool_calls.read's: <tool_call>, <function=NAME>, the parameters, </function>, </tool_call>."""
        at = tool_calls.function_name(text, i)
        if not at:
            return at
        name, at = at
        props, params = _props(tools, name), {}
        while m := MARK.search(text, at):
            if m[0] == "<tool_call>":  # another one before this one has a parameter: the first was only mentioned
                return False
            if m[0] != "<parameter=":
                end = m.end() if m[0] == "</tool_call>" else tool_calls.follows(text, m.end(), None, "</tool_call>")
                whole = tool_calls.call(name, params)
                return [(i, m.end(), whole)], m.end() if end in (None, -1) else end, end is None
            gt = text.find(">", m.end())
            v = VALUE_END.search(text, gt + 1) if gt >= 0 else None
            if not v:
                break
            if v[0] != "</parameter>" and (odd := tool_calls.example(text, i, gt + 1, v.start())):
                return odd
            key, val = text[m.end():gt].strip(), text[gt + 1:v.start()]
            val = val[1:] if val.startswith("\n") else val
            val = val[:-1] if val.endswith("\n") else val
            params[key] = _value(val) if tools is None else convert(val, key, props)
            at = v.end() if v[0] == "</parameter>" else v.start()
        return [], i, True
