"""DeepSeek-V4.1's chat encoding: the checkpoint's own encoding/encoding.py (encode_messages; the chat or thinking mode).

thinking_mode: "chat"; "thinking" (the encoder's default reasoning effort, high); "thinking:<effort>" that reasoning_effort, as
encode_messages takes it: low, high, max, or an integer from 1 to 100 (written in digits)."""

import os
import sys
import types

import model_registry

STRICT = model_registry._module("deepseek_v41", "strict")


def _normalize_blocks(blocks, results):
    """The blocks as encoding.py reads them; a ValueError for any other type, which it would write as "[Unsupported <type>]" (or
    leave out). results: a tool_result is read here (in a user message, not inside another result)."""
    out = None
    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            if out is not None:
                out.append(b)
            continue
        t = b.get("type")
        nb = b
        if t == "image" and isinstance(b.get("image"), str) and not any(k in b for k in ("source", "url", "data")):
            nb = {**b, "url": b["image"]}
        elif t is None and isinstance(b.get("image"), str) and not any(k in b for k in ("source", "url", "data")):
            nb = {**b, "type": "image", "url": b["image"]}
        elif t is None and "image_url" in b:
            nb = {**b, "type": "image_url"}
        elif t is None and isinstance(b.get("text"), str):
            nb = {**b, "type": "text"}
        elif t == "tool_result" and results:
            if isinstance(b.get("content"), (list, tuple)):
                inner = _normalize_blocks(b["content"], False)
                if inner is not b["content"]:
                    nb = {**b, "content": inner}
        elif t not in ("text", "image", "image_url"):
            raise ValueError(f"{t or 'untyped'} parts: the server takes text and images on this model")
        if nb is not b:
            if out is None:
                out = list(blocks[:i])
            out.append(nb)
        elif out is not None:
            out.append(b)
    return blocks if out is None else out


def _normalize_media(msgs):
    """Refuse the parts that are not text, images or tool results and adapt {"type": "image", "image": ...} for encoding.py without mutating callers' dicts."""
    out = None
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            if out is not None:
                out.append(m)
            continue
        nm = m
        for key in ("content", "content_blocks"):
            v = m.get(key)
            if isinstance(v, (list, tuple)):
                nv = _normalize_blocks(v, m.get("role") == "user")
                if nv is not v:
                    if nm is m:
                        nm = dict(m)
                    nm[key] = nv
        if nm is not m:
            if out is None:
                out = list(msgs[:i])
            out.append(nm)
        elif out is not None:
            out.append(m)
    return msgs if out is None else out


def held_tools(tools):
    """The tools with a strict one's parameters rewritten (strict.py), as the prompt has them; the others as they are."""
    f = lambda t: t["function"] if isinstance(t, dict) and isinstance(t.get("function"), dict) else {}  # noqa: E731
    return [{**t, "function": {**f(t), "parameters": STRICT.parameters(f(t).get("name"), f(t).get("parameters"))}} if f(t).get("strict") is True else t
            for t in tools]


def _tool(tool):
    """A request's tool as deepseek-recipe, the conversion library DeepSeek publishes, writes one in the prompt: its name, description
    and parameters, in this order; "" for no description, {} for no parameters; no other field. "strict" is not written either; with
    "strict": true the parameters are rewritten (strict.py; a ValueError for those it refuses). A "namespace" stays: encoding.py
    reads it into the name and the description, and does not write it."""
    f = tool.get("function") if isinstance(tool, dict) else None
    if not isinstance(f, dict):
        return tool
    desc, params = f.get("description"), f.get("parameters")
    if f.get("strict") is True:
        params = STRICT.parameters(f["name"], params)
    return {**tool, "function": {"name": f["name"], "description": "" if desc is None else desc, "parameters": {} if params is None else params,
                                 **({"namespace": f["namespace"]} if "namespace" in f else {})}}


def mode_of(thinking_mode):
    """(encode_messages' thinking_mode, its reasoning_effort or None) of the engine's thinking_mode."""
    mode, sep, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking") or sep and (mode == "chat" or not eff):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|max|1-100]")
    return mode, None if not eff else int(eff) if eff.isascii() and eff.isdigit() else eff


class Chat:
    # a prompt whose middle is to be written: the start token and a marker, the text before, a marker, the text after, a marker.
    # DeepSeek's API gives fill-in-the-middle on this model; the order is that of its published DeepSeek-Coder-V2 prompts
    infill = ("<｜begin▁of▁sentence｜>", "<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>")

    def __init__(self, ckpt):
        sys.path.insert(0, os.path.join(ckpt, "encoding"))
        import encoding
        self.E = encoding
        self.eos_token, self.thinking_end_token = encoding.eos_token, encoding.thinking_end_token
        self.ckpt, self._fast = ckpt, None
        # An encoder that tokenizes its own prompts (encoding.tokenize_prompt, the official way from DeepSeek-V4.1-Flash-1214 on):
        # control tokens only where the template writes them; the same text in the caller's messages (user, system, tool results,
        # tool definitions, response_format) is plain text. The prompt's ids then come from it (model_registry.Format.native_ids),
        # not from the rendered text tokenized whole; an encoder without it keeps the text's tokens, as its own checkpoint does.
        if hasattr(encoding, "tokenize_prompt") and os.path.isfile(os.path.join(ckpt, "tokenizer.json")):
            self.encode_ids, self.history_ids, self.prefix_ids = self._encode_ids, self._history_ids, self._prefix_ids

    def prompt_ids(self, prompt):
        """The ids of an intact prompt of the encoder (encode_messages' result) by its own tokenize_prompt, on the checkpoint's
        tokenizer.json (what it reads of a fast tokenizer: its backend_tokenizer, the tokenizers library's)."""
        if self._fast is None:
            from tokenizers import Tokenizer
            self._fast = types.SimpleNamespace(backend_tokenizer=Tokenizer.from_file(os.path.join(self.ckpt, "tokenizer.json")))
        return self.E.tokenize_prompt(prompt, self._fast)

    def _encode_ids(self, msgs, thinking_mode="chat", new_turn=False):
        return self.prompt_ids(self.encode(msgs, thinking_mode, new_turn))

    def _history_ids(self, msgs, thinking_mode="chat"):
        """history()'s ids: the prompt's ids without the template markers history() cuts off its text, each one id (the text
        before them is tokenized up to there on its own, so the ids are those of every later prompt's start). None where
        history() has none."""
        E = self.E
        user, asst = getattr(E, "USER_SP_TOKEN", None), getattr(E, "ASSISTANT_SP_TOKEN", None)
        if not (msgs and user and asst):
            return None
        if msgs[-1].get("role") == "assistant":
            p, head = self.encode(list(msgs) + [{"role": "user", "content": ""}], thinking_mode), (user, asst)
        else:
            p, head = self.encode(msgs, thinking_mode), (asst,)
        for end in (E.thinking_start_token, E.thinking_end_token):
            tail = head + (end,)
            cut = len(p) - len("".join(tail))
            if p.endswith("".join(tail)):
                spans = [s for s in getattr(p, "special_spans", ()) if s[1] > cut]
                if [p[a:b] for a, b in spans] != list(tail) or spans[0][0] != cut:
                    return None  # not the template's own markers
                # A later user message or tool result is written into the same block, after a blank line: the block's last token then
                # takes the newlines in (">" "\n\n" is one token), so the history ends one token before it, not after an image's marker.
                more = head == (asst,) and max((s[1] for s in getattr(p, "special_spans", ()) if s[1] <= cut), default=0) < cut
                return self.prompt_ids(p)[:-len(tail) - more]
        return None

    def _prefix_ids(self, msgs, thinking_mode="chat"):
        """The ids of the leading system message's prompt alone (model_registry.Format.prefix's text, as this encoder tokenizes
        it); None without one."""
        return self._encode_ids(msgs[:1], thinking_mode) if msgs and msgs[0].get("role") == "system" else None

    def segment_ids(self, prev, full):
        """The multi-turn replay's new ids (scripts/bench_suite.py build) after a history's ids `prev` in a prompt's ids `full`,
        which begin with them: the rest of `full`."""
        return full[len(prev):]

    def _mode(self, thinking_mode):
        mode, eff = mode_of(thinking_mode)
        levels = getattr(self.E, "REASONING_EFFORT_MAPPINGS", {})
        if eff is not None and not (isinstance(eff, int) and 1 <= eff <= 100 or eff in levels):
            raise ValueError(f"reasoning_effort {eff!r}: {', '.join(levels)} or an integer from 1 to 100")
        return mode, eff

    held_tools = staticmethod(held_tools)

    def encode(self, msgs, thinking_mode="chat", new_turn=False):
        """new_turn: the model answers after a last assistant message too (the encoder opens no turn there)."""
        mode, eff = self._mode(thinking_mode)
        msgs = [{**m, "tools": [_tool(t) for t in m["tools"]]} if m.get("tools") else m for m in _normalize_media(msgs)]
        E, p = self.E, self.E.encode_messages(msgs, thinking_mode=mode, **({"reasoning_effort": eff} if eff is not None else {}))
        if new_turn and msgs[-1].get("role") == "assistant":
            mark = getattr(E, "_special", str)  # a control token, for an encoder that tells them from text
            p = p + mark(E.ASSISTANT_SP_TOKEN) + mark(E.thinking_start_token if mode == "thinking" else E.thinking_end_token)
        return p

    def history(self, msgs, thinking_mode="chat"):
        """The text every later prompt of the conversation starts with: the prompt for msgs without its generation prompt (the
        "<｜Assistant｜>" and thinking token the encoder writes after the last user message). msgs ending with an answer: the
        prompt with a user message after them, without that message, as a later prompt renders them (in the thinking mode the
        encoder drops the reasoning of the answers before the last user message). None for another shape, and for an encoding
        without these names."""
        E = self.E
        user, asst = getattr(E, "USER_SP_TOKEN", None), getattr(E, "ASSISTANT_SP_TOKEN", None)
        if not (msgs and user and asst):
            return None
        if msgs[-1].get("role") == "assistant":
            text, head = self.encode(list(msgs) + [{"role": "user", "content": ""}], thinking_mode), user + asst
        else:
            text, head = self.encode(msgs, thinking_mode), asst
        for end in (E.thinking_start_token, E.thinking_end_token):
            if text.endswith(head + end):
                return text[:-len(head + end)]
        return None
