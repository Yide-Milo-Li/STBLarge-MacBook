"""Qwen4-35B-A3B's chat encoding: the official encoder itself, encoding_qwen4.py beside this file (verbatim from Qwen/Qwen4-35B-A3B
@ 849378c8db0d4537b7c6731738147378729d8920, git blob ab094b2bfaa3c499007664ae8722eeaac3740ed6; Apache License 2.0, the
repository's LICENSE). It renders a conversation as segments, each tokenized on its own with its allow_special flag: control
tokens only where the protocol puts them, data never read as control tokens. The token ids therefore come from encode_ids (the
segments tokenized one by one), not from tokenizing the rendered string (the checkpoint's README: the two differ); encode gives
that string for display only.

The tokenizer: tokenizer-compat/tokenizer.json of the checkpoint through the tokenizers library (the engine's existing
dependency), in two instances: one that matches the added (special) tokens, for allow_special=True; one built from the same file
without its added tokens, so that a special token's text in data is cut as plain bytes (allow_special=False). Whether this gives the
official tokenizer's ids (tokenization_qwen4.py, tiktoken) is checked against it token by token on an independent corpus and the
13 samples' prompts; if it does not, the official tokenizer is the answer (a new dependency).

thinking_mode: "chat" is reasoning_effort "off" (the encoder pre-fills an empty think block); "thinking" the encoder's default
(high); "thinking:low|high|xhigh" that effort.
"""

import copy
import importlib.util
import json
import os
import sys
import types

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_BEGIN, THINK_END = "<think>", "</think>"
TOOLCALL_BEGIN, TOOLCALL_END = "<tool_call>", "</tool_call>"
FUNCTION_BEGIN, FUNCTION_END = "<function=", "</function>"
PARAMETER_BEGIN, PARAMETER_END = "<parameter=", "</parameter>"
END_TOKENS = (IM_END, "<|endoftext|>")  # generation_config eos_token_id 248046, 248044

_HERE = os.path.dirname(os.path.abspath(__file__))


def _official():
    spec = importlib.util.spec_from_file_location("stbl_models_qwen4_moe_encoding", os.path.join(_HERE, "encoding_qwen4.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, mod)  # its dataclass reads its own module's namespace (postponed annotations)
    spec.loader.exec_module(mod)
    return sys.modules[spec.name]


class SegmentTokenizer:
    """encoding_qwen4.TokenizerProtocol over tokenizers: tokenize_segment(text, allow_special) and decode(ids). memo: each
    segment's ids since Chat.encode_ids last cleared it (one prompt's segments), so that the histories of the prompt's first
    messages (Chat.history_ids at each message boundary) tokenize none of them again."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        self.special = Tokenizer.from_str(json.dumps(spec))
        plain = copy.deepcopy(spec)
        plain["added_tokens"] = []  # the BPE alone: no added token is matched in the text
        self.plain = Tokenizer.from_str(json.dumps(plain))
        self.memo = {}

    def tokenize_segment(self, text, *, allow_special=False):
        ids = self.memo.get((text, allow_special))
        if ids is None:
            t = self.special if allow_special else self.plain
            ids = self.memo[(text, allow_special)] = t.encode(text, add_special_tokens=False).ids
        return ids

    def decode(self, token_ids, **kwargs):
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.special.decode(ids, skip_special_tokens=False)


def mode_of(thinking_mode):
    """reasoning_effort of the engine's thinking_mode."""
    mode, _, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking") or (mode == "chat" and eff) or eff not in ("", "low", "high", "xhigh"):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|xhigh]")
    return "off" if mode == "chat" else (eff or None)


class Chat:
    eos_token, thinking_end_token = IM_END, THINK_END

    def __init__(self, ckpt):
        self.ckpt = ckpt
        self.S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})  # the special strings (tools.py)
        self.official = _official()
        self._tok = None

    @property
    def tok(self):
        if self._tok is None:
            self._tok = SegmentTokenizer(os.path.join(self.ckpt, "tokenizer-compat", "tokenizer.json"))
        return self._tok

    def _args(self, msgs, thinking_mode, new_turn=False):
        """the encoder's arguments: tools from the leading system message's "tools" (as serve.py attaches them; a "tools_only" one,
        serve.py's carrier of the tools when the request has no system message, is not a message), a generation prompt unless the
        conversation ends with an assistant turn (a history: the multi-turn replay's prefix) and is not to be answered (new_turn)"""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        ms = [{k: v for k, v in m.items() if k != "tools"} for m in msgs if not (m.get("role") == "system" and m.get("tools_only"))]
        gen = new_turn or not msgs or msgs[-1].get("role") != "assistant"
        return ms, tools or None, {"add_generation_prompt": gen, "reasoning_effort": mode_of(thinking_mode)}

    def segments(self, msgs, thinking_mode="chat"):
        ms, tools, kw = self._args(msgs, thinking_mode)
        return self.official.Qwen4ChatEncoder(self.tok).encode(ms, tools, **kw)

    def encode(self, msgs, thinking_mode="chat", new_turn=False):
        """The rendered string (display only: its tokens are encode_ids', not the string's)."""
        ms, tools, kw = self._args(msgs, thinking_mode, new_turn)
        return self.official.Qwen4ChatEncoder(None).render_string(ms, tools, **kw)  # (rendering needs no tokenizer)

    def encode_ids(self, msgs, thinking_mode="chat", new_turn=False):
        """The prompt's token ids: every segment tokenized with its own allow_special."""
        ms, tools, kw = self._args(msgs, thinking_mode, new_turn)
        self.tok.memo.clear()
        return self.official.Qwen4ChatEncoder(self.tok).render_tokens(ms, tools, **kw)

    def history_ids(self, msgs, thinking_mode="chat"):
        """The ids of msgs without a generation prompt: the ids every later prompt of the conversation starts with, however the
        answer comes back (the encoder renders each message's segments alone, an assistant turn's outer white space trimmed)."""
        ms, tools, kw = self._args(msgs, thinking_mode)
        return self.official.Qwen4ChatEncoder(self.tok).render_tokens(ms, tools, **{**kw, "add_generation_prompt": False})

    def prefix_ids(self, msgs, thinking_mode="chat"):
        """The ids of the prompt's leading system turns (the encoder's reasoning-effort turn with the tools, the system
        message's turn), for serve.py's prefix snapshot: the encoder renders them from the thinking mode, the tools and the system
        message alone. None without one."""
        ms, tools, kw = self._args(msgs, thinking_mode)
        segs = self.official.Qwen4ChatEncoder(self.tok).encode(ms, tools, **kw)
        n = next((i for i, s in enumerate(segs) if s.allow_special and s.text.startswith(IM_START) and s.text != IM_START + "system\n"),
                 len(segs))
        return self.official.Qwen4ChatEncoder(self.tok).to_tokens(segs[:n]) if n else None

    def segment_ids(self, prev, full):
        """The multi-turn replay's new ids after a history `prev` (ending with an assistant turn) in `full`: the model ends a turn
        with <|im_end|>, already in the context; the newline segment after it is not generated, so the new ids start with it."""
        nl = self.tok.tokenize_segment("\n", allow_special=True)
        cut = len(prev) - len(nl) if prev[len(prev) - len(nl):] == nl else len(prev)
        return full[cut:]
