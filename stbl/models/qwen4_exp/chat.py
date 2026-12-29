"""Qwen3.8-Flash-Next's chat encoding: the checkpoint's chat_template.jinja written out in Python for text, so that the engine
needs no jinja2 at run time; stbl/test_qwen_chat.py renders the official template (with jinja2, as transformers'
apply_chat_template sets it up) on a set of conversations and checks the two agree to the character.

The templates are told apart by their SHA-256: TEMPLATES maps each known one to its encoder; an unknown template raises (no
silent fallback). Known: the 4-bit checkpoint's (local-inference-lab/Qwen3.8-Flash-Next-NVFP4 @ 7c4f1bc) and the official BF16
checkpoint's (Qwen/Qwen3.8-Flash-Next @ 812d96e). The second is the first with an assistant turn's body (after its
"<|im_start|>assistant\n", through its "<|im_end|>") inside {% generation %} ... {% endgeneration %}, the markers
apply_chat_template's return_assistant_tokens_mask reads; they render their body unchanged, so both templates give the same text
and share one encoder.

Images: an image part renders as the template renders it ("<|vision_start|><|image_pad|><|vision_end|>"; serve.py expands the
pad and puts the image in, vision_serve.py); one in a system message raises as the template does. Differences from the template,
on input the engine does not take: videos raise; a tool call's `arguments` given as a JSON string is parsed first (the template
needs a mapping).

thinking_mode: "chat" is the template's enable_thinking=false (no reasoning instructions; the generation prompt ends with an empty
thinking block "<think>\\n\\n</think>\\n\\n"); "thinking" keeps enable_thinking (default effort xhigh); "thinking:low",
"thinking:medium", "thinking:xhigh" pass reasoning_effort.
"""

import hashlib
import json
import os
import types

IM_START, IM_END, ENDOFTEXT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
THINK_BEGIN, THINK_END = "<think>", "</think>"
TOOLCALL_BEGIN, TOOLCALL_END = "<tool_call>", "</tool_call>"
FUNCTION_BEGIN, FUNCTION_END = "<function=", "</function>"
PARAMETER_BEGIN, PARAMETER_END = "<parameter=", "</parameter>"
TOOLRESPONSE_BEGIN, TOOLRESPONSE_END = "<tool_response>", "</tool_response>"
END_TOKENS = (IM_END, ENDOFTEXT)  # generation_config eos_token_id 248046, 248044

EFFORT_TEXT = {
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible "
             "alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "medium": "",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without "
           "unnecessary elaboration.",
}
TOOLS_TEXT = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning "
    "for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
    "answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")


def tojson(x):
    """The template's tojson as transformers sets it up: json.dumps with ensure_ascii False."""
    return json.dumps(x, ensure_ascii=False)


VISION_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def render_content(content, system=False):
    """The template's render_content: a string as is, items joined (an image part as VISION_IMAGE; in a system message's content,
    system=True, an image raises as the template does), None as empty. add_vision_id is never set: no "Picture k: "."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, (list, tuple)):
        out = []
        for item in content:
            if not isinstance(item, dict):
                raise ValueError("Unexpected item type in content.")
            if "image" in item or "image_url" in item or item.get("type") == "image":
                if system:
                    raise ValueError("System message cannot contain images.")
                out.append(VISION_IMAGE)
                continue
            if "video" in item or item.get("type") == "video":
                raise NotImplementedError("videos: the engine takes text and images")
            if "text" not in item:
                raise ValueError("Unexpected item type in content.")
            out.append(item["text"])
        return "".join(out)
    raise ValueError("Unexpected content type.")


def _args(a):
    return json.loads(a) if isinstance(a, str) and a != "" else a


def encode_7c4f1bc(msgs, tools=None, enable_thinking=True, effort=None, add_generation_prompt=True):
    """chat_template.jinja @ 7c4f1bc (sha256 c3cf9e34...) for text."""
    if not msgs:
        raise ValueError("No messages provided.")
    instr = ""
    if enable_thinking:
        effort = effort or "xhigh"
        if effort not in EFFORT_TEXT:
            raise ValueError(f"Unexpected reasoning effort {effort}. Supported types are xhigh (default), medium, and low.")
        instr = EFFORT_TEXT[effort]
    out = []
    first_sys = msgs[0].get("role") == "system"
    if tools:
        out.append(IM_START + "system\n")
        if instr:
            out.append(instr + "\n\n")
        out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for t in tools:
            out.append("\n" + tojson(t))
        out.append("\n</tools>" + TOOLS_TEXT)
        if first_sys:
            c = render_content(msgs[0].get("content"), True).strip()
            if c:
                out.append("\n\n" + c)
        out.append(IM_END + "\n")
    elif first_sys:
        c = render_content(msgs[0].get("content"), True).strip()
        if c:
            out.append(IM_START + "system\n" + (instr + "\n\n" if instr else "") + c + IM_END + "\n")
        elif instr:
            out.append(IM_START + "system\n" + instr + IM_END + "\n")
    elif instr:
        out.append(IM_START + "system\n" + instr + IM_END + "\n")
    last_query = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            c = render_content(msgs[i].get("content")).strip()
            if not (c.startswith(TOOLRESPONSE_BEGIN) and c.endswith(TOOLRESPONSE_END)):
                last_query = i
                break
    if last_query is None:
        raise ValueError("No user query found in messages.")
    for i, m in enumerate(msgs):
        role = m.get("role")
        c = render_content(m.get("content")).strip()
        if role == "system":
            if i:
                raise ValueError("System message must be at the beginning.")
        elif role == "user":
            out.append(IM_START + "user\n" + c + IM_END + "\n")
        elif role == "assistant":
            rc = m.get("reasoning_content")
            rc = rc.strip() if isinstance(rc, str) else ""
            out.append(IM_START + "assistant\n" + THINK_BEGIN + "\n" + rc + "\n" + THINK_END + "\n\n" + c)  # preserve_thinking: default
            for k, tc in enumerate(m.get("tool_calls") or []):
                f = tc.get("function", tc)
                if k == 0:
                    out.append(("\n\n" if c.strip() else "") + TOOLCALL_BEGIN + "\n" + FUNCTION_BEGIN + f["name"] + ">\n")
                else:
                    out.append("\n" + TOOLCALL_BEGIN + "\n" + FUNCTION_BEGIN + f["name"] + ">\n")
                a = _args(f.get("arguments", ""))
                if "arguments" in f and a != "":
                    for name, v in a.items():
                        out.append(PARAMETER_BEGIN + name + ">\n" + (v if isinstance(v, str) else tojson(v)) + "\n" + PARAMETER_END + "\n")
                out.append(FUNCTION_END + "\n" + TOOLCALL_END)
            out.append(IM_END + "\n")
        elif role == "tool":
            if i > 0 and msgs[i - 1].get("role") != "tool":
                out.append(IM_START + "user")
            out.append("\n" + TOOLRESPONSE_BEGIN + "\n" + c + "\n" + TOOLRESPONSE_END)
            if i == len(msgs) - 1 or msgs[i + 1].get("role") != "tool":
                out.append(IM_END + "\n")
        else:
            raise ValueError("Unexpected message role.")
    if add_generation_prompt:
        out.append(IM_START + "assistant\n" + (THINK_BEGIN + "\n" if enable_thinking else THINK_BEGIN + "\n\n" + THINK_END + "\n\n"))
    return "".join(out)


TEMPLATES = {
    "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041": encode_7c4f1bc,
    "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375": encode_7c4f1bc,  # 812d96e: the same text (above)
}


def encoder_of(path):
    """The encoder of the chat_template.jinja at path (by its SHA-256)."""
    with open(path, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    if h not in TEMPLATES:
        raise NotImplementedError(f"{path}: chat template sha256 {h} has no encoder in models/qwen4_exp/chat.py")
    return TEMPLATES[h]


def mode_of(thinking_mode):
    """(enable_thinking, effort) of the engine's thinking_mode."""
    mode, _, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking"):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|medium|xhigh]")
    return mode == "thinking", eff or None


class Chat:
    eos_token, thinking_end_token = IM_END, THINK_END

    def __init__(self, ckpt):
        self.ckpt = ckpt
        self.S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})  # the special strings (tools.py)
        self.enc = encoder_of(os.path.join(ckpt, "chat_template.jinja"))

    def encode(self, msgs, thinking_mode="chat", new_turn=False):
        """The prompt text for msgs (tools, as serve.py attaches them, in the leading system message's "tools"). A conversation
        that ends with an assistant turn gets no generation prompt (it is a history, e.g. the multi-turn replay's prefix), unless
        new_turn: the model answers after it."""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        think, effort = mode_of(thinking_mode)
        gen = new_turn or not msgs or msgs[-1].get("role") != "assistant"
        return self.enc(msgs, tools=tools or None, enable_thinking=think, effort=effort, add_generation_prompt=gen)

    def history(self, msgs, thinking_mode="chat"):
        """The prompt for msgs without its generation prompt: the text every later prompt of the conversation starts with, however
        the answer comes back (with or without its reasoning, re-rendered tool calls)."""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        think, effort = mode_of(thinking_mode)
        return self.enc(msgs, tools=tools or None, enable_thinking=think, effort=effort, add_generation_prompt=False)

    def prefix(self, msgs, thinking_mode="chat"):
        """The prompt's leading system turn (through its "<|im_end|>\\n") for serve.py's prefix snapshot; None when the prompt has
        none. The template renders that turn from the system message, the tools and the thinking mode alone, but renders nothing
        without a user message, so the turn is cut from the whole prompt's encoding."""
        text = self.encode(msgs, thinking_mode)
        if not text.startswith(IM_START + "system\n"):
            return None
        return text[:text.index(IM_END + "\n") + len(IM_END) + 1]

    def segment(self, prev, full):
        """The multi-turn replay's new segment after a history `prev` (ending with an assistant turn) in `full`: the model ends a
        turn with <|im_end|>, which the replay already put in the context; the template's newline after it is not generated, so
        the segment starts with that newline."""
        cut = len(prev) - 1 if prev.endswith(IM_END + "\n") else len(prev)
        return full[cut:]
