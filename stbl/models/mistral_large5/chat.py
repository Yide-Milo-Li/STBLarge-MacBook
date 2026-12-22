# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
# Derived from mistral_common (github.com/mistralai/mistral-common, Mistral AI), Apache License 2.0:
# its V15 chat encoding, rewritten in Python and changed as the notes below say; this file is distributed under AGPL-3.0 with the rest of the repository.
"""NemoChonk-Nano-95B-A7B-Preview's chat encoding (a Mistral checkpoint with a v15 tekken.json): mistral_common's own, written
out in Python so that the engine needs no mistral_common at run time. It is mistral_common 2.0's InstructRequestNormalizerV15
(protocol/instruct/normalize.py: messages of one role in a row become one; ChatCompletionRequest's model settings from the
tokenizer's model_settings_builder) and InstructTokenizerV15 (tokens/tokenizers/instruct.py, with V13, V11, V7, V3, V2 under it):

  <s> per message, in order:
    system     [SYSTEM_PROMPT] text [/SYSTEM_PROMPT]                       (where it stands, each system message its own)
    user       the first one starts with [AVAILABLE_TOOLS] json [/AVAILABLE_TOOLS] (when there are tools) and
               [MODEL_SETTINGS] {"reasoning_effort": "high"} [/MODEL_SETTINGS]; then [INST] text [/INST]
    assistant  [THINK] reasoning [/THINK] (when it has one), its text, [TOOL_CALLS] name [ARGS] arguments-json per call, </s>
    tool       [TOOL_RESULTS] text [/TOOL_RESULTS]       (the results after one assistant turn in the order of its calls)

Each text is tokenized on its own with the tokenizer's plain encoding (stbl/tekken.py encode_plain = Tekkenizer.encode(text,
bos=False, eos=False)) and every control token is put in by its id: a user's text that spells "[INST]" stays text. So the
prompt's ids come from encode_ids (Format.native_ids), not from tokenizing the rendered string; encode gives that string for
display. The model writes no generation prompt after [/INST] or [/TOOL_RESULTS]: its turn starts with [THINK] itself.
stbl/test_mistral_chat.py checks the ids against fixtures that mistral_common made (scripts/gen_mistral_chat_fixtures.py).

thinking_mode: the model always reasons, at an effort the tokenizer's model_settings_builder lists (low, high, max); "chat" and
"thinking" are the request without reasoning_effort, which mistral_common encodes with the builder's default (high);
"thinking:LEVEL" that level. thinks() is true for the thinking modes alone, so that "chat" keeps serve's meaning of a turn whose
output is taken as content (tools.py still reads a [THINK] block the model writes there as the reasoning).

Images (vision_serve.py): an image part ({"type": "image_url"} or {"type": "image"}) in a user's or a tool's message is one [IMG]
here, at the place mistral_common's encoder puts the image's tokens (InstructTokenizerV13 _encode_content_chunks with
force_img_first: a content whose chunks, after the normalizer joined its text, are text and then one image puts that image first);
vision_serve.Images.expand turns each into its rows of [IMG], [IMG_BREAK] and [IMG_END] (vision_pre.py layout). An image in a system
or an assistant message is refused, as mistral_common's SystemMessage and AssistantMessage refuse it. image_parts gives the image
parts in the order of their [IMG]s.

Differences from mistral_common, on input it refuses or that an API hands in another form: a tool call or tool result without an id
is taken (the ids are not encoded); a leading system message with "tools_only" (serve.py's carrier of the request's tools) is not
a message; a response_format's schema is not put in the model settings (the engine constrains the output itself).
"""

import importlib.util
import json
import os
import sys
import types

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
TOOLS_BEGIN, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS_BEGIN, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
TOOL_CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
SYSTEM_BEGIN, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
THINK_BEGIN, THINK_END = "[THINK]", "[/THINK]"
SETTINGS_BEGIN, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
END_TOKENS = (EOS,)
MSG_JOIN, CHUNK_JOIN = "\n\n", ""  # InstructRequestNormalizerV15's _msg_join_str, _chunk_join_str
ROLES = ("system", "user", "assistant", "tool")
IMG = "[IMG]"  # an image's one placeholder before vision_serve.Images.expand
IMAGE_TYPES = ("image_url", "image")  # the part types mistral_common's from_openai reads as an image (ImageURLChunk, ImageChunk)
IMAGE_ROLES = ("user", "tool")  # the messages mistral_common takes an image in

_HERE = os.path.dirname(os.path.abspath(__file__))


def _tekken():
    """stbl/tekken.py (the stbl directory is on sys.path wherever the engine runs; else by its path)."""
    try:
        import tekken
        return tekken
    except ImportError:
        path = os.path.join(_HERE, "..", "..", "tekken.py")
        spec = importlib.util.spec_from_file_location("tekken", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return sys.modules.setdefault("tekken", mod)


def effort_of(thinking_mode, levels=None):
    """The reasoning_effort of the engine's thinking_mode (None: the request without one, the builder's default). levels: the
    builder's values (None: not checked here)."""
    mode, _, level = (thinking_mode or "chat").partition(":")
    if mode == "chat" and not level:
        return None
    if mode == "thinking" and (not level or levels is None or level in levels):
        return level or None
    raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:{'|'.join(levels or ('LEVEL',))}]")


def _chunks(content, role):
    """A message's content in mistral_common's form: None, a string, or [("text", s) | ("think", s)] (from OpenAI's parts)."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        raise ValueError(f"a {role} message's content must be a string or a list of parts")
    out = []
    for p in content:
        kind = p.get("type") if isinstance(p, dict) else None
        if kind == "text":
            out.append(("text", p.get("text") or ""))
        elif kind == "thinking" and role == "assistant":
            out.append(("think", p.get("thinking") or ""))
        elif kind in IMAGE_TYPES:
            if role not in IMAGE_ROLES:
                raise ValueError(f"a {role} message's content: image parts are not taken (images go in a user's or a tool's message)")
            out.append(("image", p))
        else:
            raise ValueError(f"a {role} message's content: {kind or type(p).__name__} parts are not taken "
                             f"({'text and images' if role in IMAGE_ROLES else 'text only'})")
    return out


def img_first(content):
    """InstructTokenizerV13._maybe_put_image_first: chunks that are text and then one image, the image put first"""
    if isinstance(content, list) and len(content) >= 2 and content[-1][0] == "image" and all(k == "text" for k, _ in content[:-1]):
        return [content[-1], *content[:-1]]
    return content


def _aggregate(contents):
    """_aggregate_content_chunks_impl: the texts of several messages joined by a blank line, a message's text parts by nothing;
    a string when all is text, else the chunks with neighbouring text joined."""
    out, cur = [], []
    for content in contents:
        new_msg = bool(cur)
        if not content:
            continue
        if isinstance(content, str):
            cur.append((MSG_JOIN if new_msg else "") + content)
            continue
        for kind, text in content:
            if kind == "text":
                if not text:
                    continue
                cur.append(("" if not cur else MSG_JOIN if new_msg else CHUNK_JOIN) + text)
                new_msg = False
            else:
                if cur:
                    out.append(("text", "".join(cur)))
                    cur = []
                out.append((kind, text))
    if not out:
        return "".join(cur)
    if cur:
        out.append(("text", "".join(cur)))
    return out


def _json_args(a):
    """A tool call's arguments as mistral_common encodes them: FunctionCall's string (a mapping dumped), the normalizer's JSON
    (re-dumped with ensure_ascii False; empty: {}), then _prepare_function_call's parse and the encoder's json.dumps."""
    s = "{}" if a is None else a if isinstance(a, str) else json.dumps(a)
    if not s:
        s = "{}"
    try:
        s = json.dumps(json.loads(s), ensure_ascii=False)
    except (ValueError, RecursionError):
        pass
    try:
        v = json.loads(s)
    except (ValueError, RecursionError):
        v = s
    return json.dumps(v, ensure_ascii=False)


def _tool_json(tools):
    """[AVAILABLE_TOOLS]'s JSON: each tool as Tool.from_openai(...).model_dump(exclude strict) (type, then the function's name,
    description, parameters; a missing description "", missing parameters {})."""
    out = []
    for t in tools:
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or "name" not in f:
            raise ValueError("a tool must be {\"type\": \"function\", \"function\": {\"name\", ...}}")
        if t.get("type", "function") != "function":
            raise ValueError(f"tool type {t.get('type')!r}: function only")
        out.append({"type": "function", "function": {"name": f["name"], "description": "" if f.get("description") is None else f["description"],
                                                     "parameters": {} if f.get("parameters") is None else f["parameters"]}})
    return json.dumps(out, ensure_ascii=False)


def normalize(msgs):
    """(messages, tools) as InstructRequestNormalizerV15 makes them of an OpenAI-style conversation: [(role, content, calls,
    call_id)], calls [(name, arguments JSON)] (assistant), call_id (tool). tools: a leading system message's "tools" (serve.py's
    with_tools); a "tools_only" one only carries them."""
    tools = msgs[0].get("tools") if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system" else None
    ms = [m for m in msgs if not (m.get("role") == "system" and m.get("tools_only"))]
    out, latest, i = [], [], 0
    while i < len(ms):
        role = ms[i].get("role")
        if role not in ROLES:
            raise ValueError(f"message role {role!r}: this chat format takes {', '.join(ROLES)}")
        j = i
        while j < len(ms) and ms[j].get("role") == role:
            j += 1
        group = ms[i:j]
        if role == "assistant":
            contents, calls = [], []
            for m in group:
                content = _chunks(m.get("content"), role)
                r = m.get("reasoning_content")
                r = m.get("reasoning") if r is None else r
                if r:
                    if isinstance(content, list) and any(k == "think" for k, _ in content):
                        raise ValueError("an assistant message with both thinking parts and reasoning_content")
                    think = ("think", r)
                    content = [think, ("text", content)] if isinstance(content, str) else [think] if content is None else [think, *content]
                contents.append(content)
                for c in m.get("tool_calls") or []:
                    f = c.get("function") or {}
                    calls.append((f.get("name"), _json_args(f.get("arguments")), c.get("id") or "null"))
            out.append(("assistant", _aggregate(contents), calls, None))
            latest += [cid for _, _, cid in calls]
        elif role == "user":
            out.append(("user", _aggregate([_chunks(m.get("content"), role) for m in group]), [], None))
        elif role == "system":
            for m in group:
                if m.get("content") is None:
                    raise ValueError("System prompt must have content")
                out.append(("system", _aggregate([_chunks(m["content"], role)]), [], None))
        else:  # tool results, in the order of the latest assistant calls (InstructRequestNormalizerV13._inplace_sort_tool_messages)
            res = [("tool", _aggregate([_chunks(m.get("content"), role)]), [], m.get("tool_call_id")) for m in group]
            by_call = {cid: k for k, cid in enumerate(latest)}
            by_res = {r[3]: k for k, r in enumerate(res)}
            res.sort(key=lambda r: (by_call.get(r[3] or "null", float("inf")), by_res[r[3]]))
            out += res
            latest = []
        i = j
    return out, tools or None


class Chat:
    eos_token, thinking_end_token = EOS, THINK_END
    thinking_start_token = THINK_BEGIN  # the model's output opens its reasoning itself (serve.Engine.parse)

    def __init__(self, ckpt):
        self.ckpt = ckpt
        self.S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})  # the special strings (tools.py)
        self._tok = None

    @property
    def tok(self):
        if self._tok is None:
            self._tok = _tekken().load(os.path.join(self.ckpt, "tekken.json"))
        return self._tok

    def _effort_builder(self):
        b = (self.tok.model_settings_builder or {}).get("reasoning_effort")
        if not b:
            raise ValueError(f"{self.ckpt}/tekken.json: no model_settings_builder.reasoning_effort (a v15 tokenizer has one)")
        return b

    def levels(self):
        """The reasoning efforts the tokenizer takes, as its model_settings_builder lists them."""
        return tuple(self._effort_builder().get("values") or ())

    def thinks(self, thinking_mode):
        """Whether a turn in thinking_mode is a thinking one (its output read as reasoning up to [/THINK])."""
        effort_of(thinking_mode)
        return (thinking_mode or "chat").partition(":")[0] == "thinking"

    def _settings(self, thinking_mode):
        """The [MODEL_SETTINGS] JSON: the request's reasoning_effort, else the builder's default (ModelSettingsBuilder)."""
        b = self._effort_builder()
        eff = effort_of(thinking_mode, self.levels())
        eff = b.get("default") if eff is None else eff
        if eff is None:
            return None
        return json.dumps({"reasoning_effort": eff}, ensure_ascii=False)

    def pieces(self, msgs, thinking_mode="chat"):
        """The prompt as [(is_control, text)]: InstructTokenizerV15.encode_instruct's order."""
        ms, tools = normalize(msgs)
        users = [k for k, m in enumerate(ms) if m[0] == "user"]
        first = users[0] if users else -1
        out = [(True, BOS)]

        def content(c):
            if isinstance(c, str):
                out.append((False, c))
                return
            for kind, text in img_first(c):
                if kind == "think":
                    out.extend([(True, THINK_BEGIN), (False, text), (True, THINK_END)])
                elif kind == "image":
                    out.append((True, IMG))
                else:
                    out.append((False, text))
        for k, (role, c, calls, _) in enumerate(ms):
            if role == "user":
                if k == first:
                    if tools:
                        out.extend([(True, TOOLS_BEGIN), (False, _tool_json(tools)), (True, TOOLS_END)])
                    s = self._settings(thinking_mode)
                    if s is not None:
                        out.extend([(True, SETTINGS_BEGIN), (False, s), (True, SETTINGS_END)])
                out.append((True, INST))
                content(c or "")
                out.append((True, INST_END))
            elif role == "system":
                if isinstance(c, list) and any(kind == "think" for kind, _ in c):
                    raise ValueError("ThinkChunk in system message is not supported for this model")
                out.append((True, SYSTEM_BEGIN))
                content(c or "")
                out.append((True, SYSTEM_END))
            elif role == "tool":
                out.append((True, RESULTS_BEGIN))
                content(c or "")
                out.append((True, RESULTS_END))
            else:
                if not c and not calls:
                    raise ValueError("Invalid assistant message: must have non-empty content or tool_calls.")
                if c:
                    content(c)
                for name, args, _ in calls:
                    if not isinstance(name, str):
                        raise ValueError("a tool call without a function name")
                    out.extend([(True, TOOL_CALLS), (False, name), (True, ARGS), (False, args)])
                out.append((True, EOS))
        return out

    @staticmethod
    def image_parts(msgs):
        """The image parts of msgs in the order of their [IMG]s in encode_ids (the normalizer's order: tool results in the order
        of their calls; img_first); ValueError for an image where mistral_common takes none."""
        ms, _ = normalize(msgs)
        return [p for _, c, _, _ in ms if isinstance(c, list) for kind, p in img_first(c) if kind == "image"]

    def encode(self, msgs, thinking_mode="chat"):
        """The rendered string (display only: the ids are encode_ids', each text tokenized on its own)."""
        return "".join(t for _, t in self.pieces(msgs, thinking_mode))

    def ids_of(self, pieces):
        tk = self.tok
        ids = []
        for ctl, text in pieces:
            if ctl:
                ids.append(tk.special_ids[text])
            else:
                ids += tk.encode_plain(text)
        return ids

    def encode_ids(self, msgs, thinking_mode="chat"):
        """The prompt's token ids (mistral_common's encode_chat_completion of the same conversation)."""
        return self.ids_of(self.pieces(msgs, thinking_mode))

    def history_ids(self, msgs, thinking_mode="chat"):
        """The ids every later prompt of the conversation starts with: the prompt itself (the encoder writes no generation
        prompt; an assistant turn ends with </s>, as the model ends it), less its last [/INST] or [/TOOL_RESULTS] when it ends
        with one: serve.py keeps a history checkpoint only before the end of the prompt (where the other formats' generation
        prompt starts), so it is one token before it. Not the start of later prompts where the next message has the same role
        (the normalizer joins them into one; tool results are put in the order of their calls): serve.py keeps a history only
        where the prompt starts with it."""
        ids = self.encode_ids(msgs, thinking_mode)
        if ids and ids[-1] in (self.tok.special_ids[INST_END], self.tok.special_ids[RESULTS_END]):
            return ids[:-1]
        return ids

    def prefix_ids(self, msgs, thinking_mode="chat"):
        """The ids of the prompt's leading system messages, and when a user message follows them, its tools, model settings and
        [INST]: what every conversation with that system message, tools and thinking mode starts with (serve.py's prefix
        snapshot). None without a leading system message."""
        if not msgs or msgs[0].get("role") != "system":
            return None
        k = next((i for i, m in enumerate(msgs) if m.get("role") != "system"), len(msgs))
        if k < len(msgs) and msgs[k].get("role") == "user":
            p = self.pieces(msgs[:k] + [{"role": "user", "content": ""}], thinking_mode)[:-1]  # up to its [INST]
        else:
            p = self.pieces(msgs[:k], thinking_mode)
        return self.ids_of(p) if len(p) > 1 else None

    def segment_ids(self, prev, full):
        """The multi-turn replay's new ids after a history prev (ending with an assistant turn, </s> included: the model wrote it)."""
        return full[len(prev):]
