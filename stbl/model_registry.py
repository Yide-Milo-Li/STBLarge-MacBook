"""The per-model Python layer (S11 of the generic-engine migration; design 3.7): config.json's model_type (else its
architectures[0]) names the model, as it names the engine's recipe (stbl/core/registry.cu). Its directory
stbl/models/<model_type>/ holds model.json (its architectures[0], default checkpoint directory, Hugging Face repo and
download size; "default": true for the model without --model / a MODEL argument; "files": the checkpoint's files besides the
weights that its chat.py reads, checked before a load (missing_files); "images_checked": true where images are taken
(images_refused); "verify_table": true: the slope of its verify cost is not below the measured table's (run.verify_floor); "efforts": the
reasoning efforts its chat template takes, lowest first, by EFFORTS' names (serve.template_effort), none without it;
"fast_prefill": true: its recipe takes STBL_PF_FAST (run.use_fast_prefill);
one model_type with several checkpoints
lists their own keys in "variants": entry()), chat.py (Chat: the chat encoding) and
tools.py (Tools: a completion's reasoning, content and tool calls), and, for a model with a draft head, draft.py (refused():
which draft heads its recipe loads; no_draft()); Format(ckpt) puts the two together for run.py,
serve.py and scripts/bench_suite.py. The models are the directories that have a model.json, found when this module loads."""

import importlib.util
import inspect
import json
import os

import tool_calls
# NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
import ckpt_native  # Mistral native checkpoints (params.json, no config.json)

HERE = os.path.dirname(os.path.abspath(__file__))


NEEDED = {"architecture": 'the "architectures" entry of the checkpoint\'s config.json, e.g. "Qwen4MoeForConditionalGeneration"',
          "dir": 'where the checkpoint goes on this machine, e.g. "~/models/Qwen4-35B-A3B"',
          "repo": 'the checkpoint\'s Hugging Face repo id, e.g. "Qwen/Qwen4-35B-A3B"', "download": 'the size of its download, e.g. "about 114 GB"'}
NEEDED_STEP = {"name": (str, "the copy's name, as stblarge convert prints it"), "copy": (str, 'what the copy\'s directory adds to the checkpoint\'s, e.g. ".f11"'),
               "run": (list, "the command that makes the copy, a list of its words"), "gb": ((int, float), "the copy's size in GB, a number"),
               "need_gb": ((int, float), "the free space that making it takes in GB, a number")}


EFFORTS = ("low", "medium", "high", "xhigh", "max")  # the names of reasoning efforts, lowest first


def check_entry(path, v):
    """SystemExit with one line when a model.json (v, read from path) lacks a key the engine needs: which key, and what goes there.
    With "variants", each of them has its own dir, repo and download. "convert" may be left out; each step in it has NEEDED_STEP's
    keys, and "done" or "check"."""
    def need(o, k, kind, what, where):
        if not isinstance(o, dict) or not isinstance(o.get(k), kind) or o[k] in ("", []):
            raise SystemExit(f'stbl: {path}{where}: "{k}" is missing or of the wrong kind; it is {what}')

    def lists(o, k, where):
        if not isinstance(o.get(k, []), list) or o.get(k) == [] and k == "variants":
            raise SystemExit(f'stbl: {path}{where}: "{k}" is not a list of entries; leave it out when there are none')
        return o.get(k, [])

    def checkpoint(o, where):
        for k in ("dir", "repo", "download"):
            need(o, k, str, NEEDED[k], where)
        for i, s in enumerate(lists(o, "convert", where), 1):
            at = f'{where}, "convert" step {i}'
            for k, (kind, what) in NEEDED_STEP.items():
                need(s, k, kind, what, at)
            if not s.get("done") and not s.get("check"):
                raise SystemExit(f'stbl: {path}{at}: it needs "done", the file whose presence says the copy is whole, or "check", a command')

    need(v, "architecture", str, NEEDED["architecture"], "")
    if [e for e in EFFORTS if e in lists(v, "efforts", "")] != v.get("efforts", []):
        raise SystemExit(f'stbl: {path}: "efforts" lists the chat template\'s reasoning efforts, lowest first, out of {", ".join(EFFORTS)}')
    for i, x in enumerate(lists(v, "variants", ""), 1):
        checkpoint(x, f', "variants" entry {i}')
    if "variants" not in v:
        checkpoint(v, "")


def _models():
    """model_type -> its model.json, the directories in name order."""
    found, root = {}, os.path.join(HERE, "models")
    for t in sorted(os.listdir(root)):
        path = os.path.join(root, t, "model.json")
        if os.path.isfile(path):
            with open(path) as f:
                try:
                    found[t] = json.load(f)
                except ValueError as e:
                    raise SystemExit(f"stbl: {path} is not valid JSON: {e}") from None
            check_entry(path, found[t])
    return found


MODELS = _models()


def missing_files(ckpt):
    """The files besides the weights that ckpt's model reads and ckpt lacks: its model.json "files" (its chat format's own, e.g.
    DeepSeek-V4.1's encoding/encoding.py); [] when ckpt's config.json names no model here."""
    try:
        t = model_type(ckpt)
    except (OSError, ValueError, SystemExit):
        return []
    return [f for f in MODELS[t].get("files", []) if not os.path.isfile(os.path.join(ckpt, f))]
DEFAULT = next((t for t, v in MODELS.items() if v.get("default")), next(iter(MODELS), None))  # without --model


def default_dir():
    """The checkpoint directory without --model: STBL_OFFICIAL, else the default model's (of several checkpoints, its first)."""
    m = MODELS[DEFAULT]
    return os.path.expanduser(os.environ.get("STBL_OFFICIAL", m["variants"][0]["dir"] if "variants" in m else m["dir"]))


def model_type(ckpt):
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    if ckpt_native.is_native(ckpt):
        return ckpt_native.model_type(ckpt)
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)
    t = cfg.get("model_type") or ""
    if not t:
        arch = (cfg.get("architectures") or [""])[0]
        t = next((k for k, v in MODELS.items() if v["architecture"] == arch), arch)
    if t not in MODELS:
        known = ", ".join(f"{k} ({v['architecture']})" for k, v in MODELS.items())
        raise SystemExit(f"{ckpt}/config.json: model_type {t!r} has no chat format here; supported: {known}")
    return t


def quant_method(ckpt):
    """The checkpoint's config.json quantization_config.quant_method (None without one)."""
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    if ckpt_native.is_native(ckpt):  # no config.json
        return None
    with open(os.path.join(ckpt, "config.json")) as f:
        return (json.load(f).get("quantization_config") or {}).get("quant_method")


def entry(t, ckpt=None, repo=None):
    """model_type t's model.json. One with "variants" (one model_type, several checkpoints: each variant its own "dir", "repo",
    "download", "convert", ...) gives the variant that fits over the rest of its keys: by repo (a Hugging Face repo id) when
    given, else by the checkpoint's quantization_config.quant_method (a variant's "quant_method"; none: no quantization_config).
    Of several variants with that quant_method, the one whose "dir" or "revision" is the checkpoint directory's name (its own
    directory, or its snapshot in the Hugging Face cache), else the first."""
    v = MODELS[t]
    if "variants" not in v:
        return v
    if repo is not None:
        hit = [x for x in v["variants"] if x.get("repo") == repo]
        what = f"repo {repo!r}"
    else:
        q = quant_method(ckpt)
        hit = [x for x in v["variants"] if x.get("quant_method") == q]
        what = f"{ckpt}/config.json quantization_config.quant_method {q!r}"
        name = os.path.basename(os.path.abspath(ckpt))
        hit = [x for x in hit if name in (os.path.basename(os.path.expanduser(x.get("dir", ""))), x.get("revision"))] or hit
    if not hit:
        have = ", ".join(f"{x.get('repo')} (quant_method {x.get('quant_method')!r})" for x in v["variants"])
        raise SystemExit(f"{t}: no variant for {what}; its model.json has {have}")
    return {**{k: x for k, x in v.items() if k != "variants"}, **hit[0]}


def by_repo(repo):
    """(model_type, entry) of the model.json (or variant) whose repo is repo; (None, None) for none."""
    for t, v in MODELS.items():
        if repo and any(x.get("repo") == repo for x in v.get("variants", [v])):
            return t, entry(t, repo=repo)
    return None, None


def _module(t, name):
    path = os.path.join(HERE, "models", t, name + ".py")
    spec = importlib.util.spec_from_file_location(f"stbl_models_{t}_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def no_draft(ckpt):
    """Why the engine cannot draft on ckpt: its model has no draft.py here, or draft.py's refused(ckpt, config, tensor names)
    does not know the draft head in ckpt. None when it can, and when ckpt's config or tensor list cannot be read (what is wrong
    there is the load's to say)."""
    try:
        t, native = model_type(ckpt), ckpt_native.is_native(ckpt)
        with open(os.path.join(ckpt, "params.json" if native else "config.json")) as f:
            cfg = json.load(f)
        with open(os.path.join(ckpt, ckpt_native.INDEX if native else "model.safetensors.index.json")) as f:
            names = set(json.load(f)["weight_map"])
    except (OSError, ValueError, KeyError, TypeError, SystemExit):
        return None
    if not os.path.isfile(os.path.join(HERE, "models", t, "draft.py")):
        return "the engine has no draft head for this model"
    try:
        # (a text-only config has no "text_config": its keys are at the top, where the engine reads them too, safetensors.cpp)
        return _module(t, "draft").refused(ckpt, cfg if native else {**cfg, "text_config": cfg.get("text_config", cfg)}, names)
    except KeyError as e:
        return f"its config gives no {e.args[0]}"
    except (TypeError, ValueError, IndexError):
        return "its config describes the draft head in a form the engine does not know"


_VISION = {}


def vision_module(ckpt):
    """models/<model_type>/vision_serve.py of the checkpoint's model (its images in serve.py), or None when it has none"""
    t = model_type(ckpt)
    if t not in _VISION:
        _VISION[t] = _module(t, "vision_serve") if os.path.exists(os.path.join(HERE, "models", t, "vision_serve.py")) else None
    return _VISION[t]


def images_refused(ckpt):
    """None when the engine takes images on ckpt; else why not: a model without vision_serve.py, a checkpoint without its
    vision part (vision_serve.missing), STBL_VISION=0, or one whose model.json (variant) does not set "images_checked" (the mark that the image
    path was checked against the official implementation on that checkpoint)."""
    mod = vision_module(ckpt)
    if mod is None:
        if os.path.exists(os.path.join(HERE, "models", model_type(ckpt), "vision_pre.py")):  # images in run.py alone (DeepSeek-V4.1)
            return "this model takes images only in stbl/run.py --image; serve, run and chat take its text only"
        return "this model takes text only"
    why = mod.missing(ckpt)
    if why:
        return f"this checkpoint has no vision part ({why} missing): it takes text only"
    if os.environ.get("STBL_VISION") == "0":
        return "vision is off here (STBL_VISION=0)"
    try:
        checked = entry(model_type(ckpt), ckpt).get("images_checked")
    except SystemExit:  # no variant for its quantization
        checked = False
    if checked is not True:  # JSON true only ("false", 1: not a mark)
        return "this checkpoint takes text only (images are taken on the checkpoints whose model.json entry sets images_checked)"
    return None


def image_models():
    """The Hugging Face repos whose model.json (or variant) sets images_checked."""
    return [x["repo"] for v in MODELS.values() for x in v.get("variants", [v]) if x.get("images_checked") is True and x.get("repo")]


class Format:
    """A model's chat format: encode (chat.py), parse and the strings where streamed text may turn into tool calls
    (tools.py), its end-of-sequence and end-of-thinking strings."""

    def __init__(self, ckpt):
        self.model_type = model_type(ckpt)
        self.chat = _module(self.model_type, "chat").Chat(ckpt)
        self.tools = _module(self.model_type, "tools").Tools(self.chat)
        self.eos_token, self.thinking_end = self.chat.eos_token, self.chat.thinking_end_token
        self.tool_stops = self.tools.stops
        # the white space the chat template writes before the end of thinking, after it and before the first tool call (tools.py's
        # edges; none without): the parsed message's texts are without it, and so are the streamed ones (serve.Streamer)
        self.edges = getattr(self.tools, "edges", ("", "", ""))
        self.trims = getattr(self.tools, "trims", False)  # a reply's texts are given without the white space around them (a stream's are not)
        self.answer_open = getattr(self.tools, "answer_open", None)  # a marker the model opens its answer with (None: it has none)

    def encode(self, msgs, thinking_mode="chat", new_turn=False):
        """The prompt's text. new_turn: with a generation prompt after a last assistant message too (a chat.py whose encode has it)."""
        return self.chat.encode(msgs, thinking_mode, **self._new(new_turn))

    def _new(self, new_turn):
        return {"new_turn": True} if new_turn and "new_turn" in inspect.signature(self.chat.encode).parameters else {}

    @property
    def native_ids(self):
        """Whether the model's chat.py makes a prompt's token ids itself (encode_ids: its official encoder tokenizes the
        prompt's segments one by one, which is not the rendered text tokenized)."""
        return hasattr(self.chat, "encode_ids")

    def encode_ids(self, msgs, thinking_mode="chat", tok=None, new_turn=False, **kw):
        """The prompt's token ids: chat.py's encode_ids when the model has one, else the rendered text tokenized by tok (kw:
        tok.encode's)."""
        if self.native_ids:
            return list(self.chat.encode_ids(msgs, thinking_mode, **self._new(new_turn)))
        return tok.encode(self.encode(msgs, thinking_mode, new_turn), **kw)

    def history_ids(self, msgs, thinking_mode="chat", tok=None):
        """The ids of history() (no generation prompt): chat.py's history_ids on a model that makes its own ids (None without
        one: not taken from the text), else history()'s text tokenized by tok; None without a history."""
        if self.native_ids:
            h = self.chat.history_ids(msgs, thinking_mode) if hasattr(self.chat, "history_ids") else None
            return list(h) if h else None
        h = self.history(msgs, thinking_mode)
        return tok.encode(h) if h else None

    def prefix_ids(self, msgs, thinking_mode="chat", tok=None):
        """The ids of prefix(): chat.py's prefix_ids on a model that makes its own ids (None without one: no prefix snapshots
        for it), else prefix()'s text tokenized by tok; None without a prefix."""
        if self.native_ids:
            p = self.chat.prefix_ids(msgs, thinking_mode) if hasattr(self.chat, "prefix_ids") else None
            return list(p) if p else None
        p = self.prefix(msgs, thinking_mode)
        return tok.encode(p) if p else None

    def thinks(self, thinking_mode):
        """Whether a turn in the engine's thinking_mode thinks (its output starts with the reasoning, up to thinking_end):
        chat.py's thinks() when the model has one (its own names for the levels), else "thinking" or "thinking:<effort>"."""
        if hasattr(self.chat, "thinks"):
            return self.chat.thinks(thinking_mode)
        return (thinking_mode or "chat").partition(":")[0] == "thinking"

    def history(self, msgs, thinking_mode="chat"):
        """The prompt for msgs without its generation prompt (chat.py's history()); None when the model's chat.py has none."""
        return self.chat.history(msgs, thinking_mode) if hasattr(self.chat, "history") else None

    def held_tools(self, tools):
        """The request's tools with the parameters a call is held to: as sent, or as chat.py's held_tools writes them (DeepSeek-V4.1:
        a strict tool's, as in its prompt)."""
        return self.chat.held_tools(tools) if tools and hasattr(self.chat, "held_tools") else tools

    def prefix(self, msgs, thinking_mode="chat"):
        """The text a prompt for msgs starts with that later conversations with the same leading system message (and tools)
        share: chat.py's prefix() when the model has one, else the encoding of that system message alone; None without one."""
        if hasattr(self.chat, "prefix"):
            return self.chat.prefix(msgs, thinking_mode)
        return self.chat.encode(msgs[:1], thinking_mode) if msgs and msgs[0].get("role") == "system" else None

    def parse(self, text, thinking_mode, tools=None):
        """tools (the request's): passed on to a tools.py parse that takes them (to type the arguments by their schema)."""
        if tools is not None and "tools" in inspect.signature(self.tools.parse).parameters:
            return self.tools.parse(text, thinking_mode, tools=tools)
        return self.tools.parse(text, thinking_mode)

    def stream_parts(self, text, thinking_mode):
        """The reasoning and content a client sees of a growing completion, when tools.py tells them (stream_parts: for turns
        written with protocol markers); else None (the stream splits the text at thinking_end)."""
        return self.tools.stream_parts(text, thinking_mode) if hasattr(self.tools, "stream_parts") else None

    def read(self, text, how, tools=None, calls=True, seen=None):
        """What follows the thinking as [("content", text) or ("tool_calls", call)] (tool_calls.read); text of a model written with
        protocol markers: all of it."""
        if getattr(self.tools, "call_at", None):
            return tool_calls.read(self.tools, text, how, tools, calls, seen)
        return tool_calls.read_whole(self.tools, text, how, tools, calls, self.thinking_end)
