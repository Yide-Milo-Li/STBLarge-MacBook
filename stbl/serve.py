"""STBLarge persistent server: the model and its expert cache stay loaded across requests.

usage: serve.py [--reserve GIB] [--port 8008] [--ctx 65536] [--headroom GIB] [--cache-max-gib GIB]
                [--kv-policy resident|tiered|auto]
                [--session-budget-gib 2] [--state-dir DIR] [--no-warm] [--lib SO] [--backend NAME] [--model DIR]
                [--host 127.0.0.1] [--served-model-name NAME] [--api-key KEY] [--parallel N] [--max-queue N]

OpenAI-compatible POST /v1/chat/completions (stream or not; messages, tools, max_tokens, temperature / top_k / top_p / seed),
one request at a time (the others wait); --parallel N: N at once on a model with sequence slots (serve_conc.py: Qwen3.8-Flash-Next,
Qwen4-35B-A3B, GLM-5.3-Flash, Hy4-flash), each request's output the same as alone (draft_accept_ratio 1), the others wait (--max-queue N: a 503 past N waiting). Without max_tokens a completion may take what the context leaves (/v1/models
max_model_len: --ctx less 8); a request that does not fit gets vLLM's 400 ("This model's maximum context length is ...");
--repetition-stop ends a generation that keeps repeating itself. --context-shift (off by default; a request's "context_shift"
too): a conversation that does not fit drops its earliest turns (usage.context_shift says how many) and is prefilled again from
the system prefix; its output then answers the shorter conversation. stop (strings, also across tokens) and stop_token_ids end it
with the token that completes one: the text ends before the string (a stream never shows it), finish_reason "stop",
stop_reason the string or the id. A stop string counts only in the answer: not in the reasoning, the line breaks before the
answer, a tool call, or the end token. n choices run one after the other; logprobs / top_logprobs (<= 20) give the model's own
log probabilities (before temperature); a "model" that is not one of --served-model-name's is a 404. Images (image parts as
data URLs or base64) on a model whose directory has a vision_serve.py (models/qwen4_exp, models/qwen4_moe), one request at a time; a 400 that says
why on any other model, on a checkpoint its model.json does not mark images_checked, with --parallel N above 1, and for an
http(s) URL.
response_format json_schema / json_object: the content is kept in the JSON the schema allows (json_constraint.py, which lists
the keywords taken; others are a 400), token by token from the full logits, drafts verified as usual; in thinking mode from the
end of the reasoning on. The same for vLLM's structured_outputs {choice, regex, grammar, json, json_object} (and its older
guided_choice / guided_regex / guided_grammar / guided_json) and llama.cpp's grammar / json_schema (grammar_constraint.of_request;
regex_constraint.py, grammar_constraint.py list the syntax taken). Prompts use the model's chat format (model_registry.py,
by config.json's model_type; DeepSeek-V4.1: the checkpoint's own encoding/encode_messages, chat mode; thinking: "thinking_mode"
in the body, else chat_template_kwargs {"enable_thinking", "reasoning_effort"} and reasoning_effort as vLLM takes them, else --default-chat-template-kwargs, else
none; the reasoning comes back as reasoning_content and as reasoning) and tool
calls are parsed from its completions (DeepSeek-V4.1: the DSML format); a top-level `tools` list goes on
the system message (when there is none, an empty one marked "tools_only": it carries the tools, and a chat format that
renders a system turn apart from the tools, as GLM-5.3's, renders none for it, as its template does without a system message).

Sessions: a request's "conversation_id" (or the X-Conversation-Id header; the response carries the id it used) keeps that
conversation's engine state: the next request with that id goes on from it when its prompt's tokens start with that
conversation's tokens (its prompts and answers so far, the end token after a cut answer). A request without a conversation id
(a client that resends the whole history) goes on with the kept session whose tokens its prompt's tokens start with, the
longest one (the response carries that session's id). Either way only the rest is fed, so the output is the one of
prefilling the whole prompt. Each turn also saves a checkpoint,
the state where its prompt's history ends (before the generation prompt), so a resent history whose last answer comes back
other than the model's tokens (without its reasoning, tool calls written anew, a cut answer stripped) goes on from there:
only that answer as the template renders it and the new messages are fed. Any other request starts over. Idle sessions are
saved to host memory (stbl_state_save) and the least recently used are dropped when their states and checkpoints pass
--session-budget-gib (with --session-disk-gib G, by default 16: their states and checkpoints go to disk in --state-dir instead, up to
G GiB, one at a time and before another conversation's state is loaded, and the one a conversation goes on from is read back;
0, and with --parallel N: dropped). Prefix reuse: a new conversation whose first message is a system message (with its tools) restores a
saved state of exactly that prefix (made the first time it is seen, kept across restarts in --state-dir), so only the rest is
prefilled; the state after a prefix is bit for bit the same as when prefilling the whole prompt, so is the output. A saved
state belongs to its engine build, its checkpoint's weights and config, and the engine switches (STBL_* variables) it was made
with; the snapshots another build of the same model and switches saved, which this build cannot load, are removed at start
with a line (--keep-old-prefixes: kept), and so is a snapshot of this build that does not match its checksum.

--reserve GIB (run.py): memory left to other programs beyond the engine's own headroom; by default what leaves 15 GiB free in
all (11 GiB less 4 KiB per position of ctx: 10.75 at ctx 65536); --reserve 0 gives the expert cache all it can.
--headroom replaces the engine's own headroom (--reserve adds to it); --cache-max-gib bounds the cache.
Metal keeps its default slot count unless a cache limit or long-context automatic KV sizing is requested.
Above 32K, --kv-policy auto on its own uses the engine's headroom plus the session budget.
On exit (SIGTERM / SIGINT) the server writes the expert cache manifest (the cached experts, most used first) to --state-dir;
on start it reads them back into free cache slots between requests.

POST /v1/completions: a raw text prompt (no chat encoding), a new sequence each request, stream or not.
POST /v1/responses (OpenAI Responses API; GET / DELETE /v1/responses/{id}): on the chat path (responses_api.py lists what it
takes); previous_response_id reads the conversation of a response kept in memory (--responses-store).
POST /v1/messages (Anthropic Messages API: system, messages with text / image / tool_use / tool_result blocks, tools, thinking,
tool_choice, stop_sequences, temperature / top_p / top_k, output_config format (or output_format) json_schema and effort (as
the template's level: template_effort), stream; serve's own keys as on /v1/responses: seed, min_p, penalties, DRY / XTC /
mirostat, structured outputs, ...; chat's response_format and reasoning_effort) and /v1/messages/count_tokens go through the
same chat path; chat's max_completion_tokens is the output limit when max_tokens is not given. The keys of other APIs with a
field here (stop, chat_template_kwargs, thinking_budget, parallel_tool_calls), log probabilities and n above 1 are a 400 that
says what to send (responses_api.REFUSED); a key none of
its tables knows is ignored. Decoding is greedy unless the request has a temperature
(>= 1e-5): then it samples (Sampler; top_k, top_p, seed; the response's "stbl" gives the seed used), verifying the same drafts,
and its output for a seed does not depend on them (with a library that has stbl_sample_gpu, each verified position's few
candidate tokens come from the GPU and the host picks among them by the same arithmetic: the same tokens, no full logits). "draft_accept_ratio" R (default --draft-accept-ratio, 1) below 1 also
accepts a draft whose probability is at least R times the top token's (Choice), from the full logits: faster, but the output
may then differ from the model's own (usage.lenient_tokens counts those tokens); at 1 nothing changes. Streams carry
usage only with "stream_options": {"include_usage": true}, in a last
chunk with no choices (OpenAI's rule). Requests wait for the engine first come, first served; one whose client leaves while it
waits leaves the queue. A stream starts with its first chunk, or at once when it has to wait (an error before then is an HTTP
error); while it waits for the engine or its prompt is prefilled it gets a keep-alive line (": keep-alive"; /v1/messages:
Anthropic's ping event) every --heartbeat-s without bytes. To an HTTP/1.1 client it is chunked, so one the server never ended
(its process killed) reads as broken. A stream ends with its last event, or with an error in its own format whose text leads
with the status (503 on a server shutting down: the requests in progress finish, the waiting ones get it; 500 an engine fault;
400 the request's). A client that closes its connection ends its generation at the next verify forward (stream or not).
Logit processors, each only when its key is given (gen_opts.py): logit_bias, min_tokens, bad_words, repetition_penalty,
frequency_penalty, presence_penalty, dry_* (DRY, greedy or sampled), and min_p, xtc_*, mirostat* with sampling; they take
the full-logit path, each verified position processed with the output up to it. tool_choice "required" / a named function: the reply is JSON held to the tools' schemas, returned
as tool_calls (gen_opts.forced_tools).

POST /slots/{conversation id}?action=save | restore | erase {"filename"} (llama.cpp's slot actions; save and restore need
--slot-save-path, erase only drops the conversation from memory).
Also: GET /health, GET /v1/models, GET /metrics (Prometheus text, with histograms: metrics_hist.py), POST /tokenize and /detokenize (llama.cpp's "content"
or vLLM's "prompt" / "messages"), POST /v1/stbl/drop {"conversation_id"}. With --server-dev-mode, for tests, not on a server
others can reach (without it: a 404, as any path that is not there): GET /v1/stbl/stats; POST /v1/stbl/turn {"conversation_id",
"ids", "max_tokens", "new"} feeds token ids as a turn (the same turn loop as bench_suite.py): "new" starts the conversation, without
it a conversation_id whose engine state is not there is a 404.
The port opens before the model loads: until then every endpoint answers 503 "Loading model" (as llama-server), and
"listening on" is logged once it is ready. --api-key KEY: every endpoint but /health wants "Authorization: Bearer KEY"
(or "x-api-key: KEY", as Anthropic clients send). Binds 127.0.0.1 unless --host says otherwise.
"""

import argparse
import ctypes
import errno
import hashlib
import json
import os
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from array import array
from collections import OrderedDict, deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_opts  # noqa: E402
import grammar_constraint  # noqa: E402
import json_constraint  # noqa: E402
import responses_api  # noqa: E402
import tool_calls  # noqa: E402
import session_files  # noqa: E402
import metrics_hist  # noqa: E402
import vision_mem  # noqa: E402
import vision_np  # noqa: E402
import model_registry  # noqa: E402
import run  # noqa: E402
import backends  # noqa: E402
import switches  # noqa: E402
from run import CKPT, Tok, VerifyCost, apply_reserve, before_stop, drafts_to_verify, first_run, reserve_arg, use_model  # noqa: E402

GiB = 1 << 30
LIST_MAX = gen_opts.LIST_MAX  # the most stop strings (and bad_words) a request gives: each is looked at for every token
SHAPE_ERRORS = (TypeError, AttributeError, KeyError, IndexError, OverflowError)  # a request value its reader does not take


def parse_body(body):
    """A request body's JSON, read as UTF-8 (RFC 8259), a leading byte order mark ignored: not an encoding json.loads would
    guess from the bytes. UnicodeDecodeError: not UTF-8; ValueError: not JSON."""
    return json.loads(body.decode("utf-8-sig") if body else "{}")


# What a request may take of the host memory, which is the engine's too (one pool), judged when it comes.
MEM_ALWAYS = 512 << 20  # a request that takes less is taken whatever is free
BODY_LEAST = 256 << 20  # the body limit does not fall below this for a short --ctx, only for want of memory
JSON_ESCAPE = 6         # the most bytes JSON writes a character's byte in (\u0061)
BODY_BYTES = 3          # memory a byte of a body: the bytes, their text, the strings parsed (measured on a DGX Spark: 3.0)
ELEM_BYTES = 128        # memory a JSON element parsed, at most (test_serve.py's body group measures it: lists, objects, short strings)


def mem_left():
    """The bytes a request may take now: MemAvailable less the line under which the machine is about to run out
    (vision_mem.GUARD), MEM_ALWAYS at least; None where there is no /proc/meminfo (no bound)."""
    a = vision_mem.AVAILABLE()
    return None if a is None else max(a - vision_mem.GUARD, MEM_ALWAYS)


def json_over(texts):
    """The memory parsing these JSON texts (str or bytes) takes when that is more than mem_left(), else 0. Elements are counted by
    the characters that open or part them, those inside strings too: never too few, at the speed of a search."""
    left, n = mem_left(), sum(map(len, texts))
    if left is None or (2 + ELEM_BYTES) * n <= left:
        return 0
    need = 2 * n + ELEM_BYTES * sum(t.count(c if isinstance(t, str) else c.encode()) for t in texts for c in "[{,:")
    return need if need > left else 0


def is_loopback(host):
    """Whether host is a loopback IP address (127.0.0.0/8, ::1)."""
    import ipaddress
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def is_ip(host):
    """Whether host is an IP address. A Host that names an address cannot be a DNS rebinding: the browser that sends it
    connects to that address."""
    import ipaddress
    try:
        return bool(ipaddress.ip_address(host.strip("[]")))
    except ValueError:
        return False


MEDIA_TYPES = ("image", "image_url", "input_image", "video", "video_url", "audio", "audio_url", "input_audio")


def close_images(eng):
    """the engine's images given back before its stbl_close (serve's exit, the terminal's end): its vision module's Images.close
    (the image set dropped, the vision tower closed) where it has one, else Images.drop; nothing when no image came"""
    vis = getattr(eng, "vis", None)
    if vis is not None:
        getattr(vis, "close", vis.drop)()


def image_load_env(ckpt, parallel=1):
    """The environment a model wants set before its load when this server takes images on it (one request at a time: --parallel 1
    and model_registry.images_refused None): its vision_serve.py's load_env(ckpt), a dict of names to strings ({} for a model
    whose vision_serve.py has none, and for any other server)."""
    if parallel > 1 or model_registry.images_refused(ckpt) is not None:
        return {}
    fn = getattr(model_registry.vision_module(ckpt), "load_env", None)
    return dict(fn(ckpt)) if fn else {}


def set_prefill(choice, ckpt):
    """--prefill's STBL_PF_FAST (core/pf_fast.cu), set before the load of ckpt; without --prefill (None) the environment's stays. fast:
    12, every part, on DeepSeek-V4.1; 2 on another model and with a second machine (a split prefill takes modes 0 to 2). 12 leaves
    the arena for converted weights empty: it gets 0.05 GiB, not the engine's default of 2, unless STBL_PF_FAST_GIB is set."""
    if choice == "exact":
        os.environ["STBL_PF_FAST"] = "0"
    elif choice == "fast":
        full = model_registry.model_type(ckpt) == "deepseek_v41" and not os.environ.get("STBL_CLUSTER_WORKER")
        os.environ["STBL_PF_FAST"] = "12" if full else "2"
        if full:
            os.environ.setdefault("STBL_PF_FAST_GIB", "0.05")


def media_parts(msgs):
    """The types of the image, video and audio parts in the messages' content lists (a part of such a type, or one with an image /
    image_url key as the chat templates test), in order."""
    return [p.get("type") or ("image" if "image" in p else "image_url") for m in msgs if isinstance(m, dict)
            and isinstance(m.get("content"), (list, tuple)) for p in m["content"]
            if isinstance(p, dict) and (p.get("type") in MEDIA_TYPES or "image" in p or "image_url" in p)]


def check_calls(msgs):
    """A ValueError (400) for an assistant tool call whose id, type or function name is not a string (OpenAI's types), and for calls
    whose arguments, JSON texts the chat formats parse again, take more memory parsed than is left now."""
    args = []
    for i, m in enumerate(msgs):
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        for j, t in enumerate(calls if isinstance(calls, list) else []):
            t = t if isinstance(t, dict) else {}
            f = t.get("function") if isinstance(t.get("function"), dict) else {}
            for k, v in (("id", t.get("id")), ("type", t.get("type")), ("function.name", f.get("name"))):
                if v is not None and not isinstance(v, str):
                    raise ValueError(f"messages[{i}].tool_calls[{j}].{k}: expected a string, got {type(v).__name__}")
            if isinstance(f.get("arguments"), str):
                args.append(f["arguments"])
    if need := json_over(args):
        raise ValueError(f"the tool calls' arguments take about {need / GiB:.2f} GiB of memory parsed, {mem_left() / GiB:.2f} GiB may be "
                         "taken now; a larger --reserve leaves more")


MODEL = os.path.basename(CKPT.rstrip("/"))
NAMES = None  # --served-model-name's names (a request may give any as "model"; /v1/models lists each); None: MODEL alone


def names():
    return NAMES or [MODEL]


def served_name(req):
    """The model name a response carries: the request's when it is one of the served names, else the first."""
    return req.get("model") if req.get("model") in names() else names()[0]


class Session:
    """A conversation's sequence: hist, every token it holds (those in the engine, then `pending`, the tokens fed with the next
    turn: the last generated one, and the end token after a cut turn); state, its saved engine state while another session has
    the engine (None while it has it, or before it starts); msgs / tools / think: the request it last answered; ckpt: the saved
    state at the end of its last prompt's history (before the generation prompt), of the tokens ckpt_ids (None: none); marks
    (--message-checkpoints): saved states at earlier message boundaries, [(tokens, state, imgs)] shortest first. imgs /
    ckpt_imgs (and a mark's imgs): the images among hist / ckpt_ids (a mark's tokens), spans (slot, n, key, grid) in slot order
    (vision_serve.py). disk, ckpt_disk: (path, bytes) of its state and of its checkpoint on disk (--session-disk-gib; state, ckpt
    None then), else None. ckpt_shared: ckpt may be another Session's too (Engine.lose): not to be written over."""

    def __init__(self, sid):
        self.sid, self.msgs, self.tools, self.think = sid, None, None, "chat"
        self.pending, self.state, self.turns, self.hist = [], None, 0, array("i")
        self.ckpt, self.ckpt_ids, self.marks = None, array("i"), []
        self.imgs, self.ckpt_imgs = [], []
        self.disk = self.ckpt_disk = None
        self.ckpt_shared = False
        self.prefix_s = 0.0  # the seconds Engine.start fed its system prompt in (a new prefix snapshot)
        self.ckpt_wait = 0.0  # of the last turn's checkpoint_s, the wait for other requests (Engine.waited)

    def saved(self):
        """Whether a state of it is kept outside the engine: in memory, on disk or at a checkpoint."""
        return self.state is not None or self.disk is not None or self.ckpt is not None or self.ckpt_disk is not None or bool(self.marks)


class Sessions:
    """The conversations and the prefix snapshots kept in host memory between requests, least recently used first, within
    `budget` bytes of saved states (and at most max_prefixes snapshots). Plain data: it does no locking and calls no engine
    function; the Engine uses it inside Engine.exclusive()."""

    def __init__(self, budget, max_prefixes, spill=None, tiered_kv=False):
        self.items = OrderedDict()     # id -> Session
        self.prefixes = OrderedDict()  # key -> saved state of a system prompt prefix
        self.budget, self.max_prefixes = budget, max_prefixes
        self.spill = spill             # session_files.Spill (--session-disk-gib), or None: past the budget a session is dropped
        self.tiered_kv = tiered_kv

    def get(self, sid):
        return self.items.get(sid)

    def put(self, sess):
        old = self.items.get(sess.sid)
        if self.spill and old is not None and old is not sess:
            self.spill.forget(old)
        self.items[sess.sid] = sess
        self.items.move_to_end(sess.sid)
        return sess

    def pop(self, sid):
        s = self.items.pop(sid, None)
        if self.spill and s is not None:
            self.spill.forget(s)
        return s

    def by_tokens(self, ids, among=None, imgs=()):
        """(session, at_checkpoint) for the longest prefix of ids (a prompt that repeats a conversation so far, as clients
        that resend the whole history send it) among the sessions' tokens (at_checkpoint False), their checkpoints' (True) and
        their message checkpoints' (the mark: (tokens, state, imgs)); (None, False) for none. among: only these sessions. imgs:
        the prompt's image spans; a prefix matches only with the same images in it (one picture's placeholders are the same ids
        as another's of its size)."""
        ids, best, n_best, at = array("i", ids), None, -1, False
        same = lambda have, n: have == [x for x in imgs if x[0] < n]  # noqa: E731
        for s in self.items.values() if among is None else among:
            n = len(s.hist)
            if s.pending and n_best < n <= len(ids) and ids[:n] == s.hist and same(s.imgs, n):
                best, n_best, at = s, n, False
            n = len(s.ckpt_ids)
            if (s.ckpt is not None or s.ckpt_disk) and n_best < n < len(ids) and ids[:n] == s.ckpt_ids and same(s.ckpt_imgs, n):
                best, n_best, at = s, n, True
            for mk in s.marks:
                n = len(mk[0])
                if n_best < n < len(ids) and ids[:n] == mk[0] and same(mk[2], n):
                    best, n_best, at = s, n, mk
        return best, at

    def stored_bytes(self):  # (each state read once: with --parallel another request can let go of it meanwhile)
        return (sum(b.nbytes for s in self.items.values() if (b := s.state) is not None)
                + sum(b.nbytes for s in self.items.values() if (b := s.ckpt) is not None) + sum(p.nbytes for p in self.prefixes.values())
                + sum(mk[1].nbytes for s in self.items.values() for mk in s.marks))

    def disk_room(self, need, keep, state, writing):
        """Discard checkpoints first, then LRU sessions for a full state. Never evict the switch destination."""
        dropped = 0
        if self.tiered_kv and self.spill.used + need > self.spill.budget:
            # A snapshot that cannot fit even after eviction must not flush the rest of the cache.
            reclaim = sum(s.ckpt_disk[1] for s in self.items.values() if s is not keep and s.ckpt_disk)
            if state:
                reclaim += sum(s.disk[1] for s in self.items.values() if s is not keep and s.disk)
            if self.spill.used + need > self.spill.budget + reclaim:
                return 0
        while self.spill.used + need > self.spill.budget:
            far = next((s for s in self.items.values() if s.ckpt_disk and s is not keep), None)
            if far is not None:
                self.spill.forget(far, ("ckpt_disk",))
                if self.tiered_kv and far is not writing and not far.turns and not far.saved():
                    # lose() can leave just a checkpoint under the original conversation id.
                    self.pop(far.sid)
                    dropped += 1
                continue
            far = next((s for s in self.items.values() if s.disk and s is not keep), None) if state else None
            if far is None:
                break
            self.pop(far.sid)
            dropped += 1
        return dropped

    def to_disk(self, old, keep, room):
        """old's checkpoint, then its state, from memory to disk, each let go before the next (one that cannot be kept there: the
        checkpoint is lost, with the state the session). Past the disk budget the other checkpoints go first, then, for a state, the
        least recently used sessions; never keep's. room: bytes of old's state still to be saved. Returns how many sessions it
        dropped."""
        dropped = 0
        for k, at in (("ckpt", "ckpt_disk"), ("state", "disk")):
            if getattr(old, k) is None:
                continue
            self.spill.forget(old, (at,))  # (never two files of one)
            need = getattr(old, k).nbytes + (0 if k == "state" else room if old.state is None else old.state.nbytes)
            dropped += self.disk_room(need, keep, k == "state", old)
            if self.spill.used + need <= self.spill.budget:
                if self.tiered_kv:
                    try:
                        image = getattr(old, k)
                        setattr(old, at, self.spill.put_mapped(image.nbytes, lambda buf, image=image: buf.write(image)))
                    except (OSError, MemoryError, OverflowError, ValueError) as e:
                        log(f"{old.sid}: {k} not saved to disk ({e}), will prefill from history")
                else:
                    setattr(old, at, self.spill.put(getattr(old, k)))
            elif self.tiered_kv:
                log(f"{old.sid}: {k} does not fit --session-disk-gib, will prefill from history")
            setattr(old, k, None)
            if k == "state" and not old.disk:
                self.pop(old.sid)
                dropped += 1
        return dropped

    def trim(self, keep, room=0):
        """Drops the least recently used snapshots past max_prefixes; then, past the budget: message checkpoints (all of the least
        recently used session's that has any, `keep`'s last, its earliest first), then sessions (never `keep`) and snapshots;
        returns how many sessions it dropped. room: bytes about to come (> 0: only the other sessions make way for them) or to go."""
        dropped = 0
        while len(self.prefixes) > self.max_prefixes:
            self.prefixes.popitem(last=False)
        while self.stored_bytes() + room > self.budget:
            mk = next((s for s in self.items.values() if s.marks and s is not keep), None)
            if mk is not None:
                mk.marks = []
                continue
            if keep is not None and keep.marks and room <= 0:
                keep.marks.pop(0)
                continue
            if self.spill:  # the least recently used session holding memory goes to disk
                old = next((s for s in self.items.values() if s is not keep and (s.state is not None or s.ckpt is not None)), None)
                if old is not None:
                    dropped += self.to_disk(old, keep, room)
                    continue
            else:
                old = next((s for s in self.items.values() if s is not keep), None)
            if old is not None:
                self.pop(old.sid)
                dropped += 1
            elif self.prefixes and room <= 0:
                self.prefixes.popitem(last=False)
            else:
                break
        return dropped


class Sampler:
    """Sampling at temperature T (then top_k, then top_p, in vLLM's order) by the Gumbel-max trick: the token at position t is
    argmax_v (logits_v / T + g_v) over the kept tokens, g_v = -ln(-ln u_v) with u drawn by Philox from (seed, choice) at counter
    t. g depends on the position alone, not on how many positions the verify forward had, so a draft is accepted exactly when
    it is the token sampling one position at a time would give: the output is a sample of the model's distribution, the same
    for one seed whatever the drafts were."""
    EPS = 1e-5  # below it, greedy (vLLM's _SAMPLING_EPS)

    def __init__(self, temperature, top_k=None, top_p=None, seed=None, choice=0, min_p=0.0, xtc=(0.0, 0.1), miro=None):
        self.T, self.k, self.p = float(temperature), int(top_k or 0), float(1.0 if top_p is None else top_p)
        self.seed = int.from_bytes(os.urandom(8), "little") if seed is None else int(seed) % 2**64
        self.choice, self.min_p = choice, float(min_p or 0.0)  # min_p: kept() drops tokens below min_p times the top probability
        self.xtc_p, self.xtc_t = float(xtc[0]), float(xtc[1])  # XTC (kept(), with the position): probability, threshold
        self.miro = miro                                      # mirostat (mode 1 / 2, tau, eta): miro_keep(); None: off
        self.mu = 2.0 * miro[1] if miro else None             # its state: the surprise bound, 2 tau at the start

    @staticmethod
    def of(req, choice=0):
        """The request's sampler, or None for greedy (no temperature, or one below EPS). ValueError on a bad value."""
        T, k, p, seed = req.get("temperature"), req.get("top_k"), req.get("top_p"), req.get("seed")
        for name, v in (("temperature", T), ("top_p", p)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not -1e300 < v < 1e300):  # (NaN, infinities, ints past a float)
                raise ValueError(f"{name} must be a number, got {v!r}")
        if T is not None and T < 0:
            raise ValueError(f"temperature must be non-negative, got {T}.")
        if p is not None and not 0 < p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {p}.")
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < -1):
            raise ValueError(f"top_k must be -1 (disable), or at least 1, got {k}.")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        mp = req.get("min_p")
        if mp is not None and (isinstance(mp, bool) or not isinstance(mp, (int, float)) or not 0 <= mp <= 1):
            raise ValueError(f"min_p must be in [0, 1], got {mp!r}")
        num = {}
        for name, lo, hi, dflt in (("xtc_probability", 0, 1, 0.0), ("xtc_threshold", 0, 1, 0.1), ("mirostat_tau", 0, None, 5.0),
                                   ("mirostat_eta", 0, None, 0.1)):
            v = req.get(name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= (hi if hi is not None else v)
                                  or (hi is None and v <= 0)):
                raise ValueError(f"{name} must be a number in [{lo}, {hi}], got {v!r}" if hi is not None else f"{name} must be > 0, got {v!r}")
            num[name] = float(dflt if v is None else v)
        mi = req.get("mirostat")
        if mi is not None and (isinstance(mi, bool) or mi not in (0, 1, 2)):
            raise ValueError(f"mirostat must be 0 (off), 1 or 2, got {mi!r}")
        if mi and (k not in (None, -1, 0) or (p is not None and p < 1) or mp or num["xtc_probability"]):
            raise ValueError("mirostat does not go with top_k, top_p, min_p or xtc_probability (it truncates the distribution itself; "
                             "one set by --override-generation-config counts too: give it in the request as 0, or top_p 1)")
        if T is None or T < Sampler.EPS:
            return None
        return Sampler(T, None if k in (None, -1, 0) else k, p, seed, choice, mp, (num["xtc_probability"], num["xtc_threshold"]),
                       (int(mi), num["mirostat_tau"], num["mirostat_eta"]) if mi else None)

    def noise(self, t, n):
        bg = np.random.Philox(key=np.array([self.seed, self.choice], np.uint64), counter=np.array([0, t, 0, 0], np.uint64))
        with np.errstate(divide="ignore"):
            return -np.log(-np.log(np.random.Generator(bg).random(n)))

    def kept(self, x, t=None):
        """The indices of x (logits / T) that top_k, top_p, min_p and (at position t) XTC keep, or None for all."""
        idx = None
        if self.k and self.k < len(x):
            idx = np.nonzero(x >= np.partition(x, len(x) - self.k)[len(x) - self.k])[0]
        if self.p < 1:
            cand = np.arange(len(x)) if idx is None else idx
            order = cand[np.argsort(x[cand], kind="stable")]  # ascending, as vLLM's apply_top_k_top_p
            pr = np.exp(x[order] - x[order[-1]])
            cum = np.cumsum(pr / pr.sum())
            drop = cum <= 1 - self.p
            drop[-1] = False
            idx = order[~drop]
        if self.min_p > 0:  # min_p (after temperature, top_k, top_p): at least min_p times the top probability
            keep = x >= x.max() + np.log(self.min_p)
            idx = np.nonzero(keep)[0] if idx is None else idx[keep[idx]]
        if self.xtc_p > 0 and t is not None and self.xtc_draw(t) < self.xtc_p:  # XTC, after the truncations (its authors' order)
            cand = np.arange(len(x)) if idx is None else idx
            pr = np.exp(x[cand] - x[cand].max())
            pr /= pr.sum()
            hi = pr >= self.xtc_t
            if hi.sum() >= 2:  # all of the tokens at or above the threshold but the least probable of them go
                above = cand[hi]
                last = above[np.lexsort((-above, pr[hi]))[0]]  # the least probable; a tie: the highest id
                idx = cand[~hi | (cand == last)]
        return idx

    def xtc_draw(self, t):
        """XTC's uniform for position t: Philox from (seed, choice) at counter (1, t), apart from the tokens' noise (0, t)."""
        bg = np.random.Philox(key=np.array([self.seed, self.choice], np.uint64), counter=np.array([1, t, 0, 0], np.uint64))
        return float(np.random.Generator(bg).random())

    def miro_keep(self, logits, mu):
        """(kept token ids, their log probabilities renormalized over them) of mirostat at surprise bound mu: mode 2 keeps the
        tokens whose surprise -log2 p is at most mu (the top one at least); mode 1 (Basu et al. 2021, Algorithm 1) estimates the
        Zipf exponent s from the top m = 100 probabilities and keeps the top k = (e 2^mu / (1 - N^-e))^(1/s), e = s - 1."""
        x = logits.astype(np.float64) / self.T
        lp = x - (x.max() + np.log(np.exp(x - x.max()).sum()))
        if self.miro[0] == 2:
            keep = np.nonzero(-lp / np.log(2) <= mu)[0]
            if not len(keep):
                keep = np.array([int(np.argmax(lp))])
        else:
            order = np.argsort(-lp, kind="stable")
            top = lp[order[:100]]
            i = np.arange(1, len(top))
            ti, bi = np.log((i + 1) / i), top[:-1] - top[1:]
            s_hat = float((ti * bi).sum() / (ti * ti).sum()) if len(i) else 1.0
            e, N = s_hat - 1, len(lp)
            try:
                kk = (e * 2.0 ** mu / (1 - N ** -e)) ** (1 / s_hat) if e != 0 else N
            except (OverflowError, ZeroDivisionError):
                kk = N
            kk = int(min(max(kk, 1), N)) if np.isfinite(kk) else N
            keep = order[:kk]
        sub = lp[keep]
        return keep, sub - (sub.max() + np.log(np.exp(sub - sub.max()).sum()))

    def miro_pick(self, logits, t, mu):
        """Mirostat's token at position t at bound mu: Gumbel-max over the kept tokens (the same noise as any sampling)."""
        keep, _ = self.miro_keep(logits, mu)
        x = logits[keep].astype(np.float64) / self.T
        return int(keep[np.argmax(x + self.gumbel(self.uniforms(t, len(logits))[keep]))])

    def miro_next(self, logits, tok, mu):
        """The bound after token tok at bound mu: mu - eta (surprise of tok - tau), its surprise -log2 of its probability among the
        kept tokens (renormalized, as llama.cpp computes it, from memory)."""
        keep, lpk = self.miro_keep(logits, mu)
        j = np.nonzero(keep == tok)[0]
        s = -float(lpk[j[0]]) / np.log(2) if len(j) else float("inf")
        return mu - self.miro[2] * (min(s, 1e6) - self.miro[1])

    def pick(self, logits, t):
        """The token at position t from the logits that chose it (pick_all's token, computed on the tokens that can win)."""
        if self.miro:
            return self.miro_pick(logits, t, self.mu)
        if (self.p < 1 and not self.k) or self.min_p > 0 or self.xtc_p > 0:
            return self.pick_all(logits, t)  # top_p over the whole vocabulary (its sort needs every token), min_p: every token
        u = self.uniforms(t, len(logits))
        if self.k:  # the top_k set (then top_p inside it), as kept() makes it: its scores only
            idx = self.kept_k(logits)
            x = logits[idx].astype(np.float64) / self.T
            return int(idx[np.argmax(x + self.gumbel(u[idx]))])
        # temperature alone: a token v beats the best one's score B only if x_v + g_v >= B. Near ones (x_v >= B - D) are scored;
        # a far one would need g_v > D, i.e. u_v > exp(-exp(-D)): those few are scored too, the rest cannot win.
        j = int(np.argmax(logits))
        B = float(np.float64(logits[j]) / self.T + self.gumbel(u[j:j + 1])[0])
        thr = np.float32((B - self.D) * self.T)
        thr = np.nextafter(thr - abs(thr) * np.float32(1e-6), np.float32(-np.inf))  # a float32 bound below, never above
        mask = (logits >= thr) | (u > self.U_FAR)
        mask[j] = True  # the best one itself (out of the window when its own noise is above D)
        cand = np.flatnonzero(mask)
        x = logits[cand].astype(np.float64) / self.T
        return int(cand[np.argmax(x + self.gumbel(u[cand]))])

    D = 12.0  # far: more than D below the best score (a far token wins only with noise above D: u above U_FAR)
    U_FAR = float(np.exp(-np.exp(-(D - 1e-6))))  # a little below exp(-exp(-D)): compared as computed, it never misses one

    def uniforms(self, t, n):
        bg = np.random.Philox(key=np.array([self.seed, self.choice], np.uint64), counter=np.array([0, t, 0, 0], np.uint64))
        return np.random.Generator(bg).random(n)

    @staticmethod
    def gumbel(u):
        with np.errstate(divide="ignore"):
            return -np.log(-np.log(u))

    def kept_k(self, logits):
        """kept(logits / T) for top_k (and top_p inside it), found among the top logits first (division by T keeps the order and
        the ties, so the k-th largest is the same token set)."""
        n, k = len(logits), self.k
        if k >= n:
            return self.kept(logits.astype(np.float64) / self.T)
        top = np.partition(logits, n - k)[n - k] if n <= 4 * k else None
        if top is None:
            m, d = logits.max(), np.float32(1.0)
            while True:  # a window under the max holding at least k tokens, then the k-th largest within it
                w = logits[logits >= m - d]
                if len(w) >= k or not np.isfinite(m - d):
                    break
                d *= 4
            top = np.partition(w, len(w) - k)[len(w) - k] if len(w) >= k else np.partition(logits, n - k)[n - k]
        idx = np.nonzero(logits >= top)[0]
        if self.p < 1:  # top_p inside the top_k set: kept()'s own arithmetic on the same set, in the same order
            order = idx[np.argsort(logits[idx].astype(np.float64) / self.T, kind="stable")]
            xo = logits[order].astype(np.float64) / self.T
            pr = np.exp(xo - xo[-1])
            cum = np.cumsum(pr / pr.sum())
            drop = cum <= 1 - self.p
            drop[-1] = False
            idx = order[~drop]
        return idx

    def pick_from(self, tok, y, u):
        """pick's token from a set of tokens that holds every token it can give (stbl_sample_gpu): tok (any order), their logits y
        (float32) and their uniforms u; the same arithmetic on the set in ascending token order as pick / kept_k on the full
        logits."""
        o = np.argsort(tok, kind="stable")
        tok, y, u = tok[o], y[o], u[o]
        if not self.k:
            return int(tok[np.argmax(y.astype(np.float64) / self.T + self.gumbel(u))])
        top = np.partition(y, len(y) - self.k)[len(y) - self.k]
        idx = np.nonzero(y >= top)[0]
        if self.p < 1:  # kept_k's top_p, on the same values in the same order
            order = idx[np.argsort(y[idx].astype(np.float64) / self.T, kind="stable")]
            xo = y[order].astype(np.float64) / self.T
            pr = np.exp(xo - xo[-1])
            cum = np.cumsum(pr / pr.sum())
            drop = cum <= 1 - self.p
            drop[-1] = False
            idx = order[~drop]
        x = y[idx].astype(np.float64) / self.T
        return int(tok[idx][np.argmax(x + self.gumbel(u[idx]))])

    def pick_all(self, logits, t):
        """Every token scored: argmax over the kept tokens of logits / T + noise (the definition)."""
        x = logits.astype(np.float64) / self.T
        g = self.noise(t, len(x))
        idx = self.kept(x, t)
        if idx is None:
            return int(np.argmax(x + g))
        return int(idx[np.argmax(x[idx] + g[idx])])


class TopRow:
    """A verify row as the lenient rule reads it (Choice.loose): its top logit (max()) and the logits of a few tokens."""

    def __init__(self, top):
        self.top, self.v = np.float32(top), {}

    def max(self):
        return self.top

    def __getitem__(self, t):
        return self.v[t]


ANY = object()  # a Constraint's state from which any token is allowed (a tool call was opened)


class Constraint:
    """A response_format's Grammar (json_constraint.py) over tokens: allowed(state, t), next(state, t). The state is None
    while the model reasons (thinking mode: the grammar starts after the end-of-thinking token, as vLLM's reasoning parser
    has it); `state` is the one after the tokens kept so far.
    opens (the string the model's tool calls open with; None: no tools): the reply is the grammar's, or it opens with this string
    and is free from there on (where the model picks that string by itself: Choice.pick). While it may still open so, the state is
    (the grammar's, the text so far); `begin`: the first one. Where the tokenizer has the string as one token, only that token
    opens a call: a reply that begins with another tag is held to the grammar from its "<" on."""

    def __init__(self, grammar, tok, eos_ids, think_end=None, opens=None):
        self.g, self.tok, self.eos, self.think_end, self.opens = grammar, tok, eos_ids, think_end, opens and opens.encode()
        self.whole = bool(opens) and len(tok.encode(opens.lstrip(), add_special_tokens=False)) == 1
        self.begin = (grammar.start, b"") if opens else grammar.start
        self.state = None if think_end is not None else self.begin
        self.bytes = {}

    def tb(self, t):
        if t not in self.bytes:
            self.bytes[t] = json_constraint.token_bytes(self.tok, t)
        return self.bytes[t]

    def opening(self, state, t):
        """The state after token t from one where the reply may still open a tool call (falsy: t is not allowed)."""
        b = self.tb(t)
        js, text = b and state[0] and self.g.advance(state[0], b), state[1] + (self.tok.decode([t]).encode() if b is None else b)
        rest, mark = text.lstrip(), self.opens.lstrip()
        if not rest:
            return (js, text) if js or self.opens.startswith(text) else None
        if text[:-len(rest)].endswith(self.opens[:-len(mark)]):  # (the line breaks the string begins with)
            if rest.startswith(mark):
                return ANY
            if mark.startswith(rest) and not self.whole:
                return None, text
        return js

    def allowed(self, state, t):
        if state is None or state is ANY:
            return True
        if isinstance(state, tuple):
            return t not in self.eos and bool(self.opening(state, t))
        if t in self.eos:
            return self.g.done(state)
        b = self.tb(t)
        return bool(b) and bool(self.g.advance(state, b))

    def next(self, state, t):
        if state is None:
            return self.begin if t == self.think_end else None
        if state is ANY or t in self.eos:
            return state
        return self.opening(state, t) if isinstance(state, tuple) else self.g.advance(state, self.tb(t))


class Choice:
    """How a request that is not plain greedy picks its tokens, from the full logits of each position: by its sampler (None:
    the engine's greedy token), among what its Constraint allows (cons; None: anything). round() picks the tokens of one
    verify forward: the chain [token, drafts] at positions p + 1 ..., the leaf's column at the position of its depth (with a
    constraint, each row from the grammar state after the drafts before it, as far as they are accepted). logprobs (k, or None
    for none): took() records, for each token kept, its log probability under the model's own distribution (the logits
    before temperature, truncation and the constraint, as vLLM's default) and the k most likely.
    ratio (draft_accept_ratio below 1; None: off): where a round would reject (the token picked is neither the draft nor the
    leaf there), the draft, else the leaf, is taken instead when its logit is at least the row's top logit + ln(ratio) (its
    probability at least ratio times the top token's, under the model's own distribution), it is not an end token (eos), and
    top_k / top_p keep it and the constraint allows it; `lenient` counts the tokens kept that way. The rows after it were
    computed with it in their context, so the chain goes on. The output is then no longer the model's own."""

    def __init__(self, sampler=None, logprobs=None, cons=None, ratio=None, eos=(), proc=None):
        self.s, self.k, self.cons, self.lp, self.buf, self.g = sampler, logprobs, cons, [], None, None
        self.r, self.eos, self.loose_rows, self.lenient = ratio, frozenset(eos), set(), 0
        self.ln_r = float(np.log(ratio)) if ratio else 0.0
        self.gpu = [0, 0, 0, 0]  # Engine.step_gpu: rounds, rounds that took the full head, rows valued exactly, candidates
        # proc (gen_opts.LogitProc): each row's logits processed with the output up to it (out: the turn's tokens so far, set by
        # the turn) before anything else reads them; raw: the rows as the model gave them (logprobs report those)
        self.proc, self.out, self.raw = proc, [], None

    def processed(self, buf, prefixes, nx):
        """(rows, greedy tokens) after proc: buf's rows as they are without one."""
        if self.proc is None:
            return buf, nx
        rows = np.stack([self.proc.apply(buf[q], pre) for q, pre in enumerate(prefixes)])
        return rows, [int(np.argmax(r)) for r in rows]

    def pick(self, logits, t, greedy, state=None):
        if self.cons is None or state is None or state is ANY:
            return self.s.pick(logits, t) if self.s else greedy
        ok = lambda x: self.cons.allowed(state, x)  # noqa: E731
        if isinstance(state, tuple):  # a tool call may open here: when it is what is picked freely, else the grammar's token
            if ok(own := self.s.pick(logits, t) if self.s else greedy):
                return own
            state = state[0] or state
        if self.s is None:  # greedy among the allowed: the engine's token when allowed, else the next best allowed
            if ok(greedy):
                return greedy
            score, first = logits.astype(np.float64), None
        else:  # Gumbel-max among the allowed (exact for temperature alone); top_k / top_p kept set first
            x = logits.astype(np.float64) / self.s.T
            score, first = x + self.s.noise(t, len(x)), self.s.kept(x, t)
        if hasattr(self.cons.g, "token_mask"):  # regex / grammar: every allowed token at once (token_mask.py), the same pick
            m = self.cons.g.token_mask(state, self.cons.tok, len(score), self.cons.eos)
            for c in ((first[m[first]],) if first is not None else ()) + (np.flatnonzero(m),):
                if c.size:
                    return int(c[np.argmax(score[c])])
            return min(self.cons.eos)
        if first is not None:
            for c in first[np.argsort(-score[first], kind="stable")]:
                if ok(int(c)):
                    return int(c)
        top = np.argpartition(-score, 64)[:64]
        for order in (top[np.argsort(-score[top], kind="stable")], np.argsort(-score, kind="stable")):
            for c in order:
                if ok(int(c)):
                    return int(c)
        return min(self.cons.eos)  # nothing allowed: end

    def first(self, logits, t, greedy):
        self.raw = logits[None, :]
        rows, gr = self.processed(self.raw, [[]], [greedy])
        tok = self.pick(rows[0], t, gr[0], self.cons.state if self.cons else None)
        self.buf, self.g, self.loose_rows = rows, [tok], set()
        self.took([0])
        return tok

    def loose(self, row, t, state):
        """Whether token t may be taken leniently at this row (ratio's rule)."""
        if t in self.eos or float(row[t]) < float(row.max()) + self.ln_r:
            return False
        if self.s is not None:
            idx = self.s.kept(row.astype(np.float64) / self.s.T)
            if idx is not None and t not in idx:
                return False
        return self.cons is None or self.cons.allowed(state, t)

    def loosen(self, buf, g, toks, q, n_d, leaf, depth, state=None):
        """With ratio: row q's draft (else the leaf at its depth) in place of a rejection; True when one is taken."""
        lt = toks[n_d + 1] if leaf and q == depth - 1 else None
        if g[q] in (toks[q + 1], lt):
            return False
        for c in (toks[q + 1], lt):
            if c is not None and self.loose(buf[q], c, state):
                g[q] = c
                self.loose_rows.add(q)
                return True
        return False

    def round(self, buf, toks, n_d, leaf, depth, p, nx):
        self.loose_rows, self.raw = set(), buf
        if self.proc is not None:  # row q follows the output and the drafts before it; the leaf's row its depth's drafts and the leaf
            pre = [self.out + list(toks[1:q + 1]) for q in range(n_d + 1)]
            buf, nx = self.processed(buf, pre + ([self.out + list(toks[1:depth]) + [toks[n_d + 1]]] if leaf else []), nx)
        if self.s is not None and self.s.miro:  # mirostat: row q's bound follows the tokens before it (the drafts accepted so far)
            s, mu, mus, g = self.s, self.s.mu, [], []
            for q in range(n_d + 1):
                mus.append(mu)
                g.append(s.miro_pick(buf[q], p + q + 1, mu))
                if q == n_d or toks[q + 1] != g[q]:
                    break
                mu = s.miro_next(buf[q], g[q], mu)
            k = len(g) - 1
            g += [-1] * (n_d + 1 - len(g))
            if leaf:
                lt = toks[n_d + 1]
                g.append(s.miro_pick(buf[n_d + 1], p + depth + 1, s.miro_next(buf[k], lt, mus[k])) if k == depth - 1 and g[k] == lt else -1)
            self.buf, self.g = buf, g
            return g
        if self.cons is None:
            g = [self.pick(buf[q], p + q + 1, nx[q]) for q in range(n_d + 1)]
            g += [self.pick(buf[n_d + 1], p + depth + 1, nx[n_d + 1])] if leaf else []
            if self.r:
                for q in range(n_d):
                    if g[q] != toks[q + 1] and not self.loosen(buf, g, toks, q, n_d, leaf, depth):
                        break
        else:
            st, states, g = self.cons.state, [], []
            for q in range(n_d + 1):
                states.append(st)
                g.append(self.pick(buf[q], p + q + 1, nx[q], st))
                if self.r and q < n_d:
                    self.loosen(buf, g, toks, q, n_d, leaf, depth, st)
                if q == n_d or toks[q + 1] != g[q]:
                    break
                st = self.cons.next(st, g[q])
            k = len(g) - 1
            g += [-1] * (n_d + 1 - len(g))  # rows past the first rejected draft: not used
            if leaf:
                lt = toks[n_d + 1]
                g.append(self.pick(buf[n_d + 1], p + depth + 1, nx[n_d + 1], self.cons.next(states[k], lt))
                         if k == depth - 1 and g[k] == lt else -1)
        self.buf, self.g = buf, g
        return g

    def took(self, rows):
        """The rows of the last round whose tokens were kept, in order."""
        for r in rows:
            self.lenient += r in self.loose_rows
            if self.k is not None:
                self.record((self.raw if self.raw is not None else self.buf)[r], self.g[r])
            if self.cons is not None:
                self.cons.state = self.cons.next(self.cons.state, self.g[r])
            if self.s is not None and self.s.miro:
                self.s.mu = self.s.miro_next(self.buf[r], self.g[r], self.s.mu)

    def record(self, logits, tok):
        x = logits.astype(np.float64)
        m = x.max()
        lse = m + np.log(np.exp(x - m).sum())
        top = np.argpartition(-x, self.k)[:self.k] if 0 < self.k < len(x) else np.arange(len(x)) if self.k else []
        top = sorted(top, key=lambda i: -x[i])
        self.lp.append((tok, float(x[tok] - lse), [(int(i), float(x[i] - lse)) for i in top]))


class QueueLeft(Exception):
    """A request left the queue before its turn: its client went away (gone), or the server is closing."""

    def __init__(self, gone):
        super().__init__("the client left" if gone else "the server is closing")
        self.gone = gone


class PrefillStopped(Exception):
    """A prefill fed in pieces stopped between two of them (the turn's alive() said no): the engine has what was fed so far."""


class SwitchFailed(RuntimeError):
    """The engine could not leave the sequence it held, or cannot take another one. The request's own conversation is still there: what
    was saved of it is as it was, except when it was going back to its checkpoint and its state was on disk. That file is removed
    before the switch; the checkpoint stays."""


def past(text, after):
    """The place in text just past the first `after` (a string, or the pattern a model's tools.py has: answer_open); None: not there."""
    m = re.search(after if isinstance(after, re.Pattern) else re.escape(after), text)
    return m and m.end()


def answer_at(text, after):
    """Where a request's stop strings start to count in the output text: past the end of the thinking `after` and the line breaks
    that follow it (the end of text while there is none); after "": past the line breaks text starts with; after None: at 0.
    Stopper, Engine.parse and Streamer all go by it."""
    if after is None:
        return 0
    i = past(text, after)
    return len(text) if i is None else len(text) - len(text[i:].lstrip("\n"))


def first_stop(text, strings, at, end=None, done=0):
    """(where it begins, the stop string) of the one in text[at:end] that is complete first, of those complete at the same
    character the first in the list; None: none. done: the characters of text looked at before (it is not all in them)."""
    hits = [(i + len(s), k, i) for k, s in enumerate(strings) if (i := text.find(s, max(at, done - len(s) + 1), end)) >= 0]
    if not hits:
        return None
    _, k, i = min(hits)
    return i, strings[k]


def held_back(text, strings, at=0):
    """text less an unfinished character at its end and the most of its end, from character `at` on, that a stop string may
    begin with."""
    return text[:at].rstrip("�") if at >= len(text.rstrip("�")) else text[:at] + tool_calls.held(text[at:], strings)


def said(tok, eos_ids, out, stop_ids=()):
    """(the text of the tokens out, whether the model ended it): without the token it ended with, an end token or a stop token."""
    ended = bool(out) and out[-1] in eos_ids
    return tok.decode(out[:-1] if ended or out and out[-1] in stop_ids else out), ended


def sections(E, text, how, think, thinks, tools=None, calls=True, seen=None, edges=True):
    """(the reasoning of a completion's text, whether it is complete, what follows it: tool_calls.read's parts). how, seen: read's;
    thinks: the text starts with the reasoning; edges: the texts without the white space the chat template writes around them."""
    own = E.stream_parts(text + E.eos_token, think)  # the model's tools.py, for turns written with protocol markers
    if own is not None:  # complete when a next character would not be in it
        r = own["reasoning_content"]
        over = how != "grows" or not (E.stream_parts(text + "\0", think) or {}).get("reasoning_content", "").endswith("\0")
        return r if over else tool_calls.held(r, [E.thinking_end]), over, E.read(text, how, tools, calls, seen)
    if not thinks:
        return "", True, E.read(text, how, tools, calls, seen)
    before, after, _ = E.edges if edges else ("", "", "")
    r, end, rest = text.partition(E.thinking_end)
    if not end:  # the thinking never closed: all of it is reasoning
        return (r, True, []) if how != "grows" else (tool_calls.held(r, [before + E.thinking_end, E.thinking_end]), False, [])
    r, skip = r.removesuffix(before), len(r) + len(end)
    if how == "grows" and after.startswith(rest) and rest != after:
        return r, True, []
    skip += len(after) if rest.startswith(after) else 0
    return r, True, E.read(text[skip:], how, tools, calls, seen and seen[skip:])


class Stopper:
    """A request's stop strings and stop_token_ids. cut() tells how many of a round's tokens to keep: through the token that
    completes a stop string (also one that began in earlier tokens) or that is a stop id; `hit` is what stopped it (first_stop:
    the string complete first). A character spread over several tokens is there with its last one. An end token given as a stop id
    ends the output as it does by itself: it is none of `ids`. A stop string counts when all of it lies in what follows the
    thinking, a tool call as well as the answer: from answer_at on, and before the end token, whose own characters are no text.
    A stop id counts anywhere."""

    def __init__(self, tok, strings, ids, after=None):
        self.tok, self.strings, self.ids, self.after, self.hit = tok, strings, frozenset(ids) - tok.eos_ids, after, None
        # tokens of the output before the round decoded with it: a token is a byte of text at least (a pattern: its markers and a tool's name)
        self.window = max(256 if isinstance(s, re.Pattern) else len(s.encode(errors="replace")) for s in [*strings, after or ""]) + 8
        # the output's token that what follows the thinking starts in, and that token's characters before it; the same of the
        # answer's first character past the line breaks (answer_at); None: not there yet
        self.begin, self.first = None if after else (0, 0), (0, 0) if after is None else None
        self.ends = tok.eos_ids  # the tokens that end the output by themselves

    def answer(self):
        """The thinking was ended for the model (Engine.close_thinking): what it writes from here on, a new output, follows it."""
        self.begin = (0, 0)

    def begins(self, seen, n):
        """Whether the thinking has ended with the last of the tokens seen (the first of them the output's token n)."""
        text = self.tok.decode(seen)
        if (i := past(text, self.after)) is not None:
            self.begin = self.place(seen, n, len(text) - i)
        return self.begin is not None

    def place(self, seen, n, rest):
        """(token, its characters before) of the text's last `rest` characters, which begin in the last of the tokens seen."""
        return n + len(seen) - 1, max(0, len(self.tok.decode(seen[-1:])) - rest)

    @staticmethod
    def of(req, tok, after=None):
        s, ids = req.get("stop"), req.get("stop_token_ids") or []
        strings = [s] if isinstance(s, str) else s if isinstance(s, list) else [] if s is None else None
        if strings is None or not all(isinstance(x, str) for x in strings):
            raise ValueError("stop must be a string or a list of strings")
        if not isinstance(ids, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
            raise ValueError("stop_token_ids must be a list of integers")
        strings = [x for x in strings if x]
        if len(strings) > LIST_MAX:  # each is looked for at every token
            raise ValueError(f"stop takes at most {LIST_MAX} strings, got {len(strings)}")
        return Stopper(tok, strings, ids, after) if strings or ids else None

    def cut(self, out, new):
        n = max(0, len(out) - self.window)
        if self.begin and not self.first:  # line breaks so far: all of them are looked at again
            n = min(n, self.begin[0])
        buf, prev = out[n:] + new if self.strings else [], None  # the output from its token n on
        for q, t in enumerate(new):
            if t in self.ids:
                self.hit = t
                return q + 1
            if self.strings and t not in self.ends:
                e = len(out) - n + q + 1
                if self.begin is None and not self.begins(buf[:e], n):
                    continue
                i, skip = (self.begin[0] - n, self.begin[1]) if self.begin[0] >= n else (0, 0)
                prev = self.tok.decode(buf[i:e - 1]) if prev is None else prev
                text = self.tok.decode(buf[i:e])
                if self.first:
                    at = len(self.tok.decode(buf[i:self.first[0] - n])) + self.first[1] if self.first[0] >= n else 0
                else:
                    at = skip + answer_at(text[skip:], "")
                    self.first = self.place(buf[:e], n, len(text) - at) if at < len(text) else None
                whole = len(text.rstrip("�"))  # without a character this token leaves unfinished
                hit = first_stop(text, self.strings, at, whole, len(prev.rstrip("�")))  # it ends in this token
                if hit:
                    self.hit = hit[1]
                    return q + 1
                prev = text
        return None


TOKENIZE_PROBE = r"""
import os, resource, sys
sys.path.insert(0, sys.argv[1])
import run
def peak():  # this process's own: on Linux ru_maxrss starts at the parent's peak (kept through exec), VmHWM at exec
    if os.path.exists("/proc/self/status"):
        return next(int(ln.split()[1]) * 1024 for ln in open("/proc/self/status") if ln.startswith("VmHWM:"))
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = run.Tok(sys.argv[2])
chars = max(map(len, t.t.get_vocab())) if hasattr(t.t, "get_vocab") else 0
text, before = "a1" * (1 << 19), peak()
t.encode(text)
print(chars, (peak() - before) / len(text))
"""
TOKENIZE_BYTES = 520.0  # where it cannot be measured: the most measured (Qwen3.5's tokenizer, tokenizers 0.22.2, 4 MiB of "a1")


def tokenizer_bounds(ckpt):
    """(the characters of the longest token, 0: not known; the memory tokenizing takes a byte of text; whether that was measured),
    from a child process, before the engine takes its memory: the growth of its peak resident memory over 1 MiB of letters and
    digits in turn, a token each (the most tokens a byte)."""
    import subprocess
    try:
        r = subprocess.run([sys.executable, "-c", TOKENIZE_PROBE, HERE, ckpt], capture_output=True, text=True, timeout=120)
        chars, cost = int(r.stdout.split()[-2]), float(r.stdout.split()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        chars, cost = 0, 0.0
    return chars, cost if cost > 0 else TOKENIZE_BYTES, cost > 0


class Engine:
    tok_chars, tok_bytes = 0, 0.0  # tokenizer_bounds (the server's load sets them; 0, as in the terminal: no bound)
    mem_left = staticmethod(mem_left)

    def __init__(self, a):
        slots = backends.metal_expert_slots(a)
        self.E, self.tok = model_registry.Format(CKPT), Tok(CKPT)  # the model's chat format
        self.ids_lock = threading.Lock()  # native(): the model's own id encoder, one call at a time
        self.ckpt_path = CKPT  # the model a saved session (session_files.py) belongs to
        self.eos, self.eos_ids = self.tok.eos_token_id, self.tok.eos_ids  # closes a cut turn; any of them ends a generation
        run.use_draft(CKPT)
        run.use_fast_prefill(CKPT)
        self.lib_md5 = hashlib.md5(open(a.lib, "rb").read()).hexdigest()
        vision_np.LIB = os.path.abspath(a.lib)  # the image loops from this same library (not an STBL_* variable: those are the state's fingerprint)
        lib = self.lib = ctypes.CDLL(a.lib)
        self.tiered_kv = backends.metal_kv(a.lib, lib, getattr(a, "backend", None), ctx=a.ctx)
        V, I, P, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER, ctypes.c_uint64
        entry = getattr(a, "open_entry", "stbl_open")
        sig = {entry: ([ctypes.c_char_p, I, I, ctypes.c_char_p, I], V), "stbl_vocab": ([V], I),
               "stbl_error": ([V], ctypes.c_char_p), "stbl_stats": ([V, P(U64), P(U64)], None),
               "stbl_step_n": ([V, V, I, V, V], I), "stbl_rollback": ([V, I], I), "stbl_draft": ([V, I, V, V], I),
               "stbl_draft_lazy": ([V], I), "stbl_draft_auto": ([V, I, V, V, ctypes.c_double, ctypes.c_double, ctypes.c_double], I),
               "stbl_head_screen_mode": ([V], I), "stbl_prefill": ([V, V, I, V], I), "stbl_reset": ([V], None),
               "stbl_close": ([V], None), "stbl_state_size": ([V], ctypes.c_size_t),
               "stbl_state_save": ([V, V, ctypes.c_size_t], ctypes.c_int64), "stbl_state_load": ([V, V, ctypes.c_size_t], I),
               "stbl_pos": ([V], I), "stbl_cache_keys": ([V, V, I], I), "stbl_cache_warm": ([V, V, I], I),
               "stbl_cache_free_slots": ([V], I), "stbl_draft_leaf": ([V, P(I), P(I)], I), "stbl_rollback_path": ([V, I, I, I, I], I)}
        if not hasattr(lib, "stbl_draft_leaf"):  # a library without the leaf (core/leaf.h): no leaf hung, a round kept by its count
            sig = {k: v for k, v in sig.items() if k not in ("stbl_draft_leaf", "stbl_rollback_path")}
            lib.stbl_draft_leaf = lambda m, ld, lt: 0
            lib.stbl_rollback_path = lambda m, keep, leaf, k, miss: lib.stbl_rollback(m, keep)
        for name, (args, res) in sig.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, res
        try:  # a library from before stbl_logit_at / stbl_top1 has none: the lenient knob then takes the full logits
            self.logit_at, self.top1 = lib.stbl_logit_at, lib.stbl_top1
            self.logit_at.argtypes, self.logit_at.restype = [V, I, V, V, V], I
            self.top1.argtypes, self.top1.restype = [V, V], I
        except AttributeError:
            self.logit_at = self.top1 = None
        try:  # a library from before stbl_sample_gpu: sampling picks from the full logits on the host
            self.sgpu = lib.stbl_sample_gpu
            self.sgpu.argtypes, self.sgpu.restype = [V, I, V, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_double, I, V, V, V, V, V], I
        except AttributeError:
            self.sgpu = None
        self.ctx, self.state_dir = a.ctx, a.state_dir
        self.budget, self.max_prefixes, self.prefix_min = int(a.session_budget_gib * GiB), a.max_prefixes, a.prefix_min
        disk = int(getattr(a, "session_disk_gib", 0) * GiB)
        try:
            spill = session_files.Spill(os.path.join(a.state_dir, "sessions"), disk) if disk > 0 else None
        except OSError as e:
            if not self.tiered_kv:
                raise
            log(f"session spill disabled ({e}), states past --session-budget-gib will be prefilled from history")
            spill = None
        self.store = Sessions(self.budget, a.max_prefixes, spill, self.tiered_kv)
        if self.store.spill is not None and self.store.spill.cleared[0]:
            n, size = self.store.spill.cleared
            log(f"removed {n} session state{'s' if n != 1 else ''} that server processes no longer running had pushed to disk "
                f"({size_text(size)}, in {os.path.join(a.state_dir, 'sessions')})")
        self.prompt_ckpt = not getattr(a, "no_prompt_checkpoint", False)
        self.default_kwargs = getattr(a, "default_chat_template_kwargs", None) or {}  # thinking when the request does not say
        self.default_gen = getattr(a, "override_generation_config", None) or {}      # sampling when the request does not say
        self.repeat = getattr(a, "repetition_stop", (64, 1024))                      # (period, span) or None: looping()
        self.shift_on = getattr(a, "context_shift", False)                           # shift_turns() when a prompt does not fit
        self.think_budget = getattr(a, "thinking_budget", None)                      # close_thinking() when the request does not say
        self.shift_ratio = getattr(a, "context_shift_ratio", 0.25)
        self.chunk_s = getattr(a, "prefill_chunk_s", 0.0)  # a turn's prefill in pieces of about this many seconds (0: one call)
        self.chunk_streams_only = getattr(a, "prefill_chunk_streams_only", False)  # serve: only a stream's prefill in pieces
        self.pf_rate, self.pf_alive, self.pf_stream = None, None, False  # tokens / s measured on the pieces; the turn's alive() and stream
        self.accept_ratio = getattr(a, "draft_accept_ratio", 1.0)                    # ratio_of() when the request does not say
        self.mid_system = getattr(a, "mid_system", "inline")                         # place_system()
        self.mid_keeps = keeps_mid_system(self.E)
        self.said_no_levels = False                                                  # with_levels()
        self.max_images = getattr(a, "max_images", None)                             # images_of(): None, no bound
        self.dev_keeps, dev_how = keeps_developer(self.E)                            # placed()
        err = ctypes.create_string_buffer(512)
        os.environ.setdefault("STBL_STATE_DIR", a.state_dir)  # the engine's calib.json goes beside the saved sessions
        if backends.no_images(a.lib, getattr(a, "backend", None)) is None:
            os.environ.update(image_load_env(CKPT, getattr(a, "parallel", 1)))  # read at the load (a model's image settings)
        self.fp, self.fp_detail = session_files.fingerprint(CKPT, os.environ)  # the weights and the switches the engine opens with
        self.keep_old_prefixes = bool(getattr(a, "keep_old_prefixes", False))

        def load():
            t0 = time.time()
            m = getattr(lib, entry)(CKPT.encode(), a.ctx, slots, err, 512)
            if not m:
                sys.exit(f"stbl: {switches.told(err.value.decode())}")
            self.load_s = time.time() - t0
            return m
        self.m = load()
        dsp = os.environ.get("STBL_DSPARK", "")
        self.draft = dsp not in ("", "0")  # the draft head loaded (core/engine_load.cu: STBL_DSPARK set and not 0)
        if self.draft:
            self.m = first_run(lib, self.m, self.tok, CKPT, load)  # (a first run measures here, before the server is ready)
        if self.tiered_kv and backends.auto_tiered(self.ctx):
            # A window just below the context limit can cost more than the resident state.
            policy = lib.stbl_metal_kv_policy
            policy.argtypes, policy.restype = [V, ctypes.POINTER(U64), ctypes.c_size_t], I
            decision = (U64 * 2)()
            if policy(self.m, decision, len(decision)) < 2 or decision[0] != 2:
                lib.stbl_close(self.m)
                sys.exit("stbl: the Metal library did not report the requested auto KV policy")
            self.store.tiered_kv = self.tiered_kv = 0 < decision[1] < self.ctx
        self.vocab = lib.stbl_vocab(self.m)  # what is read of the model from here on: of the one opened last
        self.lazy = bool(lib.stbl_draft_lazy(self.m))
        self.screen = lib.stbl_head_screen_mode(self.m) == 1
        self.sg_cap = self.sgpu(self.m, 0, None, 0, 0, 1.0, 0, None, None, None, None, None) if self.sgpu else -2
        if self.sg_cap > 0:  # stbl_sample_gpu's buffers: [8][cap] tokens, logits, uniforms
            self.sg_buf = (np.empty(8, np.int32), np.empty(8 * self.sg_cap, np.int32), np.empty(8 * self.sg_cap, np.float32),
                           np.empty(8 * self.sg_cap, np.float64), np.empty(4, np.int32))
        else:
            self.sgpu = None
        # One sequence at a time: the engine holds one session's sequence (cur), with this logits buffer; exclusive() is the
        # one place that serializes the requests (and the cache warm-up) on it.
        self.logits = np.empty(self.vocab, np.float32)
        self.cur = None                 # the Session whose sequence is in the engine
        self.sessions, self.prefixes = self.store.items, self.store.prefixes
        self.adm = threading.Condition()  # exclusive(): the requests' queue (their numbers, first come first served)
        self.queue, self.next_no, self.running, self.closing = deque(), 0, False, False
        self.last_sid = None            # the session the current request has in the engine (dropped when the request fails), None before
        self.last_choice = None         # the current request's Choice (its logprobs, read while streaming)
        self.mets, self.req_t0 = metrics_hist.Metrics(), None  # /metrics' histograms; the current request's arrival time
        self.counters = {"requests": 0, "resumed": 0, "fresh": 0, "prefix_hits": 0, "prefix_new": 0, "dropped": 0,
                         "state_save_s": 0.0, "state_load_s": 0.0, "saves": 0, "loads": 0, "warmed": 0, "not_saved": 0,
                         "prompt_tokens": 0, "gen_tokens": 0, "prefill_s": 0.0, "decode_s": 0.0}
        self.hits_misses, self.last_tok_s = self.misses(), 0.0  # as of the last turn, read by /metrics without the lock
        self.vis = None  # the model's images (models/<model_type>/vision_serve.py Images), made by the first image request
        self.load_prefixes()
        # --message-checkpoints: saved states at message boundaries (mark_cuts); a state's bytes are s0 + s1 * positions, s0
        # measured here (the engine is empty after load_prefixes), s1 from each state saved at a mark
        self.mark_on, self.mark_s, self.mark_n = bool(getattr(a, "message_checkpoints", False)), None, [0, 0]  # mark_n: saved, used
        if self.mark_on:
            self.mark_s = [float(lib.stbl_state_size(self.m)), None]
        log(f"loaded in {self.load_s:.0f}s, ctx {a.ctx}, lib md5 {self.lib_md5[:8]}, {len(self.prefixes)} prefix snapshots from disk")
        log(f"developer messages {dev_how}")

    # ---- engine calls
    def check(self, r):
        if r < 0:
            raise RuntimeError(f"stbl: {self.lib.stbl_error(self.m).decode()}")
        return r

    def pos(self):
        return self.lib.stbl_pos(self.m)

    def save_state(self, sess=None, *, buf=None):
        """The engine's state, in new memory. sess: as its next checkpoint, its last one let go of: in that one's block of memory when
        it fits there and fills half of it, else in a new block of twice its size, so that the next ones fit too (only the part
        written takes memory), or of just its size when twice is not to be had (that one is not written over)."""
        if self.tiered_kv:
            return self.save_tiered(buf)
        t0, room = time.time(), None
        if sess is not None:  # let go of first: a save that fails leaves no checkpoint. base: the block (none for one read from a file)
            room, sess.ckpt, sess.ckpt_shared = None if sess.ckpt_shared else getattr(sess.ckpt, "base", None), None, False
        n = self.lib.stbl_state_size(self.m)
        if sess is not None and (room is None or not n <= room.nbytes <= 2 * n):
            room = None  # gone before the new one is taken
            try:
                room = np.empty(2 * n, np.uint8)
            except MemoryError:
                pass
        buf = np.empty(n, np.uint8) if room is None else room[:n]
        self.check(self.lib.stbl_state_save(self.m, buf.ctypes.data, n))
        self.counters["state_save_s"] += time.time() - t0
        self.counters["saves"] += 1
        return buf

    def save_tiered(self, buf=None):
        """Write to a reserved file mapping or an exact-size array within the remaining session budget."""
        t0 = time.time()
        n = self.lib.stbl_state_size(self.m)
        if not n:
            self.check(-1)
        if buf is None:
            if n > self.store.budget - self.stored_bytes():
                raise MemoryError(f"{n}-byte state exceeds the remaining --session-budget-gib")
            buf = np.empty(n, np.uint8)
            addr = buf.ctypes.data
        else:
            if memoryview(buf).nbytes != n:
                raise RuntimeError("engine state size changed during save")
            # Only the address crosses the call. No exported view may keep a mapping open on a native error.
            addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(buf))
        saved = self.check(self.lib.stbl_state_save(self.m, addr, n))
        if saved != n:
            raise RuntimeError(f"engine saved {saved} of {n} state bytes")
        self.counters["state_save_s"] += time.time() - t0
        self.counters["saves"] += 1
        return buf

    def load_state(self, buf):
        t0 = time.time()
        if self.tiered_kv:
            self.reset()  # the sequence it replaces is saved or given up: its cold rows make way on the scratch disk
        try:
            if self.tiered_kv and not isinstance(buf, np.ndarray):
                addr, n = np.frombuffer(buf, np.uint8).ctypes.data, len(buf)
            else:
                addr, n = buf.ctypes.data, buf.nbytes
            self.check(self.lib.stbl_state_load(self.m, addr, n))
        except RuntimeError:
            self.reset()  # SwitchFailed when it is the engine that takes no state, not this state that is refused
            raise
        self.counters["state_load_s"] += time.time() - t0
        self.counters["loads"] += 1

    def reset(self):
        """An empty sequence in the engine; SwitchFailed when it cannot start one. stbl_reset returns nothing, but an engine whose
        failed step may still be using its buffers can say so with a state size of 0 and its reason in stbl_error."""
        self.lib.stbl_reset(self.m)
        why = self.lib.stbl_error(self.m)  # before stbl_state_size puts its own
        if not self.lib.stbl_state_size(self.m):
            raise SwitchFailed(f"stbl: {why.decode()}")

    def prefill(self, ids, logits=None):
        """Prefill ids; the greedy token after them (the last position's logits in self.logits when the output head is not
        screened, or when logits is true). In a turn that can be stopped (pf_alive set, chunk_s > 0) a long prompt goes in
        pieces, alive() asked before each: stbl_prefill is bit for bit stbl_step_n in chunks of 8 (stbl.h), so any split
        gives the same state and the same last logits. A piece is about chunk_s seconds at the rate measured on the
        pieces before it (the first one, with no rate yet, PF_PROBE tokens); PrefillStopped when alive() says no."""
        full = logits or not self.screen
        if self.pf_alive is None or self.chunk_s <= 0 or (self.chunk_streams_only and not self.pf_stream):
            return self.prefill_call(ids, full)
        i = 0
        while True:
            n = self.pf_piece()
            if len(ids) - i <= n + n // 2:  # the rest in one call (no piece under half a piece's size)
                n = len(ids) - i
            if not self.pf_alive():
                raise PrefillStopped()
            t0 = time.time()
            g = self.prefill_call(ids[i:i + n], full and i + n == len(ids))
            dt = time.time() - t0
            if n >= self.PF_PROBE and dt > 0:  # the rate of a piece big enough to stand for the next ones
                self.pf_rate = n / dt if self.pf_rate is None else 0.5 * self.pf_rate + 0.5 * n / dt
            i += n
            if i >= len(ids):
                return g

    PF_PROBE = 512  # the first piece with no rate measured yet: a size the layer-wise prefill already takes as a batch

    def pf_piece(self):
        """The tokens of the next piece: chunk_s seconds at the measured rate, a multiple of 8, at least PF_PROBE."""
        if self.pf_rate is None:
            return self.PF_PROBE
        return max(self.PF_PROBE, int(self.pf_rate * self.chunk_s) // 8 * 8)

    def prefill_call(self, ids, logits):
        if self.vis is not None and hasattr(self.vis, "prefill"):
            return self.check(self.vis.prefill(ids, self.logits.ctypes.data if logits else None, self.pos()))
        arr = (ctypes.c_int * len(ids))(*ids)
        return self.check(self.lib.stbl_prefill(self.m, arr, len(ids), self.logits.ctypes.data if logits else None))

    def prefill_rows(self, ids, k, alive):
        """Prefill ids but the last, 8 at a time with every position's logits (stbl_step_n: the state is prefill's, bit for bit):
        Choice.lp's entry of each token after the first, given those before it. Stops early once alive() says the client left."""
        rec, nx = Choice(None, k), (ctypes.c_int * 8)()
        for i in range(0, len(ids) - 1, 8):
            if not alive():
                break
            toks = ids[i:min(i + 8, len(ids) - 1)]
            buf = np.empty((len(toks), self.vocab), np.float32)
            self.check(self.lib.stbl_step_n(self.m, (ctypes.c_int * len(toks))(*toks), len(toks), buf.ctypes.data, nx))
            self.check(self.lib.stbl_rollback(self.m, len(toks)))  # all of them are kept
            for j in range(len(toks)):
                rec.record(buf[j], ids[i + j + 1])
        return rec.lp

    def round_start(self):
        """A round without a draft head: no drafts (serve_conc.py's engine opens its round here)."""
        return 0

    def step_n(self, toks):
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = None if self.screen else np.empty((len(toks), self.vocab), np.float32)
        self.check(self.lib.stbl_step_n(self.m, arr, len(toks), None if buf is None else buf.ctypes.data, nx))
        return list(nx)

    # the same with the full logits, the tokens picked by a Choice (not greedy)
    def prefill_pick(self, ids, ch):
        greedy = self.prefill(ids, logits=True)
        return ch.first(self.logits, self.pos(), greedy)

    def step_pick(self, toks, ch, n_d, leaf, depth):
        p, arr, nx = self.pos(), (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = np.empty((len(toks), self.vocab), np.float32)
        self.check(self.lib.stbl_step_n(self.m, arr, len(toks), buf.ctypes.data, nx))
        return ch.round(buf, toks, n_d, leaf, depth, p, list(nx))

    def light(self, ch):
        """Whether ch needs only each row's top logit and its draft's and leaf's (the lenient knob alone: no sampling,
        logprobs or constraint), which a screened forward gives with stbl_top1 and stbl_logit_at: no full head."""
        return (ch is not None and ch.r and ch.s is None and ch.k is None and ch.cons is None and ch.proc is None and self.screen
                and self.logit_at is not None)

    def step_light(self, toks, ch, n_d, leaf, depth):
        """step_pick for a light Choice: the screened forward's greedy tokens, rows that hold only the top logit and the
        logits of the draft at each row and of the leaf at its depth's row (each bit for bit the full head's)."""
        p, g = self.pos(), self.step_n(toks)
        top = (ctypes.c_float * len(toks))()
        if self.top1(self.m, top) != len(toks):
            raise RuntimeError("stbl: the verify forward was not screened")
        pairs = [(q, toks[q + 1]) for q in range(n_d)] + ([(depth - 1, toks[n_d + 1])] if leaf else [])
        rows = [TopRow(top[q]) for q in range(len(toks))]
        if pairs:
            r, t, v = (ctypes.c_int * len(pairs))(*[a for a, _ in pairs]), (ctypes.c_int * len(pairs))(*[b for _, b in pairs]), \
                (ctypes.c_float * len(pairs))()
            self.check(self.logit_at(self.m, len(pairs), r, t, v))
            for i, (q, tok) in enumerate(pairs):
                rows[q].v[tok] = v[i]
        return ch.round(rows, toks, n_d, leaf, depth, p, g)

    SG_TOPK = 128  # top_k above it: the host path (the GPU's bound of the k-th logit gets loose)

    def on_gpu(self, ch):
        """Whether ch's picks come from stbl_sample_gpu: sampling alone (no logprobs, constraint or lenient knob), with top_k up
        to SG_TOPK or no top_p (top_p over the whole vocabulary needs every token), on a screened engine."""
        s = ch.s if ch is not None else None
        return (s is not None and ch.k is None and ch.cons is None and not ch.r and ch.proc is None and not s.min_p and not s.xtc_p and not s.miro and self.screen
                and self.sgpu is not None
                and (0 < s.k <= self.SG_TOPK or (not s.k and s.p >= 1)))

    def step_gpu(self, toks, ch, n_d, leaf, depth):
        """step_pick for a Choice on_gpu: a screened forward, then each row's candidates from stbl_sample_gpu (the row's token takes
        position p + q + 1, the leaf's p + depth + 1, as Choice.round) and Sampler.pick_from on them: the same tokens."""
        p, s, n = self.pos(), ch.s, len(toks)
        self.step_n(toks)
        pos = np.array([p + q + 1 for q in range(n_d + 1)] + ([p + depth + 1] if leaf else []), np.int64)
        cnt, tok, y, u, info = self.sg_buf
        self.check(self.sgpu(self.m, n, pos.ctypes.data, s.seed, s.choice, s.T, s.k, cnt.ctypes.data, tok.ctypes.data,
                             y.ctypes.data, u.ctypes.data, info.ctypes.data))
        c = self.sg_cap
        if min(cnt[:n]) < 1:
            raise RuntimeError("stbl: stbl_sample_gpu gave a row no candidate")
        g = [s.pick_from(tok[j * c:j * c + cnt[j]], y[j * c:j * c + cnt[j]], u[j * c:j * c + cnt[j]]) for j in range(n)]
        ch.gpu[0] += 1
        ch.gpu[1] += int(info[0] == 2)
        ch.gpu[2] += int(info[2])
        ch.gpu[3] += int(info[1])
        ch.buf, ch.g, ch.loose_rows = None, g, set()
        return g

    def misses(self):
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        self.lib.stbl_stats(self.m, ctypes.byref(h), ctypes.byref(mi))
        return h.value, mi.value

    @property
    def waiting(self):
        """Requests waiting for the engine (the cache warm-up yields to them)."""
        return len(self.queue)

    WAIT_POLL_S = 1.0  # a waiting request asks alive() this often

    @contextmanager
    def exclusive(self, request=True, alive=None, waits=None):
        """The engine for one request, first come first served: whoever holds it has the engine, cur, the logits buffer and the
        session store to itself; the rest wait here. While a request waits, alive() is asked every WAIT_POLL_S: a client gone
        leaves the queue (QueueLeft(True)); once the server is closing, the waiting ones leave it (QueueLeft(False)). waits():
        called once when the request has to wait. request False (a step of the cache warm-up, which yields to waiting requests
        itself; the exit): as soon as the engine is free."""
        with self.adm:
            if request:
                no = self.next_no
                self.next_no += 1
                self.queue.append(no)
            must = self.running or (request and self.queue[0] != no)
        try:
            if must and waits is not None:
                waits()
            with self.adm:
                while self.running or (request and self.queue[0] != no):
                    if request and self.closing:
                        raise QueueLeft(False)
                    self.adm.wait(self.WAIT_POLL_S)
                    if request and alive is not None and not alive():
                        raise QueueLeft(True)
                if request and self.closing:
                    raise QueueLeft(False)
                if request:
                    self.queue.popleft()
                self.running = True
        except QueueLeft:
            with self.adm:
                self.queue.remove(no)
                self.adm.notify_all()
            raise
        try:
            yield
        finally:
            with self.adm:
                self.running = False
                self.adm.notify_all()

    def shared(self):
        """What /tokenize and /v1/stbl/stats hold (serve_conc.py: no slot)."""
        return self.exclusive()

    def busy(self):
        """True when a request is to be turned away (503) before it waits (serve_conc.py: --max-queue)."""
        return False

    def waited(self):
        """Seconds this request has waited for other requests' calls into the engine (serve_conc.py)."""
        return 0.0

    def hold(self, sid):
        """(inside exclusive()) Conversation sid for this request alone, before it is read or dropped outside a turn (serve_conc.py:
        a request on it is waited for, and the slot it lives in becomes this request's)."""

    def extra_metrics(self):
        return []

    # ---- sessions
    def stored_bytes(self):
        return self.store.stored_bytes()

    def trim(self):
        self.counters["dropped"] += self.store.trim(self.cur)

    def drop(self, sid):
        """Forgets session sid (its state too); True when there was one."""
        s = self.store.pop(sid)
        if s is not None and s is self.cur:
            self.cur = None
        return s is not None

    def lose(self, sess):
        """sess's sequence in the engine cannot be kept. The states saved earlier in it (its checkpoints) are still good: they stay
        under its id, for a prompt that starts with their tokens; without any the session goes."""
        file = None
        if sess.ckpt is None:  # its checkpoint's file, which the drop would remove
            file, sess.ckpt_disk = sess.ckpt_disk, None
        self.drop(sess.sid)
        if sess.ckpt is not None or file or sess.marks:
            kept = self.store.put(Session(sess.sid))
            kept.ckpt, kept.ckpt_ids, kept.ckpt_imgs, kept.marks = sess.ckpt, sess.ckpt_ids, sess.ckpt_imgs, sess.marks
            kept.ckpt_disk, kept.ckpt_shared, sess.ckpt_shared = file, True, True  # (a request may still go on with sess)

    def snapshot(self, sess, kind, keep=None):
        """Return (memory, disk). A missing optional snapshot costs a later prefill, a native engine error still fails the turn."""
        if not self.tiered_kv:
            return self.save_state(), None
        n = self.lib.stbl_state_size(self.m)
        if not n:
            self.check(-1)
        spill = self.store.spill
        spillable = kind in ("state", "prompt checkpoint")
        try:
            # The incoming session is still live. Do not borrow its bytes until the load has succeeded.
            if n <= self.store.budget and (spill or keep is None):
                self.counters["dropped"] += self.store.trim(keep or sess, n)
            if n <= self.store.budget - self.stored_bytes():
                try:
                    return self.save_state(), None
                except MemoryError:
                    if not (spillable and spill):
                        raise
            if not (spillable and spill):
                why = " and session spill is disabled" if spillable else ""
                raise OSError(f"{n} bytes exceed the remaining --session-budget-gib{why}")
            self.counters["dropped"] += self.store.disk_room(n, keep, kind == "state", sess)
            return None, spill.put_mapped(n, lambda buf: self.save_state(buf=buf))
        except (OSError, MemoryError, OverflowError, ValueError) as e:
            log(f"{sess.sid}: {kind} not saved ({str(e) or type(e).__name__}), will prefill from history")
            return None, None

    def checkpoint(self, sess, ids, imgs):
        sess.ckpt_ids, sess.ckpt_imgs = ids, imgs
        if not self.tiered_kv:
            sess.ckpt = self.save_state(sess)
            return
        if sess.ckpt_disk:
            self.store.spill.forget(sess, ("ckpt_disk",))
        sess.ckpt = None
        sess.ckpt, sess.ckpt_disk = self.snapshot(sess, "prompt checkpoint")

    def park(self, to=None, at_checkpoint=False):
        """The current sequence saved to its session, so that another can have the engine: session `to`, at_checkpoint as in switch_to
        (None: a new one). Past the memory budget it goes to disk before the other comes: its checkpoint, then its state. One the
        engine cannot save is lost there and then: left current, it would be saved again, and fail again, before every other
        conversation's turn."""
        s, self.cur = self.cur, None
        if s is None or self.sessions.get(s.sid) is not s:
            return
        spill, gone, had = self.store.spill, 0, s.ckpt is not None
        if spill and not self.tiered_kv:
            if to is not None:
                spill.forget(to, ("disk",) if at_checkpoint else ("ckpt_disk",))  # (the file `to` does not go on from)
                gone = to.state.nbytes if to.state is not None else 0  # (let go of in switch_to)
            self.counters["dropped"] += self.store.trim(to, max(self.lib.stbl_state_size(self.m) - gone, 0))
        try:
            if self.tiered_kv:
                s.state, s.disk = self.snapshot(s, "state", to)
                if s.state is None and s.disk is None:
                    self.counters["not_saved"] += 1
                    self.lose(s)
                    self.counters["dropped"] += s.sid not in self.sessions
                return
            s.state = self.save_state()
        except Exception as e:  # (MemoryError too: what cannot be saved cannot make room)
            self.lose(s)
            log(f"{s.sid}: its engine state could not be saved and is dropped: {e}")
            raise SwitchFailed(str(e)) from e
        if spill:
            if had and s.ckpt is None:  # its checkpoint did not fit: neither copy stays
                self.counters["dropped"] += self.store.to_disk(s, to, 0)
            self.counters["dropped"] += self.store.trim(to, -gone)

    def load_spill(self, sess, at_checkpoint):
        """The file remains the retry copy if the engine itself cannot reset. A rejected image is replayed from history."""
        spill = self.store.spill
        try:
            with session_files.mapped_state(sess.ckpt_disk if at_checkpoint else sess.disk) as buf:
                self.load_state(buf)
        except SwitchFailed:
            raise
        except (OSError, MemoryError, OverflowError, ValueError, RuntimeError) as e:
            log(f"{sess.sid}: state from disk not used ({e}): fed again")
            spill.counts["spill_lost"] += 1
            self.reset()
            if at_checkpoint:
                sess.hist, sess.pending, sess.imgs = array("i"), [], []
            else:  # every token is fed again, before what the turn adds (/v1/stbl/turn sends no more than that)
                sess.pending = list(sess.hist)
        else:
            spill.counts["spill_loads"] += 1
            if at_checkpoint:
                sess.hist, sess.pending, sess.imgs = array("i", sess.ckpt_ids), [], list(sess.ckpt_imgs)
        sess.state = None

    def switch_to(self, sess, at_checkpoint=False):
        """Makes sess's sequence the engine's (saving the current one first); a session without saved state starts empty.
        at_checkpoint: sess goes back to its checkpoint (its tokens after it and its saved state are dropped)."""
        spill = self.store.spill
        if self.cur is not sess:
            self.park(sess, at_checkpoint)
        elif not at_checkpoint:
            self.last_sid = sess.sid
            return
        else:  # its sequence goes now: were the checkpoint's load to fail, its tokens would be taken for ones the engine has
            self.cur, sess.hist, sess.pending, sess.imgs = None, array("i"), [], []
        if isinstance(at_checkpoint, tuple):  # a message checkpoint (tokens, state, imgs)
            self.load_state(at_checkpoint[1])
            sess.state, sess.hist, sess.pending = None, array("i", at_checkpoint[0]), []
            sess.imgs = list(at_checkpoint[2])
        elif at_checkpoint and sess.ckpt is not None:
            self.load_state(sess.ckpt)
            sess.state, sess.hist, sess.pending = None, array("i", sess.ckpt_ids), []
            sess.imgs = list(sess.ckpt_imgs)
        elif sess.state is not None and not at_checkpoint:
            self.load_state(sess.state)
            sess.state = None
        elif self.tiered_kv and (sess.disk or at_checkpoint):
            self.load_spill(sess, at_checkpoint)
        elif sess.disk or at_checkpoint:  # --session-disk-gib: from disk; gone (or refused): the conversation is fed whole again
            sess.state, buf = None, spill.take(sess, at_checkpoint)
            try:
                if buf is None:
                    raise RuntimeError("its state file is gone")
                self.load_state(buf)
                if at_checkpoint:
                    sess.hist, sess.pending, sess.imgs = array("i", sess.ckpt_ids), [], list(sess.ckpt_imgs)
            except SwitchFailed:  # its files are removed by now: what was read stays in memory
                setattr(sess, "ckpt" if at_checkpoint else "state", buf)
                raise
            except RuntimeError as e:
                log(f"{sess.sid}: state from disk not used ({e}): fed again")
                sess.hist, sess.pending, sess.imgs = array("i"), [], []
                self.reset()
            buf = None
        else:  # no state of it anywhere (a new one, or an earlier switch failed): nor any tokens to go on from
            self.reset()
            sess.hist, sess.pending, sess.imgs = array("i"), [], []
        if spill:
            spill.forget(sess)  # the copy it did not go on from
        if sess.imgs and self.vis is None:  # a conversation restored from its files (session_files.py) before any image request
            self.vis = model_registry.vision_module(CKPT).Images(CKPT, self.lib, self.m)
            getattr(self.vis, "set_ctx", lambda c: None)(self.ctx)  # the images' memory bounds (vision_mem.py)
        if self.vis is not None:
            self.vis.sync(sess.imgs)  # the engine's image set follows its sequence (a saved state holds none)
        self.cur, self.last_sid = sess, sess.sid
        self.trim()

    def session(self, sid, fresh):
        """The session to use for sid (a new one with fresh), most recently used."""
        old = self.store.get(sid)
        if fresh or old is None:
            if old is self.cur and old is not None:
                self.cur = None
            if self.tiered_kv and old is not None:
                self.park(old)  # do not evict the conversation being replaced if saving the other one fails
            else:
                self.park()  # before old goes: if this fails, so does the request, and old is still there
            return self.store.put(Session(sid))
        return self.store.put(old)

    def start(self, sess, ids, prefix):
        """sess (new) becomes the engine's, at a saved prefix state when ids start with the prefix; returns the ids to feed."""
        self.switch_to(sess)
        if not prefix or len(prefix) < self.prefix_min or len(ids) <= len(prefix) or ids[:len(prefix)] != prefix:
            return ids, None
        key = hashlib.sha256(np.asarray(prefix, np.int64).tobytes() + self.lib_md5.encode()  # a state belongs to its build,
                             + os.path.abspath(self.ckpt_path).encode()  # checkpoint (one of a model's several),
                             + self.fp.encode()).hexdigest()[:32]  # its weights and the engine switches
        sess.hist = array("i", prefix)
        if key in self.prefixes:
            self.prefixes.move_to_end(key)
            try:
                self.load_state(self.prefixes[key])
                self.counters["prefix_hits"] += 1
                return ids[len(prefix):], "hit"
            except RuntimeError as e:  # a state the engine refuses (another format): dropped, prefilled again
                log(f"prefix snapshot {key} dropped: {e}")
                del self.prefixes[key]
                self.lib.stbl_reset(self.m)
        t0 = time.time()
        self.prefill(prefix)
        sess.prefix_s = time.time() - t0
        buf, _ = self.snapshot(sess, "prefix")
        if buf is None:
            return ids[len(prefix):], "not saved"
        self.prefixes[key] = buf
        self.counters["prefix_new"] += 1
        self.trim()
        return ids[len(prefix):], "new"

    def resume_feed(self, sess, ids):
        """The ids a prompt adds to sess's tokens (which it starts with)."""
        return ids[len(sess.hist):]

    def mark_gap(self):
        """Tokens between message checkpoints (--message-checkpoints): the smallest gap G whose checkpoints at G, 2G, ... over a
        whole context fit in what the session budget leaves after a conversation's own state and its history-end checkpoint at
        a whole context (budget - 2 s(ctx), s(p) = s0 + s1 p bytes, measured); None while s1 is not known yet (the first mark
        measures it); 0: none fit."""
        s0, s1 = self.mark_s
        if s1 is None:
            return None
        room = self.budget - 2 * (s0 + s1 * self.ctx)

        def cost(g):
            m = self.ctx // g
            return m * s0 + s1 * g * m * (m + 1) / 2
        if room <= 0 or cost(self.ctx) > room:
            return 0
        lo, hi = 1, self.ctx  # cost falls as the gap grows: the smallest gap that fits
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if cost(mid) <= room else (mid + 1, hi)
        return lo

    def mark_cuts(self, sess, M, think, text, full, pos0, ckpt_at, imgs=()):
        """The message boundaries of prompt M (encoded text, tokens full) past the tokens the engine has (pos0) and before its
        history end (pos0 + ckpt_at, else the prompt's end), at least mark_gap() tokens apart (from sess's last message checkpoint
        before pos0, else the start, and from each other; the latest boundary alone while the gap is not known): the cuts in the
        tokens fed where turn() saves message checkpoints.
        A boundary is the end of the history of M's first j messages, taken where its tokens begin the prompt's (positions
        estimated from its length in characters first, the chosen ones encoded, their images (imgs: the prompt's) expanded, and
        checked; on a model that makes its own ids, the history's ids from its encoder, none without its history_ids)."""
        G = self.mark_gap()
        end = pos0 + ckpt_at if ckpt_at else len(full)
        if G == 0 or end <= pos0 + 1:
            return ()
        cands, prev, n, k, nat = [], None, 0, 0, self.E.native_ids  # k: the images before the boundary
        for j in range(1, len(M)):
            try:
                h = self.native(self.E.history_ids, M[:j], think) if nat else self.E.history(M[:j], think)
            except (ValueError, NotImplementedError):  # no user message yet, ...
                continue
            if nat:
                h = self.expand(h, list(imgs)[:self.npad(h)]) if h and imgs else h
                if h and full[:len(h)] == h and pos0 < len(h) < end:
                    cands.append((len(h), h))
                continue
            if not h or not text.startswith(h):
                continue
            piece = self.tok.encode(h[len(prev):], add_special_tokens=False) if prev is not None and h.startswith(prev) else None
            if piece is None:
                piece, n, k = self.tok.encode(h), 0, 0
            n += len(piece)  # its position, from the boundary before (the chosen ones are checked whole)
            if imgs:  # an image's placeholders, not its one pad
                kn = self.npad(piece)
                n, k = n + sum(self.vis.tokens(i) - 1 for i in list(imgs)[k:k + kn]), k + kn
            prev = h
            if pos0 < n < end:
                cands.append((n, h))
        if G is None:
            cands = cands[-1:]
        cuts, last = [], max([len(mk[0]) for mk in sess.marks if len(mk[0]) <= pos0], default=0)
        for est, h in cands:
            if G is not None and est - last < G:
                continue
            if nat:
                hb = h
            else:
                hb = self.tok.encode(h)
                hb = self.expand(hb, list(imgs)[:self.npad(hb)])
            if pos0 < len(hb) < end and full[:len(hb)] == hb:
                cuts.append(len(hb) - pos0)
                last = len(hb)
        return cuts

    @staticmethod
    def ckpt_at(n_history, pos0):
        """How many of the tokens fed (from position pos0) come before the checkpoint at the end of the history's n_history."""
        return n_history - pos0

    # ---- one turn: prefill pending + ids, then decode as bench_suite.py run (greedy, DSpark drafts, conf auto)
    def turn(self, sess, ids, cap, emit=None, fed_before=0, ckpt_at=0, ch=None, alive=None, stopper=None, budget=None, marks=(), stream=False,
             spans=(), imgs=()):
        """fed_before: tokens of the sequence this request prefilled before the turn (a new prefix snapshot), not reused; None: the
        turn goes on with an answer already begun (close_thinking), and what it feeds is no prefill of its own (prefilled).
        marks (--message-checkpoints): cuts in the tokens fed (message boundaries) where the state is saved as one of sess's
        message checkpoints, the prefill going on from there (as with ckpt_at).
        ckpt_at (0 < ckpt_at < the tokens fed): the first ckpt_at tokens fed are prefilled, the state saved as sess's checkpoint,
        then the rest (the same sequence: the engine's prefill is bit for bit the same split or not).
        ch: a Choice picks each token from the full logits (sampling); None: greedy, the engine's own tokens.
        alive: called before each verify forward, and between the pieces of a long prefill (Engine.prefill); False (the client
        left) ends the turn there, as a cut turn (in the prefill: prefill_stopped).
        stream: this request streams (with chunk_streams_only, the server's rule, only then a long prefill goes in pieces); it
        is the turn's own, never left from an earlier request.
        stopper: a Stopper; the turn ends with the token that completes a stop string or is a stop id (the engine keeps
        nothing past it).
        spans, imgs: the images among ids (vision_serve.py spans, their Images): their features go into the engine's set first,
        with those of sess's images that a stopped prefill left not wholly fed (imgs holds them too: the request sends them again)."""
        feed = sess.pending + ids
        light = self.light(ch)
        step_ch = self.step_light if light else self.step_gpu if self.on_gpu(ch) else self.step_pick
        prefill = self.prefill if ch is None or light else lambda x: self.prefill_pick(x, ch)  # light: the first token is greedy
        pos0 = self.pos()
        cap = self.limit(pos0 + len(feed), cap)
        if ch is not None:  # the logit processors' context: the prompt, and the output as it grows (the same list)
            ch.out = []
            if ch.proc is not None:
                ch.proc.prompt = list(sess.hist[:pos0]) + feed
        t0 = time.time()
        all_imgs = sess.imgs + list(spans)
        todo = [x for x in all_imgs if x[0] + x[1] > pos0]  # the images not wholly in the engine yet
        if todo:
            self.vis.feed(todo, imgs)
        ck_s, sess.ckpt_wait = 0.0, 0.0
        self.pf_alive, self.pf_stream = alive, stream  # a long prefill goes in pieces, alive() asked between them
        try:
            if marks:
                prev = 0
                for c in sorted({c for c in marks if 0 < c < len(feed)} | ({ckpt_at} if 0 < ckpt_at < len(feed) else set())):
                    self.prefill(feed[prev:c])
                    prev, t1, w1, ids_c = c, time.time(), self.waited(), sess.hist[:pos0] + array("i", feed[:c])
                    imgs_c = [x for x in all_imgs if x[0] + x[1] <= len(ids_c)]
                    if c == ckpt_at:
                        self.checkpoint(sess, ids_c, imgs_c)
                    else:
                        buf, _ = self.snapshot(sess, "message checkpoint")
                        if buf is not None:
                            sess.marks = sorted([mk for mk in sess.marks if mk[0] != ids_c] + [(ids_c, buf, imgs_c)], key=lambda mk: len(mk[0]))
                            self.mark_n[0] += 1
                        size = buf.nbytes if buf is not None else self.lib.stbl_state_size(self.m)
                        first, self.mark_s[1] = self.mark_s[1] is None, (size - self.mark_s[0]) / max(len(ids_c), 1)
                        if first and self.mark_gap() == 0:
                            log(f"message checkpoints: none more are saved: --session-budget-gib {self.budget / GiB:g} leaves no room for "
                                f"them at a {self.ctx}-token context; about {3 * (self.mark_s[0] + self.mark_s[1] * self.ctx) / GiB:.1f} "
                                "GiB keeps one, more keeps them closer")
                    self.trim()
                    ck_s += time.time() - t1
                    sess.ckpt_wait += self.waited() - w1
                out = [prefill(feed[prev:])]
            elif 0 < ckpt_at < len(feed):
                self.prefill(feed[:ckpt_at])
                t1, w1 = time.time(), self.waited()
                ids_c = sess.hist[:pos0] + array("i", feed[:ckpt_at])
                self.checkpoint(sess, ids_c, [x for x in all_imgs if x[0] + x[1] <= len(ids_c)])
                self.trim()
                ck_s, sess.ckpt_wait = time.time() - t1, self.waited() - w1
                out = [prefill(feed[ckpt_at:])]
            else:
                out = [prefill(feed)]
        except PrefillStopped:
            sess.imgs = all_imgs  # those not wholly fed: their features again with the next turn (todo)
            if todo:
                self.vis.done(self.pos())
            return self.prefill_stopped(sess, feed, ids, pos0, fed_before, time.time() - t0, ck_s)
        finally:
            self.pf_alive, self.pf_stream = None, False
        pre_s = time.time() - t0
        if self.req_t0 is not None:  # the request's first token
            self.mets.observe("time_to_first_token_seconds", time.time() - self.req_t0)
            self.req_t0 = None
        sess.pending = []  # fed; if the decode fails the session is dropped by the caller
        if ch is not None:
            ch.out = out  # grows with the turn (out += ... below)
        sess.imgs = all_imgs
        if todo:
            self.vis.done(self.pos())  # their features are in the caches now
        h0, m0 = self.misses()
        passes, cost, draft_avg = 0, VerifyCost(), 0.022
        self.turn_prompt = (pos0 + len(feed), pos0 - (fed_before or 0))  # (prompt tokens, cached), for a stream's first event
        if emit:
            emit(out)
        t0 = time.time()
        stopped = "stop" if stopper and stopper.cut([], out) else None
        # the tokens that end the turn: no draft from one on is fed (before_stop). Stop strings are text, not tokens; a lenient turn
        # (draft_accept_ratio) may take a stop token in place of the model's pick, so there its stop tokens are verified as before
        ends = self.eos_ids | (stopper.ids if stopper and not (ch is not None and ch.r) else frozenset())
        while len(out) < cap and out[-1] not in self.eos_ids and not stopped:
            if alive is not None and not alive():
                stopped = "client left"
                break
            d, conf = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()  # 8: the most a round gives (STBL_DRAFT_EXT)
            t1 = time.time()
            if self.lazy:
                n_d = self.check(self.lib.stbl_draft_auto(self.m, out[-1], d, conf, *cost.fit(), draft_avg))
                t2 = time.time()
                draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            elif not self.draft:  # no draft head: one token a forward
                n_d, t2 = self.round_start(), time.time()
            else:
                nb = self.check(self.lib.stbl_draft(self.m, out[-1], d, conf))  # the drafter's block
                t2 = time.time()
                draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
                n_d = drafts_to_verify(list(conf)[:nb], cost, draft_avg)
            ld, lt = ctypes.c_int(0), ctypes.c_int(-1)  # the leaf the round hung (core/leaf.h): verify [token, drafts, leaf]
            leaf = self.lazy and self.lib.stbl_draft_leaf(self.m, ctypes.byref(ld), ctypes.byref(lt)) == 1
            if (n_s := before_stop(d, n_d, ends)) < n_d or leaf and lt.value in ends:  # as run.py: nothing fed from an end token on
                n_d, leaf = n_s, False
            toks = [out[-1]] + list(d)[:n_d] + ([lt.value] if leaf else [])
            g = self.step_n(toks) if ch is None else step_ch(toks, ch, n_d, leaf, ld.value)
            cost.add(n_d + 1 + leaf, time.time() - t2)
            k = 0
            while k < n_d and d[k] == g[k]:
                k += 1
            kept = leaf and k == ld.value - 1 and g[k] == lt.value  # the leaf kept: its depth's tokens, then its own next one
            gk = g[:ld.value] + [g[n_d + 1]] if kept else g[:k + 1]
            keep = min(next((q + 1 for q in range(len(gk)) if gk[q] in self.eos_ids), len(gk)), cap - len(out))
            q = stopper.cut(out, gk[:keep]) if stopper else None
            if q:
                keep, stopped = q, "stop"
            if budget is not None and budget[1] not in out:  # the thinking budget: no reasoning token past it
                q = next((i + 1 for i in range(keep) if gk[i] == budget[1]), None)
                if q is None and len(out) + keep >= budget[0]:
                    keep, stopped = max(budget[0] - len(out), 1), "think_budget"
            self.check(self.lib.stbl_rollback_path(self.m, keep, int(kept and keep == len(gk)), k, g[k] if k < n_d else -1))
            if ch is not None:
                ch.took((list(range(ld.value)) + [n_d + 1] if kept else list(range(k + 1)))[:keep])
            passes += 1
            self.mets.verify(n_d, k, keep)
            out += gk[:keep]
            if emit:
                emit(out)
            if self.repeat and looping(out, *self.repeat):
                stopped = "repetition"
                log(f"{sess.sid}: stopped after {len(out)} tokens: the last {self.repeat[1]} repeat with a period of at most {self.repeat[0]}")
                break
        dec_s = time.time() - t0
        fed = self.prefilled(sess, len(feed), pre_s, ck_s, fed_before)
        for name, v in (("request_prefill_time_seconds", fed["prefill_s"] if fed_before is not None else None),
                        ("request_decode_time_seconds", dec_s),
                        ("request_prompt_tokens", pos0 + len(feed)), ("request_generation_tokens", len(out)),
                        ("prefill_tokens_per_second", fed["prefill_tokens"] / fed["prefill_s"] if fed["prefill_s"] > 0 else None),
                        ("decode_tokens_per_second", (len(out) - 1) / dec_s if dec_s > 0 and len(out) > 1 else None)):
            if v is not None:
                self.mets.observe(name, v)
        h1, m1 = self.misses()
        c = self.counters  # for /metrics
        c["gen_tokens"] += len(out)
        c["decode_s"] += dec_s
        self.hits_misses, self.last_tok_s = (h1, m1), (len(out) - 1) / dec_s if dec_s > 0 else 0.0
        sess.pending = [out[-1]] + ([] if out[-1] in self.eos_ids or stopped == "think_budget" else [self.eos])  # as bench_suite.py:
        # a cut turn ends with EOS; one stopped at its thinking budget goes on (chat feeds the end of the thinking next)
        sess.hist.extend(ids)
        sess.hist.extend(out + sess.pending[1:])
        sess.turns += 1
        st = {"prompt_tokens": pos0 + len(feed), "cached_tokens": pos0 - (fed_before or 0), **fed,
              "gen_tokens": len(out), "decode_s": round(dec_s, 3),
              "decode_tok_s": round((len(out) - 1) / dec_s, 3) if dec_s > 0 else None, "passes": passes,
              "misses_per_token": round((m1 - m0) / max(len(out) - 1, 1), 2), "eos": out[-1] in self.eos_ids, "stopped": stopped,
              "stop_reason": stopper.hit if stopped == "stop" else None,
              "pos": self.pos() + len(sess.pending), **({"images": len(spans)} if spans else {})}
        if ch is not None and ch.gpu[0]:
            st["sample_gpu"] = dict(zip(("rounds", "full_head_rounds", "rows_valued", "candidates"), ch.gpu))
        if ch is not None and ch.r:
            st["draft_accept_ratio"], st["lenient_tokens"] = ch.r, ch.lenient
            log(f"{sess.sid}: draft accept ratio {ch.r:g}: {ch.lenient} of {len(out)} tokens taken leniently, {passes} verify forwards")
        return out, st

    def prefilled(self, sess, n, pre_s, ck_s, fed_before):
        """What a request prefilled, counted here alone for its statistics, the log and /metrics: the tokens fed, a new system
        prompt snapshot's (fed_before) with the turn's n, and the seconds they took, without the ck_s of pre_s that saved
        checkpoints. fed_before None: nothing."""
        n, s = (0, 0.0) if fed_before is None else (n + fed_before, pre_s - ck_s + (sess.prefix_s if fed_before else 0.0))
        self.counters["prompt_tokens"] += n
        self.counters["prefill_s"] += s
        return {"prefill_tokens": n, "prefill_s": round(s, 3), "checkpoint_s": round(ck_s, 3)}

    def prefill_stopped(self, sess, feed, ids, pos0, fed_before, pre_s, ck_s):
        """A turn stopped in its prefill, between two pieces, kept as a turn cut in its answer is: the session goes on from
        what the engine has (the prompt fed so far), the rest of the prompt pending (fed first by the next turn) and the answer
        empty, closed with EOS as a cut answer is (out = [EOS], nothing generated)."""
        k = self.pos() - pos0  # the tokens fed of this turn's feed
        sess.pending = list(feed[k:]) + [self.eos]
        sess.hist.extend(ids)
        sess.hist.append(self.eos)
        sess.turns += 1
        log(f"{sess.sid}: stopped in the prefill after {k} of {len(feed)} tokens")
        st = {"prompt_tokens": pos0 + len(feed), "cached_tokens": pos0 - (fed_before or 0),
              **self.prefilled(sess, k, pre_s, ck_s, fed_before),
              "gen_tokens": 0, "decode_s": 0.0, "decode_tok_s": None, "passes": 0, "misses_per_token": 0.0,
              "eos": False, "stopped": "client left", "stop_reason": None, "pos": self.pos() + len(sess.pending), "prefill_stopped": k}
        return [self.eos], st

    def max_len(self):
        """The longest sequence a request can ask for (prompt and completion): the context less the 8 positions a verify
        forward may write past the last token it keeps."""
        return self.ctx - 8

    def limit(self, n_prompt, cap):
        """The completion's token budget for a prompt of n_prompt tokens: cap, or (None) what the context leaves; a request
        that does not fit: ValueError in vLLM's words (400)."""
        n = self.max_len()
        if n_prompt >= n:
            raise ValueError(f"This model's maximum context length is {n} tokens. However, your request has {n_prompt} input tokens. "
                             "Please reduce the length of the input messages.")
        if cap is None:
            return n - n_prompt
        if n_prompt + cap > n:
            raise ValueError(f"'max_tokens' or 'max_completion_tokens' is too large: {cap}. This model's maximum context length is "
                             f"{n} tokens and your request has {n_prompt} input tokens ({cap} > {n} - {n_prompt}).")
        return cap

    @staticmethod
    def cap_of(req, default=None):
        """The request's max_completion_tokens or max_tokens (default when neither: None, what the context leaves)."""
        v = req.get("max_completion_tokens") if req.get("max_completion_tokens") is not None else req.get("max_tokens")
        if v is None:
            return default
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"max_tokens must be at least 1, got {v}.")
        return v

    def shift_turns(self, msgs, tools, think, cap, n0, *new):
        """Context shift: msgs without their earliest turns (a user message and what follows it up to the next one; the
        leading system message and the tools stay), the fewest that bring the prompt to (1 - shift_ratio) of the context and
        leave room for max_tokens; (msgs, None) when even the last turn alone does not fit (the usual 400 follows). The
        shorter conversation is then prefilled as any request (from the system prefix snapshot): the engine's state cannot
        drop tokens from its middle (the linear-attention layers' recurrent state sums them all up, the rest hold positions).
        A candidate's tokens: its rendering tokenized, or on a model that makes its own ids, its encoder's ids.
        The fewest turns are found by halving (a prompt only gets shorter as more of its earliest turns go): log2(turns)
        candidates encoded, not one per turn (each one the whole conversation: quadratic in its turns)."""
        head = 1 if msgs and msgs[0].get("role") == "system" else 0
        target, n = self.max_len() * (1 - self.shift_ratio), self.max_len()
        js = [i for i in range(head, len(msgs)) if msgs[i].get("role") == "user"][1:]
        lo, hi, found = 0, len(js), None
        while lo < hi:  # the first candidate that fits
            mid = (lo + hi) // 2
            M2 = self.with_tools(msgs[:head] + msgs[js[mid]:], tools)[0]
            k = len(self.native(self.E.encode_ids, M2, think, None, *new) if self.E.native_ids else self.tok.encode(self.enc(M2, think, *new)))
            k += sum(self.vis.tokens(i) - 1 for i in self.images_of(M2))  # an image takes its placeholders, not the one pad
            if k <= target and (cap is None or k + cap <= n):
                hi, found = mid, k
            else:
                lo = mid + 1
        if found is None:
            return msgs, None
        return msgs[:head] + msgs[js[lo]:], {"dropped_messages": js[lo] - head, "dropped_tokens": n0 - found}

    def infill_ids(self):
        """The ids of the model's fill-in-the-middle markers (its chat.py's infill); ValueError for a model without."""
        ids = [self.tok.encode(x, add_special_tokens=False) for x in getattr(self.E.chat, "infill", ())]
        if not ids or any(len(x) != 1 for x in ids):
            raise ValueError("suffix is not supported on this model: its publisher documents no fill-in-the-middle prompt for it")
        return [x[0] for x in ids]

    def think_end_id(self):
        """The end-of-thinking token (where a response_format starts in thinking mode); ValueError when it is not one token."""
        ids = self.tok.encode(self.E.thinking_end, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("response_format with thinking: this model's end of thinking is not one token")
        return ids[0]

    # ---- chat
    def stops_after(self, req, think):
        """What a request's stop strings count after (answer_at's `after`): the marker the model opens its answer with, else the end
        of the thinking, "" without thinking; None, from the start of the output, where the reply goes on with the last message (its
        thinking closed, its answer begun in the prompt)."""
        if req.get("continue_final_message"):
            return None
        return self.E.answer_open or (self.E.thinking_end if self.E.thinks(think) else "")

    @staticmethod
    def reply_think(req, think):
        """The thinking mode the reply is read in: think, or none where it goes on with the last message (its thinking is closed)."""
        return "chat" if req.get("continue_final_message") else think

    def stopper_of(self, req, think):
        """A chat request's Stopper."""
        return Stopper.of(req, self.tok, self.stops_after(req, think))

    def think_of(self, req):
        return self.with_levels(think_mode(req, self.default_kwargs))

    def with_levels(self, think):
        """thinking_mode think; on a model without reasoning efforts (its model.json lists no "efforts") without the level, so thinking
        stays on, said once."""
        mode, _, effort = think.partition(":")
        if not effort or model_registry.MODELS[self.E.model_type].get("efforts"):
            return think
        if not self.said_no_levels:
            self.said_no_levels = True
            log(f"this model has no reasoning efforts: {effort!r} is read as thinking on, without a level")
        return mode

    def sampler_of(self, req, choice=0):
        """The request's Sampler (None: greedy), its sampling keys over the server's --override-generation-config."""
        return Sampler.of({**self.default_gen, **{k: req[k] for k in SAMPLING_KEYS if req.get(k) is not None},
                           "seed": req.get("seed")}, choice)

    def ratio_of(self, req):
        """The request's draft_accept_ratio (else --draft-accept-ratio) when below 1; None at 1 (drafts accepted only when
        they are the model's own tokens: the plain path). ValueError outside (0, 1]."""
        v = req.get("draft_accept_ratio")
        v = self.accept_ratio if v is None else v
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1:
            raise ValueError(f"draft_accept_ratio must be a number in (0, 1], got {v!r}")
        return float(v) if v < 1 else None

    def check_text(self, text, ctx=True):
        """A ValueError (400) for a prompt's text not to be tokenized, whose memory grows with it: with ctx, one longer than --ctx
        tokens can cover (vLLM's check and its words); one that takes more memory than is left now (mem_left)."""
        n, left = self.max_len(), mem_left()
        if ctx and self.tok_chars and len(text) > n * self.tok_chars:
            raise ValueError(f"This model's maximum context length is {n} tokens. However, your request has at least "
                             f"{-(-len(text) // self.tok_chars)} input tokens ({len(text)} characters). Please reduce the length of the input messages.")
        if left is not None and 4 * len(text) * self.tok_bytes > left:
            need = len(text.encode("utf-8", "surrogatepass")) * self.tok_bytes
            if need > left:
                raise ValueError(f"the request's text ({len(text)} characters) takes about {need / GiB:.2f} GiB of memory to tokenize, "
                                 f"{left / GiB:.2f} GiB may be taken now; a larger --reserve leaves more")

    def enc(self, msgs, think, *new):
        try:
            return self.E.encode(msgs, think, *new)
        except SHAPE_ERRORS as e:
            raise ValueError(f"the chat template cannot render these messages ({type(e).__name__}: {e})") from None

    def native(self, fn, *a):
        """A call into the model's own id encoder (Format.encode_ids / history_ids / prefix_ids where its chat.py makes the
        ids), one at a time, under the tokenizer's lock (--parallel: LockedTok's), so one text is tokenized at a time."""
        with self.ids_lock:
            return fn(*a)

    @staticmethod
    def new_turn(M, cont):
        """What enc and E.encode_ids take besides for messages M: that the reply is a new turn after a last assistant message
        (continue_final_message false, or a tool call without its result), not the rest of it."""
        return (True,) if not cont and M and M[-1].get("role") == "assistant" else ()

    def rendered(self, M, think, cont):
        """The prompt's text for messages M; cont (continue_final_message): up to the end of the last message, without the token
        that ends the turn (a template that writes none: all of it)."""
        text, end = self.enc(M, think, *self.new_turn(M, cont)), self.E.eos_token
        return text.rstrip("\n").removesuffix(end) if cont and text.rstrip("\n").endswith(end) else text

    def msgs_ids(self, M, think, text, cont):
        """The ids of the prompt for messages M (text: rendered's): the model's own encoder's where it makes them, else text
        tokenized."""
        return self.native_prompt(M, think, cont) if self.E.native_ids else self.tok.encode(text)

    def native_prompt(self, M, think, cont):
        """The ids of the prompt for messages M from the model's own encoder; cont (continue_final_message): up to its last
        end-of-turn token, as the text is cut (rendered)."""
        ids = self.native(self.E.encode_ids, M, think, None, *self.new_turn(M, cont))
        if cont:
            e = self.tok.encode(self.E.eos_token, add_special_tokens=False)
            i = max((j for j in range(len(ids) - len(e) + 1) if ids[j:j + len(e)] == e), default=len(ids))
            ids = ids[:i]
        return ids

    def placed(self, msgs):
        """msgs with their system messages placed for this model's template (place_system, --mid-system). A developer message
        (OpenAI's newer name for a system message) goes to a template that takes that role as it is (keeps_developer), and is
        a system message for one that refuses it. Their tool calls are checked first (check_calls)."""
        check_calls(msgs)
        try:
            msgs = [{k: v for k, v in m.items() if k not in INTERNAL_KEYS} if isinstance(m, dict) and not INTERNAL_KEYS.isdisjoint(m)
                    else m for m in msgs]  # a client's message carries none of serve's own keys
            msgs = [one_reasoning(m) for m in msgs]
            if not self.dev_keeps:
                msgs = [{**m, "role": "system"} if m.get("role") == "developer" else m for m in msgs]
            return place_system(msgs, self.mid_system, self.mid_keeps)
        except SHAPE_ERRORS as e:
            raise ValueError(f"messages: a value the chat format cannot read ({type(e).__name__}: {e})") from None

    # ---- images (the model's vision_serve.py)
    def images_of(self, msgs):
        """the prompt's images in the chat template's order (prepared: decoded, resized, patched); [] for none. On a model without
        vision_serve.py any image, video or audio part is a ValueError (media_parts)."""
        mod = model_registry.vision_module(CKPT) if any(isinstance(m.get("content"), (list, tuple)) for m in msgs) else None
        if mod is None and media_parts(msgs):
            raise ValueError(f"{media_parts(msgs)[0]} parts: the server takes text only on this model")
        srcs = mod.sources(msgs) if mod is not None else []
        if not srcs:
            return []
        if self.max_images is not None and len(srcs) > self.max_images:  # before any is decoded (vLLM's words)
            raise ValueError(f"At most {self.max_images} image(s) may be provided in one prompt: this one has {len(srcs)} (--max-images).")
        if self.vis is None:
            why = model_registry.images_refused(CKPT)
            if why:
                raise ValueError(f"images: {why}")
            self.vis = mod.Images(CKPT, self.lib, self.m)
            getattr(self.vis, "set_ctx", lambda c: None)(self.ctx)  # the images' memory bounds (vision_mem.py)
        return self.vis.prepare(srcs)

    def expand(self, ids, imgs):
        return self.vis.expand(ids, imgs) if imgs else ids

    def npad(self, ids):
        """image placeholders in ids (one an image before expansion)"""
        return 0 if self.vis is None else sum(1 for i in ids if i == self.vis.cfg.image_token_id)

    @staticmethod
    def with_tools(msgs, tools):
        if not tools:
            return msgs, 0
        if msgs and msgs[0].get("role") == "system":
            return [{**msgs[0], "tools": tools}] + msgs[1:], 0
        return [{"role": "system", "content": "", "tools": tools, "tools_only": True}] + msgs, 1

    def chat(self, req, sid, emit, given=True, alive=None):
        """One chat turn in conversation sid. given (the request named it): it goes on from sid's session when the prompt's
        tokens start with its tokens or a checkpoint's; not given: from the kept session whose tokens (or a checkpoint's) the
        prompt starts with (the longest), if any. Otherwise a new sequence, from a prefix snapshot when one fits.
        st["conversation_id"]: the session used. The time to the first token, in parts: st["setup_s"], what the request takes
        besides feeding tokens (the prompt's template and tokens, finding the sequence it goes on from and its state, the
        checkpoint, st["checkpoint_s"]; not the wait for other requests), and st["prefill_s"], the seconds the
        st["prefill_tokens"] tokens took (prefilled)."""
        t_in, w_in, req = time.time(), self.waited(), continued(req)
        msgs, tools = self.placed(req["messages"]), req.get("tools") or None
        think = self.think_of(req)
        cap = self.cap_of(req)
        sampler = self.sampler_of(req, int(req.get("_choice") or 0))
        k = logprobs_of(req)
        gram = json_constraint.response_format(req.get("response_format"))
        so = grammar_constraint.of_request(req)  # choice, regex, grammar, json (vLLM's and llama.cpp's fields)
        if so:
            if gram:
                raise ValueError("structured outputs (choice, regex, grammar, json) do not go with response_format")
            gram = so
        held = self.E.held_tools(prompt_tools(req))  # what a call is held to; with "none" there is none, and no tool is looked at
        gen_opts.check_schemas(held)
        forced = gen_opts.forced_tools(held, req.get("tool_choice"), req.get("parallel_tool_calls", True))
        if forced:  # the reply is JSON for the calls
            if gram:
                raise ValueError("tool_choice that forces a call does not go with response_format")
            gram = json_constraint.Grammar(json_constraint.compile_schema(forced[0], "tools"))
        cons = Constraint(gram, self.tok, self.eos_ids, self.think_end_id() if self.E.thinks(self.reply_think(req, think)) else None,
                          getattr(self.E.tools, "opens", None) if held and not forced and getattr(gram, "json", False) else None) if gram else None
        ratio = self.ratio_of(req)
        if sampler is not None and (sampler.miro or sampler.xtc_p) and (ratio or (cons and sampler.miro)):
            raise ValueError("mirostat / xtc_probability do not go with draft_accept_ratio below 1, nor mirostat with a constrained reply")
        stopper = self.stopper_of(req, think)
        proc = gen_opts.LogitProc.of(req, self.tok, self.eos_ids, stopper.ids if stopper else ())
        ch = self.last_choice = (Choice(sampler, k, cons, ratio, self.eos_ids, proc) if sampler or k is not None or cons or ratio or proc
                                 else None)
        tools = prompt_tools(req)
        M, off = self.with_tools(msgs, tools)
        old = self.store.get(sid) if given else None
        imgs = self.images_of(M)  # before the template renders them: a model without images refuses them all alike
        cont, nat = req["continue_final_message"], self.E.native_ids  # vLLM's: the last (assistant) message is the start of the reply
        ids, how, text = None, None, self.rendered(M, think, cont)
        on = self.shift_on if req.get("context_shift") is None else bool(req["context_shift"])
        self.check_text(text, ctx=not on)
        # the model's own encoder's ids (its segments tokenized one by one) where it makes them, not the text's
        full = self.expand(self.msgs_ids(M, think, text, cont), imgs)
        shift = None
        if on and len(full) + (cap or 0) > self.max_len():
            msgs, shift = self.shift_turns(msgs, tools, think, cap, len(full), *self.new_turn(M, cont))
            if shift:
                M, off = self.with_tools(msgs, tools)
                text = self.rendered(M, think, cont)
                imgs = self.images_of(M)
                full = self.expand(self.msgs_ids(M, think, text, cont), imgs)
                log(f"{sid}: context shift: dropped the first {shift['dropped_messages']} messages after the system prompt "
                    f"({shift['dropped_tokens']} tokens), {len(full)} left")
        spans = self.vis.spans(full, imgs) if imgs else []
        self.limit(len(full), cap)  # before any session is touched (the turn checks the exact length again)
        ckpt_at, marks = 0, ()
        if ids is None:  # a named conversation: only its own session's tokens and checkpoints are looked at
            kw = {"imgs": spans} if spans else {}
            hit, at = (self.store.by_tokens(full, among=[old], **kw) if old else (None, False)) if given else self.store.by_tokens(full, **kw)
            if hit is not None:
                sess = self.store.put(hit)
                self.switch_to(sess, at)
                ids, how = self.resume_feed(sess, full), ("resumed at message checkpoint" if isinstance(at, tuple) else
                                                          "resumed at checkpoint" if at else "resumed" if given else "resumed by tokens")
                if self.tiered_kv and len(sess.pending) == len(sess.hist):  # nothing of it is in the engine (load_spill)
                    how = "fresh"
                self.mark_n[1] += isinstance(at, tuple)
            else:
                sess = self.session(sid, True)
                if nat:  # the model's own prefix ids (none without its prefix_ids: no prefix snapshot, not from the text)
                    pids = self.native(self.E.prefix_ids, M, think)
                else:
                    pt = self.E.prefix(M, think)
                    pids = self.tok.encode(pt) if pt else None
                ids, pre = self.start(sess, full, pids)
                how = "fresh" + (f", prefix {pre}" if pre else "")
            if nat:  # the model's own history ids (none without its history_ids: no checkpoint, not from the text)
                try:
                    hb = self.native(self.E.history_ids, M, think) if self.prompt_ckpt and not cont else None
                except (ValueError, NotImplementedError):  # (as mark_cuts: no checkpoint then)
                    hb = None
            else:
                h = self.E.history(M, think) if self.prompt_ckpt else None
                hb = self.tok.encode(h) if h and text.startswith(h) else None
            if hb:
                hb = self.expand(hb, imgs[:self.npad(hb)])
            if hb:  # the checkpoint goes where the history ends (the generation prompt is not kept)
                pos0 = len(sess.hist) - len(sess.pending)
                if pos0 < len(hb) < len(full) and full[:len(hb)] == hb:
                    ckpt_at = self.ckpt_at(len(hb), pos0)
            if self.mark_on:
                marks = self.mark_cuts(sess, M, think, text, full, len(sess.hist) - len(sess.pending), ckpt_at, imgs)
        self.last_sid = sess.sid
        self.counters["resumed" if how.startswith("resumed") else "fresh"] += 1
        B = gen_opts.think_budget_of(req, self.think_budget) if self.E.thinks(self.reply_think(req, think)) else None
        budget = (max(B, 1), self.think_end_id()) if B is not None else None
        new = [x for x in spans if x[0] >= len(sess.hist)]  # the images this turn feeds
        if [x[2] for x in sess.imgs + new] != [x[2] for x in spans]:  # the images the sequence holds and the prompt's
            raise RuntimeError(f"{sess.sid}: the sequence's images do not match the prompt's")
        fed_before = len(sess.hist) if how in ("fresh, prefix new", "fresh, prefix not saved") else 0
        setup = time.time() - t_in - (sess.prefix_s if fed_before else 0) - (self.waited() - w_in)
        out, st = self.turn(sess, ids, cap, emit, fed_before, ckpt_at, ch, alive, stopper, budget,
                            marks, bool(req.get("stream")), new, imgs)
        setup += st["checkpoint_s"] - sess.ckpt_wait
        if st["stopped"] == "think_budget":
            out, st = self.close_thinking(sess, out, st, cap, emit, ch, alive, stopper)
        sess.msgs, sess.tools, sess.think = [dict(m) for m in msgs], tools, think
        st["how"], st["conversation_id"], st["context_shift"], st["setup_s"] = how, sess.sid, shift, round(setup, 3)
        if sampler:
            st["seed"] = sampler.seed
        return out, st

    def close_thinking(self, sess, out, st, cap, emit, ch, alive, stopper):
        """The thinking budget reached (the turn stopped there, its last token pending): the end of the thinking
        (gen_opts.think_close) is fed as if written, and the answer is generated after it in a second turn; the output is
        the reasoning, that text and the answer. Only whether the thinking goes on is decided: the answer is the model's."""
        close = self.tok.encode(gen_opts.think_close(self.E.thinking_end), add_special_tokens=False)
        left = None if cap is None else cap - len(out) - len(close)
        info = {"budget": len(out), "closed": True}
        if left is not None and left < 1:  # no room for an answer: a cut turn, as any other
            sess.pending.append(self.eos)
            sess.hist.append(self.eos)
            st.update(stopped=None, think_budget={**info, "closed": False})
            return out, st
        if ch is not None and ch.cons is not None:
            ch.cons.state = ch.cons.begin  # the end of the thinking is in: a response_format starts here
        if stopper and stopper.after == self.E.thinking_end:  # (not a marker the model is still to open its answer with)
            stopper.answer()
        head = out + close
        out2, st2 = self.turn(sess, close, left, (lambda o: emit(head + o)) if emit else None, None, ch=ch, alive=alive, stopper=stopper)
        st2.update({k: st[k] for k in ("prompt_tokens", "cached_tokens", "prefill_tokens", "prefill_s", "checkpoint_s")},
                   gen_tokens=len(head) + len(out2), think_budget=info)
        return head + out2, st2

    def parse(self, out, think, tools=None, calls=True, stop=None, after=None, goes_on=False):
        """The completion out as a message; tools (the request's) type the call arguments; calls False (tool_choice "none"):
        no calls, their text stays in the content; stop (st["stop_reason"]): the text ends before that stop string (the first from
        answer_at on; after: stops_after's), or without that stop token. The reasoning is text up to the end of the thinking, whatever
        it says: a marker of the format in it is not read as one. goes_on: the text goes on with the last message, and keeps the
        white space it starts with. What a call is and what is left of one that was cut:
        tool_calls.read."""
        E, seen = self.E, None
        text, ended = said(self.tok, self.eos_ids, out, (stop,) if isinstance(stop, int) else ())
        if isinstance(stop, str) and (i := text.find(stop, answer_at(text, after))) >= 0:
            text, seen = text[:i], text
        own, thinks, given = E.stream_parts(text + E.eos_token, think) is not None, E.thinks(think), None
        if not own and E.thinking_end in text:  # the reasoning as the model's own parser gives it (its white space)
            try:
                m = E.parse(text[:text.index(E.thinking_end)] + E.thinking_end + E.eos_token, think)
                if thinks or E.thinking_end not in (m["content"] or ""):  # (with thinking off: when the model's parser takes it for the end of one)
                    given, thinks = m["reasoning_content"], True
            except Exception:  # noqa: BLE001  (DeepSeek's refuses a marker in the reasoning)
                pass
        r, _, parts = sections(E, text, "ended" if ended and seen is None else "cut", think, thinks, tools, calls, seen)
        content, r = "".join(v for k, v in parts if k == "content"), r if given is None else given
        if E.trims and not goes_on:
            content, r = content.strip(), r.strip()
        found = [v for k, v in parts if k == "tool_calls"]
        return {"role": "assistant", "content": content, "reasoning_content": r,
                "tool_calls": [{**c, "function": {**c["function"], "arguments": tool_calls.arguments_text(c)}, "id": f"call_{uuid.uuid4().hex[:24]}", "index": i}
                               for i, c in enumerate(found)]}

    # ---- cache manifest, prefix snapshots on disk
    def manifest_path(self):
        return os.path.join(self.state_dir, "cache-manifest.json")

    def save_manifest(self):
        n = self.lib.stbl_cache_keys(self.m, None, 0)
        keys = (ctypes.c_uint64 * n)()
        n = self.lib.stbl_cache_keys(self.m, keys, n)
        write_json(self.manifest_path(), {"model": MODEL, "time": time.time(), "keys": list(keys[:n])})
        return n

    def prefix_dir(self):
        """The prefix snapshots' directory: one per engine build, checkpoint directory and fingerprint (session_files.fingerprint)."""
        tag = hashlib.sha256((os.path.abspath(self.ckpt_path) + "\n" + self.fp).encode()).hexdigest()[:12]
        return os.path.join(self.state_dir, "prefixes", f"{self.lib_md5[:12]}-{tag}")

    def save_prefixes(self):
        d = self.prefix_dir()
        os.makedirs(d, exist_ok=True)
        own_p = os.path.join(d, "owner.json")  # what session_files.prune_prefixes and load_prefixes read
        try:
            own = json.load(open(own_p))
        except (OSError, ValueError):
            own = {"model": os.path.abspath(self.ckpt_path), "lib_md5": self.lib_md5, "fp": self.fp, **self.fp_detail}
        sums, new = own.setdefault("sha256", {}), False  # each snapshot's sha256, checked when it is read back
        for key, buf in self.prefixes.items():
            p = os.path.join(d, f"{key}.bin")
            if not os.path.exists(p) or key not in sums:  # (one saved before the checksum, or not checked: written again)
                sums[key], new = session_files.durable_write(p, buf), True
        if new or not os.path.exists(own_p):
            session_files.durable_write(own_p, json.dumps(own, ensure_ascii=False, indent=1).encode())

    def load_prefixes(self):
        root = os.path.join(self.state_dir, "prefixes")
        if old := session_files.old_prefixes(root, os.path.abspath(self.ckpt_path), self.fp, self.lib_md5):
            n, size = sum(x[1] for x in old), sum(x[2] for x in old)
            if not self.keep_old_prefixes:
                session_files.prune_prefixes(root, os.path.abspath(self.ckpt_path), self.fp, self.lib_md5)
            log(old_prefixes_line(n, size, root, removed=not self.keep_old_prefixes))
        d = self.prefix_dir()
        if not os.path.isdir(d):
            return
        try:
            sums = json.load(open(os.path.join(d, "owner.json"))).get("sha256") or {}
        except (OSError, ValueError, AttributeError):
            sums = {}
        for f in sorted(os.listdir(d), key=lambda f: os.path.getmtime(os.path.join(d, f))):
            if f.endswith(".bin") and len(self.prefixes) < self.max_prefixes:
                path = os.path.join(d, f)
                # a cache file that cannot be trusted is removed (the prefix is prefilled again when seen, then saved with its checksum)
                if f[:-4] not in sums:
                    session_files.remove_snapshot(path)
                    log(f"prefix snapshot {path} removed: it has no checksum (saved before snapshots were checked); the prefix is "
                        "prefilled again")
                    continue
                if self.tiered_kv:
                    buf = None  # a previous rejected image is not charged to stored_bytes()
                    try:
                        with open(path, "rb") as src:
                            size = os.fstat(src.fileno()).st_size
                            if size > self.store.budget - self.stored_bytes():
                                log(f"prefix snapshot {f} not used: {size} bytes exceed the remaining --session-budget-gib")
                                continue
                            buf = np.fromfile(src, np.uint8, count=size)
                    except (OSError, MemoryError, OverflowError, ValueError) as e:
                        log(f"prefix snapshot {f} not used: {e}")
                        continue
                else:
                    buf = np.fromfile(path, np.uint8)
                if session_files.sha256_of(buf) != sums[f[:-4]]:
                    session_files.remove_snapshot(path)
                    log(f"prefix snapshot {path} removed: it does not match its checksum; the prefix is prefilled again")
                    continue
                try:  # longer than ctx, or another state format: the load refuses, the prefix is prefilled again when seen
                    self.load_state(buf)
                    self.prefixes[f[:-4]] = buf
                except RuntimeError as e:
                    log(f"prefix snapshot {f} not used: {e}")
        self.lib.stbl_reset(self.m)

    def warm(self, stop):
        """Reads the manifest's experts into free cache slots, 32 at a time, yielding to requests."""
        try:
            keys = json.load(open(self.manifest_path()))["keys"]
        except (OSError, ValueError, KeyError):
            return
        t0, done, i = time.time(), 0, 0
        while i < len(keys) and not stop.is_set():
            if self.waiting:
                time.sleep(0.05)
                continue
            with self.exclusive(request=False):
                if self.lib.stbl_cache_free_slots(self.m) <= 0:
                    break
                chunk = keys[i:i + 32]
                n = self.lib.stbl_cache_warm(self.m, (ctypes.c_uint64 * len(chunk))(*chunk), len(chunk))
            if n < 0:
                log(f"warm: {self.lib.stbl_error(self.m).decode()}")
                break
            done, i = done + n, i + 32
        self.counters["warmed"] = done
        log(f"warm: read {done} experts of the manifest's {len(keys)} in {time.time() - t0:.1f}s")

    def stats(self):
        h, mi = self.misses()
        return {"model": MODEL, "ctx": self.ctx, "load_s": round(self.load_s, 1), "pos": self.pos(), "current": self.cur is not None,
                "sessions": len(self.sessions), "prefixes": len(self.prefixes), "stored_mib": round(self.stored_bytes() / 2**20, 1),
                "budget_mib": round(self.budget / 2**20), "expert_hits": h, "expert_misses": mi,
                "free_cache_slots": self.lib.stbl_cache_free_slots(self.m), "rss_gib": round(rss() / GiB, 2),
                **({"message_checkpoints": sum(len(s.marks) for s in self.sessions.values()), "message_checkpoint_gap": self.mark_gap(),
                    "message_checkpoints_saved": self.mark_n[0], "message_checkpoints_used": self.mark_n[1]} if self.mark_on else {}),
                **({"spill_mib": round(self.store.spill.used / 2**20, 1), **self.store.spill.counts} if self.store.spill else {}),
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in self.counters.items()}}


def rss():
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:  # no procfs on macOS
        pass
    return 0


def session_disk(gib, parallel):
    """--session-disk-gib as given (None: unset) -> (GiB, error or None): unset, 16 for one sequence at a time, 0 with --parallel N
    (said in a line); set, as given, but with --parallel N only 0"""
    if gib is None:
        if parallel > 1:
            log("sessions past --session-budget-gib are dropped: --session-disk-gib is for one sequence at a time, not --parallel N")
            return 0.0, None
        return 16.0, None
    if gib and parallel > 1:
        return gib, "--session-disk-gib is for one sequence at a time (no --parallel N)"
    return gib, None


def size_text(size):
    """bytes as the lines at start say them: GiB, MiB or KiB"""
    return (f"{size / 2**30:.1f} GiB" if size >= 2**30 else f"{round(size / 2**20)} MiB" if size >= 2**20 else
            f"{max(1, round(size / 2**10))} KiB")


def old_prefixes_line(n, size, root, removed=True):
    """the line at start for the prefix snapshots of other engine builds of this model: removed, or kept (--keep-old-prefixes)"""
    amount = size_text(size)
    what = ("1 prefix snapshot that another engine build of this model saved" if n == 1 else
            f"{n} prefix snapshots that other engine builds of this model saved")
    if removed:
        return f"removed {what} and this build cannot load ({amount}, in {root}); start with --keep-old-prefixes to keep them"
    return f"kept {what} and this build cannot load ({amount}, in {root}; --keep-old-prefixes)"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".part", path)


ERROR_TYPES = {401: "authentication_error", 503: "unavailable_error"}
ANTHROPIC_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error", 503: "overloaded_error"}


def error(code, msg):
    """An OpenAI-style error body."""
    return {"error": {"message": msg, "type": ERROR_TYPES.get(code, "invalid_request_error" if code < 500 else "server_error"),
                      "code": code}}


def anthropic_error(code, msg):
    return {"type": "error", "error": {"type": ANTHROPIC_ERROR_TYPES.get(code, "api_error"), "message": msg}}


REMINDER = ("<system-reminder>\n", "\n</system-reminder>")  # a later system message as a user message (place_system)
# the keys serve puts on a message for the chat format, after Engine.placed took a request's messages without them: the
# request's tools on the leading system message, and the mark of the empty system message that only carries them (with_tools)
INTERNAL_KEYS = frozenset(("tools", "tools_only"))


def system_text(m):
    """A system message's text: its content string, or its text parts joined (as the chat templates join them); a part of
    another type (an image, Anthropic's tool_addition) is a ValueError."""
    c = m.get("content")
    if c is None or isinstance(c, str):
        return c or ""
    if not isinstance(c, list):
        raise ValueError("a system message's content must be a string or a list of text parts")
    bad = [p.get("type") if isinstance(p, dict) else type(p).__name__ for p in c if not (isinstance(p, dict) and p.get("type") == "text")]
    if bad:
        raise ValueError(f"a system message's content: {bad[0]} parts are not taken (text only)")
    return "".join(p.get("text") or "" for p in c)


def keeps_mid_system(fmt):
    """Whether the model's chat template renders a system message that follows a user message where it stands (no error,
    its text after the user's)."""
    u, s = "probe: the user's text", "probe: the system's text"
    try:
        t = fmt.encode([{"role": "user", "content": u}, {"role": "system", "content": s}], "chat")
    except Exception:  # noqa: BLE001  (the template refuses it)
        return False
    return u in t and s in t and t.index(u) < t.index(s)


def keeps_developer(fmt):
    """(keeps, how): whether the model's chat template takes a message of role developer, first and after a user message:
    without an error. A template that takes the role gets the message as sent and renders it its own way (a turn of its own,
    a system turn, or nothing); one that refuses it (an error) gets it as a system message (Engine.placed). how says which,
    for the log."""
    d, u = {"role": "developer", "content": "probe: the developer's text"}, {"role": "user", "content": "probe: the user's text"}
    try:
        shown = [d["content"] in fmt.encode(m, "chat") for m in ([d, u], [u, d, u])]
    except Exception as e:  # noqa: BLE001  (the template refuses it)
        return False, f"as system messages: the chat template refuses the role ({type(e).__name__}: {str(e)[:80]})"
    if not all(shown):
        return True, "as sent: the chat template drops their text"
    return True, "as sent: the chat template renders the role"


def place_system(msgs, mode, keeps):
    """Chat messages with their system messages placed for the chat template (--mid-system). The leading system messages
    (before any other) are the system prompt; a later one is a mid-conversation system message (Anthropic's role "system" in
    messages; a chat or Responses system message after the conversation has started, a developer message where it is one:
    Engine.placed).
      inline  keeps (the template renders a later system message where it stands): the messages as sent, each later system
              message's content as its text. Else the leading ones as one system message (their texts joined by a blank
              line, as /v1/responses joins them), and each later one a user message in its place:
              <system-reminder>\\nTEXT\\n</system-reminder> (one with no text: none). One between an assistant's tool calls and
              their results (the tool messages after it) goes after the last of those results.
      merge   every system message's text in the leading one, in order, joined by a blank line.
      reject  a later system message is a ValueError (the template's own answer to it, whatever the model).
    The result is a function of the messages alone, and placing it again leaves it as it is; a history resent with more
    messages after it keeps its earlier messages' text (but a system message right after tool calls whose results the
    request does not have yet: it moves after them once they come)."""
    k = next((i for i, m in enumerate(msgs) if m.get("role") != "system"), len(msgs))
    later = any(m.get("role") == "system" for m in msgs[k:])
    if mode == "reject":
        if later:
            raise ValueError("a system message after the conversation's first message: this server takes system messages at the "
                             "beginning only (--mid-system reject)")
        return msgs
    if mode == "merge":
        if not later and k <= 1:
            return msgs
        texts = [system_text(m) for m in msgs if m.get("role") == "system"]
        return [{"role": "system", "content": "\n\n".join(t for t in texts if t)}] + [m for m in msgs if m.get("role") != "system"]
    if keeps:
        if not later:
            return msgs
        return msgs[:k] + [{**m, "content": system_text(m)} if m.get("role") == "system" else m for m in msgs[k:]]
    if not later and k <= 1:
        return msgs
    out = [{"role": "system", "content": "\n\n".join(t for t in map(system_text, msgs[:k]) if t)}] if k > 1 else list(msgs[:k])
    lead, held = len(out), []

    def after(i):  # the role of the first message after i that is not a system message
        return next((x.get("role") for x in msgs[i + 1:] if x.get("role") != "system"), None)
    for i in range(k, len(msgs)):
        m = msgs[i]
        if m.get("role") == "system":
            t = system_text(m)
            prev = out[-1] if len(out) > lead else None
            gap = after(i) == "tool" and prev is not None and (prev.get("role") == "tool" or prev.get("role") == "assistant"
                                                                and bool(prev.get("tool_calls")))
            if t.strip():
                (held if gap else out).append({"role": "user", "content": REMINDER[0] + t + REMINDER[1]})
            continue
        out.append(m)
        if held and m.get("role") == "tool" and after(i) != "tool":
            out, held = out + held, []
    return out + held


def tool_results(blocks, calls, images=False):
    """A user message's content blocks after an assistant message with tool_use blocks (calls: their ids in order): its
    tool_result blocks as chat's tool messages, in the order of the calls (each one's tool_use_id pairs it), then its other
    blocks (text) as a user message. A result's content is a string or text blocks (joined by newlines); "is_error": true
    puts "Error: " before it. As Anthropic's API has it, the results come first and every call has one.
    images (the model takes images): image blocks too; such a result is a list of parts, each image in its place and the text
    blocks between two images joined by newlines, which the chat template renders as it renders a tool message's list."""
    first = next((i for i, b in enumerate(blocks) if not (isinstance(b, dict) and b.get("type") == "tool_result")), len(blocks))
    res, rest = blocks[:first], blocks[first:]
    if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in rest):
        raise ValueError("tool_result blocks come first in a user message, before its other blocks")
    by = {}
    for b in res:
        cid = b.get("tool_use_id")
        if cid not in calls:
            raise ValueError(f"tool_result tool_use_id {json.dumps(cid)} answers no tool_use of the assistant message before it "
                             f"({', '.join(calls) or 'none'})")
        if cid in by:
            raise ValueError(f"tool_use_id {json.dumps(cid)}: two tool_result blocks")
        c = b.get("content")
        if c is None:
            c = ""
        elif not isinstance(c, str):
            if not isinstance(c, list) or not all(isinstance(x, dict) for x in c):
                raise ValueError("tool_result content: a string or a list of content blocks")
            other = [x.get("type") for x in c if x.get("type") not in (("text", "image") if images else ("text",))]
            if other:
                raise ValueError(f"tool_result content: {other[0]} blocks are not taken (text only); send the result as text" if not images
                                 else f"tool_result content: {other[0]} blocks are not taken (text and image are)")
            parts = []
            for x in c:
                if x.get("type") == "text" and parts and parts[-1]["type"] == "text":
                    parts[-1] = {"type": "text", "text": parts[-1]["text"] + "\n" + x.get("text", "")}
                else:
                    parts.append({"type": "text", "text": x.get("text", "")} if x.get("type") == "text" else x)
            c = "".join(p["text"] for p in parts) if all(p["type"] == "text" for p in parts) else parts
        if b.get("is_error"):
            c = "Error: " + c if isinstance(c, str) else [{"type": "text", "text": "Error: "}] + c
        by[cid] = c
    missing = [cid for cid in calls if cid not in by]
    if missing:
        raise ValueError(f"tool_use {', '.join(missing)}: no tool_result for it in the next user message")
    out = [{"role": "tool", "tool_call_id": cid, "content": by[cid]} for cid in calls]
    return out + ([{"role": "user", "content": rest}] if rest else [])


def has_pdf(c):
    """Whether an Anthropic message's content has a PDF document block, in a tool_result too."""
    return isinstance(c, list) and any(isinstance(b, dict) and (
        b.get("type") == "document" and isinstance(b.get("source"), dict) and b["source"].get("media_type") == "application/pdf"
        or b.get("type") == "tool_result" and has_pdf(b.get("content"))) for b in c)


def anthropic_images():
    """from_anthropic's images and system_images for the model served: whether it takes images, and in a system message too (its
    vision_serve.py's SYSTEM_IMAGES)."""
    mod = model_registry.vision_module(CKPT)
    return mod is not None, getattr(mod, "SYSTEM_IMAGES", False)


def from_anthropic(req, images=False, system_images=False):
    """anthropic_messages(req, images, system_images); a value of a type it does not take: a ValueError (400)."""
    try:
        return anthropic_messages(req, images, system_images)
    except SHAPE_ERRORS as e:
        raise ValueError(f"not an Anthropic Messages request ({type(e).__name__}: {e})") from None


def anthropic_messages(req, images=False, system_images=False):
    """An Anthropic Messages request as the chat path takes it: (OpenAI-style messages, tools or None). User content blocks
    go to the encoding as they are (text, image), but for tool_result blocks, which become chat's tool messages (tool_results;
    images: the model takes image blocks in them); a system prompt with an image keeps its text and image blocks (system_images: the
    model takes one there), any other is its text; assistant text / thinking / tool_use blocks become content, reasoning_content and
    tool_calls."""
    def text(c):
        return c if isinstance(c, str) else "".join(b.get("text", "") for b in c or [] if b.get("type") == "text")
    if any(has_pdf(m.get("content")) for m in req["messages"]):  # (a client that knows the API's own words sends the PDF no more)
        raise ValueError("document parts: the server takes text and images, not files. The PDF specified was not valid for this server.")
    system = req.get("system")
    if isinstance(system, list) and any(isinstance(b, dict) and b.get("type") == "image" for b in system):
        if not system_images:
            raise ValueError("System message cannot contain images.")  # the chat template's own refusal (render_content)
        system = [b for b in system if b.get("type") in ("text", "image")]
    else:
        system = text(system)
    msgs = [{"role": "system", "content": system}] if req.get("system") else []
    for i, m in enumerate(req["messages"]):
        c = m.get("content")
        if m.get("role") == "system":  # a mid-conversation system message (placed by place_system)
            if m.get("clear_at") not in (None, "next_user_message"):
                raise ValueError(f"clear_at {json.dumps(m.get('clear_at'))}: \"next_user_message\" is the one taken")
            if not c or m.get("clear_at") and any(x.get("role") == "user" for x in req["messages"][i + 1:]):
                continue  # renders nothing: no content (an effort-only message), or turn-scoped and a later user message is there
        if m.get("role") != "assistant" or isinstance(c, str):
            calls = [x["id"] for x in (msgs[-1].get("tool_calls") or [])] if msgs and msgs[-1].get("role") == "assistant" else []
            if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
                if m.get("role") != "user":
                    raise ValueError("tool_result blocks go in a user message")
                msgs.extend(tool_results(c, calls, images))
            else:
                msgs.append({"role": m.get("role"), "content": c})
            continue
        a = {"role": "assistant", "content": text(c)}
        r = "".join(b.get("thinking", "") for b in c if b.get("type") == "thinking")
        if r:
            a["reasoning_content"] = r
        calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}}
                 for b in c if b.get("type") == "tool_use"]
        if calls:
            a["tool_calls"] = calls
        msgs.append(a)
    for t in req.get("tools") or []:  # (a tool without input_schema is one Anthropic's servers run: skipped, beside others)
        if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
            raise ValueError(f"tools: {json.dumps(t)[:80]} is chat's form; /v1/messages takes a tool as {{\"name\", \"description\", "
                             '"input_schema"}')
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}}
             for t in req.get("tools") or [] if "input_schema" in t]
    if req.get("tools") and not tools:  # with none of them left the model would answer as if it had used one
        raise ValueError(f"tools: {', '.join(str(t.get('type') or t.get('name')) for t in req['tools'])} not supported: this server runs no tools "
                         "itself (web search, web fetch, ...); give tools with an input_schema, which the client runs")
    return msgs, tools or None


def anthropic_options(req, default_think):
    """An Anthropic request's options as the chat path's keys (only those given), and its thinking mode:
      thinking      {"type": "enabled", "budget_tokens": N}: thinking, thinking_budget N (gen_opts: the thinking is closed
                    after N tokens and the answer generated); "adaptive": thinking; "disabled": none; not given: the server's
      tool_choice   auto / any (required) / tool (that one) / none; disable_parallel_tool_use: parallel_tool_calls false
      stop_sequences  stop
      temperature, top_p, top_k  as given
    Anthropic's own limits on them (budget_tokens >= 1024, temperature <= 1) are its models'; not checked here."""
    th = req.get("thinking") or {}
    if not isinstance(th, dict):
        raise ValueError("thinking must be an object")
    t = th.get("type")
    if t not in (None, "enabled", "adaptive", "disabled"):
        raise ValueError(f"thinking.type {t!r}: enabled, adaptive or disabled")
    think = "thinking" if t in ("enabled", "adaptive") else "chat" if t == "disabled" else default_think
    o = {}
    if t == "enabled" and th.get("budget_tokens") is not None:
        o["thinking_budget"] = th["budget_tokens"]
    tc = req.get("tool_choice")
    if tc is not None:
        if not isinstance(tc, dict) or tc.get("type") not in ("auto", "any", "tool", "none"):
            raise ValueError(f"tool_choice {json.dumps(tc)}: {{\"type\": \"auto\" | \"any\" | \"tool\" (with name) | \"none\"}}")
        o["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}.get(tc["type"]) or \
            {"type": "function", "function": {"name": tc.get("name")}}
        if tc.get("disable_parallel_tool_use"):
            o["parallel_tool_calls"] = False
    if req.get("stop_sequences") is not None:
        o["stop"] = req["stop_sequences"]
    for k in ("temperature", "top_p", "top_k"):
        if req.get(k) is not None:
            o[k] = req[k]
    return o, think


RESTORE_NEXT = {"saved by another engine build": ": save it again on a server of this build",
                "longer than this server's context": ": start the server with a larger --ctx",
                "no engine state saved": ": save it from a conversation that has run a request",
                "its state file is missing or of another size": ": save it again",
                "its state file does not match its checksum": ": save it again"}


ANTHROPIC_EFFORTS = model_registry.EFFORTS  # output_config.effort, lowest first


def template_effort(model_type, effort):
    """The thinking_mode of Anthropic's output_config.effort on model_type: the level of that name that its chat template takes (its
    model.json's "efforts"), else the next higher one, else its highest; None when it has no levels. Whether the turn then thinks is
    the model's chat.py's to say (Format.thinks), as for every thinking_mode."""
    levels = model_registry.MODELS[model_type].get("efforts")
    r = ANTHROPIC_EFFORTS.index
    return "thinking:" + next((lv for lv in levels if r(lv) >= r(effort)), levels[-1]) if levels else None


def anthropic_request(eng, req):
    """(chat options, thinking_mode) of an Anthropic request, the same for /v1/messages and its count_tokens: the refusals
    (responses_api.REFUSED); thinking (enabled with budget_tokens, adaptive, disabled; not given: the server's default); the
    effort of the thinking it turns on: chat's reasoning_effort (with thinking not given it turns thinking on, as on chat),
    else Anthropic's output_config.effort (template_effort), else the server's --default-chat-template-kwargs one. With
    thinking off, output_config.effort has nothing to set (Anthropic's effort also weighs the answer; here it is the
    thinking's)."""
    responses_api.refuse_known("messages", req)
    eff = req.get("reasoning_effort")
    if eff is not None and not isinstance(eff, str):
        raise ValueError(f"reasoning_effort must be a string, got {json.dumps(eff)}")
    oc = req.get("output_config")
    aeff = oc.get("effort") if isinstance(oc, dict) else None
    if aeff is not None and aeff not in ANTHROPIC_EFFORTS:
        raise ValueError(f"output_config.effort {json.dumps(aeff)}: low, medium, high, xhigh or max")
    if eff and aeff is not None:
        raise ValueError("reasoning_effort and output_config.effort: give one of them")
    opts, think = anthropic_options(req, eng.think_of({"reasoning_effort": eff} if eff else {}))  # thinking not given: the server's default
    if eff and (req.get("thinking") or {}).get("type") == "disabled":
        raise ValueError(f"reasoning_effort {json.dumps(eff)} with thinking disabled: leave one of them out")
    if not eng.E.thinks(think) or think.startswith("thinking:") and (eff or aeff is None):
        return opts, think  # no thinking, or its effort already set (reasoning_effort, the server's default)
    if eff:
        return opts, eng.with_levels(f"thinking:{eff}")
    if aeff is not None:
        return opts, template_effort(eng.E.model_type, aeff) or eng.with_levels(f"thinking:{aeff}")
    d = eng.default_kwargs.get("reasoning_effort")
    return opts, eng.with_levels(f"thinking:{d}") if d and think == "thinking" else think


def anthropic_format(req):
    """Anthropic's structured outputs, output_config.format (or the earlier top-level output_format) {"type": "json_schema",
    "schema"}, as chat's response_format; None when not given. output_config.effort is anthropic_request's; another
    output_config key is a 400."""
    oc = req.get("output_config")
    if oc is not None and not isinstance(oc, dict):
        raise ValueError("output_config must be an object")
    other = sorted(k for k in (oc or {}) if k not in ("format", "effort"))
    if other:
        raise ValueError(f"output_config.{other[0]} is not supported (format and effort are): leave it out")
    f, g = (oc or {}).get("format"), req.get("output_format")
    if f is not None and g is not None:
        raise ValueError("output_format and output_config.format: give one of them")
    f = f if f is not None else g
    if f is None:
        return None
    if req.get("response_format") is not None:
        raise ValueError("output_config.format (or output_format) and response_format: give one of them")
    if not isinstance(f, dict) or f.get("type") != "json_schema" or not isinstance(f.get("schema"), dict):
        raise ValueError(f'output format {json.dumps(f)}: {{"type": "json_schema", "schema": {{...}}}} is the one taken')
    return {"type": "json_schema", "json_schema": {"name": "output", "schema": f["schema"]}}


def read_forced(msg, forced):
    """A forced reply (tool_choice required / named: JSON) read as its tool calls, the whole ones when it was cut short."""
    msg["tool_calls"] = gen_opts.forced_calls(msg.get("content") or "", forced[1])
    for j, c in enumerate(msg["tool_calls"]):
        c["id"], c["index"] = f"call_{uuid.uuid4().hex[:24]}", j
    msg["content"] = ""
    return msg


def finish_of(st, calls):
    """A reply's finish_reason: "length" when max_tokens (or a repetition) ended it, whatever it has; else "tool_calls" with a call."""
    return "length" if not st["eos"] and st["stop_reason"] is None else "tool_calls" if calls else "stop"


SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p", "xtc_probability", "xtc_threshold", "mirostat", "mirostat_tau", "mirostat_eta")
TEMPLATE_KEYS = ("enable_thinking", "reasoning_effort")


def defaults_arg(keys):
    """argparse type of a JSON object of defaults with these keys only."""
    def parse(s):
        try:
            d = json.loads(s)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"not JSON: {e}")
        bad = [k for k in d if k not in keys] if isinstance(d, dict) else ["(not an object)"]
        if bad:
            raise argparse.ArgumentTypeError(f"unknown keys {bad}; these are taken: {', '.join(keys)}")
        return d
    return parse


def blank(c):
    """Whether a message's content or reasoning says nothing: none, white space, or a list of such text parts."""
    return c is None or isinstance(c, str) and not c.strip() or isinstance(c, list) and all(
        isinstance(p, dict) and p.get("type") in (None, "text") and isinstance(p.get("text"), str) and not p["text"].strip() for p in c)


def continued(req):
    """A chat request with its continue_final_message said, true or false. Not given: true when the last message is the assistant's
    (its role alone says so) and calls no tool, and with "prefix": true on it (DeepSeek's), as if it were given. Such a last message
    that is empty is left out, and the reply is a new one. false: the request as it is."""
    given, msgs = req.get("continue_final_message"), req["messages"]
    if given is not None and not given:
        return req
    role = lambda m: m.get("role") if isinstance(m, dict) else None  # noqa: E731
    n = len(msgs)
    while n > 1 and role(msgs[n - 1]) == "assistant" and not msgs[n - 1].get("tool_calls") and all(blank(msgs[n - 1].get(k)) for k in ("content", "reasoning_content", "reasoning")):
        n -= 1
    last = msgs[n - 1] if msgs else None
    mine = role(last) == "assistant"
    if not mine and n == len(msgs) and (given or isinstance(last, dict) and last.get("prefix") is True):
        raise ValueError("continue_final_message: the last message must be the assistant's")
    return {**req, "messages": msgs[:n], "continue_final_message": mine and bool(given or not last.get("tool_calls"))}


def think_mode(req, default_kwargs):
    """The engine's thinking_mode for a request: its own "thinking_mode"; else whether it thinks and its effort, each from the
    first of these that says it:
      whether  chat_template_kwargs' enable_thinking, its thinking; thinking.type (DeepSeek's: enabled, adaptive, disabled);
               reasoning.enabled (OpenRouter's); reasoning.effort "none": no; an effort the request gives:
               yes; the server's enable_thinking (--default-chat-template-kwargs); an effort of the server's: yes; else no
      effort   chat_template_kwargs' reasoning_effort, thinking.effort, reasoning.effort, reasoning_effort, the server's"""
    if req.get("thinking_mode"):
        return req["thinking_mode"]
    kw = req.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    th, rs = (req.get(k) if req.get(k) is not None else {} for k in ("thinking", "reasoning"))
    for k, v in (("thinking", th), ("reasoning", rs)):
        if not isinstance(v, dict):
            raise ValueError(f"{k} must be an object")
    if th.get("type") not in (None, "enabled", "adaptive", "disabled"):
        raise ValueError(f"thinking.type {th['type']!r}: enabled, adaptive or disabled")
    base = {k: v for k, v in default_kwargs.items() if k not in kw}  # (one the request gives as null is not the server's)
    off = rs.get("effort") == "none"
    ons = (("chat_template_kwargs.enable_thinking", kw.get("enable_thinking")), ("chat_template_kwargs.thinking", kw.get("thinking")),
           ("thinking.type", None if th.get("type") is None else th["type"] != "disabled"), ("reasoning.enabled", rs.get("enabled")),
           ("reasoning.effort", False if off else None))
    efforts = (("chat_template_kwargs.reasoning_effort", kw.get("reasoning_effort")), ("thinking.effort", th.get("effort")),
               ("reasoning.effort", None if off else rs.get("effort")), ("reasoning_effort", req.get("reasoning_effort") or None),
               ("reasoning_effort", base.get("reasoning_effort")))
    ons += (("an effort", True if any(v is not None for _, v in efforts[:-1]) else None), ("enable_thinking", base.get("enable_thinking")))
    for k, v in ons:
        if v is not None and not isinstance(v, bool):
            raise ValueError(f"{k} must be true or false, got {v!r}")
    for k, v in efforts:
        if v is not None and not isinstance(v, str):
            raise ValueError(f"{k} must be a string, got {v!r}")
    effort = next((v for _, v in efforts if v is not None), None)
    if not next((v for _, v in ons if v is not None), effort is not None):
        return "chat"
    return "thinking" + (f":{effort}" if effort else "")


def looping(out, period, span):
    """True when the last `span` tokens of out each equal the token `p` before them, for some period p <= period: the
    generation repeats a stretch of at most `period` tokens over and over (greedy decoding can fall into that)."""
    if len(out) < span + 1:
        return False
    a = np.asarray(out[-(span + period):])
    return any(len(a) >= span + p and np.array_equal(a[-span:], a[-span - p:-p]) for p in range(1, period + 1))


def repeat_arg(s):
    """--repetition-stop: "PERIOD,SPAN" (tokens), or 0 for off."""
    if s.strip() == "0":
        return None
    try:
        p, n = (int(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r}: PERIOD,SPAN (two integers) or 0")
    if not 1 <= p < n:
        raise argparse.ArgumentTypeError(f"{s!r}: 1 <= PERIOD < SPAN")
    return p, n


def ratio_arg(s):
    """--draft-accept-ratio: a number in (0, 1]."""
    try:
        v = float(s)
    except ValueError:
        v = None
    if v is None or not 0 < v <= 1:
        raise argparse.ArgumentTypeError(f"{s!r}: a number in (0, 1]")
    return v


def logprobs_of(req):
    """Chat's logprobs (true / false) and top_logprobs (0..20) as a Choice's k; None: none asked for."""
    lp, k = req.get("logprobs"), req.get("top_logprobs")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= 20):
        raise ValueError(f"top_logprobs must be an integer from 0 to 20, got {k!r}")
    if k is not None and not lp:
        raise ValueError("top_logprobs needs logprobs true")
    return (k or 0) if lp else None


def logprob_entries(tok, lp):
    """OpenAI's chat logprobs "content" entries of Choice.lp (a log probability of -inf as vLLM gives it, -9999.0). bytes: the
    token's own, so that those of a character's tokens put together are the character's."""
    def one(t, v):
        s, b = tok.decode([t]), json_constraint.token_bytes(tok, t)  # (None: a special token, its text's)
        return {"token": s, "logprob": max(v, -9999.0), "bytes": list(s.encode("utf-8", "replace") if b is None else b)}
    return [{**one(t, v), "top_logprobs": [one(i, w) for i, w in top]} for t, v, top in lp]


def completion_logprobs(tok, lp):
    """The completions API's logprobs of Choice.lp: tokens, token_logprobs, top_logprobs ({token: logprob}), text_offset (each
    token's start in the text). An entry without a log probability (None: the prompt's first token, with echo) has null."""
    toks = [tok.decode([t]) for t, _, _ in lp]
    off = np.cumsum([0] + [len(s) for s in toks[:-1]]).tolist() if toks else []
    return {"tokens": toks, "token_logprobs": [None if v is None else max(v, -9999.0) for _, v, _ in lp],
            "top_logprobs": [None if v is None else {tok.decode([i]): max(w, -9999.0) for i, w in top} for _, v, top in lp], "text_offset": off}


def one_reasoning(m):
    """A client's message with its reasoning under the one name the chat formats read, reasoning_content: what it gives as reasoning
    (reasoning_both's other name) when it has no reasoning_content (null: none)."""
    if not isinstance(m, dict) or "reasoning" not in m:
        return m
    r = m["reasoning"] if m.get("reasoning_content") is None else m["reasoning_content"]
    return {**{k: v for k, v in m.items() if k not in ("reasoning", "reasoning_content")}, **({"reasoning_content": r} if r is not None else {})}


def reasoning_both(k, v):
    """A message (or delta) field: the reasoning under both names vLLM has used for it, reasoning_content and reasoning."""
    return {"reasoning_content": v, "reasoning": v} if k == "reasoning_content" else {k: v}


def tool_choice(req):
    """Whether the model's own tool-call text is parsed: "auto" (or none given) yes; "none" no (their text stays in the content,
    as vLLM without a parser run); "required" / a named function no: the reply is JSON held to the tools' schemas and read
    as the calls (gen_opts.forced_tools)."""
    return req.get("tool_choice") in (None, "auto")


def prompt_tools(req):
    """The tools a request's prompt lists: its own, none of them with tool_choice "none" (the prompt is that of a request without tools)."""
    return None if req.get("tool_choice") == "none" else req.get("tools") or None


def usage_of(st, n_out, n_lenient=None):
    """OpenAI usage: the whole prompt (the reused part included, as prompt_tokens_details.cached_tokens) and the completion;
    with a draft_accept_ratio below 1, lenient_tokens: the completion's tokens taken leniently (n_lenient, else st's)."""
    u = {"prompt_tokens": st["prompt_tokens"], "completion_tokens": n_out, "total_tokens": st["prompt_tokens"] + n_out,
         "prompt_tokens_details": {"cached_tokens": st["cached_tokens"]}}
    if "lenient_tokens" in st:
        u["lenient_tokens"] = st["lenient_tokens"] if n_lenient is None else n_lenient
    return u


def log(msg):
    print(f"serve: {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


class Streamer:
    """What a growing completion adds to its reply: ("reasoning_content", text), ("content", text) and ("tool_calls", the delta of a
    call), in the order the model wrote them. A call comes in one piece once it is whole (tool_calls.read); what may still become a
    call, a marker, a stop string or a character waits."""

    def __init__(self, eng, think, tools=None, calls=True, stopper=None, edges=False):
        self.eng, self.think, self.tools, self.calls, self.edges, self.first = eng, think, tools, calls, edges, True
        # the request's (its Stopper): the stop strings, what they count after, and the stop tokens (the last token, not shown)
        self.asked, self.after, self.stop_ids = (stopper.strings, stopper.after, stopper.ids) if stopper else ([], None, frozenset())
        self.sent = {"reasoning_content": 0, "content": 0, "tool_calls": 0}  # characters, characters, calls

    def deltas(self, out, final=False):
        """What the tokens out add to what was sent. final: no more of them come."""
        text, ended = said(self.eng.tok, self.eng.eos_ids, out, self.stop_ids)
        seen, how, at = None, "ended" if ended else "cut" if final else "grows", answer_at(text, self.after)
        if hit := first_stop(text, self.asked, at):
            text, seen, how = text[:hit[0]], text, "cut"
        elif how == "grows":
            text = held_back(text, self.asked, at)
        E = self.eng.E
        r, _, parts = sections(E, text, how, self.think, E.thinks(self.think), self.tools, self.calls, seen, self.edges)
        res, have = [], dict.fromkeys(self.sent, 0)
        for k, v in [("reasoning_content", r), *parts]:
            old, have[k] = have[k], have[k] + (1 if k == "tool_calls" else len(v))
            if have[k] > self.sent[k]:
                if k == "tool_calls":
                    v = {"index": old, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                         "function": {"name": v["function"]["name"], "arguments": tool_calls.arguments_text(v)}}
                else:
                    v = v[max(0, self.sent[k] - old):]
                res.append((k, v))
                self.sent[k] = have[k]
        return res


class Handler(BaseHTTPRequestHandler):
    eng: Engine = None  # None while the model loads
    api_key = None
    resp_store = responses_api.Store(256)  # --responses-store: stored responses (previous_response_id, GET /v1/responses/{id})
    strict_tools = False  # --responses-strict-tools: a tool type /v1/responses cannot hand the model is a 400, not skipped
    dev_mode = False  # --server-dev-mode: /v1/stbl/stats and /v1/stbl/turn, else paths that are not there
    slot_dir = None  # --slot-save-path: where POST /slots/{id}?action=save / restore keep conversations
    trim = None  # malloc_trim (give_back), called at the end of each POST that worked
    worked = False  # this POST had the engine and did something with it: a turn (also one cut short or failed), a conversation
    #                 dropped or saved, a save read (also one that cannot be restored)
    slow = None  # stblarge serve's line when the model's copies are not read (on /health)
    loopback = False  # --host is a loopback address (cross_site: the Host a request names is checked)
    allow_hosts = frozenset()  # --allow-host: Host values taken on a loopback --host besides localhost and IP addresses
    max_body = None  # --max-body-mib: a larger request body is a 413, not read (None: body_limit's)
    max_n = 32  # --max-n: the most choices (n) a chat request asks for
    timeout = 300  # --socket-timeout-s (socketserver's): a client that sends or reads nothing for this long is let go

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, obj, ctype="application/json"):
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:  # the client left, as in write(): no fault of the engine's, so the conversation is kept (engine_turn)
            self.dead = self.close_connection = True

    def fail(self, code, msg):
        """An error reply in the format of the endpoint's API (Anthropic for /v1/messages, OpenAI otherwise)."""
        anthropic = self.path.split("?")[0].startswith("/v1/messages")
        return self.reply(code, anthropic_error(code, msg) if anthropic else error(code, msg))

    def gate(self):
        """The API key, then the model: False (after the error reply) when the request cannot go on."""
        if self.refused():
            return False
        if self.eng is None:
            self.fail(503, "Loading model")
            return False
        return True

    def refused(self, body=0):
        """True (after the error reply) for a request without the API key, or without one from another site's page
        (cross_site); body: the length of its body, of which at most 1 MiB is read after the reply, for 2 s at most (a socket
        closed with bytes unread can reset the connection before the client reads the reply), the rest never."""
        key, code = self.api_key, None
        if key and self.headers.get("Authorization") != f"Bearer {key}" and self.headers.get("x-api-key") != key:
            code, why = 401, "invalid or missing API key"
        elif not key:
            why = self.cross_site()
            code = 403 if why else None
        if code is None:
            return False
        self.fail(code, why)
        self.linger(body)
        return True

    def body_limit(self):
        """(the most bytes a request body may have now, why): --max-body-mib; else the longest prompt --ctx holds, written in JSON
        (BODY_LEAST at least), or less when the memory free now does not take that much read and parsed."""
        if self.max_body:
            return self.max_body, "--max-body-mib"
        most, left = BODY_LEAST, mem_left()
        if self.eng is not None:
            most = max(most, JSON_ESCAPE * self.eng.max_len() * self.eng.tok_chars)
        if left is not None and left // BODY_BYTES < most:
            return left // BODY_BYTES, "the memory free now; a larger --reserve leaves more"
        return most, "--ctx; --max-body-mib sets it"

    def linger(self, body):
        """After an error reply to a request whose body is not read: at most 1 MiB of it read, for 2 s at most (a socket closed
        with bytes unread can reset the connection before the client reads the reply), the rest never."""
        if body > 0:
            try:
                self.connection.settimeout(2)
                self.rfile.read(min(body, 1 << 20))
            except OSError:
                pass
        self.close_connection = True

    def cross_site(self):
        """Without --api-key, why a web page's request is refused (None: it is not one): an Origin other than the Host it is
        sent to (another site's page: no CORS header lets it read a reply, but a form's POST would still run), or, on a loopback
        --host, a Host that is not localhost, an IP address, or one --allow-host names (with or without its port) (DNS rebinding:
        another site's name pointed at this machine)."""
        from urllib.parse import urlsplit
        host = (self.headers.get("Host") or "").strip().lower()
        origin = self.headers.get("Origin")
        try:
            if origin is not None and urlsplit(origin.strip().lower()).netloc != host:
                return f"cross-site request from {origin[:100]!r} refused (no --api-key)"
            name = urlsplit("//" + host).hostname or ""
        except ValueError:  # (a bracket that does not close)
            return f"Host {host[:100]!r} or Origin {(origin or '')[:100]!r} not read"
        if self.loopback and host and not (name == "localhost" or name.endswith(".localhost") or is_ip(name) or {host, name} & self.allow_hosts):
            return f"Host {host[:100]!r} is not this loopback address: name it with --allow-host, or set --api-key"
        return None

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            return self.fail(503, "Loading model") if self.eng is None else self.reply(200, {"status": "ok", "ok": True, **(
                {"warning": self.slow} if self.slow else {})})
        if not self.gate():
            return
        if path == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": x, "object": "model", "created": int(self.eng.t_start),
                                                                    "owned_by": "stblarge", "max_model_len": self.eng.max_len()} for x in names()]})
        if path == "/metrics":
            return self.reply(200, self.metrics(), "text/plain; version=0.0.4")
        if path == "/v1/stbl/stats" and self.dev_mode:
            with self.eng.shared():
                return self.reply(200, self.eng.stats())
        if path.startswith("/v1/responses/"):  # a stored response
            got = self.resp_store.get(path[len("/v1/responses/"):])
            return self.reply(200, got[0]) if got else self.fail(404, f"No response found with id '{path[len('/v1/responses/'):]}'.")
        self.fail(404, "not found")

    def do_DELETE(self):
        path = self.path.split("?")[0]
        if not self.gate():
            return
        if path.startswith("/v1/responses/"):
            rid = path[len("/v1/responses/"):]
            if self.resp_store.delete(rid):
                return self.reply(200, {"id": rid, "object": "response.deleted", "deleted": True})
            return self.fail(404, f"No response found with id '{rid}'.")
        self.fail(404, "not found")

    def metrics(self):
        """Prometheus text format, from counters kept by the turns (no engine call, so no waiting for the lock)."""
        e, c = self.eng, self.eng.counters
        rows = [("requests_total", "counter", "POST requests taken", c["requests"]),
                ("prompt_tokens_total", "counter", "prompt tokens prefilled (after session and prefix reuse)", c["prompt_tokens"]),
                ("generation_tokens_total", "counter", "tokens generated", c["gen_tokens"]),
                ("prefill_seconds_total", "counter", "seconds spent prefilling", round(c["prefill_s"], 3)),
                ("decode_seconds_total", "counter", "seconds spent decoding", round(c["decode_s"], 3)),
                ("last_decode_tokens_per_second", "gauge", "decode speed of the last request", round(e.last_tok_s, 3)),
                ("expert_cache_hits_total", "counter", "routed experts found in the expert cache", e.hits_misses[0]),
                ("expert_cache_misses_total", "counter", "routed experts read from the SSD", e.hits_misses[1]),
                ("prefix_hits_total", "counter", "new conversations that restored a saved system prompt prefix", c["prefix_hits"]),
                ("sessions_resumed_total", "counter", "requests that continued a saved conversation", c["resumed"]),
                ("requests_waiting", "gauge", "requests waiting for the engine", e.waiting),
                ("sessions", "gauge", "conversations kept in host memory", len(e.sessions)),
                ("load_seconds", "gauge", "model load time", round(e.load_s, 1)),
                ("resident_memory_bytes", "gauge", "resident memory of the server", rss())] + e.extra_metrics()
        return "".join(f"# HELP stblarge_{n} {h}\n# TYPE stblarge_{n} {t}\nstblarge_{n}{{model=\"{MODEL}\"}} {v}\n"
                       for n, t, h, v in rows) + e.mets.text(MODEL)

    def do_POST(self):
        self.worked = False  # a Handler serves every request of its connection
        try:
            self.take_post()
        finally:
            if self.trim and self.worked:
                self.trim(0)

    def take_post(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:  # (the body's end is not known: the connection closes after the reply)
            self.close_connection = True
            return self.fail(400, f"Content-Length {self.headers.get('Content-Length', '')[:40]!r} is not a number")
        if self.refused(n):  # before the body is read: a client without the key sends no body into memory
            return
        most, why = self.body_limit()
        if n > most:
            self.fail(413, f"the request body is {n} bytes, above this server's {most} ({why})")
            return self.linger(n)
        try:
            body = self.rfile.read(n)
        except OSError:  # (TimeoutError: --socket-timeout-s) the client stopped sending
            self.close_connection = True
            return
        if need := json_over([body]):
            return self.fail(413, f"the request body's JSON takes about {need / GiB:.2f} GiB of memory parsed, {mem_left() / GiB:.2f} GiB "
                                  "may be taken now; a larger --reserve leaves more")
        try:
            req = parse_body(body)
        except UnicodeDecodeError as e:
            return self.fail(400, f"the request body is not UTF-8, the encoding JSON is exchanged in (RFC 8259): {e.reason} at byte {e.start}")
        except (ValueError, RecursionError):  # RecursionError: nested past Python's limit
            return self.fail(400, "bad JSON")
        if not self.gate():
            return
        if not isinstance(req, dict):
            return self.fail(400, f"the request body must be a JSON object, got {type(req).__name__}")
        eng, path = self.eng, self.path.split("?")[0]
        given = req.get("conversation_id") or self.headers.get("X-Conversation-Id")
        sid = str(given or f"conv-{uuid.uuid4().hex[:16]}")
        if path in ("/tokenize", "/detokenize", "/v1/messages/count_tokens"):
            with eng.shared():  # the tokenizer is not shared across threads
                return self.answered(self.tokenize, req, path)
        if path.startswith("/slots/"):
            return self.slots(path[len("/slots/"):], req)
        if path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/stbl/drop", *(("/v1/stbl/turn",) if self.dev_mode else ())):
            return self.fail(404, "not found")
        if path in ("/v1/chat/completions", "/v1/messages") and not isinstance(req.get("messages"), list):
            return self.fail(400, "messages required")
        if path in ("/v1/chat/completions", "/v1/messages") and not req["messages"]:
            return self.fail(400, "messages is empty: at least one message is required")
        tools = req.get("tools") or []
        if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses") and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
            return self.fail(400, "tools must be a list of objects")
        if path == "/v1/completions" and not isinstance(req.get("prompt"), str):
            return self.fail(400, "prompt (one string) required")
        if path in ("/v1/chat/completions", "/v1/completions", "/v1/responses") and req.get("model") and req["model"] not in names():
            return self.fail(404, f"The model `{req['model']}` does not exist.")
        if path == "/v1/completions" and ((req.get("n") or 1) != 1 or (req.get("logprobs") is not None and req.get("stream"))):
            return self.fail(400, "/v1/completions takes n 1, and logprobs only when not streamed (/v1/chat/completions takes both)")
        stream = bool(req.get("stream")) and path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
        self.wlock, self.dead, self.headers_sent, self.last_write = threading.Lock(), False, False, time.time()
        if path == "/v1/messages":
            self.ka = b'event: ping\ndata: {"type": "ping"}\n\n'
        stop = threading.Event()
        if stream:
            threading.Thread(target=self.beat, args=(stop,), daemon=True).start()
        try:
            self.post(req, path, sid, given, stream)
        finally:
            stop.set()
            self.end_stream()

    def post(self, req, path, sid, given, stream):
        eng, t_arr = self.eng, time.time()
        if eng.busy():
            return self.error_out(path, 503, f"The server is busy: {eng.max_queue} requests are waiting (--max-queue). Try again later.")
        try:  # a stream that has to wait starts at once (status, headers, a keep-alive line)
            with eng.exclusive(alive=self.alive, waits=(lambda: self.write(self.ka)) if stream else None):
                self.engine_turn(eng, req, path, sid, given, stream, t_arr)
        except QueueLeft as e:
            if e.gone:
                return log(f"{sid}: the client left before its turn")
            self.error_out(path, 503, "The server is shutting down (overloaded): send the request again once it is back.")

    def engine_turn(self, eng, req, path, sid, given, stream, t_arr):
        """The request, holding the engine. A stream ends inside: its last bytes are out before the engine is let go (an exit
        waits for the engine, not for the stream's thread)."""
        if not self.alive():
            return log(f"{sid}: the client left before its turn")
        self.worked = True
        eng.counters["requests"] += 1
        eng.last_sid = None
        eng.mets.observe("request_queue_time_seconds", time.time() - t_arr)
        eng.req_t0 = t_arr
        try:
            if path == "/v1/stbl/drop":
                eng.hold(sid)
                self.worked = eng.drop(sid)
                return self.reply(200, {"dropped": self.worked})
            if path == "/v1/stbl/turn":
                goes_on = given and not req.get("new")
                if goes_on:  # the ids alone do not say what came before them: its state has to be there
                    eng.hold(sid)
                    s = eng.store.get(sid)
                    self.worked = s is not None and (eng.cur is s or s.state is not None or bool(s.disk))
                if self.worked:
                    sess = eng.session(sid, bool(req.get("new")))
                    eng.switch_to(sess)
                # A stopped prefill or a lost tiered spill can leave all of hist pending for replay.
                if goes_on and not (self.worked and sess.hist):
                    if self.worked:
                        eng.drop(sid)
                    return self.fail(404, f"no conversation {sid!r} with an engine state to go on from: send its ids from the start, with \"new\": true")
                out, st = eng.turn(sess, [int(x) for x in req["ids"]], int(req.get("max_tokens") or 512))
                log(f"{sid} turn {sess.turns}: {json.dumps(st)}")
                return self.reply(200, {"conversation_id": sid, "ids": out, "stats": st})
            if path == "/v1/completions":
                self.completion(req, sid, stream)
            elif path == "/v1/messages":
                self.messages(req, sid, stream, bool(given))
            elif path == "/v1/responses":
                responses_api.handle(self, sys.modules[__name__], req, sid, stream, bool(given))
            else:
                self.chat(req, sid, stream, bool(given))
            self.end_stream()
        except Exception as e:  # noqa: BLE001
            bad = isinstance(e, (ValueError, NotImplementedError))  # NotImplementedError: images
            untouched = isinstance(e, SwitchFailed)  # the engine never got to the request's conversation
            if not bad or eng.last_sid is not None:  # (a bad request found before the engine took up a sequence for it changed nothing)
                for s in (sid, eng.last_sid):  # its engine state may be half way: start it over next time
                    if not (untouched and (sess := eng.store.get(s)) is not None and sess.saved()):
                        eng.drop(s)
            log(f"{sid} error: {e!r}")
            self.error_out(path, 400 if bad else 500, str(e))
        finally:
            eng.req_t0 = None
            eng.mets.observe("e2e_request_latency_seconds", time.time() - t_arr)

    def error_out(self, path, code, msg):
        """An error: an HTTP error while the stream has not started; after, the error event of the endpoint's stream format, its
        text led by the status code (as a client words an HTTP error: 503 for what a retry may get past, 500 for the engine's
        faults, 400 for the request's, the context's length in vLLM's words), then the stream's end. A stream never ends
        without its last event (finish_reason, [DONE], message_stop, response.completed) or this error."""
        with self.wlock:
            started = self.headers_sent
            if not started:
                try:
                    self.fail(code, msg)
                except OSError:
                    pass
                self.dead = True  # the heartbeat writes nothing after the reply
        if not started:
            return
        msg = f"{code} {msg}"
        if path == "/v1/messages":
            self.event("error", anthropic_error(code, msg))
        elif path == "/v1/responses":
            responses_api.stream_error(self, code, msg)
        else:
            self.write(f"data: {json.dumps(error(code, msg))}\n\n".encode())
        self.end_stream()

    def slots(self, sid, req):
        """POST /slots/{id}?action=save | restore | erase, as llama.cpp server's (its slot is a conversation id here):
        save {"filename"}: conversation id's engine state, its checkpoint's and their tokens to files in --slot-save-path
        (session_files.py, the terminal chat's /save format); restore {"filename"}: they become conversation id's (a request with that conversation_id, or
        whose prompt starts with its tokens, goes on from there); erase: the conversation is dropped from memory."""
        from urllib.parse import parse_qs, urlsplit
        eng, action = self.eng, (parse_qs(urlsplit(self.path).query).get("action") or [None])[0]
        if action not in ("save", "restore", "erase"):
            return self.fail(400, "action must be save, restore or erase")
        if action == "erase":
            with eng.exclusive():
                eng.hold(sid)
                s = eng.store.get(sid)
                n = (len(s.hist) or len(s.ckpt_ids)) if s is not None else 0
                self.worked = eng.drop(sid)
            return self.reply(200, {"id_slot": sid, "n_erased": n})
        if not self.slot_dir:
            return self.fail(501, "This server does not support slots action (start it with --slot-save-path DIR)")
        try:
            base = session_files.path_of(self.slot_dir, req.get("filename"))
        except ValueError as e:
            return self.fail(400, str(e))
        t0 = time.time()
        with eng.exclusive():
            eng.hold(sid)
            if action == "save":
                sess = eng.store.get(sid)
                if sess is None or not sess.turns or (eng.cur is not sess and sess.state is None and not sess.disk):
                    return self.fail(404, f"no conversation {sid!r} with an engine state to save: send a request with this conversation_id "
                                          "first")
                self.worked = True
                try:
                    n, nb = session_files.save(eng, sess, base, {"messages": sess.msgs or [], "settings": {}})
                except Exception as e:  # noqa: BLE001
                    log(f"{sid}: slot save error: {e!r}")
                    if isinstance(e, RuntimeError) and eng.cur is sess:  # the engine's error, not the files': as in Engine.park
                        eng.lose(sess)
                    return self.fail(500, f"cannot save {req['filename']!r}: {getattr(e, 'strerror', None) or e}")
                return self.reply(200, {"id_slot": sid, "filename": req["filename"], "n_saved": n, "n_written": nb,
                                        "timings": {"save_ms": round((time.time() - t0) * 1000, 3)}})
            self.worked = True
            try:
                data, sess, why = session_files.load(eng, base, Session, sid)
            except OSError as e:
                self.worked = False
                return self.fail(404, f"cannot restore {req['filename']!r}: {e.strerror or e}")
            except (ValueError, *SHAPE_ERRORS) as e:
                return self.fail(400, f"cannot restore {req['filename']!r}: {session_files.said(e)}")
            if sess is None:  # the conversation sid is left as it was
                if why == "its state file does not match its checksum":
                    log(f"slot restore: {base}.state does not match its checksum: not restored")
                return self.fail(400, f"cannot restore {req['filename']!r}: {why}{RESTORE_NEXT.get(why, '')}")
            if "state_sha256" not in (data.get("session") or {}):
                log(f"slot restore: {base}.state has no checksum (saved before saves were checked): restored as it is")
            if why:  # one of its two states left out
                log(f"slot restore: {base}.state: {why}")
            n_read = sum(int(b.nbytes) for b in (sess.state, sess.ckpt) if b is not None)
            n_read += sum(d[1] for d in (sess.disk, sess.ckpt_disk) if d is not None)
            return self.reply(200, {"id_slot": sid, "filename": req["filename"], "n_restored": len(sess.hist) or len(sess.ckpt_ids),
                                    "n_read": n_read,
                                    "timings": {"restore_ms": round((time.time() - t0) * 1000, 3)}})

    def answered(self, fn, *a):
        """fn(*a), a request's answer; a bad request (ValueError, NotImplementedError: images) a 400 with its reason, as the
        generation endpoints give it, not a closed connection."""
        try:
            return fn(*a)
        except (ValueError, NotImplementedError, *SHAPE_ERRORS) as e:
            return self.fail(400, str(e))

    def count_tokens(self, req):
        """/v1/messages/count_tokens: the prompt /v1/messages renders for the same request (anthropic_request's thinking and
        refusals, anthropic_format's), counted (an image: its placeholders)."""
        e = self.eng
        msgs, tools = from_anthropic(req, *anthropic_images())
        opts, think = anthropic_request(e, req)
        anthropic_format(req)
        r = continued({"messages": msgs, "continue_final_message": req.get("continue_final_message")})
        M, cont = e.with_tools(e.placed(r["messages"]), prompt_tools({"tools": tools, **opts}))[0], r["continue_final_message"]
        imgs = e.images_of(M)
        text = e.rendered(M, think, cont)
        e.check_text(text, ctx=False)
        return self.reply(200, {"input_tokens": len(e.expand(e.msgs_ids(M, think, text, cont), imgs))})

    def tokenize(self, req, path):
        """/tokenize: llama.cpp's {"content", "add_special" (default false)} or vLLM's {"prompt", "add_special_tokens"
        (default true)} or {"messages", "tools"} (encoded as the chat path does, an image as its placeholders); /detokenize:
        {"tokens"}; /v1/messages/count_tokens: an Anthropic request -> {"input_tokens"}."""
        e, tok = self.eng, self.eng.tok
        if path == "/detokenize":
            if not isinstance(req.get("tokens"), list):
                return self.fail(400, "tokens (a list of token ids) required")
            text = tok.decode([int(t) for t in req["tokens"]])
            return self.reply(200, {"content": text, "prompt": text})
        if path == "/v1/messages/count_tokens":
            return self.count_tokens(req)
        if isinstance(req.get("messages"), list):
            req = continued(req) if req["messages"] else {**req, "continue_final_message": False}
            M, think, cont = e.with_tools(e.placed(req["messages"]), prompt_tools(req))[0], e.think_of(req), req["continue_final_message"]
            imgs = e.images_of(M)
            text = e.rendered(M, think, cont)
            e.check_text(text, ctx=False)
            ids = e.expand(e.msgs_ids(M, think, text, cont), imgs)
        else:
            text = req.get("content", req.get("prompt"))
            if not isinstance(text, str):
                return self.fail(400, "content (or prompt, or messages) required")
            e.check_text(text, ctx=False)
            special = req.get("add_special", req.get("add_special_tokens", "content" not in req))
            ids = tok.encode(text, add_special_tokens=bool(special))
        return self.reply(200, {"tokens": ids, "count": len(ids), "max_model_len": e.max_len()})

    # A stream's bytes go through write(), from the request's thread or its heartbeat (beat): the stream (status 200) starts with
    # the first of them, so an error found before then (a bad request, a full context) is still an HTTP error.
    # A stream to an HTTP/1.1 client is chunked (Transfer-Encoding), so that one the server could not end (its process killed)
    # reads as broken, not as a whole stream cut short; end_stream() writes the last chunk.
    headers_sent, dead, last_write, wlock, chunked = False, False, 0.0, None, False
    heartbeat_s = 15.0  # --heartbeat-s
    ka = b": keep-alive\n\n"  # the keep-alive line of the endpoint's stream format (do_POST)

    def write(self, data):
        """Writes stream bytes, starting the stream first; False once the client is gone."""
        with self.wlock:
            if self.dead:
                return False
            try:
                if not self.headers_sent:
                    self.chunked = self.request_version != "HTTP/1.0"
                    if self.chunked:
                        self.protocol_version = "HTTP/1.1"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    if self.chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Connection", "close")
                    self.end_headers()
                    self.headers_sent = True
                if data:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if self.chunked else data)
                self.wfile.flush()
                self.last_write = time.time()
                return True
            except OSError:  # the client left
                self.dead = True
                return False

    def end_stream(self):
        """The stream's end (a chunked one's last chunk); nothing is written after it."""
        with self.wlock:
            if self.headers_sent and not self.dead and self.chunked:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass
            self.dead = True

    def beat(self, stop):
        """While the request waits for the engine or its prompt is prefilled, a keep-alive line (ka: a comment line, which SSE
        clients skip; Anthropic's ping event) after every heartbeat_s without bytes: clients and proxies that give up on a
        silent stream keep it. Its clock is the stream's own (the last bytes written), not the request's read deadline.
        heartbeat_s 0: none."""
        if self.heartbeat_s <= 0:
            return
        while not stop.wait(min(1.0, self.heartbeat_s)):
            if time.time() - self.last_write >= self.heartbeat_s and not self.write(self.ka):
                return

    def alive(self):
        """False once the client has closed its connection (checked between verify forwards: generation stops there)."""
        if not self.dead:
            try:
                p = select.poll()  # (select.select takes no descriptor past 1,023)
                p.register(self.connection, select.POLLIN)
                if p.poll(0) and self.connection.recv(1, socket.MSG_PEEK) == b"":
                    self.dead = True
            except (OSError, ValueError):
                self.dead = True
        return not self.dead

    def start_stream(self):
        self.write(b"")

    def sse(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, name, obj):
        """An Anthropic stream event."""
        self.write(f"event: {name}\ndata: ".encode() + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def done(self, base, usage, req):
        """End of an OpenAI stream: the usage chunk when asked for, then [DONE]."""
        if (req.get("stream_options") or {}).get("include_usage"):
            self.sse({**base, "choices": [], "usage": usage})
        self.write(b"data: [DONE]\n\n")

    def chat(self, req, sid, stream, given=True):
        """n choices one after the other (each a turn; the later ones go on from the first one's checkpoint, so they prefill
        only the generation prompt; sampled, choice i draws its own noise from the same seed)."""
        n = req.get("n") or 1
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= self.max_n:
            raise ValueError(f"n must be from 1 to {self.max_n} (--max-n), got {n!r}")
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": served_name(req), "conversation_id": sid}
        choices, sts = [], []
        for i in range(n):
            ch, st = self.chat_choice({**req, "_choice": i} if i else req, sid if i == 0 else f"conv-{uuid.uuid4().hex[:16]}",
                                      stream, given and i == 0, base, i)
            choices.append(ch)
            sts.append(st)
        st = sts[-1]
        usage = usage_of(sts[0], sum(s["gen_tokens"] for s in sts), sum(s.get("lenient_tokens", 0) for s in sts))
        if sts[0].get("context_shift"):
            usage["context_shift"] = sts[0]["context_shift"]  # the earliest turns were dropped (--context-shift)
        extra ={"stbl": st if n == 1 else {"choices": sts}}
        if not stream:
            return self.reply(200, {"id": cid, "object": "chat.completion", "created": created, "model": base["model"],
                                    "conversation_id": st["conversation_id"], "choices": choices, "usage": usage, **extra})
        self.done(base, usage, req)

    def chat_choice(self, req, sid, stream, given, base, i):
        """One choice (index i): its message (not stream), or its chunks streamed and its last chunk's choice."""
        eng, req = self.eng, continued(req)
        think = eng.reply_think(req, eng.think_of(req))
        tools, calls = req.get("tools") or None, tool_choice(req)
        forced = gen_opts.forced_tools(tools, req.get("tool_choice"), req.get("parallel_tool_calls", True))
        emit, lp_sent = None, [0]

        def chunk(delta, finish=None, **more):
            return {**base, "choices": [{"index": i, "delta": delta, "finish_reason": finish, **more}]}
        if stream:
            sm = Streamer(eng, think, tools, calls, eng.stopper_of(req, think), edges=True)

            def send(ds):
                for k, v in ds:
                    if not (forced and k == "content"):  # a forced call's JSON comes as the call, at the end
                        self.sse(chunk({"tool_calls": [v]} if k == "tool_calls" else reasoning_both(k, v)))

            def emit(out):
                if sm.first:  # the session is known once the prompt is in: the conversation the request went on with
                    sm.first, base["conversation_id"] = False, eng.last_sid
                    self.sse(chunk({"role": "assistant", "content": ""}))
                send(sm.deltas(out))
                ch = eng.last_choice
                if ch is not None and ch.k is not None and len(ch.lp) > lp_sent[0]:  # the log probabilities of the new tokens
                    self.sse(chunk({}, logprobs={"content": logprob_entries(eng.tok, ch.lp[lp_sent[0]:])}))
                    lp_sent[0] = len(ch.lp)
        out, st = eng.chat(req, sid, emit, given, self.alive)
        lp = eng.last_choice.lp if eng.last_choice is not None and eng.last_choice.k is not None else None
        msg = eng.parse(out, think, tools, calls, st["stop_reason"], eng.stops_after(req, think), req["continue_final_message"])
        if forced:
            read_forced(msg, forced)
        finish = finish_of(st, msg["tool_calls"])
        log(f"{st['conversation_id']} {st['how']}: {json.dumps(st)}")
        if req.get("stbl_ids"):
            st = {**st, "ids": out}
        if not stream:
            m = {"role": "assistant", "content": msg.get("content") or (None if msg.get("tool_calls") else "")}
            if msg.get("reasoning_content"):
                m.update(reasoning_both("reasoning_content", msg["reasoning_content"]))
            if msg.get("tool_calls"):
                m["tool_calls"] = msg["tool_calls"]
            return {"index": i, "message": m, "logprobs": {"content": logprob_entries(eng.tok, lp)} if lp is not None else None,
                    "finish_reason": finish, "stop_reason": st["stop_reason"]}, st
        send(sm.deltas(out, final=True))  # what was held back
        if forced:
            send([("tool_calls", {k: c[k] for k in ("index", "id", "type", "function")}) for c in msg["tool_calls"]])
        self.sse({**chunk({}, finish, stop_reason=st["stop_reason"]), "stbl": st})
        return None, st

    def completion(self, req, sid, stream):
        """POST /v1/completions: the prompt text as is, in a new sequence, greedy like chat. echo: the prompt before the completion, in a
        stream's first chunk (max_tokens 0: the prompt alone), and with logprobs its tokens' too. suffix: the completion is what stands
        between the prompt and it, on a model with a documented prompt for that (infill)."""
        eng, echo = self.eng, req.get("echo")
        suffix, marks = req.get("suffix") or "", ()
        if not isinstance(suffix, str):
            raise ValueError("suffix must be a string")
        if suffix:
            if echo:
                raise ValueError("echo does not go with suffix")
            marks = eng.infill_ids()
            ids = req.get("stop_token_ids") or []
            if isinstance(ids, list):  # (anything else: Stopper.of refuses it)
                req = {**req, "stop_token_ids": [*ids, *marks[1:]]}  # one of them again: the middle is over
        if echo is not None and not isinstance(echo, bool):
            raise ValueError(f"echo must be true or false, got {echo!r}")
        head = req["prompt"] if echo else ""
        cid, created = f"cmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        base = {"id": cid, "object": "text_completion", "created": created, "model": served_name(req)}
        sent, emit = [0], None
        stopper = Stopper.of(req, eng.tok)
        stops, stop_ids = (stopper.strings, stopper.ids) if stopper else ([], frozenset())

        def text(out):  # without the end token or a stop token, and before a stop string
            ids = [x for x in out if x not in stop_ids]
            t = eng.tok.decode(ids[:-1] if ids and ids[-1] in eng.eos_ids else ids)
            hit = stopper.hit if stopper else None
            return t[:t.index(hit)] if isinstance(hit, str) and hit in t else t
        if stream:
            def emit(out, final=False):
                t = head + (text(out) if final else held_back(text(out), stops))  # an unfinished character or stop string waits
                if len(t) > sent[0]:
                    self.sse({**base, "choices": [{"index": 0, "text": t[sent[0]:], "logprobs": None, "finish_reason": None}]})
                    sent[0] = len(t)
        held = [k for k in ("response_format", "structured_outputs", "grammar", "json_schema", *grammar_constraint.KINDS) if req.get(k) is not None
                and not (k == "response_format" and req[k] == {"type": "text"})]  # {"type": "text"}: no constraint, as not given
        if held:  # not taken here: never left without effect
            raise ValueError(f"{', '.join(held)}: structured outputs are not taken on /v1/completions; /v1/chat/completions and "
                             "/v1/messages take each of response_format, structured_outputs, guided_choice, guided_regex, guided_grammar, "
                             "guided_json, regex, ebnf, grammar and json_schema, /v1/responses each but response_format (text.format there): send "
                             "the prompt as a user message to /v1/chat/completions")
        eng.check_text(req["prompt"] + suffix)
        if suffix:
            pre, post = (eng.tok.encode_plain(x) for x in (req["prompt"], suffix))  # a marker's name in the caller's text is text
            ids = [*marks[:2], *pre, marks[2], *post, marks[3]]
        else:
            ids = eng.tok.encode(req["prompt"])
        if not ids:  # "" where the tokenizer adds no start token: before any session is touched
            raise ValueError("prompt is empty: at least one token is required")
        sampler, ratio = eng.sampler_of(req), eng.ratio_of(req)
        if sampler is not None and (sampler.miro or sampler.xtc_p) and ratio:
            raise ValueError("mirostat / xtc_probability do not go with draft_accept_ratio below 1")
        proc = gen_opts.LogitProc.of(req, eng.tok, eng.eos_ids, stop_ids)
        k = req.get("logprobs")  # the completions API's: an integer, the top alternatives per token
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= 20):
            raise ValueError(f"logprobs must be an integer from 0 to 20, got {k!r}")
        ch = Choice(sampler, k, ratio=ratio, eos=eng.eos_ids, proc=proc) if sampler or ratio or proc or k is not None else None
        most = req.get("max_completion_tokens") if req.get("max_completion_tokens") is not None else req.get("max_tokens")
        none = echo and most == 0 and not isinstance(most, bool)  # the prompt alone
        cap = eng.limit(len(ids), 0 if none else eng.cap_of(req, 16))  # max_tokens: vLLM's 16
        out, lp, fed = [], [], 0
        if not none or k is not None:
            sess = eng.session(sid, True)  # after every check of the request: a bad one leaves the conversation it names as it was
            ids, _ = eng.start(sess, ids, None)
        if echo and k is not None:
            lp, fed = [(ids[0], None, []), *eng.prefill_rows(ids, k, self.alive)], len(ids) - 1
            if len(lp) < len(ids):
                eng.drop(sid)
                return log(f"{sid}: the client left before its prompt was read")
            sess.hist.extend(ids[:-1])
        if none:
            st = {"prompt_tokens": len(ids), "cached_tokens": 0, "gen_tokens": 0, "eos": False, "stopped": None, "stop_reason": None}
        else:
            out, st = eng.turn(sess, ids[fed:], cap, emit, fed, ch=ch, alive=self.alive, stopper=stopper, stream=stream)
            lp += ch.lp if k is not None else []
        finish = "stop" if st["eos"] or st["stop_reason"] is not None else "length"
        usage = usage_of(st, len(out))
        log(f"{sid} completion: {json.dumps(st)}")
        if not stream:
            return self.reply(200, {**base, "choices": [{"index": 0, "text": head + text(out), "finish_reason": finish,
                                                        "logprobs": completion_logprobs(eng.tok, lp) if k is not None else None}],
                                    "usage": usage, "stbl": st})
        emit(out, final=True)
        self.sse({**base, "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish}], "stbl": st})
        self.done(base, usage, req)

    def messages(self, req, sid, stream, given=True):
        """POST /v1/messages (Anthropic Messages API) on the chat path (anthropic_options: thinking, tool_choice, stop_sequences,
        temperature / top_p / top_k); tool calls come back as tool_use blocks."""
        eng = self.eng
        opts, think = anthropic_request(eng, req)  # the MAPPED keys are read there and here, CHAT_KEYS passed on below
        rf = anthropic_format(req)
        msgs, tools = from_anthropic(req, *anthropic_images())
        limit = req.get("max_tokens") if req.get("max_tokens") is not None else req.get("max_completion_tokens")  # (chat's name too)
        creq = {"messages": msgs, "tools": tools, "max_tokens": limit, "thinking_mode": think,
                "draft_accept_ratio": req.get("draft_accept_ratio"), "stream": stream, **opts,
                **({"response_format": rf} if rf is not None else {})}
        for k in (*responses_api.CHAT_KEYS, "response_format"):  # serve's own keys, as on /v1/responses, and chat's response_format
            if req.get(k) is not None and k not in creq:
                creq[k] = req[k]
        creq = continued(creq)
        think = eng.reply_think(creq, think)
        calls_on = tool_choice(creq)
        forced = gen_opts.forced_tools(tools, creq.get("tool_choice"), creq.get("parallel_tool_calls", True))
        mid = f"msg_{uuid.uuid4().hex[:24]}"
        head = {"id": mid, "type": "message", "role": "assistant", "model": MODEL}
        emit, cur = None, [None, -1]  # the open content block: type, index
        kinds = {"reasoning_content": ("thinking", "thinking_delta", "thinking"), "content": ("text", "text_delta", "text")}

        def close():
            if cur[0] is not None:
                self.event("content_block_stop", {"type": "content_block_stop", "index": cur[1]})
                cur[0] = None
        if stream:
            sm = Streamer(eng, think, tools, calls_on, eng.stopper_of(creq, think), edges=True)

            def emit(out, final=False):
                if sm.first:
                    sm.first = False
                    n, cached = getattr(eng, "turn_prompt", (0, 0))
                    self.event("message_start", {"type": "message_start", "message": {**head, "content": [], "stop_reason": None,
                                                                                     "stop_sequence": None, "usage": {"input_tokens": n - cached,
                                                                                                                      "cache_read_input_tokens": cached, "output_tokens": len(out)}}})
                for k, v in sm.deltas(out, final):
                    if k == "tool_calls" or forced and k == "content":  # the calls come at the end, a forced one's JSON as the tool_use block
                        continue
                    block, delta, field = kinds[k]
                    if cur[0] != block:
                        close()
                        cur[0], cur[1] = block, cur[1] + 1
                        self.event("content_block_start", {"type": "content_block_start", "index": cur[1],
                                                           "content_block": {"type": block, field: "", **({"signature": ""} if block == "thinking" else {})}})
                    self.event("content_block_delta", {"type": "content_block_delta", "index": cur[1], "delta": {"type": delta, field: v}})
        out, st = eng.chat(creq, sid, emit, given, self.alive)
        msg = eng.parse(out, think, tools, calls_on, st["stop_reason"], eng.stops_after(creq, think), creq["continue_final_message"])
        if forced:
            read_forced(msg, forced)
        log(f"{sid} messages {st['how']}: {json.dumps(st)}")
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except ValueError:
                args = {"arguments": c["function"]["arguments"]}
            calls.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": args})
        if opts.get("parallel_tool_calls") is False:
            calls = calls[:1]  # disable_parallel_tool_use: at most one
        seq = st["stop_reason"] if isinstance(st["stop_reason"], str) else None
        # a stop token (stop_token_ids, not in this API) is the request's own stop too: "stop_sequence", with no string to name
        stop = {"length": "max_tokens", "tool_calls": "tool_use"}.get(finish_of(st, calls), "stop_sequence" if st["stop_reason"] is not None else "end_turn")
        usage = {"input_tokens": st["prompt_tokens"] - st["cached_tokens"], "cache_read_input_tokens": st["cached_tokens"],
                 "output_tokens": st["gen_tokens"]}  # Anthropic counts cache reads apart from input_tokens
        if "lenient_tokens" in st:
            usage["lenient_tokens"] = st["lenient_tokens"]
        if not stream:
            content = ([{"type": "thinking", "thinking": msg["reasoning_content"], "signature": ""}] if msg.get("reasoning_content") else []) + \
                      ([{"type": "text", "text": msg["content"]}] if msg.get("content") else []) + calls
            return self.reply(200, {**head, "content": content, "stop_reason": stop, "stop_sequence": seq, "usage": usage, "stbl": st})
        emit(out, final=True)  # what was held back
        close()
        for c in calls:
            cur[1] += 1
            self.event("content_block_start", {"type": "content_block_start", "index": cur[1],
                                               "content_block": {"type": "tool_use", "id": c["id"], "name": c["name"], "input": {}}})
            self.event("content_block_delta", {"type": "content_block_delta", "index": cur[1],
                                               "delta": {"type": "input_json_delta", "partial_json": json.dumps(c["input"], ensure_ascii=False)}})
            self.event("content_block_stop", {"type": "content_block_stop", "index": cur[1]})
        self.event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": seq}, "usage": usage, "stbl": st})
        self.event("message_stop", {"type": "message_stop"})


def stop_serving(httpd):
    """(SIGTERM, SIGINT) No new request taken: the accept loop ends and the listening socket closes, so a client that connects
    now is refused at once (and retries) rather than left in the listen queue while the request in progress finishes."""
    httpd.shutdown()
    httpd.server_close()


def listen_queue(httpd):
    """The listen queue at the system's most (socketserver's is 5): many clients at once wait in serve's own queue (first
    come, first served; --max-queue's 503), not refused by the system."""
    httpd.socket.listen(socket.SOMAXCONN)


def give_back():
    """(glibc) What a request is done with goes back to the system instead of staying free inside the process: blocks of 8 MiB and
    more get a mapping of their own, gone when freed, and do_POST calls the function returned (malloc_trim) for the free pages
    among the smaller ones. None on a C library that lacks either."""
    try:
        c = ctypes.CDLL(None)
        mallopt, trim = c.mallopt, c.malloc_trim
    except AttributeError:
        return None
    mallopt(-3, 8 << 20)  # M_MMAP_THRESHOLD: set, it no longer grows with the blocks freed; above the arrays of a sampling step
    mallopt(-1, 16 << 20)  # M_TRIM_THRESHOLD: the free room kept at a heap's top, so the next sampling step finds its pages
    trim.argtypes = [ctypes.c_size_t]
    return trim


def main(prepare=None):
    """prepare (stblarge serve's): called in the loading thread, after the port opens, before the engine loads; it returns the
    checkpoint directory (found, fetched and converted meanwhile: every endpoint answers 503 until the engine is loaded)."""
    global CKPT, MODEL, NAMES
    switches.apply()
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--reserve", type=reserve_arg, metavar="GIB", help="GiB of memory left to other programs beyond the engine's "
                    "own headroom (default: STBL_GLOBAL_RESERVE_GIB, else enough to leave 15 GiB free in all; at --ctx 65536 that is "
                    "a reserve of 10.75 GiB). Metal normally keeps its default slots. Above 32K, --kv-policy auto alone uses "
                    "the engine's headroom and the session budget with no extra reserve.")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: all interfaces)")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--prefill", choices=["exact", "fast"], help="how a prompt is computed: exact, bit for bit the "
                    "decode path (the default); fast, faster on long prompts, and the output can change (docs/prefill/fast.md)")
    ap.add_argument("--headroom", type=backends.cache_gib,
                    help="GiB of memory left free when sizing the expert cache, in place of the engine's own headroom (--reserve adds to it)")
    ap.add_argument("--cache-max-gib", type=backends.cache_gib, help="upper bound of the expert cache")
    ap.add_argument("--session-budget-gib", type=backends.cache_gib, default=2.0, help="host memory for saved sessions and prefix snapshots")
    ap.add_argument("--session-disk-gib", type=float, default=None,
                    help="disk in --state-dir for the sessions past --session-budget-gib, read back when they go on (default 16; 0: dropped; "
                         "with --parallel N above 1: dropped too, but one still in an idle slot loses only its checkpoint)")
    ap.add_argument("--keep-old-prefixes", action="store_true",
                    help="keep the prefix snapshots other engine builds of this model saved, which this build cannot load (default: removed "
                         "at start, with a line)")
    ap.add_argument("--max-prefixes", type=int, default=8)
    ap.add_argument("--prefix-min", type=int, default=64, help="shortest system prompt prefix (tokens) worth a snapshot")
    ap.add_argument("--default-chat-template-kwargs", type=defaults_arg(TEMPLATE_KEYS), metavar="JSON",
                    help='thinking for requests that do not say, e.g. {"enable_thinking": true, "reasoning_effort": "medium"} '
                         "(default: no thinking)")
    ap.add_argument("--override-generation-config", type=defaults_arg(SAMPLING_KEYS), metavar="JSON",
                    help='sampling for requests that do not say, e.g. {"temperature": 1.0, "top_k": 20, "top_p": 0.95} (default: greedy)')
    ap.add_argument("--repetition-stop", type=repeat_arg, default=(64, 1024), metavar="PERIOD,SPAN",
                    help="end a generation (finish_reason length, stbl.stopped repetition) once its last SPAN tokens repeat a stretch "
                         "of at most PERIOD tokens (default 64,1024; 0: off)")
    ap.add_argument("--thinking-budget", type=int, metavar="N",
                    help="in thinking mode, for requests without \"thinking_budget\": after N reasoning tokens the thinking is closed "
                         "(a closing line and the end of thinking are fed) and the answer generated (default: no budget)")
    ap.add_argument("--context-shift", action="store_true",
                    help="a conversation that does not fit drops its earliest turns (the system prompt and tools stay) instead of a 400; "
                         "a request's \"context_shift\": true / false overrides it. Its output is then the model's answer to the shorter "
                         "conversation, no longer the one to the request as sent")
    ap.add_argument("--context-shift-ratio", type=float, default=0.25,
                    help="with --context-shift: drop turns until the prompt is at most (1 - this) of the context (default 0.25)")
    ap.add_argument("--draft-accept-ratio", type=ratio_arg, default=1.0, metavar="R",
                    help="for requests without \"draft_accept_ratio\": accept a draft whose probability is at least R times the top "
                         "token's (1, the default: only the model's own tokens, the output is the model's; below 1 faster, and the "
                         "output may differ: usage.lenient_tokens counts the tokens taken that way)")
    ap.add_argument("--prefill-chunk-s", type=float, default=0.0, metavar="S",
                    help="a streamed request's long prefill goes in pieces of about S seconds (sized by the prefill rate measured on the "
                         "pieces before), so a client that leaves stops it within about S seconds; with the default prefill the state is bit "
                         "for bit the same as one call, and each piece adds a fixed part of a prefill pass (0, the default: one call, and a client that "
                         "leaves stops the turn after its prefill; a request that does not stream: always one call). "
                         "With --parallel N above 1, while another request needs the engine, a prompt is split into small pieces regardless of S")
    ap.add_argument("--heartbeat-s", type=float, default=15.0,
                    help="a stream that has sent nothing for this long (waiting for the engine, prefilling) gets a comment line (0: none)")
    ap.add_argument("--message-checkpoints", action="store_true",
                    help="also save each conversation's state at earlier message boundaries (spaced by what --session-budget-gib "
                         "leaves, given the context and the measured state size), so a resent history changed in its middle is "
                         "prefilled only from the last boundary before the change; a budget under about three states at a whole "
                         "context leaves no room for them (the log says so and the size)")
    ap.add_argument("--no-prompt-checkpoint", action="store_true",
                    help="do not save each conversation's state where its prompt's history ends (a resent history whose last answer "
                         "comes back changed then starts over from the system prefix)")
    ap.add_argument("--state-dir", default=os.path.expanduser("~/.cache/stblarge"))
    ap.add_argument("--no-warm", action="store_true", help="do not read the expert cache manifest back at start")
    backends.add_args(ap)
    ap.add_argument("--model", default=CKPT, help=f"official checkpoint directory (default: STBL_OFFICIAL or {CKPT})")
    ap.add_argument("--served-model-name", nargs="+", help="model ids in /v1/models, the names a request may give (default: the "
                    "directory name); responses carry the request's, else the first")
    ap.add_argument("--responses-store", type=int, default=256, metavar="N",
                    help="/v1/responses: keep the last N responses in memory for previous_response_id and GET /v1/responses/{id} (least recently used dropped; a request with \"store\": false is not kept; 0: none)")
    ap.add_argument("--mid-system", choices=["inline", "merge", "reject"], default="inline",
                    help="a system message after the conversation has started (Anthropic's role \"system\" in messages, a later chat "
                         "or Responses system message, a later developer message where the model's chat template refuses "
                         "that role): inline (the default) leaves it where it stands, as a system turn "
                         "when the model's chat template renders one there, else as a user message <system-reminder>...</system-reminder> "
                         "(after the results when it falls between tool calls and their results); merge puts its text in the leading "
                         "system message; reject answers 400")
    ap.add_argument("--responses-strict-tools", action="store_true",
                    help="/v1/responses: a tool the API's own servers run (web_search, file_search, mcp, ...) is a 400 instead of "
                         "skipped (logged, not echoed in the response's tools)")
    ap.add_argument("--slot-save-path", metavar="DIR",
                    help="POST /slots/{conversation id}?action=save / restore {\"filename\": NAME} keep a conversation's engine "
                         "state in DIR (llama.cpp server's option; default: off)")
    ap.add_argument("--server-dev-mode", action="store_true",
                    help="for tests: also answer GET /v1/stbl/stats and POST /v1/stbl/turn (token ids fed to a conversation as they are); "
                         "not for a server others can reach (default: off, both are a 404)")
    ap.add_argument("--api-key", help="require this key (Authorization: Bearer KEY, or x-api-key) on every endpoint but /health")
    ap.add_argument("--parallel", type=int, default=1, metavar="N",
                    help="requests served at once (default 1: one at a time). N > 1 (at most 64): N sequence slots of --ctx positions each, "
                         "on a model that has them (Qwen3.8-Flash-Next, Qwen4-35B-A3B); each request's output is the one "
                         "it gets alone (draft_accept_ratio 1: a lower ratio's output follows the drafts by its definition)")
    ap.add_argument("--max-body-mib", type=float, metavar="MIB",
                    help="a request body above MIB MiB is a 413, not read (default: 256, more for a --ctx whose longest prompt takes more "
                         "in JSON, less while the free memory does not take that much read and parsed)")
    ap.add_argument("--max-n", type=int, default=32, metavar="N",
                    help="the most choices a chat request's n asks for (generated one after another; default 32)")
    ap.add_argument("--max-images", type=int, metavar="N",
                    help="the most images one request's messages hold, earlier turns' included; more is a 400 (default: no bound)")
    ap.add_argument("--socket-timeout-s", type=float, default=300, metavar="S",
                    help="a connection that sends or takes nothing for S seconds is closed (a slow or stalled client; "
                         "default 300, 0: never)")
    ap.add_argument("--allow-host", action="append", default=[], metavar="HOST",
                    help="on a loopback --host without --api-key, also take requests whose Host is HOST (a name as a reverse proxy "
                         "passes it on; HOST:PORT for that port only; repeatable). localhost and IP addresses are always taken")
    ap.add_argument("--max-queue", type=int, default=0, metavar="N",
                    help="with --parallel: a request that finds N others waiting gets a 503 (default 0: no bound, they wait)")
    a = ap.parse_args()
    if not 1 <= a.parallel <= 64 or a.max_queue < 0:
        ap.error("--parallel N: 1 <= N <= 64 (the engine's most sequence slots); --max-queue N: N >= 0")
    if (a.max_body_mib is not None and a.max_body_mib <= 0) or a.max_n < 1 or a.socket_timeout_s < 0:
        ap.error("--max-body-mib MIB: above 0; --max-n N: N >= 1; --socket-timeout-s S: S >= 0")
    if a.max_images is not None and a.max_images < 0:
        ap.error("--max-images N: N >= 0")
    a.session_disk_gib, why = session_disk(a.session_disk_gib, a.parallel)
    if why:
        ap.error(why)
    if a.max_queue and a.parallel == 1:
        ap.error("--max-queue bounds the requests waiting for a slot of --parallel N (N > 1); add --parallel N, or leave --max-queue "
                 "out (one at a time, the others wait without bound)")
    a.prefill_chunk_streams_only = True  # the server: a stream's prefill only (the terminal chat: every one, its Engine's default)
    if prepare is None:
        CKPT = use_model(a.model)
    NAMES = a.served_model_name or [os.path.basename(os.path.expanduser(a.model).rstrip("/"))]
    MODEL = NAMES[0]
    # noswap may re-exec on Linux. A restarted process would mistake the defaults below for user limits.
    run.noswap()
    features = backends.given_features(a.parallel, a.prefill)
    if a.headroom is not None:
        os.environ["STBL_CACHE_HEADROOM_GIB"] = str(a.headroom)
    if a.cache_max_gib is not None:
        os.environ["STBL_CACHE_MAX_GIB"] = str(a.cache_max_gib)
    Handler.api_key, Handler.heartbeat_s = a.api_key, a.heartbeat_s
    Handler.loopback = a.host == "localhost" or is_loopback(a.host)
    Handler.allow_hosts = frozenset(h.strip().lower() for h in a.allow_host)
    Handler.max_body, Handler.max_n, Handler.timeout = a.max_body_mib and int(a.max_body_mib * (1 << 20)), a.max_n, a.socket_timeout_s or None
    Handler.resp_store, Handler.strict_tools = responses_api.Store(a.responses_store), a.responses_strict_tools
    Handler.slot_dir, Handler.dev_mode = a.slot_save_path, a.server_dev_mode
    a.lib = backends.choose(a.lib, a.backend, a.model)
    slots = backends.metal_expert_slots(a)
    backends.apply_kv_policy(a.lib, a.kv_policy, a.backend)
    engine = run.check_lib(a.lib, a.backend)  # before the port opens and anything is fetched
    a.open_entry = backends.open_entry(a.lib, a.backend, engine, a.reserve, ctx=a.ctx, experts=slots,
                                       session_budget=a.session_budget_gib)
    backends.refuse_features(a.lib, a.backend, features)
    # Automatic KV sizing alone should not spend the saved memory on an implicit 15 GiB headroom.
    auto_only = (a.open_entry == "stbl_metal_open_with_limits" and backends.auto_tiered(a.ctx)
                 and not any(backends.active_limit(k, float(os.environ[k]))
                             for k in backends.CACHE_LIMIT_VARS if os.environ.get(k)))
    reserve = apply_reserve(a.reserve, a.ctx, free=None if auto_only else 15)
    os.environ.setdefault("STBL_CACHE_RESERVE_GIB", str(a.session_budget_gib))  # the saved sessions live in host memory
    run.raise_memlock()  # before any thread (stblarge serve: done already)
    Handler.trim = give_back()  # after noswap, which may run this process again
    if a.server_dev_mode:
        log("--server-dev-mode: the test endpoints /v1/stbl/stats and /v1/stbl/turn answer; do not use it on a server others can reach")
    try:  # before the load: a port in use costs no memory
        httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError as e:
        sys.exit(f"stblarge serve: cannot listen on {a.host}:{a.port}: " + (
            "the port is in use (by another server, perhaps another stblarge serve); pick another with --port N"
            if e.errno == errno.EADDRINUSE else (e.strerror or str(e))))
    listen_queue(httpd)
    httpd.daemon_threads = True
    stop = threading.Event()

    def on_signal(signum, frame):
        if not stop.is_set():
            stop.set()
            if Handler.eng is not None:  # the request in progress finishes; the waiting ones get a 503 (closing)
                Handler.eng.closing = True
            threading.Thread(target=stop_serving, args=(httpd,), daemon=True).start()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def load():  # requests get 503 until Handler.eng is set
        global CKPT
        try:
            if prepare is not None:
                if hasattr(prepare, "backend"):
                    prepare.backend = backends.row_of(a.lib, a.backend)
                CKPT = prepare()
                Handler.slow = getattr(prepare, "slow", None)
            set_prefill(a.prefill, CKPT)
            Engine.tok_chars, Engine.tok_bytes, known = tokenizer_bounds(CKPT)
            log(f"tokenizing takes {Engine.tok_bytes:.0f} bytes of memory a byte of text ({'measured' if known else 'not measured: the most known'}), "
                f"a token covers at most {Engine.tok_chars or 'an unknown number of'} characters")
            if a.parallel > 1:
                import serve_conc
                eng = serve_conc.conc_engine(sys.modules[__name__])(a)
            else:
                eng = Engine(a)
        except BaseException as e:  # noqa: BLE001  (stbl_open failing exits with its reason)
            if stop.is_set():  # shutdown cancelled preparation and owns the exit status
                return
            log(f"load failed: {e}")
            os._exit(1)
        eng.t_start = time.time()
        Handler.eng = eng
        if not a.no_warm:
            threading.Thread(target=eng.warm, args=(stop,), daemon=True).start()
        fixed = a.open_entry == "stbl_open" and backends.row_of(a.lib, a.backend) is backends.METAL
        kept = "not applied on Metal" if fixed else f"{reserve:.17g} GiB"
        log(f"listening on {a.host}:{a.port}, reserve {kept}" + (f"; {Handler.slow}" if Handler.slow else ""))
    threading.Thread(target=load, daemon=True).start()
    log(f"port {a.host}:{a.port} open, loading the model (503 until it is ready)")
    httpd.serve_forever()
    eng = Handler.eng
    if eng is None:
        log("exit before the model was loaded")
        if prepare is not None and hasattr(prepare, "cancel"):
            prepare.cancel()  # a converter it started (a rerun goes on from where it stopped)
        os._exit(0)
    with eng.exclusive(request=False):  # the request in progress finishes first
        n = eng.save_manifest()
        eng.save_prefixes()
        if eng.tiered_kv:  # their files may hold all of --session-disk-gib: not left for the next start to remove
            for sid in list(eng.sessions):
                eng.drop(sid)
        log(f"exit: cache manifest {n} experts, {len(eng.prefixes)} prefix snapshots in {a.state_dir}")
        close_images(eng)
        eng.lib.stbl_close(eng.m)
        os._exit(0)  # still holding the lock: no waiting request reaches the closed engine


if __name__ == "__main__":
    main()
