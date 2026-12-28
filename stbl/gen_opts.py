"""Generation options shared by serve.py and the terminal chat: forced tool calls (tool_choice "required" / a named function),
the logit processors (penalties, min_p, logit_bias, min_tokens, bad_words) and the thinking budget. Plain Python and numpy;
each does nothing unless its request key is given.

Forced tool calls (as vLLM does them: the reply is JSON the schema allows, then read as the calls):
  a named function   the reply is that function's arguments (its parameters schema); one call
  "required"         the reply is a JSON array of {"name": <a tool's name>, "parameters": <its arguments>}, one or more calls
The model writes JSON instead of its own tool-call format there; the schemas go through json_constraint.py (its keywords).

Logit processors, applied to a verified position's logits before the token is picked, in this order (vLLM's, from memory):
  logit_bias {token id: bias}      added
  min_tokens N                     the end tokens (and stop_token_ids) at -inf while fewer than N tokens are out
  bad_words [string]               the token that would complete one (its tokens, the earlier ones already out) at -inf
  repetition_penalty r (> 0)       a token in the prompt or the output: logit / r when positive, logit * r otherwise
  frequency_penalty f, presence_penalty p   minus f * (its count in the output) + p * (it is in the output)
  dry_multiplier m (> 0), dry_base b (1.75), dry_allowed_length a (2), dry_penalty_last_n (-1: all), dry_sequence_breakers
                                   DRY (text-generation-webui PR 5677): a token that would extend a stretch of the context
                                   (prompt and output, the last dry_penalty_last_n tokens) repeating an earlier one, the match n
                                   tokens long (n >= a), minus m * b^(n - a); a match does not run through a breaker (a token whose
                                   text holds one of the strings; default "\n", ":", '"', "*"), and breakers are never penalized
  min_p m (after temperature)      Sampler: tokens below m times the top probability dropped
Each position's processors see the output as it is up to that position (accepted drafts included), so verifying several
positions at once gives the tokens one position at a time would.
"""

import json
import re

import numpy as np

import json_constraint

LIST_MAX = 1024  # the most bad_words (and serve's stop strings) a request gives: each is looked at for every token


def forced_tools(tools, tool_choice, parallel=True):
    """(json schema, mode) for a tool_choice that forces a call, or None for "auto" / "none" / not given. mode: the named
    function's name, or "required" (parallel False, the request's parallel_tool_calls: exactly one call). ValueError (400) for
    a choice that names no tool, or forced calls without tools."""
    if tool_choice in (None, "auto", "none"):
        return None
    fns = [t.get("function", t) for t in tools or []]
    if not fns:
        raise ValueError("tool_choice forces a call: tools are required")
    if tool_choice == "required":
        alts = [{"type": "object", "properties": {"name": {"const": f["name"]}, "parameters": f.get("parameters") or {"type": "object"}},
                 "required": ["name", "parameters"]} for f in fns]
        one = {} if parallel is not False else {"maxItems": 1}
        return {"type": "array", "minItems": 1, **one, "items": alts[0] if len(alts) == 1 else {"anyOf": alts}}, "required"
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        f = next((f for f in fns if f.get("name") == name), None)
        if f is None:
            raise ValueError(f"tool_choice names function {name!r}, which is not in tools")
        return f.get("parameters") or {"type": "object"}, name
    raise ValueError(f"tool_choice {json.dumps(tool_choice)}: \"auto\", \"none\", \"required\" or {{\"type\": \"function\", \"function\": {{\"name\": ...}}}}")


def forced_calls(text, mode):
    """The tool calls of a forced reply (the JSON text): [{"type", "function": {"name", "arguments"}}], the whole ones of a reply that
    was cut."""
    dec, calls, at = json.JSONDecoder(), [], 0
    try:
        if mode != "required":
            calls.append((mode, dec.raw_decode(text.lstrip())[0]))
        while mode == "required" and (m := re.compile(r"\s*[\[,]\s*").match(text, at)):
            v, at = dec.raw_decode(text, m.end())
            calls.append((v["name"], v["parameters"]))
    except ValueError:  # the one it was cut in
        pass
    return [{"type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for n, a in calls]


def check_schemas(tools):
    """strict tools: their parameter schemas must compile (400 otherwise), as they are what a forced call is held to."""
    for t in tools or []:
        f = t.get("function", t)
        if f.get("strict"):
            json_constraint.compile_schema(f.get("parameters") or {"type": "object"}, f"tools.{f.get('name')}.parameters")


class LogitProc:
    """The request's logit processors (module doc); of() gives None when it asks for none (the plain path)."""
    KEYS = ("logit_bias", "min_tokens", "bad_words", "repetition_penalty", "frequency_penalty", "presence_penalty", "dry_multiplier",
            "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers")
    BREAKERS = ["\n", ":", '"', "*"]  # DRY's default sequence breakers (text-generation-webui's, llama.cpp's)

    def __init__(self, req, tok, eos_ids, stop_ids=()):
        self.bias = {int(k): float(v) for k, v in (req.get("logit_bias") or {}).items()}
        self.min_tokens = int(req.get("min_tokens") or 0)
        self.rep = float(req.get("repetition_penalty") or 1.0)
        self.freq, self.pres = float(req.get("frequency_penalty") or 0.0), float(req.get("presence_penalty") or 0.0)
        self.ends = sorted(set(eos_ids) | set(stop_ids))
        self.bad = [tok.encode(w, add_special_tokens=False) for w in req.get("bad_words") or []]
        self.bad = [b for b in self.bad if b]
        self.prompt = None  # set by the turn: the prompt's tokens (repetition_penalty counts them too)
        self.dry = float(req.get("dry_multiplier") or 0.0)
        self.dry_base, self.dry_allowed = float(req.get("dry_base") or 1.75), int(req.get("dry_allowed_length") or 2)
        n = req.get("dry_penalty_last_n")
        self.dry_last = -1 if n is None else int(n)
        self.breakers = self.BREAKERS if req.get("dry_sequence_breakers") is None else list(req["dry_sequence_breakers"])
        self.tok, self.is_brk = tok, {}

    @staticmethod
    def of(req, tok, eos_ids, stop_ids=()):
        """None when no key is given (or each is its neutral value); ValueError (400) on a bad value."""
        lb = req.get("logit_bias")
        if lb is not None and (not isinstance(lb, dict) or not all(str(k).lstrip("-").isdigit() and isinstance(v, (int, float))
                                                                    and not isinstance(v, bool) and -100 <= v <= 100 for k, v in lb.items())):
            raise ValueError("logit_bias must map token ids to numbers from -100 to 100")
        mt = req.get("min_tokens")
        if mt is not None and (isinstance(mt, bool) or not isinstance(mt, int) or mt < 0):
            raise ValueError(f"min_tokens must be an integer >= 0, got {mt!r}")
        bw = req.get("bad_words")
        if bw is not None and (not isinstance(bw, list) or not all(isinstance(w, str) for w in bw)):
            raise ValueError("bad_words must be a list of strings")
        if bw is not None and len(bw) > LIST_MAX:  # each is looked at for every token
            raise ValueError(f"bad_words takes at most {LIST_MAX} strings, got {len(bw)}")
        rp = req.get("repetition_penalty")
        if rp is not None and (isinstance(rp, bool) or not isinstance(rp, (int, float)) or not rp > 0):
            raise ValueError(f"repetition_penalty must be > 0, got {rp!r}")
        for k in ("frequency_penalty", "presence_penalty"):
            v = req.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not -2 <= v <= 2):
                raise ValueError(f"{k} must be from -2 to 2, got {v!r}")
        for k, lo in (("dry_multiplier", 0), ("dry_base", 1)):
            v = req.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not v >= lo or (k == "dry_base" and v == 1)):
                raise ValueError(f"{k} must be a number {'>= 0' if lo == 0 else '> 1'}, got {v!r}")
        for k, lo in (("dry_allowed_length", 1), ("dry_penalty_last_n", -1)):
            v = req.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < lo):
                raise ValueError(f"{k} must be an integer >= {lo}, got {v!r}")
        sb = req.get("dry_sequence_breakers")
        if sb is not None and (not isinstance(sb, list) or not all(isinstance(w, str) and w for w in sb)):
            raise ValueError("dry_sequence_breakers must be a list of non-empty strings")
        dry = bool(req.get("dry_multiplier")) and req.get("dry_penalty_last_n") != 0
        if not (lb or mt or bw or (rp is not None and rp != 1) or req.get("frequency_penalty") or req.get("presence_penalty") or dry):
            return None
        return LogitProc(req, tok, eos_ids, stop_ids)

    def apply(self, logits, out):
        """The processed logits (float32, a copy) of a position whose output so far is `out` (the prompt not included)."""
        z = logits.astype(np.float32, copy=True)
        for t, b in self.bias.items():
            if 0 <= t < len(z):
                z[t] += b
        if len(out) < self.min_tokens:
            z[[t for t in self.ends if t < len(z)]] = -np.inf
        for b in self.bad:
            if len(b) == 1 or (len(out) >= len(b) - 1 and list(out[len(out) - len(b) + 1:]) == b[:-1]):
                z[b[-1]] = -np.inf
        if self.rep != 1.0:
            seen = np.unique(np.concatenate([np.asarray(self.prompt or [], np.int64), np.asarray(out, np.int64)]).astype(np.int64))
            seen = seen[(seen >= 0) & (seen < len(z))]
            v = z[seen]
            z[seen] = np.where(v > 0, v / np.float32(self.rep), v * np.float32(self.rep))
        if (self.freq or self.pres) and len(out):
            ids, cnt = np.unique(np.asarray(out, np.int64), return_counts=True)
            keep = (ids >= 0) & (ids < len(z))
            ids, cnt = ids[keep], cnt[keep]
            z[ids] -= np.float32(self.freq) * cnt.astype(np.float32) + np.float32(self.pres)
        if self.dry and self.dry_last != 0:
            self.apply_dry(z, list(self.prompt or []) + list(out))
        return z

    def breaker(self, t):
        if t not in self.is_brk:
            text = self.tok.decode([int(t)])
            self.is_brk[t] = any(b in text for b in self.breakers)
        return self.is_brk[t]

    def apply_dry(self, z, ctx):
        """DRY on z (in place) after the context ctx: for each earlier j with ctx[j] = the last token, the match n = how many
        tokens ending at j equal those ending at the last one (breakers end it); the token after j loses m * b^(n - a) when
        n >= a (the largest penalty when several j give it)."""
        c = np.asarray(ctx[-self.dry_last:] if self.dry_last > 0 else ctx, np.int64)
        L = len(c) - 1
        if L < 1:
            return
        brk = np.array([self.breaker(int(t)) for t in c])
        if brk[L]:
            return
        js = np.nonzero(c[:L] == c[L])[0]
        n = np.ones(len(js), np.int64)
        alive = np.ones(len(js), bool)
        k = 1
        while alive.any() and k <= L:
            ok = alive & (js - k >= 0)
            jj = np.where(ok, js - k, 0)
            ok &= (c[jj] == c[L - k]) & ~brk[L - k]
            n += ok
            alive = ok
            k += 1
        pen = {}
        for j, m in zip(js.tolist(), n.tolist()):
            t = int(c[j + 1])
            if m >= self.dry_allowed and not brk[j + 1] and 0 <= t < len(z):
                pen[t] = max(pen.get(t, 0.0), self.dry * self.dry_base ** (m - self.dry_allowed))
        for t, v in pen.items():
            z[t] -= np.float32(v)


def think_close(end):
    """What is fed when the thinking budget is reached: a closing line (Qwen's own wording for this, from its model card,
    from memory) and the model's end-of-thinking string `end`, then the blank line its answers start after."""
    return "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n" + end + "\n\n"


def think_budget_of(req, default=None):
    """The request's thinking_budget (tokens of reasoning before the answer is started for it), else the server's; None: none."""
    v = req.get("thinking_budget")
    v = default if v is None else v
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"thinking_budget must be an integer >= 0, got {v!r}")
    return v
