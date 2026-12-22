# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
# Derived from mistral_common (github.com/mistralai/mistral-common, Mistral AI), Apache License 2.0:
# its Tekkenizer, rewritten on the tokenizers library; this file is distributed under AGPL-3.0 with the rest of the repository.
"""A Mistral checkpoint's tekken.json tokenizer without mistral_common: the byte-level BPE that mistral_common's Tekkenizer runs
through tiktoken, built at load into the tokenizers library (the engine's existing dependency). Shared by the models whose
checkpoints are in Mistral's native format (params.json, consolidated*.safetensors, tekken.json): it reads a file format, as
run.py's Tok reads tokenizer.json, and holds nothing of one model.

tekken.json: config.pattern (the pre-tokenizer's regex, tiktoken's pat_str), vocab [{rank, token_bytes (base64), token_str}]
(the mergeable ranks), special_tokens [{rank, token_str, is_control}]; a token's id is its rank, plus
config.default_num_special_tokens for a vocab token (the special tokens take the ids below). As Tekkenizer, the vocabulary is cut to
default_vocab_size - num_special_tokens entries, and special tokens the file does not list are <SPECIAL_{id}>.

How tiktoken's BPE maps onto tokenizers' (checked token by token against mistral_common's Tekkenizer.encode on about 14M tokens of
text): a text is split by the pattern, and each piece is one token when it is in the vocabulary (tokenizers:
ignore_merges), else its bytes are merged pairwise, the pair whose concatenation has the lowest rank first. The merges list holds
every split (a, b) of each token t into two tokens, ordered by t's rank (then a's, b's), so tokenizers' merge priority is the rank
of the token a merge makes, as tiktoken's is.

Two encodings: encode_plain(text) is Tekkenizer.encode(text, bos=False, eos=False), the text alone, never a special token (what
mistral_common's chat encoder tokenizes each piece of a conversation with); encode(text, add_special_tokens) is what run.py's
Tok gives the engine's frontends, as the tokenizers library gives it for a tokenizer.json with added tokens: a special token's
text in the text is that token (serve.py encodes the end-of-thinking and end-of-sequence strings), and add_special_tokens puts
<s> first (as Mistral's tokenizer in vLLM does for a completion's prompt). decode keeps a special token as its token_str.
"""

import base64
import json
import os
import re
import threading

_BYTES_TO_UNICODE = None
_CACHE, _LOCK = {}, threading.Lock()


def bytes_to_unicode():
    """GPT-2's byte-level alphabet (the tokenizers ByteLevel model's): byte -> character."""
    global _BYTES_TO_UNICODE
    if _BYTES_TO_UNICODE is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BYTES_TO_UNICODE = {b: chr(c) for b, c in zip(bs, cs)}
    return _BYTES_TO_UNICODE


def load(path):
    """The Tekken of the file at path, built once per process (run.py's Tok and the model's chat.py share it)."""
    key = os.path.realpath(path)
    with _LOCK:
        t = _CACHE.get(key)
        if t is None:
            t = _CACHE[key] = Tekken(path)
        return t


class Tekken:
    def __init__(self, path):
        from tokenizers import Regex, Tokenizer, decoders, pre_tokenizers
        from tokenizers.models import BPE
        try:
            with open(path, encoding="utf-8") as f:
                spec = json.load(f)
        except (OSError, ValueError) as e:
            raise SystemExit(f"{path}: not a readable tekken.json ({type(e).__name__}: {e})") from None
        for key in ("config", "vocab", "special_tokens"):
            if key not in spec:
                raise SystemExit(f"{path}: tekken.json without {key!r}")
        cfg = spec["config"]
        for key in ("pattern", "default_vocab_size", "default_num_special_tokens"):
            if key not in cfg:
                raise SystemExit(f"{path}: tekken.json config without {key!r}")
        self.path, self.version = path, cfg.get("version")
        self.model_settings_builder = spec.get("model_settings_builder")
        n_special = self.num_special_tokens = cfg["default_num_special_tokens"]
        inner = cfg["default_vocab_size"] - n_special
        vocab = spec["vocab"][:inner]
        if inner < 0 or len(vocab) != inner:
            raise SystemExit(f"{path}: tekken.json has {len(spec['vocab'])} vocab tokens, config asks for {inner}")
        special = [None] * n_special
        for t in spec["special_tokens"]:
            if not 0 <= t["rank"] < n_special or special[t["rank"]] is not None:
                raise SystemExit(f"{path}: tekken.json special token {t!r} out of place")
            special[t["rank"]] = t["token_str"]
        self.special = [s if s is not None else f"<SPECIAL_{i}>" for i, s in enumerate(special)]
        self.special_ids = {s: i for i, s in enumerate(self.special)}
        self.bos_id, self.eos_id = self.special_ids.get("<s>"), self.special_ids.get("</s>")
        if self.eos_id is None:
            raise SystemExit(f"{path}: tekken.json has no </s> special token")

        # the vocabulary: bytes by rank (ids rank + n_special), merges every split of a token into two tokens, by its rank
        self.bytes = toks = [base64.b64decode(v["token_bytes"]) for v in vocab]
        rank = {b: i for i, b in enumerate(toks)}
        if len(rank) != len(toks):
            raise SystemExit(f"{path}: tekken.json vocab has repeated token_bytes")
        merges = []
        for b in toks:
            if len(b) < 2:
                continue
            local = []
            for i in range(1, len(b)):
                left = rank.get(b[:i])
                if left is None:
                    continue
                right = rank.get(b[i:])
                if right is not None:
                    local.append((left, right))
            local.sort()
            merges += local
        enc = bytes_to_unicode()
        strs = ["".join(enc[x] for x in b) for b in toks]
        model = BPE({s: i + n_special for i, s in enumerate(strs)}, [(strs[a], strs[b]) for a, b in merges], fuse_unk=False,
                    ignore_merges=True)
        self.t = Tokenizer(model)
        self.t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(cfg["pattern"]), behavior="isolated", invert=False),
                                                        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        self.t.decoder = decoders.ByteLevel()
        self._split = re.compile("(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")")
        self._by_str = {}  # token_str -> id of the vocab tokens (convert_tokens_to_ids), built on first use
        # encode_plain's long runs of digits (\p{N}): the pattern's \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) reads ahead to the run's
        # end at each piece, a time quadratic in the run's length (a megabyte of digits: minutes, the engine held)
        self._runs = pre_tokenizers.Split(Regex(r"\p{N}{%d,}" % self.LONG_RUN), behavior="removed")
        self._groups = {}  # a run's three-digit piece -> its ids

    def __len__(self):
        return self.num_special_tokens + len(self.bytes)

    LONG_RUN = 64  # digits in a row that encode_plain splits off itself

    def encode_plain(self, text):
        """Tekkenizer.encode(text, bos=False, eos=False): the text's ids, a special token's text as plain text.
        A run of LONG_RUN or more digits (\\p{N}) is split as the pattern splits it, in linear time: the pattern cuts a run of
        n digits into a first piece of n % 3 (else 3) and pieces of 3, whatever stands around it (no other alternative takes a
        digit, the pattern looks at nothing before a piece); so the text up to the first piece (which then ends a run of its
        own length, a digit still after any white space before it) is encoded as it is, each later piece on its own."""
        if not text:
            return []
        if len(text) < self.LONG_RUN:
            return self._ids(text)
        runs, pos = [], 0
        for _, (a, b) in self._runs.pre_tokenize_str(text) + [("", (len(text), len(text)))]:
            if a > pos:
                runs.append((pos, a))
            pos = b
        if not runs:
            return self._ids(text)
        ids, start = [], 0
        for a, b in runs:
            first = a + ((b - a) % 3 or 3)
            ids += self._ids(text[start:first])
            for k in range(first, b, 3):
                g = text[k:k + 3]
                got = self._groups.get(g)
                if got is None:
                    got = self._groups[g] = self._ids(g)
                ids += got
            start = b
        if start < len(text):
            ids += self._ids(text[start:])
        return ids

    def _ids(self, text):
        """The tokenizers library's ids of text; ValueError where its regex gives up (onig's retry limit: some ten million
        characters of one class in a row, such as white space or capitals), which the library raises as a PanicException, a
        BaseException that a server's handlers of Exception let through."""
        try:
            return self.t.encode(text, add_special_tokens=False).ids
        except BaseException as e:
            if type(e).__name__ != "PanicException":
                raise
            raise ValueError(f"the tokenizer cannot split this text ({len(text)} characters): {str(e)[:200]}") from None

    def encode(self, text, add_special_tokens=True):
        """The text's ids with every special token's text read as that token; add_special_tokens: <s> first."""
        ids = [self.bos_id] if add_special_tokens and self.bos_id is not None else []
        for i, piece in enumerate(self._split.split(text)):
            if i % 2:
                ids.append(self.special_ids[piece])
            elif piece:
                ids += self.encode_plain(piece)
        return ids

    def token_bytes(self, t):
        """The bytes of token t in the output; None for a special token (never part of the text a constraint reads)."""
        t -= self.num_special_tokens
        return self.bytes[t] if 0 <= t < len(self.bytes) else None

    def decode(self, ids):
        """The text of ids, a special token as its token_str, bytes that are not UTF-8 as U+FFFD (as Tekkenizer.decode with
        SpecialTokenPolicy.KEEP)."""
        out, run, n, size = [], [], self.num_special_tokens, len(self)
        for t in ([ids] if isinstance(ids, int) else ids):
            t = int(t)
            if not 0 <= t < size:  # (a negative id would index from the end)
                raise ValueError(f"token id {t} is not in the vocabulary (0 to {size - 1})")
            if t < n:
                if run:
                    out.append(b"".join(run).decode("utf-8", errors="replace"))
                    run = []
                out.append(self.special[t])
            else:
                run.append(self.bytes[t - n])
        if run:
            out.append(b"".join(run).decode("utf-8", errors="replace"))
        return "".join(out)

    def convert_tokens_to_ids(self, token):
        """The id of a special token's token_str, or of the vocab token whose bytes are token's UTF-8; None for neither."""
        if token in self.special_ids:
            return self.special_ids[token]
        if not self._by_str:
            n = self.num_special_tokens
            self._by_str = {b: i + n for i, b in enumerate(self.bytes)}
        return self._by_str.get(token.encode("utf-8"))
