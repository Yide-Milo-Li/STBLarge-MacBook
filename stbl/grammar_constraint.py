"""Grammar constraints for serve.py (llama.cpp's GBNF and the EBNF of vLLM's default backend, xgrammar), and the request fields
of every structured-output constraint (of_request).

The grammar text is parsed into rules, lowered to rules over bytes (a character class becomes the byte sequences of its UTF-8
encodings, a repetition its own rules), and walked as a set of stacks (a pushdown automaton: CFG). Taken (the two dialects'
union where they agree):
  name ::= alternatives      names of letters, digits, '-', '_', '.'; a rule ends where the next `name ::=` starts; root is
                             where the output starts; # comments to the end of the line; any whitespace between items
  "literal"                  escapes \\n \\r \\t \\\\ \\" \\' \\/ \\? \\[ \\] \\- \\b \\f \\a \\v \\0 \\e, \\xHH (two digits, as GBNF),
                             \\uHHHH, \\UHHHHHHHH
  [a-z0-9] [^"\\\\] [^]       character classes (the same escapes; [^] is any character), .  any character
  ( ) | * + ? {m} {m,} {m,n}  grouping, alternation, repetition (counts up to REP_MAX)
A rule that starts with itself (A ::= A x | y) is rewritten without that (A ::= y T, T ::= x T | empty: the same language);
alternatives that can derive no text are dropped. Refused (GrammarError, a 400 naming it): Lark grammars (no ::=), token
references (<[id]>, <name>, !<...>), xgrammar's macros (Regex(...), TagDispatch(...) ...) and rule options (name[...]),
lookahead (= ...), \\d \\w \\s in a class, a rule defined twice, an undefined rule, no root, left recursion through other rules or
through nullable items in front, a grammar that matches no text.
Limits: a stack deeper than MAX_DEPTH frames (nesting) is dropped (a token that would need it is not allowed: the output stays
in the grammar, nested no deeper), at most MAX_STACKS stacks a state (the rest dropped, the same way)."""

import json
import threading
from collections import OrderedDict

import json_constraint
from regex_constraint import ANY, REP_MAX, complement, compile_regex, norm, utf8_seqs
from token_mask import DEAD, Automaton

MAX_DEPTH = 512
MAX_STACKS = 4096
MAX_ELEMS = 400000  # byte and rule items after the lowering
NAME = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
ESC = {"n": 10, "r": 13, "t": 9, "\\": 92, '"': 34, "'": 39, "/": 47, "?": 63, "[": 91, "]": 93, "-": 45, "b": 8, "f": 12,
       "a": 7, "v": 11, "0": 0, "e": 27, "^": 94, "$": 36, ".": 46, "*": 42, "+": 43, "(": 40, ")": 41, "{": 123, "}": 125,
       "|": 124}
HEXLEN = {"x": 2, "u": 4, "U": 8}


class GrammarError(ValueError):
    pass


# ---- the parser: rules {name: expr}; expr ("alt", [("cat", [item])]); item ("lit", bytes) | ("set", ranges) | ("ref", name)
# | ("rep", item, lo, hi or None) | ("grp", expr)
class Parser:
    def __init__(self, s):
        self.s, self.i = s, 0

    def err(self, msg):
        line = self.s.count("\n", 0, self.i) + 1
        raise GrammarError(f"grammar: {msg} (line {line})")

    def peek(self, k=0):
        return self.s[self.i + k] if self.i + k < len(self.s) else None

    def ws(self):
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "#":
                j = self.s.find("\n", self.i)
                self.i = len(self.s) if j < 0 else j
            elif c in " \t\r\n":
                self.i += 1
            else:
                break

    def name(self):
        j = self.i
        while self.peek() is not None and self.peek() in NAME:
            self.i += 1
        return self.s[j:self.i]

    def rule_start(self):
        """Whether a rule definition (name ::=) starts here."""
        j = self.i
        n = self.name()
        if n and self.peek() == "[":  # xgrammar's name[options] ::=
            e = self.s.find("]", self.i)
            if e > 0 and self.s[e + 1:].lstrip(" \t").startswith("::="):
                self.err("rule options (name[...]) are not supported")
        while self.peek() in (" ", "\t"):
            self.i += 1
        ok = bool(n) and self.s.startswith("::=", self.i)
        self.i = j
        return ok

    def parse(self):
        rules = {}
        self.ws()
        while self.i < len(self.s):
            if not self.rule_start():
                self.err("a rule (name ::= ...) expected")
            n = self.name()
            self.ws()
            self.i += 3
            body = self.alt()
            if n in rules:
                self.err(f"rule {n} is defined twice")
            rules[n] = body
            self.ws()
        return rules

    def alt(self):
        seqs = [self.seq()]
        while self.peek() == "|":
            self.i += 1
            seqs.append(self.seq())
        return ("alt", seqs)

    def seq(self):
        items = []
        while True:
            self.ws()
            c = self.peek()
            if c is None or c in "|)" or self.rule_start():
                return ("cat", items)
            items.append(self.quant(self.item()))

    def quant(self, item):
        while self.peek() in (" ", "\t"):
            self.i += 1
        c = self.peek()
        if c is None or c not in "*+?{":
            return item
        self.i += 1
        if c == "{":
            lo, hi = self.count()
        else:
            lo, hi = {"*": (0, None), "+": (1, None), "?": (0, 1)}[c]
        if self.peek() is not None and self.peek() in "*+?{":
            self.err("two repetition operators in a row (group the first: (x+)+)")
        return ("rep", item, lo, hi)

    def count(self):
        def num():
            self.ws()
            j = self.i
            while self.peek() is not None and self.peek().isdigit():
                self.i += 1
            return int(self.s[j:self.i]) if self.i > j else None
        lo = num()
        if lo is None:
            self.err("a repetition count needs its lower bound ({m}, {m,} or {m,n})")
        hi = lo
        self.ws()
        if self.peek() == ",":
            self.i += 1
            hi = num()
            self.ws()
        if self.peek() != "}":
            self.err("invalid repetition count")
        self.i += 1
        if max(lo, hi or 0) > REP_MAX:
            self.err(f"a repetition count above {REP_MAX}")
        if hi is not None and hi < lo:
            self.err("a repetition count whose maximum is below its minimum")
        return lo, hi

    def char(self, where):
        """One character of a literal or a class (escapes read): its code point."""
        c = self.peek()
        if c is None:
            self.err(f"the {where} is not closed")
        if c in "\n\r":
            self.err(f"a raw newline in a {where} (write \\n)")
        self.i += 1
        if c != "\\":
            return ord(c)
        e = self.peek()
        if e is None:
            self.err("the escape sequence is not finished")
        self.i += 1
        if e in HEXLEN:
            h = self.s[self.i:self.i + HEXLEN[e]]
            if len(h) != HEXLEN[e] or any(x not in "0123456789abcdefABCDEF" for x in h):
                self.err(f"\\{e} takes {HEXLEN[e]} hex digits")
            self.i += HEXLEN[e]
            v = int(h, 16)
            if v > 0x10FFFF or 0xD800 <= v <= 0xDFFF:
                self.err(f"\\{e}{h} is not a Unicode scalar value")
            return v
        if e in "dwsDWS":
            self.err(f"\\{e} is not taken in a grammar (write the class, as [0-9])")
        if e not in ESC:
            self.err(f"unknown escape \\{e}")
        return ESC[e]

    def item(self):
        c = self.peek()
        if c == '"':
            self.i += 1
            out = []
            while self.peek() != '"':
                out.append(self.char("literal"))
            self.i += 1
            return ("lit", "".join(map(chr, out)).encode())
        if c == "[":
            self.i += 1
            neg = self.peek() == "^"
            self.i += neg
            items = []
            while self.peek() != "]":
                lo = self.char("class")
                if self.peek() == "-" and self.peek(1) not in ("]", None):
                    self.i += 1
                    hi = self.char("class")
                    if hi < lo:
                        self.err("a range out of order")
                    items.append((lo, hi))
                else:
                    items.append((lo, lo))
            self.i += 1
            r = complement(items) if neg else norm(items)
            if not r:
                self.err("an empty character class")
            return ("set", r)
        if c == "(":
            self.i += 1
            self.ws()
            if self.peek() == "=":
                self.err("lookahead assertions (= ...) are not supported")
            body = self.alt()
            self.ws()
            if self.peek() != ")":
                self.err("the parenthesis is not closed")
            self.i += 1
            return ("grp", body)
        if c == ".":
            self.i += 1
            return ("set", ANY)
        if c in ("<", "!"):
            self.err("token references (<[id]>, <name>, !<...>) are not supported")
        n = self.name()
        if not n:
            self.err(f"unexpected {c!r}")
        if self.peek() == "(":
            self.err(f"macros ({n}(...)) are not supported")
        return ("ref", n)


# ---- lowering: rules as lists of alternatives, an alternative a tuple of items ("b", lo, hi) (a byte in lo..hi) or ("r", rule)
class Lower:
    def __init__(self, rules):
        self.src, self.names, self.rules, self.label, self.sets, self.n = rules, {}, [], [], {}, 0
        for k in rules:
            self.names[k] = self.new(k)
        for k, body in rules.items():
            self.rules[self.names[k]] = [tuple(x) for x in self.alts(body, k)]

    def new(self, label):
        self.rules.append([])
        self.label.append(label)
        return len(self.rules) - 1

    def grow(self, k):
        self.n += k
        if self.n > MAX_ELEMS:
            raise GrammarError(f"grammar: too large (above {MAX_ELEMS} items once repetitions are written out)")

    def alts(self, expr, at):
        return [self.elems(x, at) for x in expr[1]]

    def elems(self, node, at):
        k = node[0]
        if k == "cat":
            out = []
            for x in node[1]:
                out += self.elems(x, at)
            return out
        if k == "lit":
            self.grow(len(node[1]))
            return [("b", b, b) for b in node[1]]
        if k == "set":
            r = self.sets.get(node[1])
            if r is None:
                r = self.sets[node[1]] = self.new(at)
                self.rules[r] = [tuple(("b", a, b) for a, b in seq) for lo, hi in node[1] for seq in utf8_seqs(lo, hi)]
                self.grow(sum(len(x) for x in self.rules[r]))
            return [("r", r)]
        if k == "ref":
            if node[1] not in self.names:
                raise GrammarError(f"grammar: undefined rule {node[1]} (in {at})")
            return [("r", self.names[node[1]])]
        if k == "grp":
            alts = self.alts(node[1], at)
            if len(alts) == 1:
                return alts[0]
            r = self.new(at)
            self.rules[r] = [tuple(x) for x in alts]
            return [("r", r)]
        _, x, lo, hi = node
        one = self.elems(x, at)
        self.grow(len(one) * (lo + (hi - lo if hi is not None else 1)))
        out = one * lo
        if hi is None:  # S ::= x S | empty
            s = self.new(at)
            self.rules[s] = [tuple(one) + (("r", s),), ()]
            return out + [("r", s)]
        prev = None
        for _ in range(hi - lo):  # O_k ::= x O_k-1 | empty
            o = self.new(at)
            self.rules[o] = [tuple(one) + ((("r", prev),) if prev is not None else ()), ()]
            prev = o
        return out + ([("r", prev)] if prev is not None else [])


def _left_rewrite(rules, label):
    """A ::= A x | y  ->  A ::= y T, T ::= x T | empty (T new)."""
    for a in range(len(rules)):
        rec = [alt[1:] for alt in rules[a] if alt[:1] == (("r", a),)]
        if not rec:
            continue
        rest = [alt for alt in rules[a] if alt[:1] != (("r", a),)]
        t = len(rules)
        rules.append([x + (("r", t),) for x in rec if x] + [()])
        label.append(label[a])
        rules[a] = [x + (("r", t),) for x in rest]


def _productive(rules):
    prod = [False] * len(rules)
    changed = True
    while changed:
        changed = False
        for r, alts in enumerate(rules):
            if not prod[r] and any(all(e[0] == "b" or prod[e[1]] for e in alt) for alt in alts):
                prod[r] = changed = True
    return prod


def _nullable(rules):
    null = [False] * len(rules)
    changed = True
    while changed:
        changed = False
        for r, alts in enumerate(rules):
            if not null[r] and any(all(e[0] == "r" and null[e[1]] for e in alt) for alt in alts):
                null[r] = changed = True
    return null


def _check_left(rules, label):
    """Left recursion that would grow the stack: a rule reached again before any byte, through an item that is not the last of
    its alternative (a last item replaces its frame: no growth)."""
    null = _nullable(rules)
    edges = [[] for _ in rules]  # (target, grows)
    for r, alts in enumerate(rules):
        for alt in alts:
            for i, e in enumerate(alt):
                if e[0] == "b":
                    break
                edges[r].append((e[1], i + 1 < len(alt)))
                if not null[e[1]]:
                    break
    # strongly connected components (iterative Tarjan)
    index, low, on, stack, comp, n = {}, {}, set(), [], [-1] * len(rules), 0
    for root in range(len(rules)):
        if root in index:
            continue
        work = [(root, 0)]
        while work:
            v, k = work.pop()
            if k == 0:
                index[v] = low[v] = n
                n += 1
                stack.append(v)
                on.add(v)
            if k < len(edges[v]):
                work.append((v, k + 1))
                w = edges[v][k][0]
                if w not in index:
                    work.append((w, 0))
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            for w, _ in edges[v]:
                if w in on and comp[w] == -1:
                    low[v] = min(low[v], low[w])
            if low[v] == index[v]:
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp[w] = v
                    if w == v:
                        break
    for r in range(len(rules)):
        for w, grows in edges[r]:
            if grows and comp[w] == comp[r]:
                raise GrammarError(f"grammar: left recursion through rule {label[r]} is not supported (a rule that starts with "
                                   "itself directly is rewritten; write the rest with repetition)")


class CFG(Automaton):
    """A grammar as a byte automaton: a state is a frozenset of stacks, a stack a tuple of positions (the bottom first, its top
    the next byte item to match; () the root complete). Positions index the items of all alternatives laid out in one list."""

    def __init__(self, text):
        if not isinstance(text, str) or not text.strip():
            raise GrammarError("grammar: a non-empty string is required")
        lines = [ln.split("#")[0] for ln in text.splitlines()]
        if not any("::=" in ln for ln in lines):
            raise GrammarError("grammar: Lark grammars are not supported (write the rules as name ::= ..., GBNF / EBNF)")
        src = Parser(text).parse()
        if "root" not in src:
            raise GrammarError("grammar: no root rule")
        low = Lower(src)
        rules, label = low.rules, low.label
        _left_rewrite(rules, label)
        prod = _productive(rules)
        if not prod[low.names["root"]]:
            raise GrammarError("grammar: root matches no finite text")
        rules = [[alt for alt in alts if all(e[0] == "b" or prod[e[1]] for e in alt)] for alts in rules]
        _check_left(rules, label)
        self.kind, self.lo, self.hi, self.ref, self.starts = [], [], [], [], []
        for alts in rules:  # 0 end of an alternative, 1 a byte, 2 a rule
            st = []
            for alt in alts:
                st.append(len(self.kind))
                for e in alt:
                    self.kind.append(1 if e[0] == "b" else 2)
                    self.lo.append(e[1] if e[0] == "b" else 0)
                    self.hi.append(e[2] if e[0] == "b" else -1)
                    self.ref.append(e[1] if e[0] == "r" else -1)
                self.kind.append(0)
                self.lo.append(0)
                self.hi.append(-1)
                self.ref.append(-1)
            self.starts.append(st)
        self.dropped = 0  # stacks dropped at MAX_DEPTH / MAX_STACKS
        super().__init__(self.closure([(s,) for s in self.starts[low.names["root"]]]))

    def closure(self, stacks):
        out, seen, work = set(), set(), list(stacks)
        kind, ref, starts = self.kind, self.ref, self.starts
        while work:
            st = work.pop()
            if st in seen:
                continue
            seen.add(st)
            if not st:
                out.add(st)
                continue
            p = st[-1]
            k = kind[p]
            if k == 1:
                out.add(st)
            elif k == 0:
                work.append(st[:-1])
            else:
                base = st[:-1] if kind[p + 1] == 0 else st[:-1] + (p + 1,)
                if len(base) >= MAX_DEPTH:
                    self.dropped += 1
                    continue
                for s0 in starts[ref[p]]:
                    work.append(base + (s0,))
        if len(out) > MAX_STACKS:
            self.dropped += len(out) - MAX_STACKS
            out = sorted(out)[:MAX_STACKS]
        return frozenset(out)

    def step(self, state, b):
        lo, hi = self.lo, self.hi
        nxt = [st[:-1] + (st[-1] + 1,) for st in state if st and lo[st[-1]] <= b <= hi[st[-1]]]
        return self.closure(nxt) if nxt else DEAD

    def final(self, state):
        return () in state


_cache, _lock = OrderedDict(), threading.Lock()


def compile_grammar(text, keep=16):
    """The CFG of a grammar text (GrammarError: 400), kept across requests (the last `keep` texts: their steps and masks too)."""
    with _lock:
        g = _cache.get(text)
        if g is not None:
            _cache.move_to_end(text)
            return g
    g = CFG(text)
    with _lock:
        _cache[text] = g
        if len(_cache) > keep:
            _cache.popitem(last=False)
    return g


# ---- the request fields
KINDS = {"guided_choice": "choice", "guided_regex": "regex", "guided_grammar": "grammar", "guided_json": "json",
         "regex": "regex", "ebnf": "grammar"}  # (the last two: SGLang's names)


def of_request(req):
    """The automaton a request's structured-output fields ask for (None: none): vLLM's structured_outputs {choice, regex, grammar,
    json, json_object} and its older top-level guided_choice / guided_regex / guided_grammar / guided_json, SGLang's top-level
    regex and ebnf, llama.cpp's top-level grammar and json_schema. One kind at most (as vLLM); ValueError (400) for a refused one. json goes through
    json_constraint (response_format's keywords), choice through its choice_grammar, as before."""
    so = req.get("structured_outputs")
    if so is None:
        so = {}
    if not isinstance(so, dict):
        raise ValueError("structured_outputs must be an object")
    for k in so:
        if k not in ("choice", "regex", "grammar", "json", "json_object"):
            raise ValueError(f"structured_outputs.{k} is not supported (choice, regex, grammar, json and json_object are)")
    given = [(f"structured_outputs.{k}", k, v) for k, v in so.items() if v is not None and v is not False]
    given += [(k, KINDS[k], req[k]) for k in KINDS if req.get(k) is not None]
    given += [(k, k if k == "grammar" else "json", req[k]) for k in ("grammar", "json_schema") if req.get(k) is not None]
    if len(given) > 1:
        raise ValueError("You can only use one kind of structured outputs constraint but multiple are specified: "
                         + ", ".join(g[0] for g in given))
    if not given:
        return None
    name, kind, v = given[0]
    if kind == "choice":
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
            raise ValueError("a choice must be a non-empty list of non-empty strings")
        return json_constraint.choice_grammar(v)
    if kind == "regex":
        return compile_regex(v)
    if kind == "grammar":
        return compile_grammar(v)
    if kind == "json_object":
        if v is not True:
            raise ValueError(f"{name} must be true or false")
        return json_constraint.Grammar(json_constraint.ANY_OBJECT)
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            raise ValueError(f"{name}: a schema (an object, or its JSON text) is required") from None
    if not isinstance(v, dict):
        raise ValueError(f"{name}: a schema (an object, or its JSON text) is required")
    if name == "json_schema" and not v:  # llama.cpp: an empty schema is any object
        v = {"type": "object"}
    return json_constraint.Grammar(json_constraint.compile_schema(v, name))
