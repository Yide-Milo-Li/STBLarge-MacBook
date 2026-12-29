"""response_format for serve.py: the JSON a schema allows, as a byte automaton the decoding keeps the output in.

compile_schema(schema) turns a JSON schema into a tree of nodes; Grammar walks the bytes of an output through it as a set of
stacks (a nondeterministic pushdown automaton: one stack per way the bytes so far can be read), so a token is allowed when its
bytes leave at least one stack, and the end token when a stack is empty (the value complete). Python only, no new dependency.

The schema keywords taken (anything else is refused with SchemaError, a 400, never let through unenforced):
  type         "object", "array", "string", "integer", "number", "boolean", "null", or a list of them (a union)
  properties   an object's keys, written in the order the schema lists them (as vLLM's grammar backend writes them); a
               property not in "required" may be left out; no other keys
  required     the properties that must be there
  items        an array's items (without it: any JSON value)
  minItems, maxItems
  enum         string, number, boolean or null values, written as json.dumps writes them
  minimum, maximum   on integers only, together, at most MAX_RANGE values apart (written as the decimal integers in range)
  title, description   annotations, ignored (so are default, examples, $schema, $comment)
  anyOf, oneOf (alone in their schema: any of the alternatives), const, additionalProperties false / true (true only on an
  object without properties)
An object without properties ({"type": "object"}) is any JSON object: any keys, any values ({} with additionalProperties
false). An object with properties takes no other keys, also when the schema does not say. Both as vLLM's default backend,
xgrammar: strict mode closes objects that do not say, but {"type": "object"} alone maps to its any-object rule
(cpp/json_schema_converter.cc, basic_object). {"type": "json_object"} response formats use ANY_OBJECT too. Whitespace: at most WS_MAX bytes between two tokens of the JSON (and before it), none after it.

usage (a check of schemas, no model): json_constraint.py SCHEMA.json ...   (exit 1 when one is refused)
"""

import json
import sys

WS_MAX = 64
MAX_RANGE = 1000
WS = b" \t\n\r"
KEYS = {"type", "properties", "required", "items", "minItems", "maxItems", "enum", "minimum", "maximum", "title", "description"}
TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")
EXTRA = {"anyOf", "oneOf", "const"}  # beyond the research schemas' set: tool parameter schemas (tool_choice required / named)
NOTES = {"default", "examples", "$schema", "$comment"}  # annotations: no constraint, dropped


class SchemaError(ValueError):
    pass


class Node:
    """kind: any, obj (props [(key bytes, node, required)], or anyobj: any keys), arr (item, lo, hi), str, int, num, lits
    (literal byte strings), union (alts)."""

    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)


def _lits(values, where):
    out = []
    for v in values:
        if isinstance(v, (dict, list)):
            raise SchemaError(f"{where}: enum value {json.dumps(v)} (an object or array) is not supported")
        out.append(json.dumps(v, ensure_ascii=False).encode())
    return Node("lits", lits=out)


def compile_schema(s, where="schema"):
    if not isinstance(s, dict):
        raise SchemaError(f"{where}: a schema must be an object")
    s = {k: v for k, v in s.items() if k not in NOTES}
    ap = s.pop("additionalProperties", None)
    if ap not in (None, False, True, {}):
        raise SchemaError(f"{where}: additionalProperties with a schema is not supported (true or false is)")
    bad = sorted(set(s) - KEYS - EXTRA)
    if bad:
        raise SchemaError(f"{where}: keyword {', '.join(bad)} is not supported (supported: {', '.join(sorted(KEYS | EXTRA))})")
    for key in ("anyOf", "oneOf"):  # oneOf as anyOf: a value that fits two alternatives is written once either way
        if key in s:
            alts = s[key]
            if not isinstance(alts, list) or not alts or set(s) - {key, "title", "description"}:
                raise SchemaError(f"{where}: {key} must be a non-empty list, alone in its schema")
            return Node("union", alts=[compile_schema(a, f"{where}.{key}[{i}]") for i, a in enumerate(alts)])
    if "const" in s:
        return _lits([s["const"]], where)
    if "enum" in s:
        if not isinstance(s["enum"], list) or not s["enum"]:
            raise SchemaError(f"{where}: enum must be a non-empty list")
        return _lits(s["enum"], where)
    t = s.get("type")
    if isinstance(t, list):
        if not t or not all(isinstance(x, str) for x in t):
            raise SchemaError(f"{where}: type list must name types")
        return Node("union", alts=[compile_schema({**s, "type": x}, where) for x in t])
    if t is None:
        if "properties" in s:
            t = "object"
        elif "items" in s:
            t = "array"
        else:
            return Node("any")
    if t not in TYPES:
        raise SchemaError(f"{where}: type {t!r} is not supported")
    misplaced = {"object": {"items", "minItems", "maxItems", "minimum", "maximum"}, "array": {"properties", "required", "minimum", "maximum"},
                 "integer": {"properties", "required", "items", "minItems", "maxItems"}}.get(t, {"properties", "required", "items", "minItems",
                                                                                              "maxItems", "minimum", "maximum"})
    bad = sorted(misplaced & set(s))
    if bad:
        raise SchemaError(f"{where}: {', '.join(bad)} with type {t} is not supported")
    if t == "object":
        props = s.get("properties")
        if props is None:
            if s.get("required"):
                raise SchemaError(f"{where}: required without properties is not supported")
            return Node("obj", props=[]) if ap is False else Node("anyobj")
        if ap in (True, {}):
            raise SchemaError(f"{where}: properties with additionalProperties true is not supported")
        if not isinstance(props, dict):
            raise SchemaError(f"{where}: properties must be an object")
        req = s.get("required") or []
        if not isinstance(req, list) or any(r not in props for r in req):
            raise SchemaError(f"{where}: required must list properties of the object")
        return Node("obj", props=[(json.dumps(k, ensure_ascii=False).encode(), compile_schema(v, f"{where}.{k}"), k in req)
                                  for k, v in props.items()])
    if t == "array":
        lo, hi = s.get("minItems", 0), s.get("maxItems")
        for name, v in (("minItems", lo), ("maxItems", hi)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
                raise SchemaError(f"{where}: {name} must be an integer >= 0")
        if hi is not None and hi < lo:
            raise SchemaError(f"{where}: maxItems < minItems")
        return Node("arr", item=compile_schema(s["items"], f"{where}[]") if "items" in s else Node("any"), lo=lo, hi=hi)
    if t == "integer":
        lo, hi = s.get("minimum"), s.get("maximum")
        if lo is None and hi is None:
            return Node("int")
        if lo is None or hi is None or not all(isinstance(v, int) and not isinstance(v, bool) for v in (lo, hi)) or hi < lo or hi - lo > MAX_RANGE:
            raise SchemaError(f"{where}: minimum / maximum on an integer: both, integers, at most {MAX_RANGE} apart")
        return _lits(range(lo, hi + 1), where)
    return {"string": Node("str"), "number": Node("num"), "boolean": _lits([True, False], where), "null": _lits([None], where)}[t]


ANY_OBJECT = Node("anyobj")

# Frames (tuples, the last of a stack on top): ("V", node, ws) a value of node next; ("L", bytes, i) the rest of a literal;
# ("S", esc, utf8) inside a string; ("N", int_only, phase) a number; ("O", node, i, phase, ws) an object with properties, i the
# next property that may come; ("M", phase, ws) an object of any keys; ("A", node, n, phase, ws) an array of n items so far.
NUM_DONE = {"zero", "int", "frac", "exp"}
DIGITS = b"0123456789"


def _start(node):
    """The frames a value of node starts with (one per alternative)."""
    k = node.kind
    if k == "union":
        return [f for a in node.alts for f in _start(a)]
    if k == "lits":
        return [("L", x, 0) for x in dict.fromkeys(node.lits)]
    if k == "str":
        return [("L", b'"', 0, "S")]
    if k in ("int", "num"):
        return [("N", k == "int", "start")]
    if k == "obj":
        return [("L", b"{", 0, ("O", node, 0, "k0", 0))]
    if k == "anyobj":
        return [("L", b"{", 0, ("M", "k0", 0))]
    if k == "arr":
        return [("L", b"[", 0, ("A", node, 0, "v0", 0))]
    return [f for n in (ANY_OBJECT, ANY_ARRAY, Node("str"), Node("num"), Node("lits", lits=[b"true", b"false", b"null"])) for f in _start(n)]


ANY = Node("any")
ANY_ARRAY = Node("arr", item=ANY, lo=0, hi=None)


def _bytes_of_unicode():
    """GPT-2's byte-level alphabet (the tokenizers ByteLevel model's): character -> byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(tok, t):
    """The bytes token t stands for in the output (None: an added / special token, never part of the JSON): tok.token_bytes
    when the tokenizer has it, else from a tokenizers byte-level vocabulary (run.py's Tok), else its decoded text."""
    if hasattr(tok, "token_bytes"):
        return tok.token_bytes(t)
    T = tok.t
    if not hasattr(tok, "_jc_bytes"):
        added = set(T.get_added_tokens_decoder()) if hasattr(T, "get_added_tokens_decoder") else set()
        dec = json.loads(T.to_str()).get("decoder") or {}
        tok._jc_bytes = (added, _bytes_of_unicode() if dec.get("type") == "ByteLevel" else None)
    added, bl = tok._jc_bytes
    s = T.id_to_token(t)
    if s is None or t in added:
        return None
    if bl is None:
        return tok.decode([t]).encode()
    try:
        return bytes(bl[c] for c in s)
    except KeyError:
        return None


def _num(int_only, phase, b):
    c = chr(b)
    if phase in ("start", "minus"):
        return "zero" if c == "0" else "int" if c in "123456789" else "minus" if c == "-" and phase == "start" else None
    if c in "0123456789":
        return {"zero": None, "int": "int", "frac0": "frac", "frac": "frac", "exp0": "exp", "exps": "exp", "exp": "exp"}[phase]
    if int_only:
        return None
    if c == "." and phase in ("zero", "int"):
        return "frac0"
    if c in "eE" and phase in ("zero", "int", "frac"):
        return "exp0"
    if c in "+-" and phase == "exp0":
        return "exps"
    return None


def _value(rest, node, b):
    """b starting a value of node on top of rest (whitespace is the caller's)."""
    out = []
    for f in _start(node):
        out += _step(rest + (f,), b)
    return out


def _step(stack, b):
    """The stacks after byte b (none: b is not allowed)."""
    if not stack:
        return []
    f, rest = stack[-1], stack[:-1]
    k = f[0]
    if k == "V":
        if b in WS:
            return [rest + (("V", f[1], f[2] + 1),)] if f[2] < WS_MAX else []
        return _value(rest, f[1], b)
    if k == "L":
        lit, i = f[1], f[2]
        if lit[i] != b:
            return []
        if i + 1 < len(lit):
            return [rest + (f[:2] + (i + 1,) + f[3:],)]
        nxt = f[3] if len(f) > 3 else None  # what follows the literal ("S": a string body; a frame: the container)
        if nxt is None:
            return [rest]
        return [rest + (("S", 0, 0),)] if nxt == "S" else [rest + (nxt,)]
    if k == "S":
        esc, u8 = f[1], f[2]
        if u8:
            return [rest + (("S", 0, u8 - 1),)] if 0x80 <= b <= 0xBF else []
        if esc == 1:
            if b in b'"\\/bfnrt':
                return [rest + (("S", 0, 0),)]
            return [rest + (("S", 5, 0),)] if b == ord("u") else []
        if esc > 1:  # \u: esc - 1 hex digits left
            return [rest + (("S", esc - 1 if esc > 2 else 0, 0),)] if chr(b) in "0123456789abcdefABCDEF" else []
        if b == ord('"'):
            return [rest]
        if b == ord("\\"):
            return [rest + (("S", 1, 0),)]
        if b < 0x20:
            return []
        if b < 0x80:
            return [rest + (f,)]
        n = 1 if 0xC2 <= b <= 0xDF else 2 if 0xE0 <= b <= 0xEF else 3 if 0xF0 <= b <= 0xF4 else 0
        return [rest + (("S", 0, n),)] if n else []
    if k == "N":
        p = _num(f[1], f[2], b)
        out = [rest + (("N", f[1], p),)] if p else []
        return out + (_step(rest, b) if f[2] in NUM_DONE else [])  # the number ends: b is the container's
    if k == "O":
        node, i, ph, ws = f[1], f[2], f[3], f[4]
        props = node.props
        if b in WS:
            return [rest + (f[:4] + (ws + 1,),)] if ws < WS_MAX else []
        if ph in ("k0", "k") and b == ord('"'):  # a key: any property from i on that skips no required one
            out = []
            for j in range(i, len(props)):
                out.append(rest + (("L", props[j][0], 1, ("O", node, j, "colon", 0)),))
                if props[j][2]:
                    break
            return out
        if ph == "k0" and b == ord("}"):
            return [rest] if not any(p[2] for p in props[i:]) else []
        if ph == "colon" and b == ord(":"):
            return [rest + (("O", node, i + 1, "after", 0), ("V", props[i][1], 0))]
        if ph == "after":
            if b == ord(",") and i < len(props):
                return [rest + (("O", node, i, "k", 0),)]
            if b == ord("}") and not any(p[2] for p in props[i:]):
                return [rest]
        return []
    if k == "M":
        ph, ws = f[1], f[2]
        if b in WS:
            return [rest + (("M", ph, ws + 1),)] if ws < WS_MAX else []
        if ph in ("k0", "k") and b == ord('"'):
            return [rest + (("M", "colon", 0), ("S", 0, 0))]
        if ph == "k0" and b == ord("}"):
            return [rest]
        if ph == "colon" and b == ord(":"):
            return [rest + (("M", "after", 0), ("V", ANY, 0))]
        if ph == "after":
            if b == ord(","):
                return [rest + (("M", "k", 0),)]
            if b == ord("}"):
                return [rest]
        return []
    if k == "A":
        node, n, ph, ws = f[1], f[2], f[3], f[4]
        if b in WS:
            return [rest + (f[:4] + (ws + 1,),)] if ws < WS_MAX else []
        if ph == "v0" and b == ord("]"):
            return [rest] if node.lo <= 0 else []
        if ph in ("v0", "v"):
            if node.hi is not None and n >= node.hi:
                return []
            return _value(rest + (("A", node, n + 1, "after", 0),), node.item, b)
        if ph == "after":
            if b == ord(","):
                return [rest + (("A", node, n, "v", 0),)] if node.hi is None or n < node.hi else []
            if b == ord("]"):
                return [rest] if n >= node.lo else []
        return []
    return []


def _done(stack):
    if not stack:
        return True
    f = stack[-1]
    return f[0] == "N" and f[2] in NUM_DONE and _done(stack[:-1])


class Grammar:
    """The automaton of one root node; a state is a frozenset of stacks. advance(state, data) -> the state after the bytes
    (empty: not allowed); done(state): the value is complete. Steps are cached by (state, bytes)."""

    json = True  # a JSON value (choice_grammar: not one)

    def __init__(self, root):
        self.start = frozenset([(("V", root, 0),)])
        self.cache = {}

    def advance(self, state, data):
        key = (state, data)
        r = self.cache.get(key)
        if r is None:
            r = state
            for b in data:
                r = frozenset(s for st in r for s in _step(st, b))
                if not r:
                    break
            if len(self.cache) > 200000:
                self.cache.clear()
            self.cache[key] = r
        return r

    @staticmethod
    def done(state):
        return any(_done(s) for s in state)


def choice_grammar(strings):
    """The Grammar of a reply that is exactly one of these strings (no whitespace around)."""
    g = Grammar(Node("lits", lits=[s.encode() for s in strings]))
    g.json, g.start = False, frozenset((f,) for f in _start(Node("lits", lits=[s.encode() for s in strings])))
    return g


def response_format(rf):
    """The Grammar of a request's response_format (None: plain text). SchemaError (a ValueError: 400) for what is refused."""
    if rf is None:
        return None
    if not isinstance(rf, dict) or rf.get("type") not in ("text", "json_object", "json_schema"):
        raise SchemaError("response_format.type must be text, json_object or json_schema")
    if rf["type"] == "text":
        return None
    if rf["type"] == "json_object":
        return Grammar(ANY_OBJECT)
    js = rf.get("json_schema")
    if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
        raise SchemaError("response_format.json_schema.schema (an object) is required")
    return Grammar(compile_schema(js["schema"]))


def main():
    bad = 0
    for path in sys.argv[1:]:
        try:
            with open(path) as f:
                compile_schema(json.load(f))
            print(f"ok {path}")
        except (OSError, ValueError) as e:
            bad += 1
            print(f"refused {path}: {e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
