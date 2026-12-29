"""The parameters of a tool with "strict": true, as deepseek-recipe, the conversion library DeepSeek publishes, writes them in the
prompt (deepseek-recipe/src/protocol/json_schema.rs; the same rules, written anew): every object has "additionalProperties": false
and lists all its properties as "required", the keys of a schema come in one order, and the keywords it does not know are left out
("$defs", "title", a text's "minLength" and "default", ...). What it refuses is a ValueError here (a 400) that names the tool and
the place."""

_INT = ("an integer", lambda v: type(v) is int and -2**63 <= v < 2**63)
_NUMBER = ("a number", lambda v: type(v) in (int, float))
_TEXT = ("a text", lambda v: isinstance(v, str))
_BOUNDS = ("const", "default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf")
_FORMATS = ("email", "hostname", "ipv4", "ipv6", "uuid")
_KEYS = {  # type -> its keywords besides "description", in the order they are written, each with what it takes
    "string": {"pattern": _TEXT, "format": ("one of " + ", ".join(_FORMATS), lambda v: isinstance(v, str) and v in _FORMATS),
               "enum": ("a list of texts", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v))},
    "number": dict.fromkeys(_BOUNDS, _NUMBER), "integer": dict.fromkeys(_BOUNDS, _INT), "boolean": {}, "null": {}}


def parameters(name, schema):
    """The parameters (None: not given) of the strict tool `name`, rewritten."""
    if schema is None:
        schema = {"type": "object", "properties": {}}

    def refuse(at, why):
        raise ValueError(f'tools.{name}.{at}: {why} (the tool has "strict": true)')

    def take(o, at, k, kind, ok):
        v = o.get(k)
        if v is not None and not ok(v):
            refuse(f"{at}.{k}", f"it must be {kind}")
        return {} if v is None else {k: v}

    def described(o, at):
        return take(o, at, "description", *_TEXT)

    def typed(o, at, top=False):
        """A schema with one "type"."""
        t = o.get("type") if isinstance(o, dict) else None
        if not isinstance(t, str) or t not in (*_KEYS, "object", "array"):
            refuse(at, 'a schema needs a "type": object, array, string, number, integer, boolean or null')
        if t == "array":
            if "items" not in o:
                refuse(at, 'an array needs "items"')
            return {"type": t, "items": schema_of(o["items"], f"{at}.items"), **described(o, at)}
        if t != "object":
            out = {"type": t, **described(o, at)}
            for k, (kind, ok) in _KEYS[t].items():
                out.update(take(o, at, k, kind, ok))
            return out
        parts = {k: take(o, at, k, "an object of schemas", lambda v: isinstance(v, dict)).get(k) for k in ("properties", "$def")}
        props = {k: schema_of(v, f"{at}.properties.{k}") for k, v in (parts["properties"] or {}).items()}
        if not props and not top:
            refuse(at, "an object with no properties is not allowed")
        need = take(o, at, "required", "a list of texts", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v)).get("required")
        if need is not None and (len(need) != len(props) or set(need) != set(props)):
            refuse(f"{at}.required", "it must list every property of the object once, and nothing else (or be left out)")
        if take(o, at, "additionalProperties", "true or false", lambda v: isinstance(v, bool)).get("additionalProperties"):
            refuse(f"{at}.additionalProperties", "it must not be true")
        defs = {} if parts["$def"] is None else {"$def": {k: schema_of(v, f"{at}.$def.{k}") for k, v in parts["$def"].items()}}
        return {"type": t, "properties": props, "additionalProperties": False, "required": list(props), **described(o, at), **defs}

    def schema_of(o, at, top=False):
        if not isinstance(o, dict) or not any(k in o for k in ("type", "anyOf", "$ref")):
            refuse(at, 'a schema needs "type", "anyOf" or "$ref"')
        if isinstance(o.get("type"), list):
            if not all(isinstance(t, str) and t in _KEYS for t in o["type"]):
                refuse(f"{at}.type", "a list of types takes string, number, integer, boolean and null")
            return {"type": o["type"], **described(o, at)}
        if "type" in o:
            return typed(o, at, top)
        if "anyOf" in o:
            if not isinstance(o["anyOf"], list):
                refuse(f"{at}.anyOf", "it must be a list of schemas")
            return {"anyOf": [typed(x, f"{at}.anyOf[{i}]", top) for i, x in enumerate(o["anyOf"])], **described(o, at)}
        if not isinstance(o["$ref"], str):
            refuse(f"{at}.$ref", "it must be a text")
        return {"$ref": o["$ref"]}

    if not isinstance(schema, dict) or schema.get("type") != "object":
        refuse("parameters", 'the top level must be an object: "type": "object"')
    try:
        return typed(schema, "parameters", top=True)
    except RecursionError:
        refuse("parameters", "it is nested too deeply")
