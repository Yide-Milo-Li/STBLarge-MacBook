# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""Mistral native checkpoints (NemoChonk-Nano-95B-A7B-Preview, models/mistral_large5): params.json, tekken.json and
consolidated-*.safetensors with consolidated.safetensors.index.json, and no config.json nor tokenizer.json. The Python side of
ckpt_native.h: the shared modules call these functions from a line or two each (model_registry, run, cli, doctor, serve,
scripts/bench_suite.py), so that they change by those lines alone.

A model takes such a checkpoint when its params.json has every key of the model's model.json "params_keys" at its top level
(the same keys as ckpt_native.h's kNativeTypes, which picks the engine's recipe the same way)."""

import json
import os

INDEX, ONE = "consolidated.safetensors.index.json", "consolidated.safetensors"  # the weights: an index and its shards, or one file

def is_native(ckpt):
    """Whether ckpt is a Mistral native checkpoint: params.json and no config.json (a config.json beside it is read first)."""
    return not os.path.isfile(os.path.join(ckpt, "config.json")) and os.path.isfile(os.path.join(ckpt, "params.json"))


def model_type(ckpt):
    """model_registry.model_type of a native checkpoint: the model whose model.json "params_keys" are all top-level keys of its
    params.json."""
    import model_registry
    with open(os.path.join(ckpt, "params.json")) as f:
        params = json.load(f)
    for t, v in model_registry.MODELS.items():
        keys = v.get("params_keys")
        if keys and all(k in params for k in keys):
            return t
    known = ", ".join(f"{k} (params.json keys: {' '.join(v['params_keys'])})" for k, v in model_registry.MODELS.items()
                      if v.get("params_keys"))
    raise SystemExit(f"{ckpt}/params.json: no chat format here takes this Mistral checkpoint; supported: {known or 'none'}")


def missing_files(d):
    """cli.missing_files of a native checkpoint: params.json, tekken.json and every shard its index names (or the one file),
    then the model.json "files" not already named."""
    import model_registry
    need, idx = ["params.json", "tekken.json"], os.path.join(d, INDEX)
    if os.path.isfile(idx):
        try:
            with open(idx) as f:
                need += sorted(set(json.load(f)["weight_map"].values()))
        except (OSError, ValueError, KeyError, AttributeError):
            return [f"{INDEX} (unreadable)"]
    else:
        need.append(ONE)
    return [f for f in need if not os.path.isfile(os.path.join(d, f))] + [f for f in model_registry.missing_files(d) if f not in need]


def shards(path):
    """doctor._shards of a native checkpoint: the shards its index names, or the one file."""
    idx = os.path.join(path, INDEX)
    if os.path.isfile(idx):
        with open(idx) as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    return [ONE]


def hub_dir(hf_hub_download, errors, model, rev):
    """cli.resolve's look at another repo before its weights are fetched: the directory of its config.json, else of its
    params.json (a native checkpoint). Neither there: the config.json error, which cli.resolve reports; a file not in the
    local cache when offline (LocalEntryNotFoundError, an EntryNotFoundError) is raised as it is."""
    local = getattr(errors, "LocalEntryNotFoundError", ())
    try:
        return os.path.dirname(hf_hub_download(model, "config.json", revision=rev))
    except errors.EntryNotFoundError as e:
        if isinstance(e, local):
            raise
        try:
            return os.path.dirname(hf_hub_download(model, "params.json", revision=rev))
        except errors.EntryNotFoundError as e2:
            raise e2 if isinstance(e2, local) else e from None


def tekken_tok(tok, ckpt):
    """run.Tok of a checkpoint with tekken.json and neither tokenizer.json nor tokenizer-compat/tokenizer.json: stbl/tekken.py's
    tokenizer, its calls in place of the tokenizers ones (and token_bytes, for json_constraint); </s> ends a generation.
    False (tok untouched) for any other checkpoint."""
    path = os.path.join(ckpt, "tekken.json")
    if os.path.isfile(os.path.join(ckpt, "tokenizer.json")) or os.path.isfile(os.path.join(ckpt, "tokenizer-compat", "tokenizer.json")) \
            or not os.path.isfile(path):
        return False
    import tekken
    tk = tok.t = tekken.load(path)
    tok.encode, tok.decode, tok.convert_tokens_to_ids, tok.token_bytes = tk.encode, tk.decode, tk.convert_tokens_to_ids, tk.token_bytes
    tok.eos_token_id = tk.eos_id
    tok.eos_ids = frozenset([tk.eos_id])
    return True
