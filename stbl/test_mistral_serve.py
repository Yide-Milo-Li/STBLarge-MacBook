# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""serve.py with NemoChonk-Nano-95B-A7B-Preview's chat format (models/mistral_large5) on test_serve's stand-in library and
tokenizer, a stand-in Mistral native checkpoint (params.json, a tekken.json whose ids are the stand-in tokenizer's, no
config.json): the checks test_serve.py runs over each of the other models' formats, for this one. A reply cut inside its
thinking is all reasoning, a closed one splits, chat mode is all content; each thinking route (chat's reasoning_effort and
enable_thinking, Anthropic's thinking and output_config.effort) gives the reasoning apart from the answer, streamed or not, cut
or closed; a named conversation of five turns holds at each answer's start the tokens of a new request of the same messages;
serve_checks (the history, prefix and message checkpoints); --parallel refuses the model before its load.
usage: test_mistral_serve.py"""
import base64
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as ts  # noqa: E402

T = "mistral_large5"
MI_SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
               "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
EOS_IDS, END = (1,), 1  # </s>: special_tokens' eos_ids, and the id the scripted answers end with
RESULTS = {"fail": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    RESULTS["fail"] += not ok


def mistral_standin(d, specials=MI_SPECIALS):
    """A stand-in NemoChonk-Nano-95B-A7B-Preview checkpoint in d: its params.json (testdata/) and no config.json, and a
    tekken.json whose ids are the stand-in tokenizer's: specials (FakeTok's SPECIAL, as special_tokens sets it) at their index, a
    vocabulary of the 256 bytes alone at BASE + the byte (an ASCII character's id is FakeTok's)."""
    os.makedirs(d, exist_ok=True)
    data = os.path.join(HERE, "testdata", "NemoChonk-Nano-95B-A7B-Preview")
    shutil.copy(os.path.join(data, "params.json"), d)
    fix = json.load(open(os.path.join(data, "chat_ids.json"), encoding="utf-8"))
    spec = {"config": {**fix["config"], "default_vocab_size": ts.BASE + 256, "default_num_special_tokens": ts.BASE},
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": chr(i)} for i in range(256)],
            "special_tokens": [{"rank": i, "token_str": t, "is_control": True} for i, t in enumerate(specials)],
            "model_settings_builder": fix["model_settings_builder"]}
    json.dump(spec, open(os.path.join(d, "tekken.json"), "w"))
    return d


def serve_checks(specials=MI_SPECIALS):
    """test_serve.serve_checks on a stand-in native checkpoint: it writes a config.json stand-in for the model type, which the
    engines it makes (test_serve.make_engine) find replaced by params.json and tekken.json."""
    real = ts.make_engine

    def native(ckpt, *a, **kw):
        if os.path.isfile(os.path.join(ckpt, "config.json")) and not os.path.isfile(os.path.join(ckpt, "params.json")):
            os.remove(os.path.join(ckpt, "config.json"))
            mistral_standin(ckpt, specials)
        return real(ckpt, *a, **kw)
    ts.make_engine = native
    try:
        return ts.serve_checks(T, specials, EOS_IDS, END)
    finally:
        ts.make_engine = real


def check_think_cut(d):
    """test_serve.check_think_cut's per-format part: a reply cut inside the thinking is all reasoning (the [THINK] the model
    opens it with is not part of it); a closed one splits; chat mode is all content."""
    thought, tok = "hmm, let me work this out step by step", ts.FakeTok()
    e = ts.make_engine(d)
    end = e.E.thinking_end
    cut = e.parse(tok.encode(thought), "thinking")
    whole = e.parse(tok.encode(thought + end + "The answer."), "thinking")
    chat_m = e.parse(tok.encode("The answer."), "chat")
    say(f"think_cut.parse_{T}", cut["reasoning_content"] == thought and cut["content"] == "" and whole["reasoning_content"] == thought
        and whole["content"] == "The answer." and chat_m["content"] == "The answer." and not chat_m["reasoning_content"],
        f"cut {cut['reasoning_content'][:20]!r} / {cut['content']!r}; closed {whole['content']!r}; chat {chat_m['content']!r}")
    opened = e.parse(tok.encode(e.E.chat.thinking_start_token + thought), "thinking")
    say(f"think_cut.opened_{T}", opened["reasoning_content"] == thought and opened["content"] == "",
        f"a cut reply that opens its thinking itself: {opened['reasoning_content'][:30]!r}")


def check_thinks(d):
    """test_serve.check_thinks's routes on this format: each gives the reasoning apart from the answer."""
    import serve
    m = [{"role": "user", "content": "count with me"}]
    rows, bad, fake_eos = 0, [], ts.FakeTok().decode([ts.EOS])
    e = ts.make_engine(d)
    end = e.E.thinking_end
    levels = tuple(serve.model_registry.MODELS[T].get("efforts", ()))
    say("thinks.levels", levels == ("low", "high", "max"), f"{levels}")
    routes = [("messages", f"effort {x}", {"thinking": {"type": "adaptive"}, "output_config": {"effort": x}}) for x in serve.ANTHROPIC_EFFORTS]
    routes += [("messages", "adaptive", {"thinking": {"type": "adaptive"}})]
    try:  # a budget needs the end of thinking as one token
        e.think_end_id()
        routes += [("messages", "enabled", {"thinking": {"type": "enabled", "budget_tokens": 500}})]
    except ValueError:
        pass
    routes += [("messages", f"reasoning_effort {x}", {"thinking": {"type": "adaptive"}, "reasoning_effort": x}) for x in levels]
    routes += [("chat", f"reasoning_effort {x}", {"reasoning_effort": x}) for x in levels]
    routes += [("chat", "enable_thinking", {"chat_template_kwargs": {"enable_thinking": True}})]
    h = ts.Http(e)
    try:
        for ep, name, extra in routes:
            for stream in (False, True):
                for cut in (False, True):
                    ts.script(e, "Plan it." if cut else "Plan it." + end + "Done.")
                    if ep == "chat":
                        c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 60, "stream": stream, **extra}, raw=stream)
                    else:
                        c, r = h.post("/v1/messages", {"model": "m", "messages": m, "max_tokens": 60, "stream": stream, **extra}, raw=stream)
                    think, text = "", ""
                    if c == 200 and stream:
                        for name_, ev in ts.sse_events(r):
                            if ep == "chat" and isinstance(ev, dict) and ev.get("choices"):
                                dl = ev["choices"][0].get("delta") or {}
                                think, text = think + (dl.get("reasoning_content") or ""), text + (dl.get("content") or "")
                            elif ep == "messages" and name_ == "content_block_delta":
                                think += ev["delta"].get("thinking", "")
                                text += ev["delta"].get("text", "")
                    elif c == 200 and ep == "chat":
                        msg = r["choices"][0]["message"]
                        think, text = msg.get("reasoning_content") or "", msg.get("content") or ""
                    elif c == 200:
                        think = "".join(b.get("thinking", "") for b in r["content"] if b["type"] == "thinking")
                        text = "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")
                    # the stand-in's end token is Qwen's: on this format it shows as text
                    think, text = think.replace(fake_eos, ""), text.replace(fake_eos, "")
                    ok = c == 200 and think.strip() == "Plan it." and text.strip() == ("" if cut else "Done.")
                    rows += 1
                    if not ok:
                        bad.append(f"{ep} {name} {'stream' if stream else 'not'} {'cut' if cut else 'closed'}: {c} think {think!r} text {text!r}")
        ts.script(e, None)
    finally:
        h.close()
    say("thinks.every_route", not bad, f"{rows} requests; " + ("; ".join(bad[:4]) if bad else "the reasoning apart from the answer in each"))
    h = ts.Http(e)
    try:  # a level the checkpoint's tekken.json does not list
        c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 5, "reasoning_effort": "medium"})
    finally:
        h.close()
    say("thinks.unknown_level_400", c == 400, f"{c} {str((r or {}).get('error', r))[:90]}")


def check_resume(d):
    """test_serve.check_resume_models on this format: a named conversation of five turns (a whole answer, one cut by a stop
    string, one by max_tokens, one in its reasoning, then a whole one) holds at each answer's start the tokens of a new request."""
    with ts.special_tokens(MI_SPECIALS, EOS_IDS):
        e = ts.held_engine(d, ctx=16384)
        tok = ts.FakeTok()
        reasoning = "plan the count" + e.E.thinking_end + "Done."
        turns = [("hello there", {}, tok.encode("Fine, thanks.") + [END]),
                 ("count", {"stop": ["two"]}, tok.encode("one two three") + [END]), ("count to ten", {"max_tokens": 4}, None),
                 ("how many rows?", {"thinking_mode": "thinking", "max_tokens": 5}, tok.encode(reasoning)),
                 ("and the keeper?", {"thinking_mode": "thinking"}, None)]
        msgs, res = [], []
        for j, (text, extra, scr) in enumerate(turns):
            msgs = msgs + [{"role": "user", "content": text}]
            req = {"messages": msgs, "max_tokens": 30, **extra}
            e.model.script = scr
            out, st, held, back = ts.held_turn(e, req, "conv")
            e.model.script = None
            if j:
                f = ts.held_engine(d, ctx=16384)
                f.model.script = scr
                fo, _, fheld, _ = ts.held_turn(f, req, "new")
                res.append((j, st["how"], held == fheld and out == fo))
            msgs = msgs + [back]
    say("resume_models.named_five_turns", all(ok for _, _, ok in res),
        f"{T}: " + ", ".join(f"{j} {how} {'=' if ok else '!='}" for j, how, ok in res))


def check_conc():
    """--parallel N: this model has no sequence slots, refused before the library opens (test_serve_conc's stand-ins)."""
    import test_serve_conc as tc
    d = mistral_standin(os.path.join(tempfile.mkdtemp(prefix="stbl-test-conc-mi-"), T))
    lib = tc.FakeConcLib(ts.Model())
    opened = []
    lib.stbl_open = lambda *x: opened.append(1)
    try:
        tc.make_conc(d, 2, lib=lib)
        r = "no exit"
    except SystemExit as e:
        r = str(e)
    say("conc.refused_mistral_before_load", f"{T} has no sequence slots" in r and "--parallel 1 serves" in r and not opened, r[:200])


def main():
    d = mistral_standin(os.path.join(tempfile.mkdtemp(prefix="stbl-test-mistral-serve-"), T))
    import model_registry
    say("standin.native", not os.path.isfile(os.path.join(d, "config.json")) and model_registry.model_type(d) == T, d)
    with contextlib.redirect_stderr(io.StringIO()):  # serve's log lines
        check_think_cut(d)
        check_thinks(d)
        check_resume(d)
        for what, ok, detail in serve_checks():
            say(f"serve_checks.{what}", ok, detail)
        check_conc()
    print(f"test_mistral_serve: {RESULTS['fail']} failed")
    sys.exit(1 if RESULTS["fail"] else 0)


if __name__ == "__main__":
    main()
