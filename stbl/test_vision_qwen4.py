"""Image requests on Qwen4-35B-A3B through serve.py on test_vision_serve.py's stand-ins (FakeLibV, its tokenizer and decoder; no GPU,
no weights): the real serve.py, models/qwen4_moe/chat.py with its official encoder (encoding_qwen4.py) over a stand-in segment
tokenizer (a scaffolding segment through the stand-in tokenizer, so <|image_pad|> is one id; a data segment one id a character),
and models/qwen4_moe/vision_serve.py. A stand-in checkpoint: testdata's Qwen3.8-Flash-Next config.json and preprocessor_config.json
(the two models' vision settings and token ids are the same) with model_type qwen4_moe; images_checked put into its model.json
entry for the checks that take images.
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT):
  order        the image sources in the encoder's order: tool results put in the order of the assistant's tool calls
               (normalize_messages); Qwen3.8's order (the messages as sent) differs
  one image    the prompt held = the encoder's ids with the pad expanded to t h w / 4; the features at that run's slots; without
               the expansion the request fails
  system       an image in a system message taken (the encoder renders it) at its run's slot; one in /v1/messages' system the same
               prompt as the chat's, and the same count
  turns        the next turn resumes by tokens; the checkpoint at the encoder's history ids, expanded
  tools        a tool result's images in the encoder's order end to end (the session's images)
  marks        --message-checkpoints: each mark at a history's ids, expanded
  count        /tokenize = the prompt held (over HTTP on 127.0.0.1; --no-http leaves it out, for where no TCP port may be bound)
  refused      a video or an audio part: a 400 naming it; a checkpoint whose model.json entry does not set images_checked: a 400
Exit status 0 only when every check passes and every counter-example is caught.
usage: test_vision_qwen4.py [--no-http]"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as TS  # noqa: E402
import test_vision_serve as TV  # noqa: E402
import serve  # noqa: E402
import model_registry  # noqa: E402

say, caught, run = TV.say, TV.caught, TV.run


class StubSeg:
    """encoding_qwen4.TokenizerProtocol on the stand-in ids"""

    def __init__(self):
        self.memo = {}

    def tokenize_segment(self, text, *, allow_special=False):
        return TV.tok().encode(text) if allow_special else [TS.BASE + ord(c) for c in text]

    def decode(self, ids, **kw):
        return TV.tok().decode([ids] if isinstance(ids, int) else list(ids))


def checkpoint(out):
    src = os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next")
    d = os.path.join(out, "Qwen4-35B-A3B")
    os.makedirs(os.path.join(d, "tokenizer-compat"))
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg.update(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"])
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    shutil.copyfile(os.path.join(src, "preprocessor_config.json"), os.path.join(d, "preprocessor_config.json"))
    open(os.path.join(d, "tokenizer-compat", "tokenizer.json"), "w").write("{}")  # read by no one here (StubSeg)
    return d


REAL_ENTRY = model_registry.entry


def marked(on):
    model_registry.entry = (lambda t, ckpt=None, repo=None: {**REAL_ENTRY(t, ckpt, repo), "images_checked": True}) if on else \
        (lambda t, ckpt=None, repo=None: {k: v for k, v in REAL_ENTRY(t, ckpt, repo).items() if k != "images_checked"})


def engine(ck, marks=False):
    real = TS.FakeLib
    TS.FakeLib = TV.FakeLibV
    serve.Tok = lambda c: TV.tok()
    try:
        e = TS.make_engine(ck, ctx=8192, marks=marks)
    finally:
        TS.FakeLib = real
    e.tok = TV.tok()
    e.E.chat._tok = StubSeg()
    e.held, pf = [], e.lib.stbl_prefill
    e.lib.stbl_prefill = lambda m, arr, n, lg: (pf(m, arr, n, lg), e.held.append(list(e.fake.seq)))[0]
    return e


def want(e, msgs, imgs=None):
    """the encoder's ids of msgs (a generation prompt), each pad expanded for its image"""
    M = e.with_tools(e.placed(msgs), None)[0]
    ids = e.E.chat.encode_ids(M, "chat")
    imgs = e.vis.prepare(TV.VMOD.sources(M)) if imgs is None else imgs
    return e.vis.expand(ids, imgs) if imgs else ids


def runs(e, ids):
    return [(s, n) for s, n in e.vis.runs(ids)]


def same(held, w):
    """held (the stand-in's sequence: an image row is its feature's stand-in id) = w but at w's image placeholders"""
    return held is not None and len(held) == len(w) and all(h == x for h, x in zip(held, w) if x != TV.IMG_ID)


def main():
    out = tempfile.mkdtemp(prefix="stbl-test-vision-qwen4-")
    print(f"work: {out}", flush=True)
    ck = checkpoint(out)
    V = TV.setup(ck)
    say("module: Qwen4-35B-A3B's vision_serve.py", V.__file__.endswith(os.path.join("qwen4_moe", "vision_serve.py")), V.__file__)
    A, B, C = TV.png(64, 48, 1), TV.png(40, 90, 3), TV.png(96, 32, 4)
    img = lambda d: {"type": "image_url", "image_url": {"url": TV.url(d)}}  # noqa: E731
    marked(True)

    # ---- order: tool results in the order of the tool calls
    calls = [{"id": "a", "type": "function", "function": {"name": "f", "arguments": {}}},
             {"id": "b", "type": "function", "function": {"name": "g", "arguments": {}}}]
    conv = [{"role": "user", "content": "run both"}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": [img(B), {"type": "text", "text": "from g"}]},
            {"role": "tool", "tool_call_id": "a", "content": [img(C), {"type": "text", "text": "from f"}]}]
    src = V.sources(conv)
    nm = {TV.url(B): "B", TV.url(C): "C"}
    say("order: the tool results' images in the tool calls' order", src == [TV.url(C), TV.url(B)], [nm.get(x) for x in src])
    q38 = model_registry._module("qwen4_exp", "vision_serve").sources(conv)
    caught("order counter-example: the messages' order as sent (Qwen3.8's)", q38 != src, [nm.get(x) for x in q38])

    # ---- one image
    e = engine(ck)
    msgs = [{"role": "user", "content": [img(A), {"type": "text", "text": "what is this?"}]}]
    o, st = e.chat({"messages": msgs, "max_tokens": 6}, "one", None, True)
    w = want(e, msgs)
    r = runs(e, w)
    n = e.vis.tokens(e.vis.prepare([TV.url(A)])[0])
    say("one image: the prompt held = the encoder's ids, its pad expanded", bool(e.held) and same(e.held[-1], w) and len(r) == 1 and r[0][1] == n,
        f"runs {r}, {n} image tokens, held = want {bool(e.held) and same(e.held[-1], w)}")
    say("one image: the features at the run's slots", [(x[0], x[1]) for x in e.fake.mm] == r and not e.fake.bad, (e.fake.mm and
        [(x[0], x[1]) for x in e.fake.mm], e.fake.bad))
    e2 = engine(ck)
    e2.expand = lambda ids, imgs: ids
    r2 = run(lambda: e2.chat({"messages": msgs, "max_tokens": 6}, "one", None, True))
    caught("one image counter-example: the encoder's ids not expanded", isinstance(r2, Exception), repr(r2)[:120])

    # ---- turns: resumed by tokens, the checkpoint at the expanded history
    back = {"role": "assistant", "content": e.parse(o, "chat", None, True, st["stop_reason"]).get("content") or ""}
    msgs2 = msgs + [back, {"role": "user", "content": "and the colors?"}]
    o2, st2 = e.chat({"messages": msgs2, "max_tokens": 6}, "two", None, False)
    say("turns: the next turn resumes by tokens and holds the encoder's ids", st2["how"].startswith("resumed") and same(e.held[-1], want(e, msgs2)),
        st2["how"])
    s = e.store.get(st2["conversation_id"])
    M2 = e.with_tools(e.placed(msgs2), None)[0]
    hist = e.vis.expand(e.E.chat.history_ids(M2, "chat"), e.vis.prepare([TV.url(A)]))
    say("turns: the checkpoint at the encoder's history ids, expanded", s is not None and s.ckpt_ids is not None and list(s.ckpt_ids) == hist,
        f"checkpoint {None if s is None or s.ckpt_ids is None else len(s.ckpt_ids)} of history {len(hist)}")

    # ---- system image
    e = engine(ck)
    sm = [{"role": "system", "content": [img(B), {"type": "text", "text": "the house style"}]}, {"role": "user", "content": "describe"}]
    r = run(lambda: e.chat({"messages": sm, "max_tokens": 4}, "sys", None, True))
    w = want(e, sm)
    say("system: an image in a system message taken at its run's slot", not isinstance(r, Exception) and same(e.held[-1], w)
        and [(x[0], x[1]) for x in e.fake.mm] == runs(e, w), repr(r)[:120] if isinstance(r, Exception) else runs(e, w))

    # ---- the same system prompt on /v1/messages (binds a TCP port on 127.0.0.1)
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TV.url(B).partition(",")[2]}}
    am = {"model": "m", "system": [block, {"type": "text", "text": "the house style"}], "messages": [{"role": "user", "content": "describe"}]}
    if "--no-http" not in sys.argv[1:]:
        def ask(system_images=True):
            real, serve.anthropic_images = serve.anthropic_images, (lambda: (True, system_images)) if not system_images else serve.anthropic_images
            e = engine(ck)
            h = TS.Http(e)
            try:
                c1, t1 = h.post("/v1/messages", {**am, "max_tokens": 4})
                c2, t2 = h.post("/v1/messages/count_tokens", am)
            finally:
                h.close()
                serve.anthropic_images = real
            return c1, c2, (t2 or {}).get("input_tokens"), bool(e.held) and same(e.held[-1], w) and [(x[0], x[1]) for x in e.fake.mm] == runs(e, w), t1
        r = ask()
        say("system: on /v1/messages, the chat's prompt and count", r[:4] == (200, 200, len(w), True), f"{r[:4]}, {len(w)} tokens")
        r = ask(False)
        caught("system counter-example: /v1/messages refuses it on every model", r[:2] == (400, 400), f"{r[:2]} {r[4]}")

    # ---- tools end to end
    e = engine(ck)
    o, st = e.chat({"messages": conv, "max_tokens": 4}, "tools", None, True)
    keys = [x[2] for x in e.store.get("tools").imgs]
    k = [e.vis.prepare([TV.url(p)])[0].key for p in (C, B)]
    say("tools: the session's images in the encoder's order", keys == k and same(e.held[-1], want(e, conv)), f"{len(keys)} images, order {keys == k}")

    # ---- message checkpoints
    e = engine(ck, marks=True)
    mm = [{"role": "user", "content": [img(A), {"type": "text", "text": "first " + "x" * 400}]}]
    for t in ("second " + "y" * 400, "third " + "z" * 400, "fourth"):
        o, st = e.chat({"messages": mm, "max_tokens": 4}, "mk", None, True)
        mm = mm + [{"role": "assistant", "content": e.parse(o, "chat", None, True, st["stop_reason"]).get("content") or ""},
                   {"role": "user", "content": t}]
    s = e.store.get("mk")
    pics = e.vis.prepare([TV.url(A)])
    hs = []
    for j in range(1, len(mm) + 1):
        h = run(lambda j=j: e.E.chat.history_ids(e.with_tools(e.placed(mm[:j]), None)[0], "chat"))
        if isinstance(h, list):
            hs.append(e.vis.expand(h, pics[:e.npad(h)]))
    marks = [list(x[0]) for x in (s.marks if s else [])]
    say("marks: each message checkpoint at a history's ids, expanded", e.mark_on and bool(marks) and all(m in hs for m in marks),
        f"{len(marks)} marks, each a history {all(m in hs for m in marks)}")

    # ---- count (binds a TCP port on 127.0.0.1)
    if "--no-http" in sys.argv[1:]:
        print("SKIP count: --no-http (no TCP port bound)", flush=True)
    else:
        e = engine(ck)
        h = TS.Http(e)
        try:
            c1, t1 = h.post("/tokenize", {"messages": msgs})
        finally:
            h.close()
        say("count: /tokenize = the encoder's ids, expanded", c1 == 200 and e.vis is not None and t1.get("tokens") == want(e, msgs),
            f"{c1} {len(t1.get('tokens') or [])}")

    # ---- refused
    e = engine(ck)
    for kind, part in (("video", {"type": "video", "video": "x.mp4"}), ("video_url", {"type": "video_url", "video_url": {"url": "x"}}),
                       ("audio", {"type": "audio", "audio": "x.wav"})):
        r = run(lambda part=part: e.chat({"messages": [{"role": "user", "content": [part, {"type": "text", "text": "?"}]}], "max_tokens": 4},
                                         "v", None, True))
        say(f"refused: a {kind} part is a 400 naming it", isinstance(r, ValueError) and str(r).startswith(f"{kind} parts:"), repr(r)[:120])
    marked(False)
    e = engine(ck)
    r = run(lambda: e.chat({"messages": msgs, "max_tokens": 4}, "u", None, True))
    say("refused: a checkpoint whose model.json entry does not set images_checked", isinstance(r, ValueError)
        and "entry sets images_checked" in str(r) and e.fake.vcalls == 0, repr(r)[:160])
    model_registry.entry = REAL_ENTRY
    print(f"{TV.RES['fail']} failed, {TV.RES['uncaught']} not caught", flush=True)
    sys.exit(1 if TV.RES["fail"] or TV.RES["uncaught"] else 0)


if __name__ == "__main__":
    main()
