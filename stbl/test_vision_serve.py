"""Image requests through serve.py on a stand-in library (no GPU, no weights): the real serve.py, models/qwen4_exp/chat.py,
vision_serve.py and vision_pre.py's checks, sizes and token layout, on test_serve.py's stand-ins (FakeLib, make_engine, FakeTok),
extended here:
  - the decoder: vision_pre.load's own checks before decoding (raw_of: the source rules, the size, the frames), then Pillow's
    decode; vision_pre.patches: smart_resize's grid, the "pixel values" a hash of the decoded pixels. The real load and patches
    run in the backends section (Pillow and NumPy; their values against torchvision's are checked on the machine).
  - the tokenizer: one id per character, the template's special strings one id each, <|image_pad|> the config's image_token_id
  - FakeLibV: the vision entries (a stand-in tower whose features are a hash of each image's pixel values; the image set kept as
    the engine keeps it); a prefill feeds the registered features in place of the placeholders (the stand-in model sees them: a
    different picture of the same size changes what follows); at every forward the image set registered must be the sequence's
    images (slots and sizes), as the engine needs them for its positions
This file is also the stand-ins' module for test_cli_images.py (setup, make, tok, png, url and the image file makers).

usage: test_vision_serve.py [CHECKPOINT_DIR]   (config.json, chat_template.jinja and preprocessor_config.json; default STBL_QWEN or
       testdata/Qwen3.8-Flash-Next)
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each turns one rule off and must make a check fail):
  render       chat.py's text = the checkpoint's template (jinja2 as transformers renders it) on image conversations (also an
               image in an assistant message, tools and an image, images among tool responses); a system image and a video raise;
               an Anthropic system image block raises
  one image    placeholders expanded to t h w / 4, the features registered at their slots, then freed; same request twice -> same
               output; another picture of the same size -> another output; text-only requests never call the vision entries
  close        serve.close_images (serve's exit, the terminal's end): Images.close drops the set and closes the tower; the next new
               picture opens it again, answered as a fresh server
  reuse        a follow-up without the conversation id resumes by tokens (same picture) and answers as a fresh run of the whole
               prompt would; with another picture of the same size it does not resume
  switch       sessions with and without images taking turns: the engine's set always the sequence's, the answers and the sequence
               as without the other session between
  forms        Anthropic base64 blocks = data URLs; two images in template order; an http URL a 400; --max-images
  tool_result  Anthropic tool_result blocks -> tool messages (image and text) and a user message; rendered = the template; end to
               end = the OpenAI tool message with the same picture; is_error and text blocks joined by newlines around an image; a
               model without images keeps the text-only 400; over HTTP
  shift        the context shift counts an image's placeholders
  marks        --message-checkpoints: a rewritten message in an image conversation resumes at a message checkpoint and answers as
               a whole prefill; another picture of the same size does not resume there
  pieces       a prefill in pieces stopped inside an image (another conversation between): the next turn feeds that image's
               features again and answers as one prefill of the same tokens
  slots        a conversation with an image saved to files and restored into another server goes on as the first one would;
               restored into a --parallel 2 server it is a 400
  counts       /v1/messages/count_tokens and /tokenize count an image's placeholders, = the prompt of /v1/messages and chat
  responses    /v1/responses input_image = the chat request with the same picture
  parallel     --parallel 2: a request with an image is a 400 naming --parallel, before any vision call; a text one answers
  text-only    a text request's stats carry no "images" key; no vision call on any endpoint
  no vision    a checkpoint without its vision part: an image request is a 400 naming what it lacks
  tools        tool results with images in every form the endpoints take, against the template and one another; a bad picture
               in a tool message refused with the user message's words; the next request resumed; large requests
  backends     STBL_IMAGE_BACKEND: pil runs the real vision_pre (Pillow and NumPy) end to end: its BF16 pixel values = Pillow's
               bicubic resize, (x / 255 - 0.5) / 0.5 and the patch order worked out here pixel by pixel; torchvision (the default)
               through a request with no torch imported; Pillow missing -> a 400 naming it and the qwen-images group; another value
               -> a 400 naming the variable; a source prepared on one backend is decoded again on the other
Exit status 0 only when every check passes and every counter-example is caught. Work files go to a new temporary directory.
"""
import argparse
import base64
import ctypes
import io
import json
import os
import struct
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as TS  # noqa: E402
import serve  # noqa: E402
import model_registry  # noqa: E402

CFG = IMG_ID = DIM = VMOD = None
VSPECIAL = {}
REAL = {}  # vision_pre's own load, patches and libs (the stand-ins replace them)


def setup(ck):
    """The stand-ins in place for checkpoint ck: its config's vision token ids, vision_pre's load / patches / libs replaced."""
    global CFG, IMG_ID, DIM, VMOD, VSPECIAL
    CFG = json.load(open(os.path.join(ck, "config.json")))
    if "image_token_id" in CFG:
        IMG_ID, DIM = CFG["image_token_id"], CFG["text_config"]["hidden_size"]
        VSPECIAL = {"<|vision_start|>": CFG["vision_start_token_id"], "<|image_pad|>": IMG_ID,
                    "<|vision_end|>": CFG["vision_end_token_id"], "<|video_pad|>": CFG["video_token_id"]}
    else:  # a checkpoint without its vision part
        VSPECIAL = {}
    VMOD = model_registry.vision_module(ck)
    if not REAL:
        REAL["load"], REAL["patches"], REAL["libs"] = VMOD.VP.load, VMOD.VP.patches, VMOD.VP.libs
    VMOD.VP.load, VMOD.VP.patches, VMOD.VP.libs = load_standin, patches_standin, lambda: None
    return VMOD


def load_standin(src, max_px=None):
    """vision_pre's checks before decoding (raw_of: the source rules, check_b64, check), then Pillow's decode"""
    from PIL import Image
    raw = VMOD.VP.raw_of(src, max_px)
    try:
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).transpose(2, 0, 1)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e


def patches_standin(img, cfg):
    h, w = img.shape[-2:]
    nh, nw = VMOD.VP.smart_resize(h, w, cfg.patch * cfg.merge, cfg.min_px, cfg.max_px)
    gh, gw = nh // cfg.patch, nw // cfg.patch
    k = cfg.tpatch * cfg.patch * cfg.patch * 3
    seed = zlib.crc32(np.ascontiguousarray(img).tobytes())
    return np.random.default_rng(seed).integers(0, 65536, (gh * gw, k), dtype=np.uint16), (1, gh, gw)


class FakeTokV(TS.FakeTok):
    def encode(self, text, add_special_tokens=True):
        ids, i = [], 0
        while i < len(text):
            for s, t in VSPECIAL.items():
                if text.startswith(s, i):
                    ids.append(t)
                    i += len(s)
                    break
            else:
                for k, s in enumerate(TS.SPECIAL):
                    if text.startswith(s, i):
                        ids.append(k)
                        i += len(s)
                        break
                else:
                    ids.append(TS.BASE + ord(text[i]))
                    i += 1
        return ids


def tok():
    return FakeTokV()


class FakeLibV(TS.FakeLib):
    PK = 3 * 2 * 16 * 16

    def __init__(self, model):
        super().__init__(model)
        self.mm, self.imgs, self.vcalls, self.encodes, self.bad = [], [], 0, 0, []

    # the vision entries
    def stbl_qv_open(self, d, err, n):
        self.vcalls += 1
        self.opens = getattr(self, "opens", 0) + 1
        return 7

    def stbl_qv_close(self, t):
        self.vcalls += 1
        self.closes = getattr(self, "closes", 0) + 1

    def stbl_qv_encode(self, t, patches, grid, images, out, dump, err, n):
        self.vcalls += 1
        self.encodes += images
        g = np.ctypeslib.as_array((ctypes.c_int * (3 * images)).from_address(grid)).reshape(images, 3)
        np_ = int(sum(a * b * c for a, b, c in g))
        p = np.ctypeslib.as_array((ctypes.c_uint16 * (np_ * self.PK)).from_address(patches)).reshape(np_, self.PK)
        ntok = int(sum(a * b * c // 4 for a, b, c in g))
        o = np.ctypeslib.as_array((ctypes.c_uint16 * (ntok * DIM)).from_address(out)).reshape(ntok, DIM)
        k = r = 0
        for a, b, c in g:
            h = zlib.crc32(p[k:k + a * b * c].tobytes())
            nt = a * b * c // 4
            o[r:r + nt] = ((h + np.arange(nt)[:, None] * 131 + np.arange(DIM)[None, :]) % 65521).astype(np.uint16)
            k, r = k + a * b * c, r + nt
        return 0

    def stbl_qv_mm_add(self, m, dim, hc, rot, lh, lw, slot, t, h, w, emb, err, n):
        self.vcalls += 1
        if self.mm and slot < self.mm[-1][0] + self.mm[-1][1]:
            return self._fail("order")
        f = None if not emb else np.ctypeslib.as_array((ctypes.c_uint16 * (t * h * w * dim)).from_address(emb)).copy()
        self.mm.append((slot, t * h * w, f))
        return 0

    def stbl_qv_mm_cut(self, m, pos):
        self.vcalls += 1
        self.mm = [x for x in self.mm if x[0] < pos]

    def stbl_qv_mm_done(self, m, pos):
        self.vcalls += 1
        self.mm = [(s, n, None if s + n <= pos else f) for s, n, f in self.mm]

    def stbl_qv_mm_drop(self, m):
        self.vcalls += 1
        self.mm = []

    def stbl_qv_mm_count(self, m):
        return len(self.mm)

    def stbl_qv_mm_pos(self, m, slot, out):
        return 0

    # the sequence's images: the features in place of the placeholders; the set checked at every forward
    def _check(self, n):
        want = [(s, k) for s, k in self.imgs if s < len(self.seq) + n]
        have = [(s, k) for s, k, _ in self.mm if s < len(self.seq) + n]
        if want != have:
            self.bad.append((len(self.seq), want, have))

    def stbl_prefill(self, m, arr, n, logits):
        p0 = len(self.seq)
        ids = [arr[k] for k in range(n)]
        for s, k, f in self.mm:  # as the engine: a row of an image without features is refused
            if f is None and s < p0 + n and s + k > p0:
                return self._fail("qwen4_exp: an image row without features")
        for s, k, f in self.mm:  # the rows of an image within this call: max(slot0, slot) .. min(slot0 + n, slot + k)
            a, b = max(p0, s), min(p0 + n, s + k)
            if f is not None and a < b:
                self.imgs.append((s, k))
                for r in range(a - s, b - s):
                    ids[s + r - p0] = 2_000_000 + zlib.crc32(f[r * DIM:(r + 1) * DIM].tobytes()) % 100_000
        self.imgs = sorted(set(self.imgs))
        self._check(n)
        a = (ctypes.c_int * n)(*ids)
        return super().stbl_prefill(m, a, n, logits)

    def stbl_step_n(self, m, arr, n, logits, nx):
        self._check(n)
        return super().stbl_step_n(m, arr, n, logits, nx)

    def stbl_reset(self, m):
        super().stbl_reset(m)
        self.imgs = []

    def stbl_state_save(self, m, p, cap):
        b = json.dumps(self.imgs).encode()
        r = super().stbl_state_save(m, p, cap - 8 - len(b))
        if r < 0:
            return r
        ctypes.memmove(p + r, len(b).to_bytes(8, "little") + b, 8 + len(b))
        return r + 8 + len(b)

    def stbl_state_size(self, m):
        return super().stbl_state_size(m) + 8 + len(json.dumps(self.imgs)) + 4096

    def stbl_state_load(self, m, p, n):
        b = ctypes.string_at(p, n)
        k = int.from_bytes(b[8:16], "little")
        end = 16 + 4 * k
        r = super().stbl_state_load(m, p, end)
        if r == 0:
            ln = int.from_bytes(b[end:end + 8], "little")
            self.imgs = [tuple(x) for x in json.loads(b[end + 8:end + 8 + ln])]
        return r


def make(ck, ctx=4096):
    """serve.Engine on FakeLibV with ck's chat format and the vision tokenizer (test_serve.make_engine)"""
    real = TS.FakeLib
    TS.FakeLib = FakeLibV
    serve.Tok = lambda c: tok()
    try:
        e = TS.make_engine(ck, ctx=ctx)
    finally:
        TS.FakeLib = real
    e.tok = tok()  # make_engine puts in its own FakeTok
    return e


# ---------------------------------------------------------------- pictures (made here; each <= 1 MB)
def png(w, h, seed, fmt="PNG"):
    """a w x h picture of random pixels (Pillow), in format fmt"""
    from PIL import Image
    im = Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue()


def url(data, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def _pil(fn):
    b = io.BytesIO()
    fn(b)
    return b.getvalue()


def gif_frames(n, w, h):
    """GIF89a, canvas w x h, a 2-colour global table, n frames of 1 x 1"""
    head = b"GIF89a" + struct.pack("<HH", w, h) + bytes([0x80, 0, 0]) + b"\x00\x00\x00\xff\xff\xff"
    frame = b"\x2c" + struct.pack("<HHHH", 0, 0, 1, 1) + b"\x00" + b"\x02\x02\x44\x01\x00"
    return head + frame * n + b"\x3b"


def gif_outside(cw, ch, w, h, left=0, top=0):
    """Pillow's one-frame w x h GIF with its canvas set to cw x ch and its frame moved to (left, top)"""
    from PIL import Image
    g = _pil(lambda b: Image.new("P", (w, h), 0).save(b, "GIF"))
    g = g[:6] + struct.pack("<HH", cw, ch) + g[10:]
    i = g.index(b"\x2c" + struct.pack("<HH", 0, 0) + struct.pack("<HH", w, h))
    return g[:i + 1] + struct.pack("<HH", left, top) + g[i + 5:]


def apng(n):
    """Pillow's APNG of n 60 x 30 frames"""
    from PIL import Image
    f = [Image.new("RGB", (60, 30), (40 * i % 256, 90, 200 - 30 * i % 200)) for i in range(n)]
    return _pil(lambda b: f[0].save(b, "PNG", save_all=True, append_images=f[1:], duration=100, loop=0))


def jpeg_meta(nbytes):
    """a 64 x 48 JPEG with nbytes of APP15 segments after SOI (the size marker past them)"""
    from PIL import Image
    j = _pil(lambda b: Image.new("RGB", (64, 48), (10, 120, 200)).save(b, "JPEG"))
    seg, left = b"", nbytes
    while left > 0:
        k = min(left, 65533)
        seg += b"\xff\xef" + struct.pack(">H", k + 2) + bytes([0x41 + len(seg) % 20]) * k
        left -= k
    return j[:2] + seg + j[2:]


def png_solid(w, h):
    """a w x h PNG of one colour (rows compressed: a few KB) with the standard library"""
    raw = zlib.compress((b"\x00" + b"\x80" * (3 * w)) * h, 9)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


# ---------------------------------------------------------------- the template as transformers renders it
def template(ck):
    """ck's chat_template.jinja in jinja2 as transformers' apply_chat_template renders it (as test_qwen_chat.py)"""
    import jinja2
    import jinja2.ext
    import jinja2.sandbox

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    class Generation(jinja2.ext.Extension):  # {% generation %} ... {% endgeneration %}: its body unchanged
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

        def _render(self, caller):
            return caller()

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                       extensions=[jinja2.ext.loopcontrols, Generation])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(open(os.path.join(ck, "chat_template.jinja")).read())


RES = {"fail": 0, "uncaught": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)
    RES["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {str(detail)[:300]}", flush=True)
    RES["uncaught"] += not ok


def run(f):
    try:
        return f()
    except Exception as x:  # noqa: BLE001
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next"))))
    CK = os.path.abspath(ap.parse_args().ckpt)
    OUT = tempfile.mkdtemp(prefix="stbl-test-vision-")
    print(f"work: {OUT}", flush=True)
    setup(CK)
    VP = VMOD.VP
    print("decoder: vision_pre's checks before decoding, then Pillow (stand-in for torchvision)", flush=True)

    def make_(ctx=4096):
        return make(CK, ctx)

    A, B, C = png(64, 48, 1), png(64, 48, 2), png(40, 90, 3)  # A and B the same size
    img = lambda d: {"type": "image_url", "image_url": {"url": url(d)}}  # noqa: E731

    def chat(e, msgs, sid=None, given=False, n=8):
        return e.chat({"messages": msgs, "max_tokens": n}, sid or f"t-{os.urandom(4).hex()}", None, given)

    # ---- render: chat.py against the template
    T = template(CK)
    E0 = make_()
    convs = [
        [{"role": "user", "content": [img(A), {"type": "text", "text": "what is this?"}]}],
        [{"role": "system", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "a"}, img(A), img(C)]},
         {"role": "assistant", "content": "two"}, {"role": "user", "content": [{"type": "image", "image": url(B)}, {"type": "text", "text": "and?"}]}],
        [{"role": "user", "content": "call it"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
         {"role": "tool", "content": [img(C), {"type": "text", "text": "shot"}]}],
        # an image in an assistant message; a system block with tools and an image after it; images among tool responses
        [{"role": "user", "content": "look"}, {"role": "assistant", "content": [{"type": "text", "text": "here"}, img(A)]},
         {"role": "user", "content": "ok?"}],
        [{"role": "system", "content": "use tools", "tools": TS.TOOLS}, {"role": "user", "content": [img(B), {"type": "text", "text": "weather?"}]}],
        [{"role": "user", "content": [img(A), {"type": "text", "text": "q"}]},
         {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {"x": 1}}}]},
         {"role": "tool", "content": [img(C), {"type": "text", "text": "r1"}]}, {"role": "tool", "content": "r2"}],
    ]
    ok, bad = True, []
    for i, cv in enumerate(convs):
        tools = cv[0].get("tools") if cv[0].get("role") == "system" else None
        msgs = [{k: v for k, v in m.items() if k != "tools"} for m in cv]
        for think in ("chat", "thinking"):
            mine = E0.enc(cv, think)
            off = T.render(messages=msgs, tools=tools, add_generation_prompt=True, **({} if think == "thinking" else {"enable_thinking": False}))
            if mine != off:
                ok = False
                bad.append((i, think))
    say(f"render: {len(convs)} image conversations x 2 thinking modes = the template", ok, bad)
    r1 = run(lambda: E0.enc([{"role": "system", "content": [img(A)]}, {"role": "user", "content": "x"}], "chat"))
    r2 = run(lambda: T.render(messages=[{"role": "system", "content": [img(A)]}, {"role": "user", "content": "x"}], add_generation_prompt=True))
    say("render: a system image raises in both", isinstance(r1, ValueError) and isinstance(r2, Exception), f"{r1!r} / {type(r2).__name__}")
    r1 = run(lambda: E0.enc([{"role": "user", "content": [{"type": "video", "video": "x"}]}], "chat"))
    say("render: a video is refused (400)", isinstance(r1, NotImplementedError), repr(r1))
    r1 = run(lambda: serve.from_anthropic({"system": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}}],
                                           "messages": [{"role": "user", "content": "x"}]}, *serve.anthropic_images()))
    say("Anthropic: an image block in system refused as the template does", isinstance(r1, ValueError) and "System message" in str(r1), repr(r1))
    real_rc0 = E0.E.chat.enc.__globals__["render_content"]
    E0.E.chat.enc.__globals__["render_content"] = lambda c, system=False: real_rc0([x for x in c if not VMOD.is_image(x)] if isinstance(c, list) else c, system)
    try:
        bad_r = [i for i, cv in enumerate(convs) if E0.enc(cv, "chat") != T.render(messages=[{k: v for k, v in m.items() if k != "tools"} for m in cv],
                                                                                  tools=cv[0].get("tools") if cv[0].get("role") == "system" else None,
                                                                                  add_generation_prompt=True, enable_thinking=False)]
    finally:
        E0.E.chat.enc.__globals__["render_content"] = real_rc0
    caught("render counter-example: images left out of the rendered content", len(bad_r) == len(convs), bad_r)

    # ---- one image
    e = make_()
    chat(e, [{"role": "user", "content": "plain text"}])
    say("text-only: no vision call", e.fake.vcalls == 0 and e.vis is None, f"{e.fake.vcalls} calls")
    q = [{"role": "user", "content": [img(A), {"type": "text", "text": "describe"}]}]
    k0 = len(e.fake.prefills)
    o_a, st = chat(e, q)
    n_pad = sum(1 for pre in e.fake.prefills[k0:] for t in pre if t >= 2_000_000)
    grid = e.vis.prepare([url(A)])[0].grid
    say("one image: placeholders expanded and fed with features", n_pad == grid[0] * grid[1] * grid[2] // 4 and st["images"] == 1,
        f"{n_pad} image rows for grid {grid}")
    say("one image: features freed after the prefill, set kept", len(e.fake.mm) == 1 and e.fake.mm[0][2] is None and not e.fake.bad,
        f"{[(s, k, f is None) for s, k, f in e.fake.mm]}")
    o_a2, _ = chat(make_(), q)
    o_b, _ = chat(make_(), [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}])
    say("one image: same request -> same output; another picture of the size -> another", o_a == o_a2 and o_a != o_b, f"{o_a[:4]} {o_b[:4]}")
    keep_feed = VMOD.Images.feed
    VMOD.Images.feed = lambda self, spans, imgs: None  # counter-example: no features fed
    try:
        r = run(lambda: chat(make_(), q))
    finally:
        VMOD.Images.feed = keep_feed
    caught("one image counter-example: no features fed (the engine refuses the image rows, or the answer differs)",
           isinstance(r, Exception) or r[0] != o_a, repr(r)[:120] if isinstance(r, Exception) else f"equal {r[0] == o_a}")
    # ---- close: serve's exit path (serve.close_images) closes the tower and drops the set; a later image opens the tower again
    e = make_()
    o_c, _ = chat(e, q)
    opened = getattr(e.fake, "opens", 0)
    serve.close_images(e)
    shut = (e.vis.tower is None, getattr(e.fake, "closes", 0), len(e.fake.mm))
    qb = [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}]
    o_c2, _ = chat(e, qb)  # a picture not in the features' cache: an encode, so the tower again
    o_ref, _ = chat(make_(), qb)
    say("close: the tower closed and the set dropped (serve.close_images: Images.close); the next new picture opens the tower again, "
        "answered as a fresh server", opened == 1 and shut == (True, 1, 0) and getattr(e.fake, "opens", 0) == 2 and o_c2 == o_ref,
        f"opens {opened} -> {getattr(e.fake, 'opens', 0)}, {shut}")
    keep_close = VMOD.Images.close
    del VMOD.Images.close  # counter-example: a vision module without close (drop only: the tower stays open)
    try:
        e = make_()
        chat(e, q)
        serve.close_images(e)
        left = e.vis.tower is not None and getattr(e.fake, "closes", 0) == 0
    finally:
        VMOD.Images.close = keep_close
    caught("close counter-example: without Images.close the tower stays open", left, f"tower {e.vis.tower}")

    # ---- reuse by tokens
    e = make_()
    oa, _ = chat(e, q, sid="s1", given=False)
    follow = q + [{"role": "assistant", "content": TS.FakeTok().decode([t for t in oa if t >= TS.BASE])}, {"role": "user", "content": "more"}]
    enc0 = e.fake.encodes
    of, st = chat(e, follow)
    ref, _ = chat(make_(), follow)
    say("reuse: same picture resumes by tokens, answers as a fresh run", st["how"].startswith("resumed") and of == ref and not e.fake.bad,
        f"{st['how']}, encodes {e.fake.encodes - enc0}, equal {of == ref}")
    follow_b = [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}] + follow[1:]
    ob, st = chat(e, follow_b)
    refb, _ = chat(make_(), follow_b)
    say("reuse: another picture of the same size does not resume", not st["how"].startswith("resumed") and ob == refb, st["how"])
    e2 = make_()
    chat(e2, q, sid="s1")

    def bt_noimg(self, ids, among=None, imgs=()):
        from array import array
        ids, best, n_best, at = array("i", ids), None, -1, False
        for s in self.items.values() if among is None else among:
            n = len(s.hist)
            if s.pending and n_best < n <= len(ids) and ids[:n] == s.hist:
                best, n_best, at = s, n, False
        return best, at

    orig = serve.Sessions.by_tokens
    serve.Sessions.by_tokens = bt_noimg  # the matching without the image check
    try:
        r2 = run(lambda: chat(e2, follow_b))
    finally:
        serve.Sessions.by_tokens = orig
    bad = isinstance(r2, Exception) or (r2[1]["how"].startswith("resumed") and r2[0] != refb)
    caught("reuse counter-example: without the image check the other picture's request resumes (and fails or answers wrong)", bad,
           repr(r2)[:120] if isinstance(r2, Exception) else f"{r2[1]['how']}, equal to fresh {r2[0] == refb}")

    # ---- sessions taking turns
    e = make_()
    x1, _ = chat(e, q, sid="X", given=True)
    chat(e, [{"role": "user", "content": "text only"}], sid="Y", given=True)
    qx = q + [{"role": "assistant", "content": TS.FakeTok().decode([t for t in x1 if t >= TS.BASE])},
              {"role": "user", "content": [img(C), {"type": "text", "text": "and this"}]}]
    x2, st = chat(e, qx, sid="X", given=True)
    f = make_()
    chat(f, q, sid="X", given=True)
    refx, _ = chat(f, qx, sid="X", given=True)  # the same turns without Y between them
    say("switch: X (image), Y (text), X again with a second image: the set follows, answers as without Y",
        not e.fake.bad and x2 == refx and len(e.fake.mm) == 2 and e.fake.seq == f.fake.seq, f"{st['how']}, bad {e.fake.bad[:1]}, equal {x2 == refx}")
    e3 = make_()
    real_sync = VMOD.Images.sync
    VMOD.Images.sync = lambda self, spans: None  # the engine's set no longer follows the sequence on a switch
    try:
        sw = [run(lambda: chat(e3, q, sid="X", given=True)), run(lambda: chat(e3, [{"role": "user", "content": "text only"}], sid="Y", given=True)),
              run(lambda: chat(e3, qx, sid="X", given=True))]
    finally:
        VMOD.Images.sync = real_sync
    caught("switch counter-example: without the sync the set is not the sequence's (or the engine refuses the rows)",
           bool(e3.fake.bad) or any(isinstance(x, Exception) for x in sw), f"{e3.fake.bad[:1]} {[type(x).__name__ for x in sw]}")

    # ---- forms
    ant = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(A).decode()}},
                                        {"type": "text", "text": "describe"}]}]
    oa3, _ = chat(make_(), ant)
    say("forms: an Anthropic base64 block = the data URL", oa3 == o_a, f"{oa3[:4]} {o_a[:4]}")
    two = [{"role": "user", "content": [img(A), {"type": "text", "text": "and"}, img(C)]}]
    e = make_()
    chat(e, two)
    ks = [k for s, k, f in e.fake.mm]
    ga, gc = e.vis.prepare([url(A)])[0].grid, e.vis.prepare([url(C)])[0].grid
    say("forms: two images in template order", ks == [ga[1] * ga[2] // 4, gc[1] * gc[2] // 4] and not e.fake.bad, f"{ks}")
    r = run(lambda: chat(make_(), [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]))
    say("forms: an http URL is a 400 (ValueError)", isinstance(r, ValueError), repr(r)[:100])

    # ---- --max-images
    got = {}
    for lim in (None, 0, 1, 2):
        e = make_()
        e.max_images = lim
        r = run(lambda: chat(e, two))
        t = run(lambda: chat(e, [{"role": "user", "content": "text only"}]))
        later = run(lambda: chat(e, [convs[0][0], {"role": "assistant", "content": "a"}, {"role": "user", "content": [img(C)]}]))
        got[lim] = ["400" if isinstance(x, ValueError) and "image(s) may be provided in one prompt" in str(x) else "ok" if isinstance(x, tuple) else repr(x) for x in (r, t, later)]
        if lim == 1:
            opened = e.vis is not None
    say("forms: --max-images bounds a request's images, earlier turns' too; none by default", got == {
        None: ["ok"] * 3, 0: ["400", "ok", "400"], 1: ["400", "ok", "400"], 2: ["ok"] * 3} and not opened, f"(two images, text, one a turn) {got}; opened for a refused one {opened}")

    # ---- Anthropic tool_result with an image (a screenshot tool's result)
    def b64(d):
        return base64.b64encode(d).decode()

    ant_req = {"messages": [
        {"role": "user", "content": "Open the orders page and tell me which orders are still open."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "screenshot", "input": {"page": "orders"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1",
                                      "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(C)}},
                                                  {"type": "text", "text": "Screenshot of the orders page."}]},
                                     {"type": "text", "text": "Which ones are open?"}]}]}
    conv, _ = serve.from_anthropic(ant_req, True)
    r = run(lambda: serve.from_anthropic(ant_req))
    say("tool_result image on a model without images: the text-only 400", isinstance(r, ValueError)
        and str(r) == "tool_result content: image blocks are not taken (text only); send the result as text", repr(r)[:140])
    want_conv = [ant_req["messages"][0],
                 {"role": "assistant", "content": "", "tool_calls": [{"id": "tu1", "type": "function",
                                                                       "function": {"name": "screenshot", "arguments": json.dumps({"page": "orders"})}}]},
                 {"role": "tool", "tool_call_id": "tu1", "content": ant_req["messages"][2]["content"][0]["content"]},
                 {"role": "user", "content": [{"type": "text", "text": "Which ones are open?"}]}]
    say("Anthropic tool_result -> a tool message (its image and text) and a user message, in order", conv == want_conv, json.dumps(conv)[:200])
    off_conv = [dict(m, tool_calls=[{"id": "tu1", "type": "function", "function": {"name": "screenshot", "arguments": {"page": "orders"}}}])
                if m.get("tool_calls") else m for m in conv]  # the template takes a mapping (chat.py parses the JSON string first)
    ok = True
    for think in ("chat", "thinking"):
        ok &= E0.enc(conv, think) == T.render(messages=off_conv, add_generation_prompt=True, **({} if think == "thinking" else {"enable_thinking": False}))
    say("render: the converted tool message with its image = the template", ok)
    e = make_()
    o_ant, st = chat(e, conv)
    oa_tool = [conv[0], conv[1], {"role": "tool", "tool_call_id": "tu1", "content": [img(C), {"type": "text", "text": "Screenshot of the orders page."}]}, conv[3]]
    o_oai, _ = chat(make_(), oa_tool)
    say("tool_result image end to end: registered and fed; = the OpenAI tool message with the same picture", st["images"] == 1 and o_ant == o_oai
        and not e.fake.bad, f"{st['images']} {o_ant[:4]} {o_oai[:4]}")

    def pass_through(req):  # user blocks to the encoding as they are (no conversion of tool_result)
        msgs = []
        for m in req["messages"]:
            msgs.append({"role": m["role"], "content": m["content"]} if m["role"] != "assistant" else
                        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "screenshot", "arguments": {}}}]})
        return msgs

    r = run(lambda: E0.enc(pass_through(ant_req), "chat"))
    caught("tool_result counter-example: the blocks passed through as they are cannot be rendered", isinstance(r, ValueError), repr(r)[:100])

    # ---- context shift: an image counts its placeholders
    def shift_conv():
        t1 = [{"role": "user", "content": "a" * 300}, {"role": "assistant", "content": "ok one"}]
        t2 = [{"role": "user", "content": [img(png(64, 48, 10 + i)) for i in range(6)] + [{"type": "text", "text": "b" * 50}]},
              {"role": "assistant", "content": "ok two"}]
        return t1 + t2 + [{"role": "user", "content": "c" * 300}]

    def shift_run():
        e = make_(1000)
        out, st = e.chat({"messages": shift_conv(), "max_tokens": 4, "context_shift": True}, f"t-{os.urandom(4).hex()}", None, False)
        return e, st

    e, st = shift_run()
    target = e.max_len() * (1 - e.shift_ratio)
    sh = st.get("context_shift") or {}
    say("context shift: the turn with six images dropped too (its placeholders counted), the prompt within the target",
        sh.get("dropped_messages") == 4 and st["prompt_tokens"] <= target, f"{sh}, {st['prompt_tokens']} tokens, target {target:.0f}")

    def shift_one_pad(self, msgs, tools, think, cap, n0):  # the count of the prompt's tokens with one pad an image
        head = 1 if msgs and msgs[0].get("role") == "system" else 0
        target, n = self.max_len() * (1 - self.shift_ratio), self.max_len()
        for j in [i for i in range(head, len(msgs)) if msgs[i].get("role") == "user"][1:]:
            m2 = msgs[:head] + msgs[j:]
            k = len(self.tok.encode(self.enc(self.with_tools(m2, tools)[0], think)))
            if k <= target and (cap is None or k + cap <= n):
                return m2, {"dropped_messages": j - head, "dropped_tokens": n0 - k}
        return msgs, None

    keep_shift = serve.Engine.shift_turns
    serve.Engine.shift_turns = shift_one_pad
    try:
        e2, st2 = shift_run()
        sh2 = st2.get("context_shift") or {}
        bad = sh2.get("dropped_messages") != 4 or st2["prompt_tokens"] > target
        detail = f"{sh2}, {st2['prompt_tokens']} tokens"
    except Exception as x:  # noqa: BLE001
        bad, detail = True, repr(x)[:120]
    finally:
        serve.Engine.shift_turns = keep_shift
    caught("context shift counter-example: an image counted as one token keeps the image turn (over the target, or refused)", bad, detail)

    # ---- tool_result: is_error, text blocks joined by newlines around an image; over HTTP
    blk = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "is_error": True,
                                        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"},
                                                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(C)}},
                                                    {"type": "text", "text": "c"}]}]}
    conv2, _ = serve.from_anthropic({"messages": ant_req["messages"][:2] + [blk]}, True)
    tm = conv2[2]["content"]
    say("tool_result: is_error first, texts joined by newlines around the image, the image in its place",
        [p.get("text") if p["type"] == "text" else "IMG" for p in tm] == ["Error: ", "a\nb", "IMG", "c"], json.dumps(tm)[:160])
    conv3, _ = serve.from_anthropic({"messages": ant_req["messages"][:2] + [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu1", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}]}, True)
    say("tool_result: text blocks alone are the string they were (joined by newlines)", conv3[2]["content"] == "a\nb", repr(conv3[2]["content"]))
    h = TS.Http(make_())
    try:
        c1, b1 = h.post("/v1/messages", {"model": "m", "max_tokens": 6, "messages": ant_req["messages"]})
    finally:
        h.close()
    say("tool_result image over HTTP /v1/messages: 200, one image", c1 == 200 and b1.get("stbl", {}).get("images") == 1, f"{c1} {str(b1)[:120]}")

    # ---- marks: --message-checkpoints with an image in the conversation
    def mark_make():
        e = make_()
        e.fake.leaf_every = 2
        e.mark_on, e.mark_s = True, [float(e.fake.stbl_state_size(e.m)), None]
        return e

    def converse_img(e, turns, pic):
        msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": [img(pic), {"type": "text", "text": "question number 0"}]}]
        for i in range(turns):
            if i:
                msgs = msgs + [{"role": "user", "content": f"question number {i}, please answer"}]
            o, _ = e.chat({"messages": msgs, "max_tokens": 10}, f"cv-{os.urandom(3).hex()}", None, False)
            msgs = msgs + [{"role": "assistant", "content": TS.FakeTok().decode([t for t in o if TS.BASE <= t < 2_000_000])}]
        return msgs

    em = mark_make()
    mm_msgs = converse_img(em, 5, A)
    K = 5  # SYS, u0 (the image), a0, u1, a1, u2: the third user message rewritten
    alt = mm_msgs[:K] + [{"role": "user", "content": "a different third question"}] + mm_msgs[K + 1:] + [{"role": "user", "content": "and now?"}]
    o_m, st_m = em.chat({"messages": alt, "max_tokens": 12}, "cv-alt", None, False)
    o_ref, _ = make_().chat({"messages": alt, "max_tokens": 12}, "cv-ref", None, False)
    say("marks: an image conversation resumes at a message checkpoint, as a whole prefill", st_m["how"] == "resumed at message checkpoint"
        and o_m == o_ref and not em.fake.bad, f"{st_m['how']}, equal {o_m == o_ref}, bad {em.fake.bad[:1]}")
    alt_b = [mm_msgs[0], {"role": "user", "content": [img(B), {"type": "text", "text": "question number 0"}]}] + alt[2:]
    o_mb, st_mb = em.chat({"messages": alt_b, "max_tokens": 12}, "cv-altb", None, False)
    o_refb, _ = make_().chat({"messages": alt_b, "max_tokens": 12}, "cv-refb", None, False)
    say("marks: another picture of the same size does not resume at the first one's checkpoints", not st_mb["how"].startswith("resumed")
        and o_mb == o_refb, st_mb["how"])
    keep_sw = serve.Engine.switch_to

    def sw_no_imgs(self, sess, at_checkpoint=False):
        keep_sw(self, sess, at_checkpoint)
        if isinstance(at_checkpoint, tuple):
            sess.imgs = []
            if self.vis is not None:
                self.vis.sync([])

    serve.Engine.switch_to = sw_no_imgs
    try:
        em2 = mark_make()
        converse_img(em2, 5, A)
        r = run(lambda: em2.chat({"messages": alt, "max_tokens": 12}, "cv-alt", None, False))
    finally:
        serve.Engine.switch_to = keep_sw
    caught("marks counter-example: the mark's images not restored (refused or wrong)", isinstance(r, Exception) or r[0] != o_ref or bool(em2.fake.bad),
           repr(r)[:120] if isinstance(r, Exception) else f"{r[1]['how']}, equal {r[0] == o_ref}")
    keep_bt = serve.Sessions.by_tokens

    def bt_no_mark_imgs(self, ids, among=None, imgs=()):
        from array import array
        best, at = keep_bt(self, ids, among, imgs)
        ids, n_best = array("i", ids), (len(best.hist) if best is not None and at is False else len(best.ckpt_ids) if at is True
                                         else len(at[0]) if isinstance(at, tuple) else -1)
        for s in self.items.values() if among is None else among:
            for mk in s.marks:
                n = len(mk[0])
                if n_best < n < len(ids) and ids[:n] == mk[0]:
                    best, n_best, at = s, n, mk
        return best, at

    serve.Sessions.by_tokens = bt_no_mark_imgs
    try:
        em3 = mark_make()
        converse_img(em3, 5, A)
        em3.chat({"messages": alt, "max_tokens": 12}, "cv-alt", None, False)
        r = run(lambda: em3.chat({"messages": alt_b, "max_tokens": 12}, "cv-altb", None, False))
    finally:
        serve.Sessions.by_tokens = keep_bt
    caught("marks counter-example: a mark matched without its images (the other picture resumes there: refused or wrong)",
           isinstance(r, Exception) or r[0] != o_refb or r[1]["how"].startswith("resumed"),
           repr(r)[:120] if isinstance(r, Exception) else f"{r[1]['how']}, equal {r[0] == o_refb}")

    # ---- pieces: a prefill in pieces stopped inside an image, another conversation between, then the next turn
    P0 = serve.Engine.PF_PROBE
    BIG = png(640, 480, 21)  # 30 x 40 patches merged: 300 placeholders

    def pc_msgs():
        # 900 characters, the image (300 placeholders from slot 907), 800 more: pieces of 512, 512, then a stop inside the image
        return [{"role": "user", "content": [{"type": "text", "text": "x" * 900}, img(BIG), {"type": "text", "text": "describe it " + "y" * 800}]}]

    def pieces_run(refeed=True):
        e = make_(16384)
        e.chunk_s = 1e-9  # pieces of PF_PROBE tokens
        if not refeed:  # counter-example: only the turn's new images fed (the held one left as the switch registered it)
            e.images_of(pc_msgs())  # makes e.vis
            real_feed = e.vis.feed

            def new_only(spans, imgs):
                new = [s for s in spans if s[0] >= e.pos()]
                if new:
                    real_feed(new, imgs)
            e.vis.feed = new_only
        k = [0]

        def gone_after_two():
            k[0] += 1
            return k[0] <= 2
        o1, s1 = e.chat({"messages": pc_msgs(), "max_tokens": 20}, "s", None, True, gone_after_two)
        e.chat({"messages": [{"role": "user", "content": "another conversation"}], "max_tokens": 6}, "other", None, True)
        m2 = pc_msgs() + [{"role": "assistant", "content": ""}, {"role": "user", "content": "Now say more."}]
        o2, s2 = e.chat({"messages": m2, "max_tokens": 20}, "s", None, True, lambda: True)
        return e, o1, s1, o2, s2, m2

    e, o1, s1, o2, s2, m2 = pieces_run()
    sess = e.store.get("s")
    seq = list(sess.hist)
    prompt2 = seq[:len(seq) - len(o2) - (len(sess.pending) - 1)]
    d = make_(16384)
    imgs_d = d.images_of(m2)
    spans_d = d.vis.spans(prompt2, imgs_d)
    img_slot = spans_d[0][0]
    od2, _ = d.turn(serve.Session("r"), prompt2, 20, spans=spans_d, imgs=imgs_d)
    say("pieces: stopped inside the image, the next turn feeds it again and answers as one prefill of the same tokens",
        s1.get("prefill_stopped") == 2 * P0 and img_slot < 2 * P0 < img_slot + 300 and o2 == od2 and s2["how"].startswith("resumed")
        and not e.fake.bad and not d.fake.bad,
        f"stopped at {s1.get('prefill_stopped')} (image {img_slot}..{img_slot + 299}), how {s2['how']}, equal {o2 == od2}")
    r = run(lambda: pieces_run(refeed=False))
    caught("pieces counter-example: only the new images fed (the engine refuses the held image's rows without features, or the answer differs)",
           isinstance(r, Exception) or r[3] != od2, repr(r)[:140] if isinstance(r, Exception) else f"equal {r[3] == od2}")

    # ---- slots: a conversation with an image saved to files, restored into another server
    import session_files

    sd = os.path.join(OUT, "slots")
    e1 = make_()
    q1 = [{"role": "user", "content": [img(A), {"type": "text", "text": "describe"}]}]
    a1, _ = e1.chat({"messages": q1, "max_tokens": 8}, "c1", None, True)
    q2 = q1 + [{"role": "assistant", "content": TS.FakeTok().decode([t for t in a1 if TS.BASE <= t < 2_000_000])},
               {"role": "user", "content": [img(C), {"type": "text", "text": "and this one"}]}]
    base_s = session_files.path_of(sd, "img1")
    session_files.save(e1, e1.store.get("c1"), base_s, {"messages": e1.store.get("c1").msgs})
    want2, _ = e1.chat({"messages": q2, "max_tokens": 8}, "c1", None, True)
    e2 = make_()
    _, s_r, why = session_files.load(e2, base_s, serve.Session, "c1")
    got2, st_r = e2.chat({"messages": q2, "max_tokens": 8}, "c1", None, True)
    say("slots: restored into another server, the conversation goes on as in the first", why is None and got2 == want2
        and st_r["how"] == "resumed" and not e2.fake.bad, f"{st_r['how']}, equal {got2 == want2}, imgs {s_r.imgs if s_r else None}")
    # a next question that does not start with all the tokens goes on from the saved checkpoint, its image with it; so does one whose
    # whole state was not read for want of memory
    q2x = q1 + [{"role": "assistant", "content": "another answer"}, q2[-1]]
    wantx, _ = make_().chat({"messages": q2x, "max_tokens": 8}, "n", None, True)
    rows = []
    for q_, want_, left in ((q2x, wantx, None), (q2, want2, 1), (q2x, wantx, 1)):
        e4 = make_()
        e4.mem_left = lambda: left  # noqa: B023
        _, s4, why4 = session_files.load(e4, base_s, serve.Session, "c1")
        got4, st4 = e4.chat({"messages": q_, "max_tokens": 8}, "c1", None, True)
        rows.append((got4 == want_, st4["how"], bool(s4.ckpt_imgs), bool(why4) == (left is not None), not e4.fake.bad))
    say("slots: restored, a next question goes on from the checkpoint and its image", all(x == (True, "resumed at checkpoint", True, True, True) for x in rows), rows)
    keep_load = session_files.load

    def load_no_imgs(*a, **k):
        data, s, w = keep_load(*a, **k)
        if s is not None:
            s.imgs = []
        return data, s, w

    session_files.load = load_no_imgs
    try:
        e3 = make_()
        session_files.load(e3, base_s, serve.Session, "c1")
        r = run(lambda: e3.chat({"messages": q2, "max_tokens": 8}, "c1", None, True))
    finally:
        session_files.load = keep_load
    caught("slots counter-example: restored without its images (refused, wrong, or not resumed: prefilled again)",
           isinstance(r, Exception) or r[0] != want2 or bool(e3.fake.bad) or r[1]["how"] != "resumed",
           repr(r)[:120] if isinstance(r, Exception) else f"{r[1]['how']}, equal {r[0] == want2}, bad {e3.fake.bad[:1]}")

    # ---- counts: /v1/messages/count_tokens and /tokenize
    ant_q = {"model": "m", "max_tokens": 1, "messages": ant}
    h = TS.Http(make_())
    try:
        cc, bc = h.post("/v1/messages/count_tokens", ant_q)
        cm, bm = h.post("/v1/messages", ant_q)
        ct, bt = h.post("/tokenize", {"messages": q})
        cq, bq = h.post("/v1/chat/completions", {"messages": q, "max_tokens": 1})
    finally:
        h.close()
    n_prompt = bm.get("usage", {}).get("input_tokens", 0) + bm.get("usage", {}).get("cache_read_input_tokens", 0)
    say("counts: count_tokens = the prompt /v1/messages prefilled (an image: its placeholders)", cc == 200 and cm == 200
        and bc.get("input_tokens") == n_prompt, f"{bc} vs {n_prompt}")
    say("counts: /tokenize of messages = the chat prompt", ct == 200 and cq == 200 and bt.get("count") == bq["usage"]["prompt_tokens"]
        and bt["tokens"].count(IMG_ID) == grid[1] * grid[2] // 4, f"{bt.get('count')} vs {bq.get('usage', {}).get('prompt_tokens')}")
    one_pad = len(FakeTokV().encode(E0.enc(serve.from_anthropic(ant_q, True)[0], "chat")))
    caught("counts counter-example: the template's text alone (one pad an image) is not the prompt", one_pad != n_prompt, f"{one_pad} vs {n_prompt}")

    # ---- responses: input_image
    h = TS.Http(make_())
    try:
        cr, br = h.post("/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": url(A)},
                                                                                {"type": "input_text", "text": "describe"}]}], "max_output_tokens": 8})
    finally:
        h.close()
    h = TS.Http(make_())
    try:
        cq2, bq2 = h.post("/v1/chat/completions", {"messages": q, "max_tokens": 8})
    finally:
        h.close()
    rtext = "".join(p.get("text", "") for it in br.get("output", []) if it.get("type") == "message" for p in it.get("content", []))
    say("responses: input_image answers as the chat request with the same picture", cr == 200 and cq2 == 200
        and rtext == bq2["choices"][0]["message"]["content"], f"{cr} {rtext[:30]!r} / {bq2.get('choices', [{}])[0].get('message', {}).get('content', '')[:30]!r}")

    # ---- --parallel 2: a request with an image is a 400; a text one answers; a restored image conversation is a 400
    import test_serve_conc as TC
    import serve_conc

    ec = TC.make_conc(CK, 2)
    ec.tok = serve_conc.LockedTok(FakeTokV())
    serve.Handler.slot_dir = sd
    srv = TC.Server(ec)
    try:
        cp1, bp1 = TC.http(srv.port, "/v1/chat/completions", {"messages": q, "max_tokens": 4})
        cp2, bp2 = TC.http(srv.port, "/v1/messages", {"model": "m", "max_tokens": 4, "messages": ant})
        cp3, _ = TC.http(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "text only"}], "max_tokens": 4})
        cp4, _ = TC.http(srv.port, "/slots/c1?action=restore", {"filename": "img1"})
        cp5, bp5 = TC.http(srv.port, "/v1/chat/completions", {"messages": q2, "max_tokens": 4, "conversation_id": "c1"})
    finally:
        srv.close()
        serve.Handler.slot_dir = None
    say("parallel: an image request is a 400 naming --parallel (chat and messages), no vision call; text answers",
        cp1 == 400 and b"--parallel 2" in bp1 and cp2 == 400 and b"--parallel 2" in bp2 and cp3 == 200 and ec.vis is None
        and not getattr(ec.fake, "vcalls", 0), f"{cp1} {bp1[:120]!r}; {cp2}; text {cp3}")
    held = serve.Session("z")
    held.imgs = [(3, 4, "k", (1, 4, 4))]
    r = run(lambda: ec.switch_to(held))
    held.imgs, held.ckpt_imgs = [], held.imgs  # (only its checkpoint restored)
    r2 = run(lambda: ec.switch_to(held))
    say("parallel: a restored image conversation is a 400 (its next request; and a session holding images is never bound to a slot)",
        cp4 == 200 and cp5 == 400 and b"--parallel 2" in bp5 and isinstance(r, ValueError) and "holds images" in str(r) == str(r2),
        f"{cp4} {cp5} {bp5[:100]!r}; {r!r}"[:300])

    # ---- text-only: no "images" key, no vision call on the endpoints
    e = make_()
    h = TS.Http(e)
    try:
        codes = [h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})[0],
                 h.post("/v1/messages", {"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]})[0],
                 h.post("/v1/responses", {"input": "hi", "max_output_tokens": 4})[0],
                 h.post("/v1/messages/count_tokens", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})[0],
                 h.post("/tokenize", {"messages": [{"role": "user", "content": "hi"}]})[0]]
    finally:
        h.close()
    _, st_t = chat(e, [{"role": "user", "content": "plain"}])
    say("text-only: every endpoint 200, no vision call, no images key", codes == [200] * 5 and e.fake.vcalls == 0 and e.vis is None
        and "images" not in st_t, f"{codes}, {e.fake.vcalls} calls")

    # ---- a qwen4_exp checkpoint without its vision part: an image request is a 400 that says so
    NV = os.path.join(OUT, "ckpt-novision")
    os.makedirs(NV)
    open(os.path.join(NV, "config.json"), "w").write(json.dumps({"model_type": "qwen4_exp"}))
    open(os.path.join(NV, "chat_template.jinja"), "w").write(open(os.path.join(CK, "chat_template.jinja")).read())
    keep_ck = serve.CKPT
    try:
        env = make(NV)
        r = run(lambda: chat(env, q))
    finally:
        serve.CKPT = keep_ck
    say("a checkpoint without its vision part: an image request is a 400 naming what it lacks, no vision call",
        isinstance(r, ValueError) and "no vision part" in str(r) and "preprocessor_config.json" in str(r) and env.fake.vcalls == 0, repr(r)[:160])

    # ---- a data URL without its comma: a 400
    e = make_()
    h = TS.Http(e)
    try:
        c1, b1 = h.post("/v1/chat/completions", {"messages": q, "max_tokens": 4, "conversation_id": "keep"})
        bad_q = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64"}}, {"type": "text", "text": "x"}]}]
        c2, b2 = h.post("/v1/chat/completions", {"messages": bad_q, "max_tokens": 4, "conversation_id": "keep"})
    finally:
        h.close()
    say("data URL without its comma: a 400 that says so (not a 500)", c1 == 200 and c2 == 400 and "without its base64 part" in json.dumps(b2),
        f"{c1} {c2} {json.dumps(b2)[:140]}")

    # ---- tool results with images: every form the endpoints take, against the template and one another
    import responses_api

    TOOLS1 = [{"type": "function", "function": {"name": "shot", "description": "a screenshot", "parameters": {"type": "object", "properties": {"page": {"type": "string"}}}}}]

    def call(i, name="shot"):
        return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps({"page": f"p{i}"})}}

    def asked(*calls_):
        return [{"role": "user", "content": "Look at the pages and tell me what they show."}, {"role": "assistant", "content": "", "tool_calls": list(calls_)}]

    def tool(i, content):
        return {"role": "tool", "tool_call_id": f"c{i}", "content": content}

    PIC = {k: png(48 + 8 * k, 40, 50 + k) for k in range(8)}
    SEE = "(see attached image)"
    ATT = {"type": "text", "text": "Attached image(s) from tool result:"}
    FORMS_T = {  # name: OpenAI-style messages (what the chat path renders)
        "a one image": asked(call(1)) + [tool(1, [img(PIC[0])])],
        "a two images": asked(call(1)) + [tool(1, [img(PIC[0]), img(PIC[1])])],
        "a image then text": asked(call(1)) + [tool(1, [img(PIC[0]), {"type": "text", "text": "the orders page"}])],
        "a text then image": asked(call(1)) + [tool(1, [{"type": "text", "text": "the orders page"}, img(PIC[0])])],
        "a two results each an image": asked(call(1), call(2)) + [tool(1, [img(PIC[0])]), tool(2, [{"type": "text", "text": "two"}, img(PIC[1])])],
        "b one image (a user message after the result)": asked(call(1)) + [tool(1, SEE), {"role": "user", "content": [ATT, img(PIC[0])]}],
        "b two calls, six images (a user message after the results)": asked(call(1), call(2)) + [
            tool(1, SEE), tool(2, "two pages\n" + SEE), {"role": "user", "content": [ATT] + [img(PIC[k]) for k in range(6)]}],
        "a then a user image": asked(call(1)) + [tool(1, [img(PIC[0])]), {"role": "assistant", "content": "It shows orders."},
                                                 {"role": "user", "content": [img(PIC[2]), {"type": "text", "text": "and this one?"}]}],
    }
    resp_input = [{"type": "message", "role": "user", "content": "Look at the pages and tell me what they show."},
                  {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": json.dumps({"page": "p1"})},
                  {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": url(PIC[0])},
                                                                              {"type": "input_text", "text": "the orders page"}]}]
    FORMS_T["c Responses function_call_output"] = responses_api.to_messages(resp_input)
    ant_t = {"messages": [{"role": "user", "content": "Look at the pages and tell me what they show."},
                          {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "shot", "input": {"page": "p1"}},
                                                            {"type": "tool_use", "id": "c2", "name": "shot", "input": {"page": "p2"}}]},
                          {"role": "user", "content": [
                              {"type": "tool_result", "tool_use_id": "c2", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(PIC[1])}}]},
                              {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "one"},
                                                                                       {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(PIC[0])}}]}]}]}
    FORMS_T["d Anthropic tool_result, results out of order"] = serve.from_anthropic(ant_t, True)[0]

    def official(msgs, think):
        m2 = [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.loads(c["function"]["arguments"]))) for c in m["tool_calls"]])
              if m.get("tool_calls") else m for m in msgs]
        return T.render(messages=m2, tools=[t["function"] for t in TOOLS1], add_generation_prompt=True, **({} if think == "thinking" else {"enable_thinking": False}))

    def ours(msgs, think):
        return E0.enc([{"role": "system", "content": "", "tools": [t["function"] for t in TOOLS1]}] + msgs, think)

    bad = [(n, t) for n, ms in FORMS_T.items() for t in ("chat", "thinking") if ours(ms, t) != official(ms, t)]
    say(f"tools+images: {len(FORMS_T)} forms x 2 thinking modes render as the template", not bad, bad[:3])
    G = E0.E.chat.enc.__globals__  # chat.py's module namespace
    real_rc = G["render_content"]
    G["render_content"] = lambda c, system=False: real_rc([x for x in c if not VMOD.is_image(x)] if isinstance(c, list) else c, system)
    try:
        bad_cx = [n for n, ms in FORMS_T.items() if ours(ms, "chat") != official(ms, "chat")]
    finally:
        G["render_content"] = real_rc
    caught("tools+images counter-example: images left out of the rendered content (every form then differs)", len(bad_cx) == len(FORMS_T), bad_cx)
    two_calls = "b two calls, six images (a user message after the results)"
    txt = ours(FORMS_T[two_calls], "chat")
    seg = txt[txt.index("<|im_start|>user\n<tool_response>"):]
    say("tools+images: the tool results in one user turn, then the user turn with the six images",
        seg.count("<tool_response>") == 2 and seg.count("<|im_start|>user") == 2 and seg.count("<|image_pad|>") == 6
        and seg.index("</tool_response><|im_end|>\n<|im_start|>user\nAttached image(s) from tool result:<|vision_start|>") > 0, seg[:200].replace("\n", "\\n"))
    d_ids = [m.get("tool_call_id") for m in FORMS_T["d Anthropic tool_result, results out of order"] if m["role"] == "tool"]
    say("tools+images: Anthropic results given out of order go in the calls' order (c1, c2): the images too", d_ids == ["c1", "c2"], d_ids)

    def engine_out(msgs, think="chat", n=8):
        e = make_()
        o, st = e.chat({"messages": msgs, "tools": TOOLS1, "max_tokens": n, "thinking_mode": think}, f"t-{os.urandom(4).hex()}", None, False)
        return e, o, st

    res_t = {n: engine_out(ms) for n, ms in FORMS_T.items()}
    n_img = {n: sum(1 for m in ms for it in (m["content"] if isinstance(m["content"], list) else []) if VMOD.is_image(it)) for n, ms in FORMS_T.items()}
    bad = [(n, st.get("images"), n_img[n], e.fake.bad[:1]) for n, (e, o, st) in res_t.items() if e.fake.bad or st.get("images") != n_img[n]]
    say("tools+images: every form end to end: each image registered and fed in its place", not bad, bad[:3])
    oa = res_t["a image then text"][1]
    oc = res_t["c Responses function_call_output"][1]
    say("tools+images: the Responses form = the OpenAI tool message with the same picture and text", oa == oc, f"{oa[:4]} {oc[:4]}")

    def form_errors(src_bytes):
        """the 400 of a bad picture in a tool message, and in a user message: (tool's, user's)"""
        t = run(lambda: engine_out(asked(call(1)) + [tool(1, [img(src_bytes)])]))
        u = run(lambda: engine_out([{"role": "user", "content": [img(src_bytes), {"type": "text", "text": "x"}]}]))
        return t, u

    bad = []
    for name, data in [("not an image", b"text, not a picture" * 9), ("animated GIF", gif_frames(2, 64, 64)),
                       ("over the free memory", png_solid(4097, 4096)), ("frame outside its canvas", gif_outside(16, 16, 64, 64, 10, 0))]:
        keep_av = VMOD.VM.AVAILABLE
        if name == "over the free memory":  # vision_mem's judgement: 1 GiB available, less than its margin alone
            VMOD.VM.AVAILABLE = lambda: 1 << 30
        try:
            t, u = form_errors(data)
        finally:
            VMOD.VM.AVAILABLE = keep_av
        if not (isinstance(t, ValueError) and isinstance(u, ValueError) and str(t) == str(u)):
            bad.append((name, repr(t)[:80], repr(u)[:80]))
    say("tools+images: a picture refused in a tool message is refused with the user message's words (4 kinds)", not bad, bad[:2])
    # the next request of the conversation goes on from the kept session (the tool turn's images among the cached tokens)
    base = FORMS_T["b one image (a user message after the result)"]
    e = make_()
    o1, st1 = e.chat({"messages": base, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "pi", None, True)
    ans = TS.FakeTok().decode([t for t in o1 if t >= TS.BASE])
    nxt = base + [{"role": "assistant", "content": "", "tool_calls": [call(3)]}, tool(3, SEE), {"role": "user", "content": [ATT, img(PIC[3])]}]
    enc0, k0 = e.fake.encodes, len(e.fake.prefills)
    req2 = base + [{"role": "assistant", "content": ans}] + nxt[len(base):]
    o2, st2 = e.chat({"messages": req2, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "pi", None, True)
    fed = sum(len(p) for p in e.fake.prefills[k0:])
    full2 = len(e.tok.encode(e.enc(serve.Engine.with_tools(req2, [t["function"] for t in TOOLS1])[0], "chat")))
    e_b = make_()  # the same two requests on another engine: the resumed answer is the session's, not chance
    e_b.chat({"messages": base, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "pi", None, True)
    o2b, _ = e_b.chat({"messages": req2, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "pi", None, True)
    say("tools+images: the next request (the history's image sent again) goes on from the session: only the new turn fed, the old "
        "image not encoded again, every image row with its features", st2["how"].startswith("resumed") and fed < full2 // 2 and e.fake.encodes - enc0 == 1
        and not e.fake.bad and o2 == o2b, f"{st2['how']}; fed {fed} of {full2}; encodes {e.fake.encodes - enc0}; same on another engine {o2 == o2b}")
    # the same with other lead-ins before the images (a numbered one, a request to analyze them, none): resumed the same way
    bad = []
    for lead in ([{"type": "text", "text": "Image(s) from tool result #1 (shot):"}],
                 [{"type": "text", "text": "Here are the images from the tool results above. Please analyze them."}], []):
        b2 = asked(call(1)) + [tool(1, ""), {"role": "user", "content": lead + [img(PIC[0])]}]
        ex = make_()
        r1, _ = ex.chat({"messages": b2, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "g", None, True)
        a2 = TS.FakeTok().decode([t for t in r1 if t >= TS.BASE])
        n2 = b2 + [{"role": "assistant", "content": a2}, {"role": "user", "content": lead + [img(PIC[3])]}]
        e0 = ex.fake.encodes
        _, s2 = ex.chat({"messages": n2, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "g", None, True)
        if not s2["how"].startswith("resumed") or ex.fake.encodes - e0 != 1 or ex.fake.bad:
            bad.append((lead[:1], s2["how"], ex.fake.encodes - e0))
    say("tools+images: other lead-ins before the images (numbered, a request, none): the next request resumed, the old image not encoded again", not bad, bad)
    # the history's old image dropped (as a client that keeps only the last results' images): the prefix changes in its middle
    dropped = [base[0], base[1], tool(1, SEE), {"role": "user", "content": [ATT]}, {"role": "assistant", "content": ans}] + nxt[len(base):]
    o3, st3 = e.chat({"messages": dropped, "tools": TOOLS1, "max_tokens": 8, "thinking_mode": "chat"}, "pi", None, True)
    _, o3f, _ = engine_out(dropped)
    say("tools+images: the old image taken out of the history (the prefix changes in its middle): not resumed past it, the answer a fresh run's",
        o3 == o3f and not e.fake.bad and len(e.fake.mm) == 1, f"{st3['how']}; equal {o3 == o3f}; images in the engine {len(e.fake.mm)}")
    # over HTTP: streamed with usage, store false; eight 1.5 MB-of-base64 pictures in one request
    from PIL import Image

    big = io.BytesIO()
    Image.fromarray(np.random.default_rng(9).integers(0, 256, (900, 1300, 3), dtype=np.uint8)).save(big, "JPEG", quality=92)
    bigj = big.getvalue()
    e = make_(16384)
    h = TS.Http(e)
    try:
        body = {"messages": FORMS_T[two_calls], "tools": TOOLS1, "max_tokens": 6, "stream": True,
                "stream_options": {"include_usage": True}, "store": False}
        cs, evs, _ = h.stream(body)
        eight = asked(call(1)) + [tool(1, SEE), {"role": "user", "content": [ATT] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(bigj)}}] * 8}]
        t0 = time.monotonic()
        c8, b8 = h.post("/v1/chat/completions", {"messages": eight, "tools": TOOLS1, "max_tokens": 4})
        dt8 = time.monotonic() - t0
    finally:
        h.close()
    usage = [x for x in evs if isinstance(x, dict) and x.get("usage")] if cs == 200 else []
    size8 = len(json.dumps({"messages": eight}))
    say("tools+images: a streamed request with six images (include_usage, store false): 200 and a usage chunk", cs == 200 and usage, f"{cs}")
    say(f"tools+images: eight JPEGs of {len(b64(bigj)) / 1e6:.2f} MB of base64 in one request ({size8 / 2**20:.1f} MiB of the 64 MiB): 200",
        c8 == 200, f"{c8}; {dt8:.1f} s on the stand-in decoder; {json.dumps(b8)[:100] if c8 != 200 else ''}")
    backends(make_, chat, img)
    print(f"test_vision_serve: {RES['fail']} failed, {RES['uncaught']} counter-examples not caught")
    sys.exit(1 if RES["fail"] or RES["uncaught"] else 0)


def pil_expected(data, cfg):
    """the pil backend's BF16 bits worked out here: Pillow's decode and BICUBIC resize, each value (x / 255 - 0.5) / 0.5, and
    each patch's row put together pixel by pixel ((merged row, merged col, row in it, col in it) patches; C, T, P, P values)"""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    nh, nw = VMOD.VP.smart_resize(im.height, im.width, cfg.patch * cfg.merge, cfg.min_px, cfg.max_px)
    px = np.asarray(im.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.uint8)
    v = ((px.astype(np.float64) * (1 / 255)).astype(np.float32) - np.float32(0.5)) / np.float32(0.5)
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    gh, gw = nh // P, nw // P
    rows = []
    for br in range(gh // M):
        for bc in range(gw // M):
            for mr in range(M):
                for mc in range(M):
                    r, c = br * M + mr, bc * M + mc
                    blk = v[r * P:(r + 1) * P, c * P:(c + 1) * P, :].transpose(2, 0, 1)  # C, P, P
                    rows.append(np.stack([blk] * T, axis=1).reshape(-1))
    return VMOD.VP.bf16_bits(np.stack(rows), np), (1, gh, gw)


def blocked(names):
    """sys.modules entries set to None (an import of them raises ImportError) and vision_pre's libraries forgotten; a restore function"""
    saved = {k: sys.modules.get(k) for k in names}
    for k in names:
        sys.modules[k] = None
    VMOD.VP._LIBS = None

    def back():
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        VMOD.VP._LIBS = None
    return back


def backends(make_, chat, img):
    """STBL_IMAGE_BACKEND (the backends section of the docstring)"""
    VP = VMOD.VP
    env0 = os.environ.get("STBL_IMAGE_BACKEND")
    stand = VP.load, VP.patches, VP.libs
    pic = png(90, 40, 21)
    q = [{"role": "user", "content": [img(pic), {"type": "text", "text": "describe"}]}]

    def use(b):
        if b is None:
            os.environ.pop("STBL_IMAGE_BACKEND", None)
        else:
            os.environ["STBL_IMAGE_BACKEND"] = b
        VP._LIBS = None

    try:
        VP.load, VP.patches, VP.libs = REAL["load"], REAL["patches"], REAL["libs"]
        use("pil")
        e = make_()
        o, st = chat(e, q)
        got = e.vis.prepare([url(pic)])[0]
        want, wgrid = pil_expected(pic, e.vis.cfg)
        say("backends: pil (the real vision_pre, Pillow and NumPy) through a request: one image, the BF16 pixel values worked out here",
            st["images"] == 1 and got.grid == wgrid and got.patches.shape == want.shape and np.array_equal(got.patches, want) and not e.fake.bad,
            f"grid {got.grid} / {wgrid}; {got.patches.shape}; differing {int(np.sum(got.patches != want)) if got.patches.shape == want.shape else '-'}")
        real_pv = VP.pixel_values_pil

        def swapped(img_, cfg):  # counter-example: the two merge axes swapped in the patch order
            x, g = real_pv(img_, cfg)
            M = cfg.merge
            n = x.shape[0] // (M * M)
            return x.reshape(n, M, M, -1).transpose(0, 2, 1, 3).reshape(x.shape), g
        VP.pixel_values_pil = swapped
        try:
            e2 = make_()
            chat(e2, q)
            bad = e2.vis.prepare([url(pic)])[0].patches
        finally:
            VP.pixel_values_pil = real_pv
        caught("backends counter-example: the merge axes swapped in the pil patch order", not np.array_equal(bad, want))
        use(None)
        e = make_()
        o_tv, st_tv = chat(e, q)
        g_tv = e.vis.prepare([url(pic)])[0]
        say("backends: torchvision (the default; Pillow and NumPy, no torch) through a request: one image, the grid the pil one's",
            st_tv["images"] == 1 and g_tv.grid == wgrid and g_tv.patches.dtype == np.uint16 and not e.fake.bad and "torch" not in sys.modules,
            f"{g_tv.grid}, torch imported {'torch' in sys.modules}")
        for b, names, want_t, cmd in ((None, ("PIL", "PIL.Image", "PIL.ImageOps"), "images need Pillow", "-m pip install -e '.[qwen-images]'"),
                                      ("pil", ("PIL", "PIL.Image", "PIL.ImageOps"), "images need Pillow", "-m pip install -e '.[qwen-images]'")):
            back = blocked(names)
            try:
                use(b)
                r = run(lambda: chat(make_(), q))
                t = run(lambda: chat(make_(), [{"role": "user", "content": "plain text"}]))
            finally:
                back()
            say(f"backends: {b or 'torchvision (the default)'} without its libraries: a 400 naming them and the command that installs them "
                "(the model's dependency group); text answers", isinstance(r, ValueError) and str(r).startswith(want_t) and cmd in str(r)
                and isinstance(t, tuple), f"{r!r}"[:200])
        use("cuda")
        r = run(lambda: chat(make_(), q))
        say("backends: another STBL_IMAGE_BACKEND value: a 400 naming the variable", isinstance(r, ValueError) and "STBL_IMAGE_BACKEND" in str(r), repr(r)[:160])
        # a source prepared on one backend is decoded again on the other (stand-ins counting the loads)
        VP.load, VP.patches, VP.libs = stand
        loads = []
        VP.load = lambda s, m=None: loads.append(VP.backend()) or stand[0](s, m)
        e = make_()
        use("pil")
        chat(e, q)
        use("torchvision")
        e.vis.prepare([url(pic)])
        e.vis.prepare([url(pic)])
        say("backends: a source prepared on pil is decoded again on torchvision (then kept)", loads == ["pil", "torchvision"], loads)
    finally:
        VP.load, VP.patches, VP.libs = stand
        use(env0)


if __name__ == "__main__":
    main()
