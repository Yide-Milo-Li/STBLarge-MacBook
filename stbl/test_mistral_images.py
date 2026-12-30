# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""NemoChonk-Nano-95B-A7B-Preview's images without a GPU or weights: models/mistral_large5/vision_pre.py, chat.py's image parts and
vision_serve.py through serve.py on test_serve's stand-in library.
  pixels     vision_pre's BF16 pixel values and token grid = the official ones (testdata/NemoChonk-Nano-95B-A7B-Preview/
             image_ref.json, written by scripts/gen_mistral_image_fixtures.py with Mistral's vLLM fork: vLLM's Pillow loader,
             mistral_common's ImageEncoder with OpenCV, the cast to BF16), bit for bit, on images from 1 x 1 to 4000 x 30 and
             3080 x 3080, extreme aspect ratios, modes RGB, RGBA, LA, L, P, 1, I;16, CMYK, PNG, JPEG, GIF and WebP, transparency,
             the eight EXIF orientations
  official   with --official PYTHON (a Python with the fork's vllm, mistral_common, torch, Pillow and OpenCV) and the checkpoint's
             tekken.json: many more images made here (--n, seeded) against the fork's own code, run by that Python
  before     the checks before decoding (the formats taken, the size and pixel limits, one frame, the source rules) and the
             missing libraries' words; STBL_IMAGE_BACKEND's two names give the same pixels, another value is refused
  roles      chat.py: images in a user's and a tool's message, refused in a system and an assistant message, in [IMG] order
  serve      an image request end to end on a stand-in checkpoint (params.json, a stand-in tekken.json with the image tokens, an
             index with the tower's tensors) and a stand-in tower (FakeLibM: stbl_mv_*, the image set as the engine keeps it):
             the layout, one set entry an image row ([IMG_BREAK] and [IMG_END] keep their token), the tower given the official
             pixels, the request's limits (formats, sizes, the pixels of a request together, roles) as 400s, the other endpoints'
             image forms, a follow-up that resumes, the tower closed at the end, a text request without any vision call, a
             checkpoint without its vision part or its images_checked mark refused
The chat ids with images against mistral_common are test_mistral_chat.py's (chat_ids.json's img_* cases).
usage: test_mistral_images.py [--official PYTHON --tekken TEKKEN_JSON [--n N]]"""
import argparse
import base64
import contextlib
import ctypes
import hashlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "testdata", "NemoChonk-Nano-95B-A7B-Preview")
T = "mistral_large5"
RESULTS = {"fail": 0, "skip": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
    RESULTS["fail"] += not ok


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VP = _load("test_mistral_vision_pre", os.path.join(HERE, "models", T, "vision_pre.py"))
CHAT = _load("test_mistral_chat_mod", os.path.join(HERE, "models", T, "chat.py"))
GEN = _load("gen_mistral_image_fixtures", os.path.join(HERE, os.pardir, "scripts", "gen_mistral_image_fixtures.py"))
REF = json.load(open(os.path.join(DATA, "image_ref.json")))
SPECIAL = {"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13}  # tekken.json's ids (chat_ids.json "special")
CFG = VP.Config(REF["image"], SPECIAL)


def have_libs():
    try:
        VP.libs()
        return True
    except ValueError as e:
        print(f"image libraries: {e}")
        return False


def url(data, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def ours(data):
    """vision_pre on an image's bytes: {grid, bf16_sha256, n_tokens, tokens_sha256} or {error}"""
    try:
        px, g = VP.pixels(VP.load(url(data)), CFG)
    except ValueError as e:
        return {"error": str(e)}
    lay = VP.layout(g, CFG)
    return {"grid": list(g), "bf16_sha256": hashlib.sha256(px.tobytes()).hexdigest(), "n_tokens": len(lay),
            "tokens_sha256": hashlib.sha256(json.dumps(lay).encode()).hexdigest(), "shape": list(px.shape)}


def same(mine, off):
    if "error" in off or "error" in mine:
        return ("error" in off) == ("error" in mine)
    return all(mine[k] == off[k] for k in ("grid", "bf16_sha256", "n_tokens", "tokens_sha256", "shape"))


# ---------------------------------------------------------------- the fixture
def check_fixture():
    rows, bad, skipped = 0, [], []
    for c in REF["cases"]:
        data = base64.b64decode(c["b64"]) if "b64" in c else GEN.make(c["spec"])
        if GEN.lossy(c["spec"]) and "b64" not in c and hashlib.sha256(data).hexdigest() != c["bytes_sha256"]:
            skipped.append(c["spec"])  # a large lossy image this Pillow encodes otherwise: other pixels, not comparable
            continue
        rows += 1
        m = ours(data)
        if not same(m, c):
            bad.append(f"{c['spec']}: {m.get('grid', m.get('error'))} vs {c.get('grid', c.get('error'))}")
    RESULTS["skip"] += len(skipped)
    say("pixels: vision_pre = the official BF16 pixel values, grid and token layout (image_ref.json)", not bad,
        f"{rows} images bit for bit" + (f", {len(skipped)} large lossy ones skipped (this Pillow's encoder writes other bytes)"
                                        if skipped else "") + ("; " + "; ".join(bad[:3]) if bad else ""))
    sizes = {(c["spec"]["w"], c["spec"]["h"]) for c in REF["cases"]}
    say("pixels: sizes from 1 x 1 past 1540 a side, ratios to 4000:30", (1, 1) in sizes and (3080, 3080) in sizes and (4000, 30) in sizes
        and (30, 4001) in sizes, f"{len(sizes)} sizes")
    modes = {(c["spec"]["fmt"], c["spec"]["mode"]) for c in REF["cases"]}
    say("pixels: formats and modes", {f for f, _ in modes} == {"PNG", "JPEG", "GIF", "WEBP"}
        and {"RGB", "RGBA", "LA", "L", "P", "1", "I;16", "CMYK"} <= {m for _, m in modes}, f"{sorted(modes)}")
    say("pixels: EXIF orientations 1-8 turn the grid as the official loader does",
        sorted(c["spec"]["exif"] for c in REF["cases"] if c["spec"].get("exif") and c["spec"]["fmt"] == "PNG" and c["spec"]["w"] == 90)
        == list(range(1, 9)) and all(c["grid"] == ([4, 2] if c["spec"]["exif"] >= 5 else [2, 4]) for c in REF["cases"]
                                     if c["spec"].get("exif") and c["spec"]["w"] == 90))


# ---------------------------------------------------------------- the official code, run by another Python
def random_specs(n, seed):
    r = random.Random(seed)
    sides = [1, 2, 3, 13, 27, 28, 29, 55, 56, 57, 100, 333, 768, 1000, 1539, 1540, 1541, 1600, 2047, 2310, 3080, 3081, 4100]
    out = []
    for k in range(n):
        fmt = r.choice(["PNG", "PNG", "JPEG", "WEBP", "GIF"])
        mode = r.choice({"PNG": ["RGB", "RGBA", "LA", "L", "P", "1", "I;16"], "JPEG": ["RGB", "L", "CMYK"], "WEBP": ["RGB", "RGBA"],
                         "GIF": ["P", "L"]}[fmt])
        w, h = r.choice(sides), r.choice(sides)
        if r.random() < 0.5:
            w, h = r.randint(1, 2400), r.randint(1, 2400)
        if w * h > 6_000_000:
            h = max(1, 6_000_000 // w)
        s = {"fmt": fmt, "mode": mode, "w": w, "h": h, "seed": seed * 1000 + k}
        if fmt in ("PNG", "JPEG") and r.random() < 0.3:
            s["exif"] = r.randint(1, 8)
        if fmt in ("PNG", "GIF") and mode in ("P", "L") and r.random() < 0.3:
            s["trns"] = r.randint(0, 255)
        if fmt == "WEBP" and r.random() < 0.3:
            s.update(lossless=False, quality=r.randint(50, 95))
        if fmt == "JPEG":
            s["quality"] = r.randint(60, 98)
        out.append(s)
    return out


def check_official(py, tekken, n, seed):
    work = tempfile.mkdtemp(prefix="stbl-test-mistral-images-")
    specs, files = random_specs(n, seed), []
    for k, s in enumerate(specs):
        p = os.path.join(work, f"{k:04d}.{s['fmt'].lower()}")
        with open(p, "wb") as f:
            f.write(GEN.make(s))
        files.append(p)
    gen = os.path.join(HERE, os.pardir, "scripts", "gen_mistral_image_fixtures.py")
    r = subprocess.run([py, gen, tekken, "--check", *files], capture_output=True, text=True, env={**os.environ, "VLLM_PLUGINS": ""})
    got = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode or len(got) != len(files):
        say("official: the fork's code ran", False, (r.stderr or r.stdout).strip().splitlines()[-1:])
        return
    bad, errs = [], 0
    for s, p, off in zip(specs, files, got):
        m = ours(open(p, "rb").read())
        errs += "error" in off
        if not same(m, off):
            bad.append(f"{s}: {m.get('grid', m.get('error'))} vs {off.get('grid', off.get('error'))}")
    say(f"official: vision_pre = the fork's code on {n} generated images (seed {seed}), bit for bit", not bad,
        f"{n - errs} compared, {errs} refused by both" + ("; " + "; ".join(bad[:3]) if bad else ""))


# ---------------------------------------------------------------- before decoding
def png_header(w, h):
    def chunk(t, d):
        return len(d).to_bytes(4, "big") + t + d + zlib.crc32(t + d).to_bytes(4, "big")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])) + \
        chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")


def animated_gif():
    from PIL import Image
    fr = [Image.new("RGB", (8, 8), (80 * k, 255 - 80 * k, 7)) for k in range(3)]
    b = io.BytesIO()
    fr[0].save(b, "GIF", save_all=True, append_images=fr[1:])
    return b.getvalue()


def other_format(fmt):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(b, fmt)
    return b.getvalue()


def check_before():
    ok_png = GEN.make({"fmt": "PNG", "mode": "RGB", "w": 30, "h": 20, "seed": 1})
    cases = [("http URL", "https://example.com/a.png", "fetches no URL"), ("a data URL of text", "data:text/plain;base64,aGk=", "only data:image"),
             ("no base64", "data:image/png;base64,", "without its base64"), ("not base64", "data:image/png;base64,abc", "not base64"),
             ("empty", "", "empty"), ("BMP", url(other_format("BMP")), "not a PNG, JPEG, GIF or WebP"),
             ("TIFF", url(other_format("TIFF")), "not a PNG, JPEG, GIF or WebP"),
             ("over the pixel bound", url(png_header(20000, 20000)), "over the 178956970"),
             ("animated GIF", url(animated_gif()), "it has 3 frames; animated images are not taken"), ("cut PNG", url(ok_png[:60]), "cannot decode")]
    bad = []
    for name, src, words in cases:
        try:
            VP.load(src)
            bad.append(f"{name}: taken")
        except ValueError as e:
            if words not in str(e):
                bad.append(f"{name}: {e}")
    say("before: each refused with its reason before decoding (formats, sources, pixels, frames)", not bad, "; ".join(bad) or f"{len(cases)} sources")
    try:
        VP.check_b64(VP.MAX_B64 + 1)
        r = "taken"
    except ValueError as e:
        r = str(e)
    say("before: base64 over MAX_B64 refused", "over the" in r, r)
    keep = os.environ.get("STBL_IMAGE_BACKEND")
    try:
        got = {}
        for b in ("torchvision", "pil"):
            os.environ["STBL_IMAGE_BACKEND"] = b
            got[b] = VP.pixels(VP.load(url(ok_png)), CFG)[0].tobytes()
        os.environ["STBL_IMAGE_BACKEND"] = "cv2"
        try:
            VP.backend()
            r = "taken"
        except ValueError as e:
            r = str(e)
    finally:
        os.environ.pop("STBL_IMAGE_BACKEND", None)
        if keep is not None:
            os.environ["STBL_IMAGE_BACKEND"] = keep
    say("before: STBL_IMAGE_BACKEND's two names give the same pixels (one official path); another value refused",
        got["torchvision"] == got["pil"] and "STBL_IMAGE_BACKEND" in r, r)
    keep_libs, keep_cv2 = VP._LIBS, sys.modules.get("cv2")
    VP._LIBS, sys.modules["cv2"] = None, None
    try:
        VP.libs()
        r = "imported"
    except ValueError as e:
        r = str(e)
    finally:
        VP._LIBS = keep_libs
        if keep_cv2 is None:
            sys.modules.pop("cv2", None)
        else:
            sys.modules["cv2"] = keep_cv2
    say("before: OpenCV missing -> a message naming it and the mistral-images group", "opencv-python-headless" in r and "mistral-images" in r, r)
    w, h, rw, rh, n = VP.picture(ok_png, CFG)
    say("before: the terminal's line (picture): sizes and image ids before decoding", (w, h, rw, rh, n) == (30, 20, 56, 28, 3), f"{(w, h, rw, rh, n)}")


# ---------------------------------------------------------------- chat.py's image parts
def check_roles():
    I = lambda d: {"type": "image_url", "image_url": {"url": url(d)}}  # noqa: E731
    A, B = GEN.make({"fmt": "PNG", "mode": "RGB", "w": 56, "h": 28, "seed": 2}), GEN.make({"fmt": "PNG", "mode": "RGB", "w": 28, "h": 56, "seed": 3})
    call = lambda i: {"id": i, "type": "function", "function": {"name": "f", "arguments": "{}"}}  # noqa: E731
    msgs = [{"role": "user", "content": [{"type": "text", "text": "go"}, I(A)]},
            {"role": "assistant", "content": "", "tool_calls": [call("c1abcdefg"), call("c2abcdefg")]},
            {"role": "tool", "tool_call_id": "c2abcdefg", "content": [I(B)]}, {"role": "tool", "tool_call_id": "c1abcdefg", "content": [I(A)]}]
    parts = CHAT.Chat.image_parts(msgs)
    say("roles: images in user and tool messages, in [IMG] order (tool results in the order of their calls)",
        [p["image_url"]["url"] for p in parts] == [url(A), url(A), url(B)], f"{len(parts)} parts")
    bad = []
    for role in ("system", "assistant"):
        m = [{"role": "user", "content": "x"}, {"role": role, "content": [{"type": "text", "text": "t"}, I(A)]}, {"role": "user", "content": "y"}]
        try:
            CHAT.Chat.image_parts(m)
            bad.append(f"{role}: taken")
        except ValueError as e:
            if "image parts are not taken" not in str(e):
                bad.append(f"{role}: {e}")
    say("roles: an image in a system or an assistant message refused (mistral_common refuses it)", not bad, "; ".join(bad))
    try:
        CHAT.normalize([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}])
        r = "taken"
    except ValueError as e:
        r = str(e)
    say("roles: another part type refused, naming what a user message takes", "text and images" in r, r)


# ---------------------------------------------------------------- serve, on the stand-in library
def serve_checks():
    import test_serve as TS
    import test_mistral_serve as TM
    import serve
    import model_registry
    VS = model_registry.vision_module  # noqa: F841
    specials = TM.MI_SPECIALS + ["[IMG]", "[IMG_BREAK]", "[IMG_END]"]
    root = tempfile.mkdtemp(prefix="stbl-test-mistral-images-serve-")

    def standin(name, vision=True):
        d = TM.mistral_standin(os.path.join(root, name, T), specials)
        tj = json.load(open(os.path.join(d, "tekken.json")))
        tj["image"] = REF["image"]
        json.dump(tj, open(os.path.join(d, "tekken.json"), "w"))
        wm = {"layers.0.attention.wq.weight": "consolidated-00001-of-00001.safetensors"}
        if vision:
            wm.update({p + "w": "consolidated-00001-of-00001.safetensors" for p in ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.",
                                                                                     "vision_language_adapter.")})
        json.dump({"weight_map": wm}, open(os.path.join(d, "consolidated.safetensors.index.json"), "w"))
        return d
    CK, CK_NOV = standin("a"), standin("novision", vision=False)
    VMOD = model_registry.vision_module(CK)
    VMOD.VM.AVAILABLE = lambda: 1 << 40  # the pool's free memory: plenty (the stand-in tower's needs are its own)
    cfg = VMOD.image_config(CK)
    IMG_ID, BRK, END = cfg.image_token_id, cfg.break_id, cfg.end_id
    DIM = 3072

    class FakeLibM(TS.FakeLib):
        """the stand-in library with this model's tower (stbl_mv_*: features a hash of the pixels it is given) and the image set as
        the engine keeps it; a prefill takes each registered row's features at its [IMG] slots (the stand-in model sees them)
        and refuses an [IMG] fed without them, an entry over an id that is not an [IMG], an entry without features"""

        def __init__(self, model):
            super().__init__(model)
            self.mm, self.vcalls, self.opens, self.closes, self.encodes, self.bad = [], 0, 0, 0, [], []

        def stbl_mv_open(self, d, err, n):
            self.vcalls += 1
            self.opens += 1
            return 7

        def stbl_mv_close(self, t):
            self.vcalls += 1
            self.closes += 1

        def stbl_mv_need_bytes(self, d, tokens, out, err, n):
            self.vcalls += 1
            for k, v in enumerate((3_300_000_000, 4096 * int(tokens), 1 << 16, 0)):
                out[k] = v
            return 0

        def stbl_mv_encode(self, t, pixels, H, W, out, dump, err, n):
            self.vcalls += 1
            if H % 28 or W % 28 or H > 1540 or W > 1540:
                return self._fail(f"stbl_mv_encode: {H} x {W}")
            p = np.ctypeslib.as_array((ctypes.c_uint16 * (3 * H * W)).from_address(pixels)).copy()
            self.encodes.append((H, W, hashlib.sha256(p.tobytes()).hexdigest()))
            nt = (H // 28) * (W // 28)
            o = np.ctypeslib.as_array((ctypes.c_uint16 * (nt * DIM)).from_address(out)).reshape(nt, DIM)
            h = zlib.crc32(p.tobytes())
            o[:] = ((h + np.arange(nt)[:, None] * 131 + np.arange(DIM)[None, :]) % 65521).astype(np.uint16)
            return 0

        def stbl_qv_mm_add(self, m, dim, hc, rot, lh, lw, slot, t, h, w, emb, err, n):
            self.vcalls += 1
            if (dim, hc, rot, lh, lw, t, h) != (DIM, 3, 2, 0, 0, 1, 1):
                return self._fail(f"stbl_qv_mm_add: sizes {(dim, hc, rot, lh, lw, t, h, w)}")
            if self.mm and slot < self.mm[-1][0] + self.mm[-1][1]:
                return self._fail("order")
            f = None if not emb else np.ctypeslib.as_array((ctypes.c_uint16 * (w * dim)).from_address(emb)).copy()
            self.mm.append((slot, w, f))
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

        def stbl_prefill(self, m, arr, n, logits):
            p0 = len(self.seq)
            ids = [arr[k] for k in range(n)]
            cover = {}
            for s, k, f in self.mm:
                for q in range(max(p0, s), min(p0 + n, s + k)):
                    if f is None:
                        return self._fail("mistral_large5: an image row without features")
                    if ids[q - p0] != IMG_ID:
                        self.bad.append(f"an entry over id {ids[q - p0]} at {q}")
                    cover[q] = f[(q - s) * DIM:(q - s + 1) * DIM]
            for q in range(p0, p0 + n):
                if ids[q - p0] == IMG_ID:
                    if q not in cover:
                        return self._fail(f"mistral_large5: the [IMG] at {q} fed without its features")
                    ids[q - p0] = 2_000_000 + zlib.crc32(cover[q].tobytes()) % 100_000
            return super().stbl_prefill(m, (ctypes.c_int * n)(*ids), n, logits)

    def make(ck=CK, ctx=16384):
        real = TS.FakeLib
        TS.FakeLib = FakeLibM
        try:
            return TS.make_engine(ck, ctx=ctx)
        finally:
            TS.FakeLib = real

    def chat(e, msgs, sid=None, given=False, n=8, **kw):
        return e.chat({"messages": msgs, "max_tokens": n, **kw}, sid or f"t-{os.urandom(4).hex()}", None, given)

    def err(f):
        try:
            f()
            return "taken"
        except ValueError as e:
            return str(e)

    pic = lambda w, h, seed, fmt="PNG", mode="RGB": GEN.make({"fmt": fmt, "mode": mode, "w": w, "h": h, "seed": seed})  # noqa: E731
    A, B, C = pic(100, 57, 1), pic(100, 57, 2), pic(1700, 90, 3, "JPEG")  # A and B the same size
    I = lambda d, mime="image/png": {"type": "image_url", "image_url": {"url": url(d, mime)}}  # noqa: E731
    keep_checked = model_registry.MODELS[T].get("images_checked")
    with TS.special_tokens(specials, TM.EOS_IDS):
        # ---- the mark: without images_checked the checkpoint takes text only
        model_registry.MODELS[T].pop("images_checked", None)
        e = make()
        r = err(lambda: chat(e, [{"role": "user", "content": [I(A), {"type": "text", "text": "what?"}]}]))
        say("serve: without the images_checked mark an image is a 400 (text only)", "images_checked" in r and e.fake.vcalls == 0, r)
        model_registry.MODELS[T]["images_checked"] = True  # the test's mark, in this process only (model.json unchanged)
        try:
            say("serve: images_refused None on the stand-in with its vision part", model_registry.images_refused(CK) is None,
                f"{model_registry.images_refused(CK)}")
            e = make(CK_NOV)
            r = err(lambda: chat(e, [{"role": "user", "content": [I(A)]}]))
            say("serve: a checkpoint without the tower's tensors: a 400 naming them", "vision_encoder.* tensors" in r, r)

            # ---- text only
            e = make()
            chat(e, [{"role": "user", "content": "plain text"}])
            say("serve: a text request makes no vision call", e.fake.vcalls == 0 and e.vis is None, f"{e.fake.vcalls} calls")

            # ---- one image
            q = [{"role": "user", "content": [{"type": "text", "text": "describe"}, I(A)]}]
            o_a, st = chat(e, q)
            want_g = VP.grid_of(57, 100, cfg)
            full = e.fake.seq
            rows = [(s, w) for s, w, _ in e.fake.mm]
            say("serve: one set entry an image row, w_tok [IMG]s each, the breaks between them left out",
                rows == [(rows[0][0] + r_ * (want_g[1] + 1), want_g[1]) for r_ in range(want_g[0])] and len(rows) == want_g[0]
                and not e.fake.bad, f"grid {want_g}, entries {rows}")
            off_px = hashlib.sha256(VP.pixels(VP.load(url(A)), cfg)[0].tobytes()).hexdigest()
            say("serve: the tower given the official pixels (vision_pre), 28-pixel cells",
                e.fake.encodes == [(want_g[0] * 28, want_g[1] * 28, off_px)], f"{e.fake.encodes}")
            say("serve: the features freed after the prefill", all(f is None for _, _, f in e.fake.mm) and st.get("images") == 1, f"{st.get('images')}")
            ids = e.E.encode_ids(q, "chat")
            say("serve: the prompt's ids are chat.py's with the image expanded (image first: text then one image)",
                ids[ids.index(IMG_ID) - 1] == e.tok.encode("[INST]")[0] and len(full) >= len(ids) + VP.image_tokens(want_g) - 1, "")
            o_a2, _ = chat(make(), q)
            o_b, _ = chat(make(), [{"role": "user", "content": [{"type": "text", "text": "describe"}, I(B)]}])
            say("serve: same request -> same output; another picture of the same size -> another", o_a == o_a2 and o_a != o_b,
                f"{o_a[:4]} {o_b[:4]}")
            # ---- a follow-up resumes by tokens and answers as a fresh prefill of the whole conversation
            msg = e.parse(o_a, "chat", None, True, "stop")
            q2 = q + [{"role": "assistant", "content": msg["content"] or "ok"}, {"role": "user", "content": [I(C), {"type": "text", "text": "and this?"}]}]
            o_f, st_f = chat(e, q2)
            o_g, _ = chat(make(), q2)
            say("serve: a follow-up with another image resumes and answers as a fresh run", o_f == o_g and "resumed" in st_f.get("how", ""),
                f"{st_f.get('how')}")
            # ---- other forms: Anthropic's base64 block, the Responses API's input_image, a tool message, an image part type "image"
            h = TS.Http(e)
            try:
                c1, r1 = h.post("/v1/messages", {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                                       "data": base64.b64encode(A).decode()}}]}]})
                c2, r2 = h.post("/v1/responses", {"max_output_tokens": 8, "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": "describe"}, {"type": "input_image", "image_url": url(A)}]}]})
                c3, r3 = h.post("/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe"}, {"type": "image", "image": url(A)}]}]})
                c4, r4 = h.post("/v1/chat/completions", {"max_tokens": 8, "messages": q})
                say("serve: Anthropic's base64 block, Responses' input_image and an image part = the image_url request",
                    (c1, c2, c3, c4) == (200, 200, 200, 200) and r3["choices"][0]["message"] == r4["choices"][0]["message"],
                    f"{c1} {c2} {c3} {c4}" + "".join(f" {json.dumps(x)[:200]}" for c, x in ((c1, r1), (c2, r2), (c3, r3)) if c != 200))
                tool_q = [{"role": "user", "content": "shoot"}, {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1abcdefg", "type": "function", "function": {"name": "now", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1abcdefg", "content": [{"type": "text", "text": "shot:"}, I(B)]}]
                c5, r5 = h.post("/v1/chat/completions", {"max_tokens": 8, "messages": tool_q})
                say("serve: an image in a tool message is taken", c5 == 200, f"{c5} {r5 if c5 != 200 else ''}")
                # ---- the 400s: roles, formats, sources, sizes
                bad = []
                cases = [("system image", [{"role": "system", "content": [I(A)]}, {"role": "user", "content": "x"}], "image parts are not taken"),
                         ("assistant image", [{"role": "user", "content": "x"}, {"role": "assistant", "content": [I(A)]},
                                              {"role": "user", "content": "y"}], "image parts are not taken"),
                         ("http URL", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]}],
                          "fetches no URL"),
                         ("BMP", [{"role": "user", "content": [I(other_format("BMP"), "image/bmp")]}], "not a PNG, JPEG, GIF or WebP"),
                         ("animated GIF", [{"role": "user", "content": [I(animated_gif(), "image/gif")]}], "animated"),
                         ("pixel bound", [{"role": "user", "content": [I(png_header(20000, 20000))]}], "over the 178956970"),
                         ("a video", [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}], "not taken")]
                for name, msgs, words in cases:
                    c, r_ = h.post("/v1/chat/completions", {"max_tokens": 8, "messages": msgs})
                    text = json.dumps(r_)
                    if c != 400 or words not in text:
                        bad.append(f"{name}: {c} {text[:160]}")
                say("serve: 400s naming the reason (roles, URL, format, frames, pixels, other media)", not bad, "; ".join(bad) or f"{len(cases)} requests")
                keep_px = VMOD.VP.PIL_MAX_PX
                VMOD.VP.PIL_MAX_PX = 100 * 57 + 10  # a request's pixels together: two images over it
                try:
                    c, r_ = h.post("/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": [I(A), I(B)]}]})
                    c1_, _ = h.post("/v1/chat/completions", {"max_tokens": 8, "messages": [{"role": "user", "content": [I(A)]}]})
                finally:
                    VMOD.VP.PIL_MAX_PX = keep_px
                say("serve: the request's images together over the bound: a 400 before decoding; one of them alone is taken",
                    c == 400 and "together" in json.dumps(r_) and c1_ == 200, f"{c} {c1_}")
            finally:
                h.close()
            # ---- close: the tower closed and the set dropped; a later image opens the tower again
            opens = e.fake.opens
            serve.close_images(e)
            closed = e.fake.closes >= 1 and e.fake.mm == [] and e.vis.tower is None
            chat(e, [{"role": "user", "content": [I(pic(40, 40, 9)), {"type": "text", "text": "x"}]}])
            say("serve: close_images closes the tower and drops the set; the next new picture opens it again", closed and e.fake.opens == opens + 1,
                f"opens {opens} -> {e.fake.opens}")
            # ---- pieces: a long prefill in pieces of 8 (rows of the image split between calls), one stopped inside the image
            pq = [{"role": "user", "content": [{"type": "text", "text": "x" * 40}, I(C), {"type": "text", "text": "describe it " + "y" * 60}]}]
            o_one, _ = chat(make(), pq)
            e = make()
            e.chunk_s, e.PF_PROBE = 1e-9, 8
            o_pc, _ = e.chat({"messages": pq, "max_tokens": 8}, "p", None, True, lambda: True)
            k = [0]

            def gone():
                k[0] += 1
                return k[0] <= 12  # 12 pieces of 8: the stop falls inside the image (its 224 ids from position 73)
            e2 = make()
            e2.chunk_s, e2.PF_PROBE = 1e-9, 8
            _, s_stop = e2.chat({"messages": pq, "max_tokens": 8}, "p", None, True, gone)
            chat(e2, [{"role": "user", "content": "another conversation"}], "other", True)
            o_again, _ = e2.chat({"messages": pq, "max_tokens": 8}, "p2", None, True, lambda: True)
            say("serve: a prefill in pieces = one call; stopped inside the image, the request again answers as a fresh run",
                o_pc == o_one and s_stop.get("prefill_stopped") and o_again == o_one and not e.fake.bad and not e2.fake.bad,
                f"stopped after {s_stop.get('prefill_stopped')} tokens")
            # ---- counter-example: without the features fed, the engine refuses the [IMG]s
            keep_feed = VMOD.Images.feed
            VMOD.Images.feed = lambda self, spans, imgs: None
            try:
                r = err(lambda: chat(make(), q))
            except RuntimeError as ex:
                r = str(ex)
            finally:
                VMOD.Images.feed = keep_feed
            say("serve counter-example: no features fed -> the stand-in engine refuses the [IMG]s", "without its features" in r, r[:120])
        finally:
            if keep_checked is None:
                model_registry.MODELS[T].pop("images_checked", None)
            else:
                model_registry.MODELS[T]["images_checked"] = keep_checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", help="a Python with Mistral's vLLM fork (vllm, mistral_common, torch, Pillow, OpenCV)")
    ap.add_argument("--tekken", help="the checkpoint's tekken.json (with --official)")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    libs = have_libs()
    if libs:
        check_fixture()
        check_before()
    else:
        RESULTS["skip"] += 1
        print("SKIP pixels and the checks before decoding: Pillow or OpenCV is not installed (pip install -e '.[mistral-images]')")
    check_roles()
    if libs:
        with contextlib.redirect_stderr(io.StringIO()):
            serve_checks()
    if a.official:
        if not libs or not a.tekken:
            say("official: --official needs this Python's image libraries and --tekken", False)
        else:
            check_official(a.official, os.path.expanduser(a.tekken), a.n, a.seed)
    print(f"test_mistral_images: {RESULTS['fail']} failed, {RESULTS['skip']} skipped")
    sys.exit(1 if RESULTS["fail"] else 0)


if __name__ == "__main__":
    main()
