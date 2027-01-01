"""stblarge run's images (chat_cli.Pictures, --image) and which checkpoints take them, on test_vision_serve.py's stand-ins (no GPU,
no weights): the engine library is FakeLibV, the decoder vision_pre's own checks before decoding, then Pillow (torch and
torchvision are not needed). Pictures are made here, in a new temporary directory.

usage: test_cli_images.py [CHECKPOINT_DIR]   (config.json, chat_template.jinja and preprocessor_config.json; default STBL_QWEN or
       testdata/Qwen3.8-Flash-Next)
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each turns one rule off and must make a check fail):
  forms      the paths a line names (words / candidates): bare, escaped spaces, '...' and "..." (and 'it'\\''s' as a shell
             quotes it), file://, ~/, a path then a question, a path inside a sentence, punctuation after it, spaces not
             escaped, upper-case extensions, a newline in the name, full-width punctuation; words that are no path stay
  files      what is sent: an image; a symlink to one; 0 bytes, image extension but not an image, a directory, no read
             permission (refused with why, nothing sent); an image without an image extension, a dangling link, a missing file
             (text, nothing said); a non-UTF-8 name; 1 x 1; 4096 x 4096 (the processor's largest) through a whole turn; 4097 x
             4096 (sent, resized as the official processor does); a file over 32 MiB of base64 (refused with serve's words, not read); animated GIF (refused
             before decoding); CMYK, 16-bit, alpha, EXIF-rotated, an APNG (sent: what they decode to is serve's)
  message    the content = [images in order, the text without their paths]; 20 images in one line; the same picture twice
  chat       turns with images and text in one conversation = Engine.chat on the same messages; /save, the picture deleted,
             /load in a new chat: goes on as the first; /clear: the engine's image set empty after it; a prefill stopped inside
             an image (Ctrl+C), then the next message; context shift over image turns
  models     the original and the 4-bit checkpoints take images; a checkpoint without its vision part and a variant whose
             model.json entry does not set images_checked: the path goes as text, one line says why; serve's 400 with the same
             reason; --image refused with the models that take images; images_checked must be JSON true; a preprocessor_config.json
             that does not read leaves text working
  libs       Pillow missing (the default backend needs nothing else): serve's words and the qwen-images command; nothing sent.
             STBL_IMAGE_BACKEND=pil: the real vision_pre (Pillow and NumPy) sends the picture; Pillow missing there: the same words
  stress     200 turns with an image each in one conversation, and 200 with /clear every 10: open files and Python memory
  terminal   real stblarge processes on a pseudo-terminal: a file dropped (escaped path) at the start of a line, two (one
             quoted), -p with a path, --image, --image on a model without images (exit 2), -p with an over-size image, a .png
             that is not one, one that does not decode (exit 1 before the load), --image that does not decode (exit 2)
  text       lines that name no image (URLs that do not parse, NULs, surrogates, 5000-character paths, a loop of links, a shut
             directory; 20000 random lines) go as typed on a model with images and on one without
Exit status 0 only when every check passes and every counter-example is caught.
"""
import argparse
import contextlib
import ctypes
import gc
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import time
import tracemalloc
import types

HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
TREE = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def child(args):
    """stblarge ARGS (args[1]: the checkpoint) on the stand-ins; CLI_BROKEN: a counter-example's rule turned off"""
    import test_vision_serve as V
    V.setup(args[1])
    import cli
    import chat_cli
    cli.backends.SYSTEM = "Linux"  # the stand-in is a CUDA library: on macOS --lib would pick Metal
    lib = V.FakeLibV(V.TS.Model())
    lib.leaf_every = 2
    proxy, so, real = V.TS.LibProxy(lib), os.environ["CLI_SO"], ctypes.CDLL
    ctypes.CDLL = lambda name, *a, **k: proxy if name == so else real(name, *a, **k)
    V.serve.Tok = lambda c: V.tok()
    if os.environ.get("CLI_BROKEN") == "first":  # a line starting with a dropped file read as a / command
        chat_cli.Pictures.first_is_file = lambda self, t: False
    slow = os.environ.get("CLI_SLOW")  # what takes 2 s: "take" (a picture's file read) or "prepare" (the images made ready); its start in that file
    if slow:
        name, mark = slow.split(":", 1)
        cls = chat_cli.Pictures if name == "take" else V.setup(args[1]).Images
        real_slow = getattr(cls, name)

        def slowly(self, *a, **k):
            r = real_slow(self, *a, **k)
            if os.path.isfile(mark):  # (the next message's are not slow)
                return r
            open(mark, "a").write("x")
            t = time.monotonic()
            while time.monotonic() - t < 2:
                time.sleep(0.05)
            return r
        setattr(cls, name, slowly)
    if os.environ.get("CLI_BROKEN") == "waits":  # nothing said
        chat_cli.Stop.waits = property(lambda self: lambda: None, lambda self, v: None)
    if os.environ.get("CLI_BROKEN") == "preload":  # one prompt's images not decoded before the load
        chat_cli.Pictures.decode = lambda self, parts, paths: None
    sys.argv = ["stblarge", *args, "--lib", so]
    cli.main()


if len(sys.argv) > 1 and sys.argv[1] == "--child":  # --child TREE ARGS (test_cli_run.Term's form; this tree's code)
    child(sys.argv[3:])
    sys.exit(0)

import test_vision_serve as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next"))))
CK = os.path.abspath(ap.parse_args().ckpt)
OUT = tempfile.mkdtemp(prefix="stbl-test-cli-images-")
print(f"work: {OUT}", flush=True)
VMOD = V.setup(CK)
print("decoder: vision_pre's checks before decoding, then Pillow (stand-in for torchvision)", flush=True)
serve, TS, model_registry = V.serve, V.TS, V.model_registry
import chat_cli  # noqa: E402

RES = {"fail": 0, "uncaught": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)
    RES["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {str(detail)[:300]}", flush=True)
    RES["uncaught"] += not ok


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def run(f):
    try:
        return f()
    except Exception as x:  # noqa: BLE001
        return x


# ---------------------------------------------------------------- the checkpoints
def ckpt_dir(name, cfg=None, files=("preprocessor_config.json", "chat_template.jinja")):
    """a checkpoint directory OUT/name: config.json cfg (default CK's), the files named copied from CK"""
    d = os.path.join(OUT, name)
    os.makedirs(d)
    json.dump(cfg if cfg is not None else json.load(open(os.path.join(CK, "config.json"))), open(os.path.join(d, "config.json"), "w"))
    for f in files:
        open(os.path.join(d, f), "w").write(open(os.path.join(CK, f)).read())
    return d


CFG0 = json.load(open(os.path.join(CK, "config.json")))
Q4 = ckpt_dir("Qwen3.8-Flash-Next-NVFP4", {**CFG0, "quantization_config": {"quant_method": "modelopt"}})  # the 4-bit variant
ABL = ckpt_dir("93a1b466ce773185f21a49d1649b7933ce0fc910", {**CFG0, "quantization_config": {"quant_method": "modelopt"}})  # by its revision
# a variant whose model.json entry does not set images_checked (every Qwen3.8 variant sets it: this directory's entry is read without it)
UNCHECKED = ckpt_dir("Qwen3.8-Flash-Next-NVFP4-Abliterated", {**CFG0, "quantization_config": {"quant_method": "modelopt"}})
_ENTRY = model_registry.entry
model_registry.entry = lambda t, ckpt=None, repo=None: (
    {k: v for k, v in _ENTRY(t, ckpt, repo).items() if k != "images_checked"}
    if ckpt is not None and os.path.realpath(ckpt) == os.path.realpath(UNCHECKED) else _ENTRY(t, ckpt, repo))
NV = ckpt_dir("ckpt-text", {"model_type": "qwen4_exp"}, ("chat_template.jinja",))  # model_type and template only: no vision part
DS = ckpt_dir("ckpt-ds", {"model_type": "deepseek_v41"}, ())  # simulated model with vision_pre.py alone (no vision_serve.py)
_VMOD = model_registry.vision_module
model_registry.vision_module = lambda ckpt: (
    None if os.path.realpath(ckpt) == os.path.realpath(DS) else _VMOD(ckpt))

# ---------------------------------------------------------------- the files
IMG = os.path.join(OUT, "img")
HOME = os.path.join(OUT, "home")
os.makedirs(IMG)
os.makedirs(HOME)
P = {}


def put(name, data, where=IMG):
    p = os.path.join(where, name)
    open(p, "wb").write(data)
    P[name] = p
    return p


A, B, C = V.png(64, 48, 1), V.png(64, 48, 2), V.png(40, 90, 3)
put("a.png", A)
put("b c.png", B)
put("paren (1).png", C)
put("it's.png", A)
put('d"q.png', B)
put("ünï.png", C)
put("UPPER.PNG", A)
put("x.jpeg", V.png(50, 40, 4, "JPEG"))
put("y.webp", V.png(50, 40, 5, "WEBP"))
put("z.gif", V.png(50, 40, 6, "GIF"))
put("nl\nx.png", A)
put("real.dat", A)          # an image without an image extension
put("zero.png", b"")
put("fake.png", b"this is text, not an image\n" * 40)
put("noread.png", A)
os.chmod(P["noread.png"], 0)
put("one.png", V.png(1, 1, 7))
put("trunc.png", A[:len(A) // 2])  # a PNG's header, half its data: passes the header check, does not decode
put("pic.png", C, HOME)     # ~/pic.png
put("Screenshot 2026-12-08 at 10.15.32 PM.png", A)  # macOS's screenshot name: U+202F before PM
put("nb sp.png", B)
put("wide　sp.png", C)
put("meta80k.jpg", V.jpeg_meta(80000))  # 80 KB of APP15 before the size marker
put("bomb.gif", V.gif_frames(32, 2048, 2048))  # 500 bytes, 32 frames of a 2048 x 2048 canvas
put("apng3.png", V.apng(3))
put("outside.gif", V.gif_outside(16, 16, 64, 64, 100, 50))  # a frame outside its canvas
os.makedirs(os.path.join(IMG, "dir.png"))
os.symlink(P["a.png"], os.path.join(IMG, "link.png"))
os.symlink(os.path.join(IMG, "nothing.png"), os.path.join(IMG, "dead.png"))
for k in ("dir.png", "link.png", "dead.png"):
    P[k] = os.path.join(IMG, k)
put("cap.png", V.png_solid(4096, 4096))
put("over.png", V.png_solid(4097, 4096))
with open(os.path.join(IMG, "big.png"), "wb") as f:  # over 32 MiB of base64: a PNG header, then a hole (a sparse file)
    f.write(A[:64])
    f.truncate(25_165_825)
P["big.png"] = os.path.join(IMG, "big.png")


def pil_bytes(fn):
    b = io.BytesIO()
    fn(b)
    return b.getvalue()


from PIL import Image  # noqa: E402

rgb = Image.frombytes("RGB", (60, 30), bytes(range(256)) * 21 + bytes(60 * 30 * 3 - 256 * 21))
put("anim.gif", pil_bytes(lambda b: rgb.save(b, "GIF", save_all=True, append_images=[rgb.rotate(90)], duration=100, loop=0)))
put("cmyk.jpg", pil_bytes(lambda b: rgb.convert("CMYK").save(b, "JPEG")))
put("deep16.png", pil_bytes(lambda b: Image.new("I;16", (60, 30), 40000).save(b, "PNG")))
put("alpha.png", pil_bytes(lambda b: rgb.convert("RGBA").save(b, "PNG")))
ex = Image.Exif()
ex[0x0112] = 6  # rotated 90 degrees
put("exif6.jpg", pil_bytes(lambda b: rgb.save(b, "JPEG", exif=ex.tobytes())))
TWENTY = [put(f"m{i:02d}.png", V.png(32 + i, 32, 100 + i)) for i in range(20)]
nonutf8 = None
try:
    nb = os.path.join(os.fsencode(IMG), b"bad\xff.png")
    open(nb, "wb").write(A)
    nonutf8 = os.fsdecode(nb)
except OSError as e:
    nonutf8_why = e.strerror
os.environ["HOME"] = HOME

# ---------------------------------------------------------------- forms: the paths a line names
I = IMG  # noqa: E741
FORMS = [  # (line, the paths it names, the text left when they are images)
    (f"{I}/a.png", [P["a.png"]], ""),
    (f"what is {I}/a.png?", [P["a.png"]], "what is ?"),
    (f"{I}/a.png what is this", [P["a.png"]], "what is this"),
    (f"look at {I}/a.png and {I}/y.webp, please", [P["a.png"], P["y.webp"]], "look at and , please"),
    (f"{I}/b\\ c.png describe it", [P["b c.png"]], "describe it"),
    (f"'{I}/b c.png' describe it", [P["b c.png"]], "describe it"),
    (f'"{I}/b c.png" describe it', [P["b c.png"]], "describe it"),
    (f"file://{I}/b%20c.png describe it", [P["b c.png"]], "describe it"),
    ("compare ~/pic.png with that", [P["pic.png"]], "compare with that"),
    (f"describe {I}/paren (1).png now", [P["paren (1).png"]], "describe now"),
    (f"{I}/it\\'s.png", [P["it's.png"]], ""),
    (f"'{I}/it'\\''s.png' ok", [P["it's.png"]], "ok"),
    (f'"{I}/d\\"q.png" ok', [P['d"q.png']], "ok"),
    (f"{I}/ünï.png ok", [P["ünï.png"]], "ok"),
    (f"{I}/UPPER.PNG ok", [P["UPPER.PNG"]], "ok"),
    (f"'{I}/nl\nx.png' two lines", [P["nl\nx.png"]], "two lines"),
    (f"a sentence ending with {I}/a.png.", [P["a.png"]], "a sentence ending with ."),
    (f"it's {I}/a.png", [P["a.png"]], "it's"),
    (f"'unclosed {I}/a.png", [P["a.png"]], "'unclosed"),
    (f"{I}/x.jpeg {I}/z.gif", [P["x.jpeg"], P["z.gif"]], ""),
    ("hello world", [], "hello world"),
    ("what's up with 'quoted' text and a/b.png or http://x.org/a.png", [], None),
    (f"{I}/real.dat what is it", [], None),
    # a file:// that does not parse as a URL: text, the line still goes
    ("see file://[draft notes] please", [], None),
    ("see file://a]b and file://[ then", [], None),
    # Unicode spaces are in a name (the shell splits on space, tab, newline): macOS screenshot names (U+202F), U+00A0, U+3000
    (f"{I}/Screenshot\\ 2026-12-08\\ at\\ 10.15.32 PM.png what is this", [P["Screenshot 2026-12-08 at 10.15.32 PM.png"]], "what is this"),
    (f"{I}/nb sp.png and {I}/wide　sp.png", [P["nb sp.png"], P["wide　sp.png"]], "and"),
    # full-width punctuation and brackets around a path (the sentence goes on right after full-width punctuation)
    (f"看 {I}/a.png，这是什么", [P["a.png"]], "看 ，这是什么"),
    (f"这是什么 {I}/a.png。", [P["a.png"]], "这是什么 。"),
    (f"（{I}/a.png）", [P["a.png"]], "（ ）"),
    (f"看 {I}/a.png？", [P["a.png"]], "看 ？"),
    (f"「{I}/a.png」和{I}/y.webp、", [P["a.png"]], None),
    (f"比较 {I}/a.png、{I}/y.webp：哪张亮", [P["a.png"], P["y.webp"]], "比较 、 ：哪张亮"),
    (f"see ({I}/a.png) and “{I}/y.webp”", [P["a.png"], P["y.webp"]], "see ( ) and “ ”"),
    (f"{I}/a.png;then", [], None),  # ASCII punctuation with text after it: one word, not a path
]


def form_paths(line):
    return [p for _, _, p in chat_cli.candidates(line)]


def check_forms():
    bad = []
    for line, want, _ in FORMS:
        got = run(lambda: form_paths(line))
        if got != want:
            bad.append((line, got))
    return bad


bad = check_forms()
say(f"forms: {len(FORMS)} lines: the paths each names, as listed", not bad, bad[:2])
ORIG_WORDS = chat_cli.words


def path_of_unguarded(v):  # path_of with urlsplit's and expanduser's errors not caught
    if v.startswith("file://"):
        u = chat_cli.urllib.parse.urlsplit(v)
        return chat_cli.urllib.parse.unquote(u.path, errors="surrogateescape") if u.netloc in ("", "localhost") and u.path else None
    if v.startswith(("/", "./", "../")) or (v.startswith("~") and "/" in v):
        return os.path.expanduser(v)
    return None


for name, ctx in [("backslash escapes and quotes not read", patched(chat_cli, "words", lambda t: [(s, e, t[s:e]) for s, e, _ in ORIG_WORDS(t)])),
                  ("punctuation after a path kept in it", patched(chat_cli, "TRAIL", "")),
                  ("a file:// that does not parse raises (the line not sent)", patched(chat_cli, "path_of", path_of_unguarded)),
                  ("every Unicode space splits words (str.isspace)", patched(chat_cli, "IFS", "".join(chr(c) for c in range(0x3001) if chr(c).isspace()))),
                  ("full-width punctuation: only at the end", patched(chat_cli, "WIDE", "")),
                  ("brackets before a path kept in it", patched(chat_cli, "LEAD", "")),
                  ("file:// not read", patched(chat_cli, "path_of", (lambda f: lambda v: None if v.startswith("file://") else f(v))(chat_cli.path_of))),
                  ("spaces not escaped: no join", patched(chat_cli, "JOIN", 0)),
                  ("an image without an image extension taken", patched(chat_cli, "IMAGE_EXT", chat_cli.IMAGE_EXT + (".dat",))),
                  ("~ not expanded", patched(chat_cli, "path_of", (lambda f: lambda v: None if v.startswith("~") else f(v))(chat_cli.path_of)))]:
    with ctx:
        b2 = check_forms()
    caught(f"forms counter-example: {name}", bool(b2), b2[:1])

# ---------------------------------------------------------------- files and message: what is sent
PX = chat_cli.Pictures(CK)
P4 = chat_cli.Pictures(Q4)
PA = chat_cli.Pictures(ABL)
say("models: the original, the 4-bit and the abliterated 4-bit checkpoints take images (images_checked)",
    PX.why is None and P4.why is None and PA.why is None, (PX.why, P4.why, PA.why))
# the processor settings come from the model's vision module (image_config): a model whose file is processor_config.json (Hy4-flash,
# GLM-5.3-Flash) takes the terminal's images too
PCK = ckpt_dir("ckpt-processor-config", files=("chat_template.jinja",))
open(os.path.join(PCK, "processor_config.json"), "w").write(open(os.path.join(CK, "preprocessor_config.json")).read())
_VM0 = model_registry.vision_module(CK)
_PVM = types.SimpleNamespace(VP=_VM0.VP, missing=lambda ck: None, image_config=lambda ck: _VM0.VP.Config(json.load(open(os.path.join(ck, "processor_config.json"))),
                                                                              json.load(open(os.path.join(ck, "config.json")))["image_token_id"]))
_vm_real = model_registry.vision_module
with patched(model_registry, "vision_module", lambda ck: _PVM if os.path.realpath(ck) == os.path.realpath(PCK) else _vm_real(ck)):
    PP = chat_cli.Pictures(PCK)
    pp_r = run(lambda: PP.message(f"look {P['a.png']}"))
say("models: a vision module's own settings file (processor_config.json): the terminal takes the image, not the text",
    PP.why is None and isinstance(pp_r, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in pp_r),
    (PP.why, repr(pp_r)[:160]))
# a vision_pre with its own sizes (picture(raw, cfg): GLM-5.3-Flash's canvas) gives the line's numbers; one without: smart_resize's
_PVP = types.SimpleNamespace(**{k: getattr(_VM0.VP, k) for k in dir(_VM0.VP) if not k.startswith("__")},
                             picture=lambda raw, c: (*_VM0.VP.check(raw, c.max_px), 112, 56, 8))
_PVM2 = types.SimpleNamespace(VP=_PVP, missing=_PVM.missing, image_config=_PVM.image_config)
with patched(model_registry, "vision_module", lambda ck: _PVM2 if os.path.realpath(ck) == os.path.realpath(PCK) else _vm_real(ck)):
    pq_r = run(lambda: chat_cli.Pictures(PCK).take(P["a.png"]))
px_r = run(lambda: PX.take(P["a.png"]))
say("models: a vision_pre's own picture() gives the terminal's sizes; Qwen's smart_resize otherwise",
    isinstance(pq_r, tuple) and "resized to 112 x 56: 8 image tokens" in pq_r[1] and isinstance(px_r, tuple) and ": 8 image tokens" not in px_r[1],
    (repr(pq_r)[-80:], repr(px_r)[-80:]))


def msg(text, pics=None, extra=()):
    """(content or the ValueError, what was said)"""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        r = run(lambda: (pics or PX).message(text, extra))
    return r, err.getvalue()


def img_part(data, mime="png"):
    return {"type": "image_url", "image_url": {"url": V.url(data, f"image/{mime}")}}


ok, det = True, []
for line, want, left in FORMS:
    if left is None:
        continue
    r, said = msg(line)
    data = [open(p, "rb").read() for p in want]
    exp = [img_part(d, "jpeg" if p.endswith(".jpeg") else "webp" if p.endswith(".webp") else "gif" if p.endswith(".gif") else "png")
           for d, p in zip(data, want)] + ([{"type": "text", "text": left}] if left else [])
    if not want:
        exp = line
    if r != exp or said.count("Added image") != len(want):
        ok = False
        det.append((line, str(r)[:80], said[:120]))
say("message: [images in order, the text without their paths] for every form", ok, det[:2])
r, said = msg(f"what is {I}/a.png about")
say("message: the path's place keeps one space", isinstance(r, list) and r[-1] == {"type": "text", "text": "what is about"}, r[-1] if isinstance(r, list) else r)
say("message: the line that says it (pixels, resized, image tokens)", f"Added image '{P['a.png']}' (64 x 48 pixels, resized to 320 x 224: 70 image tokens)" in said, said)
with patched(chat_cli.Pictures, "message", (lambda f: lambda self, t, extra=(): (lambda r: r if isinstance(r, str) else
                                                                                    [x for x in r if x["type"] != "text"] + [{"type": "text", "text": t}])(f(self, t, extra)))(chat_cli.Pictures.message)):
    r2, _ = msg(f"what is {I}/a.png about")
caught("message counter-example: the paths left in the text", r2 != r, r2[-1] if isinstance(r2, list) else r2)

# ---------------------------------------------------------------- text that names no image goes as typed, whatever it holds
PT = chat_cli.Pictures(NV)  # a model that takes text only
HZ = os.path.join(OUT, "hz")
os.makedirs(os.path.join(HZ, "shut"))
put("in.png", A, os.path.join(HZ, "shut"))
os.chmod(os.path.join(HZ, "shut"), 0)  # a directory this user cannot look into
os.symlink(os.path.join(HZ, "loop2.png"), os.path.join(HZ, "loop1.png"))
os.symlink(os.path.join(HZ, "loop1.png"), os.path.join(HZ, "loop2.png"))
os.mkfifo(os.path.join(HZ, "fifo.png"))
HAZARDS = ["see file://[draft notes] please", "file://a]b", "file://[", "file://[::1", f"look at {HZ}/shut/in.png now",
           f"{HZ}/loop1.png what", "/" + "a" * 5000 + ".png too long", "/" + "d/" * 3000 + "x.png deep", "~a\x00b/x.png nul user",
           f"{HZ}/a\x00b.png nul", "~nouser_here/x.png", "file://localhost/%00.png", "file:///%ff%fe.png", "\udcff/\udcfe.png",
           "/tmp/\ud800.png", "（/x.png", "file://h　ost/a.png", "\\", "'", '"', "/.png", "~/", "~"]


def same_text(t, pics):
    """None when pics.message(t) gives t back as it is and says nothing, else what it did"""
    r, said = msg(t, pics)
    return None if r == t and not said.strip() else (repr(r)[:120], said.strip()[:120])


bad = [(t[:60], d) for t in HAZARDS for d in [same_text(t, PX), same_text(t, PT)] if d]
r_fifo, said_fifo = msg(f"{HZ}/fifo.png what")
say(f"text: {len(HAZARDS)} lines with unparsable URLs, NULs, surrogates, 5000-character paths, a loop of links, a shut directory: "
    "sent as typed on both models", not bad, bad[:3])
say("text: a FIFO named .png: refused as not a file (nothing read from it)", isinstance(r_fifo, ValueError) and "not a file" in str(r_fifo), repr(r_fifo))
with patched(chat_cli, "path_of", path_of_unguarded):
    bad2 = [t[:40] for t in HAZARDS if same_text(t, PX)]
caught("text counter-example: path_of's errors not caught (some of those lines not sent)", bool(bad2), bad2[:3])


def fuzz(n, seed, pics):
    """n random lines (random bytes read as the terminal's UTF-8 with surrogateescape, random code points, and pieces of
    paths and URLs) through pics.message: [(line, what it did)] for those not given back as typed"""
    import random
    rnd = random.Random(seed)
    bits = ["file://", "file://[", "]", "[", "~", "~x", "/", "./", "../", ".png", ".PNG", ".jpg", "\\", "\\ ", "'", '"', " ", "\t", "\n",
            " ", " ", "　", "\x00", "，", "。", "（", "）", "「", "」", "%", "%2F", "%ff", "localhost", "?", "#", ":", "@",
            "\udcff", "\ud800", "é", "图", "a", "b"]
    out = []
    for i in range(n):
        k = i % 3
        if k == 0:
            t = bytes(rnd.getrandbits(8) for _ in range(rnd.randrange(0, 80))).decode("utf-8", "surrogateescape")
        elif k == 1:
            t = "".join(chr(rnd.choice([rnd.randrange(0x20, 0x7f), rnd.randrange(0, 0x110000)])) for _ in range(rnd.randrange(0, 60)))
        else:
            t = "".join(rnd.choice(bits) for _ in range(rnd.randrange(0, 30)))
        d = same_text(t, pics)
        if d:
            out.append((t, d))
    return out


t0 = time.monotonic()
fz = fuzz(10000, 1209, PX) + fuzz(10000, 1210, PT)
say("text: 20000 random lines (bytes, code points, path pieces) on both models: no error, each sent as typed", not fz,
    f"{time.monotonic() - t0:.1f} s; {[(repr(a)[:50], b) for a, b in fz[:3]]}")
with patched(chat_cli, "path_of", path_of_unguarded):
    fz2 = fuzz(3000, 1209, PX)
caught("text counter-example: path_of's errors not caught (the fuzz finds lines not sent)", bool(fz2), [repr(a)[:40] for a, _ in fz2[:2]])
os.chmod(os.path.join(HZ, "shut"), 0o755)


def refused(name, why_part):
    r, said = msg(f"see {P[name]} now")
    return isinstance(r, ValueError) and str(r) == f"'{P[name]}': " + str(r).split("': ", 1)[1] and why_part in str(r), (repr(r)[:160], said.strip())


for name, why in [("zero.png", "image: not a PNG, JPEG, GIF or WebP"), ("fake.png", "image: not a PNG, JPEG, GIF or WebP"),
                  ("dir.png", "not a file"), ("noread.png", "Permission denied")]:
    good, det = refused(name, why)
    say(f"files: {name} (an image extension, not an image it can send): refused with why, nothing sent", good, det)
with patched(chat_cli.Pictures, "probe", (lambda f: lambda self, p: None if f(self, p) and not f(self, p)[0] else f(self, p))(chat_cli.Pictures.probe)):
    r, said = msg(f"see {P['fake.png']} now")
caught("files counter-example: such a file sent as text", not isinstance(r, ValueError), repr(r)[:100])
for name in ("dead.png", "real.dat"):
    r, said = msg(f"see {P[name]} now")
    say(f"files: {name}: text, nothing said", r == f"see {P[name]} now" and not said.strip(), said.strip())
r, said = msg(f"see {I}/missing.png now")
say("files: a missing file: text, nothing said", r == f"see {I}/missing.png now" and not said.strip(), said.strip())
r, said = msg(f"{P['link.png']} what")
say("files: a symlink to an image: sent (its target's bytes)", isinstance(r, list) and r[0] == img_part(A), said.strip())
with patched(os.path, "isfile", (lambda f: lambda p: f(p) and not os.path.islink(p))(os.path.isfile)):
    r2, _ = msg(f"{P['link.png']} what")
caught("files counter-example: links not followed", not isinstance(r2, list), str(r2)[:80])
if nonutf8:
    r, said = msg(f"{nonutf8} what")
    say("files: a non-UTF-8 name: sent", isinstance(r, list) and r[0] == img_part(A), said.encode("utf-8", "backslashreplace")[:200])
else:
    r, said = msg(f"{os.fsdecode(os.path.join(os.fsencode(IMG), b'bad' + bytes([255]) + b'.png'))} what")
    say(f"files: a non-UTF-8 name cannot be made on this file system ({nonutf8_why}): such a path that is not there stays text",
        isinstance(r, str) and not said.strip(), repr(r)[:120])
r, said = msg(f"{P['one.png']} what")
say("files: 1 x 1: sent, resized to the smallest (256 x 256, 64 image tokens)", isinstance(r, list) and "(1 x 1 pixels, resized to 256 x 256: 64 image tokens)" in said, said.strip())
r, said = msg(f"{P['cap.png']} what")
say("files: 4096 x 4096: sent (16384 image tokens)", isinstance(r, list) and "(4096 x 4096 pixels, resized to 4096 x 4096: 16384 image tokens)" in said, said.strip())
CAP_CONTENT = r
r, said = msg(f"{P['over.png']} what")
say("files: 4097 x 4096: sent, resized as the official processor does (4096 x 4096, 16384 image tokens)", isinstance(r, list)
    and "(4097 x 4096 pixels, resized to 4096 x 4096: 16384 image tokens)" in said, said.strip())
READ = [0]
real_open = open


def counting_open(p, mode="r", *a, **k):
    f = real_open(p, mode, *a, **k)
    if "b" in mode and "r" in mode:
        rd = f.read
        f.read = lambda n=-1: (lambda d: (READ.__setitem__(0, READ[0] + len(d)), d)[1])(rd(n))
    return f


chat_cli.open = counting_open
READ[0] = 0
r, said = msg(f"{P['big.png']} what")
n_big = READ[0]
big_url = "data:image/png;base64," + "A" * (4 * ((25_165_825 + 2) // 3))
serve_err = run(lambda: V.REAL["load"](big_url))
say("files: over 32 MiB of base64: serve's words, the file not read (only its header)", isinstance(r, ValueError)
    and str(r) == f"'{P['big.png']}': {serve_err}" and n_big <= 1 << 16, f"{r} | read {n_big} bytes")
READ[0] = 0
with patched(os.path, "getsize", lambda p: 0):
    r2, _ = msg(f"{P['big.png']} what")
caught("files counter-example: the size not checked before reading (the whole file read)", READ[0] > 1 << 16, f"read {READ[0]} bytes, {r2}")
del chat_cli.open
del big_url
for name in ("cmyk.jpg", "deep16.png", "alpha.png", "exif6.jpg", "apng3.png"):
    r, said = msg(f"{P[name]} what")
    say(f"files: {name}: sent (what it decodes to is serve's)", isinstance(r, list) and len(r) == 2, said.strip())
for name, words_ in [("anim.gif", " frames; animated images are not taken"), ("bomb.gif", " frames; animated images are not taken"),
                     ("outside.gif", "outside its 16 x 16 canvas")]:
    r, said = msg(f"{P[name]} what")
    serve_err = run(lambda: V.REAL["load"](V.url(open(P[name], "rb").read()), PX.cfg.max_px))
    say(f"files: {name}: refused before decoding with serve's words, nothing sent", isinstance(r, ValueError) and words_ in str(r)
        and str(r) == f"'{P[name]}': {serve_err}", f"{r} | serve: {serve_err}")
import vision_decode  # noqa: E402
why = {k: str(run(lambda k=k: vision_decode.load(V.url(open(P[k], "rb").read()), None, lambda: (None, None, None), lambda: "torchvision")))
       for k in ("anim.gif", "deep16.png")}
each = lambda w: ("animated" in w["anim.gif"] and "16" not in w["anim.gif"] and "16-bit" in w["deep16.png"] and "animated" not in w["deep16.png"])  # noqa: E731
say("files: an animated image and a 16-bit one, each refused with its own reason", each(why), why)
caught("files counter-example: one sentence for both", not each(dict.fromkeys(why, "image: decodes to X (16-bit or animated images are not taken)")), "")
r, said = msg(f"{P['meta80k.jpg']} what")
say("files: a JPEG with 80 KB of metadata before its size: sent (64 x 48)", isinstance(r, list) and "(64 x 48 pixels" in said, said.strip()[:160])


def probe_head(self, p):  # the first 64 KiB only
    if not os.path.exists(p):
        return None
    if not os.path.isfile(p):
        return False, "not a file"
    try:
        with open(p, "rb") as f:
            self.VP.header_size(f.read(1 << 16))
    except ValueError as e:
        return False, str(e)
    return True, None


with patched(chat_cli.Pictures, "probe", probe_head):
    r2, _ = msg(f"{P['meta80k.jpg']} what")
caught("files counter-example: only the first 64 KiB read (the JPEG refused as not an image)", isinstance(r2, ValueError), str(r2)[:120])
r, said = msg(" ".join(TWENTY) + " which is the widest?")
say("message: 20 images in one line, in order", isinstance(r, list) and len(r) == 21 and [x["image_url"]["url"] for x in r[:20]]
    == [V.url(open(p, "rb").read()) for p in TWENTY] and said.count("Added image") == 20, f"{len(r) if isinstance(r, list) else r}")
with patched(chat_cli, "candidates", (lambda f: lambda t: f(t)[:1])(chat_cli.candidates)):
    r2, _ = msg(" ".join(TWENTY) + " which is the widest?")
caught("message counter-example: one image a line", not (isinstance(r2, list) and len(r2) == 21), len(r2) if isinstance(r2, list) else r2)
r, said = msg(f"{P['a.png']} and again {P['a.png']}")
say("message: the same picture twice: two images", isinstance(r, list) and r[:2] == [img_part(A), img_part(A)], said.count("Added"))
with patched(chat_cli, "candidates", (lambda f: lambda t: list({c[2]: c for c in f(t)}.values()))(chat_cli.candidates)):
    r2, _ = msg(f"{P['a.png']} and again {P['a.png']}")
caught("message counter-example: repeats merged", not (isinstance(r2, list) and r2[:2] == [img_part(A), img_part(A)]), str(r2)[:60])


# ---------------------------------------------------------------- chat: through chat_cli.Chat on a stand-in engine
def new_chat(e, ck=CK, image=None, n=12):
    a = argparse.Namespace(system="", format=None, verbose=False, hidethinking=False, max_tokens=n, state_dir=os.path.join(OUT, "state"),
                           lib="fake", image=image)
    serve.MODEL = "m"
    return chat_cli.Chat(serve, e, ck, a, "chat")


def engine(ck=CK, ctx=8192):
    with contextlib.redirect_stderr(io.StringIO()):
        e = V.make(ck, ctx)
    e.fake.leaf_every = 2
    return e


def send(c, text, stop=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        ok = c.answer(text, stop)
    return ok, out.getvalue(), err.getvalue()


def reference(users, ck=CK, ctx=8192, n=12, **extra):
    """the answers of a fresh engine to the user contents `users` in one conversation (Engine.chat, as serve takes them)"""
    e = engine(ck, ctx)
    msgs, res = [], []
    with contextlib.redirect_stderr(io.StringIO()):
        for u in users:
            msgs.append({"role": "user", "content": u})
            out, st = e.chat({"messages": msgs, "max_tokens": n, "thinking_mode": "chat", **extra}, "cli", None)
            m = e.parse(out, "chat")
            res.append(m.get("content") or "")
            msgs.append({"role": "assistant", "content": m.get("content") or ""})
    return res


def answers(c):
    return [m["content"] for m in c.msgs if m["role"] == "assistant"]


e = engine()
c = new_chat(e)
lines = [f"{P['a.png']} what is in it?", "and the colours?", f"compare it with '{P['b c.png']}' please", "thanks"]
for ln in lines:
    send(c, ln)
users = [m["content"] for m in c.msgs if m["role"] == "user"]
want_users = [[img_part(A), {"type": "text", "text": "what is in it?"}], "and the colours?",
              [img_part(B), {"type": "text", "text": "compare it with please"}], "thanks"]
ref = reference(want_users)
say("chat: four turns (two with an image) = Engine.chat on the same messages", users == want_users and answers(c) == ref and not e.fake.bad
    and len(e.fake.mm) == 2, f"{answers(c)} vs {ref}; mm {len(e.fake.mm)}")
os.makedirs(os.path.join(OUT, "state"), exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    c.command("/save s1")
tmp_pic = put("gone.png", C)
e1 = engine()
c1 = new_chat(e1)
send(c1, f"{tmp_pic} what is this?")
with contextlib.redirect_stdout(io.StringIO()):
    c1.command("/save s2")
os.remove(tmp_pic)  # the picture deleted after it was sent (this test's own file)
e2 = engine()
c2 = new_chat(e2)
out = io.StringIO()
with contextlib.redirect_stdout(out):
    c2.command("/load s2")
n0 = len(e2.fake.prefills)
send(c2, "and now?")
ref2 = reference([[img_part(C), {"type": "text", "text": "what is this?"}], "and now?"])
fed = sum(len(p) for p in e2.fake.prefills[n0:])
say("chat: /save, the picture deleted, /load in a new chat: goes on from its state as the first would", answers(c2) == ref2
    and not os.path.exists(tmp_pic) and "it goes on from its saved state" in out.getvalue() and not e2.fake.bad and fed < 40,
    f"{answers(c2)} vs {ref2}; prefilled {fed}; {out.getvalue().strip()}")
real_load = chat_cli.Chat.load


def load_text_only(self, name):
    real_load(self, name)
    self.msgs = [dict(m, content=[x for x in m["content"] if x["type"] == "text"]) if isinstance(m["content"], list) else m for m in self.msgs]
    self.eng.drop(self.sid)


with patched(chat_cli.Chat, "load", load_text_only):
    e3 = engine()
    c3 = new_chat(e3)
    with contextlib.redirect_stdout(io.StringIO()):
        c3.command("/load s2")
    send(c3, "and now?")
caught("chat counter-example: /load keeps the text of the messages, not their images (the answer differs)", answers(c3) != ref2, answers(c3))
# /clear: the engine's set empty after it
e = engine()
c = new_chat(e)
send(c, f"{P['a.png']} what?")
with contextlib.redirect_stdout(io.StringIO()):
    c.command("/clear")
send(c, "plain question")
ok_f, _, err_f = send(c, f"{P['fake.png']} what is it?")
say("chat: a .png that is not an image: refused with why, nothing sent (the conversation as it was)", not ok_f
    and "not a PNG, JPEG, GIF or WebP" in err_f and len(c.msgs) == 2, err_f.strip()[-160:])
say("chat: /clear, then a text message: the engine's image set empty, the answer a fresh one's", e.fake.mm == [] and answers(c) == reference(["plain question"])
    and not e.fake.bad, f"mm {len(e.fake.mm)}")
with patched(VMOD.Images, "sync", lambda self, spans: None):
    e = engine()
    c = new_chat(e)
    send(c, f"{P['a.png']} what?")
    with contextlib.redirect_stdout(io.StringIO()):
        c.command("/clear")
    send(c, "plain question")
caught("chat counter-example: the set not following the sequence (an image left after /clear)", e.fake.mm != [] or bool(e.fake.bad), f"mm {len(e.fake.mm)}")


# a prefill stopped inside an image (Ctrl+C between two pieces), then the next message
class Stopper:
    def __init__(self, k):
        self.k, self.t, self.key = k, None, None

    def alive(self):
        self.k -= 1
        if self.k < 0:
            self.t = self.key = time.monotonic()
        return self.k >= 0


BIGP = put("wide.png", V.png(1280, 960, 21))  # 1200 image tokens from slot 3 of its message: a stop after 1024 is inside it
long_text = "x" * 900


def serve_stopped():
    """the same two turns on serve's Engine.chat with the same stop (a prefill cut keeps serve's own sequence: its next request
    is compared with this, not with a fresh one of the same messages, which has a newline the cut sequence has not)"""
    e = engine(ctx=16384)
    e.chunk_s = 1e-9
    s = Stopper(2)
    msgs = [{"role": "user", "content": [img_part(open(BIGP, "rb").read()), {"type": "text", "text": long_text + " describe it"}]}]
    with contextlib.redirect_stderr(io.StringIO()):
        e.chat({"messages": msgs, "max_tokens": 12, "thinking_mode": "chat"}, "cli", None, True, s.alive)
        msgs += [{"role": "assistant", "content": ""}, {"role": "user", "content": "now say more"}]
        out, _ = e.chat({"messages": msgs, "max_tokens": 12, "thinking_mode": "chat"}, "cli", None, True)
    return e.parse(out, "chat").get("content") or ""


def stopped_run(text_kept=False):
    e = engine(ctx=16384)
    e.chunk_s = 1e-9  # pieces of PF_PROBE tokens
    c = new_chat(e)
    ok1, _, err1 = send(c, f"{long_text} {BIGP} describe it", Stopper(2))
    if text_kept:  # counter-example: the conversation keeps what was typed, not the message's images
        c.msgs = [dict(m, content=" ".join(x["text"] for x in m["content"] if x["type"] == "text")) if isinstance(m["content"], list) else m
                  for m in c.msgs]
    ok2, _, err2 = send(c, "now say more")
    return e, c, ok1, ok2, err2


e, c, ok1, ok2, err2 = stopped_run()
ref_s = serve_stopped()
sess = e.store.get(c.sid)
span = sess.imgs[0] if sess and sess.imgs else (-1, 0)
say("chat: a prefill stopped inside an image (Ctrl+C), then the next message: answers as serve does after the same stop",
    ok1 and ok2 and answers(c)[0] == "" and answers(c)[1] == ref_s and not e.fake.bad
    and span[0] < 2 * serve.Engine.PF_PROBE < span[0] + span[1],
    f"{answers(c)} vs {ref_s!r}; image at {span[:2]}; {err2.strip()[-120:]}")
r = run(lambda: stopped_run(True))
caught("chat counter-example: the stopped message kept as its text, not its image (refused, or another answer)", isinstance(r, Exception) or not r[3]
       or answers(r[1])[1:] != [ref_s], r if isinstance(r, Exception) else answers(r[1]))
# context shift over image turns: 300 a's; six 70-token images and 50 b's; 300 c's in a context of 1000 (shift to 750): only
# with the images' placeholders counted does the second turn not fit with the third, so both earlier turns go (4 messages)
pics6 = [put(f"s{i}.png", V.png(64, 48, 10 + i)) for i in range(6)]


def shift_run():
    e = engine(ctx=1000)
    sts, real_chat = [], e.chat
    e.chat = lambda *a, **k: (lambda r: (sts.append(r[1]), r)[1])(real_chat(*a, **k))
    c = new_chat(e, n=4)
    with contextlib.redirect_stdout(io.StringIO()):
        c.command("/set contextshift on")
    send(c, "a" * 300)
    _, _, err_s = send(c, " ".join(pics6) + " " + "b" * 50)
    _, _, err_s2 = send(c, "c" * 300)
    return e, c, sts, err_s + err_s2


e, c, sts, err_s = shift_run()
shift = sts[-1].get("context_shift") if sts else None
say("chat: context shift drops both earlier turns (the six images' placeholders counted): none of the images left in the engine",
    len(answers(c)) == 3 and shift and shift["dropped_messages"] == 4 and e.fake.mm == [] and not e.fake.bad,
    f"shift {shift}; images in the engine {len(e.fake.mm)}; {err_s.strip()[-120:]}")
real_shift = serve.Engine.shift_turns


def shift_uncounted(self, *a):  # the count without the images: their placeholders as one pad each
    self.images_of = lambda m: []
    try:
        return real_shift(self, *a)
    finally:
        del self.images_of


with patched(serve.Engine, "shift_turns", shift_uncounted):
    e2, c2, sts2, _ = shift_run()
shift2 = sts2[-1].get("context_shift") if sts2 else None
caught("chat counter-example: the images' placeholders not counted in the shift (the image turn kept)",
       not (shift2 and shift2["dropped_messages"] == 4 and e2.fake.mm == []), f"shift {shift2}; images {len(e2.fake.mm)}")
# the 4096 x 4096 picture through a whole turn
e = engine(ctx=20000)
c = new_chat(e, n=4)
t0 = time.monotonic()
ok, _, err_c = send(c, f"{P['cap.png']} what")
ref_c = reference([CAP_CONTENT], ctx=20000, n=4)
say("files: 4096 x 4096 through a whole turn: 16384 placeholders fed with features, the answer Engine.chat's", ok and answers(c) == ref_c
    and len(e.fake.mm) == 1 and e.fake.mm[0][1] == 16384 and not e.fake.bad, f"{time.monotonic() - t0:.1f} s; {answers(c)} vs {ref_c}")
del e, c
gc.collect()
# 20 images, and the same one twice, through the engine
e = engine(ctx=8192)
c = new_chat(e, n=4)
send(c, " ".join(TWENTY) + " which is the widest?")
say("chat: 20 images in one line: 20 in the engine's set, the answer Engine.chat's", len(e.fake.mm) == 20 and not e.fake.bad
    and answers(c) == reference([[m["content"] for m in c.msgs][0]], ctx=8192, n=4), len(e.fake.mm))
e = engine()
c = new_chat(e, n=4)
send(c, f"{P['a.png']} and again {P['a.png']}")
say("chat: the same picture twice: two images, one encode", len(e.fake.mm) == 2 and e.fake.encodes == 1, f"mm {len(e.fake.mm)}, encodes {e.fake.encodes}")

# ---------------------------------------------------------------- models: no vision part, a variant not checked, --image
for label, ck, why in [("a checkpoint without its vision part", NV, "has no vision part"),
                       ("a variant whose model.json entry does not set images_checked", UNCHECKED, "entry sets images_checked"),
                       ("a model whose images go through run.py alone", DS, "takes images only in stbl/run.py --image")]:
    px = chat_cli.Pictures(ck)
    r, said = msg(f"{P['a.png']} what is it?", px)
    say(f"models: {label}: the path goes as text, one line says why", r == f"{P['a.png']} what is it?" and why in said
        and "goes to the model as text" in said and said.count("\n") == 1, said.strip())
    with patched(chat_cli.Pictures, "probe", lambda self, p: None):
        r2, said2 = msg(f"{P['a.png']} what is it?", px)
    caught(f"models counter-example ({label}): nothing said", why not in said2, said2.strip())
    g = run(lambda: px.given([P["a.png"]]))
    say(f"models: {label}: --image refused, naming the models that take images", isinstance(g, ValueError) and why in str(g)
        and "Models that take images: " + ", ".join(model_registry.image_models()) in str(g)
        and "local-inference-lab/Qwen3.8-Flash-Next-NVFP4" in str(g) and "Qwen/Qwen3.8-Flash-Next" in str(g), g)
e = engine(UNCHECKED)
r = run(lambda: e.chat({"messages": [{"role": "user", "content": [img_part(A), {"type": "text", "text": "what"}]}], "max_tokens": 4}, "x", None))
say("models: serve on a variant not checked: an image request is a 400 with the same reason, no vision call", isinstance(r, ValueError)
    and str(r) == "images: " + model_registry.images_refused(UNCHECKED) and "entry sets images_checked" in str(r)
    and e.fake.vcalls == 0 and e.vis is None, r)
h = TS.Http(e)
try:
    code, body = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": [img_part(A), {"type": "text", "text": "what"}]}], "max_tokens": 4})
    code_t, _ = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "text only"}], "max_tokens": 4})
finally:
    h.close()
say("models: serve on a variant not checked, over HTTP: 400 with the reason; text answers", code == 400 and "entry sets images_checked" in json.dumps(body)
    and code_t == 200, f"{code} {str(body)[:160]}; text {code_t}")
real_entry = model_registry.entry
with patched(model_registry, "entry", lambda t, ckpt=None, repo=None: {**real_entry(t, ckpt, repo), "images_checked": True}):
    e = engine(UNCHECKED)
    r = run(lambda: e.chat({"messages": [{"role": "user", "content": [img_part(A), {"type": "text", "text": "what"}]}], "max_tokens": 4}, "x", None))
caught("models counter-example: the variant marked checked (the image is taken)", not isinstance(r, Exception), str(r)[:80])
marks = {}
for v in ("false", 1, "true", True):
    with patched(model_registry, "entry", lambda t, ckpt=None, repo=None, v=v: {**real_entry(t, ckpt, repo), "images_checked": v}):
        marks[repr(v)] = model_registry.images_refused(UNCHECKED)
say("models: images_checked must be JSON true (\"false\", 1, \"true\" are no mark)", all(marks[k] for k in ("'false'", "1", "'true'"))
    and marks["True"] is None, marks)


def images_refused_truthy(ckpt):  # images_refused with any true value a mark
    mod = model_registry.vision_module(ckpt)
    if mod is None or mod.missing(ckpt):
        return "no vision part"
    return None if model_registry.entry(model_registry.model_type(ckpt), ckpt).get("images_checked") else "not checked"


with patched(model_registry, "entry", lambda t, ckpt=None, repo=None: {**real_entry(t, ckpt, repo), "images_checked": "false"}):
    truthy = images_refused_truthy(UNCHECKED)
caught("models counter-example: any true value a mark (images_checked \"false\" lets images in)", truthy is None, truthy)
BADPRE = ckpt_dir("ckpt-badpre", files=("chat_template.jinja",))  # a preprocessor_config.json that lacks size
pre_bad = json.load(open(os.path.join(CK, "preprocessor_config.json")))
pre_bad.pop("size", None)
json.dump(pre_bad, open(os.path.join(BADPRE, "preprocessor_config.json"), "w"))
pb = run(lambda: chat_cli.Pictures(BADPRE))
rb, saidb = msg(f"{P['a.png']} what is it?", pb) if isinstance(pb, chat_cli.Pictures) else (pb, "")
say("models: an image checkpoint whose preprocessor_config.json lacks size: text still goes, one line says why",
    isinstance(pb, chat_cli.Pictures) and rb == f"{P['a.png']} what is it?" and "do not read" in saidb, f"{pb!r} {saidb.strip()[:120]}")


def pictures_unguarded(self, ckpt):  # Pictures.__init__ with the processor's settings read unguarded
    self.why = model_registry.images_refused(ckpt)
    if self.why is None:
        self.VP = model_registry.vision_module(ckpt).VP
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
        self.cfg = self.VP.Config(json.load(open(os.path.join(ckpt, "preprocessor_config.json"))), cfg["image_token_id"])


with patched(chat_cli.Pictures, "__init__", pictures_unguarded):
    pbo = run(lambda: chat_cli.Pictures(BADPRE))
caught("models counter-example: the settings read unguarded (that checkpoint's run fails before any text)", isinstance(pbo, Exception), repr(pbo)[:100])
# --image: with the first message only, before the named ones
e = engine()
c = new_chat(e, image=None)
err = io.StringIO()
with contextlib.redirect_stderr(err):
    c.extra = PX.given([P["one.png"]])
send(c, f"{P['a.png']} compare")
send(c, "more")
users = [m["content"] for m in c.msgs if m["role"] == "user"]
say("--image: with the first message, before the images it names; not with the next", users == [[img_part(open(P["one.png"], "rb").read()), img_part(A),
    {"type": "text", "text": "compare"}], "more"] and "Added image" in err.getvalue(), str(users)[:160])
g = run(lambda: PX.given([P["fake.png"]]))
g2 = run(lambda: PX.given([os.path.join(IMG, "missing.png")]))
g3 = run(lambda: PX.given([P["over.png"]]))
say("--image: not an image / no such file: refused with why; 4097 x 4096 taken (resized as the official processor does)",
    isinstance(g, ValueError) and "not a PNG" in str(g) and isinstance(g2, ValueError) and "no such file" in str(g2)
    and not isinstance(g3, Exception), f"{g} | {g2} | {g3!r}"[:300])

# ---------------------------------------------------------------- libs: Pillow missing
VP = VMOD.VP
saved = {k: sys.modules.get(k) for k in ("PIL", "PIL.Image", "PIL.ImageOps")}
for k in saved:
    sys.modules[k] = None  # import raises ImportError
VP._LIBS = None
try:
    with patched(VP, "load", V.REAL["load"]), patched(VP, "libs", V.REAL["libs"]):
        e = engine()
        c = new_chat(e)
        ok_t, _, err_t = send(c, f"{P['a.png']} what")
        with patched(VP, "PIP_GROUP", None):  # a model without its dependency group: no command
            ok_t2, _, err_t2 = send(new_chat(engine()), f"{P['a.png']} what")
        g = run(lambda: PX.given([P["a.png"]]))
finally:
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v
    VP._LIBS = None
say("libs: Pillow missing: serve's words and the model's group command, nothing sent", not ok_t and "images need Pillow" in err_t
    and "-m pip install -e '.[qwen-images]'" in err_t and c.msgs == [] and isinstance(g, ValueError) and "images need" in str(g), err_t.strip())
caught("libs counter-example: a model without its dependency group: the refusal names what is missing, no group command",
       "pip install -e" not in err_t2 and "images need Pillow" in err_t2, err_t2.strip()[-80:])
os.environ["STBL_IMAGE_BACKEND"] = "pil"
VP._LIBS = None
try:
    with patched(VP, "load", V.REAL["load"]), patched(VP, "libs", V.REAL["libs"]), patched(VP, "patches", V.REAL["patches"]):
        e = engine()
        c = new_chat(e)
        ok_p, _, err_p = send(c, f"{P['a.png']} what")
        sent_p = c.msgs[:1]
        saved = {k: sys.modules.get(k) for k in ("PIL", "PIL.Image", "PIL.ImageOps")}
        for k in saved:
            sys.modules[k] = None
        VP._LIBS = None
        try:
            c2 = new_chat(engine())
            ok_n, _, err_n = send(c2, f"{P['a.png']} what")
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
finally:
    os.environ.pop("STBL_IMAGE_BACKEND", None)
    VP._LIBS = None
say("libs: STBL_IMAGE_BACKEND=pil (the real vision_pre, Pillow and NumPy): the picture sent and answered", ok_p and len(sent_p) == 1
    and isinstance(sent_p[0].get("content"), list) and e.fake.encodes == 1, err_p.strip()[-120:])
say("libs: pil without Pillow: serve's words and its pip command, nothing sent", not ok_n and "images need Pillow" in err_n
    and "-m pip install -e '.[qwen-images]'" in err_n and c2.msgs == [], err_n.strip())


# ---------------------------------------------------------------- stress: 200 turns
def fds():
    return len(os.listdir("/dev/fd"))


LEAK = []
WHOLE = {**{s: i for i, s in enumerate(TS.SPECIAL)}, **V.VSPECIAL}  # the strings that are one token each


def encode(self, text, add_special_tokens=True, parts=re.compile("(" + "|".join(map(re.escape, WHOLE)) + ")")):
    """FakeTokV.encode's tokens, the text between two of WHOLE in one step: tracemalloc makes a loop over each character of 200 turns slow"""
    return [t for p in parts.split(text) for t in ((WHOLE[p],) if p in WHOLE else [TS.BASE + ord(x) for x in p])]


def stress(clear_every=0, leak=False):
    """200 turns with an image each (five pictures in turn) in one chat; (turn, fds, traced bytes, the messages' JSON bytes) at
    turns 50, 100, 150, 200"""
    e = engine(ctx=40000)
    c = new_chat(e, n=4)
    e.tok.encode = types.MethodType(encode, e.tok)
    logits = e.model.logits
    e.model.logits = lambda ctx: logits(ctx[-64:])  # (the stand-in model's own work, not the code under test)
    pics = [put(f"r{i}.png", V.png(48, 48, 300 + i)) for i in range(5)]
    real_take = chat_cli.Pictures.take
    if leak:  # counter-example: each picture read kept, its file left open
        chat_cli.Pictures.take = lambda self, p: (LEAK.append((open(p, "rb"), open(p, "rb").read())), real_take(self, p))[1]
    marks = []
    try:
        gc.collect()
        tracemalloc.start()
        for t in range(1, 201):
            e.fake.prefills = []  # the stand-in's own record of every prefill: not the code under test
            ok, _, err = send(c, f"{pics[t % 5]} turn {t}: what changed?")
            if not ok:
                return None, f"turn {t}: {err.strip()[-200:]}"
            if clear_every and t % clear_every == 0:
                with contextlib.redirect_stdout(io.StringIO()):
                    c.command("/clear")
            if t % 50 == 0:
                gc.collect()
                marks.append((t, fds(), tracemalloc.get_traced_memory()[0], len(json.dumps(c.msgs))))
    finally:
        tracemalloc.stop()
        chat_cli.Pictures.take = real_take
    return marks, e


t0 = time.monotonic()
m1, e1 = stress()
dt1 = time.monotonic() - t0
if m1 is None:
    say("stress: 200 turns with an image each", False, e1)
else:
    (t50, f50, b50, j50), (t200, f200, b200, j200) = m1[0], m1[-1]
    per, own = (b200 - m1[1][2]) / 100, (j200 - m1[1][3]) / 100
    say("stress: 200 turns with an image each in one conversation: open files the same; Python memory grows with the conversation only",
        f50 == f200 and not e1.fake.bad and per <= 3 * own + 4096, f"{dt1:.0f} s; fds {[x[1] for x in m1]}; traced MB {[round(x[2] / 2**20, 2) for x in m1]}; "
        f"turns 100-200: {per / 1024:.1f} KiB a turn, the messages' own {own / 1024:.1f} KiB")
t0 = time.monotonic()
m2, e2 = stress(clear_every=10)
if m2 is None:
    say("stress: 200 turns with /clear every 10", False, e2)
else:
    grow = max(x[2] for x in m2[1:]) - m2[1][2]
    say("stress: 200 turns with /clear every 10: open files the same; Python memory flat from turn 100 (< 256 KiB)",
        len({x[1] for x in m2}) == 1 and grow < 256 << 10, f"{time.monotonic() - t0:.0f} s; fds {[x[1] for x in m2]}; traced KiB {[round(x[2] / 1024) for x in m2]}")
m3, _ = stress(clear_every=10, leak=True)
caught("stress counter-example: each picture kept and its file left open", m3 is None or len({x[1] for x in m3}) > 1
       or max(x[2] for x in m3[1:]) - m3[1][2] >= 256 << 10, [(x[1], round(x[2] / 1024)) for x in m3] if m3 else m3)
for f, _ in LEAK:
    f.close()
LEAK.clear()
del e1, e2
gc.collect()

# ---------------------------------------------------------------- terminal: real stblarge processes
spec = importlib.util.spec_from_file_location("tcr", os.path.join(HERE, "test_cli_run.py"))
tcr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tcr)
tcr.THIS = THIS  # Term runs this file's --child
SO = os.path.join(OUT, "libstbl.so")
open(SO, "wb").write(b"fake")
base_env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "FAKE_", "XDG_", "CLI_", "PYTHONDONTWRITE"))}
base_env.update({"HOME": HOME, "TERM": "xterm", "PYTHONPYCACHEPREFIX": os.path.join(OUT, "pycache"), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CLI_SO": SO})


COPIES_OFF = {sw: "0" for s in model_registry.entry(model_registry.model_type(CK), CK).get("convert") or []  # no copy made or read
              for sw in ([s["switch"]] if isinstance(s.get("switch"), str) else s.get("switch") or [])}


def term(ck, *args, **env):
    return tcr.Term(TREE, ["run", ck, "-n", "12", "--state-dir", os.path.join(OUT, "tstate"), *args],
                    {**base_env, **COPIES_OFF, **{k: str(v) for k, v in env.items()}})


def esc(p):
    """a path as macOS Terminal types a dropped file: backslashes before spaces and the shell's specials, then a space"""
    return re.sub(r"([ '\"()\\&;|<>$`!*?\[\]{}#~])", r"\\\1", p) + " "


def first_line(s):
    return (s.split("\n")[0] or "")[:30]


ref_t = reference([[img_part(B), {"type": "text", "text": "what is in it"}], "and the colours?",
                   [img_part(B), img_part(A), {"type": "text", "text": "compare"}]])
t = term(CK)
ok = t.expect(r"send a message") is not None and t.expect(r">>> ") is not None
t.send(esc(P["b c.png"]) + "what is in it\r")
m_add = t.expect(r"Added image '([^']*)' \((\d+) x (\d+) pixels, resized to (\d+) x (\d+): (\d+) image tokens\)")
ok1 = m_add is not None and m_add[1] == P["b c.png"] and t.expect(re.escape(first_line(ref_t[0])), 30) is not None and t.expect(r">>> ", 30) is not None
t.send("and the colours?\r")
ok2 = t.expect(re.escape(first_line(ref_t[1])), 30) is not None and t.expect(r">>> ", 30) is not None
t.send(f"'{P['b c.png']}' {esc(P['a.png'])}compare\r")
ok3 = t.expect(r"Added image '[^']*b c\.png'", 30) is not None and t.expect(r"Added image '[^']*a\.png'", 30) is not None \
    and t.expect(re.escape(first_line(ref_t[2])), 30) is not None and t.expect(r">>> ", 30) is not None
t.send("/bye\r")
rc = t.wait()
say("terminal: a dropped file (escaped path) starting the line, a text turn, two files (one quoted): the answers of the same messages",
    ok and ok1 and ok2 and ok3 and rc == 0 and "Unknown command" not in t.text, f"{ok} {ok1} {ok2} {ok3} rc {rc}; {t.text[-300:]!r}")
t = term(CK, CLI_BROKEN="first")
t.expect(r">>> ")
t.send(esc(P["b c.png"]) + "what is in it\r")
hit = t.expect(r"Unknown command", 20)
t.send("/bye\r")
t.wait()
caught("terminal counter-example: a line starting with a dropped file read as a / command", hit is not None, t.text[-160:])
ref_p = reference([[img_part(A), {"type": "text", "text": "describe"}]])
t = term(CK, "-p", f"describe {P['a.png']}")
rc = t.wait(60)
say("terminal: -p with a path: the image sent, the answer, exit 0", rc == 0 and "Added image" in t.text and first_line(ref_p[0]) in t.text,
    f"rc {rc}; {t.text[-200:]!r}")
t = term(CK, "--image", P["a.png"], "-p", "describe")
rc = t.wait(60)
say("terminal: --image with -p: the same request, the same answer", rc == 0 and first_line(ref_p[0]) in t.text, f"rc {rc}; {t.text[-200:]!r}")
t0 = time.monotonic()
t = term(NV, "--image", P["a.png"], "-p", "describe")
rc = t.wait(60)
say("terminal: --image on a model without images: exit 2 before the load, why and which models take images", rc == 2
    and "has no vision part" in t.text and "Models that take images" in t.text and "loaded" not in t.text, f"rc {rc}; {time.monotonic() - t0:.1f} s; {t.text[-240:]!r}")
t = term(CK, "-p", f"what about {P['over.png']}")
rc = t.wait(60)
say("terminal: -p with over.png (4097 x 4096): taken, resized to 4096 x 4096 as the official processor does, answered", rc == 0
    and "resized to 4096 x 4096: 16384 image tokens" in t.text and " loaded" in t.text, f"rc {rc}; {t.text[-200:]!r}")
for name, words in [("fake.png", "not a PNG, JPEG, GIF or WebP"), ("trunc.png", "image: cannot decode")]:
    t = term(CK, "-p", f"what about {P[name]}")
    rc = t.wait(60)
    say(f"terminal: -p with {name}: serve's words before the model is loaded, exit 1", rc == 1 and words in t.text and " loaded" not in t.text,
        f"rc {rc}; {t.text[-200:]!r}")
t = term(CK, "--image", P["trunc.png"], "-p", "what")
rc = t.wait(60)
say("terminal: --image that does not decode: exit 2 before the load", rc == 2 and "cannot decode" in t.text and " loaded" not in t.text,
    f"rc {rc}; {t.text[-200:]!r}")
t = term(CK, "-p", f"what about {P['trunc.png']}", CLI_BROKEN="preload")
rc = t.wait(60)
caught("terminal counter-example: -p's images not decoded before the load (the model loads first)", " loaded" in t.text, f"rc {rc}; {t.text[-160:]!r}")


def ctrl_c_images(where, *args, n_keys=2, **env):
    """Ctrl+C (n_keys times) while a message's picture is read or made ready: (said how often and what, at once, then: the turn stopped, how
    many tokens it gave; the next message answered)"""
    mark = os.path.join(OUT, f"slow-{len(os.listdir(OUT))}")
    t = term(CK, "--verbose", *args, CLI_SLOW=f"{where}:{mark}", **env)
    t.expect(r">>> ")
    t.ready()
    t.send(esc(P["a.png"]) + "describe\r")
    t0 = time.monotonic()
    while not os.path.isfile(mark) and time.monotonic() - t0 < 60:
        t.pump(0.05)
    t0 = time.monotonic()
    for _ in range(n_keys):
        t.wait_quiet(0.3)
        t.send("\x03")
    m = t.expect(r"stopping once ([a-z ]+) \(Ctrl\+C\)", 1) if n_keys else None
    dt = time.monotonic() - t0
    g = t.expect(r"generation (\d+) tokens", 60)
    stopped = t.expect(r"stopped \(Ctrl\+C\)", 1) is not None
    t.expect(r">>> ", 30)
    t.send("go on\r")
    after = t.expect(r"generation (\d+) tokens", 60)
    t.expect(r">>> ", 30)
    t.send("/bye\r")
    rc = t.wait()
    return {"said": t.text.count("stopping once"), "what": m and m[1], "at_once": dt < 1.6, "tokens": g and int(g[1]), "stopped": stopped,
            "next": bool(after and int(after[1]) > 1), "rc": rc, "trace": "Traceback" in t.text}


for args, what in (((), "the whole prompt is read"), (("--prefill-chunk-s", "3"), "the images are ready")):
    for where in ("take", "prepare"):
        r = ctrl_c_images(where, *args)
        say(f"terminal: Ctrl+C twice while a picture is {'read' if where == 'take' else 'made ready'} {' '.join(args)}: said once, at once; the turn stops, the next message is answered",
            r["said"] == 1 and r["what"] == what and r["at_once"] and r["stopped"] and r["tokens"] in (0, 1) and r["next"] and r["rc"] == 0 and not r["trace"], r)
r = ctrl_c_images("take", n_keys=0)
say("terminal: no Ctrl+C: nothing said", r["said"] == 0 and not r["stopped"] and r["next"] and r["rc"] == 0, r)
r = ctrl_c_images("take", n_keys=1, CLI_BROKEN="waits")
caught("terminal counter-example: nothing said while a picture is read", r["what"] is None and r["stopped"], r)
ref_n = reference([f"describe {P['a.png']}"], ck=NV)
t = term(NV, "-p", f"describe {P['a.png']}")
rc = t.wait(60)
say("terminal: a model without images, -p with a path: one line says why, the path goes as text (the text-only answer)", rc == 0
    and "goes to the model as text" in t.text and first_line(ref_n[0]) in t.text, f"rc {rc}; {t.text[-200:]!r}")

print(f"test_cli_images: {RES['fail']} failed, {RES['uncaught']} counter-examples not caught")
sys.exit(1 if RES["fail"] or RES["uncaught"] else 0)
