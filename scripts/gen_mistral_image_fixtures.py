# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""Writes stbl/testdata/NemoChonk-Nano-95B-A7B-Preview/image_ref.json, the official pixel values that stbl/test_mistral_images.py
checks models/mistral_large5/vision_pre.py against: for each generated image below, what Mistral's vLLM fork gives the vision
tower, computed by the fork's own code (not a dependency of the engine or of the tests: run this in the fork's environment, with
vllm, torch, mistral_common, Pillow and OpenCV):

  python3 scripts/gen_mistral_image_fixtures.py ~/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json

The official path: vllm/multimodal/media/image.py ImageMediaIO(image_mode="RGB").load_bytes (the chat server's loader: Pillow,
EXIF orientation, RGB on white), then vllm/transformers_utils/processors/pixtral.py MistralCommonImageProcessor (mistral_common's
ImageEncoder: token grid, OpenCV INTER_AREA resize, CLIP normalization), the tensor cast to BF16 as the tower casts it. Each case
keeps its image's description (make() builds it again in the test), the sha256 of its encoded bytes as this Pillow wrote them, the
grid, the image's token ids, and the sha256 of the BF16 bits [3][H][W]. A lossy image (JPEG, lossy WebP) decodes to what its
encoder wrote, which another Pillow may write otherwise: the small ones keep their bytes here ("b64"), the large ones are checked
only where the test's Pillow writes the same bytes. A case the official loader refuses keeps its error.

  --check FILE...   prints the official grid and BF16 sha256 of image files instead (stbl/test_mistral_images.py --official runs
                    this on images it generates, many more than the fixture keeps)
"""

import argparse
import base64
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "stbl", "testdata", "NemoChonk-Nano-95B-A7B-Preview", "image_ref.json")
KEEP_BYTES = 24 << 10  # a lossy image's bytes kept in the fixture up to this size


def pattern(w, h, seed, ch):
    """uint8 [h][w][ch]: gradients, stripes and a product term (deterministic integer arithmetic: no random generator, whose
    streams may change between numpy versions)"""
    import numpy as np
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    out = np.empty((h, w, ch), np.uint8)
    for c in range(ch):
        a, b, k = 3 + 2 * c + seed % 5, 7 + c * 3 + seed % 3, 11 + seed + 5 * c
        v = (x * 255 // max(w - 1, 1)) * (c + 1) + (y * 255 // max(h - 1, 1)) * (3 - c % 3) + ((x * a + y * b) // 4 % 32) * 3 \
            + ((x * y * k) >> 5) % 23 + seed * 17
        out[..., c] = (v & 255).astype(np.uint8)
    return out


def make(spec):
    """the encoded bytes of an image described by spec: fmt (PNG, JPEG, GIF, WEBP), mode, w, h, seed, and optionally exif (an
    orientation), quality, lossless (WebP), trns (a transparency entry: P, L or RGB PNG, GIF)"""
    import numpy as np
    from PIL import Image
    w, h, seed, mode, fmt = spec["w"], spec["h"], spec.get("seed", 0), spec["mode"], spec["fmt"]
    if mode in ("RGB", "RGBA", "CMYK"):
        im = Image.fromarray(pattern(w, h, seed, len(mode)), mode)
    elif mode in ("L", "LA"):
        a = pattern(w, h, seed, len(mode))
        im = Image.fromarray(a[..., 0], "L") if mode == "L" else Image.fromarray(a, "LA")
    elif mode == "P":
        im = Image.frombytes("P", (w, h), pattern(w, h, seed, 1)[..., 0].tobytes())
        pal = []
        for i in range(256):
            pal += [(i * 7 + seed) % 256, (i * 13 + 5) % 256, 255 - i]
        im.putpalette(pal)
    elif mode == "1":
        bits = (pattern(w, h, seed, 1)[..., 0] > 127)
        im = Image.frombytes("1", (w, h), np.packbits(bits, axis=1).tobytes())
    elif mode == "I;16":
        a = pattern(w, h, seed, 2).astype(np.uint16)
        im = Image.frombytes("I;16", (w, h), ((a[..., 0] << 8) | a[..., 1]).astype("<u2").tobytes())
    else:
        raise ValueError(mode)
    kw = {}
    if spec.get("trns") is not None:
        kw["transparency"] = spec["trns"]
    if spec.get("exif"):
        ex = Image.Exif()
        ex[0x0112] = spec["exif"]
        kw["exif"] = ex.tobytes()
    if fmt == "JPEG":
        kw["quality"] = spec.get("quality", 90)
    if fmt == "WEBP":
        kw.update(lossless=spec.get("lossless", True), quality=spec.get("quality", 80), exact=True)
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def cases():
    """the fixture's images: sizes from 1 x 1 past max_image_size, aspect ratios to the extremes, every mode the formats give,
    EXIF orientations, transparency"""
    S = []

    def add(fmt, mode, w, h, **k):
        S.append({"fmt": fmt, "mode": mode, "w": w, "h": h, "seed": len(S), **k})
    for w, h in [(1, 1), (2, 3), (27, 29), (28, 28), (29, 27), (55, 57), (100, 30), (333, 777), (1000, 999), (1539, 1541),
                 (1540, 1540), (1541, 1541), (1600, 1200), (2048, 512), (512, 2048), (3080, 3080), (1, 1540), (1540, 1),
                 (1, 3000), (3000, 1), (3081, 2), (4000, 30), (30, 4001), (2001, 1999), (1555, 13)]:
        add("PNG", "RGB", w, h)
    for mode in ("RGBA", "LA", "L", "P", "1", "I;16"):
        add("PNG", mode, 61, 45)
        add("PNG", mode, 1700, 400)
    add("PNG", "P", 70, 33, trns=5)
    add("PNG", "L", 70, 33, trns=200)
    add("PNG", "RGB", 70, 33, trns=(0, 0, 0))
    for o in range(1, 9):
        add("PNG", "RGB", 90, 40, exif=o)
    add("PNG", "RGBA", 1800, 900, exif=6)
    add("GIF", "P", 80, 50)
    add("GIF", "P", 80, 50, trns=3)
    add("GIF", "L", 1600, 90)
    add("WEBP", "RGB", 64, 48)
    add("WEBP", "RGBA", 64, 48)
    add("WEBP", "RGB", 1700, 1000)
    add("WEBP", "RGBA", 2100, 300)
    add("WEBP", "RGB", 48, 64, lossless=False, quality=70)
    for mode in ("RGB", "L", "CMYK"):
        add("JPEG", mode, 45, 70)
    for o in (3, 6, 8):
        add("JPEG", "RGB", 40, 24, exif=o)
    add("JPEG", "RGB", 1800, 1300, quality=85)
    add("JPEG", "L", 3000, 200)
    return S


def lossy(spec):
    return spec["fmt"] == "JPEG" or (spec["fmt"] == "WEBP" and not spec.get("lossless", True))


class Official:
    """the fork's loader and processor"""

    def __init__(self, tekken):
        os.environ.setdefault("VLLM_PLUGINS", "")
        import torch
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from vllm.multimodal.media.image import ImageMediaIO
        from vllm.transformers_utils.processors.pixtral import MistralCommonImageProcessor
        self.torch = torch
        self.enc = MistralTokenizer.from_file(tekken).instruct_tokenizer.image_encoder
        self.proc = MistralCommonImageProcessor(self.enc)
        self.io = ImageMediaIO  # a new one an image, as the connector makes one a request (_image_io)

    def __call__(self, data):
        from mistral_common.protocol.instruct.chunk import ImageChunk
        try:
            im = self.io(image_mode="RGB").load_bytes(data).media
            t = self.proc(im)["images"][0]
            tokens = self.enc(ImageChunk(image=im)).tokens
        except Exception as e:  # noqa: BLE001  (the official refusal is the answer)
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        bits = t.to(self.torch.bfloat16).contiguous().view(self.torch.int16).numpy().tobytes()
        c, H, W = t.shape
        img, brk = self.enc.special_ids.img, self.enc.special_ids.img_break
        rows = sum(1 for x in tokens if x != img)
        return {"grid": [rows, len(tokens) // rows - 1], "shape": [c, H, W], "size": list(im.size),
                "tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(), "n_tokens": len(tokens),
                "bf16_sha256": hashlib.sha256(bits).hexdigest(), "breaks": sum(1 for x in tokens if x == brk)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tekken", help="the checkpoint's tekken.json")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", nargs="*", help="image files: print the official result of each as JSON lines")
    a = ap.parse_args()
    off = Official(a.tekken)
    if a.check is not None:
        for p in a.check:
            print(json.dumps({"file": p, **off(open(p, "rb").read())}), flush=True)
        return 0
    import importlib.metadata
    import cv2
    import PIL
    out = {"vllm": importlib.metadata.version("vllm"), "mistral_common": importlib.metadata.version("mistral_common"),
           "pillow": PIL.__version__, "opencv": cv2.__version__, "image": json.load(open(a.tekken))["image"], "cases": []}
    for spec in cases():
        data = make(spec)
        case = {"spec": spec, "bytes_sha256": hashlib.sha256(data).hexdigest(), **off(data)}
        if lossy(spec) and len(data) <= KEEP_BYTES:
            case["b64"] = base64.b64encode(data).decode()
        out["cases"].append(case)
        print(f"{spec['fmt']} {spec['mode']} {spec['w']}x{spec['h']}{' exif ' + str(spec['exif']) if spec.get('exif') else ''}: "
              f"{case.get('grid', case.get('error'))}", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=0)
        f.write("\n")
    print(f"wrote {a.out}: {len(out['cases'])} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
