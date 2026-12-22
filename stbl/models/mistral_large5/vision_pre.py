# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
# Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project)
# and mistral_common (github.com/mistralai/mistral-common, Mistral AI), Apache License 2.0: the image loading and preprocessing
# below, rewritten for this engine; this file is distributed under AGPL-3.0 with the rest of the repository.
"""NemoChonk-Nano-95B-A7B-Preview's image preprocessing and image-token layout, without PyTorch: the official path's own library
calls (Pillow, OpenCV, numpy), in the official order.
  bytes      stbl/vision_decode.py's checks before decoding: a data:image/... URL or base64 of at most MAX_B64 characters; a
             PNG, JPEG, GIF or WebP whose header gives its size; one frame (an animated GIF or WebP is refused: the official
             loader would take its first frame); at most PIL_MAX_PX pixels (vLLM's VLLM_MAX_IMAGE_PIXELS default, 178,956,970,
             which is also Pillow's own DecompressionBombError bound)
  decode     vLLM's ImageMediaIO.load_bytes with its default Pillow backend (vllm/multimodal/media/image.py, image.py): Image.open
             (the formats above), ImageOps.exif_transpose (an error in it ignored), load, then convert_image_mode(RGB, white):
             an image with transparency (RGBA, LA, PA, or a transparency entry) converted to RGBA and pasted onto white through
             its alpha, any other convert("RGB")
  pixels     mistral_common's ImageEncoder (tokens/tokenizers/image.py; vLLM's MistralCommonImageProcessor calls it on that
             image): the token grid (_image_to_num_tokens: a side over max_image_size scaled down by Python's round, at least 1;
             w_tok = (w - 1) // (patch * merge) + 1, h_tok alike), _convert_to_rgb (nothing left to do on an RGB image),
             cv2.resize of the float32 RGB array to (w_tok, h_tok) x patch * merge pixels with INTER_AREA, / 255, - mean, / std
             (CLIP's, in float32), channels first; kept as BF16 bits (the tower's patches.to(bfloat16), round to nearest even)
  tokens     ([IMG] * w_tok + [IMG_BREAK]) * h_tok, the last [IMG_BREAK] replaced by [IMG_END] (ImageEncoder.__call__); only the
             [IMG] positions take the tower's features (vLLM's PromptUpdateDetails.select_token_id)
The resize is OpenCV's own (opencv-python-headless): INTER_AREA on float32 runs three different code paths (an integer factor, a
fractional downscale, and a bilinear path for any side scaled up) with SIMD sums; calling the same function is the way to get the
official bits on every scale. STBL_IMAGE_BACKEND does not change these pixels: the official processor has this one path (vLLM's
torchcodec backend is opt-in there, and differs only on images this path decodes the same). A value other than torchvision or pil
is still an error, as on the other models. Pillow, numpy and OpenCV are imported on the first image only (libs())."""
import importlib.util
import io
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(_HERE, os.pardir, os.pardir, "vision_decode.py"))
_VD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VD)

check_b64, header_size, structure = _VD.check_b64, _VD.header_size, _VD.structure
MAX_B64 = _VD.MAX_B64
PIL_MAX_PX = _VD.PIL_MAX_PX  # vLLM's VLLM_MAX_IMAGE_PIXELS default (vllm/envs.py): 178,956,970
PIP_GROUP = "mistral-images"  # pyproject.toml's group with this model's image libraries (the refusal's install command)
IMG, IMG_BREAK, IMG_END = "[IMG]", "[IMG_BREAK]", "[IMG_END]"
FORMATS = ("PNG", "JPEG", "GIF", "WEBP")  # the four whose size vision_decode reads before decoding; all four in vLLM's allowlist
# mistral_common tokens/tokenizers/image.py DATASET_MEAN, DATASET_STD (RGB)
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
WHITE = (255, 255, 255)  # vLLM's rgba_background_color default
_LIBS = None


def backend():
    """the decoder, for the caches' keys: the official path's one (STBL_IMAGE_BACKEND read and checked, not used: ValueError for a
    value that is neither torchvision nor pil)"""
    _VD.backend()
    return "pil"


def libs():
    """(PIL.Image, PIL.ImageOps, numpy, cv2), imported on the first image and kept: ValueError naming what is missing and the
    command that installs it"""
    global _LIBS
    if _LIBS is None:
        Image, ImageOps, np = _VD.make_libs("pil", PIP_GROUP)
        try:
            import cv2
        except ImportError:
            raise ValueError("images on this model need OpenCV (opencv-python-headless) for the official resize (the serve runs "
                             "text-only without it)" + _VD.install_hint(["opencv-python-headless"], PIP_GROUP)) from None
        _LIBS = (Image, ImageOps, np, cv2)
    return _LIBS


class Config:
    """tekken.json's "image" settings (mistral_common ImageConfig: image_patch_size, max_image_size, spatial_merge_size) and the
    ids of [IMG], [IMG_BREAK], [IMG_END]. image_token_id: [IMG], the one placeholder an image has in chat.py's ids before
    expand(); max_px: the pixels taken before decoding (PIL_MAX_PX)"""

    def __init__(self, image, special):
        self.patch, self.max_size = int(image["image_patch_size"]), int(image["max_image_size"])
        self.merge = int(image.get("spatial_merge_size", 1))
        if self.patch <= 0 or self.max_size <= 0 or self.merge <= 0:
            raise ValueError(f"tekken.json image settings {image}: sizes must be positive")
        self.cell = self.patch * self.merge  # pixels of one image token a side
        self.image_token_id, self.break_id, self.end_id = int(special[IMG]), int(special[IMG_BREAK]), int(special[IMG_END])
        self.max_px = PIL_MAX_PX


_TEKKEN = {}


def tekken_image(ckpt):
    """(tekken.json's "image" settings or None, its special tokens {text: id}); KeyError naming a missing one"""
    path = os.path.join(ckpt, "tekken.json")
    if path not in _TEKKEN:
        with open(path) as f:
            d = json.load(f)
        _TEKKEN[path] = (d.get("image"), {t["token_str"]: int(t["rank"]) for t in d.get("special_tokens", [])})
    image, special = _TEKKEN[path]
    for t in (IMG, IMG_BREAK, IMG_END):
        if t not in special:
            raise KeyError(f"tekken.json has no {t}")
    return image, special


def config(ckpt):
    image, special = tekken_image(ckpt)
    if not image:
        raise KeyError("tekken.json has no image settings")
    return Config(image, special)


def grid_of(height, width, cfg):
    """(h_tok, w_tok): ImageEncoder._image_to_num_tokens for an image of width x height (Python's round: half to even)"""
    w, h = width, height
    ratio = max(h / cfg.max_size, w / cfg.max_size)
    if ratio > 1:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    return (h - 1) // cfg.cell + 1, (w - 1) // cfg.cell + 1


def image_tokens(grid, cfg=None):
    """the ids an image takes in the prompt: a row of [IMG] and its [IMG_BREAK] (the last one [IMG_END]) per row"""
    h, w = grid
    return h * (w + 1)


def features(grid):
    """the tower's output rows: one an [IMG]"""
    h, w = grid
    return h * w


def layout(grid, cfg):
    """an image's ids: ([IMG] * w_tok + [IMG_BREAK]) * h_tok, the last [IMG_END]"""
    h, w = grid
    ids = ([cfg.image_token_id] * w + [cfg.break_id]) * h
    ids[-1] = cfg.end_id
    return ids


def check(raw, max_px=None):
    """vision_decode.check_input on the Pillow loader: the format, size and frames, PIL_MAX_PX"""
    return _VD.check_input(raw, "pil")


def raw_of(src, max_px=None):
    raw = _VD.raw_of(src, None)
    check(raw)
    return raw


def decode(raw):
    """bytes -> an RGB Pillow image as vLLM's ImageMediaIO.load_bytes (Pillow backend, image_mode RGB) gives it (ValueError: a
    400)"""
    Image, ImageOps = libs()[:2]
    try:
        im = Image.open(io.BytesIO(raw), formats=FORMATS)
        try:  # vllm/multimodal/image.py normalize_image: contextlib.suppress(Exception)
            im = ImageOps.exif_transpose(im)
        except Exception:  # noqa: BLE001
            pass
        im.load()
        # convert_image_mode(im, "RGB", WHITE): _has_transparency, then rgba_to_rgb
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in getattr(im, "info", {}):
            if im.mode != "RGBA":
                im = im.convert("RGBA")
            out = Image.new("RGB", im.size, WHITE)
            out.paste(im, mask=im.split()[3])
            return out
        return im if im.mode == "RGB" else im.convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e


def to_rgb(im):
    """mistral_common's _convert_to_rgb: an image not in RGB composited over white through RGBA (decode gives RGB already)"""
    Image = libs()[0]
    if im.mode == "RGB":
        return im
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, "WHITE")
    bg.paste(im, (0, 0), im)
    return bg.convert("RGB")


def bf16_bits(x):
    """fp32 numpy array -> its BF16 bits (round to nearest even, as torch's .to(bfloat16) of finite values), uint16"""
    np = libs()[2]
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def pixels_f32(im, cfg):
    """an RGB Pillow image -> (float32 [3][H][W], (h_tok, w_tok)): ImageEncoder's transform_image as it computes it"""
    _, _, np, cv2 = libs()
    w, h = im.size
    g = grid_of(h, w, cfg)
    a = np.array(to_rgb(im), dtype=np.float32)
    a = cv2.resize(a, (g[1] * cfg.cell, g[0] * cfg.cell), interpolation=cv2.INTER_AREA)
    # mistral_common normalize: np.divide by float32 255 in float32, then -= mean, /= std as float32 arrays
    a = np.divide(a, np.float32(255.0), dtype=np.float32)
    a -= np.asarray(MEAN, dtype=np.float32)
    a /= np.asarray(STD, dtype=np.float32)
    return a.transpose(2, 0, 1), g


def pixels(im, cfg):
    """an RGB Pillow image -> (BF16 bits [3][H][W] contiguous, (h_tok, w_tok)): the tower's input"""
    np = libs()[2]
    a, g = pixels_f32(im, cfg)
    return np.ascontiguousarray(bf16_bits(a)), g


def load(src, max_px=None):
    """a data URL or bare base64 string -> the decoded RGB Pillow image, after raw_of's checks"""
    return decode(raw_of(src))


def picture(raw, cfg):
    """the terminal's line for an image file's bytes (chat_cli.Pictures.take): (width, height, resized width, height, image ids),
    before decoding (the EXIF orientation is not read: the sizes of an image it turns are said unturned); ValueError, a 400"""
    w, h = check(raw)
    g = grid_of(h, w, cfg)
    return w, h, g[1] * cfg.cell, g[0] * cfg.cell, image_tokens(g)


def prep_peak(in_px, out_px):
    """host bytes of one image's decode and pixels (in_px decoded, out_px resized): Pillow's image, its EXIF-turned copy, an RGBA
    copy and the image pasted on white (4 B a pixel each), the uint8 and float32 arrays (3 + 12 B); the resized float32 image, its
    normalized copy, three uint32 temporaries of the BF16 rounding and the BF16 bits (12 + 12 + 36 + 6 B a pixel); + 15 %"""
    return int(1.15 * (31 * in_px + 66 * out_px) + 16e6)


def expand(ids, grids, cfg):
    """each [IMG] placeholder (one an image, chat.py's) -> its layout(grid); (ids, types: 1 on an [IMG] taking features)"""
    out, types, k = [], [], 0
    for i in ids:
        if i == cfg.image_token_id:
            if k >= len(grids):
                raise ValueError("image: more image placeholders than images")
            lay = layout(grids[k], cfg)
            out += lay
            types += [1 if t == cfg.image_token_id else 0 for t in lay]
            k += 1
        else:
            out.append(i)
            types.append(0)
    if k != len(grids):
        raise ValueError("image: fewer image placeholders than images")
    return out, types
