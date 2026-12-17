"""Pure-NumPy + Pillow vision preprocessor for DeepSeek-V4.1 (zero PyTorch).

Matches official inference/image_processor.py grid planning, padding, normalization,
patch layout, and token type sequence, while hardening image loading:
  - Never reads arbitrary local file paths from URL fields.
  - Restricts Pillow decoding to PNG, JPEG, WebP, and GIF (blocking EPS/Ghostscript
    and other external decoders) and checks image header dimensions before decoding
    without mutating global ``PIL.Image.MAX_IMAGE_PIXELS``.
  - Remote HTTP(S) image URLs are disabled by default (enable with
    ``STBL_VISION_ALLOW_REMOTE_URL=1``). When enabled, every hop resolves DNS once,
    rejects non-public IPs (including RFC 6598 ``100.64.0.0/10`` and IPv4-mapped
    IPv6), connects directly to the validated IP (preserving Host and TLS SNI /
    certificate verification), and re-validates every redirect target.
"""

import base64
from dataclasses import dataclass
import hashlib
import http.client
import importlib.util
import io
import ipaddress
import json
import math
import os
import socket
import ssl
import urllib.parse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_vd_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(HERE, "..", "..", "vision_decode.py"))
assert _vd_spec is not None and _vd_spec.loader is not None
_VD = importlib.util.module_from_spec(_vd_spec)
_vd_spec.loader.exec_module(_VD)

PIP_GROUP = "ds-images"  # pyproject.toml optional-dependencies group (Pillow alone)
_LIBS = None             # cached (PIL.Image, PIL.ImageOps, numpy) for server / terminal use

MAX_B64 = _VD.MAX_B64
backend = _VD.backend
check_b64 = _VD.check_b64
structure = _VD.structure
header_size = _VD.header_size
check = _VD.check
check_input = _VD.check_input
raw_of = _VD.raw_of


def libs():
    """The image libraries for serve / terminal (ValueError naming Pillow and the ds-images install command when absent)."""
    global _LIBS
    b = backend()
    if _LIBS is None or _LIBS[0] != b:
        _LIBS = (b, _VD.make_libs(b, PIP_GROUP))
    return _LIBS[1]


IMAGE_START = 0
IMAGE = 1
IMAGE_NEW_LINE = 2
IMAGE_END = 3

ALLOWED_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
MAX_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MiB decoded limit
MAX_IMAGE_PIXELS = 40_000_000       # prevent decompression bombs (checked from header before decode)
MAX_REDIRECTS = 5
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


@dataclass(frozen=True)
class VisionConfig:
    patch_size: int = 14
    downsample_ratio: int = 3
    max_n_token: int = 1024
    min_pixels: int = 295936
    max_wh_ratio: float | None = None
    image_token_id: int = 129264
    out_dim: int = 5120

    @property
    def max_px(self) -> None:
        """No processor-side input pixel ceiling (large images are resized by plan_image_grid; memory checked by vision_mem)."""
        return None

    @classmethod
    def from_ckpt(cls, ckpt_dir: str) -> "VisionConfig | None":
        cfg_path = os.path.join(ckpt_dir, "config.json")
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        vc = cfg.get("vision_config")
        if not isinstance(vc, dict) or not vc.get("num_hidden_layers"):
            return None
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        return cls(
            patch_size=int(vc.get("patch_size", 14)),
            downsample_ratio=int(vc.get("downsample_ratio", 3)),
            max_n_token=int(vc.get("max_image_tokens", 1024)),
            min_pixels=int(vc.get("min_pixels", 295936)),
            max_wh_ratio=vc.get("max_wh_ratio"),
            image_token_id=int(cfg.get("image_token_id", 129264)),
            out_dim=int(tc.get("hidden_size", 5120)),
        )


@dataclass
class PreparedImage:
    sha256: str
    patches: np.ndarray   # float32 [n_vit_h * n_vit_w, 3 * patch_size^2], C-contiguous
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int
    types: np.ndarray     # int32 [n_span], C-contiguous


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(height: int, width: int, patch_size: int, downsample_ratio: int, max_n_token: int) -> tuple[int, int]:
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(height: int, width: int, best_height: int, best_width: int,
                patch_size: int, downsample_ratio: int, max_n_token: int) -> tuple[int, int, int, int]:
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
            raise ValueError(f"resized image still exceeds max_n_token={max_n_token}")
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, cfg: VisionConfig) -> tuple[int, int, int, int]:
    p = cfg.patch_size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image dimensions {width}x{height}")
    w, h = float(width), float(height)
    if cfg.max_wh_ratio is not None and w > h * cfg.max_wh_ratio:
        w = h * cfg.max_wh_ratio
    if 0 < w * h < cfg.min_pixels:
        ratio = (cfg.min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_width = math.ceil(w / p) * p
    best_height = math.ceil(h / p) * p
    return safe_resize(int(h), int(w), best_height, best_width, p, cfg.downsample_ratio, cfg.max_n_token)


def image_token_types(n_llm_h: int, n_llm_w: int) -> np.ndarray:
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return np.asarray(types, dtype=np.int32)


def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only for globally routable unicast IPs (blocks RFC 6598 100.64.0.0/10,
    RFC 1918, loopback, link-local, multicast, reserved, unspecified, and IPv4-mapped IPv6)."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return False
    return (
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def _resolve_public_ip(hostname: str, port: int) -> str:
    """Resolve hostname once, verify every returned IP is strictly public, and return one IP literal."""
    if not hostname:
        raise ValueError("Image URL missing hostname")
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"Cannot resolve image host {hostname!r}: {e}") from None
    if not infos:
        raise ValueError(f"No DNS addresses for image host {hostname!r}")
    chosen_ip: str | None = None
    for _, _, _, _, sockaddr in infos:
        addr = sockaddr[0].split("%", 1)[0]
        ip = ipaddress.ip_address(addr)
        if not _is_public_ip(ip):
            raise ValueError(f"Refusing remote image URL resolving to non-public IP {ip}")
        if chosen_ip is None:
            chosen_ip = addr
    assert chosen_ip is not None
    return chosen_ip


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP/HTTPS connection pinned to an already-validated IP (no second DNS lookup)."""

    def __init__(self, target_host: str, target_port: int, resolved_ip: str, use_tls: bool, timeout: float = 15.0):
        super().__init__(target_host, target_port, timeout=timeout)
        self._resolved_ip = resolved_ip
        self._use_tls = use_tls

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._resolved_ip, self.port), self.timeout)
        if self._use_tls:
            ctx = ssl.create_default_context()
            try:
                self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)
            except Exception:
                raw_sock.close()
                raise
        else:
            self.sock = raw_sock


def _fetch_remote_image(url: str) -> bytes:
    if os.environ.get("STBL_VISION_ALLOW_REMOTE_URL", "0") != "1":
        raise ValueError(
            "Remote image URLs are disabled by default for security; send a base64 data: URL "
            "(or set STBL_VISION_ALLOW_REMOTE_URL=1 on trusted hosts)."
        )
    cur_url = url
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urllib.parse.urlparse(cur_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Unsupported image URL scheme: {parsed.scheme!r}")
        hostname = parsed.hostname
        use_tls = parsed.scheme == "https"
        default_port = 443 if use_tls else 80
        port = parsed.port or default_port
        resolved_ip = _resolve_public_ip(hostname, port)

        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        if ":" in hostname and not hostname.startswith("["):
            host_hdr = f"[{hostname}]" if port == default_port else f"[{hostname}]:{port}"
        else:
            host_hdr = hostname if port == default_port else f"{hostname}:{port}"

        conn = _PinnedHTTPConnection(hostname, port, resolved_ip, use_tls=use_tls, timeout=15.0)
        try:
            conn.request(
                "GET",
                path,
                headers={"Host": host_hdr, "User-Agent": "STBLarge/vision", "Accept-Encoding": "identity"},
            )
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                resp.read(1024)
                if not loc:
                    raise ValueError(f"Redirect ({resp.status}) missing Location header")
                cur_url = urllib.parse.urljoin(cur_url, loc)
                continue
            if resp.status != 200:
                raise ValueError(f"Remote image fetch failed with HTTP {resp.status}")
            data = resp.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError(f"Remote image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
            return data
        finally:
            conn.close()
    raise ValueError(f"Too many redirects while fetching remote image (>{MAX_REDIRECTS})")


def load_image_bytes(record: dict) -> bytes:
    """Safely extract raw image bytes from an OpenAI/Anthropic/encoding.py media record.

    Never reads arbitrary local filesystem paths.
    """
    if not isinstance(record, dict):
        raise ValueError("Invalid image record (expected dict)")
    data = record.get("data")
    if isinstance(data, bytes):
        raw = data
    elif isinstance(data, str):
        raw = base64.b64decode(data)
    else:
        source = record.get("source")
        if isinstance(source, dict):
            if source.get("data") is not None:
                raw = base64.b64decode(source["data"])
            elif source.get("url"):
                return load_image_bytes({"url": source["url"]})
            else:
                raise ValueError("Image source has neither data nor url")
        else:
            url = record.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError(f"Cannot load image from record keys: {list(record.keys())}")
            if url.startswith("data:"):
                header, sep, payload = url.partition(",")
                if not sep or ";base64" not in header:
                    raise ValueError(f"Unsupported data URL encoding: {header!r}")
                try:
                    raw = base64.b64decode(payload)
                except Exception as e:
                    raise ValueError(f"Invalid base64 image data URL: {e}") from None
            elif url.startswith(("http://", "https://")):
                raw = _fetch_remote_image(url)
            else:
                raise ValueError("Local file paths are not allowed for image inputs; send a base64 data: URL")
    if len(raw) == 0:
        raise ValueError("Empty image payload")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image payload exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
    return raw


def prepare_image(record: dict, cfg: VisionConfig) -> PreparedImage:
    """Decode, validate format and header size before pixel decode, pad/resize, normalize, and patchify."""
    try:
        from PIL import Image, ImageOps
    except ImportError as e:
        raise RuntimeError("Pillow is required for vision inputs (pip install -e '.[ds-images]')") from e

    raw = load_image_bytes(record)
    digest = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw), formats=ALLOWED_IMAGE_FORMATS) as src:
            w, h = src.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions: {w}x{h}")
            if w * h > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image dimensions {w}x{h} ({w * h} pixels) exceed limit {MAX_IMAGE_PIXELS}"
                )
            image = src.convert("RGB")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(
            f"Failed to decode image (allowed formats: {', '.join(ALLOWED_IMAGE_FORMATS)}): {e}"
        ) from None

    p = cfg.patch_size
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, cfg)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if cfg.max_wh_ratio is not None and image.width >= cfg.max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))

    # Match inference/image_processor.py lines 126-128 verbatim
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3 * p * p)
    patches = np.ascontiguousarray(patches, dtype=np.float32)
    types = image_token_types(n_llm_h, n_llm_w)
    return PreparedImage(
        sha256=digest,
        patches=patches,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
        types=types,
    )


def picture(raw: bytes, cfg: VisionConfig) -> tuple[int, int, int, int, int]:
    """Validate raw image bytes and return (w, h, resized_w, resized_h, n_image_tokens) for chat_cli.Pictures."""
    w, h = check_input(raw, backend())
    n_llm_h, n_llm_w, best_h, best_w = plan_image_grid(w, h, cfg)
    return w, h, best_w, best_h, num_image_tokens(n_llm_h, n_llm_w)


def load(src: str, max_px: int | None = None) -> np.ndarray:
    """Decode an inline data URL or base64 string into uint8 [3, H, W] matching DeepSeek-V4.1's Image.open().convert('RGB').

    Keeps vision_decode's pre-decode checks (inline only, base64 size, format/frame check, and pil pixel bound) while
    avoiding EXIF transposition and alpha-onto-white compositing so patches stay bit-identical to prepare_image().
    """
    b = backend()
    raw = raw_of(src, max_px)
    check_input(raw, b)
    _, _, np_ = libs()
    try:
        with _VD._open_unbounded(raw) as im:
            rgb = im.convert("RGB")
        return np_.moveaxis(np_.asarray(rgb, dtype=np_.uint8), -1, 0)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e


def patches(img_chw: np.ndarray, cfg: VisionConfig) -> PreparedImage:
    """Resize/pad uint8 [3, H, W] per official DeepSeek-V4.1 image_processor.py and return PreparedImage."""
    Image, ImageOps, np_ = libs()
    hwc = np_.ascontiguousarray(np_.moveaxis(img_chw, 0, -1), dtype=np_.uint8)
    image = Image.fromarray(hwc, mode="RGB")
    p = cfg.patch_size
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, cfg)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if cfg.max_wh_ratio is not None and image.width >= cfg.max_wh_ratio * image.height:
        resized = image.resize((best_width, best_height))
    else:
        resized = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = np_.asarray(resized, dtype=np_.float32).transpose(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    arr = x.reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3 * p * p)
    arr = np_.ascontiguousarray(arr, dtype=np_.float32)
    types = image_token_types(n_llm_h, n_llm_w)
    key = hashlib.sha256(arr.tobytes() + types.tobytes()).hexdigest()
    return PreparedImage(
        sha256=key,
        patches=arr,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
        types=types,
    )
