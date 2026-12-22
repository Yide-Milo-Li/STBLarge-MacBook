"""The image steps of the default image backend in NumPy, value for value what torch and torchvision compute on the CPU (no torch
needed): the antialiased bicubic resize of a uint8 image, the normalization, the BF16 rounding.

resize_bicubic_aa(img, h, w) = torchvision.transforms.v2.functional.resize(img, [h, w], BICUBIC, antialias=True) on a uint8
[C][H][W] CPU tensor: torch's separable uint8 kernel (aten/src/ATen/native/cpu/UpSampleKernel.cpp, v2.14.0; the generic path, as
on aarch64 for a tensor that is not channels-last, upsample_bicubic2d_aa_kernel_impl):
  - the same size: the image itself (torchvision returns it unchanged); otherwise the width first, then the height (each only when
    it changes), the intermediate image uint8 (upsample_separable_Nd_kernel_impl)
  - per pass, in double (HelperInterpBase::_compute_index_ranges_weights, _compute_indices_min_size_weights_aa): scale = in / out
    (area_pixel_compute_scale, no align_corners, no scale given); support = 2 x scale when scale >= 1, else 2; max_interp_size =
    ceil(support) x 2 + 1; for output i: center = scale x (i + 0.5), invscale = 1 / scale when scale >= 1 else 1, xmin =
    max((int64) (center - support + 0.5), 0), xsize = min((int64) (center + support + 0.5), in) - xmin clamped to [0,
    max_interp_size]; w_j = filter((j + xmin - center + 0.5) x invscale) for j < xsize, summed in order, each divided by the sum
    (when it is not 0); wt_max the largest weight of all outputs
  - the filter (HelperInterpCubic::aa_filter, Keys a = -0.5): |x| < 1: ((a + 2) |x| - (a + 3)) |x| |x| + 1; |x| < 2:
    ((a |x| - 5a) |x| + 8a) |x| - 4a; else 0
  - int16 weights (_compute_index_ranges_int16_weights): the precision p is the first of 0 .. 21 with (int) (0.5 + wt_max x
    2^(p + 1)) >= 2^15 (22 when none); each weight w x 2^p rounded half away from zero ((int) (v + 0.5), or (int) (v - 0.5) when v < 0)
  - each output (basic_loop_separable_1d_horizontal / _vertical<uint8_t>): 2^(p - 1) + sum_j src[xmin + j] x w_j in integers,
    then >> p (arithmetic) clamped to [0, 255]
normalize(img, mean, std, rescale) = img.to(float32) then torchvision's normalize with mean = torch.tensor(mean) x (1 / rescale)
(a float32 tensor times the float32 of 1 / rescale), std the same: (x - mean) / std, two float32 operations per value.
bf16_bits(x) = torch's .to(bfloat16) of finite float32 values: round to nearest, ties to even.
norm_bf16(img, ...) = bf16_bits(normalize(img, ...)): a uint8 value has 256 results a plane, computed by normalize and bf16_bits,
then looked up; patches_bf16 lays them out as the model's patches.
The passes and the patches run in the engine library's loops (img_resize.cpp: integers only, STBL_IMG_THREADS threads, default 2:
the preprocessing holds the engine's lock, as torch's resize did with its 2 threads) when the engine library (STBL_IMG_LIB, else the one
serve.py loads, else libstbl.so) has them, else in NumPy: the same values either way."""
import ctypes
import math
import os
import sys

import numpy as np

A = -0.5  # Keys' cubic, antialias=True


def _filter(x):
    x = abs(x)
    if x < 1.0:
        return ((A + 2) * x - (A + 3)) * x * x + 1
    if x < 2.0:
        return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
    return 0.0


def aa_weights(in_size, out_size):
    """(xmin [out] int64, xsize [out] int64, weights int16-valued [out][K] int64, precision p) for one pass"""
    scale = in_size / out_size  # double, as static_cast<double>(input_size) / output_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    K = int(math.ceil(support)) * 2 + 1
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    xmin = np.zeros(out_size, np.int64)
    xsize = np.zeros(out_size, np.int64)
    wf = np.zeros((out_size, K), np.float64)
    wt_max = 0.0
    for i in range(out_size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)  # int(): truncation toward zero, as static_cast<int64_t>
        n = min(int(center + support + 0.5), in_size) - lo
        n = min(max(n, 0), K)
        total = 0.0
        row = [0.0] * K
        for j in range(n):
            w = _filter((j + lo - center + 0.5) * invscale)
            row[j] = w
            total += w
        if total != 0.0:
            for j in range(n):
                row[j] /= total
                wt_max = max(wt_max, row[j])
        xmin[i], xsize[i] = lo, n
        wf[i] = row
    p = 0
    while p < 22:
        if int(0.5 + wt_max * (1 << (p + 1))) >= (1 << 15):
            break
        p += 1
    v = wf * (1 << p)
    wi = np.where(v < 0, np.trunc(-0.5 + v), np.trunc(0.5 + v)).astype(np.int64)
    return xmin, xsize, wi, p


_C = None
LIB = None  # the engine library serve.py loads (it sets this), read by every copy of this file through sys.modules["vision_np"]


def _clib():
    """(stbl_img_pass, stbl_img_patches) of STBL_IMG_LIB, else of the library serve.py loads (vision_np.LIB: the models' vision_pre.py
    each run a copy of this file of their own), else of the one this machine uses (stbl/backends.py); or None (NumPy then)"""
    global _C
    if _C is None:
        _C = False
        path = os.environ.get("STBL_IMG_LIB") or getattr(sys.modules.get("vision_np"), "LIB", None)
        try:
            if not path:
                import backends
                path = backends.pick().lib
            if not path:
                return None
            lib = ctypes.CDLL(path)
            f, g = lib.stbl_img_pass, lib.stbl_img_patches
        except (ImportError, OSError, AttributeError):
            return None
        P, I, N = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        f.argtypes, f.restype = [P, P, I, I, I, I, N, I, P, P, P, I, N, N], N
        g.argtypes, g.restype = [P, I, I, I, I, I, I, I, I, P, I, I, I, N, P, N], N
        _C = (f, g)
    return _C or None


def _threads():
    t = os.environ.get("STBL_IMG_THREADS")
    return max(1, int(t)) if t else 2


def _pass(x, axis, out_size):
    """one 1-D pass of uint8 x [C][H][W] along axis (2: width, 1: height) to out_size, a channel at a time (int32 sums: exact); x
    contiguous, or (the library's loops) the channels-first view of a channels-last RGB or RGBX image, whose result is one too"""
    in_size = x.shape[axis]
    xmin, xsize, w, p = aa_weights(in_size, out_size)
    K = w.shape[1]
    live = np.arange(K)[None, :] < xsize[:, None]
    c = _clib()
    if c:
        k = _hwc(x)
        src = np.lib.stride_tricks.as_strided(x, (*x.shape[1:], k), (k * x.shape[2], k, 1)) if k else np.ascontiguousarray(x)
        planes, H, W, ch = (1, *src.shape) if k else (*src.shape, 1)
        out = np.empty((H, out_size, 3) if k and axis == 2 else (out_size, W, k) if k else
                       [out_size if a == axis else s for a, s in enumerate(src.shape)], np.uint8)
        wc = np.ascontiguousarray(np.where(live, w, 0), dtype=np.int32)
        xm, xs = np.ascontiguousarray(xmin, dtype=np.int64), np.ascontiguousarray(xsize, dtype=np.int64)
        if c[0](src.ctypes.data, out.ctypes.data, planes, H, W, ch, axis, out_size, xm.ctypes.data, xs.ctypes.data, wc.ctypes.data,
                K, p, _threads()) != 0:
            raise ValueError(f"image: a resize pass {in_size} -> {out_size} out of range")
        return np.moveaxis(out, -1, 0)[:3] if k else out
    out = np.empty([out_size if a == axis else s for a, s in enumerate(x.shape)], np.uint8)
    idx = np.minimum(np.where(live, xmin[:, None] + np.arange(K)[None, :], xmin[:, None]), in_size - 1)  # past xsize: weight 0
    w = np.where(live, w, 0).astype(np.int32)
    ax = axis - 1
    shape = [1, 1]
    shape[ax] = out_size
    for c in range(x.shape[0]):
        acc = np.full(out.shape[1:], 1 << (p - 1), np.int32)
        for k in range(K):
            acc += np.take(x[c], idx[:, k], axis=ax).astype(np.int32) * w[:, k].reshape(shape)
        out[c] = np.clip(acc >> p, 0, 255)
    return out


def _hwc(x):
    """k when x [3][H][W] is the channels-first view of the first three channels of a contiguous channels-last image of k = 3 (RGB)
    or 4 (RGBX) channels, the whole of its buffer's memory; else 0"""
    if x.ndim != 3 or x.shape[0] != 3:
        return 0
    k = x.strides[2]
    if k not in (3, 4) or x.strides != (1, k * x.shape[2], k):
        return 0
    b = x
    while isinstance(b.base, np.ndarray):
        b = b.base
    return k if b.ctypes.data == x.ctypes.data and b.nbytes >= x.shape[1] * x.shape[2] * k else 0


def _strided(img):
    """uint8 img as it is for the library's loops when it is a channels-last image's channels-first view (no copy), else
    contiguous"""
    x = np.asarray(img, dtype=np.uint8)
    return x if _clib() and _hwc(x) else np.ascontiguousarray(x)


def resize_bicubic_aa(img, h, w):
    """uint8 [C][H][W] -> uint8 [C][h][w] (torchvision's antialiased bicubic on the CPU)"""
    x = _strided(img)
    if (h, w) == x.shape[1:]:
        return x
    if w != x.shape[2]:
        x = _pass(x, 2, w)
    if h != x.shape[1]:
        x = _pass(x, 1, h)
    return x


def normalize(img, mean, std, rescale):
    """uint8 [C][H][W] -> float32 (x - mean x (1 / rescale)) / (std x (1 / rescale)), as torchvision's normalize on img.to(float32)"""
    k = np.float32(1.0 / rescale)
    m = (np.asarray(mean, np.float32) * k).astype(np.float32).reshape(-1, 1, 1)
    s = (np.asarray(std, np.float32) * k).astype(np.float32).reshape(-1, 1, 1)
    x = img.astype(np.float32)
    x -= m
    x /= s
    return x


def _lut(C, mean, std, rescale):
    """[C][256] uint16: bf16_bits(normalize(v)) of each uint8 value v, each channel"""
    v = np.broadcast_to(np.arange(256, dtype=np.uint8), (C, 1, 256))
    return np.ascontiguousarray(bf16_bits(normalize(v, mean, std, rescale)).reshape(C, 256))


def norm_bf16(img, mean, std, rescale):
    """uint8 [C][H][W] -> BF16 bits uint16 [C][H][W], bf16_bits(normalize(img, mean, std, rescale)) value for value (a lookup)"""
    x = np.asarray(img, dtype=np.uint8)
    lut = _lut(x.shape[0], mean, std, rescale)
    out = np.empty(x.shape, np.uint16)
    for i in range(x.shape[0]):
        np.take(lut[i], x[i], out=out[i])
    return out


def patches_bf16(img, mean, std, rescale, P, M, T, rows, pad_to=None):
    """uint8 [C][h][w] (the resized image) -> BF16 bits uint16 [n][C T P P]: norm_bf16 of the image zero-padded at the right and
    bottom to pad_to (H, W) (a padded pixel: the value 0, before the normalization), cut into P x P patches, each repeated T
    times; the patches row by row (rows: the permute 0 2 3 5 6 1 4 7 of [1][C][H/PM][M][P][W/PM][M][P]) or in M x M blocks (not
    rows: 0 2 5 3 6 1 4 7)"""
    x = np.asarray(img, dtype=np.uint8)
    C, h, w = x.shape
    H, W = pad_to or (h, w)
    gh, gw = H // P, W // P
    lut = _lut(C, mean, std, rescale)
    c = _clib()
    if c and min(x.strides) >= 0:
        out = np.empty((gh * gw, C * T * P * P), np.uint16)
        if c[1](x.ctypes.data, *x.strides, C, h, w, H, W, lut.ctypes.data, P, M, T, int(bool(rows)), out.ctypes.data, _threads()) != 0:
            raise ValueError(f"image: patches of {h} x {w} in {H} x {W} out of range")
        return out
    if (H, W) != (h, w):
        x = np.pad(x, ((0, 0), (0, H - h), (0, W - w)))
    y = norm_bf16(x, mean, std, rescale)
    y = np.transpose(y.reshape(C, gh // M, M, P, gw // M, M, P), (1, 2, 4, 5, 0, 3, 6) if rows else (1, 4, 2, 5, 0, 3, 6))
    y = np.broadcast_to(y[:, :, :, :, :, None, :, :], (*y.shape[:5], T, *y.shape[5:]))
    return y.reshape(gh * gw, C * T * P * P)


def bf16_bits(x):
    """float32 -> BF16 bits (uint16), round to nearest, ties to even (torch's .to(bfloat16) of a finite value)"""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = b >> 16  # one temporary, the rest in place (a finite value + 0x8000 stays within 32 bits)
    r &= 1
    r += 0x7FFF
    r += b
    r >>= 16
    return r.astype(np.uint16)
