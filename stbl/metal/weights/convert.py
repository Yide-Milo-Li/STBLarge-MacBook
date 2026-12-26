"""Safe F11 conversion, resume-binding, and post-conversion validation wrapper."""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
MODEL_JSON = REPO_ROOT / "stbl" / "models" / "qwen4_moe" / "model.json"
DEFAULT_BUILD_DIR = REPO_ROOT / "stbl" / "build" / "metal" / "weights"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SKIP_SHAPE_RE = re.compile(r"^([1-9][0-9]*)x([1-9][0-9]*)$")
DECIMAL = r"(0|[1-9][0-9]*)"
PROGRESS_LINE_RE = re.compile(rf"layer {DECIMAL} (L[0-9]{{2,}}\.f11) {DECIMAL} {DECIMAL} {DECIMAL}\n")
PARTIAL_PROGRESS_RE = re.compile(
    r"^(?:l|la|lay|laye|layer"
    r"(?: (?:\d+(?: (?:L(?:\d+(?:\.(?:f(?:1(?:1(?: (?:\d+(?: (?:\d+(?: \d*)?)?)?)?)?)?)?)?)?)?)?)?)?)?)$"
)


def is_safe_basename(name: str) -> bool:
    return bool(name) and name not in (".", "..") and "/" not in name and "\\" not in name and "\x00" not in name


def paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def check_dir_unlocked(out_dir: Path) -> str | None:
    if not out_dir.exists():
        return None
    dfd = os.open(out_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(dfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(dfd, fcntl.LOCK_UN)
        except OSError as exc:
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                return f"another run holds the directory lock on {out_dir}"
            return f"cannot lock {out_dir}: {exc}"
    finally:
        os.close(dfd)
    return None


def parse_skip_shapes(raw_shapes: Sequence[str]) -> tuple[list[tuple[int, int]], list[str]]:
    seen: set[tuple[int, int]] = set()
    for raw in raw_shapes:
        m = SKIP_SHAPE_RE.fullmatch(raw)
        if not m:
            raise ValueError(f"invalid --skip-shape value (expected ROWSxK): {raw!r}")
        rows = int(m.group(1))
        k = int(m.group(2))
        if rows <= 0 or k <= 0 or rows > 0x7FFFFFFF or k > 0x7FFFFFFF:
            raise ValueError(f"--skip-shape dimensions out of int32 range: {raw!r}")
        seen.add((rows, k))
    tuples = sorted(seen)
    strs = [f"{r}x{k}" for r, k in tuples]
    return tuples, strs


def validate_out_dir_safe(out_dir: Path) -> str | None:
    if os.path.islink(out_dir):
        return f"output directory path is a symlink: {out_dir}"
    if not os.path.lexists(out_dir):
        return None
    if not out_dir.is_dir():
        return f"output path exists and is not a directory: {out_dir}"
    try:
        with os.scandir(out_dir) as it:
            for entry in it:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    return f"output directory contains non-regular or symlink entry: {out_dir / entry.name}"
                if entry.stat(follow_symlinks=False).st_nlink > 1:
                    return f"output directory contains a hard-linked file: {out_dir / entry.name}"
    except OSError as exc:
        return f"cannot inspect output directory {out_dir}: {exc}"
    return None


def validate_progress_tsv(prog_path: Path) -> str | None:
    try:
        raw = prog_path.read_bytes()
    except OSError as exc:
        return f"cannot read {prog_path}: {exc}"
    if not raw.isascii() or b"\x00" in raw or b"\r" in raw:
        return f"invalid binary or carriage-return bytes in {prog_path}"
    lines = raw.decode("ascii").splitlines(keepends=True)
    prev_layer = -1
    expected_esc_first = 0
    prev_stats = 0
    for idx, line in enumerate(lines):
        # f12conv reads a complete ASCII record, including LF, into char[512].
        if len(line) >= 512:
            return f"oversized record at line {idx + 1} of {prog_path}"
        if line.endswith("\n"):
            m = PROGRESS_LINE_RE.fullmatch(line)
            if not m:
                return f"malformed record at line {idx + 1} of {prog_path}: {line.rstrip()!r}"
            layer_num = int(m.group(1))
            fname = m.group(2)
            ef = int(m.group(3))
            ec = int(m.group(4))
            sb = int(m.group(5))
            if layer_num > 0x7FFFFFFF or ef + ec > 0xFFFFFFFF or sb > 0x7FFFFFFFFFFFFFFF:
                return f"out-of-range field at line {idx + 1} of {prog_path}"
            if fname != f"L{layer_num:02d}.f11":
                return f"layer filename mismatch at line {idx + 1} of {prog_path}: {fname!r}"
            if layer_num <= prev_layer:
                return f"non-increasing layer number at line {idx + 1} of {prog_path}: {layer_num}"
            if ef != expected_esc_first:
                return f"non-contiguous esc_first at line {idx + 1} of {prog_path}: got {ef}, expected {expected_esc_first}"
            if sb <= prev_stats:
                return f"non-increasing stats byte offset at line {idx + 1} of {prog_path}: {sb}"
            prev_layer = layer_num
            expected_esc_first = ef + ec
            prev_stats = sb
        else:
            if idx != len(lines) - 1:
                return f"unterminated non-final line at line {idx + 1} of {prog_path}"
            if not PARTIAL_PROGRESS_RE.match(line):
                return f"malformed trailing incomplete line in {prog_path}: {line!r}"
    return None


def parse_existing_manifest(manifest_path: Path, kind: str) -> tuple[dict[str, object] | None, str | None]:
    if os.path.islink(manifest_path):
        return None, f"manifest is a symlink: {manifest_path}"
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        return None, f"cannot read {manifest_path}: {exc}"
    if b"\x00" in raw or b"\r" in raw:
        return None, f"invalid binary or CR bytes in {manifest_path}"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, f"non-UTF-8 bytes in {manifest_path}: {exc}"

    expected_header = "stbl-f11 1" if kind == "f11" else "stbl-f11res 1"
    header_seen = False
    has_end = False
    tag: str | None = None
    model_type: str | None = None
    config_crc32c: str | None = None
    shards: dict[str, str] = {}
    patterns: list[str] = []
    skip_shapes: set[tuple[int, int]] = set()
    not_bf16_pass = False

    for line in text.splitlines():
        toks = line.split()
        if not toks:
            continue
        if has_end:
            return None, f"unexpected content after end line in {manifest_path}"
        if not header_seen:
            if " ".join(toks) != expected_header:
                return None, f"unexpected header in {manifest_path}: {line!r}"
            header_seen = True
            continue
        key = toks[0]
        if key == "tag":
            if len(toks) != 2 or tag is not None:
                return None, f"malformed tag line in {manifest_path}"
            tag = toks[1]
        elif key == "model_type":
            if len(toks) != 2 or model_type is not None:
                return None, f"malformed model_type line in {manifest_path}"
            model_type = toks[1]
        elif key == "config_crc32c":
            if len(toks) != 2 or config_crc32c is not None:
                return None, f"malformed config_crc32c line in {manifest_path}"
            config_crc32c = toks[1].lower()
        elif key == "shard":
            if len(toks) not in (4, 5):
                return None, f"malformed shard line in {manifest_path}"
            sh_name = toks[1]
            if not is_safe_basename(sh_name) or sh_name in shards:
                return None, f"invalid or duplicate shard in {manifest_path}: {sh_name!r}"
            sha = ""
            if len(toks) == 5:
                if not SHA256_RE.match(toks[4]):
                    return None, f"invalid shard sha256 in {manifest_path}: {toks[4]!r}"
                sha = toks[4]
            shards[sh_name] = sha
        elif key == "pattern" and kind == "f11":
            if len(toks) == 3 or (len(toks) == 5 and toks[3] == "from"):
                patterns.append(toks[2])
            else:
                return None, f"malformed pattern line in {manifest_path}"
        elif key == "scope" and kind == "f11res":
            if len(toks) < 2:
                return None, f"malformed scope line in {manifest_path}"
            if len(toks) == 2 and toks[1] == "all":
                continue
            i = 1
            while i < len(toks):
                if toks[i] == "skip-shape":
                    if i + 1 >= len(toks):
                        return None, f"missing skip-shape dimensions in {manifest_path}"
                    m = SKIP_SHAPE_RE.match(toks[i + 1])
                    if not m:
                        return None, f"invalid skip-shape in {manifest_path}: {toks[i + 1]!r}"
                    skip_shapes.add((int(m.group(1)), int(m.group(2))))
                    i += 2
                elif toks[i] == "not-bf16":
                    if i + 1 >= len(toks) or toks[i + 1] != "pass":
                        return None, f"malformed not-bf16 scope token in {manifest_path}"
                    not_bf16_pass = True
                    i += 2
                else:
                    return None, f"unsupported scope token in {manifest_path}: {toks[i]!r}"
        elif key == "end":
            if len(toks) != 1:
                return None, f"malformed end line in {manifest_path}"
            has_end = True

    if not header_seen or not has_end or not shards:
        return None, f"incomplete manifest {manifest_path}"
    return {
        "tag": tag,
        "model_type": model_type,
        "config_crc32c": config_crc32c,
        "shards": shards,
        "patterns": patterns,
        "skip_shapes": skip_shapes,
        "not_bf16_pass": not_bf16_pass,
        "has_end": has_end,
    }, None


def crc32c_bytes(data: bytes, init: int = 0) -> int:
    if not hasattr(crc32c_bytes, "_table"):
        tbl = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
            tbl.append(c)
        crc32c_bytes._table = tbl
    tbl = crc32c_bytes._table
    c = init ^ 0xFFFFFFFF
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def load_qwen4_patterns() -> tuple[list[str], list[str]]:
    model = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    expert_pats = list(model["expert_tensors"])
    res_pats = [x for x in model["convert"][1]["run"] if isinstance(x, str) and x.endswith(".weight")]
    return expert_pats, res_pats


def content_sha256(ckpt: Path, name: str) -> str:
    p = ckpt / name
    if p.is_symlink():
        target = os.readlink(p)
        base = os.path.basename(target)
        if SHA256_RE.match(base):
            return base
    meta = ckpt / ".cache" / "huggingface" / "download" / f"{name}.metadata"
    if meta.is_file():
        lines = meta.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) >= 3:
            etag = lines[1].strip()
            try:
                when = float(lines[2].strip())
                st = p.stat()
                if SHA256_RE.match(etag) and (st.st_mtime - 1.0) <= when:
                    return etag
            except (OSError, ValueError):
                pass
    return ""


def compute_input_binding(
    ckpt: Path,
    kind: str,
    model_type: str,
    tag: str,
    patterns: Sequence[str],
    skip_shapes: Sequence[str],
    not_bf16: str,
) -> dict[str, object]:
    cfg_bytes = (ckpt / "config.json").read_bytes()
    cfg_crc = f"{crc32c_bytes(cfg_bytes):08x}"
    idx_bytes = (ckpt / "model.safetensors.index.json").read_bytes()
    idx_crc = f"{crc32c_bytes(idx_bytes):08x}"
    idx = json.loads(idx_bytes.decode("utf-8"))
    if not isinstance(idx, dict):
        raise TypeError("checkpoint index is not a JSON object")
    raw_weight_map = idx.get("weight_map")
    if not isinstance(raw_weight_map, dict) or not raw_weight_map:
        raise ValueError("checkpoint index weight_map is missing or empty")
    weight_map: dict[str, str] = {}
    for tname, sh_val in raw_weight_map.items():
        if not isinstance(tname, str) or not isinstance(sh_val, str) or not is_safe_basename(sh_val):
            raise ValueError(f"unsafe or invalid shard name in weight_map for {tname!r}: {sh_val!r}")
        weight_map[tname] = sh_val

    # Determine which tensors/shards belong to this conversion pass.
    matched_shards = set()
    if kind == "f11":
        groups: list[tuple[str, list[str]]] = []
        for p in patterns:
            prefix = p.split("{L}", 1)[0]
            for gp_prefix, gp_pats in groups:
                if gp_prefix == prefix:
                    gp_pats.append(p)
                    break
            else:
                groups.append((prefix, [p]))
        for _, gp_pats in groups:
            for layer_idx in range(4096):
                names = [pat.replace("{L}", str(layer_idx)) for pat in gp_pats]
                if not any(n in weight_map for n in names):
                    continue
                for n in names:
                    if n in weight_map:
                        matched_shards.add(weight_map[n])
    else:
        for pat in patterns:
            if "{L}" not in pat:
                if pat in weight_map:
                    matched_shards.add(weight_map[pat])
            else:
                for layer_idx in range(4096):
                    n = pat.replace("{L}", str(layer_idx))
                    if n in weight_map:
                        matched_shards.add(weight_map[n])

    shards: dict[str, dict[str, object]] = {}
    all_certain = bool(matched_shards)
    for sh_name in sorted(matched_shards):
        sh_path = ckpt / sh_name
        with open(sh_path, "rb") as f:
            st = os.fstat(f.fileno())
            hlen_raw = f.read(8)
            if len(hlen_raw) != 8:
                raise RuntimeError(f"short shard header in {sh_path}")
            hlen = struct.unpack("<Q", hlen_raw)[0]
            if hlen > st.st_size - 8:
                raise ValueError(f"invalid shard header length in {sh_path}")
            crc = crc32c_bytes(hlen_raw)
            while hlen:
                chunk = f.read(min(hlen, 1 << 20))
                if not chunk:
                    raise ValueError(f"truncated shard header in {sh_path}")
                crc = crc32c_bytes(chunk, crc)
                hlen -= len(chunk)
        hdr_crc = f"{crc:08x}"
        sha = content_sha256(ckpt, sh_name)
        if not sha:
            all_certain = False
        shards[sh_name] = {
            "size": st.st_size,
            "header_crc32c": hdr_crc,
            "content_sha256": sha,
        }

    return {
        "kind": kind,
        "format": "f11",
        "model_type": model_type,
        "tag": tag,
        "patterns": list(patterns),
        "skip_shapes": sorted(skip_shapes),
        "not_bf16": not_bf16,
        "config_crc32c": cfg_crc,
        "index_crc32c": idx_crc,
        "shards": shards,
        "source_identity_certain": all_certain,
    }


def validate_saved_binding_schema(saved: object) -> str | None:
    if not isinstance(saved, dict):
        return "metadata root is not a JSON object"
    shards = saved.get("shards")
    if not isinstance(shards, dict):
        return "metadata 'shards' field is not a JSON object"
    for name, info in shards.items():
        if not isinstance(name, str) or not isinstance(info, dict):
            return f"metadata shard entry for {name!r} is not a JSON object"
    return None


def compare_bindings(saved: dict[str, object], current: dict[str, object]) -> str | None:
    schema_err = validate_saved_binding_schema(saved)
    if schema_err is not None:
        return f"invalid saved metadata ({schema_err})"
    for field in (
        "kind",
        "format",
        "model_type",
        "tag",
        "patterns",
        "skip_shapes",
        "not_bf16",
        "config_crc32c",
        "index_crc32c",
    ):
        if saved.get(field) != current.get(field):
            return f"{field} changed (saved={saved.get(field)!r}, current={current.get(field)!r})"

    old_shards: dict[str, dict[str, object]] = saved["shards"]  # type: ignore[assignment]
    new_shards: dict[str, dict[str, object]] = current["shards"]  # type: ignore[assignment]
    if set(old_shards.keys()) != set(new_shards.keys()):
        return "shard set changed between interruption and resume"

    for name in sorted(old_shards.keys()):
        o = old_shards[name]
        n = new_shards[name]
        if o.get("size") != n.get("size"):
            return f"shard {name} size changed ({o.get('size')} -> {n.get('size')})"
        if o.get("header_crc32c") != n.get("header_crc32c"):
            return f"shard {name} header_crc32c changed ({o.get('header_crc32c')} -> {n.get('header_crc32c')})"
        o_sha = str(o.get("content_sha256", ""))
        n_sha = str(n.get("content_sha256", ""))
        if (o_sha or n_sha) and o_sha != n_sha:
            return f"shard {name} content_sha256 changed ({o_sha[:12]!r} -> {n_sha[:12]!r})"
    return None


def write_json_atomic(path: Path, obj: dict[str, object]) -> None:
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=path.name + ".", dir=path.parent, delete=False
        ) as f:
            tmp = Path(f.name)
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def run_one_store(
    *,
    kind: str,
    build_dir: Path,
    ckpt: Path,
    out_dir: Path,
    spec: str,
    threads: int,
    group: int,
    min_free_gb: float,
    tag: str,
    norm_skip_tuples: Sequence[tuple[int, int]],
    norm_skip_strs: Sequence[str],
    not_bf16: str,
    verify_mode: str,
    patterns: Sequence[str],
) -> int:
    dir_err = validate_out_dir_safe(out_dir)
    if dir_err is not None:
        print(f"convert.py: refusing unsafe output directory: {dir_err}", file=sys.stderr)
        return 5
    if paths_overlap(ckpt, out_dir):
        print(f"convert.py: output directory {out_dir} overlaps checkpoint directory {ckpt}", file=sys.stderr)
        return 2

    try:
        binding = compute_input_binding(ckpt, kind, "qwen4_moe", tag, patterns, norm_skip_strs, not_bf16)
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"convert.py: invalid checkpoint or option: {exc}", file=sys.stderr)
        return 2

    manifest_name = "f11.manifest" if kind == "f11" else "res.manifest"
    manifest_path = out_dir / manifest_name
    meta_path = out_dir / ".stbl_run_meta.json"

    already_done = manifest_path.is_file()
    meta_exists = meta_path.is_file()
    resumed = False
    unverified_meta = False

    if not already_done:
        lock_err = check_dir_unlocked(out_dir)
        if lock_err is not None:
            print(f"convert.py: {lock_err}", file=sys.stderr)
            return 8

        if kind == "f11":
            prog_path = out_dir / "progress.tsv"
            if prog_path.exists():
                prog_err = validate_progress_tsv(prog_path)
                if prog_err is not None:
                    print(f"convert.py: refusing invalid progress state: {prog_err}", file=sys.stderr)
                    return 5

    if meta_exists:
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as exc:
            print(f"convert.py: unreadable {meta_path}: {exc}", file=sys.stderr)
            return 5
        schema_err = validate_saved_binding_schema(saved)
        if schema_err is not None:
            print(f"convert.py: invalid {meta_path}: {schema_err}", file=sys.stderr)
            return 5
        diff = compare_bindings(saved, binding)
        if diff is not None:
            print(f"convert.py: refusing resume into {out_dir}: {diff}", file=sys.stderr)
            return 2
        if already_done:
            unverified_meta = True
        else:
            resumed = True
    elif not already_done:
        if out_dir.exists():
            with os.scandir(out_dir) as it:
                if any(entry.name != ".DS_Store" for entry in it):
                    resumed = True
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(meta_path, binding)

    if already_done:
        man_info_pre, man_err_pre = parse_existing_manifest(manifest_path, kind)
        if man_info_pre is None:
            print(f"convert.py: invalid existing manifest {manifest_path}: {man_err_pre}", file=sys.stderr)
            return 2
        if man_info_pre.get("model_type") != "qwen4_moe":
            print(
                f"convert.py: existing {manifest_path} has model_type={man_info_pre.get('model_type')!r}, expected 'qwen4_moe'",
                file=sys.stderr,
            )
            return 2
        if man_info_pre.get("tag") != tag:
            print(
                f"convert.py: existing {manifest_path} has tag={man_info_pre.get('tag')!r}, requested {tag!r}",
                file=sys.stderr,
            )
            return 2
        if man_info_pre.get("config_crc32c") != binding["config_crc32c"]:
            print(
                f"convert.py: existing {manifest_path} config_crc32c does not match checkpoint",
                file=sys.stderr,
            )
            return 2
        if kind == "f11" and man_info_pre.get("patterns") != list(patterns):
            print(
                f"convert.py: existing {manifest_path} patterns differ from requested patterns",
                file=sys.stderr,
            )
            return 2
        if kind == "f11res":
            if man_info_pre.get("skip_shapes") != set(norm_skip_tuples):
                print(
                    f"convert.py: existing {manifest_path} skip_shapes={sorted(man_info_pre.get('skip_shapes', set()))} != requested {norm_skip_tuples}",
                    file=sys.stderr,
                )
                return 2
            if bool(man_info_pre.get("not_bf16_pass")) != (not_bf16 == "pass"):
                print(
                    f"convert.py: existing {manifest_path} not-bf16 setting differs from requested {not_bf16!r}",
                    file=sys.stderr,
                )
                return 2
    else:
        if kind == "f11":
            cmd = [
                str(build_dir / "f12conv"),
                "--format",
                "f11",
                "--threads",
                str(threads),
                "--group",
                str(group),
                "--min-free-gb",
                str(min_free_gb),
                "--model-type",
                "qwen4_moe",
                "--tag",
                tag,
                "--write",
                "seq",
                str(ckpt),
                str(out_dir),
                *patterns,
            ]
        else:
            cmd = [
                str(build_dir / "f12resconv"),
                "--format",
                "f11",
                "--min-free-gb",
                str(min_free_gb),
                "--model-type",
                "qwen4_moe",
                "--tag",
                tag,
            ]
            for sh in norm_skip_strs:
                cmd.extend(["--skip-shape", sh])
            if not_bf16 != "stop":
                cmd.extend(["--not-bf16", not_bf16])
            cmd.extend([str(ckpt), str(out_dir), *patterns])

        conv_proc = subprocess.run(cmd, check=False)
        if conv_proc.returncode != 0:
            return conv_proc.returncode

    # Always validate completed output (even if the manifest already existed before this call).
    man_info_post, _ = parse_existing_manifest(manifest_path, kind)
    manifest_shards = man_info_post.get("shards") if man_info_post is not None else None
    manifest_all_sha256 = (
        isinstance(manifest_shards, dict)
        and bool(manifest_shards)
        and all(bool(sha) for sha in manifest_shards.values())
    )
    source_certain = bool(binding["source_identity_certain"])
    identity_complete = source_certain and manifest_all_sha256
    if verify_mode == "full" or resumed or unverified_meta or not identity_complete:
        chosen_verify_mode = "full"
    elif verify_mode == "auto":
        chosen_verify_mode = "sample"
    else:
        chosen_verify_mode = verify_mode

    v_cmd = [
        str(build_dir / "verify"),
        "--ckpt",
        str(ckpt),
        "--mode",
        chosen_verify_mode,
        "--spec",
        spec,
    ]
    if kind == "f11":
        v_cmd.extend(["--f11", str(out_dir), "--no-f11res"])
    else:
        v_cmd.extend(["--no-f11", "--f11res", str(out_dir)])
    if not_bf16 == "pass":
        v_cmd.append("--allow-not-bf16-pass")

    v_proc = subprocess.run(v_cmd, check=False)
    if v_proc.returncode != 0:
        if not meta_path.exists() and out_dir.is_dir():
            try:
                write_json_atomic(meta_path, binding)
            except OSError as exc:
                print(f"convert.py: cannot record failed verification in {meta_path}: {exc}", file=sys.stderr)
        print(
            f"convert.py: post-conversion verification failed for {out_dir} (mode={chosen_verify_mode})",
            file=sys.stderr,
        )
        return v_proc.returncode

    meta_path.unlink(missing_ok=True)  # another run that verified the same store may have removed it
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(argv)
    except OSError as exc:
        print(f"convert.py: I/O error: {exc}", file=sys.stderr)
        return 5


def run(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe F11 conversion wrapper with resume binding and verification.")
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out-f11", type=Path, default=None)
    ap.add_argument("--out-f11res", type=Path, default=None)
    ap.add_argument("--skip-f11", action="store_true")
    ap.add_argument("--skip-f11res", action="store_true")
    ap.add_argument("--spec", choices=("registry", "production"), default="production")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--min-free-gb", type=float, default=100.0)
    ap.add_argument("--tag", default="unknown")
    ap.add_argument("--skip-shape", action="append", default=[])
    ap.add_argument("--not-bf16", choices=("stop", "pass"), default="stop")
    ap.add_argument("--verify-mode", choices=("auto", "metadata", "sample", "full"), default="auto")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.skip_f11 and args.skip_f11res:
        print("convert.py: both --skip-f11 and --skip-f11res specified; nothing to convert or verify", file=sys.stderr)
        return 2

    if not args.tag or not args.tag.isprintable() or any(c.isspace() for c in args.tag):
        ap.error("--tag must be a non-empty printable token without whitespace")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 0:
        ap.error("--min-free-gb must be finite and non-negative")
    if not (1 <= args.threads <= 0x7FFFFFFF and 1 <= args.group <= 0x7FFFFFFF):
        ap.error("--threads and --group must be positive int32 values")
    try:
        skip_tuples, skip_shapes = parse_skip_shapes(args.skip_shape)
    except ValueError as exc:
        ap.error(str(exc))

    expert_pats, res_pats = load_qwen4_patterns()
    f11_out = args.out_f11 or Path(str(args.ckpt).rstrip("/") + ".f11")
    res_out = args.out_f11res or Path(str(args.ckpt).rstrip("/") + ".f11res")

    if not args.skip_f11 and not args.skip_f11res and paths_overlap(f11_out, res_out):
        print(f"convert.py: expert and resident output directories overlap: {f11_out} vs {res_out}", file=sys.stderr)
        return 2

    # Preflight checks both pattern lists. Only the resident writer and its
    # resume binding inherit the resident-specific policy.
    pf_cmd = [
        str(args.build_dir / "verify"),
        "--ckpt",
        str(args.ckpt),
        "--no-f11",
        "--no-f11res",
        "--mode",
        "preflight",
        "--spec",
        args.spec,
    ]
    if args.not_bf16 == "pass":
        pf_cmd.append("--allow-not-bf16-pass")
    for shape in skip_shapes:
        pf_cmd.extend(["--skip-shape", shape])
    rc = subprocess.run(pf_cmd, check=False).returncode
    if rc:
        return rc

    for kind, skip, out_dir, patterns in (
        ("f11", args.skip_f11, f11_out, expert_pats),
        ("f11res", args.skip_f11res, res_out, res_pats),
    ):
        if skip:
            continue
        rc = run_one_store(
            kind=kind,
            build_dir=args.build_dir,
            ckpt=args.ckpt,
            out_dir=out_dir,
            spec=args.spec,
            threads=args.threads,
            group=args.group,
            min_free_gb=args.min_free_gb,
            tag=args.tag,
            norm_skip_tuples=skip_tuples if kind == "f11res" else [],
            norm_skip_strs=skip_shapes if kind == "f11res" else [],
            not_bf16=args.not_bf16 if kind == "f11res" else "stop",
            verify_mode=args.verify_mode,
            patterns=patterns,
        )
        if rc:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
