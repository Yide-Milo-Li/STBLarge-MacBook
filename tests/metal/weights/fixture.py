"""Synthetic two-shard Qwen4 BF16 checkpoint generator and inspection helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_JSON_PATH = REPO_ROOT / "stbl" / "models" / "qwen4_moe" / "model.json"

SHARDS = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)

EDGE_BF16_WORDS = np.array(
    [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # +min subnormal
        0x007F,  # +max subnormal
        0x8001,  # -min subnormal
        0x807F,  # -max subnormal
        0x0080,  # min normal exp=1
        0x7C80,  # exp=249
        0x7F00,  # exp=254
        0x7F7F,  # max finite BF16
        0xFF7F,  # min finite BF16
        0x7F80,  # +Inf
        0xFF80,  # -Inf
        0x7FC1,  # quiet NaN payload 1
        0xFFFF,  # quiet NaN payload max
        0x7F81,  # signaling NaN payload
    ],
    dtype=np.uint16,
)


def load_qwen4_registry() -> dict[str, object]:
    """Load the pinned Qwen4-35B-A3B model.json registry specification."""
    with open(MODEL_JSON_PATH, "r", encoding="utf-8") as f:
        model = json.load(f)
    expert_pats = list(model["expert_tensors"])
    res_run = model["convert"][1]["run"]
    resident_pats = [x for x in res_run if isinstance(x, str) and x.endswith(".weight")]
    assert len(expert_pats) == 4, f"unexpected expert_tensors count: {len(expert_pats)}"
    assert len(resident_pats) == 23, f"unexpected resident pattern count: {len(resident_pats)}"
    return {
        "model": model,
        "expert_patterns": expert_pats,
        "resident_patterns": resident_pats,
    }


def f11_expert_block_bytes(rows: int, k: int) -> int:
    t = k % 512
    tail_cb = ((3 * t + 63) // 64 + 7) // 8 * 8
    row_bytes = (k // 512) * 704 + (t + 8 * tail_cb if t else 0)
    return ((rows * row_bytes + rows * 16 + 4095) // 4096) * 4096


def parse_safetensors_headers(ckpt_dir: Path) -> dict[str, tuple[str, str, list[int], int, int]]:
    """Return tensor -> (shard_name, dtype, shape, abs_offset, nbytes)."""
    idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    out: dict[str, tuple[str, str, list[int], int, int]] = {}
    for shard_name in sorted(set(idx["weight_map"].values())):
        p = ckpt_dir / shard_name
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = v["data_offsets"]
            out[k] = (shard_name, v["dtype"], list(v["shape"]), 8 + hlen + off0, off1 - off0)
    return out


def make_bf16_payload(
    shape: tuple[int, ...],
    seed: int,
    *,
    mode: str = "mixed",
    base_exp: int = 124,
    last_elem_exception: bool = False,
) -> np.ndarray:
    """Create a deterministic uint16 BF16 tensor adhering to F11 per-thread/lane limits.

    Every row stays predominantly inside a 7-exponent window [base_exp, base_exp + 6],
    with sparse deterministic exceptions outside that window so per-thread/per-lane
    exception counts stay strictly below 255 even at k = 2048.
    """
    rows = shape[-2]
    k = shape[-1]
    outer = shape[0] if len(shape) == 3 else 1
    rng = np.random.default_rng(seed)

    if mode == "zero":
        return np.zeros(shape, dtype=np.uint16)

    total_rows = outer * rows
    row_idx = np.arange(total_rows, dtype=np.uint32)[:, None]
    col_idx = np.arange(k, dtype=np.uint32)[None, :]

    if mode == "no_exc":
        exp_offset = ((rng.integers(0, 7, size=(total_rows, k), dtype=np.uint16)) + 0) & 0x7
        # Keep strictly within [base_exp, base_exp + 6].
        exp = (np.uint16(base_exp) + (exp_offset % 7)).astype(np.uint16)
        sign = rng.integers(0, 2, size=(total_rows, k), dtype=np.uint16)
        mant = rng.integers(0, 128, size=(total_rows, k), dtype=np.uint16)
        arr = ((sign << 15) | (exp << 7) | mant).astype(np.uint16)
        return arr.reshape(shape)

    # Normal mixed mode: majority inside [base_exp, base_exp + 6], varied per row.
    row_bases = ((base_exp + (np.arange(total_rows, dtype=np.uint16) * 3) % 16) % 240)[:, None]
    exp_delta = rng.integers(0, 7, size=(total_rows, k), dtype=np.uint16)
    exp = row_bases + exp_delta
    sign = rng.integers(0, 2, size=(total_rows, k), dtype=np.uint16)
    mant = ((row_idx * 17 + col_idx * 31 + seed) & 0x7F).astype(np.uint16)
    arr = ((sign << 15) | (exp << 7) | mant).astype(np.uint16)

    # K thread j owns columns (c % 32) // 4. A stride of 68 rotates through
    # all eight threads. Keep one row in four concentrated on a single thread.
    edge_n = len(EDGE_BF16_WORDS)
    for r in range(total_rows):
        start_c = (r * 13 + seed) % 32
        stride = 64 if r % 4 == 0 else 68
        cols = range(start_c, k, stride)[:24]
        for idx, c in enumerate(cols):
            arr[r, c] = EDGE_BF16_WORDS[(r + idx + seed) % edge_n]

    if last_elem_exception and total_rows > 0 and k > 0:
        # Ensure the very last BF16 element cannot fall inside the row's 7-exp base window.
        last_base = int(row_bases[-1, 0])
        arr[-1, -1] = np.uint16(0xFFFF if last_base < 240 else 0x0001)

    return arr.reshape(shape)


def write_safetensors_shard(
    path: Path,
    tensors: Sequence[tuple[str, np.ndarray, str]],
) -> None:
    """Write a safetensors file from (name, array, dtype_str) tuples."""
    header: dict[str, object] = {}
    offset = 0
    blobs: list[bytes] = []
    for name, arr, dtype_str in tensors:
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.writelines(blobs)


def build_fixture(
    out_dir: Path,
    suite: str = "small",
    seed_offset: int = 0,
) -> dict[str, object]:
    """Create a synthetic two-shard Qwen4 checkpoint under out_dir."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if suite == "small":
        cfg = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 2,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "mtp_num_hidden_layers": 1,
            },
        }
        shard0_specs = [
            (
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                make_bf16_payload((2, 16, 512), 101 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.layers.0.mlp.experts.down_proj",
                np.concatenate(
                    [
                        make_bf16_payload((1, 12, 544), 102 + seed_offset, mode="no_exc", base_exp=120),
                        make_bf16_payload((1, 12, 544), 103 + seed_offset, mode="mixed"),
                    ],
                    axis=0,
                ),
                "BF16",
            ),
            (
                "model.language_model.layers.1.mlp.experts.gate_up_proj",
                # Exercise an empty exception window at a nonzero base on Metal.
                make_bf16_payload((2, 16, 512), 104 + seed_offset, mode="no_exc"),
                "BF16",
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                make_bf16_payload((16, 512), 201 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                make_bf16_payload((12, 64), 202 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                make_bf16_payload((8, 544), 203 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                make_bf16_payload((8, 512), 204 + seed_offset, mode="mixed"),
                "BF16",
            ),
        ]
        shard1_specs = [
            (
                "model.language_model.layers.1.mlp.experts.down_proj",
                make_bf16_payload((2, 12, 544), 105 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "mtp.layers.0.mlp.experts.gate_up_proj",
                make_bf16_payload((2, 16, 512), 106 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "mtp.layers.0.mlp.experts.down_proj",
                make_bf16_payload((2, 12, 544), 107 + seed_offset, mode="mixed", last_elem_exception=True),
                "BF16",
            ),
            (
                "model.language_model.layers.1.self_attn.q_proj.weight",
                make_bf16_payload((16, 1024), 205 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.layers.1.self_attn.o_proj.weight",
                make_bf16_payload((8, 512), 206 + seed_offset, mode="no_exc", base_exp=122),
                "BF16",
            ),
            (
                "model.language_model.layers.1.ple.key_proj.weight",
                make_bf16_payload((16, 512), 207 + seed_offset, mode="zero"),
                "BF16",
            ),
            (
                "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight",
                make_bf16_payload((8, 480), 208 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                make_bf16_payload((8, 32), 209 + seed_offset, mode="mixed", last_elem_exception=True),
                "BF16",
            ),
            # Out-of-scope tensors (left untouched in checkpoint)
            (
                "model.language_model.embed_tokens.weight",
                make_bf16_payload((16, 32), 301 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "mtp.fc.weight",
                make_bf16_payload((16, 64), 302 + seed_offset, mode="mixed"),
                "BF16",
            ),
        ]
    elif suite == "qwen-shapes":
        cfg = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 1,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "mtp_num_hidden_layers": 1,
            },
        }
        shard0_specs = [
            (
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                make_bf16_payload((2, 1024, 2048), 401 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.layers.0.mlp.experts.down_proj",
                make_bf16_payload((2, 2048, 512), 402 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                make_bf16_payload((2048, 2048), 501 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                make_bf16_payload((256, 2048), 502 + seed_offset, mode="mixed"),
                "BF16",
            ),
        ]
        shard1_specs = [
            (
                "mtp.layers.0.mlp.experts.gate_up_proj",
                make_bf16_payload((2, 1024, 2048), 403 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "mtp.layers.0.mlp.experts.down_proj",
                make_bf16_payload((2, 2048, 512), 404 + seed_offset, mode="mixed", last_elem_exception=True),
                "BF16",
            ),
            (
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                make_bf16_payload((2048, 256), 503 + seed_offset, mode="mixed"),
                "BF16",
            ),
            (
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                make_bf16_payload((2048, 256), 504 + seed_offset, mode="mixed", last_elem_exception=True),
                "BF16",
            ),
            (
                "model.language_model.embed_tokens.weight",
                make_bf16_payload((16, 64), 601 + seed_offset, mode="mixed"),
                "BF16",
            ),
        ]
    else:
        raise ValueError(f"unknown fixture suite: {suite}")

    write_safetensors_shard(out_dir / SHARDS[0], shard0_specs)
    write_safetensors_shard(out_dir / SHARDS[1], shard1_specs)

    weight_map = {name: SHARDS[0] for name, _, _ in shard0_specs}
    weight_map.update({name: SHARDS[1] for name, _, _ in shard1_specs})
    with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"weight_map": weight_map}, f, indent=2)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    return {
        "suite": suite,
        "checkpoint_dir": str(out_dir),
        "shard0_tensors": [n for n, _, _ in shard0_specs],
        "shard1_tensors": [n for n, _, _ in shard1_specs],
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_dir(root: Path) -> dict[str, str]:
    """Return relative-path -> sha256 for all files under root."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() or p.is_symlink():
            out[str(p.relative_to(root))] = sha256_file(p)
    return out


def make_hf_snapshot(hub_root: Path, src_dir: Path) -> Path:
    """Create a Hugging Face hub snapshot where .safetensors files symlink to blobs/<sha256>."""
    snap = hub_root / "snapshots" / ("0" * 40)
    blobs = hub_root / "blobs"
    if hub_root.exists():
        shutil.rmtree(hub_root)
    snap.mkdir(parents=True, exist_ok=True)
    blobs.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        digest = sha256_file(item)
        blob_name = digest if item.name.endswith(".safetensors") else digest[:40]
        shutil.copy2(item, blobs / blob_name)
        os.symlink(os.path.join("..", "..", "blobs", blob_name), snap / item.name)
    return snap


def make_local_dir_metadata(ckpt_dir: Path, stale: bool = False) -> None:
    """Write .cache/huggingface/download/<file>.metadata notes for shard files."""
    meta_dir = ckpt_dir / ".cache" / "huggingface" / "download"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for shard in SHARDS:
        p = ckpt_dir / shard
        if not p.exists():
            continue
        mtime = p.stat().st_mtime
        ts = mtime - 60.0 if stale else mtime + 5.0
        (meta_dir / f"{shard}.metadata").write_text(
            f"{'1' * 40}\n{sha256_file(p)}\n{ts}\n",
            encoding="utf-8",
        )


def run_converters(
    build_dir: Path,
    ckpt_dir: Path,
    *,
    f11_out: Path | None = None,
    f11res_out: Path | None = None,
    tag: str = "test-tag",
    threads: int = 1,
    group: int = 1,
    extra_res_args: Sequence[str] = (),
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, subprocess.CompletedProcess]:
    """Invoke f12conv and f12resconv directly with --format f11 --model-type qwen4_moe."""
    reg = load_qwen4_registry()
    f11_dir = f11_out or Path(str(ckpt_dir) + ".f11")
    f11res_dir = f11res_out or Path(str(ckpt_dir) + ".f11res")

    cmd_env = os.environ.copy()
    if env:
        cmd_env.update(env)

    r1 = subprocess.run(
        [
            str(build_dir / "f12conv"),
            "--format",
            "f11",
            "--threads",
            str(threads),
            "--group",
            str(group),
            "--min-free-gb",
            "0",
            "--model-type",
            "qwen4_moe",
            "--tag",
            tag,
            "--write",
            "seq",
            str(ckpt_dir),
            str(f11_dir),
            *reg["expert_patterns"],
        ],
        check=False,
        capture_output=True,
        text=True,
        env=cmd_env,
        timeout=300,
    )
    r2 = subprocess.run(
        [
            str(build_dir / "f12resconv"),
            "--format",
            "f11",
            "--min-free-gb",
            "0",
            "--model-type",
            "qwen4_moe",
            "--tag",
            tag,
            *extra_res_args,
            str(ckpt_dir),
            str(f11res_dir),
            *reg["resident_patterns"],
        ],
        check=False,
        capture_output=True,
        text=True,
        env=cmd_env,
        timeout=300,
    )
    return r1, r2


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic Qwen4 F11 test fixtures.")
    ap.add_argument("--out", required=True, type=Path, help="Output checkpoint directory")
    ap.add_argument("--suite", choices=("small", "qwen-shapes"), default="small")
    ap.add_argument("--hf-hub", type=Path, default=None, help="Optional HF hub wrapper output")
    ap.add_argument("--convert-build-dir", type=Path, default=None, help="Optional build dir to also run converters")
    args = ap.parse_args(list(argv) if argv is not None else None)

    info = build_fixture(args.out, suite=args.suite)
    ckpt = args.out
    if args.hf_hub is not None:
        ckpt = make_hf_snapshot(args.hf_hub, args.out)
        info["hf_snapshot"] = str(ckpt)
    if args.convert_build_dir is not None:
        r1, r2 = run_converters(args.convert_build_dir, ckpt)
        if r1.returncode != 0 or r2.returncode != 0:
            raise SystemExit(
                f"converter failed: f12conv={r1.returncode} {r1.stdout}{r1.stderr}\n"
                f"f12resconv={r2.returncode} {r2.stdout}{r2.stderr}"
            )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
