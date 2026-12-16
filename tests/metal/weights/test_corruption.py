"""Comprehensive corruption, refusal, and mismatch-reporting tests."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture


def crc32c(data: bytes, init: int = 0) -> int:
    if not hasattr(crc32c, "_t"):
        t = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
            t.append(c)
        crc32c._t = t
    t = crc32c._t
    c = init ^ 0xFFFFFFFF
    for b in data:
        c = t[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def run_verify(
    verify_bin: Path,
    ckpt: Path,
    f11_dir: Path | None,
    res_dir: Path | None,
    mode: str,
    *,
    seed: int = 1,
    extra_args: tuple[str, ...] = (),
) -> tuple[int, dict[str, object], str]:
    cmd = [
        str(verify_bin),
        "--ckpt",
        str(ckpt),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--spec",
        "registry",
        "--json",
        "-",
        *extra_args,
    ]
    if f11_dir is not None:
        cmd.extend(["--f11", str(f11_dir)])
    else:
        cmd.append("--no-f11")
    if res_dir is not None:
        cmd.extend(["--f11res", str(res_dir)])
    else:
        cmd.append("--no-f11res")
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    data = json.loads(r.stdout) if r.stdout.strip() else {}
    return r.returncode, data, r.stderr


def clone_tree(src_ckpt: Path, src_f11: Path, src_res: Path, dst_root: Path) -> tuple[Path, Path, Path]:
    c = dst_root / "ckpt"
    f = dst_root / "ckpt.f11"
    r = dst_root / "ckpt.f11res"
    shutil.copytree(src_ckpt, c, symlinks=True)
    shutil.copytree(src_f11, f, symlinks=True)
    shutil.copytree(src_res, r, symlinks=True)
    return c, f, r


def replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"mutation target {old!r} not found in manifest"
    return text.replace(old, new, 1)


def expect_fail(
    label: str,
    verify_bin: Path,
    base_ckpt: Path,
    base_f11: Path,
    base_res: Path,
    mode: str,
    mutator: Callable[[Path, Path, Path], None],
    *,
    expect_text: str = "",
    extra_args: tuple[str, ...] = (),
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="stbl-corrupt-case-") as td:
        c, f, r = clone_tree(base_ckpt, base_f11, base_res, Path(td))
        mutator(c, f, r)
        rc, report, stderr = run_verify(verify_bin, c, f, r, mode, extra_args=extra_args)
        assert rc != 0, f"[{label}] expected nonzero exit in mode={mode}, got rc=0"
        combined = stderr + "\n" + json.dumps(report)
        if expect_text:
            assert expect_text.lower() in combined.lower(), (
                f"[{label}] expected {expect_text!r} in diagnostics:\n{combined}"
            )
        return report


def rewrite_shard_header_dtype(shard_path: Path, tensor_name: str, new_dtype: str) -> None:
    raw = bytearray(shard_path.read_bytes())
    hlen = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(bytes(raw[8 : 8 + hlen]).decode("utf-8"))
    hdr[tensor_name]["dtype"] = new_dtype
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    while len(new_hdr) % 8 != 0:
        new_hdr += b" "
    out = struct.pack("<Q", len(new_hdr)) + new_hdr + raw[8 + hlen :]
    shard_path.write_bytes(out)


def test_corruption(build_dir: Path, verify_bin: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="stbl-corrupt-") as td:
        root = Path(td)
        base_ckpt = root / "base_ckpt"
        fixture.build_fixture(base_ckpt, suite="small")
        r1, r2 = fixture.run_converters(build_dir, base_ckpt)
        assert r1.returncode == 0 and r2.returncode == 0
        base_f11 = Path(str(base_ckpt) + ".f11")
        base_res = Path(str(base_ckpt) + ".f11res")

        # 1) Unsupported version & wrong magic
        expect_fail(
            "f11_bad_version",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once((f / "f11.manifest").read_text(), "stbl-f11 1", "stbl-f11 2")
            ),
            expect_text="f11.manifest",
        )
        expect_fail(
            "res_bad_version",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (r / "res.manifest").write_text(
                replace_once((r / "res.manifest").read_text(), "stbl-f11res 1", "stbl-f11res 2")
            ),
            expect_text="res.manifest",
        )
        expect_fail(
            "f11_wrong_magic",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once((f / "f11.manifest").read_text(), "stbl-f11 1", "stbl-f12 1")
            ),
            expect_text="header",
        )

        # 2) Missing end line & trailing line after end
        expect_fail(
            "f11_missing_end",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                "\n".join((f / "f11.manifest").read_text().splitlines()[:-1]) + "\n"
            ),
            expect_text="incomplete",
        )
        expect_fail(
            "res_trailing_after_end",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (r / "res.manifest").write_text((r / "res.manifest").read_text() + "tag extra\n"),
            expect_text="end",
        )

        # 3) Duplicate layer & duplicate resident entry
        def dup_layer(c, f, r):
            lines = (f / "f11.manifest").read_text().splitlines()
            layer0 = next(ln for ln in lines if ln.startswith("layer 0 "))
            lines.insert(lines.index(layer0) + 1, layer0)
            (f / "f11.manifest").write_text("\n".join(lines) + "\n")

        expect_fail(
            "f11_dup_layer", verify_bin, base_ckpt, base_f11, base_res, "metadata", dup_layer, expect_text="duplicate"
        )

        def dup_mat(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            m0 = next(ln for ln in lines if ln.startswith("mat "))
            lines.insert(lines.index(m0) + 1, m0)
            (r / "res.manifest").write_text("\n".join(lines) + "\n")

        expect_fail(
            "res_dup_mat", verify_bin, base_ckpt, base_f11, base_res, "metadata", dup_mat, expect_text="duplicate"
        )

        # 4) Wrong group (bad pattern from AND MTP tensor placed under main layer 0)
        expect_fail(
            "f11_wrong_group_from",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once((f / "f11.manifest").read_text(), "from 2", "from 99")
            ),
            expect_text="from",
        )
        expect_fail(
            "f11_wrong_group_tensor",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once(
                    (f / "f11.manifest").read_text(),
                    "src 0 0 model.language_model.layers.0.mlp.experts.gate_up_proj",
                    "src 0 0 mtp.layers.0.mlp.experts.gate_up_proj",
                )
            ),
            expect_text="tensor",
        )

        # 5) Wrong dtype (shard header BF16 -> F32 caught by StDir, and BF16 -> F16 with updated header CRC caught by catalog)
        expect_fail(
            "wrong_dtype_f32",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: rewrite_shard_header_dtype(
                c / fixture.SHARDS[0],
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "F32",
            ),
            expect_text="size mismatch",
        )

        def wrong_dtype_f16_valid_hdr_crc(c, f, r):
            sh_p = c / fixture.SHARDS[0]
            old_raw = sh_p.read_bytes()
            old_hlen = struct.unpack_from("<Q", old_raw, 0)[0]
            old_crc = f"{crc32c(old_raw[: 8 + old_hlen]):08x}"
            rewrite_shard_header_dtype(
                sh_p,
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "F16",
            )
            new_raw = sh_p.read_bytes()
            new_hlen = struct.unpack_from("<Q", new_raw, 0)[0]
            new_crc = f"{crc32c(new_raw[: 8 + new_hlen]):08x}"
            for mp in (f / "f11.manifest", r / "res.manifest"):
                mp.write_text(mp.read_text().replace(old_crc, new_crc))

        expect_fail(
            "wrong_dtype_f16_catalog",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            wrong_dtype_f16_valid_hdr_crc,
            expect_text="3-D BF16",
        )

        # 6) Bad shape in manifest
        expect_fail(
            "f11_bad_shape",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once((f / "f11.manifest").read_text(), " 16 512 0 ", " 15 512 0 ")
            ),
            expect_text="shape",
        )

        # 7) Tensor swap (swap gate_up_proj and down_proj names in layer 0)
        def swap_tensors(c, f, r):
            txt = (f / "f11.manifest").read_text()
            txt = replace_once(txt, "layers.0.mlp.experts.gate_up_proj", "TMP_NAME")
            txt = replace_once(txt, "layers.0.mlp.experts.down_proj", "layers.0.mlp.experts.gate_up_proj")
            txt = replace_once(txt, "TMP_NAME", "layers.0.mlp.experts.down_proj")
            (f / "f11.manifest").write_text(txt)

        expect_fail(
            "f11_tensor_swap", verify_bin, base_ckpt, base_f11, base_res, "metadata", swap_tensors, expect_text="tensor"
        )

        # 8) Offset overflow in manifest
        def res_offset_overflow(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            mi = next(i for i, ln in enumerate(lines) if ln.startswith("mat "))
            w = lines[mi].split()
            w[6] = "18446744073709547520"  # UINT64_MAX & ~4095 -> aligned, overflows on + bytes
            lines[mi] = " ".join(w)
            (r / "res.manifest").write_text("\n".join(lines) + "\n")

        expect_fail(
            "res_offset_overflow",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            res_offset_overflow,
            expect_text="overflow",
        )

        # 9) Path outside store (../ traversal and symlink escaping store dir)
        expect_fail(
            "f11_path_traversal",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once((f / "f11.manifest").read_text(), " L00.f11 ", " ../L00.f11 ")
            ),
            expect_text="../L00.f11",
        )

        def symlink_escape(c, f, r):
            outside = f.parent / "escaped_L00.f11"
            shutil.move(f / "L00.f11", outside)
            os.symlink(outside, f / "L00.f11")

        expect_fail(
            "f11_symlink_escape",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            symlink_escape,
            expect_text="escapes",
        )

        # 10) Unsupported resident scope & undeclared skip shape
        expect_fail(
            "res_bad_scope",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (r / "res.manifest").write_text(
                replace_once((r / "res.manifest").read_text(), "scope all", "scope bogus")
            ),
            expect_text="scope",
        )
        expect_fail(
            "res_not_bf16_disallowed",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (r / "res.manifest").write_text(
                replace_once((r / "res.manifest").read_text(), "scope all", "scope not-bf16 pass")
            ),
            expect_text="not-bf16 pass",
        )

        def undeclared_skip_shape(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            skipped = None
            out = []
            for ln in lines:
                w = ln.split()
                if w and w[0] == "mat" and "hyper_connection_mixer.input_mix_weight_up.weight" in w[1]:
                    skipped = (int(w[4]) * int(w[5]) * 2, int(w[7]), int(w[8]))
                    out.append(f"skip {w[1]} {w[2]} {w[3]} {w[4]} {w[5]}")
                    continue
                if w and w[0] == "total" and skipped is not None:
                    cnt = int(w[1]) - 1
                    raw = int(w[2]) - skipped[0]
                    packed = int(w[3]) - skipped[1]
                    esc = int(w[4]) - skipped[2]
                    out.append(f"total {cnt} {raw} {packed} {esc} 0.700000")
                    continue
                out.append(ln)
            assert skipped is not None
            (r / "res.manifest").write_text("\n".join(out) + "\n")
            os.truncate(r / "res.bin", (r / "res.bin").stat().st_size - skipped[1])

        expect_fail(
            "res_undeclared_skip_shape",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            undeclared_skip_shape,
            expect_text="not declared in scope",
        )

        # 11) Missing required layer & missing fixed-name resident tensor
        def drop_mtp_layer(c, f, r):
            lines = [
                ln
                for ln in (f / "f11.manifest").read_text().splitlines()
                if not ln.startswith(("layer 2 ", "src 2 "))
            ]
            (f / "f11.manifest").write_text("\n".join(lines) + "\n")

        expect_fail(
            "f11_missing_mtp_layer",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            drop_mtp_layer,
            expect_text="layer",
        )

        def drop_fixed_resident(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            dropped = None
            kept = []
            for ln in lines:
                w = ln.split()
                if w and w[0] == "mat" and "hyper_connection_mixer.input_mix_weight_up.weight" in w[1]:
                    dropped = (int(w[4]) * int(w[5]) * 2, int(w[7]), int(w[8]))
                    continue
                if w and w[0] == "total" and dropped is not None:
                    cnt = int(w[1]) - 1
                    raw = int(w[2]) - dropped[0]
                    packed = int(w[3]) - dropped[1]
                    esc = int(w[4]) - dropped[2]
                    kept.append(f"total {cnt} {raw} {packed} {esc} 0.700000")
                    continue
                kept.append(ln)
            assert dropped is not None
            (r / "res.manifest").write_text("\n".join(kept) + "\n")
            os.truncate(r / "res.bin", (r / "res.bin").stat().st_size - dropped[1])

        expect_fail(
            "res_missing_fixed",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            drop_fixed_resident,
            expect_text="missing",
        )

        # 12) Overlapping resident blocks
        def overlap_res(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            mat_indices = [i for i, ln in enumerate(lines) if ln.startswith("mat ")]
            assert len(mat_indices) >= 2
            w = lines[mat_indices[1]].split()
            w[6] = "0"  # force second block to start at offset 0
            lines[mat_indices[1]] = " ".join(w)
            (r / "res.manifest").write_text("\n".join(lines) + "\n")

        expect_fail(
            "res_overlap", verify_bin, base_ckpt, base_f11, base_res, "metadata", overlap_res, expect_text="overlap"
        )

        # 13) config_crc32c mismatch & model_type mismatch
        def bad_cfg_crc(c, f, r):
            lines = (f / "f11.manifest").read_text().splitlines()
            out = ["config_crc32c 00000000" if ln.startswith("config_crc32c ") else ln for ln in lines]
            (f / "f11.manifest").write_text("\n".join(out) + "\n")

        expect_fail(
            "cfg_crc_mismatch",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            bad_cfg_crc,
            expect_text="config_crc32c",
        )
        expect_fail(
            "model_type_mismatch",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (c / "config.json").write_text(
                replace_once((c / "config.json").read_text(), "qwen4_moe", "other_model")
            ),
            expect_text="model_type",
        )

        # 14) HF snapshot shard SHA-256 mismatch
        snap_src = root / "hf_src"
        fixture.build_fixture(snap_src, suite="small", seed_offset=30)
        snap = fixture.make_hf_snapshot(root / "hf_hub", snap_src)
        sr1, sr2 = fixture.run_converters(build_dir, snap)
        assert sr1.returncode == 0 and sr2.returncode == 0
        alt_src = root / "hf_alt"
        fixture.build_fixture(alt_src, suite="small", seed_offset=31)
        alt_shard = alt_src / fixture.SHARDS[1]
        alt_sha = fixture.sha256_file(alt_shard)
        shutil.copy2(alt_shard, root / "hf_hub" / "blobs" / alt_sha)
        (snap / fixture.SHARDS[1]).unlink()
        os.symlink(os.path.join("..", "..", "blobs", alt_sha), snap / fixture.SHARDS[1])
        rc_hf, _, err_hf = run_verify(
            verify_bin, snap, Path(str(snap) + ".f11"), Path(str(snap) + ".f11res"), "metadata"
        )
        assert rc_hf != 0 and "sha256" in err_hf.lower(), err_hf

        # 15) Truncated data / index / exc files
        expect_fail(
            "trunc_l00",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: os.truncate(f / "L00.f11", (f / "L00.f11").stat().st_size - 4),
            expect_text="size",
        )
        expect_fail(
            "trunc_exc",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: os.truncate(f / "exc.bin", (f / "exc.bin").stat().st_size - 1),
            expect_text="exc.bin",
        )
        expect_fail(
            "trunc_index",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: os.truncate(f / "index.bin", (f / "index.bin").stat().st_size - 16),
            expect_text="index.bin",
        )
        expect_fail(
            "trunc_res",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: os.truncate(r / "res.bin", (r / "res.bin").stat().st_size - 64),
            expect_text="res.bin",
        )

        # 16) Corrupt index.bin: moved exception range caught at metadata
        def move_index_range(c, f, r):
            idx = bytearray((f / "index.bin").read_bytes())
            # Bump entry 0's first offset by +1 -> breaks contiguity
            crc_b, crc_o, esc, first = struct.unpack_from("<IIII", idx, 0)
            struct.pack_into("<IIII", idx, 0, crc_b, crc_o, esc, first + 1)
            (f / "index.bin").write_bytes(idx)

        expect_fail(
            "index_moved_range",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            move_index_range,
            expect_text="index.bin",
        )

        # 17) Corrupt index.bin: altered crc_block & altered crc_orig caught at full
        def bad_idx_crc_orig(c, f, r):
            idx = bytearray((f / "index.bin").read_bytes())
            crc_b, crc_o, esc, first = struct.unpack_from("<IIII", idx, 0)
            struct.pack_into("<IIII", idx, 0, crc_b, crc_o ^ 1, esc, first)
            (f / "index.bin").write_bytes(idx)

        expect_fail(
            "index_bad_crc_orig",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "full",
            bad_idx_crc_orig,
            expect_text="crc_orig",
        )

        def l0_b0_bytes(f: Path) -> int:
            for ln in (f / "f11.manifest").read_text().splitlines():
                w = ln.split()
                if len(w) >= 10 and w[0] == "src" and w[1] == "0" and w[2] == "0":
                    return int(w[9])
            raise AssertionError("missing src 0 0")

        # 18) Malformed RecK in L00.f11 (base = 250, with recomputed crc_block) caught at full
        def bad_rec_k(c, f, r):
            # L00 expert 0 block 0 (16x512): dense=16*704=11264; RecK[0].base is at byte 11264 + 4
            pbytes = l0_b0_bytes(f)
            l00 = bytearray((f / "L00.f11").read_bytes())
            l00[11264 + 4] = 250
            new_crc = crc32c(bytes(l00[:pbytes]))
            idx = bytearray((f / "index.bin").read_bytes())
            _, crc_o, esc, first = struct.unpack_from("<IIII", idx, 0)
            struct.pack_into("<IIII", idx, 0, new_crc, crc_o, esc, first)
            (f / "L00.f11").write_bytes(l00)
            (f / "index.bin").write_bytes(idx)

        expect_fail(
            "malformed_rec_k", verify_bin, base_ckpt, base_f11, base_res, "full", bad_rec_k, expect_text="records_k"
        )

        # 19) Malformed W block in res.bin (excess code==7 in lane 0 with updated CRC)
        # MUST fail cleanly without ASan/UBSan OOB crash!
        def corrupt_w_dense_code7(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            target_idx = next(i for i, ln in enumerate(lines) if ln.startswith("mat ") and "in_proj_qkv.weight" in ln)
            w = lines[target_idx].split()
            at, bsz = int(w[6]), int(w[7])
            res_bin = bytearray((r / "res.bin").read_bytes())
            # In W block, stage 0 codes for lane 0 start at dense offset 2048.
            # Force bits 0..15 of lane 0 code bytes to 0xFF (many code == 7 entries!).
            res_bin[at + 2048] = 0xFF
            res_bin[at + 2049] = 0xFF
            new_crc = crc32c(bytes(res_bin[at : at + bsz]))
            w[9] = f"{new_crc:08x}"
            lines[target_idx] = " ".join(w)
            (r / "res.bin").write_bytes(res_bin)
            (r / "res.manifest").write_text("\n".join(lines) + "\n")

        expect_fail(
            "corrupt_w_dense_code7",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "full",
            corrupt_w_dense_code7,
            expect_text="codes_w",
        )

        # 20) Altered packed byte in L00.f11 (without and with recomputed crc_block)
        def alter_l00_raw_crc(c, f, r):
            l00 = bytearray((f / "L00.f11").read_bytes())
            l00[0] ^= 0x01
            (f / "L00.f11").write_bytes(l00)

        expect_fail(
            "l00_crc_mismatch",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "full",
            alter_l00_raw_crc,
            expect_text="CRC32C",
        )

        def alter_l00_recomputed_crc(c, f, r):
            pbytes = l0_b0_bytes(f)
            l00 = bytearray((f / "L00.f11").read_bytes())
            l00[0] ^= 0x01
            new_crc = crc32c(bytes(l00[:pbytes]))
            idx = bytearray((f / "index.bin").read_bytes())
            _, crc_o, esc, first = struct.unpack_from("<IIII", idx, 0)
            struct.pack_into("<IIII", idx, 0, new_crc, crc_o, esc, first)
            (f / "L00.f11").write_bytes(l00)
            (f / "index.bin").write_bytes(idx)

        rep_l00 = expect_fail(
            "l00_word_mismatch",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "full",
            alter_l00_recomputed_crc,
            expect_text="word_mismatch",
        )
        assert rep_l00["failures"][0]["has_word_diff"] is True

        # 21) Flipped exponent byte in exc.bin (packed block CRC unchanged, index unchanged!)
        def flip_exc_byte(c, f, r):
            exc = bytearray((f / "exc.bin").read_bytes())
            exc[0] ^= 0x01
            (f / "exc.bin").write_bytes(exc)

        rep_exc = expect_fail(
            "exc_flipped_byte",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "full",
            flip_exc_byte,
            expect_text="word_mismatch",
        )
        f0 = rep_exc["failures"][0]
        assert f0["store"] == "expert"
        assert f0["group"] == "main" and f0["group_layer"] == 0 and f0["expert"] == 0 and f0["projection"] == 0
        assert f0["has_word_diff"] is True and f0["expected_word"] != f0["actual_word"]
        assert "byte_offset" in f0 and f0["byte_offset"] > 0

        # 22) Altered resident block byte in res.bin (without and with recomputed CRC)
        def alter_res_crc(c, f, r):
            rb = bytearray((r / "res.bin").read_bytes())
            rb[0] ^= 0x01
            (r / "res.bin").write_bytes(rb)

        expect_fail(
            "res_crc_mismatch", verify_bin, base_ckpt, base_f11, base_res, "full", alter_res_crc, expect_text="CRC32C"
        )

        def alter_res_recomputed(c, f, r):
            lines = (r / "res.manifest").read_text().splitlines()
            mi = next(i for i, ln in enumerate(lines) if ln.startswith("mat "))
            w = lines[mi].split()
            at, bsz = int(w[6]), int(w[7])
            rb = bytearray((r / "res.bin").read_bytes())
            rb[at] ^= 0x01
            w[9] = f"{crc32c(bytes(rb[at : at + bsz])):08x}"
            lines[mi] = " ".join(w)
            (r / "res.bin").write_bytes(rb)
            (r / "res.manifest").write_text("\n".join(lines) + "\n")

        rep_res = expect_fail(
            "res_word_mismatch",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "full",
            alter_res_recomputed,
            expect_text="word_mismatch",
        )
        assert rep_res["failures"][0]["store"] == "resident"
        assert rep_res["failures"][0]["has_word_diff"] is True

        # 23) Altered source payload with unchanged header/size on an UNSAMPLED expert block and resident matrix
        rc_s, s_rep, _ = run_verify(verify_bin, base_ckpt, base_f11, base_res, "sample", seed=1)
        assert rc_s == 0
        # Find which expert in layer 0 was sampled under seed=1, then corrupt the OTHER expert in layer 0.
        sampled_l0 = [x for x in s_rep["sampled_items"] if x.startswith("expert:main/0/")]
        sampled_e = int(sampled_l0[0].split("/e")[1].split("/")[0])
        unsampled_e = 1 - sampled_e

        with tempfile.TemporaryDirectory(prefix="stbl-unsampled-") as td2:
            c, f, r = clone_tree(base_ckpt, base_f11, base_res, Path(td2))
            # Mutate unsampled_e of layer 0 gate_up_proj in shard 0
            sh0_p = c / fixture.SHARDS[0]
            raw = bytearray(sh0_p.read_bytes())
            hlen = struct.unpack_from("<Q", raw, 0)[0]
            hdr = json.loads(bytes(raw[8 : 8 + hlen]).decode("utf-8"))
            off0 = hdr["model.language_model.layers.0.mlp.experts.gate_up_proj"]["data_offsets"][0]
            slice_bytes = 16 * 512 * 2
            mut_pos = 8 + hlen + off0 + unsampled_e * slice_bytes + 128
            raw[mut_pos] ^= 0xFF
            sh0_p.write_bytes(raw)

            # Metadata reports missing SHA-256; sample seed=1 misses unsampled_e; full catches it!
            rc_m, m_rep, _ = run_verify(verify_bin, c, f, r, "metadata")
            assert rc_m == 0 and m_rep["all_shards_sha256_verified"] is False
            rc_sm, _, _ = run_verify(verify_bin, c, f, r, "sample", seed=1)
            assert rc_sm == 0, "expected sample --seed 1 to miss unsampled expert"
            rc_fl, fl_rep, _ = run_verify(verify_bin, c, f, r, "full")
            assert rc_fl != 0 and fl_rep["failures"][0]["expert"] == unsampled_e
            assert fl_rep["failures"][0]["has_word_diff"] is True

        # Also test altered resident source payload (same header/size) on a resident matrix NOT sampled by seed=1
        sampled_res = {x.split(":")[1].split("[")[0] for x in s_rep["sampled_items"] if x.startswith("resident_mat:")}
        res_lines = (base_res / "res.manifest").read_text().splitlines()
        unsampled_res = next(
            ln.split() for ln in res_lines if ln.startswith("mat ") and ln.split()[1] not in sampled_res
        )
        ut_name, ut_shard, ut_off = unsampled_res[1], unsampled_res[2], int(unsampled_res[3])
        with tempfile.TemporaryDirectory(prefix="stbl-unsampled-res-") as td3:
            c, f, r = clone_tree(base_ckpt, base_f11, base_res, Path(td3))
            sh_p = c / ut_shard
            raw = bytearray(sh_p.read_bytes())
            raw[ut_off + 16] ^= 0xFF
            sh_p.write_bytes(raw)
            rc_sm, _, _ = run_verify(verify_bin, c, f, r, "sample", seed=1)
            assert rc_sm == 0, "expected sample --seed 1 to miss unsampled resident matrix"
            rc_fl, fl_rep, _ = run_verify(verify_bin, c, f, r, "full")
            assert rc_fl != 0 and fl_rep["failures"][0]["store"] == "resident"
            assert fl_rep["failures"][0]["tensor_name"] == ut_name
            assert fl_rep["failures"][0]["has_word_diff"] is True

        # 24) Symlinked f11.manifest and res.manifest pointing outside store dir
        def symlink_f11_manifest(c, f, r):
            outside = f.parent / "outside_f11.manifest"
            shutil.move(f / "f11.manifest", outside)
            os.symlink(outside, f / "f11.manifest")

        expect_fail(
            "symlink_f11_manifest",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            symlink_f11_manifest,
            expect_text="escapes",
        )

        def symlink_res_manifest(c, f, r):
            outside = r.parent / "outside_res.manifest"
            shutil.move(r / "res.manifest", outside)
            os.symlink(outside, r / "res.manifest")

        expect_fail(
            "symlink_res_manifest",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            symlink_res_manifest,
            expect_text="escapes",
        )

        # 25) Duplicate layer.file (layer 1 reusing L00.f11)
        expect_fail(
            "f11_dup_layer_file",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (f / "f11.manifest").write_text(
                replace_once((f / "f11.manifest").read_text(), " L01.f11 ", " L00.f11 ")
            ),
            expect_text="duplicate",
        )

        # 26) Internal symlink alias (L01.f11 -> L00.f11 inside store dir)
        def internal_layer_alias(c, f, r):
            (f / "L01.f11").unlink()
            os.symlink("L00.f11", f / "L01.f11")

        expect_fail(
            "f11_internal_layer_alias",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            internal_layer_alias,
            expect_text="same file",
        )

        # 27) model.safetensors.index.json with ../<shard> path (target copied to parent)
        def index_shard_traversal(c, f, r):
            shutil.copy2(c / fixture.SHARDS[0], c.parent / fixture.SHARDS[0])
            idx_p = c / "model.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            wm = idx_obj["weight_map"]
            for k, v in list(wm.items()):
                if v == fixture.SHARDS[0]:
                    wm[k] = f"../{fixture.SHARDS[0]}"
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")

        expect_fail(
            "index_shard_traversal",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            index_shard_traversal,
            expect_text="unsafe shard",
        )

        # 28) model.safetensors.index.json weight_map pointing to wrong shard or missing tensor
        def index_wrong_shard(c, f, r):
            idx_p = c / "model.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_obj["weight_map"]["model.language_model.layers.0.mlp.experts.gate_up_proj"] = fixture.SHARDS[1]
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")

        expect_fail(
            "index_wrong_shard",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            index_wrong_shard,
            expect_text="weight_map",
        )

        def index_extra_tensor(c, f, r):
            idx_p = c / "model.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_obj["weight_map"]["fake.nonexistent.weight"] = fixture.SHARDS[0]
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")

        expect_fail(
            "index_extra_tensor",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            index_extra_tensor,
            expect_text="weight_map",
        )

        # 29) Mixed SHA-256 evidence across f11 and f11res stores must report all_shards_sha256_verified=false
        snap29_src = root / "hf29_src"
        fixture.build_fixture(snap29_src, suite="small", seed_offset=35)
        snap29 = fixture.make_hf_snapshot(root / "hf29_hub", snap29_src)
        r29_1, r29_2 = fixture.run_converters(build_dir, snap29)
        assert r29_1.returncode == 0 and r29_2.returncode == 0
        f29 = Path(str(snap29) + ".f11")
        r29 = Path(str(snap29) + ".f11res")
        stripped_lines = []
        for ln in (f29 / "f11.manifest").read_text(encoding="utf-8").splitlines():
            w = ln.split()
            if w and w[0] == "shard" and len(w) == 5:
                stripped_lines.append(" ".join(w[:4]))
            else:
                stripped_lines.append(ln)
        (f29 / "f11.manifest").write_text("\n".join(stripped_lines) + "\n", encoding="utf-8")
        rc_mix, rep_mix, err_mix = run_verify(verify_bin, snap29, f29, r29, "metadata")
        assert rc_mix == 0 and rep_mix["passed"] is True, err_mix
        assert rep_mix["all_shards_sha256_verified"] is False
        assert all(s["evidence"] == "missing_manifest_sha256" for s in rep_mix["shard_identities"])

        # 30) Overlapping data_offsets between two tensors in shard 0
        def overlap_data_offsets(c, f, r):
            sh0_p = c / fixture.SHARDS[0]
            raw = sh0_p.read_bytes()
            hlen = struct.unpack_from("<Q", raw, 0)[0]
            hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
            hdr["model.language_model.layers.1.mlp.experts.gate_up_proj"]["data_offsets"] = hdr[
                "model.language_model.layers.0.mlp.experts.gate_up_proj"
            ]["data_offsets"]
            new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            new_hdr += b" " * ((-len(new_hdr)) % 8)
            sh0_p.write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + raw[8 + hlen :])

        expect_fail(
            "overlap_data_offsets",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            overlap_data_offsets,
            expect_text="data_offsets",
        )
        with tempfile.TemporaryDirectory(prefix="stbl-overlap-pf-") as td_ov:
            c_ov, _, _ = clone_tree(base_ckpt, base_f11, base_res, Path(td_ov))
            overlap_data_offsets(c_ov, Path(td_ov), Path(td_ov))
            r_ov_pf = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(c_ov),
                    "--no-f11",
                    "--no-f11res",
                    "--mode",
                    "preflight",
                    "--spec",
                    "registry",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_ov_pf.returncode == 2 and "data_offsets" in r_ov_pf.stderr

        # 31) Conflicting manifest_sha256 between f11.manifest and res.manifest
        def conflict_sha_across_stores(c, f, r):
            f_txt = "\n".join(
                f"{ln} {'a' * 64}" if ln.startswith("shard ") else ln
                for ln in (f / "f11.manifest").read_text(encoding="utf-8").splitlines()
            )
            r_txt = "\n".join(
                f"{ln} {'b' * 64}" if ln.startswith("shard ") else ln
                for ln in (r / "res.manifest").read_text(encoding="utf-8").splitlines()
            )
            (f / "f11.manifest").write_text(f_txt + "\n", encoding="utf-8")
            (r / "res.manifest").write_text(r_txt + "\n", encoding="utf-8")

        expect_fail(
            "conflict_sha_across_stores",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            conflict_sha_across_stores,
            expect_text="sha256",
        )

        # 32) Hard-linked L01.f11 -> L00.f11 inside store dir
        def hardlink_layer_alias(c, f, r):
            (f / "L01.f11").unlink()
            os.link(f / "L00.f11", f / "L01.f11")

        expect_fail(
            "hardlink_layer_alias",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            hardlink_layer_alias,
            expect_text="same file",
        )

        # 33) Oversized ix.esc in index.bin (50000 for 8192-word block)
        def oversized_esc(c, f, r):
            idx = bytearray((f / "index.bin").read_bytes())
            old_esc = struct.unpack_from("<I", idx, 8)[0]
            delta = 50000 - old_esc
            struct.pack_into("<I", idx, 8, 50000)
            for off in range(28, len(idx), 16):
                cur_first = struct.unpack_from("<I", idx, off)[0]
                struct.pack_into("<I", idx, off, cur_first + delta)
            (f / "index.bin").write_bytes(idx)
            exc = (f / "exc.bin").read_bytes()
            (f / "exc.bin").write_bytes(exc + b"\x00" * delta)
            out_lines = []
            for ln in (f / "f11.manifest").read_text(encoding="utf-8").splitlines():
                w = ln.split()
                if w and w[0] == "layer":
                    pos_i = 4 if w[1] == "0" else 3
                    w[pos_i] = str(int(w[pos_i]) + delta)
                    out_lines.append(" ".join(w))
                elif w and w[0] == "total":
                    w[3] = str(int(w[3]) + delta)
                    out_lines.append(" ".join(w))
                else:
                    out_lines.append(ln)
            (f / "f11.manifest").write_text("\n".join(out_lines) + "\n", encoding="utf-8")

        expect_fail(
            "oversized_esc",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            oversized_esc,
            expect_text="esc",
        )

        # 34) Non-canonical manifest header (leading zero in version)
        expect_fail(
            "noncanonical_res_header",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (r / "res.manifest").write_text(
                replace_once((r / "res.manifest").read_text(), "stbl-f11res 1", "stbl-f11res 01")
            ),
            expect_text="header",
        )

        # 35) Wrong architectures in config.json
        expect_fail(
            "wrong_architecture",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "metadata",
            lambda c, f, r: (c / "config.json").write_text(
                replace_once((c / "config.json").read_text(), "Qwen4MoeForConditionalGeneration", "OtherArchitecture")
            ),
            expect_text="architectures",
        )

        # The wrapped absolute offset is zero, inside the padded shard header.
        def offset_into_header(c, f, r):
            shard = c / fixture.SHARDS[1]
            raw = shard.read_bytes()
            old_start = 8 + struct.unpack_from("<Q", raw)[0]
            header = json.loads(raw[8:old_start])
            tensor = header["model.language_model.embed_tokens.weight"]
            lo, hi = tensor["data_offsets"]
            start = 4096
            wrapped = (1 << 64) - start
            tensor["data_offsets"] = [wrapped, wrapped + hi - lo]
            encoded = json.dumps(header).encode()
            assert len(encoded) <= start - 8 and hi - lo < start
            shard.write_bytes(struct.pack("<Q", start - 8) + encoded.ljust(start - 8) + raw[old_start:])

        expect_fail(
            "offset_into_header",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "preflight",
            offset_into_header,
            expect_text="inside the shard header",
        )

        def alias_resident(c, f, r, source):
            (r / "res.bin").unlink()
            os.link(c / fixture.SHARDS[0] if source else f / "L00.f11", r / "res.bin")

        for source in (True, False):
            expect_fail(
                f"resident_hardlink_{source}",
                verify_bin,
                base_ckpt,
                base_f11,
                base_res,
                "metadata",
                lambda c, f, r, source=source: alias_resident(c, f, r, source),
                expect_text="aliases",
            )

        def overflow_header(c, f, r):
            with (c / fixture.SHARDS[0]).open("r+b") as shard:
                shard.write(b"\xff" * 8)

        expect_fail(
            "overflow_header",
            verify_bin,
            base_ckpt,
            base_f11,
            base_res,
            "preflight",
            overflow_header,
            expect_text="header length overflows",
        )

    print("test_corruption: PASS (all 39 corruption scenarios passed)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--verify-bin", type=Path, default=None)
    args = ap.parse_args()
    verify_bin = args.verify_bin or (args.build_dir / "verify")
    test_corruption(args.build_dir, verify_bin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
