"""End-to-end store, layout, and verifier tests for synthetic Qwen4 F11 stores."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture


def independent_layout_audit(ckpt_dir: Path, f11_dir: Path, res_dir: Path, suite: str) -> dict[str, dict[str, int]]:
    """Check the layouts and count bytes from source headers and file sizes."""
    st_meta = fixture.parse_safetensors_headers(ckpt_dir)

    f11_lines = (f11_dir / "f11.manifest").read_text(encoding="utf-8").splitlines()
    assert f11_lines[0] == "stbl-f11 1", f11_lines[0]
    assert f11_lines[-1] == "end", f11_lines[-1]

    experts = 0
    expert_bytes = 0
    blocks = 0
    layers = []
    srcs = []
    for ln in f11_lines:
        w = ln.split()
        if not w:
            continue
        if w[0] == "experts":
            experts = int(w[1])
        elif w[0] == "expert_bytes":
            expert_bytes = int(w[1])
        elif w[0] == "blocks":
            blocks = int(w[1])
        elif w[0] == "layer":
            layers.append((int(w[1]), w[2], int(w[3]), int(w[4])))
        elif w[0] == "src":
            srcs.append((int(w[1]), int(w[2]), w[3], w[4], int(w[5]), int(w[6]), int(w[7]), int(w[8]), int(w[9])))

    if suite == "small":
        assert len(layers) == 3 and experts == 2 and blocks == 2
        assert len(layers) * experts == 6, "small fixture must yield 6 expert slots"
        assert (f11_dir / "index.bin").stat().st_size == 12 * 16, "small fixture must yield 12 index entries"
        assert layers[-1][1] == "L02.f11", f"expected MTP file L02.f11, got {layers[-1][1]}"
    else:
        assert len(layers) == 2 and experts == 2 and blocks == 2
        assert layers[-1][1] == "L01.f11", f"expected MTP file L01.f11, got {layers[-1][1]}"
        assert expert_bytes == 4374528, f"production expert slot mismatch: {expert_bytes}"

    # Verify global exception contiguity and projection order in index.bin.
    exc_size = (f11_dir / "exc.bin").stat().st_size
    idx_bytes = (f11_dir / "index.bin").read_bytes()
    assert len(idx_bytes) == len(layers) * experts * blocks * 16

    cursor = 0
    saw_zero_exc_nonzero_base = False
    for ordinal, (L, fn, ef, en) in enumerate(layers):
        assert ef == cursor, f"layer {L} esc_first {ef} != {cursor}"
        lf = f11_dir / fn
        assert lf.stat().st_size == experts * expert_bytes
        layer_srcs = [s for s in srcs if s[0] == L]
        assert len(layer_srcs) == blocks
        assert "gate_up_proj" in layer_srcs[0][2] and "down_proj" in layer_srcs[1][2]
        slot_pos = 0
        for s in layer_srcs:
            _, b, tname, sh, off, rows, k, at, pbytes = s
            assert at % 4096 == 0 and at == slot_pos
            assert pbytes == fixture.f11_expert_block_bytes(rows, k)
            st_sh, st_dt, st_shape, st_off, _ = st_meta[tname]
            assert st_sh == sh and st_dt == "BF16" and st_off == off
            assert st_shape == [experts, rows, k]
            slot_pos += pbytes
        assert slot_pos == expert_bytes

        for e in range(experts):
            for b in range(blocks):
                _crc_b, _crc_o, esc, first = struct.unpack_from(
                    "<IIII", idx_bytes, ((ordinal * experts + e) * blocks + b) * 16
                )
                assert first == cursor
                assert first + esc <= ef + en <= exc_size
                if esc == 0 and first > 0:
                    saw_zero_exc_nonzero_base = True
                cursor += esc
        assert cursor == ef + en
    assert cursor == exc_size
    if suite == "small":
        assert saw_zero_exc_nonzero_base, "expected zero-length nonzero-base exception window in small fixture"

    # Resident manifest & res.bin checks.
    res_lines = (res_dir / "res.manifest").read_text(encoding="utf-8").splitlines()
    assert res_lines[0] == "stbl-f11res 1", res_lines[0]
    assert res_lines[-1] == "end", res_lines[-1]
    res_bin_size = (res_dir / "res.bin").stat().st_size
    end_max = 0
    converted = skipped = inline = 0
    for ln in res_lines:
        w = ln.split()
        if w and w[0] == "mat":
            at, bsz = int(w[6]), int(w[7])
            assert at % 4096 == 0 and bsz % 4096 == 0
            end_max = max(end_max, at + bsz)
            converted += st_meta[w[1]][4]
            inline += int(w[8])
        elif w and w[0] == "skip":
            skipped += st_meta[w[1]][4]
    assert res_bin_size == end_max
    raw = sum(st_meta[s[2]][4] for s in srcs)
    layer_bytes = sum((f11_dir / fn).stat().st_size for _, fn, _, _ in layers)
    slots = len(layers) * experts
    if suite == "qwen-shapes":
        assert raw == slots * 6_291_456
    return {
        "expert": {
            "raw_bf16": raw,
            "raw_bf16_per_slot": raw // slots,
            "f11_per_slot": layer_bytes // slots,
            "layer_files": layer_bytes,
            "exc_bin": exc_size,
            "index_bin": len(idx_bytes),
            "binary_total": layer_bytes + exc_size + len(idx_bytes),
        },
        "resident": {
            "converted_bf16": converted,
            "res_bin": res_bin_size,
            "exceptions_in_res_bin": inline,
            "skipped_bf16": skipped,
        },
    }


def run_verify(
    verify_bin: Path, ckpt_dir: Path, f11_dir: Path, res_dir: Path, mode: str, seed: int = 1, *, uncached: bool = False
) -> tuple[int, dict[str, object], str]:
    r = subprocess.run(
        [
            str(verify_bin),
            "--ckpt",
            str(ckpt_dir),
            "--f11",
            str(f11_dir),
            "--f11res",
            str(res_dir),
            "--mode",
            mode,
            *(["--uncached"] if uncached else []),
            "--seed",
            str(seed),
            "--spec",
            "registry",
            "--json",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    data = json.loads(r.stdout) if r.stdout.strip() else {}
    return r.returncode, data, r.stderr


def check_no_cuda_or_metal_linkage(bins: list[Path]) -> None:
    for b in bins:
        command = ["ldd"] if sys.platform.startswith("linux") else ["otool", "-L"]
        r = subprocess.run([*command, str(b)], capture_output=True, text=True, check=True)
        # Only otool prefixes the dependency list with the binary's own path.
        libs = r.stdout if command == ["ldd"] else "\n".join(r.stdout.splitlines()[1:])
        assert "cuda" not in libs.lower() and "metal" not in libs.lower(), f"unexpected linkage in {b}:\n{r.stdout}"


def check_production_revision(verify_bin: Path, root: Path) -> None:
    # Reach the revision check with small shards and production config counts.
    # The error must precede any attempt to open the absent converted stores.
    ckpt = root / "revision"
    fixture.build_fixture(ckpt)
    config = ckpt / "config.json"
    data = json.loads(config.read_text())
    data["text_config"].update(num_hidden_layers=40, num_experts=256)
    config.write_text(json.dumps(data))
    snapshot = fixture.make_hf_snapshot(root / "revision-hub", ckpt)
    fixture.make_local_dir_metadata(ckpt)
    pin = fixture.load_qwen4_registry()["model"]["revision"]
    for source, actual, evidence in (
        (ckpt, "1" * 40, "shard_metadata"),
        (snapshot, snapshot.name, "snapshot_path"),
    ):
        for mode in ("preflight", "metadata"):
            result = subprocess.run(
                [verify_bin, "--ckpt", source, "--mode", mode, "--json", "-"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            report = json.loads(result.stdout)
            assert result.returncode == 2 and report["passed"] is False, result.stderr
            assert report["error_field"] == "source_revision", report
            assert report["expected_revision"] == pin
            assert report["source_revision"] == actual != pin
            assert report["source_revision_evidence"] == evidence


def test_suite(build_dir: Path, suite: str) -> None:
    verify_bin = build_dir / "verify"
    test_unit_bin = build_dir / "test_unit"
    check_no_cuda_or_metal_linkage([build_dir / "f12conv", build_dir / "f12resconv", verify_bin])

    with tempfile.TemporaryDirectory(prefix=f"stbl-store-{suite}-") as td:
        root = Path(td)
        ckpt = root / "ckpt"
        fixture.build_fixture(ckpt, suite=suite)
        src_hashes = fixture.hash_dir(ckpt)

        r1, r2 = fixture.run_converters(build_dir, ckpt)
        assert r1.returncode == 0, f"f12conv failed:\n{r1.stdout}\n{r1.stderr}"
        assert r2.returncode == 0, f"f12resconv failed:\n{r2.stdout}\n{r2.stderr}"
        assert fixture.hash_dir(ckpt) == src_hashes, "source checkpoint modified during conversion"

        f11_dir = Path(str(ckpt) + ".f11")
        res_dir = Path(str(ckpt) + ".f11res")
        sizes = independent_layout_audit(ckpt, f11_dir, res_dir, suite)

        # 1) Metadata mode on plain dir (must report missing SHA-256 evidence and 0 payload comparisons)
        rc, meta, stderr = run_verify(verify_bin, ckpt, f11_dir, res_dir, "metadata")
        assert rc == 0 and meta["passed"], f"metadata failed: {stderr}"
        assert meta["expert_blocks_compared"] == 0 and meta["resident_mats_compared"] == 0
        assert meta["store_bytes"] == sizes
        assert meta["all_shards_sha256_verified"] is False
        assert all(s["evidence"] == "missing_both_sha256" for s in meta["shard_identities"])

        if suite == "small":
            check_production_revision(verify_bin, root)
            pf = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(ckpt),
                    "--no-f11",
                    "--no-f11res",
                    "--mode",
                    "preflight",
                    "--spec",
                    "registry",
                    "--json",
                    "-",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert pf.returncode == 0, pf.stderr
            pf_data = json.loads(pf.stdout)
            assert pf_data["mode"] == "preflight" and pf_data["passed"] is True
            assert "store_bytes" not in pf_data and pf_data["expert_f11_bytes"] == sizes["expert"]["layer_files"]
            assert pf_data["expert_tensors"] == 6 and pf_data["resident_tensors"] == 9
            assert pf_data["out_of_scope_tensors"] == 2 and pf_data["all_shards_have_sha256"] is False

            selected = pf_data["selected_tensors"]
            assert len(selected) == len({t["name"] for t in selected}) == 15
            assert {t["group"] for t in selected} == {"main", "mtp", "resident"}
            headers = fixture.parse_safetensors_headers(ckpt)
            for t in selected:
                _, dtype, shape, _, size = headers[t["name"]]
                assert (t["dtype"], t["shape"], t["raw_bytes"]) == (dtype, shape, size)
            assert pf_data["source_revision_evidence"] == pf_data["source_revision"] == "unknown"

            # CLI & preflight spec enforcement checks
            for flag, absent in (("--no-f11", "expert"), ("--no-f11res", "resident")):
                single = subprocess.run(
                    [verify_bin, "--ckpt", ckpt, flag, "--spec", "registry", "--json", "-"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert json.loads(single.stdout)["store_bytes"] == {**sizes, absent: None}

            for mode in ("metadata", "sample", "full"):
                r_none = subprocess.run(
                    [str(verify_bin), "--ckpt", str(ckpt), "--no-f11", "--no-f11res", "--mode", mode],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert r_none.returncode == 2, f"expected exit 2 for --no-f11 --no-f11res in {mode}"

            for empty_args in (["--f11", "", "--no-f11res"], ["--no-f11", "--f11res", ""]):
                r_empty = subprocess.run(
                    [str(verify_bin), "--ckpt", str(ckpt), *empty_args, "--mode", "metadata"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert r_empty.returncode == 2, f"expected exit 2 for empty path args {empty_args}"

            for bad_seed in ("-1", "+1", "18446744073709551616", ""):
                r_seed = subprocess.run(
                    [
                        str(verify_bin),
                        "--ckpt",
                        str(ckpt),
                        "--f11",
                        str(f11_dir),
                        "--no-f11res",
                        "--mode",
                        "sample",
                        "--seed",
                        bad_seed,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert r_seed.returncode == 2, f"expected exit 2 for --seed {bad_seed!r}"

            pf_prod = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(ckpt),
                    "--no-f11",
                    "--no-f11res",
                    "--mode",
                    "preflight",
                    "--spec",
                    "production",
                    "--json",
                    "-",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert pf_prod.returncode == 2
            assert json.loads(pf_prod.stdout)["passed"] is False

            # Preflight must fail when a required fixed resident tensor is absent.
            ckpt_nofix = root / "ckpt_nofix"
            fixture.build_fixture(ckpt_nofix, suite="small")
            sh1 = ckpt_nofix / fixture.SHARDS[1]
            raw_sh1 = sh1.read_bytes()
            hlen1 = struct.unpack_from("<Q", raw_sh1, 0)[0]
            hdr1 = json.loads(raw_sh1[8 : 8 + hlen1].decode("utf-8"))
            fixed_key = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
            hdr1["other.out_of_scope.weight"] = hdr1.pop(fixed_key)
            new_hdr1 = json.dumps(hdr1, separators=(",", ":")).encode("utf-8")
            new_hdr1 += b" " * ((-len(new_hdr1)) % 8)
            sh1.write_bytes(struct.pack("<Q", len(new_hdr1)) + new_hdr1 + raw_sh1[8 + hlen1 :])
            idx_p = ckpt_nofix / "model.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_obj["weight_map"].pop(fixed_key)
            idx_obj["weight_map"]["other.out_of_scope.weight"] = fixture.SHARDS[1]
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")
            pf_nofix = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(ckpt_nofix),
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
            assert pf_nofix.returncode == 2, "preflight must fail when required fixed resident tensor is missing"

            # verify --mode full --spec production with --no-f11 must still enforce config vs production spec!
            r_prod_res = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(ckpt),
                    "--no-f11",
                    "--f11res",
                    str(res_dir),
                    "--mode",
                    "full",
                    "--spec",
                    "production",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_prod_res.returncode == 2, "production spec must reject small config even with --no-f11"

            # Trailing slash on --ckpt without explicit --f11/--f11res must resolve sibling stores cleanly.
            r_trail = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(ckpt) + "/",
                    "--mode",
                    "metadata",
                    "--spec",
                    "registry",
                    "--json",
                    "-",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_trail.returncode == 0 and json.loads(r_trail.stdout)["passed"] is True, r_trail.stderr

            # Makefile CKPT trailing slash normalization (dry-run only).
            r_mk = subprocess.run(
                [
                    "make",
                    "-n",
                    "-C",
                    str(Path(__file__).resolve().parents[4] / "stbl" / "metal" / "weights"),
                    "convert",
                    "CKPT=/tmp/sample_ckpt/////",
                    "TAG=fixture-pin",
                    "GROUP=3",
                    "THREADS=2",
                    "MIN_FREE_GB=0",
                    "VERIFY_MODE=full",
                    "SPEC=registry",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r_mk.returncode == 0, r_mk.stderr
            assert "--tag 'fixture-pin' --group '3' --threads '2'" in r_mk.stdout
            assert "--min-free-gb '0' --verify-mode 'full'" in r_mk.stdout
            assert "--out-f11 '/tmp/sample_ckpt.f11'" in r_mk.stdout
            assert "--out-f11res '/tmp/sample_ckpt.f11res'" in r_mk.stdout
        else:
            pf_prod_q = subprocess.run(
                [
                    str(verify_bin),
                    "--ckpt",
                    str(ckpt),
                    "--no-f11",
                    "--no-f11res",
                    "--mode",
                    "preflight",
                    "--spec",
                    "production",
                    "--json",
                    "-",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert pf_prod_q.returncode == 2
            assert json.loads(pf_prod_q.stdout)["passed"] is False

        # 2) Deterministic sample mode (run twice with seed=42, verify repeatability and coverage)
        rc1, s1, stderr1 = run_verify(verify_bin, ckpt, f11_dir, res_dir, "sample", seed=42)
        rc2, s2, _ = run_verify(verify_bin, ckpt, f11_dir, res_dir, "sample", seed=42)
        assert rc1 == 0 and s1["passed"], f"sample failed: {stderr1}"
        assert rc2 == 0 and s2["passed"]
        assert s1["store_bytes"] == s2["store_bytes"] == sizes
        assert 0 < s1["expert_packed_bytes_read"] < sizes["expert"]["layer_files"]
        assert s1["seed"] == 42 and s1["sampled_items"] == s2["sampled_items"]
        # Every expert layer and both resident layouts (K and W) must be covered.
        exp_items = [x for x in s1["sampled_items"] if x.startswith("expert:")]
        res_items = [x for x in s1["sampled_items"] if x.startswith("resident_mat:")]
        assert len(exp_items) == meta["total_expert_layers"] * 2
        assert any("[K]" in x for x in res_items) and any("[W]" in x for x in res_items)

        # 3) Full verification mode
        rc, full, stderr = run_verify(verify_bin, ckpt, f11_dir, res_dir, "full")
        assert rc == 0 and full["passed"], f"full failed: {stderr}"
        assert full["uncached_reads"] is False
        if suite == "small":
            for mode in ("metadata", "preflight"):
                rc, _, error = run_verify(verify_bin, ckpt, f11_dir, res_dir, mode, uncached=True)
                assert rc == 2 and "--uncached requires --mode" in error, error
            for mode in ("full", "sample"):
                rc, uncached, error = run_verify(verify_bin, ckpt, f11_dir, res_dir, mode, uncached=True)
                if sys.platform != "darwin":
                    assert rc == 2 and "--uncached requires macOS" in error, error
                    continue
                assert rc == 0 and uncached["passed"] and uncached["uncached_reads"], error
                rc, baseline, error = run_verify(verify_bin, ckpt, f11_dir, res_dir, mode)
                assert rc == 0 and not baseline["uncached_reads"], error
                for key in ("store_bytes", "expert_blocks_compared", "resident_mats_compared", "sampled_items",
                            "expert_raw_bytes_compared", "resident_raw_bytes_compared"):
                    assert uncached[key] == baseline[key], key
        assert full["store_bytes"] == sizes
        assert full["expert_packed_bytes_read"] == sizes["expert"]["layer_files"]
        assert full["expert_exc_bytes_read"] == sizes["expert"]["exc_bin"]
        assert full["expert_raw_bytes_compared"] == sizes["expert"]["raw_bf16"]
        assert full["resident_packed_bytes_read"] == sizes["resident"]["res_bin"]
        assert full["resident_raw_bytes_compared"] == sizes["resident"]["converted_bf16"]
        assert full["expert_blocks_compared"] == full["total_expert_blocks"]
        assert full["resident_mats_compared"] == full["total_resident_mats"]
        assert full["resident_skips_verified"] == 0
        assert len(full["failures"]) == 0
        assert len(full["out_of_scope_tensors"]) >= 1

        assert full["peak_rss_bytes"] > 0 and full["elapsed_seconds"] >= 0
        assert full["converter_revision"]
        groups = full["expert_blocks_by_group"]
        layouts = full["resident_matrices_by_layout"]
        assert set(groups) == {"main", "mtp"}
        assert sum(t["count"] for t in groups.values()) == full["total_expert_blocks"]
        assert sum(t["count"] for t in layouts.values()) == full["total_resident_mats"]
        assert sum(t["raw_bytes"] for t in groups.values()) == full["expert_raw_bytes_compared"]
        assert sum(t["exception_count"] for t in groups.values()) == (f11_dir / "exc.bin").stat().st_size
        for t in [*groups.values(), *layouts.values()]:
            assert abs(t["exception_rate"] - 2 * t["exception_count"] / t["raw_bytes"]) < 1e-10

        # 4) C++ access pattern test (sequential, reversed, repeated, out-of-order)
        if test_unit_bin.exists():
            ar = subprocess.run(
                [
                    str(test_unit_bin),
                    "--exercise-access",
                    "--ckpt",
                    str(ckpt),
                    "--f11",
                    str(f11_dir),
                    "--f11res",
                    str(res_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
            assert ar.returncode == 0, f"exercise-access failed:\n{ar.stdout}\n{ar.stderr}"

        # 5) Small suite extras: HF snapshot SHA-256 verification + valid --skip-shape path
        if suite == "small":
            snap = fixture.make_hf_snapshot(root / "hf_hub", ckpt)
            sr1, sr2 = fixture.run_converters(build_dir, snap)
            assert sr1.returncode == 0 and sr2.returncode == 0
            rc_hf, meta_hf, err_hf = run_verify(
                verify_bin, snap, Path(str(snap) + ".f11"), Path(str(snap) + ".f11res"), "metadata"
            )
            assert rc_hf == 0 and meta_hf["passed"], err_hf
            assert meta_hf["all_shards_sha256_verified"] is True
            assert meta_hf["source_revision"] == snap.name
            assert meta_hf["source_revision_evidence"] == "snapshot_path"
            assert all(s["evidence"] == "verified_sha256" for s in meta_hf["shard_identities"])

            # Valid --skip-shape path (skip 8x32)
            skip_res = root / "skip_res"
            _, rr = fixture.run_converters(
                build_dir, ckpt, f11res_out=skip_res, extra_res_args=["--skip-shape", "8x32"]
            )
            assert rr.returncode == 0, rr.stdout + rr.stderr
            rc_sk, full_sk, err_sk = run_verify(verify_bin, ckpt, f11_dir, skip_res, "full")
            assert rc_sk == 0 and full_sk["passed"], err_sk
            assert full_sk["store_bytes"] == independent_layout_audit(ckpt, f11_dir, skip_res, suite)
            assert full_sk["store_bytes"]["resident"]["skipped_bf16"] == 8 * 32 * 2
            assert full_sk["resident_raw_bytes_compared"] == sizes["resident"]["converted_bf16"] - 8 * 32 * 2
            assert full_sk["total_resident_skips"] == 1
            assert full_sk["resident_matrices_by_layout"]["BF16"]["exception_rate"] is None
            assert full_sk["resident_skips_verified"] == 1
            assert full_sk["resident_mats_compared"] == full["total_resident_mats"] - 1

        assert fixture.hash_dir(ckpt) == src_hashes, "source checkpoint modified during verification"

    print(f"test_store [{suite}]: PASS")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--suite", choices=("small", "qwen-shapes"), default="small")
    args = ap.parse_args()
    test_suite(args.build_dir, args.suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
