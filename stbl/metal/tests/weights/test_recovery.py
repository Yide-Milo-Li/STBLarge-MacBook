"""Recovery, restart equivalence, lock/space refusal, and change-detection tests."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture

REPO_ROOT = Path(__file__).resolve().parents[4]
CONVERT_PY = REPO_ROOT / "stbl" / "metal" / "weights" / "convert.py"


def dir_bytes(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


def verify_store(
    verify_bin: Path,
    ckpt: Path,
    *,
    f11_dir: Path | None = None,
    res_dir: Path | None = None,
    mode: str = "full",
) -> subprocess.CompletedProcess:
    cmd = [str(verify_bin), "--ckpt", str(ckpt), "--mode", mode, "--spec", "registry"]
    if f11_dir is not None:
        cmd.extend(["--f11", str(f11_dir)])
    else:
        cmd.append("--no-f11")
    if res_dir is not None:
        cmd.extend(["--f11res", str(res_dir)])
    else:
        cmd.append("--no-f11res")
    return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)


def run_f12conv(
    build_dir: Path,
    ckpt: Path,
    out_dir: Path,
    *,
    threads: int = 1,
    group: int = 1,
    min_free_gb: float = 0.0,
    tag: str = "rec-tag",
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    reg = fixture.load_qwen4_registry()
    env = os.environ.copy()
    for k in ("F12CONV_STOP_AFTER", "F12CONV_STOP_MID", "CONV_STOP_FINAL"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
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
            *reg["expert_patterns"],
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def run_f12resconv(
    build_dir: Path,
    ckpt: Path,
    out_dir: Path,
    *,
    min_free_gb: float = 0.0,
    tag: str = "rec-tag",
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    reg = fixture.load_qwen4_registry()
    env = os.environ.copy()
    for k in ("F12RESCONV_STOP_MID", "CONV_STOP_FINAL"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
            str(build_dir / "f12resconv"),
            "--format",
            "f11",
            "--min-free-gb",
            str(min_free_gb),
            "--model-type",
            "qwen4_moe",
            "--tag",
            tag,
            str(ckpt),
            str(out_dir),
            *reg["resident_patterns"],
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_wrapper_guards(build_dir: Path, root: Path, ckpt: Path, base_f11: Path) -> None:
    out = root / "guard.f11"
    meta = out / ".stbl_run_meta.json"
    cmd = [
        sys.executable,
        str(CONVERT_PY),
        "--build-dir",
        str(build_dir),
        "--ckpt",
        str(ckpt),
        "--spec",
        "registry",
        "--threads",
        "1",
        "--group",
        "1",
        "--min-free-gb",
        "0",
        "--tag",
        "rec-tag",
        "--out-f11",
        str(out),
        "--skip-f11res",
    ]

    def refused(code, *options):
        result = subprocess.run([*cmd, *options], check=False, capture_output=True, text=True, timeout=30)
        assert result.returncode == code and "Traceback" not in result.stderr, result
        return result

    for tag in ("", "bad tag", "bad\x01tag"):
        refused(2, "--tag", tag)
    for reserve in ("nan", "inf", "-1"):
        refused(2, "--min-free-gb", reserve)
    bad = root / "bad_header"
    shutil.copytree(ckpt, bad)
    with (bad / fixture.SHARDS[0]).open("r+b") as file:
        file.write((1 << 62).to_bytes(8, "little"))
    refused(2, "--ckpt", str(bad))
    assert not out.exists()

    out.mkdir()
    progress = out / "progress.tsv"
    for line in (
        "garbage\n",
        "layer 00 L00.f11 0 1 1\n",
        "layer 0 L00.f11 0 1 01\n",
        "layer 0 L00.f11 0 1 " + "0" * 520 + "1\n",
        "layer 0 L00.f11 0 4294967295 1\nlayer 1 L01.f11 4294967295 1 2\n",
    ):
        progress.write_text(line)
        refused(5)
        assert dir_bytes(out) == {"progress.tsv": line.encode()}
    progress.unlink()
    meta.write_bytes(b"\xff\xfe\xfd")
    refused(5)
    assert meta.read_bytes() == b"\xff\xfe\xfd"
    meta.unlink()
    os.link(ckpt / fixture.SHARDS[0], out / "exc.bin.part")
    refused(5)
    (out / "exc.bin.part").unlink()

    shutil.copytree(base_f11, out, dirs_exist_ok=True)
    layer = out / "L00.f11"
    data = layer.read_bytes()
    layer.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    out.chmod(0o555)
    try:
        result = refused(1, "--verify-mode", "full")
        if os.geteuid() != 0:
            assert "cannot record failed verification" in result.stderr and not meta.exists()
    finally:
        out.chmod(0o755)


def test_resident_policy(build_dir: Path, root: Path, src: Path) -> None:
    ckpt = root / "mixed"
    shutil.copytree(src, ckpt)
    shard = ckpt / fixture.SHARDS[0]
    raw = shard.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    header["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]["dtype"] = "F16"
    # Exercise both fixed and layer-dependent patterns with non-F11 BF16 shapes.
    header["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"]["shape"] = [2, 2048]
    header["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"]["shape"] = [2, 384]
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    shard.write_bytes(len(encoded).to_bytes(8, "little") + encoded + raw[start:])
    cmd = [
        sys.executable,
        str(CONVERT_PY),
        "--build-dir",
        str(build_dir),
        "--ckpt",
        str(ckpt),
        "--spec",
        "registry",
        "--threads",
        "1",
        "--group",
        "1",
        "--min-free-gb",
        "0",
    ]
    expert = root / "mixed.f11"
    for opts in ([], ["--not-bf16", "pass"], ["--skip-shape", "2x384", "--skip-shape", "2x2048"]):
        result = subprocess.run([*cmd, *opts], check=False, capture_output=True, text=True, timeout=30)
        assert result.returncode == 2 and not expert.exists(), result
    cmd.extend(["--not-bf16", "pass", "--skip-shape", "2x384", "--skip-shape", "2x2048"])
    stopped = subprocess.run(
        cmd, check=False, env={**os.environ, "F12CONV_STOP_AFTER": "1"}, capture_output=True, timeout=30
    )
    assert stopped.returncode == 6, stopped
    binding = json.loads((expert / ".stbl_run_meta.json").read_text())
    assert binding["not_bf16"] == "stop" and binding["skip_shapes"] == []
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and result.stderr.count("preflight: model_type=") == 1, result
    assert "resident_skips=2/2" in result.stderr and "verify [full]: passed=true" in result.stderr


def test_recovery(build_dir: Path) -> None:
    verify_bin = build_dir / "verify"

    with tempfile.TemporaryDirectory(prefix="stbl-recovery-") as td:
        root = Path(td)
        ckpt = root / "ckpt"
        fixture.build_fixture(ckpt, suite="small")
        src_hashes = fixture.hash_dir(ckpt)

        # Baseline uninterrupted outputs.
        base_f11 = root / "base.f11"
        base_res = root / "base.f11res"
        r1 = run_f12conv(build_dir, ckpt, base_f11)
        r2 = run_f12resconv(build_dir, ckpt, base_res)
        assert r1.returncode == 0 and r2.returncode == 0
        want_f11 = dir_bytes(base_f11)
        want_res = dir_bytes(base_res)

        test_wrapper_guards(build_dir, root, ckpt, base_f11)
        test_resident_policy(build_dir, root, ckpt)

        # 1) Thread-count determinism (--threads 1 vs --threads 4).
        t4_f11 = root / "t4.f11"
        rt4 = run_f12conv(build_dir, ckpt, t4_f11, threads=4)
        assert rt4.returncode == 0
        assert dir_bytes(t4_f11) == want_f11, "thread count altered f12conv bytes"

        # 2) F12CONV_STOP_AFTER=1 -> exit 6, incomplete refused, completed L00 preserved, byte-identical resume.
        s_after = root / "stop_after.f11"
        ra = run_f12conv(build_dir, ckpt, s_after, env_extra={"F12CONV_STOP_AFTER": "1"})
        assert ra.returncode == 6, f"expected exit 6, got {ra.returncode}"
        assert verify_store(verify_bin, ckpt, f11_dir=s_after, mode="metadata").returncode != 0
        st_before = (s_after / "L00.f11").stat()
        time.sleep(0.02)
        ra_res = run_f12conv(build_dir, ckpt, s_after)
        assert ra_res.returncode == 0, ra_res.stdout + ra_res.stderr
        st_after = (s_after / "L00.f11").stat()
        assert st_before.st_ino == st_after.st_ino and st_before.st_mtime_ns == st_after.st_mtime_ns, (
            "completed L00.f11 was rewritten instead of preserved"
        )
        assert dir_bytes(s_after) == want_f11, "resumed f11 bytes differ from baseline"
        assert verify_store(verify_bin, ckpt, f11_dir=s_after, mode="full").returncode == 0

        # 3) F12CONV_STOP_MID=1..5 and CONV_STOP_FINAL=1 -> exit 7 each, incomplete refused, byte-identical resume.
        for mid in ("1", "2", "3", "4", "5"):
            out = root / f"stop_mid_{mid}.f11"
            rm = run_f12conv(build_dir, ckpt, out, env_extra={"F12CONV_STOP_MID": mid})
            assert rm.returncode == 7, f"STOP_MID={mid}: expected exit 7, got {rm.returncode}: {rm.stdout}{rm.stderr}"
            assert verify_store(verify_bin, ckpt, f11_dir=out, mode="metadata").returncode != 0
            rr = run_f12conv(build_dir, ckpt, out)
            assert rr.returncode == 0, f"resume after STOP_MID={mid} failed: {rr.stdout}{rr.stderr}"
            assert dir_bytes(out) == want_f11, f"STOP_MID={mid} resume bytes differ"
            assert verify_store(verify_bin, ckpt, f11_dir=out, mode="full").returncode == 0

        out_fin = root / "stop_final.f11"
        rf = run_f12conv(build_dir, ckpt, out_fin, env_extra={"CONV_STOP_FINAL": "1"})
        assert rf.returncode == 7
        assert verify_store(verify_bin, ckpt, f11_dir=out_fin, mode="metadata").returncode != 0
        assert run_f12conv(build_dir, ckpt, out_fin).returncode == 0
        assert dir_bytes(out_fin) == want_f11
        assert verify_store(verify_bin, ckpt, f11_dir=out_fin, mode="full").returncode == 0

        # 4) F12RESCONV_STOP_MID=1 and 2 + CONV_STOP_FINAL=1, with 0xA5 stale-data injection before sparse rewrite.
        for mid, target_name in (("1", "res.bin.part"), ("2", "res.bin")):
            out = root / f"res_mid_{mid}.f11res"
            rm = run_f12resconv(build_dir, ckpt, out, env_extra={"F12RESCONV_STOP_MID": mid})
            assert rm.returncode == 7, f"RES STOP_MID={mid}: expected exit 7, got {rm.returncode}"
            assert verify_store(verify_bin, ckpt, res_dir=out, mode="metadata").returncode != 0
            # Overwrite with non-zero garbage (same or larger size) to verify sparse rewrite leaves no stale bytes.
            stale = out / target_name
            stale_len = max(stale.stat().st_size, len(want_res["res.bin"]))
            stale.write_bytes(b"\xa5" * stale_len)
            rr = run_f12resconv(build_dir, ckpt, out)
            assert rr.returncode == 0, rr.stdout + rr.stderr
            assert dir_bytes(out) == want_res, f"RES STOP_MID={mid} stale bytes survived sparse rewrite"
            assert verify_store(verify_bin, ckpt, res_dir=out, mode="full").returncode == 0

        res_fin = root / "res_final.f11res"
        assert run_f12resconv(build_dir, ckpt, res_fin, env_extra={"CONV_STOP_FINAL": "1"}).returncode == 7
        assert verify_store(verify_bin, ckpt, res_dir=res_fin, mode="metadata").returncode != 0
        assert run_f12resconv(build_dir, ckpt, res_fin).returncode == 0
        assert dir_bytes(res_fin) == want_res

        # 5) Deterministic refusal of unsupported states:
        # 5a) Invalid progress.tsv
        bad_prog = root / "bad_prog.f11"
        assert run_f12conv(build_dir, ckpt, bad_prog, env_extra={"F12CONV_STOP_AFTER": "1"}).returncode == 6
        (bad_prog / "progress.tsv").write_text("layer 99 L99.f11 0 1 1\n", encoding="utf-8")
        assert run_f12conv(build_dir, ckpt, bad_prog).returncode == 5

        # 5b) Truncated committed L00.f11 -> exit 5
        trunc_l00 = root / "trunc_l00.f11"
        assert run_f12conv(build_dir, ckpt, trunc_l00, env_extra={"F12CONV_STOP_AFTER": "1"}).returncode == 6
        l00_p = trunc_l00 / "L00.f11"
        os.truncate(l00_p, l00_p.stat().st_size - 16)
        assert run_f12conv(build_dir, ckpt, trunc_l00).returncode == 5

        # 5c) Truncated exc.bin.part -> exit 5
        trunc_exc = root / "trunc_exc.f11"
        assert run_f12conv(build_dir, ckpt, trunc_exc, env_extra={"F12CONV_STOP_AFTER": "1"}).returncode == 6
        exc_p = trunc_exc / "exc.bin.part"
        if exc_p.stat().st_size > 0:
            os.truncate(exc_p, exc_p.stat().st_size - 1)
            assert run_f12conv(build_dir, ckpt, trunc_exc).returncode == 5

        # 5d) Part files without progress.tsv -> exit 5
        no_prog = root / "no_prog.f11"
        assert run_f12conv(build_dir, ckpt, no_prog, env_extra={"F12CONV_STOP_AFTER": "1"}).returncode == 6
        (no_prog / "progress.tsv").unlink()
        assert run_f12conv(build_dir, ckpt, no_prog).returncode == 5

        # 5e) Conflicting flock on OUT directory -> exit 8 for both converters
        lock_f11 = root / "lock_f11"
        lock_res = root / "lock_res"
        lock_f11.mkdir()
        lock_res.mkdir()
        dfd1 = os.open(lock_f11, os.O_RDONLY)
        dfd2 = os.open(lock_res, os.O_RDONLY)
        try:
            fcntl.flock(dfd1, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(dfd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert run_f12conv(build_dir, ckpt, lock_f11).returncode == 8
            assert run_f12resconv(build_dir, ckpt, lock_res).returncode == 8
        finally:
            os.close(dfd1)
            os.close(dfd2)

        # 5f) Impossible min-free-gb reserve -> exit 3 for both converters
        space_f11 = root / "space_f11"
        space_res = root / "space_res"
        assert run_f12conv(build_dir, ckpt, space_f11, min_free_gb=999999999.0).returncode == 3
        assert run_f12resconv(build_dir, ckpt, space_res, min_free_gb=999999999.0).returncode == 3

        assert fixture.hash_dir(ckpt) == src_hashes, "original checkpoint modified during recovery tests"

        # 6) Input binding & change detection between interruption and restart via convert.py
        # 6a) HF snapshot blob change between interruption and restart -> refused BEFORE resume
        snap_src = root / "snap_src"
        fixture.build_fixture(snap_src, suite="small", seed_offset=10)
        snap = fixture.make_hf_snapshot(root / "hf_hub", snap_src)
        hf_f11 = root / "hf.f11"
        env_stop = os.environ.copy()
        env_stop["F12CONV_STOP_AFTER"] = "1"
        r_int = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(snap),
                "--out-f11",
                str(hf_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "bind-tag",
            ],
            check=False,
            env=env_stop,
            capture_output=True,
            text=True,
        )
        assert r_int.returncode == 6
        assert (hf_f11 / ".stbl_run_meta.json").is_file()

        # Option change (--tag) refused before resume
        r_tag = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(snap),
                "--out-f11",
                str(hf_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "other-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_tag.returncode != 0 and "tag changed" in r_tag.stderr

        # Swap HF blob for shard 2 (same size and header, new payload & sha256) -> refused before resume
        alt_src = root / "alt_src"
        fixture.build_fixture(alt_src, suite="small", seed_offset=99)
        alt_shard = alt_src / fixture.SHARDS[1]
        alt_sha = fixture.sha256_file(alt_shard)
        shutil.copy2(alt_shard, root / "hf_hub" / "blobs" / alt_sha)
        (snap / fixture.SHARDS[1]).unlink()
        os.symlink(os.path.join("..", "..", "blobs", alt_sha), snap / fixture.SHARDS[1])

        r_blob = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(snap),
                "--out-f11",
                str(hf_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "bind-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_blob.returncode != 0 and "content_sha256 changed" in r_blob.stderr

        # 6b) Plain directory (uncertain identity): mutate layer 0 bytes in shard 0 in-place
        # preserving shard size and header, then resume -> post-resume full check MUST catch it!
        plain_ckpt = root / "plain_mut"
        fixture.build_fixture(plain_ckpt, suite="small", seed_offset=20)
        plain_f11 = root / "plain_mut.f11"
        r_p1 = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(plain_ckpt),
                "--out-f11",
                str(plain_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "bind-tag",
            ],
            check=False,
            env=env_stop,
            capture_output=True,
            text=True,
        )
        assert r_p1.returncode == 6
        # Flip 2 bytes in L0 gate_up_proj payload (well after header)
        sh0 = plain_ckpt / fixture.SHARDS[0]
        with open(sh0, "r+b") as f:
            hlen = int.from_bytes(f.read(8), "little")
            f.seek(8 + hlen + 64)
            orig = f.read(2)
            f.seek(8 + hlen + 64)
            f.write(bytes([orig[0] ^ 0xFF, orig[1] ^ 0xFF]))
        r_p2 = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(plain_ckpt),
                "--out-f11",
                str(plain_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "bind-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_p2.returncode != 0, "resumed plain dir with mutated L0 shard bytes must fail verification"

        # 6c) Uninterrupted convert.py produces exact same directory contents (no leftover .stbl_run_meta.json),
        # and an already-done store is still validated even if writer returns 0 immediately.
        clean_ckpt = root / "clean_ckpt"
        fixture.build_fixture(clean_ckpt, suite="small")
        clean_f11 = root / "clean.f11"
        clean_res = root / "clean.f11res"
        rc_clean = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(clean_ckpt),
                "--out-f11",
                str(clean_f11),
                "--out-f11res",
                str(clean_res),
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "rec-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert rc_clean.returncode == 0, rc_clean.stdout + rc_clean.stderr
        assert dir_bytes(clean_f11) == want_f11 and dir_bytes(clean_res) == want_res

        # Corrupt L00.f11 after manifest exists -> convert.py still catches it on rerun!
        with open(clean_f11 / "L00.f11", "r+b") as f:
            b0 = f.read(1)
            f.seek(0)
            f.write(bytes([b0[0] ^ 0xFF]))
        rc_recheck = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(clean_ckpt),
                "--out-f11",
                str(clean_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "rec-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert rc_recheck.returncode != 0, "convert.py failed to catch corrupted existing store"

        # Find which expert in layer 0 is NOT sampled by seed=1, plus expert_bytes.
        r_samp = subprocess.run(
            [
                str(verify_bin),
                "--ckpt",
                str(ckpt),
                "--f11",
                str(base_f11),
                "--no-f11res",
                "--mode",
                "sample",
                "--seed",
                "1",
                "--spec",
                "registry",
                "--json",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        samp_rep = json.loads(r_samp.stdout)
        sampled_l0 = [x for x in samp_rep["sampled_items"] if x.startswith("expert:main/0/")]
        sampled_e = int(sampled_l0[0].split("/e")[1].split("/")[0])
        unsampled_e = 1 - sampled_e
        expert_bytes = next(
            int(ln.split()[1])
            for ln in (base_f11 / "f11.manifest").read_text(encoding="utf-8").splitlines()
            if ln.startswith("expert_bytes ")
        )

        # 6d) Post-resume failed full verification MUST stay in full mode on retry (not downgrade to sample).
        snap_d_src = root / "snap_d_src"
        fixture.build_fixture(snap_d_src, suite="small", seed_offset=40)
        snap_d = fixture.make_hf_snapshot(root / "hf_hub_d", snap_d_src)
        snap_d_f11 = root / "snap_d.f11"
        r_d1 = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(snap_d),
                "--out-f11",
                str(snap_d_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "bind-tag",
            ],
            check=False,
            env=env_stop,
            capture_output=True,
            text=True,
        )
        assert r_d1.returncode == 6
        with open(snap_d_f11 / "L00.f11", "r+b") as f:
            f.seek(unsampled_e * expert_bytes)
            orig_b = f.read(1)
            f.seek(unsampled_e * expert_bytes)
            f.write(bytes([orig_b[0] ^ 0xFF]))

        resume_d_cmd = [
            sys.executable,
            str(CONVERT_PY),
            "--build-dir",
            str(build_dir),
            "--ckpt",
            str(snap_d),
            "--out-f11",
            str(snap_d_f11),
            "--skip-f11res",
            "--spec",
            "registry",
            "--threads",
            "1",
            "--group",
            "1",
            "--min-free-gb",
            "0",
            "--tag",
            "bind-tag",
        ]
        r_d2 = subprocess.run(resume_d_cmd, check=False, capture_output=True, text=True)
        assert r_d2.returncode != 0, "resumed run should fail full verification on corrupted unsampled L00"
        assert (snap_d_f11 / "f11.manifest").is_file()
        assert (snap_d_f11 / ".stbl_run_meta.json").is_file()

        # Verify sample mode with seed=1 actually misses this unsampled expert byte.
        r_d_sample = subprocess.run(
            [
                str(verify_bin),
                "--ckpt",
                str(snap_d),
                "--f11",
                str(snap_d_f11),
                "--no-f11res",
                "--mode",
                "sample",
                "--seed",
                "1",
                "--spec",
                "registry",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_d_sample.returncode == 0, "expected sample --seed 1 to miss unsampled expert"

        # Retry exact same convert.py call -> MUST still force full verification and fail!
        r_d3 = subprocess.run(resume_d_cmd, check=False, capture_output=True, text=True)
        assert r_d3.returncode != 0, "retry after failed post-resume full check downgraded to sample!"
        assert (snap_d_f11 / ".stbl_run_meta.json").is_file()

        # 6e) Manifest missing SHA-256 with .metadata present on checkpoint MUST force full verification.
        ckpt_e = root / "ckpt_e"
        fixture.build_fixture(ckpt_e, suite="small", seed_offset=50)
        f11_e = root / "ckpt_e.f11"
        assert run_f12conv(build_dir, ckpt_e, f11_e, tag="rec-tag").returncode == 0
        fixture.make_local_dir_metadata(ckpt_e, stale=False)
        with open(f11_e / "L00.f11", "r+b") as f:
            f.seek(unsampled_e * expert_bytes)
            orig_b = f.read(1)
            f.seek(unsampled_e * expert_bytes)
            f.write(bytes([orig_b[0] ^ 0xFF]))
        r_e = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(ckpt_e),
                "--out-f11",
                str(f11_e),
                "--skip-f11res",
                "--spec",
                "registry",
                "--verify-mode",
                "auto",
                "--min-free-gb",
                "0",
                "--tag",
                "rec-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_e.returncode != 0, "existing manifest without SHA-256 downgraded to sample despite .metadata"

        # 6f) Re-running convert.py on an already-done resident store with changed options -> exit 2.
        for bad_args, label in (
            (["--tag", "other-tag"], "tag"),
            (["--tag", "rec-tag", "--skip-shape", "8x32"], "skip_shapes"),
            (["--tag", "rec-tag", "--not-bf16", "pass"], "not-bf16"),
        ):
            r_opt = subprocess.run(
                [
                    sys.executable,
                    str(CONVERT_PY),
                    "--build-dir",
                    str(build_dir),
                    "--ckpt",
                    str(clean_ckpt),
                    "--skip-f11",
                    "--out-f11res",
                    str(clean_res),
                    "--spec",
                    "registry",
                    "--min-free-gb",
                    "0",
                    *bad_args,
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            assert r_opt.returncode == 2, f"expected exit 2 for changed {label}, got {r_opt.returncode}: {r_opt.stderr}"

        # 6g) Pre-launch symlink refusal in convert.py (live target, dangling target, symlink out_dir).
        sym_live_dir = root / "sym_live.f11res"
        sym_live_dir.mkdir()
        sentinel = root / "sentinel.txt"
        sentinel.write_bytes(b"SENTINEL_UNTOUCHED")
        os.symlink(sentinel, sym_live_dir / "res.bin.part")
        r_sym_live = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(clean_ckpt),
                "--skip-f11",
                "--out-f11res",
                str(sym_live_dir),
                "--spec",
                "registry",
                "--min-free-gb",
                "0",
                "--tag",
                "rec-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_sym_live.returncode == 5, f"expected exit 5 for symlinked res.bin.part, got {r_sym_live.returncode}"
        assert sentinel.read_bytes() == b"SENTINEL_UNTOUCHED"

        sym_dang_dir = root / "sym_dangling.f11res"
        sym_dang_dir.mkdir()
        nonexistent_target = root / "never_created.bin"
        os.symlink(nonexistent_target, sym_dang_dir / "res.bin.part")
        r_sym_dang = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(clean_ckpt),
                "--skip-f11",
                "--out-f11res",
                str(sym_dang_dir),
                "--spec",
                "registry",
                "--min-free-gb",
                "0",
                "--tag",
                "rec-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_sym_dang.returncode == 5
        assert not nonexistent_target.exists()

        real_out_target = root / "real_target_dir"
        real_out_target.mkdir()
        sym_out_dir = root / "sym_out.f11res"
        os.symlink(real_out_target, sym_out_dir)
        r_sym_out = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(clean_ckpt),
                "--skip-f11",
                "--out-f11res",
                str(sym_out_dir),
                "--spec",
                "registry",
                "--min-free-gb",
                "0",
                "--tag",
                "rec-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_sym_out.returncode == 5
        assert list(real_out_target.iterdir()) == []

        # 6h) Strict progress.tsv validation in convert.py.
        prog_ckpt = root / "prog_ckpt"
        fixture.build_fixture(prog_ckpt, suite="small", seed_offset=60)
        prog_f11 = root / "prog.f11"
        r_pg0 = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(prog_ckpt),
                "--out-f11",
                str(prog_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "prog-tag",
            ],
            check=False,
            env=env_stop,
            capture_output=True,
            text=True,
        )
        assert r_pg0.returncode == 6
        orig_prog = (prog_f11 / "progress.tsv").read_text(encoding="utf-8")

        prog_cmd = [
            sys.executable,
            str(CONVERT_PY),
            "--build-dir",
            str(build_dir),
            "--ckpt",
            str(prog_ckpt),
            "--out-f11",
            str(prog_f11),
            "--skip-f11res",
            "--spec",
            "registry",
            "--threads",
            "1",
            "--group",
            "1",
            "--min-free-gb",
            "0",
            "--tag",
            "prog-tag",
        ]
        for bad_prog_text in ("garbage\n", "layer 0 L99.f11 0 1 1\n"):
            (prog_f11 / "progress.tsv").write_text(bad_prog_text, encoding="utf-8")
            r_bad_pg = subprocess.run(prog_cmd, check=False, capture_output=True, text=True)
            assert r_bad_pg.returncode == 5, (
                f"expected exit 5 for bad progress line {bad_prog_text!r}, got {r_bad_pg.returncode}"
            )

        # Valid truncated tail without newline must resume cleanly and pass full verify.
        (prog_f11 / "progress.tsv").write_text(orig_prog + "layer 1 L01", encoding="utf-8")
        r_good_pg = subprocess.run(prog_cmd, check=False, capture_output=True, text=True)
        assert r_good_pg.returncode == 0, r_good_pg.stdout + r_good_pg.stderr
        assert verify_store(verify_bin, prog_ckpt, f11_dir=prog_f11, mode="full").returncode == 0

        # 6i) Zeroed stats_bytes in progress.tsv -> refused with exit 5 before f12conv.
        prog_zero_ckpt = root / "prog_zero_ckpt"
        fixture.build_fixture(prog_zero_ckpt, suite="small", seed_offset=61)
        prog_zero_f11 = root / "prog_zero.f11"
        r_pz0 = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(prog_zero_ckpt),
                "--out-f11",
                str(prog_zero_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "prog-tag",
            ],
            check=False,
            env=env_stop,
            capture_output=True,
            text=True,
        )
        assert r_pz0.returncode == 6
        parts_pz = (prog_zero_f11 / "progress.tsv").read_text(encoding="utf-8").strip().split()
        parts_pz[-1] = "0"
        (prog_zero_f11 / "progress.tsv").write_text(" ".join(parts_pz) + "\n", encoding="utf-8")
        r_pz1 = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(prog_zero_ckpt),
                "--out-f11",
                str(prog_zero_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--threads",
                "1",
                "--group",
                "1",
                "--min-free-gb",
                "0",
                "--tag",
                "prog-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_pz1.returncode == 5

        # 6j) Malformed .stbl_run_meta.json schema -> exit 5 without unhandled traceback.
        (prog_zero_f11 / ".stbl_run_meta.json").write_text('{"shards": null}\n', encoding="utf-8")
        r_bad_meta = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(prog_zero_ckpt),
                "--out-f11",
                str(prog_zero_f11),
                "--skip-f11res",
                "--spec",
                "registry",
                "--min-free-gb",
                "0",
                "--tag",
                "prog-tag",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_bad_meta.returncode == 5 and "Traceback" not in r_bad_meta.stderr

        # 6k) Overlapping ckpt/out_dir and overlapping out_f11/out_f11res -> exit 2 before modifying ckpt.
        ov_ckpt = root / "ov_ckpt"
        fixture.build_fixture(ov_ckpt, suite="small", seed_offset=62)
        ov_hashes = fixture.hash_dir(ov_ckpt)
        r_ov_self = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(ov_ckpt),
                "--skip-f11",
                "--out-f11res",
                str(ov_ckpt),
                "--spec",
                "registry",
                "--min-free-gb",
                "0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_ov_self.returncode == 2
        assert fixture.hash_dir(ov_ckpt) == ov_hashes
        assert not (ov_ckpt / ".stbl_run_meta.json").exists()

        same_out = root / "same_out"
        r_ov_pair = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(ov_ckpt),
                "--out-f11",
                str(same_out),
                "--out-f11res",
                str(same_out),
                "--spec",
                "registry",
                "--min-free-gb",
                "0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_ov_pair.returncode == 2 and not same_out.exists()

        # 6l) Production spec mismatch rejected by preflight BEFORE creating out_dir or manifests.
        prod_reject_f11 = root / "prod_rej.f11"
        prod_reject_res = root / "prod_rej.f11res"
        r_pr_both = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(ov_ckpt),
                "--out-f11",
                str(prod_reject_f11),
                "--out-f11res",
                str(prod_reject_res),
                "--spec",
                "production",
                "--min-free-gb",
                "0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_pr_both.returncode == 2
        assert not prod_reject_f11.exists() and not prod_reject_res.exists()

        r_pr_res = subprocess.run(
            [
                sys.executable,
                str(CONVERT_PY),
                "--build-dir",
                str(build_dir),
                "--ckpt",
                str(ov_ckpt),
                "--skip-f11",
                "--out-f11res",
                str(prod_reject_res),
                "--spec",
                "production",
                "--min-free-gb",
                "0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r_pr_res.returncode == 2 and not prod_reject_res.exists()

        # 6m) Conflicting flock on out_dir -> exit 8 without writing .stbl_run_meta.json.
        wrap_lock = root / "wrap_lock.f11"
        wrap_lock.mkdir()
        wfd = os.open(wrap_lock, os.O_RDONLY)
        try:
            fcntl.flock(wfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            r_wlock = subprocess.run(
                [
                    sys.executable,
                    str(CONVERT_PY),
                    "--build-dir",
                    str(build_dir),
                    "--ckpt",
                    str(ov_ckpt),
                    "--out-f11",
                    str(wrap_lock),
                    "--skip-f11res",
                    "--spec",
                    "registry",
                    "--min-free-gb",
                    "0",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            assert r_wlock.returncode == 8, f"expected exit 8 on locked dir, got {r_wlock.returncode}: {r_wlock.stderr}"
            assert not (wrap_lock / ".stbl_run_meta.json").exists()
        finally:
            os.close(wfd)

        # 6n) Verified-SHA256 already_done store: failed explicit --verify-mode full persists .stbl_run_meta.json
        #     so subsequent --verify-mode auto retries stay in full mode.
        ckpt_n = root / "ckpt_n"
        fixture.build_fixture(ckpt_n, suite="small", seed_offset=64)
        fixture.make_local_dir_metadata(ckpt_n, stale=False)
        f11_n = root / "ckpt_n.f11"
        base_n_cmd = [
            sys.executable,
            str(CONVERT_PY),
            "--build-dir",
            str(build_dir),
            "--ckpt",
            str(ckpt_n),
            "--out-f11",
            str(f11_n),
            "--skip-f11res",
            "--spec",
            "registry",
            "--threads",
            "1",
            "--group",
            "1",
            "--min-free-gb",
            "0",
            "--tag",
            "rec-tag",
        ]
        assert subprocess.run(base_n_cmd, check=False, capture_output=True, text=True).returncode == 0
        with open(f11_n / "L00.f11", "r+b") as f:
            f.seek(unsampled_e * expert_bytes)
            orig_b = f.read(1)
            f.seek(unsampled_e * expert_bytes)
            f.write(bytes([orig_b[0] ^ 0xFF]))
        r_n_full = subprocess.run([*base_n_cmd, "--verify-mode", "full"], check=False, capture_output=True, text=True)
        assert r_n_full.returncode != 0
        assert (f11_n / ".stbl_run_meta.json").is_file()
        r_n_retry = subprocess.run([*base_n_cmd, "--verify-mode", "auto"], check=False, capture_output=True, text=True)
        assert r_n_retry.returncode != 0

        # 6o) Interrupted run where model.safetensors.index.json weight_map changes while shard files stay same -> exit 2, no manifest.
        ckpt_idx = root / "ckpt_idx"
        fixture.build_fixture(ckpt_idx, suite="small", seed_offset=65)
        f11_idx = root / "ckpt_idx.f11"
        idx_cmd = [
            sys.executable,
            str(CONVERT_PY),
            "--build-dir",
            str(build_dir),
            "--ckpt",
            str(ckpt_idx),
            "--out-f11",
            str(f11_idx),
            "--skip-f11res",
            "--spec",
            "registry",
            "--threads",
            "1",
            "--group",
            "1",
            "--min-free-gb",
            "0",
            "--tag",
            "idx-tag",
        ]
        assert subprocess.run(idx_cmd, check=False, env=env_stop, capture_output=True, text=True).returncode == 6
        idx_p = ckpt_idx / "model.safetensors.index.json"
        idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
        idx_obj["weight_map"]["model.language_model.layers.0.mlp.experts.gate_up_proj"] = fixture.SHARDS[1]
        idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")
        r_idx_res = subprocess.run(idx_cmd, check=False, capture_output=True, text=True)
        assert r_idx_res.returncode == 2
        assert not (f11_idx / "f11.manifest").exists()

    print("test_recovery: PASS")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    args = ap.parse_args()
    test_recovery(args.build_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
