#!/usr/bin/env python3
"""Generate a realistic multi-shard synthetic DeepSeek-V4.1-Flash safetensors checkpoint
and exercise the full ds_cli binary end-to-end on Linux Vulkan:
- 4 layers: ratio=[0, 0, 2, 1], engram_layer_ids=[1], kv_source=[2, 3], index_source=[2, 3]
- Grouped FP8 wo_a (o_groups=2), FP8 attention & shared experts, MXFP4 routed experts
- Misaligned safetensors offsets + forced LRU eviction (--max-slots 6 for 32 total experts)
- Multi-token prefill + decode exercising ratio=2 compressor pooling, DSA top-k, and Engram pread.
"""
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile


def write_safetensors(path, tensors):
    """tensors: list of (name, dtype, shape, raw_bytes)"""
    header = {}
    offset = 0
    for name, dtype, shape, raw in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Intentionally pad header to a non-4096 boundary to stress O_DIRECT misaligned offset handling!
    while len(hdr_bytes) % 8 != 0:
        hdr_bytes += b" "
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)


def deterministic_bytes(seed, n, kind):
    out = bytearray(n)
    x = seed & 0xFFFFFFFF
    if kind == "F32":
        vals = []
        for i in range(n // 4):
            x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
            v = ((x / 4294967296.0) - 0.5) * 0.05
            vals.append(struct.pack("<f", v))
        return b"".join(vals)
    if kind == "F32_ONE":
        return struct.pack("<f", 1.0) * (n // 4)
    if kind == "BF16":
        vals = []
        for i in range(n // 2):
            x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
            v = ((x / 4294967296.0) - 0.5) * 0.2
            u = struct.unpack("<I", struct.pack("<f", v))[0]
            vals.append(struct.pack("<H", (u >> 16) & 0xFFFF))
        return b"".join(vals)
    if kind == "BF16_ONE":
        u = struct.unpack("<I", struct.pack("<f", 1.0))[0]
        return struct.pack("<H", (u >> 16) & 0xFFFF) * (n // 2)
    if kind == "FP8":
        for i in range(n):
            x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
            sign = (x >> 31) & 1
            exp = 3 + ((x >> 20) & 3)
            mant = (x >> 16) & 7
            out[i] = (sign << 7) | (exp << 3) | mant
        return bytes(out)
    if kind == "E8M0":
        return bytes([123] * n)  # 2^-4
    if kind == "I8":
        for i in range(n):
            x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
            out[i] = (x >> 16) & 0xFF
        return bytes(out)
    raise ValueError(kind)


def main():
    vk_dir = os.path.dirname(os.path.abspath(__file__))
    ds_cli = os.path.join(vk_dir, "build/ds_cli")
    spv_dir = os.path.join(vk_dir, "build/shaders")

    tmp = tempfile.mkdtemp(prefix="synth_dsv41_")
    meta_dir = os.path.join(tmp, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    try:
        D, INTER, HEADS, HD, ROPE = 256, 128, 4, 64, 32
        Q_RANK, O_RANK, O_GROUPS = 64, 64, 2
        EXPERTS, TOPK, VOCAB, LAYERS = 8, 2, 128, 4
        IH, IDIM = 4, 64
        ENG_ROWS = 256  # synthetic tiny engram table

        cfg = {
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
            "text_config": {
                "vocab_size": VOCAB,
                "hidden_size": D,
                "moe_intermediate_size": INTER,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": HEADS,
                "num_key_value_heads": 1,
                "head_dim": HD,
                "qk_rope_head_dim": ROPE,
                "q_lora_rank": Q_RANK,
                "o_lora_rank": O_RANK,
                "o_groups": O_GROUPS,
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 16,
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "original_max_position_embeddings": 65536,
                },
                "n_routed_experts": EXPERTS,
                "n_shared_experts": 1,
                "num_experts_per_tok": TOPK,
                "routed_scaling_factor": 1.5,
                "sliding_window": 16,
                "compress_ratios": [0, 0, 2, 1],
                "compress_rope_theta": 160000,
                "kv_source_layer_ids": [2, 3],
                "index_source_layer_ids": [2, 3],
                "index_n_heads": IH,
                "index_head_dim": IDIM,
                "index_topk": 4,
                "candidate_source_layer_id": 2,
                "candidate_topk_blocks": 8,
                "candidate_block_size": 4,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "engram_layer_ids": [1],
                "engram_num_embeddings": [ENG_ROWS],
                "engram_max_ngram_size": 4,
                "engram_vocab_size": 64,
                "engram_n_heads": 8,
                "engram_head_dim": 256,
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": VOCAB,
                "num_nextn_predict_layers": 3,
                "dspark_block_size": 4,
                "dspark_noise_token_id": VOCAB - 1,
                "dspark_target_layer_ids": [1, 2, 3],
                "dspark_markov_rank": 32,
                "dspark_n_routed_experts": 4,
                "dspark_num_experts_per_tok": 2,
            },
        }
        with open(os.path.join(tmp, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

        tok_bytes = b'{"synthetic_tokenizer": true}\n'
        with open(os.path.join(tmp, "tokenizer.json"), "wb") as f:
            f.write(tok_bytes)
        tok_sha_full = hashlib.sha256(tok_bytes).hexdigest()
        tok_sha = tok_sha_full[:16]

        # 24 primes summing <= ENG_ROWS (emit real STBLarge whitespace-separated .engram format)
        with open(os.path.join(meta_dir, f"{tok_sha}.engram"), "w") as f:
            f.write("# synthetic engram layout matching stbl/meta/<sha16>.engram\n")
            f.write(f"tokenizer.sha256 {tok_sha_full}\n")
            f.write("engram.layer_ids 1\n")
            f.write("engram.primes " + " ".join(["7"] * 24) + "\n")
            f.write("engram.multipliers 3 5 7 11\n")
            f.write("engram.pad_id 2\n")
            f.write("engram.token_map " + " ".join(str(i) for i in range(VOCAB)) + "\n")

        wm = {}
        seed = 42

        def next_seed():
            nonlocal seed
            seed += 1
            return seed

        # Shard 1: global tensors
        s1_name = "model-00001-of-00003.safetensors"
        s1 = [
            ("embed.weight", "BF16", [VOCAB, D], deterministic_bytes(next_seed(), VOCAB * D * 2, "BF16")),
            ("head.weight", "BF16", [VOCAB, D], deterministic_bytes(next_seed(), VOCAB * D * 2, "BF16")),
            ("norm.weight", "BF16", [D], deterministic_bytes(next_seed(), D * 2, "BF16_ONE")),
        ]
        write_safetensors(os.path.join(tmp, s1_name), s1)
        for name, *_ in s1:
            wm[name] = s1_name

        # Shard 2: all 4 layers (including routed MXFP4 experts)
        s2_name = "model-00002-of-00003.safetensors"
        s2 = []

        def add_fp8(name, rows, cols):
            s2.append((name + ".weight", "F8_E4M3", [rows, cols], deterministic_bytes(next_seed(), rows * cols, "FP8")))
            s2.append((name + ".scale", "F8_E8M0", [rows // 32, cols // 32], deterministic_bytes(next_seed(), (rows // 32) * (cols // 32), "E8M0")))

        def add_bf16(name, rows, cols):
            s2.append((name + ".weight", "BF16", [rows, cols], deterministic_bytes(next_seed(), rows * cols * 2, "BF16")))

        for il in range(LAYERS):
            b = f"layers.{il}."
            for site in ("attn", "ffn"):
                s2.append((b + f"hc_{site}_fn", "F32", [24, 4 * D], deterministic_bytes(next_seed(), 24 * 4 * D * 4, "F32")))
                s2.append((b + f"hc_{site}_scale", "F32", [3], struct.pack("<3f", 0.1, 0.2, 0.15)))
                s2.append((b + f"hc_{site}_base", "F32", [24], deterministic_bytes(next_seed(), 24 * 4, "F32")))
                s2.append((b + f"{site}_norm.weight", "BF16", [D], deterministic_bytes(next_seed(), D * 2, "BF16_ONE")))
            s2.append((b + "attn.attn_sink", "F32", [HEADS], deterministic_bytes(next_seed(), HEADS * 4, "F32")))
            s2.append((b + "attn.q_norm.weight", "BF16", [Q_RANK], deterministic_bytes(next_seed(), Q_RANK * 2, "BF16_ONE")))
            s2.append((b + "attn.kv_norm.weight", "BF16", [HD], deterministic_bytes(next_seed(), HD * 2, "BF16_ONE")))
            add_fp8(b + "attn.wq_a", Q_RANK, D)
            add_fp8(b + "attn.wq_b", HEADS * HD, Q_RANK)
            add_fp8(b + "attn.wkv", HD, D)
            add_fp8(b + "attn.wo_a", O_GROUPS * O_RANK, (HEADS * HD) // O_GROUPS)
            add_fp8(b + "attn.wo_b", D, O_GROUPS * O_RANK)
            if il in (2, 3):
                add_bf16(b + "attn.compressor.wkv", HD, D)
                s2.append((b + "attn.compressor.norm.weight", "BF16", [HD], deterministic_bytes(next_seed(), HD * 2, "BF16_ONE")))
                if il == 2:
                    add_bf16(b + "attn.compressor.wgate", HD, D)
                add_bf16(b + "attn.indexer.wk", IDIM, HD)
                s2.append((b + "attn.indexer.k_norm.weight", "BF16", [IDIM], deterministic_bytes(next_seed(), IDIM * 2, "BF16_ONE")))
                add_fp8(b + "attn.indexer.wq_b", IH * IDIM, Q_RANK)
                add_bf16(b + "attn.indexer.weights_proj", IH, D)
            add_bf16(b + "ffn.gate", EXPERTS, D)
            s2.append((b + "ffn.gate.bias", "F32", [EXPERTS], deterministic_bytes(next_seed(), EXPERTS * 4, "F32")))
            add_fp8(b + "ffn.shared_experts.w1", INTER, D)
            add_fp8(b + "ffn.shared_experts.w3", INTER, D)
            add_fp8(b + "ffn.shared_experts.w2", D, INTER)
            for e in range(EXPERTS):
                for wn, r, k in (("w1", INTER, D), ("w3", INTER, D), ("w2", D, INTER)):
                    p = b + f"ffn.experts.{e}.{wn}"
                    s2.append((p + ".weight", "I8", [r, k // 2], deterministic_bytes(next_seed(), r * (k // 2), "I8")))
                    s2.append((p + ".scale", "F8_E8M0", [r, k // 32], deterministic_bytes(next_seed(), r * (k // 32), "E8M0")))
        write_safetensors(os.path.join(tmp, s2_name), s2)
        for name, *_ in s2:
            wm[name] = s2_name

        # Shard 3: Engram for layer 1
        s3_name = "model-00003-of-00003.safetensors"
        s3 = [
            ("layers.1.engram.embed.weight", "F8_E4M3", [ENG_ROWS, 256], deterministic_bytes(next_seed(), ENG_ROWS * 256, "FP8")),
            ("layers.1.engram.embed.scale", "F8_E8M0", [ENG_ROWS, 8], deterministic_bytes(next_seed(), ENG_ROWS * 8, "E8M0")),
            ("layers.1.engram.q_weight", "BF16", [4, D], deterministic_bytes(next_seed(), 4 * D * 2, "BF16_ONE")),
            ("layers.1.engram.k_weight", "BF16", [4, D], deterministic_bytes(next_seed(), 4 * D * 2, "BF16_ONE")),
            ("layers.1.engram.wkv.weight", "F8_E4M3", [5 * D, 24 * 256], deterministic_bytes(next_seed(), 5 * D * 24 * 256, "FP8")),
            ("layers.1.engram.wkv.scale", "F8_E8M0", [(5 * D) // 32, (24 * 256) // 32], deterministic_bytes(next_seed(), ((5 * D) // 32) * ((24 * 256) // 32), "E8M0")),
        ]
        write_safetensors(os.path.join(tmp, s3_name), s3)
        for name, *_ in s3:
            wm[name] = s3_name

        # Shard 4: DSpark 3-block draft head (mtp.0..2 + main_proj + markov_head + confidence_head)
        DS_BLOCKS, DS_EXPERTS, DS_RANK = 3, 4, 32
        s4_name = "model-00004-of-00004.safetensors"
        s4 = []

        def add_fp8_4(name, rows, cols):
            s4.append((name + ".weight", "F8_E4M3", [rows, cols], deterministic_bytes(next_seed(), rows * cols, "FP8")))
            s4.append((name + ".scale", "F8_E8M0", [rows // 32, cols // 32], deterministic_bytes(next_seed(), (rows // 32) * (cols // 32), "E8M0")))

        def add_bf16_4(name, rows, cols):
            s4.append((name + ".weight", "BF16", [rows, cols], deterministic_bytes(next_seed(), rows * cols * 2, "BF16")))

        add_fp8_4("mtp.0.main_proj", D, 3 * D)
        s4.append(("mtp.0.main_norm.weight", "BF16", [D], deterministic_bytes(next_seed(), D * 2, "BF16_ONE")))
        for s in range(DS_BLOCKS):
            b = f"mtp.{s}."
            for site in ("attn", "ffn"):
                s4.append((b + f"hc_{site}_fn", "F32", [24, 4 * D], deterministic_bytes(next_seed(), 24 * 4 * D * 4, "F32")))
                s4.append((b + f"hc_{site}_scale", "F32", [3], struct.pack("<3f", 0.1, 0.2, 0.15)))
                s4.append((b + f"hc_{site}_base", "F32", [24], deterministic_bytes(next_seed(), 24 * 4, "F32")))
                s4.append((b + f"{site}_norm.weight", "BF16", [D], deterministic_bytes(next_seed(), D * 2, "BF16_ONE")))
            s4.append((b + "attn.attn_sink", "F32", [HEADS], deterministic_bytes(next_seed(), HEADS * 4, "F32")))
            s4.append((b + "attn.q_norm.weight", "BF16", [Q_RANK], deterministic_bytes(next_seed(), Q_RANK * 2, "BF16_ONE")))
            s4.append((b + "attn.kv_norm.weight", "BF16", [HD], deterministic_bytes(next_seed(), HD * 2, "BF16_ONE")))
            add_fp8_4(b + "attn.wq_a", Q_RANK, D)
            add_fp8_4(b + "attn.wq_b", HEADS * HD, Q_RANK)
            add_fp8_4(b + "attn.wkv", HD, D)
            add_fp8_4(b + "attn.wo_a", O_GROUPS * O_RANK, (HEADS * HD) // O_GROUPS)
            add_fp8_4(b + "attn.wo_b", D, O_GROUPS * O_RANK)
            add_bf16_4(b + "ffn.gate", DS_EXPERTS, D)
            s4.append((b + "ffn.gate.bias", "F32", [DS_EXPERTS], deterministic_bytes(next_seed(), DS_EXPERTS * 4, "F32")))
            add_fp8_4(b + "ffn.shared_experts.w1", INTER, D)
            add_fp8_4(b + "ffn.shared_experts.w3", INTER, D)
            add_fp8_4(b + "ffn.shared_experts.w2", D, INTER)
            for e in range(DS_EXPERTS):
                for wn, r, k in (("w1", INTER, D), ("w3", INTER, D), ("w2", D, INTER)):
                    p = b + f"ffn.experts.{e}.{wn}"
                    s4.append((p + ".weight", "I8", [r, k // 2], deterministic_bytes(next_seed(), r * (k // 2), "I8")))
                    s4.append((p + ".scale", "F8_E8M0", [r, k // 32], deterministic_bytes(next_seed(), r * (k // 32), "E8M0")))
        last = f"mtp.{DS_BLOCKS - 1}."
        s4.append((last + "norm.weight", "BF16", [D], deterministic_bytes(next_seed(), D * 2, "BF16_ONE")))
        add_bf16_4(last + "markov_head.embed", VOCAB, DS_RANK)
        add_bf16_4(last + "markov_head.head", VOCAB, DS_RANK)
        s4.append((last + "confidence_head.proj.weight", "F32", [D + DS_RANK], deterministic_bytes(next_seed(), (D + DS_RANK) * 4, "F32")))
        write_safetensors(os.path.join(tmp, s4_name), s4)
        for name, *_ in s4:
            wm[name] = s4_name

        with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": wm}, f)

        def run_cli(label, extra_args):
            cmd = [
                ds_cli, "--model", tmp, "--spv", spv_dir, "--meta", meta_dir,
                "--tokens", "0,5,12,7,3", "--max-tokens", "8", "--ctx", "64",
                "--headroom", "1.0", "--eos", "-1",
            ] + extra_args
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(f"=== {label} (rc={r.returncode}) ===")
            print(r.stderr.strip())
            print(r.stdout.strip())
            assert r.returncode == 0, f"{label} failed rc={r.returncode}"
            return r.stdout.strip()

        out_base = run_cli("1) 1-tok baseline (1-tok prefill, no-spec, no-lookahead, max-slots=6)",
                           ["--no-spec", "--no-lookahead", "--prefill-batch", "1", "--max-slots", "6"])
        out_batch = run_cli("2) Batched prefill + lens lookahead + io_uring coord (max-slots=12)",
                            ["--no-spec", "--lookahead", "--prefill-batch", "4", "--max-slots", "12"])
        out_spec_fixed = run_cli("3) DSpark fixed-4 spec + rollback stress (max-slots=16)",
                                 ["--spec-fixed", "4", "--lookahead", "--prefill-batch", "4", "--max-slots", "16"])
        out_spec_dyn = run_cli("4) DSpark dynamic rule + DraftCal + partial/full rollback verify (max-slots=12)",
                               ["--spec", "--lookahead", "--prefill-batch", "4", "--max-slots", "12", "--test-rollback"])

        assert out_batch == out_base, f"MISMATCH batched vs baseline: {out_batch} vs {out_base}"
        assert out_spec_fixed == out_base, f"MISMATCH spec-fixed vs baseline: {out_spec_fixed} vs {out_base}"
        assert out_spec_dyn == out_base, f"MISMATCH spec-dyn vs baseline: {out_spec_dyn} vs {out_base}"
        print("[PASS] ALL 4 MODES (1-tok baseline, batched+lookahead, DSpark fixed-4 rollback, DSpark dynamic) -> BIT-IDENTICAL TOKENS:", out_base)

        # 5) Sampling mode (temp=1.0, top-k=20) with deterministic seed in both no-spec and DSpark spec
        out_s1 = run_cli("5a) Sampling temp=1.0 top-k=20 seed=7 (no-spec)",
                         ["--no-spec", "--max-slots", "12", "--temp", "1.0", "--top-k", "20", "--seed", "7"])
        out_s1_rep = run_cli("5b) Sampling temp=1.0 top-k=20 seed=7 repeat (determinism)",
                             ["--no-spec", "--max-slots", "12", "--temp", "1.0", "--top-k", "20", "--seed", "7"])
        assert out_s1 == out_s1_rep, f"Sampling determinism failed: {out_s1} vs {out_s1_rep}"
        out_s2 = run_cli("5c) Sampling temp=1.0 top-k=20 seed=7 (DSpark lossless rejection spec)",
                         ["--spec", "--max-slots", "16", "--temp", "1.0", "--top-k", "20", "--seed", "7"])
        assert out_s2.startswith("TOKENS:") and len(out_s2.split(",")) == 8

        # 6) Interactive 2-turn warm-cache session + Turn-2 greedy BIT-EXACT parity vs fresh full-prefix replay
        #    (tested both normally AND with an explicit EOS stop mid-DSpark-spec!)
        t1_prompt = [0, 5, 12, 7, 3]
        t2_suffix = [9, 10, 11]
        for label_i, eos_val, max_t in [("normal", -1, 6), ("eos-stop-mid-spec", 49, 8)]:
            p = subprocess.Popen(
                [ds_cli, "--model", tmp, "--spv", spv_dir, "--meta", meta_dir,
                 "--max-tokens", str(max_t), "--ctx", "64", "--headroom", "1.0", "--eos", str(eos_val),
                 "--max-slots", "16", "--spec-fixed", "4", "--interactive"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            assert p.stdin is not None and p.stdout is not None
            p.stdin.write("PROMPT:" + ",".join(map(str, t1_prompt)) + "\n")
            p.stdin.flush()
            l1 = p.stdout.readline().strip()
            assert l1.startswith("TOKENS:"), f"{label_i} bad turn 1: {l1!r}"
            g1 = [int(x) for x in l1[7:].split(",") if x.strip()]
            # Feed the unconsumed final token g1[-1] + Turn-2 suffix (exact KV continuation!)
            t2_delta = [g1[-1]] + t2_suffix
            p.stdin.write("PROMPT:" + ",".join(map(str, t2_delta)) + "\n")
            p.stdin.flush()
            l2 = p.stdout.readline().strip()
            p.stdin.write("EXIT\n")
            p.stdin.flush()
            rc = p.wait()
            assert rc == 0, f"{label_i} interactive rc={rc}: {p.stderr.read()}"
            assert l2.startswith("TOKENS:"), f"{label_i} bad turn 2: {l2!r}"

            # Fresh 1-token non-spec replay of the exact combined prefix [t1_prompt + g1 + t2_suffix]
            full_t2_prompt = t1_prompt + g1 + t2_suffix
            r_ref = subprocess.run(
                [ds_cli, "--model", tmp, "--spv", spv_dir, "--meta", meta_dir,
                 "--tokens", ",".join(map(str, full_t2_prompt)),
                 "--max-tokens", str(max_t), "--ctx", "64", "--headroom", "1.0", "--eos", str(eos_val),
                 "--max-slots", "12", "--no-spec", "--prefill-batch", "1"],
                capture_output=True, text=True, check=True,
            )
            ref_l2 = r_ref.stdout.strip()
            assert l2 == ref_l2, f"{label_i} Turn-2 MISMATCH vs fresh replay: {l2} vs {ref_l2}"
            print(f"[PASS] Interactive 2-turn ({label_i}, eos={eos_val}): Turn-2 BIT-IDENTICAL to fresh replay: {l2}")

        # 7) Shared library (stbl/libstbl-vulkan.so) C API test from an unrelated CWD (/tmp):
        #    - dladdr()-based shader resolution (never CWD)
        #    - non-deepseek_v41 model_type rejection in stbl_open
        #    - stbl_prefill, stbl_step, stbl_step_n, stbl_rollback_path, stbl_draft, stbl_draft_auto, stbl_draft_alt
        #    - stbl_state_size / stbl_state_save / stbl_state_load bit-identical logits & tokens + invalid-state rejection
        #    - stbl_cache_keys / stbl_cache_warm / stbl_cache_free_slots (non-evicting)
        lib_path = os.path.abspath(os.path.join(vk_dir, "..", "libstbl-vulkan.so"))
        assert os.path.isfile(lib_path), f"Missing shared library: {lib_path} (run make -C stbl/vk lib)"
        old_cwd = os.getcwd()
        old_dspark = os.environ.get("STBL_DSPARK")
        old_meta = os.environ.get("STBL_VK_META_DIR")
        old_spv = os.environ.get("STBL_VK_SPV_DIR")
        try:
            os.chdir(tempfile.gettempdir())
            os.environ["STBL_DSPARK"] = "1"
            os.environ["STBL_VK_META_DIR"] = meta_dir
            os.environ.pop("STBL_VK_SPV_DIR", None)  # force dladdr() shader lookup!

            lib = ctypes.CDLL(lib_path)
            V, I, U64, SZ = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t
            P = ctypes.POINTER
            lib.stbl_open.argtypes, lib.stbl_open.restype = [ctypes.c_char_p, I, I, ctypes.c_char_p, I], V
            lib.stbl_close.argtypes = [V]
            lib.stbl_error.argtypes, lib.stbl_error.restype = [V], ctypes.c_char_p
            lib.stbl_vocab.argtypes, lib.stbl_vocab.restype = [V], I
            lib.stbl_dim.argtypes, lib.stbl_dim.restype = [V], I
            lib.stbl_pos.argtypes, lib.stbl_pos.restype = [V], I
            lib.stbl_reset.argtypes = [V]
            lib.stbl_step.argtypes, lib.stbl_step.restype = [V, I, V], I
            lib.stbl_step_n.argtypes, lib.stbl_step_n.restype = [V, V, I, V, V], I
            lib.stbl_prefill.argtypes, lib.stbl_prefill.restype = [V, V, I, V], I
            lib.stbl_rollback.argtypes, lib.stbl_rollback.restype = [V, I], I
            lib.stbl_rollback_path.argtypes, lib.stbl_rollback_path.restype = [V, I, I, I, I], I
            lib.stbl_head_screen_mode.argtypes, lib.stbl_head_screen_mode.restype = [V], I
            lib.stbl_draft.argtypes, lib.stbl_draft.restype = [V, I, V, V], I
            lib.stbl_draft_lazy.argtypes, lib.stbl_draft_lazy.restype = [V], I
            lib.stbl_draft_auto.argtypes, lib.stbl_draft_auto.restype = [V, I, V, V, ctypes.c_double, ctypes.c_double, ctypes.c_double], I
            lib.stbl_draft_leaf.argtypes, lib.stbl_draft_leaf.restype = [V, P(I), P(I)], I
            lib.stbl_draft_alt.argtypes = [V, V]
            lib.stbl_draft_stats.argtypes = [V, P(U64), P(U64)]
            lib.stbl_leaf_stats.argtypes, lib.stbl_leaf_stats.restype = [V, V, I], I
            lib.stbl_stats.argtypes = [V, P(U64), P(U64)]
            lib.stbl_timing.argtypes, lib.stbl_timing.restype = [V, V, I], I
            lib.stbl_lookahead.argtypes = [V, V]
            lib.stbl_prefetch.argtypes = [V, V]
            lib.stbl_state_size.argtypes, lib.stbl_state_size.restype = [V], SZ
            lib.stbl_state_save.argtypes, lib.stbl_state_save.restype = [V, V, SZ], ctypes.c_int64
            lib.stbl_state_load.argtypes, lib.stbl_state_load.restype = [V, V, SZ], I
            lib.stbl_cache_keys.argtypes, lib.stbl_cache_keys.restype = [V, V, I], I
            lib.stbl_cache_warm.argtypes, lib.stbl_cache_warm.restype = [V, V, I], I
            lib.stbl_cache_free_slots.argtypes, lib.stbl_cache_free_slots.restype = [V], I
            lib.stbl_dsv_has_vision.argtypes, lib.stbl_dsv_has_vision.restype = [V], I

            # Wrong model_type must be rejected cleanly with an error naming deepseek_v41
            wrong_dir = os.path.join(tmp, "wrong_model")
            os.makedirs(wrong_dir, exist_ok=True)
            with open(os.path.join(wrong_dir, "config.json"), "w") as f:
                json.dump({"model_type": "qwen4_moe"}, f)
            err_buf = ctypes.create_string_buffer(512)
            bad_m = lib.stbl_open(wrong_dir.encode(), 64, 16, err_buf, 512)
            assert not bad_m, "stbl_open should reject non-deepseek_v41 models"
            assert "deepseek_v41" in err_buf.value.decode(), f"unexpected err: {err_buf.value.decode()!r}"

            # Open real synthetic checkpoint from /tmp (dladdr resolves shaders beside libstbl-vulkan.so)
            # Use 40 slots (< 44 total main+draft experts) so free slots and absent keys both exist for cache_warm.
            m = lib.stbl_open(tmp.encode(), 64, 40, err_buf, 512)
            assert m, f"stbl_open failed: {err_buf.value.decode()}"
            try:
                assert lib.stbl_vocab(m) == VOCAB
                assert lib.stbl_dim(m) == D
                assert lib.stbl_head_screen_mode(m) == 0
                assert lib.stbl_draft_lazy(m) == 1
                assert lib.stbl_dsv_has_vision(m) == 0

                # Prefill + advance to pos=7 (exercises ratio=2 partial block + Engram + DSpark)
                pf_toks = (ctypes.c_int * 5)(0, 5, 12, 7, 3)
                lg0 = (ctypes.c_float * VOCAB)()
                tok = lib.stbl_prefill(m, pf_toks, 5, lg0)
                assert tok >= 0 and lib.stbl_pos(m) == 5, f"prefill failed: {lib.stbl_error(m).decode()}"
                for _ in range(2):
                    tok = lib.stbl_step(m, tok, lg0)
                    assert tok >= 0
                assert lib.stbl_pos(m) == 7

                # Save session state at pos=7
                sz = lib.stbl_state_size(m)
                assert sz > 64
                saved = ctypes.create_string_buffer(sz)
                got_sz = lib.stbl_state_save(m, saved, sz)
                assert got_sz == sz, f"stbl_state_save failed: {got_sz} vs {sz} ({lib.stbl_error(m).decode()})"
                saved_bytes = bytes(saved.raw)

                # Reference continuation: 4 steps after saved state
                ref_toks, ref_logits = [], []
                cur = tok
                for _ in range(4):
                    lg = (ctypes.c_float * VOCAB)()
                    nxt = lib.stbl_step(m, cur, lg)
                    assert nxt >= 0
                    ref_toks.append(nxt)
                    ref_logits.append(bytes(lg))
                    cur = nxt

                # Exercise draft + step_n + rollback_path
                d_ids = (ctypes.c_int * 8)()
                d_conf = (ctypes.c_float * 8)()
                d_alt = (ctypes.c_int * 8)()
                nb = lib.stbl_draft(m, cur, d_ids, d_conf)
                assert nb == 4, f"stbl_draft expected 4, got {nb}"
                lib.stbl_draft_alt(m, d_alt)
                nv_auto = lib.stbl_draft_auto(m, cur, d_ids, d_conf, 0.05, 0.025, 0.005)
                assert 0 <= nv_auto <= 4
                ver_in = (ctypes.c_int * (nv_auto + 1))(cur, *[d_ids[i] for i in range(nv_auto)])
                ver_nx = (ctypes.c_int * (nv_auto + 1))()
                ver_lg = (ctypes.c_float * ((nv_auto + 1) * VOCAB))()
                assert lib.stbl_step_n(m, ver_in, nv_auto + 1, ver_lg, ver_nx) == 0
                assert lib.stbl_rollback_path(m, 1, 0, 0, ver_nx[0]) == 0

                # Exercise cache manifest + free slots + non-evicting warm on a known absent key
                nkeys = lib.stbl_cache_keys(m, None, 0)
                assert nkeys > 0
                kbuf = (ctypes.c_uint64 * nkeys)()
                assert lib.stbl_cache_keys(m, kbuf, nkeys) == nkeys
                cached_before = {int(kbuf[i]) for i in range(nkeys)}
                free_before = lib.stbl_cache_free_slots(m)
                assert free_before > 0, f"expected free cache slots before warm, got {free_before}"
                all_keys = [((il << 32) | e) for il in range(LAYERS) for e in range(EXPERTS)] + [
                    (((LAYERS + b) << 32) | e) for b in range(DS_BLOCKS) for e in range(DS_EXPERTS)
                ]
                absent_keys = [k for k in all_keys if k not in cached_before]
                assert absent_keys, "expected at least one absent expert key for cache_warm test"
                target_key = absent_keys[0]
                warm_req = (ctypes.c_uint64 * 1)(target_key)
                warmed = lib.stbl_cache_warm(m, warm_req, 1)
                assert warmed == 1, f"expected stbl_cache_warm to load 1 absent key, got {warmed}"
                assert lib.stbl_cache_free_slots(m) == free_before - 1
                nkeys_after = lib.stbl_cache_keys(m, None, 0)
                assert nkeys_after == nkeys + 1, f"cache count mismatch after warm: {nkeys_after} vs {nkeys + 1}"
                kbuf_after = (ctypes.c_uint64 * nkeys_after)()
                assert lib.stbl_cache_keys(m, kbuf_after, nkeys_after) == nkeys_after
                cached_after = {int(kbuf_after[i]) for i in range(nkeys_after)}
                assert target_key in cached_after, f"warmed key {target_key:#x} missing from stbl_cache_keys"
                assert cached_before.issubset(cached_after), "stbl_cache_warm evicted an existing cached expert"

                # Invalid state must be refused
                bad_state = b"STBLSES1" + b"\x00" * 128
                assert lib.stbl_state_load(m, bad_state, len(bad_state)) == -1

                # Reset, dirty KV state with different tokens, then load saved state and verify bit-identical continuation!
                lib.stbl_reset(m)
                assert lib.stbl_pos(m) == 0
                for dirty_tok in (11, 22, 33, 44, 55):
                    assert lib.stbl_step(m, dirty_tok, None) >= 0
                assert lib.stbl_state_load(m, saved_bytes, len(saved_bytes)) == 0
                assert lib.stbl_pos(m) == 7

                cur2 = tok
                for step_i in range(4):
                    lg2 = (ctypes.c_float * VOCAB)()
                    nxt2 = lib.stbl_step(m, cur2, lg2)
                    assert nxt2 == ref_toks[step_i], f"session reload token mismatch at step {step_i}: {nxt2} vs {ref_toks[step_i]}"
                    assert bytes(lg2) == ref_logits[step_i], f"session reload logits NOT bit-identical at step {step_i}"
                    cur2 = nxt2
                print(f"[PASS] C API (libstbl-vulkan.so from CWD={os.getcwd()}): dladdr shaders, model_type gate, cache warm, and STBLSES2 session save/load BIT-IDENTICAL ({ref_toks})!")
            finally:
                lib.stbl_close(m)
        finally:
            os.chdir(old_cwd)
            if old_dspark is None:
                os.environ.pop("STBL_DSPARK", None)
            else:
                os.environ["STBL_DSPARK"] = old_dspark
            if old_meta is None:
                os.environ.pop("STBL_VK_META_DIR", None)
            else:
                os.environ["STBL_VK_META_DIR"] = old_meta
            if old_spv is None:
                os.environ.pop("STBL_VK_SPV_DIR", None)
            else:
                os.environ["STBL_VK_SPV_DIR"] = old_spv
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
