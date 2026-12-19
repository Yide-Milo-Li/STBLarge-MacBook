"""Build a two-layer Qwen4 store and change one unconverted source word per negative case."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weights"))
import fixture


def build(root, binary, tools):
    root.mkdir()
    config = {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 2, "num_experts": 2, "num_experts_per_tok": 1,
                              "mtp_num_hidden_layers": 1}}
    hashes = {"layer_multipliers": [3, 5, 7], "ngram_heads_offsets": range(0, 256, 16),
              "ngram_heads_vocab_sizes": [16] * 16}
    tensors = []
    inventory = subprocess.check_output([binary], text=True)
    for line in inventory.splitlines():
        name, dtype, *dims = line.split()
        shape = tuple(map(int, dims))
        if dtype == "I64":
            data = np.array(hashes[name.split(".")[-1]], dtype="<i8")
        else:
            data = np.full(shape, 0x3f00 + len(tensors), dtype="<u2")
        assert data.shape == shape
        tensors.append((name, data, dtype))
        if name.startswith("model.language_model.layers.0.mlp.experts."):
            tensors.append((name.replace("model.language_model.", "mtp."), data, dtype))
    shard = "tiny.safetensors"
    fixture.write_safetensors_shard(root / shard, tensors)
    index = {"weight_map": {name: shard for name, _, _ in tensors}}
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    for result in fixture.run_converters(tools, root):
        if result.returncode:
            raise RuntimeError(result.stderr)


def main():
    binary, tools = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "ckpt"
        build(root, binary, tools)
        subprocess.run([binary, root, "clean"], check=True)
        headers = fixture.parse_safetensors_headers(root)
        for suffix, replacement, field in [
            ("ngram_heads_offsets", struct.pack("<q", 241), "hash"),
            ("ngram_heads_vocab_sizes", struct.pack("<q", 0), "hash"),
            ("lm_head.weight", struct.pack("<H", 0x7fc1), "nonfinite"),
            ("lm_head.weight", struct.pack("<H", 0xff80), "nonfinite"),
        ]:
            shard, _, _, start, size = next(v for k, v in headers.items() if k.endswith(suffix))
            with (root / shard).open("r+b") as f:
                offset = start + size - len(replacement)
                f.seek(offset)
                original = f.read(len(replacement))
                f.seek(offset)
                f.write(replacement)
                f.flush()
                subprocess.run([binary, root, field], check=True)
                f.seek(offset)
                f.write(original)
        # Change both expert copies so either deterministic sample must reject the store.
        shard, _, shape, start, size = headers["model.language_model.layers.0.mlp.experts.gate_up_proj"]
        with (root / shard).open("r+b") as f:
            for expert in range(shape[0]):
                f.seek(start + expert * (size // shape[0]))
                f.write(struct.pack("<H", 0x4000))
        subprocess.run([binary, root, "verify"], check=True)
    print("PASS sample verification, hash bounds, nonfinite weights and failed publication")


if __name__ == "__main__":
    main()
