"""Estimate Qwen4 Metal allocations from checkpoint headers and the converted expert store."""
import json
import math
from pathlib import Path

from capacity_probe import WIDTH


def weight_bytes(root):
    # decode_weights.cpp streams embedding and n-gram rows. Routed experts
    # live only in the slot pool. The MTP head uses the main lm_head.
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if not isinstance(index, dict):
        raise ValueError("invalid safetensors weight_map")
    shards = {}
    for name, file in index.items():
        if name.startswith(("model.language_model.", "mtp.")) or name == "lm_head.weight":
            if ".mlp.experts." not in name and ".ple_embedding." not in name and not name.endswith(".embed_tokens.weight"):
                shards.setdefault(file, []).append(name)
    sizes = [0, 0]
    for file, names in shards.items():
        if Path(file).name != file:
            raise ValueError("invalid shard name in weight_map")
        with (root / file).open("rb") as shard:
            length = int.from_bytes(shard.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(f"invalid safetensors header size in {file}")
            header = json.loads(shard.read(length))
        for name in names:
            tensor = header[name]
            shape = tensor["shape"]
            if tensor["dtype"] != "BF16" or not shape or not all(type(n) is int and n > 0 for n in shape):
                raise ValueError(f"invalid resident BF16 tensor {name}")
            # LayerResidentOffsets pads the shared gate to four rows.
            rows = 4 if name.endswith(".shared_expert_gate.weight") else 1
            sizes[name.startswith("mtp.")] += 2 * math.prod(shape) * rows
    if not all(sizes) or "lm_head.weight" not in index:
        raise ValueError("missing main, head or MTP weights")
    return sizes


def read_model(checkpoint):
    root = Path(checkpoint)
    config = json.loads((root / "config.json").read_text())
    c = config["text_config"]
    for key in ("num_hidden_layers", "num_experts", "num_experts_per_tok", "vocab_size", "hidden_size", "hc_count",
                "moe_intermediate_size", "num_key_value_heads", "head_dim", "indexer_head_dim", "indexer_n_heads",
                "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "mtp_num_hidden_layers"):
        if type(c[key]) is not int or not 0 < c[key] < 2**31:
            raise ValueError(f"invalid {key}")
    layers, experts = c["num_hidden_layers"], c["num_experts"]
    types = c["layer_types"][:layers]
    if (config["model_type"] != "qwen4_moe" or c["mtp_num_hidden_layers"] != 1 or
            len(types) != layers or set(types) - {"full_attention", "linear_attention"} or
            c["indexer_compress_ratio"] != 4 or c["linear_value_head_dim"] != c["linear_key_head_dim"] or
            c["num_experts_per_tok"] > experts or (layers + 1) * experts >= 2**31):
        raise ValueError("expected Qwen4 MoE with one MTP layer and valid attention and expert dimensions")

    store = Path(str(root) + ".f11")
    rows = [line.split() for line in (store / "f11.manifest").read_text().splitlines() if line.strip()]
    slots = [row[1:] for row in rows if row[0] == "expert_bytes"]
    if (not rows or rows[0] != ["stbl-f11", "1"] or rows[-1] != ["end"] or
            [row[1:] for row in rows if row[0] == "experts"] != [[str(experts)]] or
            [row[1] for row in rows if row[0] == "layer" and len(row) == 5] != list(map(str, range(layers + 1))) or
            not any(len(row) == 5 and row[0] == "pattern" and row[2].startswith("mtp.") and
                    row[3:] == ["from", str(layers)] for row in rows) or len(slots) != 1 or len(slots[0]) != 1):
        raise ValueError("F11 manifest does not describe the main and MTP groups")
    slot = int(slots[0][0])
    if slot <= 0 or slot % 4096:
        raise ValueError("expected a positive, aligned F11 expert_bytes")
    main, draft = weight_bytes(root)
    return dict(layers=layers, experts=experts, top_k=c["num_experts_per_tok"], vocab=c["vocab_size"],
                qsa_layers=types.count("full_attention"), slot_bytes=slot, exception_bytes=(store / "exc.bin").stat().st_size,
                main_weights=main, mtp_weights=draft), c


def budget(model, mtp, prefetch):
    # Match ExpertStream::open and ExpertCache::create. Columns can route
    # to the same expert. The two leases cover adjacent main layers.
    k, experts = model["top_k"], model["experts"]
    lease = min(WIDTH * k, experts)
    pinned = 2 * lease + mtp * k
    return dict(forward_width=WIDTH, main_leases=2, slots_per_lease=lease, main_pins=2 * lease, mtp_pins=mtp * k,
                minimum_without_prefetch=pinned, minimum_with_prefetch=pinned + k,
                prefetch_slots=prefetch * k, minimum_slots=pinned + prefetch * k,
                main_slots=model["layers"] * experts, mtp_slots=mtp * experts,
                total_slots=(model["layers"] + mtp) * experts)


def estimate(model, c, context, slots, mtp, prefetch):
    """Selected buffer sizes in bytes. Scratch and driver allocations are outside this subtotal."""
    def align(n):
        return (n + 15) & ~15

    def qsa(n):
        # qsa_state_layout keeps K/V, four index rows and the pooled keys.
        row = c["num_key_value_heads"] * c["head_dim"] * 2
        index = c["indexer_head_dim"] * 2
        return 2 * align(n * row) + align(4 * (c["indexer_n_heads"] + 1) * index) + align((n // 4 + 1) * index)

    hidden, streams = c["hidden_size"], c["hc_count"]
    dim, values = c["linear_key_head_dim"], c["linear_num_value_heads"]
    channels = (2 * c["linear_num_key_heads"] + values) * dim
    gdn = align(3 * channels * 2) + align(values * dim * dim * 4)
    guard = align(max(hidden, c["moe_intermediate_size"]) // 8 + 8)
    # MtpDecoder gives the seventh projection six extra positions and
    # uses a one-layer decoder layout, including its unused PLE ring.
    ring = align(10 * streams * hidden * 2)
    parts = dict(shared_slots=slots * model["slot_bytes"], shared_exceptions=model["exception_bytes"] + guard,
                 main_weights=model["main_weights"], mtp_weights=mtp * model["mtp_weights"],
                 main_qsa=model["qsa_layers"] * qsa(context), mtp_qsa=mtp * qsa(context + WIDTH - 2),
                 main_gdn=(model["layers"] - model["qsa_layers"]) * gdn, ple_rings=(1 + mtp) * ring,
                 mtp_carry=mtp * streams * hidden * 2, logits=align(model["vocab"] * WIDTH * 2) + mtp * model["vocab"] * 2,
                 prefetch_scores=prefetch * (model["layers"] - 1) * align(model["experts"] * WIDTH * 2))
    return {**parts, "subtotal": sum(parts.values())}
