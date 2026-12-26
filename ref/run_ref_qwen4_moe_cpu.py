"""Capture Qwen4 MoE predictions, routing decisions and selected attention positions on CPU.

For check 1 of CONTRIBUTING.md, --tokens 256 --mode batch writes official.npz and --tokens 256 --mode serial
official2.npz: the same prompt in one forward and token by token."""

import argparse
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as model_api
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."


class MappedRows(torch.nn.Module):
    """Keep the 128 shards separate. The official module computes every row ID."""

    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16), persistent=False)

    def forward(self, ids):
        rows = self.parts[0].shape[0]
        if ids.min() < 0 or ids.max() >= len(self.parts) * rows:
            raise IndexError("n-gram row outside checkpoint")
        out = torch.empty((*ids.shape, self.parts[0].shape[1]), dtype=torch.bfloat16)
        shards = ids // rows
        for i in shards.unique().tolist():
            mask = shards == i
            out[mask] = self.parts[i][ids[mask] % rows]
        return out


@contextmanager
def checkpoint_reader(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    # One mapping per shard keeps the virtual address space proportional to the checkpoint.
    with ExitStack() as stack:
        shards = {}

        def tensor(key):
            name = index[key]
            if name not in shards:
                handle = safe_open(str(root / name), framework="pt", device="cpu", backend="mmap")
                shards[name] = stack.enter_context(handle)
            return shards[name].get_tensor(key)

        yield tensor


def build(config, tensor):
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = model_api.Qwen4MoeForCausalLM(config)
    model.eval()
    for name, module in model.named_modules():
        if isinstance(module, model_api.Qwen4MoeTextNGramEmbedding):
            key = name.replace("model.", "model.language_model.", 1) + ".ngram_embedding."
            parts = [tensor(f"{key}shard_{i}.weight") for i in range(config.split_ngram_parts)]
            shape = module.ngram_embedding.weight.shape
            if any(p.dtype != torch.bfloat16 or p.shape != parts[0].shape for p in parts) or (
                len(parts) * parts[0].shape[0], parts[0].shape[1]
            ) != tuple(shape):
                raise ValueError("unexpected n-gram shard dimensions")
            module.ngram_embedding = MappedRows(parts)
    # Nonpersistent RoPE buffers have no checkpoint entries. Construct them on CPU.
    model.model.rotary_emb = model_api.Qwen4MoeTextRotaryEmbedding(config)
    state = {}
    for name, target in model.state_dict().items():
        key = name.replace("model.", "model.language_model.", 1)
        value = tensor(key)
        expected = torch.bfloat16 if target.is_floating_point() else target.dtype
        if value.shape != target.shape or value.dtype != expected:
            raise ValueError(f"unexpected shape or dtype for {key}")
        state[name] = value
    # assign preserves the memory mappings. Copying into fresh tensors materializes all experts.
    model.load_state_dict(state, strict=True, assign=True)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("uninitialized model state")
    return model


@torch.inference_mode()
def capture(model, prompt, count=8, mode="batch", stop=()):
    """At most count greedy tokens after prompt, up to one in stop, as stbl/run.py ends a reply."""
    cfg = model.config
    cache = DynamicCache(config=cfg)
    streams, routes, logits, ids = [], [], [], []
    router_logits, selected = [], []
    hooks = []
    if not prompt or count < 1 or mode not in ("batch", "serial", "boundary"):
        raise ValueError("expected a prompt, positive prediction count and known capture mode")

    def forward(tokens):
        x = torch.tensor([tokens], dtype=torch.long)
        return model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1)

    start = 0
    if mode == "boundary":
        # At budget + group_size the indexer must drop a complete group for the first time.
        length = cfg.indexer_budget + cfg.indexer_compress_ratio
        prompt = (prompt * ((length + len(prompt) - 1) // len(prompt)))[:length]
        start = cfg.indexer_budget - 1
        forward(prompt[:start])
    chunks = [prompt] if mode == "batch" else [[token] for token in prompt[start:]]

    def layer_hook(module, inputs, output):
        streams.append(output[0].reshape(-1, cfg.hc_count, cfg.hidden_size).float().clone())

    def route_hook(module, inputs, output):
        router_logits.append(output[0].reshape(-1, cfg.num_experts).float().clone())
        routes.append(output[2].reshape(-1, cfg.num_experts_per_tok).int().clone())

    def index_hook(module, inputs, output):
        selected.append(output.squeeze(0).int().clone())

    qsa = []
    try:
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.register_forward_hook(layer_hook))
            hooks.append(layer.mlp.gate.register_forward_hook(route_hook))
            if hasattr(layer, "self_attn"):
                qsa.append(i)
                hooks.append(layer.self_attn.indexer.register_forward_hook(index_hook))
        for chunk in chunks[:-1]:
            forward(chunk)
        for i in range(count):
            result = forward(chunks[-1] if i == 0 else ids[-1:])
            row = result.logits[0, -1].float()
            if not torch.isfinite(row).all():
                raise ValueError("nonfinite reference logits")
            ids.append(row.argmax().item())
            logits.append(row)
            if ids[-1] in stop:
                break
            if len(ids) % 16 == 0:
                print(f"{len(ids)} of {count} tokens", file=sys.stderr, flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    count = len(ids)

    def ordered(records, layers=cfg.num_hidden_layers):
        if not layers or len(records) != layers * (len(chunks) + count - 1):
            raise ValueError("missing layer records")
        values = torch.cat([torch.stack(records[i:i + layers], 1) for i in range(0, len(records), layers)])
        if len(values) != len(prompt) - start + count - 1:
            raise ValueError("missing positions")
        if values.is_floating_point() and not torch.isfinite(values).all():
            raise ValueError("nonfinite layer records")
        return values.numpy()

    return dict(prompt_ids=np.array(prompt), ids=np.array(ids), logits=torch.stack(logits).numpy(),
                mode=mode, positions=np.arange(start, len(prompt) + count - 1, dtype=np.int64),
                router_logits=ordered(router_logits), qsa_layers=np.array(qsa),
                selected_indices=ordered(selected, len(qsa)),
                streams=ordered(streams), routes=ordered(routes), torch_version=str(torch.__version__),
                transformers_version=transformers.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=("batch", "serial", "boundary"), default="batch",
                        help="Use one prompt forward, one per token, or capture the first indexer eviction.")
    parser.add_argument("--tokens", type=int, default=8,
                        help="Greedy tokens to predict, up to an end token. A boundary capture has one.")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.out.exists():
        parser.error("output exists")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stbl"))
    from run import Tok, model_registry

    root = str(args.ckpt)
    config = Qwen4MoeConfig.from_pretrained(root, local_files_only=True).text_config
    tok = Tok(root)
    prompt = model_registry.Format(root).encode_ids([{"role": "user", "content": PROMPT}], "chat", tok)
    with checkpoint_reader(args.ckpt) as tensor:
        result = capture(build(config, tensor), prompt, count=1 if args.mode == "boundary" else args.tokens, mode=args.mode,
                         stop=tok.eos_ids)
    with args.out.open("xb") as f:
        np.savez(f, **result)
    print("greedy ids", result["ids"].tolist())


if __name__ == "__main__":
    main()
