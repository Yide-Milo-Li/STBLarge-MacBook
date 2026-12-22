# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
# Drives Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project,
# Apache License 2.0): its own Pixtral modules are imported and run, nothing of them is rewritten here;
# this file is distributed under AGPL-3.0 with the rest of the repository.
"""Reference dumps of NemoChonk-Nano's vision tower, by the official fork's own modules.

Runs in the fork's environment (its venv, a GPU): builds vllm/model_executor/models/pixtral.py's VisionTransformer, the
pre_mm_projector_norm RMSNorm, PatchMerger and VisionLanguageAdapter exactly as MistralLarge5ForConditionalGeneration
(vllm/models/mistral/mistral_large5/nvidia/model.py) configures them from params.json (vllm's adapt_config_dict: the adapter's
GELU approximate "tanh", pre_mm_projector_norm's eps = the text config's rms_norm_eps), in BF16 on the GPU, with the serving
settings the fork uses for this model: compilation off, custom ops on (RMSNorm and SiluAndMul as vllm_c ops: the IR op priority
the worker sets), the encoder attention backend TORCH_SDPA (the recipe's --mm-encoder-attn-backend) unless --backend says
otherwise. Loads only the vision tensors (about 3.3 GB). Then runs PixtralForConditionalGeneration._process_image_input (the
fork's function, on these modules) on random pixel tensors and records every stage by forward hooks:

  patch     the patch embedding (ln_pre's input)          [P][2048]
  ln_pre    ln_pre's output                               [P][2048]
  layer.i   TransformerBlock i's output, i < 30           [P][2048]
  prenorm   pre_mm_projector_norm's output                [P][2048]
  merger    PatchMerger's output                          [T][2048]
  gelu      VisionLanguageAdapter.gelu's output           [T][3072]
  out       the adapter's output (the image features)     [T][3072]

Each image's pixels are BF16 [3][H][W] (H, W multiples of 28), uniform in [0, 1) normalized by the processor's CLIP mean and
std, seeded per image. Output: one .npz a run, keys "<image>.pixels" (BF16 bits) and "<image>.<stage>" (BF16 bits), plus
"images" (the names, "WxH"). --pack: all the images in one _process_image_input call (the fork packs them into one sequence:
its batch-packing variation), else one call an image.

  run_ref_nemochonk_vision.py MODEL_DIR OUT.npz [--sizes 28x28,56x84,...] [--backend TORCH_SDPA|FLASH_ATTN] [--pack] [--seed N]
"""
import argparse
import json
import os
import types

import numpy as np
import torch

MEAN = (0.48145466, 0.4578275, 0.40821073)  # mistral_common's image encoder (CLIP's)
STD = (0.26862954, 0.26130258, 0.27577711)


def pixels(w, h, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((3, h, w), generator=g, dtype=torch.float32)
    m = torch.tensor(MEAN).view(3, 1, 1)
    s = torch.tensor(STD).view(3, 1, 1)
    return ((x - m) / s).to(torch.bfloat16)


def bits(t):
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--sizes", default="28x28,56x84,84x56,224x168,448x448,1540x1540")
    ap.add_argument("--backend", default="TORCH_SDPA")
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    os.environ.setdefault("VLLM_PLUGINS", "")
    from safetensors import safe_open
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.transformers_utils.configs.mistral import adapt_config_dict
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    import vllm.model_executor.models.vision as vision_mod

    params = json.load(open(os.path.join(a.model, "params.json")))
    cfg = adapt_config_dict(dict(params), {})
    eps_text = cfg.text_config.rms_norm_eps
    gelu_tanh = bool(getattr(cfg.vision_config, "projector_gelu_tanh_approximate", False))
    backend = AttentionBackendEnum[a.backend]
    # MMEncoderAttention's backend: the --mm-encoder-attn-backend override as the serve's multimodal config would give it
    from vllm.config import MultiModalConfig
    mm_cfg = MultiModalConfig(mm_encoder_attn_backend=backend)
    vision_mod.get_multimodal_config = lambda: mm_cfg
    import vllm.model_executor.layers.attention.mm_encoder_attention as mmea
    mmea.get_multimodal_config = lambda: mm_cfg

    vc = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE, custom_ops=["all"]))
    with set_current_vllm_config(vc):
        init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="tcp://127.0.0.1:29541",
                                     backend="gloo")
        initialize_model_parallel(1, 1)
        vc.kernel_config.ir_op_priority.set_default()  # as vllm/v1/worker/worker_base.py does
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.models.pixtral import (PatchMerger, PixtralForConditionalGeneration, VisionEncoderArgs,
                                                        VisionLanguageAdapter, VisionTransformer)
        import dataclasses
        names = {f.name for f in dataclasses.fields(VisionEncoderArgs)}
        args = VisionEncoderArgs(**{k: v for k, v in cfg.vision_config.to_dict().items() if k in names})
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            # PixtralForConditionalGeneration.__init__'s tower part, then MistralLarge5ForConditionalGeneration's two settings
            ve = VisionTransformer(args, prefix="vision_encoder")
            pre = RMSNorm(args.hidden_size, eps=1e-5)
            pm = PatchMerger(vision_encoder_dim=args.hidden_size, spatial_merge_size=args.spatial_merge_size, use_mlp_bias=False)
            ad = VisionLanguageAdapter(args, dim=cfg.text_config.hidden_size)
        ad.gelu.approximate = "tanh" if gelu_tanh else "none"
        pre.variance_epsilon = eps_text
        print(f"args {args}\npre_mm_projector_norm eps {pre.variance_epsilon}, adapter GELU {ad.gelu.approximate}, "
              f"attention backend {ve.attn_backend}, rms_norm priority {vc.kernel_config.ir_op_priority.rms_norm}", flush=True)

        # the vision tensors only (the fork's weight names after its hf_to_vllm_mapper; q / k / v and w1 / w3 stacked as its
        # QKVParallelLinear / MergedColumnParallelLinear weight loaders stack them)
        idx = json.load(open(os.path.join(a.model, "consolidated.safetensors.index.json")))["weight_map"]
        want = [k for k in idx if k.startswith(("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."))]
        W = {}
        for shard in sorted({idx[k] for k in want}):
            with safe_open(os.path.join(a.model, shard), "pt") as f:
                for k in want:
                    if idx[k] == shard:
                        W[k] = f.get_tensor(k)
        used = set()

        def take(k):
            used.add(k)
            return W[k].to("cuda")

        with torch.no_grad():
            ve.patch_conv.weight.copy_(take("vision_encoder.patch_conv.weight"))
            ve.ln_pre.weight.copy_(take("vision_encoder.ln_pre.weight"))
            for i, L in enumerate(ve.transformer.layers):
                p = f"vision_encoder.transformer.layers.{i}."
                L.attention.qkv_proj.weight.copy_(torch.cat([take(p + "attention.wq.weight"), take(p + "attention.wk.weight"),
                                                             take(p + "attention.wv.weight")]))
                L.attention.o_proj.weight.copy_(take(p + "attention.wo.weight"))
                L.feed_forward.gate_up_proj.weight.copy_(torch.cat([take(p + "feed_forward.w1.weight"),
                                                                    take(p + "feed_forward.w3.weight")]))
                L.feed_forward.down_proj.weight.copy_(take(p + "feed_forward.w2.weight"))
                L.attention_norm.weight.copy_(take(p + "attention_norm.weight"))
                L.ffn_norm.weight.copy_(take(p + "ffn_norm.weight"))
            pre.weight.copy_(take("pre_mm_projector_norm.weight"))
            pm.merging_layer.weight.copy_(take("patch_merger.merging_layer.weight"))
            ad.w_in.weight.copy_(take("vision_language_adapter.w_in.weight"))
            ad.w_out.weight.copy_(take("vision_language_adapter.w_out.weight"))
        left = set(W) - used
        if left:
            raise SystemExit(f"vision tensors not loaded: {sorted(left)}")
        del W

        rec = {}

        def hook(name, pre_hook=False):
            def f(mod, inp, out=None):
                t = inp[0] if pre_hook else out
                rec.setdefault(name, []).append((t[0] if t.dim() == 3 else t).detach().clone())  # the encoder's (1, P, D) batch
            return f

        ve.ln_pre.register_forward_pre_hook(hook("patch", True))
        ve.ln_pre.register_forward_hook(hook("ln_pre"))
        # TransformerBlock is wrapped by support_torch_compile, whose __call__ does not run module hooks: block i's output is block
        # i + 1's attention_norm input, the last block's pre_mm_projector_norm's input (torch.split / torch.cat move no values)
        nl = len(ve.transformer.layers)
        for i in range(1, nl):
            ve.transformer.layers[i].attention_norm.register_forward_pre_hook(hook(f"layer.{i - 1}", True))
        pre.register_forward_pre_hook(hook(f"layer.{nl - 1}", True))
        pre.register_forward_hook(hook("prenorm"))
        pm.register_forward_hook(hook("merger"))
        ad.gelu.register_forward_hook(hook("gelu"))
        ad.register_forward_hook(hook("out"))
        me = types.SimpleNamespace(vision_encoder=ve, pre_mm_projector_norm=pre, patch_merger=pm, vision_language_adapter=ad,
                                   vision_args=args)

        sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
        imgs = [pixels(w, h, a.seed + i) for i, (w, h) in enumerate(sizes)]
        out = {"images": np.array([f"{w}x{h}" for w, h in sizes])}
        stages = ["patch", "ln_pre"] + [f"layer.{i}" for i in range(len(ve.transformer.layers))] + ["prenorm", "merger", "gelu", "out"]
        with torch.no_grad():
            calls = [list(range(len(imgs)))] if a.pack else [[i] for i in range(len(imgs))]
            for ids in calls:
                rec.clear()
                PixtralForConditionalGeneration._process_image_input(me, {"images": [imgs[i].cuda() for i in ids]})
                torch.cuda.synchronize()
                P = [(sizes[i][1] // 14) * (sizes[i][0] // 14) for i in ids]
                for st in stages:
                    (t,) = rec[st]
                    per = [p // 4 for p in P] if st in ("merger", "gelu", "out") else P
                    for i, part in zip(ids, torch.split(t, per)):
                        w, h = sizes[i]
                        out[f"{w}x{h}.{st}"] = bits(part)
                for i in ids:
                    w, h = sizes[i]
                    out[f"{w}x{h}.pixels"] = bits(imgs[i])
                    print(f"image {w}x{h}: {P[ids.index(i)]} patches, out {out[f'{w}x{h}.out'].shape}", flush=True)
        np.savez(a.out, **out)
        print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
