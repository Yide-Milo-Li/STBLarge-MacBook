# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""NemoChonk-Nano's RMSNorm kernels (models/mistral_large5/kernels_mtp.cu: the trunk's latent norm and the MTP draft head's norms)
on the GPU, no model loaded, against a CPU torch form of the official fork's vllm_c ops (csrc/layernorm_kernels.cu):
  rms_norm:           out = bf16(x r w), x the BF16 input, r = rsqrt(sum x^2 / D + eps), x r w in fp32 (one rounding);
  fused_add_rms_norm: s = bf16(x + residual), the new residual s, out = the same norm of s.
- bitwise, counted: the residual s (each sum an exact fp32 op, then rounded); a call of n rows against n calls of one row (a row's
  output does not depend on the others: drafts on and off give the same rows); the output row stride (ldo);
- counted within the reduction order: the outputs, against the CPU form. The sum of squares is added in another order on the CPU
  (and by cub in the fork), so r can differ in its last fp32 bit and the rounded output by one BF16 step in a few places: at most
  one step, and in at most 1 in 1,000 values;
- the Inductor form (rin 0: inputs and sums not rounded first), as above.
usage: test_mistral_mtp.py   (seconds, under 1 GB of GPU memory)"""
import ctypes
import os

import torch

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstbl.so"))
P, I, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
dev = "cuda"
bad = 0
torch.manual_seed(0)
EPS = 1e-5


def p(t):
    return P(t.data_ptr()) if t is not None else None


def bf(x):
    return x.bfloat16().float()


def rmsn(x, w, D, n, ldo=None, ldx=None, rin=1):
    ldo, ldx = ldo or D, ldx or D
    out = torch.full((n, ldo), float("nan"), device=dev)
    lib.stbl_ml5_rmsn(p(out), I(ldo), p(x), I(ldx), p(w), Fl(EPS), I(D), I(n), I(rin), None)
    torch.cuda.synchronize()
    return out


def add_rmsn(a, b, c, w, D, n, rin=1):
    out, res = torch.full((n, D), float("nan"), device=dev), torch.full((n, D), float("nan"), device=dev)
    lib.stbl_ml5_add_rmsn(p(out), p(res), p(a), p(b), p(c), p(w), Fl(EPS), I(D), I(n), I(rin), None)
    torch.cuda.synchronize()
    return out, res


def ref_norm(s, w):  # the vllm_c ops' arithmetic on the CPU in fp32: s the (rounded) input
    s, w = s.cpu(), w.cpu()
    var = (s * s).sum(-1, keepdim=True) / s.shape[-1]
    r = torch.rsqrt(var + EPS)
    return bf(s * r * w)


def check_exact(name, got, want):
    global bad
    d = (got.cpu() != want.cpu()).sum().item()
    bad += d
    print(f"{name}: {d} of {want.numel()} differ")


def check_norm(name, got, want):
    """At most one BF16 step apart, in at most 1 in 1,000 values (the sum of squares' order)."""
    global bad
    got, want = got.cpu(), want.cpu()
    diff = got != want
    d = diff.sum().item()
    steps = 0
    if d:
        gi = got.bfloat16().view(torch.int16).int()
        wi = want.bfloat16().view(torch.int16).int()
        steps = (gi - wi).abs()[diff].max().item()
    ok = steps <= 1 and d <= max(2, want.numel() // 1000)
    bad += 0 if ok else max(d, 1)
    print(f"{name}: {d} of {want.numel()} differ (at most {steps} BF16 step){'' if ok else '  FAIL'}")


for D, n in ((768, 8), (3072, 8), (3072, 1), (768, 3)):
    w = bf(1 + 0.3 * torch.randn(D, device=dev))
    x = torch.randn(n, D, device=dev) * 2.5  # not BF16 values: the kernel rounds them first (rin 1)
    x[0, :5] = torch.tensor([1e-3, -7.5, 0.0, 33.0, -0.0])
    # rms_norm
    out = rmsn(x, w, D, n)
    check_norm(f"rmsn D {D} n {n} vs vllm_c rms_norm", out, ref_norm(bf(x), w))
    rows = torch.cat([rmsn(x[j:j + 1].contiguous(), w, D, 1) for j in range(n)])
    check_exact(f"rmsn D {D}: {n} rows in one call vs one at a time", out, rows)
    # the output row stride (the MTP head's [norm_e(e); norm_h(h)] rows) and an input stride
    wide = torch.cat([x, x], 1).contiguous()
    o2 = rmsn(wide, w, D, n, ldo=2 * D, ldx=2 * D)
    check_exact(f"rmsn D {D}: strides ldo = ldx = 2 D vs dense", o2[:, :D], out)
    check_exact(f"rmsn D {D}: strides leave the other half alone", o2[:, D:].isnan().float(), torch.ones(n, D))
    # fused_add_rms_norm: residual bf16(a + b), and the three-term form bf16(bf16(a + b) + c)
    a, b, c = bf(torch.randn(n, D, device=dev)), bf(torch.randn(n, D, device=dev) * 4), bf(torch.randn(n, D, device=dev))
    o, r = add_rmsn(a, b, None, w, D, n)
    s = bf(a.cpu() + b.cpu())
    check_exact(f"add_rmsn D {D} n {n}: residual bf16(a + b)", r, s)
    check_norm(f"add_rmsn D {D} n {n} vs vllm_c fused_add_rms_norm", o, ref_norm(s, w))
    o, r = add_rmsn(a, b, c, w, D, n)
    s3 = bf(bf(a.cpu() + b.cpu()) + c.cpu())
    check_exact(f"add_rmsn D {D} n {n}: residual bf16(bf16(a + b) + c)", r, s3)
    check_norm(f"add_rmsn D {D} n {n} (3 terms) vs two fused adds", o, ref_norm(s3, w))
    rows = torch.cat([add_rmsn(a[j:j + 1].contiguous(), b[j:j + 1].contiguous(), c[j:j + 1].contiguous(), w, D, 1)[0] for j in range(n)])
    check_exact(f"add_rmsn D {D}: {n} rows in one call vs one at a time", o, rows)
    # the Inductor form (STBL_ML5_MTP_INDUCTOR, a check): nothing rounded before the norm
    check_norm(f"rmsn D {D} n {n} rin 0 vs Inductor's form", rmsn(x, w, D, n, rin=0), ref_norm(x, w))
    o, r = add_rmsn(x, b, c, w, D, n, rin=0)
    s0 = x.cpu() + b.cpu() + c.cpu()
    check_exact(f"add_rmsn D {D} n {n} rin 0: the fp32 sum", r, s0)
    check_norm(f"add_rmsn D {D} n {n} rin 0 vs Inductor's form", o, ref_norm(s0, w))

print("errors:", bad)
if bad == 0:
    print("every counted check passes")
raise SystemExit(1 if bad else 0)
