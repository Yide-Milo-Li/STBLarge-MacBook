"""STBL_F12_RES: the copies in stbl/models/hy_v4_flash/res_copy.cu and res_copy_pf.cu (HyResRecipe, the recipe the factory makes
with the switch on) must be their originals line for line but for two kinds of change: the names of the copied functions
(NAMES), and the products with linear_gate, q_b_proj and o_proj, gemv_n(m, W.<gate|q_b|o>, y, x, n, true), made by
hy_gemv(m, W.<...>, y, x, n) (GEMV; it takes the wv12 form); besides, CK is HY_RES_CK in the copies (CK: the same check and
exception, its std::string built in res_io.cpp, out of model.cu), and HyResRecipe::pf_front's second line is HOOK (STBL_PF_XBATCH_MASK
bit 4, stbl/hy4_xbatch.cu: with it off the line returns nothing and the copy runs as it is; its first line, STBL_PF_FAST=4's, is the
original's first). With the switch off the originals run, their text untouched.
Prints the first difference and exits 1; exits 0 when every copy is in step.
  check_res_copy.py [REPO]"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
D = "stbl/models/hy_v4_flash"
NAMES = [("hy_attn_pre", "hy_res_attn_pre"), ("hy_attn_post", "hy_res_attn_post"), ("hy_attention_at", "hy_res_attention_at"),
         ("hy_guess_check", "hy_res_guess_check"), ("hy_guess_front", "hy_res_guess_front"), ("HyRecipe::", "HyResRecipe::")]
GEMV = re.compile(r"\bgemv_n\(m, (W\.(?:gate|q_b|o)), ([^()]*), true\)")
HOOK = "    if (stbl_pf_xbatch_attn() && hy_res_pf_front_xb(m, p, il, j0, sn)) return;  // STBL_PF_XBATCH_MASK bit 4 (stbl/hy4_xbatch.cu)"
CK = re.compile(r"\bCK\(")  # CK -> HY_RES_CK (models/hy_v4_flash/res_io.h: the same check and exception, its string built in res_io.cpp)
# (original file, its first line, copy file, the copy's first line, the GEMV changes in it)
PAIRS = [("attn_mla.cu", "void hy_attn_pre(", "res_copy.cu", "void hy_res_attn_pre(", 3),
         ("attn_mla.cu", "void hy_attn_post(", "res_copy.cu", "void hy_res_attn_post(", 1),
         ("attn_mla.cu", "void hy_attention_at(", "res_copy.cu", "void hy_res_attention_at(", 0),
         ("recipe.cu", "void HyRecipe::front(", "res_copy.cu", "void HyResRecipe::front(", 0),
         ("recipe.cu", "void hy_guess_check(", "res_copy.cu", "void hy_res_guess_check(", 0),
         ("recipe.cu", "void hy_guess_front(", "res_copy.cu", "void hy_res_guess_front(", 0),
         ("recipe.cu", "void HyRecipe::guess_front(", "res_copy.cu", "void HyResRecipe::guess_front(", 0),
         ("prefill.cu", "void HyRecipe::pf_front(", "res_copy_pf.cu", "void HyResRecipe::pf_front(", 0)]


def body(path, head):
    s = open(f"{root}/{D}/{path}").read().split("\n")
    hits = [k for k, l in enumerate(s) if l.startswith(head)]
    if len(hits) != 1:
        sys.exit(f"{path}: {len(hits)} lines start with {head!r} (want 1)")
    i = hits[0]
    if s[i].rstrip().endswith("}"):  # a one-line function
        return s[i:i + 1]
    j = next(k for k in range(i, len(s)) if s[k] == "}")
    return s[i:j + 1]


def expected(lines):
    out, n = [], 0
    for l in lines:
        for a, b in NAMES:
            l = l.replace(a, b)
        l, k = GEMV.subn(r"hy_gemv(m, \1, \2)", l)
        l = CK.sub("HY_RES_CK(", l)
        out.append(l)
        n += k
    return out, n


bad = 0
for of, oh, cf, ch, ng in PAIRS:
    want, n = expected(body(of, oh))
    got = body(cf, ch)
    if ch == "void HyResRecipe::pf_front(":
        if got[2:3] != [HOOK]:
            print(f"{ch}: its second line is not the STBL_PF_XBATCH hook")
            bad = 1
        got = got[:2] + got[3:]
    if n != ng:
        print(f"{oh}: {n} products with linear_gate / q_b_proj / o_proj (want {ng})")
        bad = 1
    for k, (a, b) in enumerate(zip(want, got)):
        if a != b:
            print(f"{ch} differs from {oh} at line {k + 1} of the function:\n  expected: {a}\n  copy:     {b}")
            bad = 1
            break
    else:
        if len(want) != len(got):
            print(f"{ch} has {len(got)} lines, {oh} {len(want)}")
            bad = 1
        else:
            print(f"{ch.split('(')[0][5:]} = {oh.split('(')[0][5:]} but for the names and {ng} hy_gemv ({len(want)} lines)")
sys.exit(bad)
