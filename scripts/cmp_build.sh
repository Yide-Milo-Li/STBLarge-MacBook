#!/usr/bin/env bash
# V0 of the generic-engine migration (S1, S10): build the engine from two trees and compare stbl/libstbl.so without a
# GPU: the host code instruction by instruction and every kernel's SASS.
#
#   scripts/cmp_build.sh build SRC DEST     export SRC into DEST/stbl and run make there (DEST must not exist)
#   scripts/cmp_build.sh cmp DEST_A DEST_B  compare two builds: prints the report, exit 0 when V0 passes, 1 when not
#   scripts/cmp_build.sh SRC_A SRC_B OUT    both builds (OUT/A, OUT/B), then the comparison into OUT/report.txt
#
# SRC: a revision of this repository (git archive of its stbl/), or a directory holding a stbl/ tree (for example one
# split with scripts/split_engine.py --line-directives). STBL_REPO: the repository (default: the one this script is in).
#
# Two builds of the same source are not byte for byte the same: nvcc gives each compile unit's anonymous namespace a
# random id (_GLOBAL__N__<8 hex>_8_model_cu_..., _INTERNAL_<8 hex>_...; in the kernel names, their registration strings
# and the symbols), and
# the linker's order of the .got slots and the .plt stubs moves with it. So V0 passes when
#   - .text has the same size and every instruction is the same once each adrp-based address is replaced by what it
#     points to (a .got slot by its dynamic relocation's target, any other address by symbol + offset; the random ids
#     taken out of the names) and each call of a .plt stub by the function's name: the same code, calling and loading
#     the same things;
#   - the .got holds the same targets (in any order), and .rodata / .data.rel.ro / .data are the same bytes once the
#     random ids are masked;
#   - every kernel's SASS is the same, kernel names compared with the random id taken out.
# The report says when the files, .text or SASS are identical outright, and otherwise what differs and where.
# V0_KERNELS_ONLY=1 (S10: the kernels split into compile units of their own, so the host code and the sections change):
# the host code and the sections are reported, not judged; V0 passes when every kernel is on both sides and its SASS is the
# same, or the same once the addresses of the module's __device__ variables are taken out: those are slots of the
# constant bank c[0x4] whose numbering follows each compile unit's variables, so a kernel passes when its c[0x4] slots map
# one to one (by first use) and every instruction is otherwise the same (the encodings of the instructions with such a
# slot left out).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${STBL_REPO:-$(dirname "$HERE")}
CUDA=${CUDA_HOME:-/usr/local/cuda}
CUOBJDUMP=$(command -v cuobjdump || echo "$CUDA/bin/cuobjdump")

build() {  # SRC DEST
    local src=$1 dest=$2
    if [ -e "$dest" ]; then echo "cmp_build: $dest exists" >&2; return 2; fi
    mkdir -p "$dest"
    if [ -d "$src/stbl" ]; then
        cp -r "$src/stbl" "$dest/"
        rm -f "$dest/stbl/libstbl.so"
        echo "source: directory $src" > "$dest/source.txt"
    else
        git -c safe.directory='*' -C "$REPO" archive "$src" stbl | tar x -C "$dest" || return 2
        echo "source: $(git -c safe.directory='*' -C "$REPO" log -1 --format='%h %s' "$src")" > "$dest/source.txt"
    fi
    local t0=$SECONDS
    make -C "$dest/stbl" > "$dest/build.log" 2>&1
    local rc=$?
    echo "make rc $rc, $((SECONDS - t0)) s" >> "$dest/source.txt"
    cat "$dest/source.txt"
    [ $rc -eq 0 ] || { tail -30 "$dest/build.log"; return 2; }
}

dump() {  # DEST: the pieces the comparison reads
    local d=$1 so=$1/stbl/libstbl.so s
    sha256sum "$so" | cut -d' ' -f1 > "$d/sha256"
    readelf -S -W "$so" > "$d/sections.txt"
    readelf -r -W "$so" > "$d/relocs.txt"
    nm -n --defined-only "$so" > "$d/nm.txt"
    for s in .text .rodata .data.rel.ro .data; do
        objcopy -O binary --only-section=$s "$so" "$d/sec$s.bin"
    done
    objdump -d --no-show-raw-insn "$so" --section=.text > "$d/text.asm"
    "$CUOBJDUMP" -sass "$so" > "$d/sass.txt" 2> "$d/sass.err"
}

cmp_builds() {  # DEST_A DEST_B
    local a=$1 b=$2
    for d in "$a" "$b"; do [ -f "$d/sec.text.bin" ] && [ -f "$d/relocs.txt" ] || dump "$d"; done
    python3 - "$a" "$b" <<'EOF'
import bisect, collections, re, sys
a, b = sys.argv[1:3]
rd = lambda d, f: open(f"{d}/{f}", errors="replace").read()
# (with the length the mangling puts before it, which follows the compile unit's file name: N43_GLOBAL__N__… and N49_…)
# (the name ends in a second id, or in a symbol when the unit defines one outside a namespace: …_kernels_xfast_cu_ik_xs_hw)
RID = re.compile(r"\d*_(?:GLOBAL__N__|INTERNAL_)[0-9a-f]{8}_\d+_\w+?(?:_[0-9a-f]{8}|_cu(?=_)(?!_[0-9a-f]{8}))"
                 r"|tmpxft_[0-9a-f]+_[0-9a-f]+")
RIDB = re.compile(RID.pattern.encode())
unid = lambda s: RID.sub("<id>", s)
import os
kernels_only = os.environ.get("V0_KERNELS_ONLY") == "1"
out, bad = [], False
out.append(f"A: {rd(a, 'source.txt').strip()} | B: {rd(b, 'source.txt').strip()}".replace("\n", ", "))
out.append(f"libstbl.so: {'identical file' if rd(a, 'sha256') == rd(b, 'sha256') else 'files differ'}")


def sections(d):
    s = {}
    for ln in rd(d, "sections.txt").splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)", ln)
        if m:
            s[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16))
    return s


sa, sb = sections(a), sections(b)
diff_sec = [f"{n} {sa.get(n)} / {sb.get(n)}" for n in sorted(set(sa) | set(sb)) if sa.get(n) != sb.get(n)]
out.append("sections (address, size): " + ("all the same" if not diff_sec else "differ: " + "; ".join(diff_sec)))


class Build:
    def __init__(self, d, secs):
        self.d = d
        syms = sorted((int(f[0], 16), unid(f[2].strip())) for f in (ln.split(None, 2) for ln in open(f"{d}/nm.txt"))
                      if len(f) == 3)
        self.addrs, self.names = [x for x, _ in syms], [n for _, n in syms]
        self.funcs = {x for x, n in syms}
        g0, gn = secs.get(".got", (0, 0))
        self.got = {}
        for ln in open(f"{d}/relocs.txt"):
            f = ln.split()
            if len(f) >= 4 and f[2].startswith("R_") and g0 <= int(f[0], 16) < g0 + gn:
                self.got[int(f[0], 16)] = ("rel " + self.sym(int(f[3], 16))) if f[2].endswith("_RELATIVE") \
                    else f[2] + " " + unid(" ".join(f[4:]))
        self.g = (g0, gn)

    def sym(self, ea):
        i = bisect.bisect_right(self.addrs, ea) - 1
        return f"{self.names[i]}+{ea - self.addrs[i]:#x}" if i >= 0 else f"{ea:#x}"

    def insns(self):
        """[(address, instruction)] of .text, adrp-based addresses and .plt calls resolved (aarch64)."""
        res, page = [], {}
        nodest = ("st", "cmp", "cmn", "tst", "b", "cb", "tb", "ret", "br", "prfm", "fcmp", "ccmp", "dmb", "dsb", "isb", "nop")
        for ln in open(f"{self.d}/text.asm"):
            m = re.match(r"\s+([0-9a-f]+):\t(\S+)\s*(.*)$", ln.rstrip("\n"))
            if not m:
                continue
            addr, op, args = int(m.group(1), 16), m.group(2), re.sub(r"\s*<[^>]*>$", "", re.sub(r"\s*//.*$", "", m.group(3))).strip()
            stub = re.match(r"[0-9a-f]+ <(\S+@plt)>$", m.group(3)) if op in ("b", "bl") else None
            if stub:  # the stubs' order moves with the ids: the function's name, not the stub's address
                args = unid(stub.group(1))
            if addr in self.funcs:
                page = {}
            if op in ("bl", "blr"):
                page = {r: v for r, v in page.items() if int(r[1:]) > 18}
            k = re.match(r"(x\d+), ([0-9a-f]+)$", args)
            if op == "adrp" and k:
                page[k.group(1)] = int(k.group(2), 16)
                res.append((addr, f"adrp {k.group(1)}, <page>"))
                continue
            k = re.match(r"(\w+), \[(x\d+)(?:, #(\d+))?\]$", args) if op.startswith(("ldr", "str")) else \
                re.match(r"(\w+), (x\d+), #0x([0-9a-f]+)$", args) if op == "add" else None
            if k and k.group(2) in page:
                ea = page[k.group(2)] + int(k.group(3) or "0", 16 if op == "add" else 10)
                g0, gn = self.g
                tgt = f"got[{self.got.get(ea, '?')}]" if g0 <= ea < g0 + gn else self.sym(ea)
                res.append((addr, f"{op} {k.group(1)}, [{k.group(2)} -> {tgt}]"))
            else:
                res.append((addr, f"{op} {args}"))
            if args and not op.startswith(nodest):
                dst = args.split(",")[0].strip()
                if dst[:1] in "xw" and dst[1:].isdigit():
                    page.pop("x" + dst[1:], None)
        return res


ta, tb = open(f"{a}/sec.text.bin", "rb").read(), open(f"{b}/sec.text.bin", "rb").read()
if ta == tb:
    out.append(f"host .text: {len(ta)} bytes, byte for byte the same")
else:
    nd = sum(x != y for x, y in zip(ta, tb)) + abs(len(ta) - len(tb))
    A, B = Build(a, sa), Build(b, sb)
    ia, ib = A.insns(), B.insns()
    if [p for p, _ in ia] != [p for p, _ in ib]:
        bad = True
        out.append(f"host .text: {len(ta)} / {len(tb)} bytes, {nd} differ; the instructions are not at the same addresses "
                   "(code moved or changed): DIFFER")
    else:
        dif = [(p, i, j) for (p, i), (_, j) in zip(ia, ib) if i != j]
        if dif:
            bad = True
            fn = collections.Counter(A.sym(p).rsplit("+", 1)[0] for p, _, _ in dif)
            out.append(f"host .text: {len(ta)} bytes, {nd} differ; {len(dif)} instructions differ after resolving the "
                       f"addresses, in {len(fn)} functions: DIFFER" + "".join(f"\n    {c} {n}" for n, c in fn.most_common(40))
                       + "".join(f"\n    {p:x}: {i}  |  {j}" for p, i, j in dif[:20]))
        else:
            out.append(f"host .text: {len(ta)} bytes, {nd} bytes differ, all in address operands; with every adrp-based "
                       f"address and .plt call resolved, all {len(ia)} instructions are the same (layout only)")
    ga, gb = collections.Counter(A.got.values()), collections.Counter(B.got.values())
    moved = sum(1 for k in A.got if A.got[k] != B.got.get(k))
    if ga != gb:
        bad = True
        out.append(f".got: the targets differ: {sorted((ga - gb).items())[:10]} / {sorted((gb - ga).items())[:10]}")
    else:
        out.append(f".got: the same {sum(ga.values())} targets, {moved} of them in other slots")
for s in (".rodata", ".data.rel.ro", ".data"):
    xa, xb = open(f"{a}/sec{s}.bin", "rb").read(), open(f"{b}/sec{s}.bin", "rb").read()
    if xa == xb:
        out.append(f"{s}: {len(xa)} bytes, the same")
    elif RIDB.sub(lambda m: b"#" * len(m.group(0)), xa) == RIDB.sub(lambda m: b"#" * len(m.group(0)), xb):
        out.append(f"{s}: {len(xa)} bytes, the same with the per-compile ids masked")
    else:
        bad = True
        out.append(f"{s}: differs beyond the per-compile ids: DIFFER")


def kernels(d, norm):
    """Per kernel its SASS lines (instructions and encodings, /*...*/ first), the spacing collapsed: cuobjdump pads the
    columns to the widest instruction of the cubin, which differs between compile units."""
    k, cur = {}, None
    for ln in rd(d, "sass.txt").splitlines():
        if norm:
            ln = unid(ln)
        m = re.match(r"\s*Function : (\S+)", ln)
        if m:
            cur = m.group(1); k[cur] = []; continue
        ln = " ".join(ln.split())
        if cur and ln.startswith("/*"):
            k[cur].append(ln)
        elif ln.startswith(("Fatbin", "=====", "code for")):  # the next cubin's header: not the last kernel's
            cur = None
    return k


if rd(a, "sass.err").strip() or rd(b, "sass.err").strip():
    out.append("cuobjdump: " + (rd(a, "sass.err") + rd(b, "sass.err")).strip()[:500])
ka, kb = kernels(a, True), kernels(b, True)
only = sorted(set(ka) ^ set(kb))
chg = sorted(n for n in set(ka) & set(kb) if ka[n] != kb[n])
raw_same = kernels(a, False) == kernels(b, False)
out.append(f"SASS: {len(ka)} / {len(kb)} kernels, {len(only)} only on one side, {len(chg)} differ"
           + (" (identical with raw names too)" if raw_same else " (names compared with the per-compile id taken out)")
           + "".join(f"\n    only: {n}" for n in only[:20]) + "".join(f"\n    differs: {n}" for n in chg[:40]))
if kernels_only:  # the host side was reported above; the kernels decide
    bad = False
    if bad_host_note := [ln for ln in out if "DIFFER" in ln]:
        out.append(f"(V0_KERNELS_ONLY: {len(bad_host_note)} host / section line(s) above not judged)")
SLOT = re.compile(r"c\[0x4\]\[(0x[0-9a-f]+|RZ|URZ)\]")  # (slot 0 prints as RZ / URZ)
ENC = re.compile(r"\s*/\* 0x[0-9a-f]{16} \*/")


def slots_out(lines):
    """The SASS with each kernel's c[0x4] slots renumbered by first use; those instructions' encodings dropped."""
    res, m, drop_next = [], {}, False
    for ln in lines:
        if drop_next and re.fullmatch(r"/\* 0x[0-9a-f]{16} \*/", ln):
            res.append("<enc>")
            drop_next = False
            continue
        drop_next = False
        if "c[0x4][" in ln:
            ln = SLOT.sub(lambda g: "c[0x4][s%d]" % m.setdefault("0x0" if g.group(1) in ("RZ", "URZ") else g.group(1), len(m)),
                          ENC.sub("", ln))
            drop_next = True
        res.append(ln)
    return res


chg2 = [n for n in chg if slots_out(ka[n]) != slots_out(kb[n])]
if chg:
    out.append(f"SASS: of the {len(chg)} that differ, {len(chg) - len(chg2)} are the same once their c[0x4] slots (the "
               f"module's __device__ variables' addresses) are mapped one to one; {len(chg2)} still differ"
               + "".join(f"\n    differs: {n}" for n in chg2[:40]))
bad |= bool(only or (chg2 if kernels_only else chg))
out.append("V0 PASS" if not bad else "V0 DIFFER")
print("\n".join(out))
sys.exit(1 if bad else 0)
EOF
}

case "${1:-}" in
    build) [ $# -eq 3 ] || exit 2; build "$2" "$3" ;;
    cmp) [ $# -eq 3 ] || exit 2; cmp_builds "$2" "$3" ;;
    "" | -h | --help) sed -n '2,25p' "$0"; exit 2 ;;
    *) [ $# -eq 3 ] || { sed -n '2,25p' "$0"; exit 2; }
       build "$1" "$3/A" || exit 2
       build "$2" "$3/B" || exit 2
       cmp_builds "$3/A" "$3/B" | tee "$3/report.txt"
       exit "${PIPESTATUS[0]}" ;;
esac
