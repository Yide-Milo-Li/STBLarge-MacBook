# Window 19: what a decode would save without a wait for the CPU after each layer (kernels only, no checkpoint), and where the ten seconds of opening the model go.
export PYTHONDONTWRITEBYTECODE=1
CHAIN=95c5fd5a; E="$HOME/STBLarge-Evidence"; D="$E/kv-suite5-ce3e5427-u43vy9l9.noindex"; H="$E/r3chain.noindex"; B="$E/r3base.noindex"; C="$E/native10.noindex/src"
(
cd "$D" || exit; date -u; test -e "$H" && { echo "r3chain exists"; exit; }; while pgrep -f "pfo_w18\.sh" > /dev/null; do sleep 10; done
U="$(git -C "$REPO_GIT" remote get-url origin)"; git -C "$C" fetch -q "$U" perf/metal-chain && git -C "$C" cat-file -e "$CHAIN^{commit}" || { echo "fetch failed"; exit; }
mkdir -p "$H/src" "$H/scripts" "$H/out"; git -C "$C" archive $CHAIN | tar -x -C "$H/src"; git -C "$C" archive $SCRIPTS | tar -x -C "$H/scripts"
for i in 1 2; do make -C "$H/src/stbl/metal/engine" bench-chain CHAIN_JSON="$H/out/chain-$i.json" > "$H/out/chain-$i.txt" 2>&1; echo "CHAIN $i exit $?"; grep -v "^c++\|^clang\|^make\|^xcrun\|^mkdir" "$H/out/chain-$i.txt" | cut -c1-240 | tail -90; sleep 20; done
LIB="$B/src/stbl/libstbl-metal-qwen4.dylib"; S="$H/scripts"; export CKPT="$HOME/models/Qwen4-35B-A3B" STBL_METAL_ROOT="$B/src/stbl"
o() { python3 -B "$S/open_try.py" "$LIB" "$CKPT" "$@" 2>> "$H/out/open.err" || tail -3 "$H/out/open.err"; }
free() { python3 -B "$S/free.py" > /dev/null; }
free; o cold 0 1; o again 0 1; o again 0 0; o again 256 1; o again 256 0; free; o cold 0 1
OPEN_SAMPLE="$H/out/open.sample" o sampled 0 1; grep -v "^ *$" "$H/out/open.sample" | sed -n '/Call graph/,/Total number/p' | cut -c1-170 | head -130
tail -25 "$H/out/open.err" | cut -c1-200; echo "DONE $(date -u)"
) 2>&1 | sed -l -E "s|$HOME|~|g; s#//[^/@ ]*@#//#g"
