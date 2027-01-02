# Window 18: where a prompt's GPU time goes since the tiles of sixteen positions, and what a warm expert cache is worth for the first message. Code of PR 39, nothing new.
export PYTHONDONTWRITEBYTECODE=1
CODE=522d1b1f39de3fa09f22c31e5e592f13ceecdf9b
E="$HOME/STBLarge-Evidence"; D="$E/kv-suite5-ce3e5427-u43vy9l9.noindex"; H="$E/r3base.noindex"; C="$E/native10.noindex/src"
(
cd "$D" || exit; date -u; test -e "$H" && { echo "r3base exists"; exit; }
U="$(git -C "$REPO_GIT" remote get-url origin)"; git -C "$C" fetch -q "$U" feat/metal-qwen4 && git -C "$C" cat-file -e "$CODE^{commit}" || { echo "fetch failed"; exit; }
mkdir -p "$H/src" "$H/scripts" "$H/out" "$H/log"; git -C "$C" archive $CODE | tar -x -C "$H/src"; git -C "$C" archive $SCRIPTS | tar -x -C "$H/scripts"
M="$H/src/stbl/metal/engine"; S="$H/scripts"; O="$H/out"; export CKPT="$HOME/models/Qwen4-35B-A3B" STBL_METAL_ROOT="$H/src/stbl"; test -d "$CKPT" || { echo "STOP no checkpoint"; exit; }
make -C "$M" -j8 install > "$H/log/build.log" 2>&1; echo "BUILD $?"; grep -E "error|warning" -A3 "$H/log/build.log" | head -20
make -C "$M" -j8 prefill-trace > "$H/log/trace-build.log" 2>&1; echo "TRACE BUILD $?"
LIB="$H/src/stbl/libstbl-metal-qwen4.dylib"; TRACE="$(find "$H/src/stbl" -name libstbl-prefill-trace.dylib | head -1)"; test -s "$LIB" && test -s "$TRACE" || { echo "STOP no library"; exit; }
IN="$(python3 -B -c 'import native10 as n; print(n.HOME)')"; free() { python3 -B "$S/free.py"; }
free; sleep 45
for x in code prose; do python3 -B "$S/trace_run.py" run "$TRACE" "$CKPT" "$IN/$x.txt" 4096 2935 "$O/$x-trace" 2> "$O/$x.err" || tail -2 "$O/$x.err"; python3 -B "$S/trace_run.py" report "$O/$x-trace"; sleep 30; done
python3 -B "$S/trace_run.py" run "$TRACE" "$CKPT" "$IN/code.txt" 400 2935 "$O/short-trace" 2> "$O/short.err" || tail -2 "$O/short.err"; python3 -B "$S/trace_run.py" report "$O/short-trace"
free; w() { python3 -B "$S/warm_try.py" "$@" 2>> "$O/warm.err" || tail -2 "$O/warm.err"; }
w keys "$LIB" "$CKPT" "$IN/prose.txt" "$O/keys.json"
for r in 1 2; do for n in 57 400; do free > /dev/null; w run "$LIB" "$CKPT" "$IN/code.txt" $n; free > /dev/null; w run "$LIB" "$CKPT" "$IN/code.txt" $n "$O/keys.json"; done; done
pmset -g batt | head -1; pmset -g log | grep "Entering Sleep" | tail -1 | cut -c1-120; echo "DONE $(date -u)"
) 2>&1 | sed -l -E "s|$HOME|~|g; s#//[^/@ ]*@#//#g"
