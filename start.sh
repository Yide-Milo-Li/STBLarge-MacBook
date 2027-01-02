# start.sh SCRIPT LOG: runs SCRIPT of the scratch branch detached and awake, output to LOG in the suite folder. SCRIPTS and REPO_GIT are set.
D="$HOME/STBLarge-Evidence/kv-suite5-ce3e5427-u43vy9l9.noindex"; C="$HOME/STBLarge-Evidence/native10.noindex/src"
test -e "$D/$2" && { echo "$2 exists"; exit 1; }
git -C "$C" show "$SCRIPTS:$1" > "$D/pfo_$1" || exit 1
SCRIPT="$D/pfo_$1" LOG="$D/$2" python3 -B -c '
import os, subprocess as sp
p = sp.Popen(["caffeinate", "-i", "-m", "-s", "bash", os.environ["SCRIPT"]], stdin=sp.DEVNULL, stdout=open(os.environ["LOG"], "x"), stderr=sp.STDOUT, start_new_session=True)
print("STARTED", p.pid)'
