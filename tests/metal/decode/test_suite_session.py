"""Host test of run_suite_session.py against stand-ins for scripts/bench_suite.py, stbl/run.py and
scripts/compare.py, in a small git checkout of its own: Python and git only, on any host.

Usage: test_suite_session.py --tmp DIR
"""
import argparse
import json
import os
import shutil
import stat
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "run_suite_session.py")
sys.path.insert(0, HERE)
import run_suite_session as suite_session  # noqa: E402

failures = 0
checks = 0

# The stand-in for the suite. Its plan maps a sample to one entry a call: the rate, and optionally
# the generated tokens, an exit status, or "drafts" for a run that does not say it had none.
SUITE = r'''
import json, os, sys
argv = sys.argv[1:]
assert argv[0] == "run"
out, name = argv[1], argv[2]
value = lambda option: argv[argv.index(option) + 1]
plan = json.load(open(os.environ["FAKE_PLAN"]))
state = os.environ["FAKE_PLAN"] + ".calls"
calls = json.load(open(state)) if os.path.exists(state) else []
step = plan[name][sum(1 for c in calls if c["sample"] == name)]
calls.append({"sample": name, "nospec": os.environ.get("SUITE_NOSPEC"), "tokens": value("--tokens"), "lib": value("--lib"),
              "cwd": os.getcwd(), "x": os.environ.get("STBL_X"), "out": os.path.basename(out), "model": value("--model")})
json.dump(calls, open(state, "w"))
if step.get("exit"):
    print("stbl: the stand-in was told to fail")
    sys.exit(step["exit"])
gen = step.get("gen", list(range(100, 100 + int(value("--tokens")))))
json.dump({"name": name, "fed_ids": [[1, 2, 3]], "gen_ids": [gen], "top": "top2", "text": ["文本"]},
          open(f"{out}/{name}.ids.json", "w", encoding="utf-8"), ensure_ascii=False)
if "ending" in step:
    with open(f"{out}/{name}.ids.json", "ab") as f:
        f.write(step["ending"].encode())
stats = {"name": name, "cat": "orig", "lib": value("--lib"), "decode_tok_s": step["rate"], "prefill_tok_s": 20.5, "prefill_tokens": 3,
         "gen_tokens": len(gen), "misses_per_token": 12.5}
if os.environ["SUITE_NOSPEC"] == "1" and not step.get("drafts"):
    stats["nospec"] = True
draft = int(os.environ["SUITE_NOSPEC"] == "0")
assert os.environ["STBL_DSPARK"] == str(draft)
stats.update(tokens_per_pass=1.0, verify_n_hist=[7 - draft, draft] + [0] * 6,
             turns=[dict(passes=7, draft_ms=draft * 1.5, verify_ms=8.0, draft_misses_per_pass=2 * draft)])
json.dump(stats, open(f"{out}/{name}.json", "w"), indent=1)
open(f"{out}/{name}.top.npz", "wb").write(b"logits")
print(f"suite: {name} decode {step['rate']} tok/s over {len(gen) - 1} tokens; prefill 3 tokens 0s (20.5 tok/s)")
'''
# The stand-ins for check 1: a run writes what FAKE_NPZ holds for its call, and the comparison
# calls two files of the same bytes the same tokens.
RUN = r'''
import os, sys
argv = sys.argv[1:]
if os.environ.get("ARRAYS"):
    import numpy as np
    draft = "--spec" in argv
    assert os.environ["STBL_DSPARK"] == str(int(draft))
    n = int(argv[argv.index("--tokens") + 1])
    logits = np.zeros((n, 8), dtype=np.float32)
    if draft and os.environ["ARRAYS"] == "bad":
        logits[-1, -1] = -0.0
    np.savez(argv[0], prompt_ids=[1, 2], ids=np.arange(n), logits=logits, passes=str(draft))
    sys.exit(0)
contents = os.environ["FAKE_NPZ"].split(",")
state = os.environ["FAKE_PLAN"] + ".runs"
n = int(open(state).read()) if os.path.exists(state) else 0
open(state, "w").write(str(n + 1))
if contents[n] == "fail":
    sys.exit("stbl: open failed")
assert argv[argv.index("--prompt") + 1].startswith("Write a short story")
open(argv[0], "w").write(argv[argv.index("--tokens") + 1] + " " + contents[n])
'''
COMPARE = r'''
import sys
if sys.argv[1].endswith(".npz") and open(sys.argv[1], "rb").read(2) == b"PK":
    print("same 8 tokens")
    sys.exit(0)
a, b = (open(p).read() for p in sys.argv[1:3])
print("  step 0: max|dlogit| 0.0000  KL 0.00e+00  ref margin 1.250")
print(f"same {a.split()[0]} tokens; worst max|dlogit| 0.0000, worst KL 0.00e+00" if a == b else "first difference at token 3 (ref margin 0.250); before it worst max|dlogit| 0.0100, worst KL 1.00e-06")
'''


def expect(ok, what):
    global failures, checks
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


def clear(path):
    """Removes what an earlier run left. Git's object files are read-only, and Windows deletes
    no read-only file."""
    def writable(function, target, _):
        os.chmod(target, stat.S_IWRITE)
        function(target)
    if os.path.exists(path):
        shutil.rmtree(path, **({"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}))


def git(root, *args):
    return subprocess.run(["git", "-C", root, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "core.autocrlf=false", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", required=True)
    tmp = os.path.abspath(p.parse_args().tmp)
    clear(tmp)
    root, bench, plan_path = os.path.join(tmp, "checkout"), os.path.join(tmp, "bench"), os.path.join(tmp, "plan.json")
    for d in ("scripts", "stbl"):
        os.makedirs(os.path.join(root, d))
    os.makedirs(os.path.join(bench, "inputs"))
    for name, text in (("scripts/suite.py", SUITE), ("stbl/run.py", RUN), ("scripts/compare.py", COMPARE)):
        with open(os.path.join(root, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    for name in ("alpha", "beta"):
        with open(os.path.join(bench, "inputs", name + ".json"), "w") as f:
            json.dump({"name": name}, f)
    git(root, "init", "-q")
    git(root, "add", "scripts", "stbl")
    git(root, "commit", "-q", "-m", "stand-ins")
    revision = git(root, "rev-parse", "HEAD")
    with open(os.path.join(root, "stbl", "libstbl.so"), "wb") as f:  # untracked, as the installed library is
        f.write(b"library")
    quiet = ["--pause", "0", "--quiet-seconds", "0", "--busy", "(?!)", "--root", root]

    def call(*args, env=None):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("STBL_", "SUITE_"))}
        return subprocess.run([sys.executable, "-B", SCRIPT, *args], capture_output=True, text=True, env={**clean, "FAKE_PLAN": plan_path, **(env or {})})

    def session(plan, name, extra=(), samples=("alpha", "beta"), env=None):
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        if os.path.exists(plan_path + ".calls"):
            os.remove(plan_path + ".calls")
        out = os.path.join(tmp, name)
        done = call("run", "--out", out, "--bench", bench, "--model", os.path.join(tmp, "models", "ckpt"), "--suite", "scripts/suite.py",
                    "--samples", *samples, "--tokens", "8", *quiet, *extra, env=env)
        report = json.load(open(os.path.join(out, "session.json"), encoding="utf-8")) if os.path.exists(os.path.join(out, "session.json")) else None
        calls = json.load(open(plan_path + ".calls")) if os.path.exists(plan_path + ".calls") else []
        return done, report, calls, out

    def refused(done, fragment, what):
        expect(done.returncode == 1 and fragment in done.stderr, f"{what}: expected a refusal naming '{fragment}', got status "
               f"{done.returncode}: {done.stderr.strip()}")

    plan = {"alpha": [{"rate": 20.0}, {"rate": 22.0}], "beta": [{"rate": 30.3}, {"rate": 30.0}]}
    done, report, calls, good = session(plan, "good", ["--set", "STBL_X=" + os.path.join(tmp, "private", "file.bin")], env={"SUITE_CTX": "512"})
    expect(done.returncode == 0, f"the session failed: {done.stderr.strip()}")
    if done.returncode != 0:
        return 1
    expect([(c["sample"], c["out"]) for c in calls] == [("alpha", "run-1"), ("beta", "run-1"), ("beta", "run-2"), ("alpha", "run-2")],
           f"the rounds alternate their order: {calls}")
    first = calls[0]
    expect(first["nospec"] == "1" and first["tokens"] == "8" and first["lib"] == "stbl/libstbl.so" and
           os.path.normcase(os.path.realpath(first["cwd"])) == os.path.normcase(os.path.realpath(root)) and
           first["x"] == os.path.join(tmp, "private", "file.bin") and os.path.isabs(first["model"]), f"what a run was given: {first}")
    expect(report["environment"]["revision"] == revision and report["environment"]["local_changes"] is False, "the revision of the checkout")
    settings = {"STBL_X": "file.bin", "SUITE_CTX": "512", "SUITE_NOSPEC": "1"}
    if sys.platform == "darwin":
        settings["STBL_BACKEND"] = "metal"
    expect(report["label"] == {"drafts": False, "prefill": "blocks of up to eight positions", "cache": "empty at the start of every run", "tokens": 8} and
           report["settings"] == settings, f"the label and the settings: {report['settings']}")
    text = json.dumps(report)  # the setting's directory, the model's and the checkout's
    expect("private" not in text and "models" not in text and "checkout" not in text, "the report names a directory of this machine")
    expect([(r["round"], r["order"], r["sample"]) for r in report["runs"]] == [(1, 0, "alpha"), (1, 1, "beta"), (2, 2, "beta"), (2, 3, "alpha")] and
           all(len(r[k]) == 64 for r in report["runs"] for k in ("stats_sha256", "ids_sha256", "tokens_sha256")), "the runs are recorded in order")
    s = report["summary"]
    expect(s["samples"]["alpha"] == {"decode_tok_s": [20.0, 22.0], "mean": 21.0, "spread": 2.0, "spread_percent": 9.52, "gen_tokens": [8, 8],
                                     "misses_per_token": [12.5, 12.5], "same_tokens": True}, f"a sample's summary: {s['samples']['alpha']}")
    expect(s["samples"]["beta"]["decode_tok_s"] == [30.3, 30.0] and s["samples"]["beta"]["spread"] == 0.3 and s["round_mean_tok_s"] == [25.15, 26.0] and s["mean_tok_s"] == 25.575 and
           s["noise_percent"] == 9.52 and s["same_tokens"] is True, f"the session's summary: {s}")
    expect("alpha: 20.00, 22.00 tok/s, spread 9.52%, same tokens" in done.stdout and "no drafts" in done.stdout, "the summary is printed")
    done = call("check", good)
    expect(done.returncode == 0 and "CUDA parity alpha: pending" in done.stdout and "check 1: not in this session" in done.stdout and
           "4 runs at " + revision in done.stdout, f"a session checks, and names what is pending: {done.stdout} {done.stderr}")

    def tampered(change, fragment, what, source=good):
        copy = os.path.join(tmp, "tampered")
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(source, copy)
        path = os.path.join(copy, "session.json")
        value = json.load(open(path, encoding="utf-8"))
        change(value, copy)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f)
        refused(call("check", copy), fragment, what)

    def rewrite(directory, name, change):
        path = os.path.join(directory, name)
        value = json.load(open(path, encoding="utf-8"))
        change(value)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f)

    tampered(lambda v, d: v["runs"][0].update(decode_tok_s=25.0), "is not what its files hold: decode_tok_s", "a rate that the run's file does not hold")
    tampered(lambda v, d: rewrite(d, "run-2/beta.json", lambda x: x.update(decode_tok_s=40.0)), "is not what its files hold", "a run's file changed")
    tampered(lambda v, d: rewrite(d, "run-1/alpha.ids.json", lambda x: x["gen_ids"][0].__setitem__(2, 7)), "is not what its files hold: ids_sha256",
             "a run's tokens changed")
    tampered(lambda v, d: os.remove(os.path.join(d, "run-1", "beta.ids.json")), "no beta.json and beta.ids.json in run-1", "a run's file missing")
    tampered(lambda v, d: v["runs"].reverse(), "alternating order", "the runs in another order")
    tampered(lambda v, d: v["runs"].pop(), "alternating order", "a run left out")

    def same_order_twice(v, d):  # both rounds forward, numbered as they now stand
        v["runs"][2], v["runs"][3] = v["runs"][3], v["runs"][2]
        for at, r in enumerate(v["runs"]):
            r["order"] = at
    tampered(same_order_twice, "alternating order", "two rounds in the same order")
    tampered(lambda v, d: v["runs"][0].update(order=3), "alternating order", "a run numbered out of its place")
    tampered(lambda v, d: v["label"].update(drafts=True), "label", "a label that claims drafts")
    tampered(lambda v, d: v["settings"].pop("SUITE_NOSPEC"), "label", "settings without SUITE_NOSPEC")
    tampered(lambda v, d: v["summary"]["samples"]["alpha"].update(spread_percent=1.0), "summary is not what the runs give", "a smaller spread")
    tampered(lambda v, d: v["summary"].update(mean_tok_s=30.0), "summary is not what the runs give", "another mean")
    tampered(lambda v, d: v.update(schema="other"), "not a suite session report", "another schema")
    tampered(lambda v, d: v.update(library="elsewhere/libstbl.so"), "not a run of this library", "another library")

    def with_drafts(v, d):  # the file and its record agree, and neither says the run had no drafts
        rewrite(d, "run-1/alpha.json", lambda x: x.pop("nospec"))
        v["runs"][0].update(json.loads(call_read(d)))
    call_read = lambda d: subprocess.run(  # noqa: E731
        [sys.executable, "-B", "-c", "import json, sys; sys.path.insert(0, sys.argv[1]); import run_suite_session as s; "
         "print(json.dumps(s.read_run(sys.argv[2], 'alpha')))", HERE, os.path.join(d, "run-1")], capture_output=True, text=True, check=True).stdout
    tampered(with_drafts, "not a run of this library without drafts", "a run that had drafts")

    # A session recorded while the library fed a prompt one position at a time still checks and is archived.
    old = os.path.join(tmp, "old-label")
    shutil.copytree(good, old)
    def as_recorded(v):  # its schema had no check, mode or state of its own
        v["label"].update(prefill="one position a forward")
        for k in ("check", "paired", "state_sha256"):
            v.pop(k, None)
        v["schema_version"] = 1
    rewrite(old, "session.json", as_recorded)
    done = call("archive", old, os.path.join(tmp, "old-label-archive"))
    expect(done.returncode == 0 and "one position a forward" in done.stdout, f"a session with the label of an older library: {done.stderr}")
    tampered(lambda v, d: v["label"].update(prefill="whole layers"), "label", "a prefill the library never had")

    # A copy with other line ends gives the same hashes, whichever this host wrote.
    for ends in (b"\n", b"\r\n"):
        copy = os.path.join(tmp, "ends-%d" % len(ends))
        shutil.copytree(good, copy)
        for name in ("run-1/alpha.json", "run-2/alpha.json", "run-1/beta.json", "run-2/beta.json"):
            with open(os.path.join(copy, name), "rb") as f:
                data = f.read()
            expect(data.count(b"\n") > 5, "the stand-in's report is on one line")
            with open(os.path.join(copy, name), "wb") as f:
                f.write(data.replace(b"\r\n", b"\n").replace(b"\n", ends))
        expect(call("check", copy).returncode == 0, f"a checkout with {ends!r} line ends fails the check")

    # Rounds that give different tokens, a failed run, a run with drafts.
    done, report, calls, out = session({"alpha": [{"rate": 20.0}, {"rate": 21.0, "gen": [100, 101, 9, 103]}], "beta": plan["beta"]}, "tokens")
    refused(done, "different tokens", "rounds with different tokens")
    expect(report is not None and report["summary"]["samples"]["alpha"]["same_tokens"] is False and report["summary"]["samples"]["beta"]["same_tokens"] and
           "DIFFERENT tokens" in done.stdout, "the report of rounds with different tokens")
    refused(call("check", out), "different tokens", "the check of rounds with different tokens")
    done, report, calls, out = session({"alpha": [{"rate": 20.0}], "beta": [{"rate": 30.0, "exit": 3}]}, "failed")
    refused(done, "the run of beta in round 1 failed: stbl: the stand-in was told to fail", "a failed run")
    expect(report is not None and [r["exit"] for r in report["runs"]] == [0, 3] and "summary" not in report and len(calls) == 2,
           "a failed run ends the session and stays in its report")
    refused(call("check", out), "alternating order", "the check of a session that ended early")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump({"alpha": plan["alpha"], "beta": [{"exit": 3}, *plan["beta"]]}, f)
    resumed = call("run", "--resume", "--out", out, "--model", os.path.join(tmp, "models", "ckpt"),
                   "--bench", bench, "--suite", "scripts/suite.py", "--samples", "alpha", "beta", "--tokens", "8", *quiet)
    expect(resumed.returncode == 0 and [c["sample"] for c in json.load(open(plan_path + ".calls"))] ==
           ["alpha", "beta", "beta", "beta", "alpha"] and call("check", out).returncode == 0,
           f"short resume repeated a completed run or failed: {resumed.stderr}")
    done, report, calls, out = session({"alpha": [{"rate": 20.0, "drafts": True}], "beta": plan["beta"]}, "drafts")
    refused(done, "ran with drafts", "a run that does not say it had no drafts")

    # What a session is not started with.
    refused(session(plan, "good")[0], "already holds a session", "a second session in one directory")
    refused(session(plan, "r1", ["--rounds", "1"])[0], "two rounds", "one round")
    refused(session(plan, "r2", ["--set", "PATH=/x"])[0], "--set takes", "a setting that is not the engine's or the suite's")
    refused(session(plan, "r3", ["--set", "SUITE_NOSPEC=0"])[0], "SUITE_NOSPEC stays 1", "drafts asked for")
    refused(session(plan, "r4", env={"SUITE_WARM": "keys.json"})[0], "no SUITE_WARM", "a warmed cache asked for")
    refused(session(plan, "r5", samples=("alpha", "gamma"))[0], "no inputs/gamma.json", "a sample that was not built")
    refused(session(plan, "r6", ["--lib", "stbl/libother.so"])[0], "no engine library at stbl/libother.so", "a library that is not there")
    refused(session(plan, "r7", ["--lib", os.path.join(tmp, "libstbl.so")])[0], "outside the checkout", "a library outside the checkout")
    expect(not os.path.exists(plan_path + ".calls"), "a refused session ran the suite")
    with open(os.path.join(root, "stbl", "run.py"), "a", encoding="utf-8", newline="\n") as f:
        f.write("# changed\n")
    refused(session(plan, "r8")[0], "local changes", "a checkout with local changes")
    done, report, calls, out = session(plan, "changes", ["--allow-changes"])
    expect(done.returncode == 0 and report["environment"]["local_changes"] is True, "local changes allowed by the option are recorded")
    git(root, "checkout", "-q", "--", "stbl/run.py")
    outside = os.path.join(tmp, "outside")
    shutil.copytree(root, outside, ignore=shutil.ignore_patterns(".git"))
    done = call("run", "--out", os.path.join(tmp, "r9"), "--bench", bench, "--model", "ckpt", "--suite", "scripts/suite.py", "--samples", "alpha",
                "--tokens", "8", *quiet[:-1], outside, env={"GIT_CEILING_DIRECTORIES": tmp})
    refused(done, "not a git checkout", "a directory that is no checkout")

    # Another measurement on the machine: the session waits, then ends, unless told to go on.
    # A host without ps (Windows) cannot see other processes, and the session then never waits.
    marker = f"suite-session-test-sleeper-{os.getpid()}-end"
    sleeper = subprocess.Popen([sys.executable, "-c", "import sys, time; time.sleep(120)", marker])
    try:
        if suite_session.busy(marker):
            done, report, calls, out = session(plan, "busy", ["--busy", marker])
            refused(done, "the machine is not quiet after 0.0 s", "a busy machine")
            expect(calls == [] and report is None, "the suite ran on a busy machine, or the session left a report")
            done, report, calls, out = session(plan, "busy", ["--busy", marker, "--allow-busy"])
            expect(done.returncode == 0 and all(marker in " ".join(r["busy"]) for r in report["runs"]), "a busy machine, allowed and recorded")
        else:
            print("no ps on this host: the busy-machine cases are skipped")
    finally:
        sleeper.kill()
        sleeper.wait()

    # Battery power, which no test host can be put on: the state the script reads is replaced.
    real = suite_session.environment
    suite_session.environment = lambda: {**real(), "power": "battery"}
    try:
        args = argparse.Namespace(root=root, allow_battery=False, allow_changes=False)
        try:
            suite_session.host(args)
            expect(False, "a session on battery power was started")
        except suite_session.Refused as e:
            expect("battery" in str(e), "a session on battery power")
        args.allow_battery = True
        expect(suite_session.host(args)["power"] == "battery", "battery power, allowed and recorded")
    finally:
        suite_session.environment = real

    # The comparison of two runs' tokens over several turns.
    ours = {"fed_ids": [[1, 2], [9]], "gen_ids": [[5, 6, 7], [8, 9, 10, 11]]}
    same = suite_session.compare_ids(ours, json.loads(json.dumps(ours)))
    later = suite_session.compare_ids(ours, {"fed_ids": ours["fed_ids"], "gen_ids": [[5, 6, 7], [8, 9, 0, 11]]})
    fewer = suite_session.compare_ids(ours, {"fed_ids": [[1, 2]], "gen_ids": [[5, 6, 7]]})
    expect(same == {"state": "same", "tokens": 7}, f"two turns, the same: {same}")
    expect(later == {"state": "differs", "turn": 1, "token": 2, "same_before": 5, "ours": 10, "cuda": 0}, f"a difference in the second turn: {later}")
    expect(fewer["state"] == "differs" and fewer["turn"] == 1 and fewer["same_before"] == 3, f"a run of fewer turns: {fewer}")
    # The second tool result can differ even if the model gives the same answer.
    other_feed = [[1, 2], [0]]
    changed = suite_session.compare_ids(ours, {**ours, "fed_ids": other_feed})
    expect(changed == {"state": "inputs differ", "turn": 1}, f"changed second prompt: {changed}")
    earlier = suite_session.compare_ids(ours, {"fed_ids": other_feed, "gen_ids": [[5, 0, 7], [8]]})
    expect(earlier["state"] == "differs" and earlier["turn"] == 0 and earlier["token"] == 1,
           "a later prompt cannot hide the first generated difference")

    # CUDA parity: pending, the same, a first difference, other prompts.
    cuda = os.path.join(tmp, "cuda-out")
    os.makedirs(cuda)
    shutil.copyfile(os.path.join(good, "run-1", "alpha.ids.json"), os.path.join(cuda, "alpha.ids.json"))
    done = call("parity", good)
    expect(done.returncode == 0 and "CUDA parity alpha: pending" in done.stdout and "CUDA parity beta: pending" in done.stdout, "parity without a CUDA run")
    done = call("parity", good, "--cuda", cuda)
    result = json.load(open(os.path.join(good, "cuda-parity.json")))
    refused(call("check", good, "--require-cuda"), "beta: pending", "a partial CUDA archive")
    # Reject malformed input before replacing an already verified CUDA result.
    for wrong in ({"fed_ids": []}, {"gen_ids": [[100.0]]}, {"name": "beta"}, {"gen_ids": [[True]]}):
        rewrite(cuda, "alpha.ids.json", lambda x: x.update(wrong))
        refused(call("parity", good, "--cuda", cuda), "invalid CUDA", "bad CUDA IDs")
        shutil.copyfile(os.path.join(good, "run-1", "alpha.ids.json"), os.path.join(cuda, "alpha.ids.json"))
    expect(done.returncode == 0 and result["samples"]["alpha"]["state"] == "same" and result["samples"]["alpha"]["tokens"] == 8 and
           result["samples"]["beta"] == {"state": "pending"} and "alpha: the same 8 tokens" in done.stdout, f"parity with one CUDA file: {result}")
    done = call("check", good)
    expect(done.returncode == 0 and "CUDA parity alpha: the same 8 tokens" in done.stdout and "CUDA parity beta: pending" in done.stdout,
           f"a session with a parity file checks: {done.stderr}")
    shutil.copyfile(os.path.join(good, "run-1", "beta.ids.json"), os.path.join(cuda, "beta.ids.json"))
    expect(call("parity", good, "--cuda", cuda).returncode == 0 and call("check", good, "--require-cuda").returncode == 0,
           "two matching CUDA samples satisfy a strict comparison")
    rewrite(cuda, "alpha.ids.json", lambda x: x["gen_ids"][0].__setitem__(5, 7))
    with open(os.path.join(cuda, "beta.ids.json"), "w") as f:
        json.dump({"fed_ids": [[1, 2, 4]], "gen_ids": [[100]]}, f)
    done = call("parity", good, "--cuda", cuda)
    result = json.load(open(os.path.join(good, "cuda-parity.json")))["samples"]
    refused(call("check", good, "--require-cuda"), "alpha: differs", "different CUDA output")
    expect({k: result["alpha"][k] for k in ("state", "turn", "token", "same_before", "ours", "cuda")} ==
           {"state": "differs", "turn": 0, "token": 5, "same_before": 5, "ours": 105, "cuda": 7} and result["beta"]["state"] == "inputs differ" and
           "first difference at token 5 of turn 0 (ours 105, CUDA 7)" in done.stdout, f"parity with a difference: {result}")
    rewrite(cuda, "alpha.ids.json", lambda x: x["gen_ids"][0].__setitem__(5, 105) or x["gen_ids"][0].pop())
    call("parity", good, "--cuda", cuda)
    result = json.load(open(os.path.join(good, "cuda-parity.json")))["samples"]["alpha"]
    expect(result["state"] == "differs" and result["token"] == 7 and result["ours"] == 107 and result["cuda"] is None, f"a shorter CUDA run: {result}")
    tampered(lambda v, d: rewrite(d, "cuda/alpha.ids.json", lambda x: x["gen_ids"][0].append(107)), "cuda-parity.json is not what the CUDA files give",
             "a CUDA file changed after the comparison")

    # Check 1: the same twice, a difference, a failed run.
    model = os.path.join(tmp, "models", "ckpt")
    done = call("check1", "--out", good, "--model", model, *quiet, env={"FAKE_NPZ": "x,x"})
    record = json.load(open(os.path.join(good, "check1.json")))
    expect(done.returncode == 0 and record["same_tokens"] is True and record["same_bytes"] is True and record["tokens"] == 256 and
           record["compare"][-1].startswith("same 256 tokens") and len(record["runs"]) == 2 and record["environment"]["revision"] == revision and
           "the two files are the same bytes" in done.stdout, f"check 1: {done.stdout} {done.stderr}")
    expect("check 1: same 256 tokens" in call("check", good).stdout, "the session's check reads check 1")
    expect(record["model_metadata_sha256"] == suite_session.model_identity(model), "check 1 checkpoint metadata")
    for field in ("model_metadata_sha256", "config_sha256"):
        tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x.update({field: "0" * 64})),
                 "another checkpoint", f"check 1 with stale {field}")
    refused(call("check1", "--out", good, "--model", "ckpt", *quiet, env={"FAKE_NPZ": "x,x"}), "already holds check 1", "check 1 twice in one directory")
    tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x.update(same_bytes=False)), "same_bytes", "check 1 with another same_bytes")
    tampered(lambda v, d: open(os.path.join(d, "check1-2.npz"), "w").write("256 y"), "check1-2.npz is not the file", "check 1 with another file")
    tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x["runs"].pop()), "not two finished runs", "check 1 with one run")
    tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x.update(same_tokens=False)), "did not give the same tokens twice",
             "check 1 that says its tokens differ")
    tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x["compare"].append("first difference at token 3 (ref margin 0.250)")),
             "did not give the same tokens twice", "check 1 whose comparison found a difference")
    tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x["compare"].__setitem__(-1, x["compare"][-1].replace("same 256", "same 255"))),
             "did not give the same tokens twice", "check 1 over fewer tokens than asked for")
    for name, contents, fragment in (("c1", "x,y", "did not give the same 256 tokens"), ("c2", "x,fail", "run 2 of check 1 failed: stbl: open failed")):
        os.remove(plan_path + ".runs")
        out = os.path.join(tmp, name)
        refused(call("check1", "--out", out, "--model", "ckpt", *quiet, env={"FAKE_NPZ": contents}), fragment, "check 1 " + contents)
        record = json.load(open(os.path.join(out, "check1.json")))
        expect(record["same_tokens"] is False, "a failed check 1 is recorded as failed")
        shutil.copytree(good, os.path.join(tmp, name + "-session"), ignore=shutil.ignore_patterns("check1*"))
        shutil.copyfile(os.path.join(out, "check1.json"), os.path.join(tmp, name + "-session", "check1.json"))
        expect(call("check", os.path.join(tmp, name + "-session")).returncode == 1, "a session with a failed check 1 checks")

    # Keep the evidence needed to check a run without the original checkout.
    dest = os.path.join(tmp, "archive")
    done = call("archive", good, dest)
    kept = sorted(os.path.relpath(os.path.join(d, f), dest).replace(os.sep, "/") for d, _, files in os.walk(dest) for f in files)
    expected = ["check1.json", "cuda-parity.json", "cuda/alpha.ids.json", "cuda/beta.ids.json", "session.json", "session.md"]
    expected += [f"run-{r}/{name}{ext}" for r in (1, 2) for name in ("alpha", "beta") for ext in (".json", ".ids.json", ".top.npz", ".log")]
    expect(done.returncode == 0 and kept == sorted(expected) and "archived 22 files" in done.stdout and "4 runs at " + revision in done.stdout,
           f"the archive: {kept} {done.stderr}")
    refused(call("archive", good, dest), "is not empty", "an archive over another")
    done = call("archive", dest, os.path.join(tmp, "archive-again"))
    expect(done.returncode == 0, f"an archive, which has no check 1 output, archived again: {done.stderr}")

    def not_archived(source, change, fragment, what):
        """The archive leaves out check 1's .npz files, so one that changed must stop it before it copies."""
        copy, target = os.path.join(tmp, "changed-check1"), os.path.join(tmp, "not-archived")
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(source, copy)
        change(copy)
        for args in (("check", copy), ("archive", copy, target)):
            refused(call(*args), fragment, f"{args[0]} of {what}")
        expect(not os.path.exists(target), f"{what} left an archive")

    def other_output(d):
        with open(os.path.join(d, "check1-2.npz"), "w") as f:
            f.write("256 y")
    not_archived(good, other_output, "check1-2.npz is not the file", "a changed check 1 output")

    both = {name: [dict(rate=v) for v in (20, 22, 24, 21)] for name in plan}
    done, paired, calls, out = session(both, "both", ["--compare-drafts"], env={"STBL_DSPARK": "0", "SUITE_NOSPEC": "1", "STBL_CLUSTER_KEY": "test"})
    expect(done.returncode == 0, f"paired session failed: {done.stderr}")
    expect(paired["settings"]["STBL_CLUSTER_KEY"] == "[redacted]", "a private setting was recorded")
    expect([(c["sample"], c["nospec"]) for c in calls] == [
        ("alpha", "1"), ("alpha", "0"), ("beta", "1"), ("beta", "0"),
        ("beta", "0"), ("beta", "1"), ("alpha", "0"), ("alpha", "1")], "paired order")
    expect(paired["summary"]["verified_drafts"] == 4 and paired["summary"]["delta_tok_s"] == 2.5 and
           paired["runs"][1]["draft_ms"] == 1.5 and paired["runs"][1]["draft_misses_per_pass"] == 2, "paired measurements")
    tampered(lambda v, d: v["runs"][1]["mode"].update(STBL_DSPARK="0"), "draft settings", "wrong mode", out)
    tampered(lambda v, d: v["runs"][1].update(verify_ms=1), "verify_ms", "wrong verify time", out)
    tampered(lambda v, d: v["runs"][1].update(drafts=False), "alternating order", "mislabelled draft run", out)
    tampered(lambda v, d: rewrite(d, "run-1-draft/alpha.json", lambda x: x.update(verify_n_hist=[0] * 8)),
             "inconsistent draft counters", "missing passes", out)
    tampered(lambda v, d: rewrite(d, "run-1-draft/alpha.json", lambda x: x.update(tokens_per_pass=2)),
             "wrong tokens per pass", "inconsistent throughput", out)
    # Matching token arrays and LF-normalized hashes are weaker than upstream cmp.
    endings = {name: [dict(rate=20, ending=e) for e in ("\n", "\r\n", "\r\n", "\n")] for name in both}
    refused(session(endings, "line-endings", ["--compare-drafts"])[0], "different ids.json bytes", "JSON byte drift")
    both["alpha"][1]["gen"] = [1] * 8
    refused(session(both, "drift", ["--compare-drafts"])[0], "different tokens", "draft output drift")
    try:
        import numpy as np
    except ImportError:
        print("skipped check 1 array tests (NumPy unavailable)")
    else:
        for case in ("good", "bad"):
            target = out if case == "good" else os.path.join(tmp, "wrong-logits")
            done = call("check1", "--compare-drafts", "--tokens", "8", "--out", target, "--model", model, *quiet,
                        env={"ARRAYS": case})
            if case == "bad":
                refused(done, "full logits", "signed zero changed")
            else:
                expect(done.returncode == 0, f"paired check 1 failed: {done.stderr}")
                tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x.update(same_arrays=False)),
                         "full logits", "check 1 evidence changed", out)
                tampered(lambda v, d: rewrite(d, "check1.json", lambda x: x.update(schema_version=1)),
                         "unpaired report", "downgraded check 1", out)

        def other_logits(d, record=False):
            path = os.path.join(d, "check1-2.npz")
            with np.load(path) as data:
                arrays = dict(data)
            arrays["logits"][-1, -1] = 1
            np.savez(path, **arrays)
            if record:  # the file's hash follows the change, and the arrays' hashes do not
                rewrite(d, "check1.json", lambda x: x["runs"][1].update(npz_sha256=suite_session.sha256_file(path)))
        not_archived(out, other_logits, "check1-2.npz is not the file", "changed logits")
        not_archived(out, lambda d: other_logits(d, record=True), "array hashes disagree", "changed logits under a new file hash")
    copy = os.path.join(tmp, "archive-both")
    done = call("archive", out, copy)
    expect(done.returncode == 0 and os.path.isfile(os.path.join(copy, "run-2-draft", "beta.ids.json")) and
           not any(name.startswith("check1-") for name in os.listdir(copy)), f"paired archive: {done.stderr}")

    if failures:
        print(f"test_suite_session: {failures} of {checks} checks failed", file=sys.stderr)
        return 1
    print(f"PASS test_suite_session: {checks} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
