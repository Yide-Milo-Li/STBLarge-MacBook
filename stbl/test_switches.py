"""The switches users set (switches.py): the new names and the earlier ones reach the engine library as the same variables, a new
name wins over an earlier one with a line, a saved state's fingerprint does not see which was used, and the commands apply them
before the engine opens. No GPU, no weights, no library. usage: test_switches.py"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session_files  # noqa: E402
import switches  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILED.append(name)


def applied(**env):
    """(what the library sees: the environment less the users' names, the lines said); applying again must change nothing."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        switches.apply(env)
        once = dict(env)
        said = err.getvalue()
        switches.apply(env)
    if env != once or err.getvalue() != said:
        return "not the same when applied again", said
    return {k: v for k, v in env.items() if k not in switches.USERS}, said


def same(new, old, says=None):
    got, said = applied(**new)
    want = applied(**old)[0]
    ok = got == want and (said == "" if says is None else says in said and said.count("\n") == 1)
    check(f"{new} = {old}" + (" with a line" if says else ""), ok, f"{got}; {said.strip()!r}")


same({}, {})
same({"STBL_DRAFT": "0"}, {"STBL_DSPARK": "0"})
same({"STBL_DRAFT": "1"}, {"STBL_DSPARK": "1"})
same({"STBL_DRAFT": ""}, {})
same({"STBL_DRAFT": "0", "STBL_DSPARK": "0"}, {"STBL_DSPARK": "0"})
same({"STBL_DRAFT": "0", "STBL_DSPARK": "1"}, {"STBL_DSPARK": "0"}, "STBL_DSPARK=1 does not count")
same({"STBL_OTHER": "1"}, {"STBL_OTHER": "1"})
V1, V0 = ({"STBL_VISION": v, "STBL_HY_IMAGES": v, "STBL_GLM_IMAGES": v} for v in "10")  # (STBL_VISION itself: DeepSeek-V4.1's)
same({"STBL_VISION": "1"}, V1)
same({"STBL_VISION": "0"}, V0)
same({"STBL_VISION": "auto"}, {"STBL_VISION": "auto"})
same({"STBL_HY_IMAGES": "1"}, {"STBL_HY_IMAGES": "1"})
same({"STBL_VISION": "0", "STBL_GLM_IMAGES": "1"}, V0, "STBL_GLM_IMAGES=1 does not count")
t = switches.told("STBL_DSPARK: x has no draft head")
check("the load's error for a model without a draft head", t == "STBL_DRAFT: x has no draft head: set STBL_DRAFT=0 to run it without one", t)


def fp(**env):
    keep, session_files.content_id = session_files.content_id, lambda ck, f: "id"
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            switches.apply(env)
        return session_files.fingerprint(HERE, env)[0]
    finally:
        session_files.content_id = keep


check("a saved state's fingerprint: either name", fp(STBL_DRAFT="0") == fp(STBL_DSPARK="0") != fp()
      and fp(STBL_VISION="1") == fp(STBL_HY_IMAGES="1"), "")


# the commands apply them before anything else: each stopped at its first parse
def main_env(main, argv, **env):
    keep_env, keep_argv = dict(os.environ), sys.argv
    os.environ.update(env)
    sys.argv = argv
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            main()
    except SystemExit:
        pass
    finally:
        got = dict(os.environ)
        os.environ.clear()
        os.environ.update(keep_env)
        sys.argv = keep_argv
    return got


import cli  # noqa: E402
import run  # noqa: E402
import serve  # noqa: E402
for name, main, argv in (("stblarge run", cli.main, ["stblarge", "run", "--help"]), ("stblarge serve", cli.main, ["stblarge", "serve", "--help"]),
                         ("run.py", run.main, ["run.py", "--help"]), ("serve.py", serve.main, ["serve.py", "--help"])):
    check(f"{name} applies them", main_env(main, argv, STBL_DRAFT="0").get("STBL_DSPARK") == "0")

print(f"test_switches: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
