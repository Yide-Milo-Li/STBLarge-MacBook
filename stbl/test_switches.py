"""The switches users set (switches.py): the new names and the earlier ones reach the engine library as the same variables, a new
name wins over an earlier one with a line, a saved state's fingerprint does not see which was used, and the commands apply them
before the engine opens. No GPU, no weights, no library. usage: test_switches.py"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cli  # noqa: E402
import model_registry  # noqa: E402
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
same({"STBL_ENGINE_RESERVE_GIB": "2.5"}, {"STBL_CACHE_RESERVE_GIB": "2.5"})
same({"STBL_ENGINE_RESERVE_GIB": "2.5", "STBL_CACHE_RESERVE_GIB": "8"}, {"STBL_CACHE_RESERVE_GIB": "2.5"}, "STBL_CACHE_RESERVE_GIB=8 does not count")
V1, V0 = ({"STBL_VISION": v, "STBL_HY_IMAGES": v, "STBL_GLM_IMAGES": v} for v in "10")  # (STBL_VISION itself: DeepSeek-V4.1's)
same({"STBL_VISION": "1"}, V1)
same({"STBL_VISION": "0"}, V0)
same({"STBL_VISION": "auto"}, {"STBL_VISION": "auto"})
same({"STBL_HY_IMAGES": "1"}, {"STBL_HY_IMAGES": "1"})
same({"STBL_VISION": "0", "STBL_GLM_IMAGES": "1"}, V0, "STBL_GLM_IMAGES=1 does not count")
OFF = {k: "0" for k in ("STBL_ENT", "STBL_F12", "STBL_F11", "STBL_F12_RES", "STBL_F11_RES")}
same({"STBL_CONVERT": "0"}, OFF)
same({"STBL_CONVERT": "1"}, {})
same({"STBL_CONVERT": "1", "STBL_F11": "/x/copy.f11"}, {"STBL_F11": "/x/copy.f11"})
same({"STBL_CONVERT": "0", "STBL_F11": "/x/copy.f11"}, OFF, "STBL_F11=/x/copy.f11 does not count")
same({"STBL_CONVERT": "1", "STBL_ENT": "0"}, {"STBL_ENT": ""}, "STBL_ENT=0 does not count")
same({"STBL_F12": "0"}, {"STBL_F12": "0"})
sw = {x for v in model_registry.MODELS.values() for y in v.get("variants", [v]) for s in y.get("convert", []) for x in cli._switches(s)}
check("STBL_CONVERT=0 turns off every copy a model.json lists", all(any(x in switches.COPIES for x in cli._switches(s)) for v in
      model_registry.MODELS.values() for y in v.get("variants", [v]) for s in y.get("convert", [])), f"{sorted(sw)}")
def stops(**env):
    try:
        return applied(**env)
    except SystemExit as e:
        return str(e)


for k, good, wrong, want in (("STBL_DRAFT", "01", ("false", "2"), "0 or 1"), ("STBL_CONVERT", "01", ("/x/copy", "on"), "0 or 1"),
                             ("STBL_VISION", ("0", "1", "auto"), ("2", "off"), "0 or 1 or auto"),
                             ("STBL_GLOBAL_RESERVE_GIB", ("0", "2.5"), ("x", "-1", "nan", "inf"), "a number of GiB, 0 or more"),
                             ("STBL_ENGINE_RESERVE_GIB", ("0", "2.5"), ("8G", "-1"), "a number of GiB, 0 or more")):
    check(f"{k}: its values pass", all(isinstance(stops(**{k: v}), tuple) for v in good), f"{list(good)}")
    got = [stops(**{k: v}) for v in wrong]
    check(f"{k}: another value stops the command", got == [f"stblarge: {k}={v}: give it {want}" for v in wrong], got[0])
for k, v in (("STBL_DSPARK", "false"), ("STBL_F11", "/x/copy"), ("STBL_HY_IMAGES", "2"), ("STBL_CACHE_HEADROOM_GIB", "x"), ("STBL_CACHE_RESERVE_GIB", "8G")):
    check(f"{k}={v}, an earlier name: as before", applied(**{k: v}) == ({k: v}, ""))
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


import run  # noqa: E402
import serve  # noqa: E402
for name, main, argv in (("stblarge run", cli.main, ["stblarge", "run", "--help"]), ("stblarge serve", cli.main, ["stblarge", "serve", "--help"]),
                         ("run.py", run.main, ["run.py", "--help"]), ("serve.py", serve.main, ["serve.py", "--help"])):
    check(f"{name} applies them", main_env(main, argv, STBL_DRAFT="0").get("STBL_DSPARK") == "0")

print(f"test_switches: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
