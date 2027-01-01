"""Command lines parse on every Python the engine supports (3.12 on): each `stblarge ...` line of the README's code blocks and
inline code, a prompt after options (`stblarge run MODEL -n 40 hi`, which some 3.12 releases' argparse.parse_args refuse), and
the model before or after options in run, serve and convert, parsed only: no download, no load. usage: test_cli_args.py"""
import argparse
import contextlib
import io
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:  # (only the parsing runs: a Python without numpy still parses, with an empty stand-in for the commands' imports)
    import numpy  # noqa: F401
except ImportError:
    import types
    sys.modules["numpy"] = types.ModuleType("numpy")
import cli  # noqa: E402

FAILED, CAUGHT_MISSED = [], []


class Parsed(Exception):
    pass


def parsed(argv):
    """argv's namespace as its command's parser gives it, or the SystemExit code of a usage error."""
    keep = {m: getattr(argparse.ArgumentParser, m) for m in ("parse_args", "parse_known_args", "parse_intermixed_args")}
    depth = [0]

    def stop(m):  # the outermost call's result (some releases' parse_intermixed_args call parse_known_args inside)
        def f(self, *a, **k):
            depth[0] += 1
            try:
                r = keep[m](self, *a, **k)
            finally:
                depth[0] -= 1
            if depth[0]:
                return r
            raise Parsed(r)
        return f
    for m in keep:
        setattr(argparse.ArgumentParser, m, stop(m))
    keep_argv, keep_setup = sys.argv, cli.setup
    cli.setup = lambda cmd: None
    sys.argv = ["stblarge", *argv]
    try:
        cli.main()
        return "returned"
    except Parsed as p:
        r = p.args[0]
        return r[0] if isinstance(r, tuple) else r
    except SystemExit as e:
        return f"exit {e.code}"
    finally:
        for m, f in keep.items():
            setattr(argparse.ArgumentParser, m, f)
        sys.argv, cli.setup = keep_argv, keep_setup


def readme_lines():
    text = open(os.path.join(os.path.dirname(HERE), "README.md")).read()
    lines = set()
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, re.S):
        lines |= {ln.strip() for ln in block.splitlines() if ln.strip().startswith("stblarge ")}
    lines |= {x.strip() for x in re.findall(r"`(stblarge [^`]+)`", text)}
    return sorted(x.replace("MODEL", "zai-org/GLM-5.3-Flash").replace("REPO", "zai-org/GLM-5.3-Flash") for x in lines)


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILED.append(name)


def run_checks():
    rows = []
    for ln in readme_lines():
        argv = shlex.split(ln.split(" #")[0])[1:]
        r = parsed(argv)
        rows.append((ln, isinstance(r, argparse.Namespace) or r == "returned"))
    check("README command lines parse", all(ok for _, ok in rows) and len(rows) > 5,
          f"{sum(ok for _, ok in rows)} of {len(rows)}; not parsed: {[ln for ln, ok in rows if not ok]}")
    forms = {("run", "M", "-n", "40", "--state-dir", "/x", "hi"): ("M", ["hi"]),
             ("run", "-n", "40", "M", "hi", "there"): ("M", ["hi", "there"]),
             ("run", "M", "hi", "-n", "40"): ("M", ["hi"]),
             ("run", "M", "--thinking", "hi"): ("M", ["hi"]), ("run", "M", "--think", "hi"): ("M", ["hi"])}
    got = {f: parsed(list(f)) for f in forms}
    check("run: the prompt after options", all(isinstance(g, argparse.Namespace) and (g.model, g.words) == forms[f] for f, g in got.items()),
          f"{ {' '.join(f): (g.model, g.words) if isinstance(g, argparse.Namespace) else g for f, g in got.items()} }")
    on = {x: getattr(parsed(["run", "M", *x, "hi"]), "thinking", None) for x in ((), ("--thinking",), ("--think",))}
    check("run: --thinking, and --think as before", on == {(): False, ("--thinking",): True, ("--think",): True}, f"{on}")
    models = {("serve", "--revision", "r", "M", "--port", "8080"): "M", ("serve", "M", "--revision", "r"): "M",
              ("serve", "--kv-policy", "auto", "--reserve", "4", "M"): "M", ("serve", "--kv-policy=tiered"): None,
              ("run", "--kv-policy", "resident", "M", "-p", "q"): "M",
              ("serve", "--experts", "512", "--reserve", "4", "M"): "M", ("serve", "--reserve", "4", "--ctx", "32768"): None,
              ("serve", "--headroom", "6", "--cache-max-gib", "20", "M"): "M",
              ("serve", "--session-budget-gib", "2", "--session-disk-gib", "3", "M"): "M",
              ("convert", "--revision", "r", "M"): "M", ("convert", "M", "--revision", "r"): "M", ("run", "-n", "4", "M", "-p", "q"): "M"}
    gm = {f: parsed(list(f)) for f in models}
    check("every command: the model before or after options", all(isinstance(g, argparse.Namespace) and g.model == models[f] for f, g in gm.items()),
          f"{ {' '.join(f): getattr(g, 'model', g) for f, g in gm.items()} }")
    # an option no command has is refused, not taken for a longer one that begins like it (--model)
    import run
    import serve
    for name, main, argv in (("run", cli.main, ["run", "M", "--mod", "x", "-p", "q"]), ("run.py", run.main, ["o.npz", "--prompt", "q", "--mod", "x"]),
                             ("serve.py", serve.main, ["--mod", "x"])):
        err, keep_argv, r = io.StringIO(), sys.argv, None
        sys.argv = [name, *argv]
        try:
            with contextlib.redirect_stderr(err):
                main()
        except SystemExit as e:
            r = e.code
        finally:
            sys.argv = keep_argv
        check(f"{name} {' '.join(argv)}: refused", r == 2 and "unrecognized arguments: --mod" in err.getvalue(), f"{r}; {err.getvalue().splitlines()[-1:]}")
    gl = parsed(["list"])
    check("list parses", isinstance(gl, argparse.Namespace), f"{gl}")
    return got


def reserve_checks():
    """The headroom --reserve gives the engine (STBL_CACHE_HEADROOM_GIB; None: not set, the engine's own default), by command
    default (run: 0; serve: 15 GiB left free in all) and with values, to the digit."""
    import run
    H = "STBL_CACHE_HEADROOM_GIB"
    keep = os.environ.pop(H, None)
    G, keep_g = "STBL_GLOBAL_RESERVE_GIB", os.environ.pop("STBL_GLOBAL_RESERVE_GIB", None)
    want = [((None, 4096), {}, None, None), ((None, 32768), {}, None, None), ((0.0, 65536), {"free": 15}, None, None),
            ((None, 65536), {"free": 15}, None, "15.0"), ((None, 8192), {"free": 15}, None, "15.0"),
            ((None, 262144), {"free": 15}, None, "15.0"), ((None, 1048576), {"free": 15}, None, "15.0"),
            ((None, 65536), {"free": 15}, "7", "7"), ((2.0, 65536), {"free": 15}, None, "6.25"), ((2.0, 32768), {}, "7", "9.0")]
    bad = []
    for args, kw, had, exp in want:
        os.environ.pop(H, None)
        if had is not None:
            os.environ[H] = had
        run.apply_reserve(*args, **kw)
        if os.environ.get(H) != exp:
            bad.append((args, kw, had, os.environ.get(H), exp))

    def head(reserve, ctx, env=None, had=None, **kw):
        for k, v in ((H, had), (G, env)):
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        run.apply_reserve(reserve, ctx, **kw)
        return os.environ.get(H)
    pairs = [(g, ctx, had, kw) for g in ("10", "0", "2.5") for ctx in (32768, 65536) for had in (None, "7") for kw in ({}, {"free": 15})]
    odd = [p for p in pairs if head(None, p[1], p[0], p[2], **p[3]) != head(float(p[0]), p[1], None, p[2], **p[3])]
    check("STBL_GLOBAL_RESERVE_GIB=N: the same headroom as --reserve N", not odd and head(None, 32768, "10") == "14.125", f"{len(pairs)} cases; other: {odd}")
    check("--reserve given: it counts, not STBL_GLOBAL_RESERVE_GIB", head(3.0, 32768, "10") == head(3.0, 32768) == "7.125", head(3.0, 32768, "10"))
    for k, v in ((H, keep), (G, keep_g)):
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    check("--reserve: the engine's headroom by default and by value", not bad, f"{len(want)} cases; wrong: {bad}")


got = run_checks()
reserve_checks()
keep = argparse.ArgumentParser.parse_intermixed_args
argparse.ArgumentParser.parse_intermixed_args = argparse.ArgumentParser.parse_args  # counter-example: the plain parse
try:
    bad = parsed(["run", "M", "-n", "40", "--state-dir", "/x", "hi"])
finally:
    argparse.ArgumentParser.parse_intermixed_args = keep
plain_refuses = not (isinstance(bad, argparse.Namespace) and bad.words == ["hi"])
# (the plain parse refuses it on some 3.12 releases, as Ubuntu 24.04's 3.12.3, and takes it on later ones: shown, not judged)
print(f"{'refused' if plain_refuses else 'taken'} by the plain parse on this Python ({sys.version.split()[0]}): "
      f"{bad if not isinstance(bad, argparse.Namespace) else (bad.model, bad.words)}")
print(f"test_cli_args: {len(FAILED)} failed, {len(CAUGHT_MISSED)} counter-examples not caught")
sys.exit(1 if FAILED or CAUGHT_MISSED else 0)
