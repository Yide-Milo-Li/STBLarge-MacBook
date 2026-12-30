"""Command lines parse on every Python the engine supports (3.12 on): each `stblarge ...` line of the README's code blocks and
inline code, a prompt after options (`stblarge run MODEL -n 40 hi`, which some 3.12 releases' argparse.parse_args refuse), and
the model before or after options in run, serve and convert, parsed only: no download, no load. usage: test_cli_args.py"""
import argparse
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
             ("run", "M", "--think", "hi"): ("M", ["hi"])}
    got = {f: parsed(list(f)) for f in forms}
    check("run: the prompt after options", all(isinstance(g, argparse.Namespace) and (g.model, g.words) == forms[f] for f, g in got.items()),
          f"{ {' '.join(f): (g.model, g.words) if isinstance(g, argparse.Namespace) else g for f, g in got.items()} }")
    models = {("serve", "--revision", "r", "M", "--port", "8080"): "M", ("serve", "M", "--revision", "r"): "M",
              ("serve", "--kv-policy", "auto", "--reserve", "4", "M"): "M", ("serve", "--kv-policy=tiered"): None,
              ("run", "--kv-policy", "resident", "M", "-p", "q"): "M",
              ("serve", "--experts", "512", "--reserve", "4", "M"): "M", ("serve", "--reserve", "4", "--ctx", "32768"): None,
              ("serve", "--mode", "agent", "--headroom", "6", "--cache-max-gib", "20", "M"): "M",
              ("serve", "--session-budget-gib", "2", "--session-disk-gib", "3", "M"): "M",
              ("convert", "--revision", "r", "M"): "M", ("convert", "M", "--revision", "r"): "M", ("run", "-n", "4", "M", "-p", "q"): "M"}
    gm = {f: parsed(list(f)) for f in models}
    check("every command: the model before or after options", all(isinstance(g, argparse.Namespace) and g.model == models[f] for f, g in gm.items()),
          f"{ {' '.join(f): getattr(g, 'model', g) for f, g in gm.items()} }")
    gl = parsed(["list"])
    check("list parses", isinstance(gl, argparse.Namespace), f"{gl}")
    return got


got = run_checks()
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
