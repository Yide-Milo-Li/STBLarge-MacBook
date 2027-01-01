"""Offline install, upgrade and first load with the real host converters and a stand-in for the GPU."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
STBL = HERE.parents[3] / "stbl"
sys.path[:0] = [str(STBL), str(HERE.parent / "weights")]
import backends  # noqa: E402
import cli  # noqa: E402
import doctor  # noqa: E402
import fixture  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B"
PIN = cli.pin(REPO)[1]
OLD = "1" * 40


def small_converters():
    # Only the synthetic fixture uses registry shapes and a smaller space reserve.
    popen = subprocess.Popen

    def small(args, **kwargs):
        if len(args) > 1 and args[1].endswith("/convert.py"):
            args = [*args, "--spec", "registry", "--min-free-gb", "0", "--threads", "2"]
            if os.environ.get("STBL_TEST_HOLD_CONVERSION"):
                # The writer inherits stderr. A leaked grandchild keeps the pipe open after the server exits.
                writer = "import os, time; print('writer ready', os.getpgrp(), flush=True); time.sleep(20)"
                args = [sys.executable, "-c", f"import subprocess, sys; subprocess.run([sys.executable, '-c', {writer!r}])"]
        return popen(args, **kwargs)

    return patch.object(subprocess, "Popen", small)


def load_child():
    import serve
    slots = int(sys.argv[sys.argv.index("--experts") + 1]) if "--experts" in sys.argv else 0

    def opened(args):
        path = os.environ["STBL_OFFICIAL"]
        if serve.CKPT != path or not all(Path(path + name).is_file() for name in (".f11/f11.manifest", ".f11res/res.manifest")):
            os._exit(10)
        if args.metal_experts != slots:
            os._exit(11)
        os._exit(0)  # Also ends the server's main thread after a successful prepare.

    sys.argv.pop(1)
    backends.SYSTEM = "Darwin"
    backends.METAL["probe"] = lambda: (True, "mock Apple GPU")
    backends.load_library = lambda *args: None
    serve.Engine = opened
    cli.free_gb = lambda path: 500
    with small_converters():
        cli.main()


class MetalInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="metal install ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.stbl = self.root / "stbl"
        self.stbl.mkdir()
        self.lib = self.stbl / backends.METAL["lib"]
        self.cuda = self.stbl / "libstbl.so"
        self.ckpt = self.root / "small model"
        self.experts = self.ckpt.with_suffix(".f11")
        self.resident = self.ckpt.with_suffix(".f11res")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "F12"))}
        # A Linux systemd re-exec after chdir would lose the Darwin stand-ins and the test script's path.
        env.update(HOME=str(self.root), HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(self.root / "hub"), STBL_NOSWAP="0")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.object(backends, "SYSTEM", "Darwin"))
        self.enterContext(patch.object(backends, "HERE", str(self.stbl)))
        self.enterContext(patch.dict(backends.METAL, probe=lambda: (True, "mock Apple GPU")))
        self.enterContext(contextlib.chdir(self.root))

    def test_fresh_install_and_upgrade(self):
        shutil.copytree(STBL, self.stbl, dirs_exist_ok=True, ignore=shutil.ignore_patterns("build", "*.so", "*.dylib", "__pycache__"))
        # Exercise the actual install recipe without Apple frameworks or a compiler targeting Darwin.
        for name, script in {
            "uname": 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac',
            "mock-cxx": 'while [ "$1" != -o ]; do shift; done\nprintf "%s" "$2" > "$2"\nchmod +x "$2"',
        }.items():
            file = self.root / name
            file.write_text("#!/bin/sh\nset -eu\n" + script + "\n")
            file.chmod(0o755)
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"])

        def install():
            subprocess.run(["make", "-C", "stbl/metal/engine", "CXX=mock-cxx", "install"], env=env,
                           check=True, stdout=subprocess.DEVNULL)
            self.assertFalse(self.lib.is_symlink())
            self.assertTrue(self.lib.read_text().endswith("/libstbl-metal-qwen4.dylib"))
            for tool in ("f12conv", "f12resconv", "verify"):
                self.assertTrue(os.access(self.stbl / "build/metal/weights" / tool, os.X_OK))

        install()
        self.assertFalse(self.cuda.exists())
        # The list names what the library loads.
        listed = (self.stbl / "build/metal/decode/shaders.list").read_text().split()
        loaded = "".join((self.stbl / source).read_text(encoding="utf-8")
                         for source in ("metal/engine/stbl_api.cpp", "models/qwen4_moe/metal/decoder.cpp"))
        self.assertEqual({Path(name).name for name in listed}, set(re.findall(r"\bkernels\w*\.metal\b", loaded)))
        self.assertTrue(all((self.stbl / name).is_file() for name in listed))
        extra = self.stbl / "metal/compute/kernels_new.metal"
        extra.touch()
        install()
        self.assertIsNone(backends.shader_error(self.lib, {}))
        extra.unlink()
        self.assertIn(extra.name, backends.shader_error(self.lib, {}))
        self.assertIn("STBL_METAL_ROOT", backends.shader_error(self.lib, {"STBL_METAL_ROOT": str(self.root)}))
        # --lib can name another checkout's install. Its own list counts, whichever has the more shaders.
        with patch.object(backends, "HERE", str(self.root / "other checkout/stbl")):
            self.assertIn(extra.name, backends.shader_error(self.lib, {}))
            installed = self.stbl / "build/metal/decode/shaders.list"
            other = Path(backends.HERE) / installed.relative_to(self.stbl)
            other.parent.mkdir(parents=True)
            shutil.move(installed, other)
            install()
            self.assertIsNone(backends.shader_error(self.lib, {}))
            installed.unlink()  # a library copied away from its tree is checked against this install's list
            self.assertIn(extra.name, backends.shader_error(self.lib, {}))
        install()
        self.cuda.write_bytes(b"CUDA")
        for target in ("libstbl.so", "missing", "metal"):
            self.lib.unlink()
            self.lib.symlink_to(target)
            install()
            self.assertEqual(self.cuda.read_bytes(), b"CUDA")
        self.assertFalse(list(self.stbl.glob(".libstbl-metal*")))
        self.assertFalse(list((self.stbl / "metal").glob(".libstbl-metal*")))

    def test_selection_and_preflight(self):
        self.cuda.touch()
        model = "Qwen/Qwen4-35B-A3B"
        self.assertIsNone(backends.pick(model=model).lib)
        self.lib.touch()
        self.assertEqual(backends.choose(model=model), str(self.lib))
        with patch.object(backends.ctypes, "CDLL", return_value=object()), self.assertRaisesRegex(SystemExit, "stbl_open"):
            backends.check(str(self.lib))
        with patch.object(cli, "resolve", side_effect=AssertionError("download attempted")):
            unsupported = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
            for args in ([], ["--lib", str(self.lib)], ["--backend", "metal-qwen4"], ["--lib", str(self.lib), "--backend", "cuda"]):
                with self.assertRaisesRegex(SystemExit, "qwen4_moe only"):
                    cli.chat([unsupported, "-p", "hello", *args])
            with patch.object(sys, "argv", []), self.assertRaisesRegex(SystemExit, "qwen4_moe only"):
                cli.serve(["--backend", "metal-qwen4", unsupported])
        with self.assertRaisesRegex(SystemExit, "qwen4_moe only"):
            cli.resolve("unlisted/unknown", metal=True)

    def test_limits(self):
        """An older Metal library must reject a cache budget before a download, a listen or an open."""
        self.enterContext(patch.object(sys, "path", [*sys.path, str(STBL.parent / "scripts")]))
        import bench_suite
        import run
        import serve
        self.lib.touch()
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text('{"model_type": "qwen4_moe"}')
        (self.root / "inputs").mkdir()
        (self.root / "inputs/sample.json").write_text('{"turns":[{"ids":[1]}],"tokens":4}')

        class Reached(Exception):
            pass

        def client(name, *args, capture_kv=False):
            """The STBL_CACHE_* variables where the client goes on past its preflight, else its stop."""
            argv = ["run.py", str(self.root / "out.npz"), "--prompt", "hi", "--model", str(self.ckpt), *args]
            call = {"run": lambda: cli.chat([str(self.ckpt), "-p", "hi", *args]),
                    "serve": lambda: cli.serve([str(self.ckpt), "--port", "0", *args]), "run.py": run.main,
                    "bench_suite.py": bench_suite.main}[name]
            if name == "bench_suite.py":
                argv = [name, "run", str(self.root), "sample", "--bench", str(self.root), "--model", str(self.ckpt), *args]
            with patch.dict(os.environ), patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                try:
                    call()
                except Reached:
                    if capture_kv:
                        return os.environ.get("STBL_METAL_KV_POLICY"), os.environ.get("STBL_METAL_KV_HOT")
                    return {k: v for k, v in os.environ.items() if k.startswith("STBL_CACHE_")}
                except SystemExit as e:
                    return str(e.code)

        self.enterContext(patch.object(cli, "resolve", side_effect=Reached))
        self.enterContext(patch.object(serve, "ThreadingHTTPServer", side_effect=Reached))
        self.enterContext(patch.object(bench_suite, "CKPT", str(self.ckpt)))
        self.enterContext(patch.object(bench_suite, "machine_state", return_value={}))
        self.enterContext(patch.object(run, "raise_memlock"))
        self.enterContext(patch.object(run, "use_model", lambda path: path))
        self.enterContext(patch.object(run, "Tok"))
        self.enterContext(patch.object(run.model_registry, "Format"))
        lib = MagicMock()
        lib.stbl_open.side_effect = Reached
        del lib.stbl_metal_open_with_limits
        with patch.object(backends, "shader_error", return_value=None), patch.object(run.ctypes, "CDLL", return_value=lib):
            limits = [["--reserve", "4"]]
            with patch.object(run, "CKPT", str(self.ckpt)):
                for model in ([], [str(self.ckpt)]):
                    with self.subTest(model=model), patch.object(sys, "argv", []), self.assertRaisesRegex(SystemExit, "lacks stbl_metal_open_with_limits"):
                        cli.serve(["--experts", "0", "--reserve", "4", *model])
            # Forward every occurrence for validation, even when the last value is valid.
            self.assertEqual(client("serve", "--reserve", "1e-325", "--reserve", "0"), "2")
            for name, options in (("run", limits), ("run.py", limits), ("bench_suite.py", []),
                                  ("serve", [*limits, ["--headroom", "0"], ["--cache-max-gib", "20"]])):
                for args in options:
                    with self.subTest(client=name, args=args):
                        self.assertIn("lacks stbl_metal_open_with_limits", client(name, *args))
                for variable in ("STBL_CACHE_HEADROOM_GIB", "STBL_CACHE_RESERVE_GIB", "STBL_CACHE_MAX_GIB"):
                    with self.subTest(client=name, variable=variable), patch.dict(os.environ, {variable: "3"}):
                        self.assertIn("lacks stbl_metal_open_with_limits", client(name))
                    with self.subTest(client=name, variable=variable), patch.dict(os.environ, {variable: "broken"}):
                        self.assertIn(variable + " must be", client(name, "--reserve", "2") if options else client(name))
                # The clients' own defaults are no limit of the user's, nor are the options that ask for none.
                for args in ([], ["--reserve", "0"]) if options else ([],):
                    with self.subTest(client=name, args=args):
                        self.assertIsInstance(client(name, *args), dict)
            features = [("run", ["--image", "picture.png"], "--image"), ("serve", ["--parallel", "4"], "--parallel 4"),
                        ("serve", ["--prefill", "fast"], "--prefill fast")]
            for name, args, named in features:
                with self.subTest(client=name, args=args):
                    self.assertIn(f"not supported on Metal: {named}. Leave it out (nothing was downloaded", client(name, *args))
            for name in ("run", "serve"):
                self.assertIsInstance(client(name, "--experts", "2304"), dict)
                with patch.dict(os.environ, STBL_METAL_KV_HOT="4"):
                    self.assertIsInstance(client(name, "--experts", "2304", "--reserve", "4"), dict)
                    self.assertIn("lacks stbl_metal_open_with_limits", client(name, "--experts", "0", "--reserve", "4"))
                for count in ("-1", "2147483648", "4294967296"):
                    self.assertIn("--experts", client(name, "--experts", count))
                for variable, value in (("STBL_PF_FAST", "2"), ("STBL_QW_LEAF", "1")):
                    with self.subTest(client=name, variable=variable), patch.dict(os.environ, {variable: value}):
                        self.assertIn(f"not supported on Metal: {variable}={value}.", client(name))
                with patch.dict(os.environ, STBL_PF_FAST="0", STBL_QW_LEAF=""):
                    self.assertIsInstance(client(name), dict)
            with patch.dict(os.environ, STBL_PF_FAST="2"):  # which --prefill replaces
                self.assertIsInstance(client("serve", "--prefill", "exact"), dict)
            self.assertIsInstance(client("run.py", "--experts", "512", "--reserve", "4"), dict)
            self.assertEqual(lib.stbl_open.call_args.args[2], 512)
            self.assertEqual(client("serve", "--session-budget-gib", "3"),
                             {"STBL_CACHE_HEADROOM_GIB": "15.0", "STBL_CACHE_RESERVE_GIB": "3.0"})

            for name in ("run", "serve", "run.py"):
                with self.subTest(client=name), patch.dict(os.environ, STBL_METAL_KV_POLICY="bad", STBL_METAL_KV_HOT="4"):
                    self.assertIn("STBL_METAL_KV_POLICY", client(name))
                    self.assertEqual(client(name, "--kv-policy", "resident", capture_kv=True), ("resident", "0"))
                    self.assertEqual(client(name, "--kv-policy", "tiered", capture_kv=True), ("tiered", "4"))
                    self.assertEqual(client(name, "--kv-policy", "auto", "--ctx", "32768", capture_kv=True), ("auto", "0"))
                    self.assertIn("lacks stbl_metal_open_with_limits", client(name, "--kv-policy", "auto", "--ctx", "32769"))
                    self.assertIsInstance(client(name, "--kv-policy", "auto", "--ctx", "65536", "--experts", "512"), dict)
                self.assertEqual(client(name, "--kv-policy", "tiered", capture_kv=True), ("tiered", "32768"))
            del lib.stbl_metal_kv_policy
            for name in ("run", "serve", "run.py", "bench_suite.py"):
                with self.subTest(client=name), patch.dict(os.environ, STBL_METAL_KV_POLICY="auto"):
                    self.assertIn("lacks stbl_metal_kv_policy", client(name))
                if name != "bench_suite.py":
                    self.assertIn("lacks stbl_metal_kv_policy", client(name, "--kv-policy", "tiered", "--experts", "512"))

            lib.stbl_metal_open_with_limits = MagicMock(side_effect=Reached)
            lib.stbl_metal_kv_policy = MagicMock()
            auto = ["--kv-policy", "auto", "--ctx", "65536"]
            sessions = {"STBL_CACHE_RESERVE_GIB": "2.0"}
            agent = {**sessions, "STBL_CACHE_HEADROOM_GIB": "15.0"}
            self.assertEqual(client("serve", *auto), sessions)
            self.assertEqual(client("serve", *auto, "--session-budget-gib", "3"), {"STBL_CACHE_RESERVE_GIB": "3.0"})
            self.assertEqual(client("serve", *auto, "--headroom", "15"), agent)
            self.assertEqual(client("serve", *auto, "--reserve", "0"), sessions)
            self.assertEqual(client("serve", *auto, "--reserve", "4"), {**sessions, "STBL_CACHE_HEADROOM_GIB": "8.25"})
            with patch.dict(os.environ, STBL_GLOBAL_RESERVE_GIB="4.5"):
                self.assertEqual(client("serve", *auto), {**sessions, "STBL_CACHE_HEADROOM_GIB": "8.75"})
            self.assertEqual(client("serve", *auto, "--headroom", "6"), {**sessions, "STBL_CACHE_HEADROOM_GIB": "6.0"})
            self.assertEqual(client("serve", *auto, "--cache-max-gib", "20"), {**agent, "STBL_CACHE_MAX_GIB": "20.0"})
            self.assertEqual(client("serve", *auto, "--cache-max-gib", "0"), {**sessions, "STBL_CACHE_MAX_GIB": "0.0"})
            with patch.dict(os.environ, STBL_CACHE_RESERVE_GIB="0"):
                self.assertEqual(client("serve", *auto), {"STBL_CACHE_RESERVE_GIB": "0"})
            with patch.dict(os.environ, STBL_METAL_KV_POLICY="auto"):
                self.assertEqual(client("serve", "--ctx", "32768"), agent)
                self.assertEqual(client("serve", "--ctx", "32769"), sessions)
                for key, value in (("STBL_CACHE_HEADROOM_GIB", "6"), ("STBL_CACHE_RESERVE_GIB", "1.5"), ("STBL_CACHE_MAX_GIB", "20")):
                    with self.subTest(variable=key), patch.dict(os.environ, {key: value}):
                        self.assertEqual(client("serve", "--ctx", "65536"), {**agent, key: value})
            del lib.stbl_metal_kv_stats
            with patch.dict(os.environ, STBL_METAL_KV_HOT="4"):
                for name in ("run", "serve", "run.py"):
                    with self.subTest(client=name):
                        self.assertIn("lacks tiered KV", client(name, "--reserve", "4"))
                        self.assertIn("lacks tiered KV", client(name, "--experts", "512"))
            self.assertEqual(client("run.py", "--reserve", "4.5", "--ctx", "16384"), {"STBL_CACHE_HEADROOM_GIB": "8.5625"})
            with patch.dict(os.environ, STBL_GLOBAL_RESERVE_GIB="4.5"):  # --reserve's variable, for a command without the option
                self.assertEqual(client("run.py", "--ctx", "16384"), {"STBL_CACHE_HEADROOM_GIB": "8.5625"})
                self.assertEqual(client("run.py", "--ctx", "16384", "--reserve", "2"), {"STBL_CACHE_HEADROOM_GIB": "6.0625"})
            with patch.dict(os.environ, STBL_CACHE_RESERVE_GIB="1.5"):
                self.assertEqual(client("bench_suite.py"), {"STBL_CACHE_RESERVE_GIB": "1.5"})
                self.assertEqual(client("serve", "--reserve", "4", "--ctx", "32768", "--session-budget-gib", "3"),
                                 {"STBL_CACHE_HEADROOM_GIB": "8.125", "STBL_CACHE_RESERVE_GIB": "1.5"})
            self.assertEqual(lib.stbl_metal_open_with_limits.call_count, 4)
            self.assertEqual(client("serve", "--headroom", "6", "--reserve", "2", "--cache-max-gib", "20"),
                             {"STBL_CACHE_HEADROOM_GIB": "8.0", "STBL_CACHE_MAX_GIB": "20.0", "STBL_CACHE_RESERVE_GIB": "2.0"})
            for flag in ("--reserve", "--headroom", "--cache-max-gib", "--session-budget-gib"):
                with self.subTest(flag=flag):
                    if flag == "--reserve":
                        self.assertEqual(client("serve", flag, "-1"), "2")
                    else:
                        self.assertIn("must be", client("serve", flag, "-1"))
                    self.assertIn("must be", client("serve", flag, "1e100"))
                    self.assertEqual(client("serve", flag, "1e-325"), "2")  # argparse rejects underflow
                    self.assertIsInstance(client("serve", flag, "0e9"), dict)

            self.cuda.touch()
            with patch.object(backends, "SYSTEM", "Linux"):
                with patch.dict(os.environ, STBL_METAL_KV_POLICY="auto"):
                    self.assertEqual(client("serve", "--ctx", "65536"), agent)
                for name in ("run", "serve", "run.py"):
                    self.assertIn("--kv-policy is available on Metal only", client(name, "--kv-policy", "auto"))
                for name in ("run", "serve"):
                    self.assertIn("--experts", client(name, "--experts", "2304"))
                for name, args, _ in features:
                    self.assertIsInstance(client(name, *args), dict)
                self.assertEqual(client("serve", "--headroom", "6", "--reserve", "2", "--cache-max-gib", "20"),
                                 {"STBL_CACHE_HEADROOM_GIB": "8.0", "STBL_CACHE_MAX_GIB": "20.0", "STBL_CACHE_RESERVE_GIB": "2.0"})
                with patch.dict(os.environ, STBL_CACHE_HEADROOM_GIB="6"):
                    for name in ("run", "run.py"):
                        self.assertNotIsInstance(client(name, "--reserve", "2"), str)
                    self.assertEqual(client("run.py", "--reserve", "2"), {"STBL_CACHE_HEADROOM_GIB": "8.0"})
            self.assertEqual(lib.stbl_metal_open_with_limits.call_count, 4)

    def test_chat_cache_budget(self):
        """The real terminal-to-Engine path, including the reopen after draft calibration."""
        import run
        import serve

        class Reopened(Exception):
            pass

        self.lib.touch()
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text('{"model_type": "qwen4_moe"}')
        with patch.object(cli, "prepare_metal", return_value=(str(self.ckpt), REPO)), patch.object(sys, "stdin", None), \
                patch.object(backends, "shader_error", return_value=None), patch.object(serve.model_registry, "Format"), \
                patch.object(serve, "Tok"), patch.object(run, "verify_floor", return_value=True), \
                patch.object(run, "slope_floor", return_value=0), patch.object(serve, "CKPT", str(self.ckpt)):
            for args, head, host, slots, hot in (([], None, "2", 0, "0"), (["--reserve", "0"], None, "2", 0, "0"),
                                                (["--reserve", "4"], "8.125", "2", 0, "0"),
                                                (["--reserve", "4", "-p", "hi"], "8.125", None, 0, "4"),
                                                (["--reserve", "4", "--experts", "512"], "8.125", "2", 512, "4")):
                lib = MagicMock()
                limited = head and not slots
                opened = lib.stbl_metal_open_with_limits if limited else lib.stbl_open
                other = lib.stbl_open if limited else lib.stbl_metal_open_with_limits
                opened.side_effect = [1, Reopened]
                other.side_effect = AssertionError("wrong cache entry point")
                with self.subTest(args=args), patch.dict(os.environ, STBL_METAL_KV_HOT=hot), patch.object(run.ctypes, "CDLL", return_value=lib):
                    with self.assertRaises(Reopened):
                        cli.chat([str(self.ckpt), "--ctx", "32768", "--log", *args])
                    self.assertEqual([call.args[1:3] for call in opened.call_args_list], [(32768, slots)] * 2)
                    self.assertEqual(os.environ.get("STBL_CACHE_HEADROOM_GIB"), head)
                    self.assertEqual(os.environ.get("STBL_CACHE_RESERVE_GIB"), host)

    def test_image_path_stays_text(self):
        """A prompt that names an image file goes to Metal as typed, on a checkpoint whose images the CUDA engine takes."""
        import chat_cli
        import serve
        self.lib.touch()
        Path("picture.png").write_bytes(b"\x89PNG")
        prompt = "Describe ./picture.png briefly"
        with patch.object(cli, "prepare_metal", return_value=(str(self.ckpt), REPO)), patch.object(serve, "Engine"), \
                patch.object(backends, "load_library"), patch.object(backends, "shader_error", return_value=None), \
                patch.object(chat_cli.model_registry, "images_refused", return_value=None), \
                patch.object(chat_cli.model_registry, "vision_module"), \
                patch.object(chat_cli.Pictures, "take", side_effect=AssertionError("taken as an image")), \
                patch.object(chat_cli, "run") as answer, patch.dict(os.environ), contextlib.redirect_stderr(io.StringIO()) as said:
            cli.chat([str(self.ckpt), "-p", prompt])
            srv, eng, ckpt, a, think, _ = answer.call_args.args
            self.assertEqual(a.content, prompt)
            self.assertEqual(chat_cli.Chat(srv, eng, ckpt, a, think).pics.message(prompt), prompt)
        self.assertIn("the Metal engine takes text only; './picture.png' goes to the model as text", said.getvalue())

    def test_reserve_in_the_log(self):
        """The server's "listening on" line gives a reserve only where the engine applies it."""
        import serve
        lines, listening = [], threading.Event()

        def log(line):
            lines.append(line)
            if line.startswith("listening on"):
                listening.set()

        class Served(Exception):
            """Ends main() once the model is loaded, in place of serve_forever."""

        def serve_forever():
            self.assertTrue(listening.wait(10), lines)
            raise Served

        self.lib.touch()
        self.cuda.touch()
        with patch.multiple(serve, log=log, Engine=MagicMock(), use_model=lambda path: path, CKPT=None), \
                patch.multiple(serve.Handler, eng=None, slow=None), patch.object(serve.run, "raise_memlock"), \
                patch.object(serve.signal, "signal"), patch.object(serve, "ThreadingHTTPServer") as server, \
                patch.object(backends, "load_library"), patch.object(backends, "shader_error", return_value=None):
            server.return_value.serve_forever = serve_forever
            for system, args, reserve in (("Darwin", [], "not applied on Metal"), ("Darwin", ["--reserve", "0"], "not applied on Metal"),
                                          ("Darwin", ["--kv-policy", "auto", "--ctx", "32768"], "not applied on Metal"),
                                          ("Darwin", ["--kv-policy", "auto", "--ctx", "65536"], "0 GiB"),
                                          ("Darwin", ["--kv-policy", "auto", "--ctx", "65536", "--reserve", "10.75"], "10.75 GiB"),
                                          ("Darwin", ["--kv-policy", "auto", "--ctx", "65536", "--experts", "512"], "not applied on Metal"),
                                          ("Darwin", ["--reserve", "4", "--experts", "512"], "not applied on Metal"),
                                          ("Darwin", ["--reserve", "4"], "4 GiB"), ("Darwin", ["--cache-max-gib", "20"], "10.75 GiB"),
                                          ("Linux", [], "10.75 GiB"), ("Linux", ["--reserve", "2"], "2 GiB")):
                lines.clear()
                listening.clear()
                argv = ["serve.py", "--model", str(self.ckpt), "--port", "1", "--no-warm", *args]
                with self.subTest(system=system, args=args), patch.object(backends, "SYSTEM", system), patch.dict(os.environ), \
                        patch.object(sys, "argv", argv), self.assertRaises(Served):
                    serve.main()
                self.assertIn(f"listening on 127.0.0.1:1, reserve {reserve}", lines)
                limited = system == "Darwin" and reserve.endswith(" GiB")
                self.assertEqual(serve.Engine.call_args.args[0].open_entry, "stbl_metal_open_with_limits" if limited else "stbl_open")

    def test_old_library(self):
        """The Metal library of an older checkout stops run and serve before a download, whichever way it was named."""
        class Old:  # the entry points the preflight looked at when the server needed no more
            stbl_open = stbl_step_n = stbl_prefill = stbl_close = None

        self.lib.touch()
        model = "Qwen/Qwen4-35B-A3B"
        with patch.object(backends.ctypes, "CDLL", return_value=Old()), \
                patch.object(cli, "resolve", side_effect=AssertionError("download attempted")), patch.object(sys, "argv", []):
            for args in ([], ["--lib", str(self.lib)], ["--backend", "metal-qwen4"]):
                for call in (cli.chat, cli.serve):
                    with self.subTest(call=call.__name__, args=args), self.assertRaises(SystemExit) as stop:
                        call([model, *args, *(["-p", "hi"] if call is cli.chat else ["--port", "0"])])
                    self.assertRegex(str(stop.exception), "stbl_head_screen_mode.*metal/engine install.*nothing was downloaded")

    def model(self):
        fixture.build_fixture(self.ckpt)
        (self.ckpt / "tokenizer-compat").mkdir()
        (self.ckpt / "tokenizer-compat/tokenizer.json").write_text("{}")
        os.environ["STBL_OFFICIAL"] = str(self.ckpt)
        self.enterContext(patch.object(cli, "free_gb", return_value=500))
        self.enterContext(small_converters())

    def prepare(self):
        cli.metal_copies(str(self.ckpt), str(self.ckpt), None, "run")

    def test_run_and_serve_first_load(self):
        self.model()
        os.environ["STBL_METAL_ROOT"] = str(STBL)
        for sub, extra in (("run", ["-p", "hello"]), ("serve", ["--port", "0"])):
            path = self.root / (sub + " model")
            shutil.copytree(self.ckpt, path)
            for reload in (False, True):
                # The serve wrapper must consume the count before parsing the positional model.
                slots = ["--experts", "2304"] if reload else []
                args = [sys.executable, "-B", str(Path(__file__).resolve()), "--load", sub, "--lib", str(self.lib),
                        *slots, str(path) + "/", *extra]
                result = subprocess.run(args, env=dict(os.environ, STBL_OFFICIAL=str(path)), timeout=60,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr[-1500:])
                self.assertEqual("nothing to convert" in result.stderr, reload)

    @contextlib.contextmanager
    def converting(self, sub, *extra):
        """A real run or serve whose writer has started: (the process, the writer's process group)."""
        args = [sys.executable, "-B", str(Path(__file__).resolve()), "--load", sub, "--lib", str(self.lib), str(self.ckpt), *extra]
        env = dict(os.environ, STBL_METAL_ROOT=str(STBL), STBL_TEST_HOLD_CONVERSION="1")
        with subprocess.Popen(args, env=env, stderr=subprocess.PIPE, bufsize=0) as process:
            try:
                while select.select([process.stderr], [], [], 10)[0]:
                    line = process.stderr.readline()
                    self.assertTrue(line)
                    if line.startswith(b"writer ready"):
                        break
                else:
                    self.fail("writer did not start")
                yield process, int(line.split()[-1])
            finally:
                if process.poll() is None:
                    process.terminate()

    def test_stop_during_conversion(self):
        self.model()
        for sub, extra, stop, code in (("serve", ["--port", "0"], signal.SIGTERM, 0), ("run", ["-p", "hello"], signal.SIGTERM, 143),
                                       ("run", ["-p", "hello"], signal.SIGHUP, 129), ("run", ["-p", "hello"], signal.SIGINT, 130)):
            with self.subTest(sub=sub, stop=stop.name), self.converting(sub, *extra) as (process, _):
                process.send_signal(stop)
                _, err = process.communicate(timeout=5)
                self.assertEqual(process.returncode, code, err)
                self.assertNotIn(b"load failed", err)
        # Nothing runs on a SIGKILL. The writer that is left keeps the checkpoint locked against a second one.
        with self.converting("run", "-p", "hello") as (process, writer):
            process.kill()
            process.wait()
            try:
                with self.assertRaises(SystemExit) as e:
                    self.prepare()
                self.assertEqual(e.exception.code, 8)
            finally:
                os.killpg(writer, signal.SIGKILL)
            process.communicate(timeout=5)
        self.prepare()

    def test_cancel_after_the_group_exited(self):
        tools = cli.MetalTools()
        tools.child = subprocess.Popen(["true"])
        # macOS answers EPERM, Linux ESRCH, for a group whose last process has exited and is not reaped yet.
        with patch.object(tools.child, "poll", return_value=None), patch.object(os, "killpg", side_effect=PermissionError):
            tools.cancel()
        self.assertEqual(tools.child.returncode, 0)

    def test_resume_keeps_each_tag(self):
        self.model()
        converter = [sys.executable, str(STBL / "metal/weights/convert.py"), "--ckpt", str(self.ckpt), "--tag=-by-hand"]
        with patch.dict(os.environ, F12CONV_STOP_AFTER="1"), subprocess.Popen(converter, stderr=subprocess.DEVNULL) as stopped:
            self.assertEqual(stopped.wait(60), 6)
        self.prepare()
        self.assertIn("tag -by-hand\n", (self.experts / "f11.manifest").read_text())
        self.assertIn("tag unknown\n", (self.resident / "res.manifest").read_text())

    def test_resume_both_and_reload(self):
        self.model()
        with patch.dict(os.environ, F12CONV_STOP_AFTER="1"), self.assertRaises(SystemExit) as e:
            self.prepare()
        self.assertEqual(e.exception.code, 6)
        first = self.experts / "L00.f11"
        stamp = first.stat().st_mtime_ns
        with patch.dict(os.environ, F12RESCONV_STOP_MID="2"), self.assertRaises(SystemExit) as e:
            self.prepare()
        self.assertEqual(e.exception.code, 7)
        self.assertEqual(first.stat().st_mtime_ns, stamp)
        self.assertTrue((self.resident / "res.bin").exists())
        manifest = self.experts / "f11.manifest"
        manifest.write_text(manifest.read_text().replace("tag unknown", "tag old-build"))
        cli.convert_model([str(self.ckpt)])
        self.assertIn("tag old-build", manifest.read_text())
        self.assertTrue((self.resident / "res.manifest").exists())
        self.assertFalse((self.resident / ".stbl_run_meta.json").exists())
        # Finished stores load while another start holds the lock, and from a volume that has no locks.
        with patch.object(subprocess, "Popen", side_effect=AssertionError("rebuilt on reload")), \
                patch.object(cli, "try_lock", side_effect=AssertionError("locked on reload")):
            self.prepare()
        (self.resident / "res.bin").unlink()
        with self.assertRaisesRegex(SystemExit, "res.bin missing"):
            self.prepare()

    def test_pending_verification_and_changed_source(self):
        self.model()
        with patch.dict(os.environ, F12RESCONV_STOP_MID="1"), self.assertRaises(SystemExit):
            self.prepare()
        meta = self.resident / ".stbl_run_meta.json"
        binding = meta.read_bytes()
        self.prepare()
        # A crash between the manifest rename and verification must not let the next load skip verification.
        meta.write_bytes(binding)
        config = self.ckpt / "config.json"
        original = config.read_bytes()
        config.write_bytes(original + b" ")
        with self.assertRaises(SystemExit):
            self.prepare()
        self.assertEqual(meta.read_bytes(), binding)
        config.write_bytes(original)
        self.prepare()
        self.assertFalse(meta.exists())

    def test_failed_verification_names_the_store(self):
        """A store that fails its verification does so at every repeat, so the message says to move it away."""
        self.model()
        with patch.dict(os.environ, F12RESCONV_STOP_MID="1"), self.assertRaises(SystemExit):
            self.prepare()
        meta, data = self.resident / ".stbl_run_meta.json", self.resident / "res.bin"
        binding = meta.read_bytes()
        self.prepare()
        meta.write_bytes(binding)
        damaged = bytearray(data.read_bytes())
        damaged[len(damaged) // 2] ^= 1
        data.write_bytes(damaged)
        for _ in range(2):
            with open("said", "w+") as said, contextlib.redirect_stderr(said):  # a file: the converter inherits it
                with self.assertRaises(SystemExit):
                    self.prepare()
                said.seek(0)
                self.assertIn(f"If it stops the same way again, move {self.resident} away", said.read())
        self.resident.rename(self.root / "moved")
        self.prepare()
        self.assertTrue(self.resident.is_dir() and not meta.exists())

    def files(self, *dirs):
        """The files under dirs with their contents and times: equal before and after a command that only looked."""
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}

    def listed(self):
        """stblarge list's "ready" line of each checkpoint directory."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.list_models([])
        return dict(re.findall(r"^  path    (.+)\n(?:  .+\n)*?  ready   (.+)$", output.getvalue(), re.M))

    def doctor(self, model):
        self.lib.touch()
        host = doctor.Host()
        host.system = lambda: ("Darwin", "25", "arm64")
        host.lib_error = lambda lib: None
        host.free_bytes = lambda path: 500e9
        host.mac_memory = lambda: 48 << 30
        return {r["check"]: r for r in doctor.Doctor(host).run(str(model))}

    def snapshot(self, revision, config=b""):
        """The fixture as the Hugging Face cache holds it at revision: links to blobs, which snapshots share. config: bytes that
        make this revision's config.json another one."""
        cache = Path(cli.repo_cache(REPO))
        snap = cache / "snapshots" / revision
        (cache / "blobs").mkdir(parents=True, exist_ok=True)
        for file in (p for p in self.ckpt.rglob("*") if p.is_file()):
            data = file.read_bytes() + (config if file.name == "config.json" else b"")
            blob = cache / "blobs" / hashlib.sha256(data).hexdigest()
            blob.write_bytes(data)
            link = snap / file.relative_to(self.ckpt)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(blob)
        return snap

    def note(self, ckpt, *revisions, when=4102444800):
        """The notes `hf download --local-dir` leaves for the first shards of ckpt, one a revision: commit, etag, time."""
        notes = ckpt / ".cache/huggingface/download"
        notes.mkdir(parents=True, exist_ok=True)
        for shard, revision in zip(fixture.SHARDS, revisions):
            digest = hashlib.sha256((ckpt / shard).read_bytes()).hexdigest()
            (notes / (shard + ".metadata")).write_text(f"{revision}\n{digest}\n{when}\n")
        return notes

    def convert(self, ckpt):
        """Both stores beside ckpt, by the converter alone: as an earlier version of the CLI made them for any revision."""
        subprocess.run([sys.executable, str(STBL / "metal/weights/convert.py"), "--ckpt", str(ckpt)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def test_pin_is_the_loaders(self):
        catalog = (STBL / "metal/weights/catalog.cpp").read_text()
        self.assertEqual(re.findall(r'expected_revision = "(\w+)"', catalog), [PIN])

    def test_pinned_snapshot_before_a_converted_older_one(self):
        self.model()
        old, pinned = self.snapshot(OLD, b" "), self.snapshot(PIN)
        self.convert(old)
        before = self.files(old, old.with_suffix(".f11"), old.with_suffix(".f11res"))
        self.assertEqual(cli.resolve(REPO)[0], str(old))  # the other backends still take the converted one
        self.assertEqual(cli.resolve(REPO, metal=True)[0], str(pinned))
        self.assertEqual(self.doctor(REPO)["copies"]["now"], "run and serve prepare the f11, f11res copies before loading")
        cli.convert_model([REPO])
        for suffix, manifest in ((".f11", "f11.manifest"), (".f11res", "res.manifest")):
            self.assertTrue((pinned.with_suffix(suffix) / manifest).is_file())
        ready = self.listed()
        self.assertEqual(ready[str(pinned)], "yes")
        self.assertRegex(ready[str(old)], f"^no: holds revision {OLD[:7]}, and Metal loads {REPO} at its pinned {PIN[:7]} only")
        checks = self.doctor(REPO)
        self.assertIn(str(pinned), checks["model"]["now"])
        self.assertEqual((checks["model"]["status"], checks["copies"]["status"]), ("ok", "ok"))
        # The older one given by its directory: stores made or not, no load and no conversion can succeed.
        self.assertEqual(self.doctor(old)["model"]["status"], "FAIL")
        with patch.object(subprocess, "Popen", side_effect=AssertionError("converted")), \
                patch.object(cli, "try_lock", side_effect=AssertionError("locked")), \
                self.assertRaisesRegex(SystemExit, f"holds revision {OLD[:7]}.*stblarge run {REPO}"):
            cli.metal_copies(str(old), str(old), None, "run")
        self.assertEqual(self.files(old, old.with_suffix(".f11"), old.with_suffix(".f11res")), before)

    def test_older_snapshot_alone_is_not_the_model(self):
        self.model()
        old = self.snapshot(OLD)
        self.assertEqual(cli.resolve(REPO)[0], str(old))
        with self.assertRaisesRegex(SystemExit, f"is not here .*{OLD} holds revision {OLD[:7]}.*HF_HUB_OFFLINE is set"):
            cli.resolve(REPO, metal=True)
        model = self.doctor(REPO)["model"]
        self.assertEqual(model["status"], "FAIL")
        self.assertIn(f"holds revision {OLD[:7]}", model["now"])
        refs = Path(cli.repo_cache(REPO)) / "refs"
        refs.mkdir()
        (refs / "main").write_text(OLD)
        with patch.object(cli, "locate", side_effect=AssertionError("looked for it")):
            for revision in (OLD, "main"):  # both known here without the network
                with self.assertRaisesRegex(SystemExit, f"--revision {revision} is {OLD[:7]}.*Leave out --revision"):
                    cli.resolve(REPO, revision, metal=True)

    def test_model_directory_by_its_download_notes(self):
        self.model()
        pinned = self.snapshot(PIN)
        own = Path(os.path.expanduser(cli.pin(REPO)[0]["dir"]))
        shutil.copytree(self.ckpt, own)
        self.assertEqual(cli.resolve(REPO, metal=True)[0], str(pinned))  # nothing tells own's revision
        notes = self.note(own, PIN, PIN)
        self.assertEqual(cli.resolve(REPO, metal=True)[0], str(own))
        self.note(own, PIN, OLD)
        self.assertEqual(cli.resolve(REPO, metal=True)[0], str(pinned))
        self.assertRegex(self.listed()[str(own)], f"^no: holds revision {OLD[:7]}")
        shutil.rmtree(notes)
        shutil.rmtree(pinned)
        self.assertEqual(cli.resolve(REPO, metal=True)[0], str(own))  # and it stays usable when it is the only one

    def test_revision_evidence_as_the_loader_takes_it(self):
        self.model()
        # The production loader compares these counts before the revision, and looks for the stores after it.
        config = self.ckpt / "config.json"
        counts = json.loads(config.read_text())
        counts["text_config"].update(num_hidden_layers=40, num_experts=256)
        config.write_text(json.dumps(counts))
        weights = STBL / "metal/weights"
        subprocess.run(["make", "-C", str(weights), "verify-tool"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def cases():
            own = self.ckpt
            yield "no notes", own, False
            self.note(own, PIN)
            yield "a shard without a note", own, False
            notes = self.note(own, PIN, PIN)
            yield "notes of the pin", own, True
            self.note(own, PIN, PIN, when=0)
            yield "expired notes", own, False
            self.note(own, PIN, "main")
            yield "a note without a commit", own, False
            self.note(own, PIN, OLD)
            yield "a shard of another revision", own, False
            self.note(own, PIN, PIN)
            (notes / (fixture.SHARDS[1] + ".metadata")).write_text(PIN)
            yield "a note cut short", own, False
            shutil.rmtree(own / ".cache")
            snap = self.snapshot(PIN)
            yield "a snapshot of links", snap, True
            linked = self.root / "links elsewhere"
            shutil.copytree(snap, linked, symlinks=True)
            yield "a snapshot's links outside the cache", linked, False
            copied = self.root / "copied/snapshots" / PIN
            shutil.copytree(snap, copied)
            yield "a snapshot of files", copied, False
            self.note(copied, PIN, PIN)
            yield "a snapshot of files with notes", copied, True
            self.note(snap, OLD)
            yield "a snapshot with another revision's note", snap, False
        for name, d, confirmed in cases():
            with self.subTest(name):
                loader = subprocess.run([str(STBL / "build/metal/weights/verify"), "--ckpt", str(d), "--mode", "metadata", "--spec",
                                         "production"], capture_output=True, text=True).stderr
                self.assertIn("verify open failed", loader)  # with the revision confirmed, at the stores that are not there
                self.assertEqual("[source_revision]" not in loader, confirmed, loader)
                entry = cli.pin(REPO)[0]
                self.assertEqual(not (cli.other_revision(d, entry) or cli.unconfirmed_revision(d, entry)), confirmed)

    def test_unconfirmed_directory_is_not_ready(self):
        self.model()
        with patch.object(cli, "say") as said:
            self.prepare()  # made all the same: the fixture's registry spec pins no revision
        command = f"hf download {REPO} --revision {PIN} --local-dir '{self.ckpt}'"
        self.assertRegex(said.call_args_list[0].args[0], f"Metal cannot confirm .*{re.escape(command)}")

        def refused(stores):
            before = self.files(self.ckpt, self.experts, self.resident)
            ready = self.listed()[str(self.ckpt)]
            self.assertRegex(ready, f"^no: Metal cannot confirm that this is {REPO} at its pinned {PIN[:7]}")
            self.assertIn(command, ready)
            checks = self.doctor(self.ckpt)
            self.assertEqual((checks["model"]["status"], checks["copies"]["status"]), ("FAIL", stores))
            self.assertIn(command, checks["model"]["fix"])
            self.assertEqual(doctor.verdict(checks.values())[0], 2)
            self.assertEqual(self.files(self.ckpt, self.experts, self.resident), before)
        refused("ok")
        self.note(self.ckpt, PIN, PIN, when=0)
        refused("ok")
        with patch.object(backends, "SYSTEM", "Linux"):  # the other backends ask for no such evidence
            self.assertNotIn("confirm", self.listed()[str(self.ckpt)])
        self.note(self.ckpt, PIN, PIN)
        self.assertEqual(self.listed()[str(self.ckpt)], "yes")
        checks = self.doctor(self.ckpt)
        self.assertEqual((checks["model"]["status"], checks["copies"]["status"]), ("ok", "ok"))
        shutil.rmtree(self.experts)
        shutil.rmtree(self.resident)
        self.assertRegex(self.listed()[str(self.ckpt)], "^yes, after its copies are made")
        shutil.rmtree(self.ckpt / ".cache")
        refused("note")

    def test_download_takes_the_pin_and_counts_only_its_files(self):
        import huggingface_hub
        self.model()
        old = self.snapshot(OLD, b" ")
        shared = [p for p in self.ckpt.rglob("*") if p.is_file()]
        large = 100 * 10 ** 9  # each revision has a file of this size that the other lacks (here a sparse one)
        blob = Path(cli.repo_cache(REPO)) / "blobs" / ("e" * 64)
        blob.touch()
        os.truncate(blob, large)
        (old / "old.safetensors").symlink_to(blob)
        siblings = [SimpleNamespace(size=p.stat().st_size, blob_id="git", lfs=SimpleNamespace(sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
                    for p in shared] + [SimpleNamespace(size=large, blob_id="git", lfs=SimpleNamespace(sha256="f" * 64))]
        calls = []

        class Hub:
            def model_info(self, repo, revision=None, files_metadata=False):
                return SimpleNamespace(siblings=siblings, sha={None: OLD, "main": OLD}.get(revision, revision))

        def download(repo, revision=None):
            calls.append(revision)
            return str(self.snapshot(revision))
        with patch.dict(os.environ, HF_HUB_OFFLINE=""), patch.object(huggingface_hub, "HfApi", Hub), \
                patch.object(huggingface_hub, "snapshot_download", download):
            with self.assertRaisesRegex(SystemExit, f"--revision main is {OLD[:7]}"):
                cli.resolve(REPO, "main", metal=True)
            self.assertEqual(calls, [])
            self.assertEqual(cli.other_blobs(REPO, PIN, [str(old)]), large + (old / "config.json").stat().st_size)
            with patch.object(cli, "free_gb", return_value=200), self.assertRaisesRegex(SystemExit, "needs about 250 GB free .* 0 GB of it"):
                cli.resolve(REPO, metal=True)
            self.assertEqual(calls, [])
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                path = cli.resolve(REPO, metal=True)[0]
        self.assertEqual((calls, Path(path).name), ([PIN], PIN))
        self.assertIn(f"{old} holds revision {OLD[:7]}", err.getvalue())
        self.assertNotIn("takes the newer one", err.getvalue())

    def verify(self):
        """What the loader's own checks say of the stores: the error line, or "" when they fit."""
        tool = STBL / "build/metal/weights/verify"
        r = subprocess.run([str(tool), "--ckpt", str(self.ckpt), "--mode", "metadata", "--spec", "registry"], capture_output=True, text=True)
        self.assertEqual(r.returncode == 0, "open failed" not in r.stderr, r.stderr)
        return "" if r.returncode == 0 else r.stderr

    def test_finished_stores_of_a_changed_checkpoint(self):
        self.model()
        self.note(self.ckpt, PIN, PIN)
        self.prepare()
        steps = cli.require_metal_model(str(self.ckpt))
        config, shard = self.ckpt / "config.json", self.ckpt / fixture.SHARDS[0]
        data = shard.read_bytes()
        n = 8 + int.from_bytes(data[:8], "little")
        header = json.dumps(dict(reversed(json.loads(data[8:n]).items())), separators=(",", ":")).encode().ljust(n - 8)
        stores = self.files(self.experts, self.resident)
        # Both changes keep every size: only the manifests' CRC-32Cs tell. The verifier is the judge of what a load refuses.
        for file, changed, field, why in ((config, config.read_bytes() + b" \n", "config_crc32c", "another config.json"),
                                          (shard, data[:8] + header + data[n:], "header_crc32c", f"another {shard.name}")):
            with self.subTest(file=file.name):
                original = file.read_bytes()
                file.write_bytes(changed)
                self.assertIn(field, self.verify())
                self.assertEqual({st for _, st, _ in cli.copies_state(str(self.ckpt), steps, metal=True)}, {"stale"})
                if file is shard:
                    self.assertEqual(len(original), len(changed))
                self.assertEqual({st for _, st, _ in cli.copies_state(str(self.ckpt), steps)}, {"done"})  # the other backends'
                for command in (self.prepare, lambda: cli.convert_model([str(self.ckpt)])):
                    with patch.object(subprocess, "Popen", side_effect=AssertionError("converted")), \
                            patch.object(cli, "try_lock", side_effect=AssertionError("locked")), \
                            self.assertRaisesRegex(SystemExit, f"{why}.*move that directory away"):
                        command()
                self.assertRegex(self.listed()[str(self.ckpt)], f"^no: Metal requires both stores.*{why}")
                copies = self.doctor(self.ckpt)["copies"]
                self.assertEqual(copies["status"], "FAIL")
                self.assertIn(why, copies["now"])
                file.write_bytes(original)
                self.assertEqual(self.verify(), "")
        self.assertEqual(self.files(self.experts, self.resident), stores)
        # The checkpoint as it was, on a volume that cannot be written and has no locks: ready, with nothing built or locked.
        dirs = [self.experts, self.resident, self.ckpt, self.root]
        self.lib.touch()
        for d in dirs:
            self.addCleanup(d.chmod, 0o755)
            d.chmod(0o555)
        with patch.object(subprocess, "Popen", side_effect=AssertionError("built")), \
                patch.object(cli, "try_lock", side_effect=AssertionError("locked")):
            self.prepare()
            self.assertEqual(self.listed()[str(self.ckpt)], "yes")
            checks = self.doctor(self.ckpt)
            self.assertEqual((checks["model"]["status"], checks["copies"]["status"]), ("ok", "ok"))

    def test_doctor_list_and_blocked_conversion(self):
        self.model()
        self.lib.touch()
        host = doctor.Host()
        host.system = lambda: ("Darwin", "25", "arm64")
        host.lib_error = lambda lib: None
        host.free_bytes = lambda path: 0
        with patch.object(cli, "free_gb", return_value=0):
            with self.assertRaisesRegex(SystemExit, "GB short"):
                self.prepare()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cli.list_models([])
            self.assertIn("ready   no: Metal requires", output.getvalue())
            self.assertIn("engine: Metal", output.getvalue())
            checks = {r["check"]: r for r in doctor.Doctor(host).run(str(self.ckpt))}
            self.assertEqual(checks["copies"]["status"], "FAIL")
            self.assertNotIn("io_uring", checks)
        self.lib.unlink()  # not built yet: still no word of running from the checkpoint's own weights
        host.free_bytes = lambda path: 500e9
        checks = {r["check"]: r for r in doctor.Doctor(host).run(str(self.ckpt))}
        self.assertEqual((checks["engine"]["status"], checks["copies"]["status"]), ("FAIL", "note"), checks)
        self.assertIn("before loading", checks["copies"]["now"])
        with patch.dict(os.environ, STBL_F11_RES="0"), self.assertRaisesRegex(SystemExit, "STBL_F11_RES"):
            self.prepare()
        fd = cli.try_lock(str(self.ckpt))
        try:
            with self.assertRaises(SystemExit) as e:
                self.prepare()
            self.assertEqual(e.exception.code, 8)
        finally:
            os.close(fd)
        self.assertFalse(self.experts.exists())

    def test_engine_line_without_a_model(self):
        """The default checkpoint can be a model that Metal does not run. That says nothing about the engine that is built."""
        self.lib.touch()
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text('{"model_type": "deepseek_v41"}')
        host = doctor.Host()
        host.system = lambda: ("Darwin", "25", "arm64")
        host.lib_error = lambda lib: None
        with patch.dict(os.environ, STBL_OFFICIAL=str(self.ckpt)):
            with contextlib.redirect_stdout(io.StringIO()) as listed:
                cli.list_models([])
            self.assertIn(f"engine: Metal ({self.lib})", listed.getvalue())
            self.assertEqual({r["check"]: r["status"] for r in doctor.Doctor(host).run()}["engine"], "ok")
            self.assertIsNone(backends.pick().lib)  # run and serve load the default checkpoint


if __name__ == "__main__":
    if sys.argv[1:2] == ["--load"]:
        load_child()
    else:
        unittest.main()
