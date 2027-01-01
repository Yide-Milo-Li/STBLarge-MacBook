"""Every test that needs no GPU, no weights and no download, several at a time, each in a process of its own (a test in GROUPS: one
process per group). The last line names those that failed (an exit status other than 0), and the exit status is then 1.
usage: test_all.py [-j N] [-v]"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = ["test_testdata.py", "test_cli_args.py", "test_cli_errors.py", "test_switches.py", "test_qwen_base.py --cpu", "test_qwen_chat.py",
         "test_constraints.py", "test_serve.py", "test_serve_conc.py", "test_serve_security.py", "test_cli_run.py", "test_vision.py",
         "test_vision_serve.py", "test_cli_images.py", "test_doctor.py", "test_cluster_key.py", "test_backends.py", "test_mistral_chat.py",
         "test_mistral_native.py", "test_mistral_security.py", "test_mistral_serve.py", "test_mistral_images.py"]
GROUPS = ["test_serve.py", "test_serve_conc.py", "test_cli_run.py"]  # --list prints the groups, --only runs one
# These start first (all that begin so), or the last one to start would run on alone.
LONG = ["test_cli_images.py", "test_cli_run.py --only chat", "test_cli_run.py --only fetch", "test_serve.py --only calls",
        "test_serve.py --only reasoning", "test_serve.py --only stop_think", "test_serve.py --only sample", "test_serve_conc.py --only mutants",
        "test_serve_conc.py --only prefill_order.mutants", "test_serve_conc.py --only features.mutants", "test_cli_errors.py"]
STOPPED = []  # the signal that ends the run


def signal_group(p, sig):
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError):  # (macOS: EPERM for a group that has just ended)
        pass


def status_line(text):
    """The terminal's last line, until the next one."""
    if sys.stdout.isatty():
        width = shutil.get_terminal_size().columns - 1
        print("\r" + text[:width].ljust(width) + "\r", end="", flush=True)


def run(tasks, jobs, done):
    """Runs the tasks in their order, `jobs` at a time, each with a temporary directory of its own; done(task, exit status, seconds,
    output) after each. No process of theirs and no temporary file is left when it returns."""
    todo, running, shown = list(tasks), {}, 0
    with tempfile.TemporaryDirectory(prefix="stbl-", ignore_cleanup_errors=True) as root:
        try:
            while (todo or running) and not STOPPED:
                while todo and len(running) < jobs:
                    task = todo.pop(0)
                    name, *args = task.split()
                    env, out = {**os.environ, "TMPDIR": tempfile.mkdtemp(prefix="", dir=root)}, tempfile.TemporaryFile(dir=root)
                    # A session of its own: a signal to its group reaches what the test has started too, and the terminal's Ctrl+C only
                    # this process. (-u: what it prints to stdout and stderr stays in order)
                    p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, name), *args], cwd=os.path.dirname(HERE), env=env,
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                    running[p] = task, time.monotonic(), out
                for p in [p for p in running if p.poll() is not None]:
                    task, t0, out = running.pop(p)
                    signal_group(p, signal.SIGKILL)  # (what it has left running)
                    out.seek(0)
                    status_line("")
                    done(task, p.returncode, time.monotonic() - t0, out.read().decode(errors="replace"))
                    shown = 0
                if (now := time.monotonic()) - shown > 1:
                    shown = now
                    status_line(f"{len(todo)} to start; running: " + ", ".join(f"{t} ({now - t0:.0f} s)" for t, t0, _ in running.values()))
                time.sleep(0.02)
        finally:
            for p in running:  # Ctrl+C first: a test may have processes in other sessions, which only it can end
                signal_group(p, signal.SIGINT)
            end = time.monotonic() + 3
            while time.monotonic() < end and any(p.poll() is None for p in running):
                time.sleep(0.02)
            for p in running:
                signal_group(p, signal.SIGKILL)
                p.wait()
            status_line("")


def main():
    # Half of the CPUs: a test is a server and its clients, more than one thread at times, and some checks measure seconds.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=max(1, cpus // 2), help="processes at a time (default here: %(default)s)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the output of the tests that pass too")
    a = ap.parse_args()
    if a.jobs < 1:
        ap.error("--jobs: at least 1")
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(s) != signal.SIG_IGN:
            signal.signal(s, lambda n, frame: STOPPED.append(n))
        elif s == signal.SIGINT:  # a script's background job: it stays ignored here, but not in the tests (some send it to their children)
            signal.signal(s, lambda n, frame: None)
    sys.stdout.reconfigure(errors="replace")
    groups, failed = {}, []

    def done(task, status, seconds, out):
        name = task.split()[0]
        if task.endswith(" --list"):
            groups[name] = [] if status else out.split()
            if groups[name]:
                return
            status = status or "0, no groups"
        print(f"== {task}: {f'FAILED (exit status {status}), ' if status else ''}{seconds:.1f} s", flush=True)
        if status:
            failed.append(task)
        if status or a.verbose:
            print(out, flush=True)
    run([f"{t} --list" for t in TESTS if t in GROUPS], a.jobs, done)
    tasks = [x for t in TESTS for x in ([f"{t} --only {g}" for g in groups.get(t, [])] if t in GROUPS else [t])]
    run(sorted(tasks, key=lambda t: next((i for i, x in enumerate(LONG) if t.startswith(x)), len(LONG))), a.jobs, done)
    if STOPPED:
        print("test_all: stopped")
        return 128 + STOPPED[0]
    if failed:
        print("To run only what failed:", *(f"python3 stbl/{t}" for t in failed), sep="\n  ")
    tests = [t for t in TESTS if any(f.split()[0] == t.split()[0] for f in failed)]
    print(f"test_all: {len(tests)} of {len(TESTS)} failed" + (": " + ", ".join(tests) if tests else ""))
    return 1 if tests else 0


if __name__ == "__main__":
    sys.exit(main())
