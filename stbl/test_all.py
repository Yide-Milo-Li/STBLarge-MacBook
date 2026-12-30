"""Every test that needs no GPU, no weights and no download, one after the other, each in a process of its own. The last line names
those that failed (an exit status other than 0), and the exit status is then 1. usage: test_all.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = ["test_testdata.py", "test_cli_args.py", "test_cli_errors.py", "test_switches.py", "test_qwen_base.py --cpu", "test_qwen_chat.py",
         "test_constraints.py", "test_serve.py", "test_serve_conc.py", "test_serve_security.py", "test_cli_run.py", "test_vision.py",
         "test_vision_serve.py", "test_cli_images.py", "test_doctor.py", "test_cluster_key.py", "test_backends.py", "test_mistral_chat.py",
         "test_mistral_native.py", "test_mistral_security.py", "test_mistral_serve.py", "test_mistral_images.py"]


def main():
    failed = []
    for t in TESTS:
        print(f"== {t}", flush=True)
        name, *args = t.split()
        if subprocess.run([sys.executable, os.path.join(HERE, name), *args], cwd=os.path.dirname(HERE)).returncode:
            failed.append(t)
    print(f"test_all: {len(failed)} of {len(TESTS)} failed" + (": " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
