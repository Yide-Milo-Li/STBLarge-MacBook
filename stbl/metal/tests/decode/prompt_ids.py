"""Writes the token IDs of a chat prompt as stbl/run.py feeds them, one a line, for
stbl/metal/tests/decode/decode.cpp.

  prompt_ids.py --model DIR --out FILE (--prompt TEXT | --sample NAME) [--system TEXT]

The IDs are those of run.py: the checkpoint's tokenizer and its model's chat format
(stbl/model_registry.py). --sample takes a prompt and the system prompt of the original five of
scripts/bench_suite.py (c-hashtable, py-lru, zh-essay, en-story, chat). Needs the tokenizers
package, as run.py does.
"""
import argparse
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "stbl"))


def suite_prompts():
    """PROMPTS and SYSTEM of scripts/bench_suite.py, read from its source: importing it would
    start the suite's own setup."""
    tree = ast.parse((REPO / "scripts" / "bench_suite.py").read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("PROMPTS", "SYSTEM"):
                found[node.targets[0].id] = ast.literal_eval(node.value)
    return found["PROMPTS"], found["SYSTEM"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--prompt")
    which.add_argument("--sample")
    p.add_argument("--system", default="")
    args = p.parse_args()

    prompt, system = args.prompt, args.system
    if args.sample:
        prompts, suite_system = suite_prompts()
        if args.sample not in prompts:
            sys.exit(f"no sample {args.sample}: one of {', '.join(prompts)}")
        prompt, system = prompts[args.sample], system or suite_system

    import model_registry
    import run

    ckpt = run.use_model(args.model)
    fmt = model_registry.Format(ckpt)
    tok = run.Tok(ckpt)
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    ids = fmt.encode_ids(messages, "chat", tok)
    args.out.write_text("".join(f"{int(t)}\n" for t in ids))
    print(f"{len(ids)} prompt tokens, eos {sorted(int(t) for t in tok.eos_ids)}")


if __name__ == "__main__":
    main()
