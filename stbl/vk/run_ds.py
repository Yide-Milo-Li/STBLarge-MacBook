#!/usr/bin/env python3
"""Official DeepSeek-V4.1-Flash-1214 tokenizer + single/multi-turn chat runner for the Linux Vulkan ds_cli."""
import argparse
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to DeepSeek-V4.1-Flash-1214 checkpoint dir")
    ap.add_argument("--prompt", action="append", required=True, help="User prompt text (repeat for multi-turn)")
    ap.add_argument("--mode", default="chat", help="chat | thinking | thinking:low | thinking:high")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--headroom-gib", type=float, default=6.0)
    ap.add_argument("--max-slots", type=int, default=0)
    ap.add_argument("--spec", action="store_true", help="Enable official DSpark 3-block dynamic speculative decoding")
    ap.add_argument("--spec-fixed", type=int, default=0, help="Fixed DSpark draft count (1..5)")
    ap.add_argument("--no-lookahead", action="store_true", help="Disable next-layer lens router lookahead")
    ap.add_argument("--prefill-batch", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 = full vocab)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ds-cli", default=os.path.join(os.path.dirname(__file__), "build/ds_cli"))
    ap.add_argument("--spv-dir", default=os.path.join(os.path.dirname(__file__), "build/shaders"))
    ap.add_argument("--meta-dir", default=os.path.join(os.path.dirname(__file__), "../meta"))
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))

    ch = None
    eos_id = 1
    stbl_ds_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/deepseek_v41"))
    if os.path.isfile(os.path.join(args.model, "encoding", "encoding.py")) and os.path.isdir(stbl_ds_dir):
        try:
            sys.path.insert(0, stbl_ds_dir)
            import chat as ds_chat  # type: ignore
            ch = ds_chat.Chat(args.model)
            eos_enc = tok.token_to_id(ch.eos_token)
            if eos_enc is not None:
                eos_id = int(eos_enc)
        except Exception as e:
            print(f"[run_ds] chat.py fallback ({e})", file=sys.stderr)

    def encode_msgs(msgs):
        if ch is not None:
            if hasattr(ch, "encode_ids"):
                return list(ch.encode_ids(msgs, thinking_mode=args.mode))
            txt = ch.encode(msgs, thinking_mode=args.mode)
            return tok.encode(txt, add_special_tokens=False).ids
        joined = "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"
        return [0] + tok.encode(joined, add_special_tokens=False).ids

    cmd = [
        args.ds_cli,
        "--model", args.model,
        "--spv", args.spv_dir,
        "--meta", args.meta_dir,
        "--max-tokens", str(args.max_tokens),
        "--ctx", str(args.ctx),
        "--headroom", str(args.headroom_gib),
        "--eos", str(eos_id),
        "--prefill-batch", str(args.prefill_batch),
        "--temp", str(args.temp),
        "--top-k", str(args.top_k),
        "--seed", str(args.seed),
    ]
    if args.max_slots > 0:
        cmd += ["--max-slots", str(args.max_slots)]
    if args.spec_fixed > 0:
        cmd += ["--spec-fixed", str(args.spec_fixed)]
    elif args.spec:
        cmd += ["--spec"]
    if args.no_lookahead:
        cmd += ["--no-lookahead"]

    if len(args.prompt) == 1:
        ids = encode_msgs([{"role": "user", "content": args.prompt[0]}])
        cmd += ["--tokens", ",".join(str(x) for x in ids)]
        print(f"[run_ds] mode={args.mode} prompt_tokens={len(ids)} eos={eos_id} temp={args.temp} top_k={args.top_k}", file=sys.stderr)
        res = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        if res.returncode != 0:
            sys.exit(res.returncode)
        for line in res.stdout.splitlines():
            if line.startswith("TOKENS:"):
                gen_ids = [int(x) for x in line[7:].split(",") if x.strip()]
                print(tok.decode(gen_ids, skip_special_tokens=False))
                return
        print(res.stdout)
        return

    # Multi-turn warm-cache interactive session over a single live ds_cli process
    cmd += ["--interactive"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None
    msgs = []
    kv_tokens = []  # exact token IDs committed in ds_cli's live KV cache
    try:
        for ti, ptxt in enumerate(args.prompt):
            msgs.append({"role": "user", "content": ptxt})
            full_ids = encode_msgs(msgs)
            if ti > 0 and len(kv_tokens) > 0 and full_ids[:len(kv_tokens)] == kv_tokens:
                delta = full_ids[len(kv_tokens):]
                reused = True
            else:
                if ti > 0 and len(kv_tokens) > 0:
                    print("[run_ds] KV prefix diverged (chat template mutated prior turn) -> RESET KV (expert cache stays warm!)", file=sys.stderr)
                    proc.stdin.write("RESET\n")
                    proc.stdin.flush()
                    kv_tokens.clear()
                delta = full_ids
                reused = False
            print(f"[run_ds] === Turn {ti + 1}/{len(args.prompt)} (kv_reused={reused}, kv_prefix={len(kv_tokens)}, delta_prompt={len(delta)} tok) ===", file=sys.stderr)
            proc.stdin.write("PROMPT:" + ",".join(str(x) for x in delta) + "\n")
            proc.stdin.flush()
            out_line = proc.stdout.readline()
            if not out_line.startswith("TOKENS:"):
                raise RuntimeError(f"Unexpected ds_cli output: {out_line!r}")
            gen_ids = [int(x) for x in out_line[7:].strip().split(",") if x.strip()]
            reply_txt = tok.decode(gen_ids, skip_special_tokens=False)
            print(f"=== Turn {ti + 1} ===\n{reply_txt}\n")
            msgs.append({"role": "assistant", "content": reply_txt})
            # Exact ds_cli KV invariant: delta + gen_ids[:-1] are committed; gen_ids[-1] is unconsumed
            kv_tokens.extend(delta)
            if len(gen_ids) > 1:
                kv_tokens.extend(gen_ids[:-1])
        proc.stdin.write("EXIT\n")
        proc.stdin.flush()
        rc = proc.wait()
        if rc != 0:
            sys.exit(rc)
    finally:
        if proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    main()
