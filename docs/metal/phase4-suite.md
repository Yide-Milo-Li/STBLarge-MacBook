# Phase 4.3: checks 1 and 2 on the M5 Pro

**Both checks pass on the M5 Pro. Without drafts the short speed check runs at 22.47 tokens a second, with 0.49% between two rounds.** Two runs of check 1 give the same 256 tokens and the same logits, and their files are the same bytes as those [Phase 4.1.8 archived](phase4-m5pro-decode.md#check-1). No CUDA files exist to compare with and no M5 Ultra has run the checks, so both comparisons are pending.

The [session directory](phase4-suite-m5pro/session.md) holds the reports, token IDs, top logits and logs.

## What ran

[Checks 1 and 2](../../CONTRIBUTING.md#checks-before-you-open-a-pull-request) through the [session runner](phase5-suite.md) at `84d7c7b`, on 2026-12-22. The machine was a 48 GiB Apple M5 Pro on macOS 27.3 with AC power, no thermal warning and no other measurement running, at a load average between 2 and 4. The engine ran at its defaults, which [Phase 4.2 kept](phase4-device-comparison.md): 5,120 expert slots, LRU, no prefetch and 8 readers, with the prompt in blocks of up to eight positions. Drafts were off. Every run was a new process with an empty expert cache.

## Check 1

`compare.py` ends with `same 256 tokens; worst max|dlogit| 0.0000, worst KL 0.00e+00`.

Both files have the SHA-256 `bf925f17…67ff`, which is also that of the two files of Phase 4.1.8. The kernels, the cache and the prompt's block forwards added since then changed no logit bit on this prompt.

## Check 2

512 tokens a sample. The second round reversed the order of the samples:

| Sample | Decode, round 1 | Decode, round 2 | Spread | Misses a token | Prompt |
|---|---:|---:|---:|---:|---:|
| `c-hashtable` | 21.638 tok/s | 21.654 tok/s | 0.07% | 12.21 | 60 tokens at 18.1 tok/s |
| `en-story` | 23.245 tok/s | 23.360 tok/s | 0.49% | 6.24 | 53 tokens at 17.7 and 17.9 tok/s |
| mean | 22.442 tok/s | 22.507 tok/s | | | |

The token files of the two rounds are the same bytes. No run has a timing flag: nothing was compressed, swapped or paged out while a sample ran. The lowest free memory in a run was 0.23 to 0.26 GiB.

This is not the figure upstream reports for a model, which includes drafts. The [paired mode](phase5-suite.md) of the runner measures drafts on this engine.

## Pending

| Comparison | State |
|---|---|
| Tokens against a CUDA host | Pending. No CUDA run of these samples has been supplied. `run_suite_session.py parity DIR --cuda CUDA_OUT` compares one |
| Checks 1 and 2 on an M5 Ultra | Pending. Not requested yet |
| Every expert resident on a real checkpoint | Pending. It needs 10,240 slots, 45 GB, which the M5 Pro does not hold |

`make -C stbl/metal/engine resident-session`, the command for the last row, was tried on the M5 Pro with `MOST_SLOTS=5120`. It skipped 10,240 and 6,861 slots as asked and ran 4,096 and 2,048 on the [chat route](phase4-m5pro-decode.md#the-traces) ([report](phase4-m5pro-resident-trial.json)):

| Slots | Misses a token after position 260 | Median token | Compressed or swapped out |
|---:|---:|---:|---:|
| 4,096 | 16.4 | 47.0 ms | 0 |
| 2,048 | 56.5 | 66.1 ms | 0 |

The run at 4,096 slots took 115 seconds and ended before the 120 seconds the script counts as warm-up, so its `fits` is null. `ARGS="--warm-seconds 60"` avoids that. The parallel CRC is on at 2,048 slots and off at 4,096, so the two times do not compare the capacities alone. Loading every expert before the first token has run on the device with a [small fixture](../../stbl/metal/engine/Makefile) only (`test-resident`).

## Host tests on the Mac

A first attempt at `79ded6c` stopped before the checks: nine cases of `stbl/test_cli_errors.py` failed on macOS. They give DeepSeek and Hy4 a stand-in CUDA library, and since `1cc6877` a library named with `--lib` on macOS is taken as Metal's, which refuses those models. `84d7c7b` runs these cases as on Linux on every host, and does the same for `test_cli_run.py`. In the session's checkout both passed, as did the tests of the session runner, the server's entry points and the suite's recovery, and `test-state` with the real checkpoint.

## Limits

- One machine, one session, two samples. Times of different sessions do not compare.
- The measured revision does not have `2a440ca`, which groups the experts of positions that share a forward. Its [report](forward-f11-columns.md) found the same output bits. Decode without drafts has one position a forward, and the prompt's rate may differ.
- Check 3, the full suite, belongs to Phase 5.

## Check the archive

```sh
python3 -B tests/metal/decode/run_suite_session.py check docs/metal/phase4-suite-m5pro --require-valid-timing
```

It compares the files with their recorded hashes and recomputes the summary. Check 1's two `.npz` files, 254 MB each, stayed on the measuring machine, and `check1.json` records their hash. A new session:

```sh
python3 scripts/bench_suite.py fetch --bench "$BENCH"
python3 scripts/bench_suite.py build --bench "$BENCH" --model "$CKPT"
make -C stbl/metal/engine install
make -C stbl/metal/engine check1 CKPT="$CKPT" SESSION="$SESSION"
make -C stbl/metal/engine check2 CKPT="$CKPT" BENCH="$BENCH" SESSION="$SESSION"
```
