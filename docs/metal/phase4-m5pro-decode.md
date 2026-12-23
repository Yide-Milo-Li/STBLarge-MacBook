# Phase 4.1.8 and 4.1.9 — check 1 and the first decode times on the M5 Pro

For later work on the same device, see the [post-merge comparison](m5pro-integration.md),
the [attention report](m5pro-attention.md) and the [compute and cache comparison](m5pro-compute-cache.md).
The results below are those of the revisions they name.

**`stbl/run.py` runs Qwen4-35B-A3B on the Metal engine, and two runs give the same 256 tokens with the same logits.** On Apple M5 Pro a token takes 44 to 46 ms at the median once the cache has been filled, about 22 tokens a second, with 5,120 slots and ten misses a token. Three real route traces of 2,048 decode tokens each are captured. The [archive](phase4-m5pro-decode.json) holds every number below.

Two things are not done. The decode time is 7 to 9 ms above the Phase 3 estimate after the reads are taken out, and the time sits between a submission's commit and its completion, outside the GPU's own time. And two of the fifteen tests that need no GPU fail on this Mac, on `main` as on this branch. They have passed on the Mac [since](#the-tests-that-need-no-gpu).

## What was added

| File | Content |
|---|---|
| [`stbl_api.cpp`](../../stbl/metal/engine/stbl_api.cpp) | The C entry points `run.py` loads, with the CUDA engine's signatures: open, close, step, prefill, the counters and timings, the per-layer dump |
| [`test_api.cpp`](../../tests/metal/decode/test_api.cpp) | 16 positions fed three ways through the entry points, the refusals, the counters and the dumps |
| [`route_trace.h`](../../stbl/metal/cache/route_trace.h) | Trace version 2: the sample's name and each position's token fed and chosen. Version 1 files still read, and a trace without tokens is written as version 1, byte for byte as before |
| [`decode.cpp`](../../tests/metal/decode/decode.cpp) | `--trace` captures a trace with look-ahead scores, `--passes` times later passes on the cache the first one left, and every submission's time is kept |
| [`prompt_ids.py`](../../tests/metal/decode/prompt_ids.py) | A chat prompt as the token IDs `run.py` feeds |

`make -C stbl/metal/engine install` builds the library and copies it to `stbl/libstbl.so`, where `run.py` looked at these revisions. It now installs `stbl/libstbl-metal.dylib`, the name `stbl/backends.py` looks for first, and leaves `stbl/libstbl.so` alone. It opens with 5,120 slots when the caller names no capacity, and since Phase 5 with [4,096 above 16,384 positions](phase5-capacity.md#verify-the-m5-pro-scan-offline) on this machine. `STBL_METAL_ROOT` names the directory of the kernels when the library is moved away from its source tree.

## Check 1

```sh
python3 stbl/run.py a.npz --model "$CKPT" --tokens 256 --prompt "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
python3 stbl/run.py b.npz --model "$CKPT" --tokens 256 --prompt "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
python3 scripts/compare.py a.npz b.npz
```

`compare.py` ends with `same 256 tokens; worst max|dlogit| 0.0000, worst KL 0.00e+00`. The two files are the same bytes. Upstream `main` has no Metal engine, so both runs are this branch's, which [upstream accepts on Apple Silicon](https://github.com/joyzhang14-14/STBLarge/discussions/22#discussioncomment-20518268).

The 256 tokens are those the decode test of [Phase 4.1.6](phase4-decode-loop.md) produced for the same prompt, where every third position was checked operation by operation. A third run after the branch was rebased onto another session's change to the MoE kernels gave the same tokens and the same logits again.

`run.py` reported 18.1, 19.9 and 21.4 tokens a second for the three runs, with 10.2 misses a token, and loaded the model in 8 to 10 seconds. It fed the prompt one token at a time, because the engine had no batched prefill. Since `b463f62` `stbl_prefill` takes up to eight positions a forward.

With `STBL_DUMP` and `STBL_DUMP_ROUTES` set, a run of 8 tokens wrote the four streams after every layer as FP32 and the routes in rank order: 65,536,000 and 64,000 bytes for 50 positions, the sizes the CUDA engine's layout gives. On the CPU stand-in of the dispatcher those files equal the host decode's streams and routes. No CUDA capture exists to compare them with.

### The entry points

`test_api` feeds 16 positions as a prefill with single steps, as one `stbl_step_n`, and through a second model opened beside the first. The three give the same tokens and logits. It also checks the refusals, each with its message in `stbl_error`: a missing checkpoint, a token outside the vocabulary, a position past the context, a rollback further than the engine keeps, and the draft calls, which the engine did not have. The rollback of a partial block and [MTP drafts](phase5-host.md#mtp-through-the-metal-api) came later. And it checks that the counters `run.py` prints add up. It passed on the device at both revisions. On the stand-in it also compares with the host decode, and passed there under ASan and UBSan.

### The tests that need no GPU

The fifteen tests of [CONTRIBUTING.md](../../CONTRIBUTING.md) ran on the Mac with Python 3.15.2. Thirteen pass. Two fail:

| Test | Cases that fail |
|---|---|
| `test_cli_errors.py` | `2 run Ctrl+C during a download` (the CLI reports `KeyError: 'sleep'`) |
| `test_cli_run.py` | `E.download_stopped`, `E.part_not_taken_as_whole`, `E.download_resumed`, `E.conversion_stopped_half_copy_not_made`, `E.conversion_resumed_same_bytes`, `P9.ctrl_c_while_loading` |

They fail with the same cases on `main` at `5c35cda`, on this branch before the engine library is built, and on this branch with the library installed. All seven cases interrupt a download, a conversion or a load. They exercise the command line with a stand-in engine and do not reach the Metal code. Why they fail on macOS was not looked into here.

Under WSL the same seven cases fail when the tests inherit an ignored SIGINT, and `78870fd` restores the handler in their children. Whether the Mac run above had inherited one is not known. The fifteen tests passed on the Mac for both builds of the [post-merge comparison](m5pro-integration.md#verification-and-limits).

## The traces

Each capture ran the decoder in its time mode with the GD pair, 5,120 slots, 8 readers and no prefetch, and wrote the routes, the look-ahead scores of the next layer and the tokens.

| | Chat | Code | Long document |
|---|---:|---:|---:|
| Sample | `chat` of `scripts/bench_suite.py` | `c-hashtable` of the same | the Phase 4.1.1 boundary capture |
| Prompt tokens | 51 | 60 | 2,053 |
| Decode tokens | 2,048 | 2,048 | 2,048 |
| File | 87.4 MB | 87.8 MB | 170.7 MB |
| Experts used, of 10,240 | 8,067 | 8,954 | 9,386 |
| Experts used in a layer: least, mean, most | 160, 202, 234 | 170, 224, 247 | 202, 235, 254 |
| Share of a route the previous token's route also holds | 42% | 38% | 37% |
| Reuse distance below 512 | 47.1% | 41.8% | 40.9% |
| 512 to 1,023 | 18.6% | 18.2% | 21.2% |
| 1,024 to 2,047 | 17.1% | 17.5% | 16.5% |
| 2,048 to 4,095 | 12.0% | 14.6% | 15.0% |
| 4,096 to 8,191 | 4.1% | 6.5% | 4.8% |
| 8,192 and more | 0 | 0.1% | 0.2% |
| First use | 1.2% | 1.4% | 1.4% |

The statistics cover the decode tokens and start from an empty cache. A [reuse distance](route-trace.md) is the number of distinct experts accessed since the same expert was last accessed, and an LRU cache of that many slots or more hits the access. Layer 19 uses the fewest experts in all three traces.

Each trace touches 79% to 92% of the model's experts within 2,048 tokens, more than the 5,120 slots that fit beside the model on this machine. So no cache state on the Pro serves these workloads without misses. The histogram bounds what capacity can buy: 5% to 8% of the accesses are a first use or return after more than 4,096 other experts, and only 1.2% to 1.6% after more than 8,192. On the device the captures missed 3.1%, 4.8% and 2.4% of their lookups, which is 10.0, 15.3 and 7.7 a token and 44, 67 and 34 MB read a token.

The model's end-of-turn token did not stop a capture. The chat reply ended at position 511 and the long-document reply at position 3,172, and both runs went on with the model's own continuation. The traces record where. The code sample had not ended after 2,048 tokens. A simulator run that wants only the reply can cut the trace there.

A second capture of all three, from another build after the rebase, gave the same trace files, routes and logit hashes byte for byte.

## Token time

The timing runs decode the check 1 prompt and its 256 tokens, 299 positions, three times in one process. The first pass starts from an empty cache. The second and third start again at position 0 on the cache the pass before left. The machine was on AC power with no thermal warning and a load average of 2.2 to 2.9, so it was not idle. Times are in milliseconds a token.

| Revision | Pair | First pass: median, mean, 95th, 99th | Third pass: median, mean, 95th, 99th | GPU median: first, third |
|---|---|---:|---:|---:|
| `30e79fd` | GD | 47.8, 55.8, 93.5, 130.9 | 45.6, 47.4, 59.3, 83.5 | 30.6, 29.4 |
| `30e79fd` | scalar | 52.7, 59.8, 99.2, 135.6 | 50.3, 51.8, 63.6, 88.5 | 36.1, 35.1 |
| `30e79fd` | GD | 48.1, 55.6, 92.1, 132.9 | 44.3, 46.5, 57.7, 82.0 | 30.6, 29.1 |
| `30e79fd` | scalar | 49.7, 57.6, 93.9, 135.5 | 47.7, 49.7, 60.2, 84.2 | 32.4, 32.2 |
| `38fdcdf` | GD | 45.7, 54.0, 93.9, 135.2 | 43.7, 45.8, 56.8, 81.5 | 29.0, 28.8 |
| `38fdcdf` | scalar | 49.2, 57.2, 95.4, 135.4 | 47.4, 49.2, 60.4, 86.1 | 32.4, 32.2 |

The first four rows ran in that order in one session, the last two in another half an hour later. `30e79fd` is the review commit that was measured first, and it is not on the branch. `38fdcdf` holds the same five commits rebased onto [`f0ca8ab`](https://github.com/Yide-Milo-Li/STBLarge-MacBook/commit/f0ca8ab), another session's change to the MoE kernels, and one more that changes a report only. The second pass is within 1.6 ms of the third in every run.

The first pass misses 5,942 of 95,680 lookups, one for each expert the 299 positions use. That is more than the cache holds, so 822 are evicted, and every later pass misses 2,959 again, 9.9 a token. "Warm" on this machine therefore means a full cache and not a cache that holds everything. The first position of a pass from an empty cache takes 600 to 630 ms, which is the largest value of every first pass.

The scalar pair is 2 to 6 ms slower than GD in GPU time. One scalar run read 36 ms where the other two read 32 ms, in the same session as a GD run with the most long submissions (see below).

### The parts of a token

From the first GD run, first pass, median and mean:

| Part | Median | Mean |
|---|---:|---:|
| The 41 submissions, commit to completion | 37.9 | 40.8 |
| of which GPU time | 30.6 | 31.7 |
| Waiting for slots that are being read | 6.1 | 11.7 |
| Checking the leased slots and encoding | 2.2 | 2.2 |
| Cache lookups | 0.46 | 0.49 |
| Route selection on the host | 0.18 | 0.18 |
| Token rows | 0.17 | 0.13 |
| Scanning the logits | 0.15 | 0.14 |

On the later passes the wait for slots falls to 4.2 ms at the median and 6.1 ms at the mean, and the rest stays.

### Against the Phase 3 estimate

Phase 3 expected a token of about 32 to 33 ms at 100% hits, 30 to 31 tokens a second. The measured later passes are 43.7 to 46.3 ms at the median and 45.8 to 47.9 ms at the mean, 21 to 23 tokens a second, with 9.9 misses a token.

The two are not the same condition, because the estimate has no misses. Taking the 4.2 ms of slot waits out leaves 40 to 42 ms, 7 to 9 ms above the estimate:

- **GPU time is at or below the estimate**: 28.7 to 30.6 ms for the GD pair.
- **7.4 to 8.0 ms lie between commit and completion outside the GPU's time**, in every run and for both pairs. That is 0.18 to 0.19 ms for each of the 41 submissions. The estimate counted GPU time and did not count this.
- **The host's own work is 3.2 ms**, most of it encoding.

What the 0.18 ms a submission consists of has not been measured. The candidates are the scheduling of a command buffer after its commit and the wake-up of the thread that waits for it. Fewer submissions a token would shrink it whatever the cause, and that is the first thing for Phase 4.2 to try. An early shared-event signal was tried later and [dropped](m5pro-compute-cache.md#synchronization-experiments). The ten extra submissions past 2,051 positions were [removed](m5pro-attention.md#attention) for single steps.

### The captures

The captures are longer and do more than a timing run: they compute the look-ahead scores and keep the trace. Their times are listed for the tails over 2,000 tokens and are not the decode time.

| Capture | Positions | Wall: median, mean, 95th, 99th | GPU median | Slot wait: median, mean |
|---|---:|---:|---:|---:|
| Chat | 2,099 | 48.7, 50.9, 62.1, 88.6 | 33.1 | 4.3, 6.2 |
| Code | 2,108 | 53.6, 55.5, 70.5, 87.4 | 35.0 | 7.7, 9.4 |
| Long document | 4,101 | 52.8, 54.9, 71.6, 87.7 | 39.0 | 1.4, 4.7 |

The long document runs 46.0 submissions a token in place of 41, because each QSA layer takes two once the context passes 2,051 positions. The second capture's medians were within 2.2 ms of these.

## Long submissions

A submission counts as long when it takes more than twice its layer's median and at least 0.5 ms more in GPU time, or 0.2 ms more in host encoding.

| Run | Long in GPU time | Extra time | Share of GPU time | Between two: submissions, ms (median) |
|---|---:|---:|---:|---:|
| GD, `30e79fd`, first | 333 of 12,259 | 480 ms | 5.1% | 8, 17 |
| Scalar, first | 391 | 539 ms | 5.0% | 14, 18 |
| GD, second | 185 | 250 ms | 2.7% | 24, 35 |
| Scalar, second | 10 | 14 ms | 0.1% | 545, 808 |
| GD, `38fdcdf` | 31 | 46 ms | 0.5% | 247, 396 |
| Scalar, `38fdcdf` | 30 | 44 ms | 0.5% | 230, 400 |
| Chat capture | 271 of 86,539 | 330 ms | 0.5% | 181, 230 |
| Code capture | 1,459 of 86,998 | 1,877 ms | 2.5% | 24, 34 |
| Long-document capture | 4,130 of 188,641 | 5,273 ms | 3.3% | 20, 25 |

They recur in GPU time and not in host encoding: no timing run had more than 3 long encodes or 1 ms of them, and the long-document capture had 23 with 7.5 ms.

They do not belong to particular tokens or layers. Six runs of the same 299 positions had between 10 and 391, a factor of 39. Through the first session the count went 333, 391, 185, 10. The spacing shows no period either in submissions or in elapsed time: the median distance ranges from 8 to 545 submissions, and the shortest distance is one submission in every run, so they also come in bursts. This pattern fits something else using the GPU at times, which the busy machine makes likely, but nothing here measured what. The cause stays open. At its worst it cost 5% of GPU time.

## The GPU time of the earlier report

The [first timings](phase4-decode-loop.md) read 42 to 44 ms of GPU time a token with 2,048 slots, where 32 to 33 ms were expected, and left the gap open. On a quiet machine the same run does not show it:

| Slots | Wall: median, mean, 95th, 99th | GPU: median, mean | Slot wait: median, mean | Lookups that missed |
|---:|---:|---:|---:|---:|
| 2,048 | 60.4, 66.1, 98.5, 126.4 | 31.5, 32.0 | 18.2, 22.5 | 12,419 |
| 5,120 | 46.7, 55.5, 91.6, 135.5 | 29.3, 29.7 | 5.9, 11.8 | 5,942 |

Both are first passes from an empty cache at `38fdcdf`, one after the other. The earlier runs shared the GPU with another session's benchmark, which explains them better than anything in the decoder. The 2 ms between the two rows repeat what Phase 3 saw: GPU time rises with the misses. That cause is still not measured.

## Against the Transformers capture

The only outside reference is the Transformers capture of [Phase 4.1.1](phase4-host-reference.md): the check 1 prompt and eight greedy tokens with their logits, computed on a CPU in the eager forms. No CUDA capture exists.

`scripts/compare.py` on the capture and the device's run ends with `first difference at token 4 (ref margin 0.250); before it worst max|dlogit| 4.1836, worst KL 1.25e-01`.

| Generated token | Capture: token, margin | Device: token, margin | Largest distance of one logit |
|---:|---:|---:|---:|
| 0 | 2, 7.625 | 2, 9.0 | 4.18 |
| 1 | 561, 8.94 | 561, 8.0 | 2.45 |
| 2 | 78812, 1.31 | 78812, 0.94 | 2.07 |
| 3 | 579, 1.0 | 579, 0.25 | 2.03 |
| 4 | 15040, 0.25 | 3746, 0.125 | 1.375 |

At token 4 three candidates are close on both sides:

| Token | Capture | Device |
|---:|---:|---:|
| 15040 | 16.75 | 16.25 |
| 10698 | 16.5 | 16.5 |
| 3746 | 15.875 | 16.625 |

The difference is a near tie that rounding decides. Three findings support that:

- **The margin is two steps of the format.** BF16 logits of this size are 0.125 apart. The capture's winner leads by 0.25 and the device's by 0.125, while single logits of the two sides already differ by 2.0 to 4.2 at the four tokens they agree on.
- **The device's operations are right at these positions.** Positions 43 to 50 were checked operation by operation at `38fdcdf`: 291,398,352 values with positions 0 to 2, one anchored to the device's function values, none unexplained.
- **The forms and the weights are not the cause.** The host decode computes the engine's forms from the same stores and gives all eight of the capture's tokens. The device leaves the host decode through its `exp`, which is 1 ULP off at position 2, as the decode loop report traces.

Which operation at which layer first reverses the two candidates has not been bisected. After token 4 the two sides continue from different tokens, so the capture's last three rows compare nothing.

## Not covered

- **The 0.18 ms a submission.** Located, not explained.
- **What makes a submission long.** Recurs in GPU time without a period. Not measured.
- **The seven command-line cases that failed on macOS.** They failed on `main` too, and [have passed since](#the-tests-that-need-no-gpu).
- **A CUDA capture.** None exists, so the dump has nothing to compare with and the only outside reference is eight tokens long.
- **An idle machine.** No benchmark ran beside these runs, but the desktop did, at a load average above 2. Runs were not alternated often enough to give a noise figure. [Check 2 in Phase 4.3](phase4-suite.md) has since measured it: 0.49%.
- **Prefill.** The prompt was fed a token at a time. This report does not time the forwards of eight positions that came later.
- **Capacity, eviction, prefetch and the reader count.** All runs used 5,120 slots, LRU, no prefetch and 8 readers. Phase 4.2 decides them from the traces.

## Reproduce

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"   # with its stores beside it as $CKPT.f11 and $CKPT.f11res
K="stbl/metal/compute/kernels.metal stbl/metal/compute/kernels_dense.metal stbl/models/qwen4_moe/metal/kernels_qwen4.metal"
make -C stbl/metal/engine ../../build/metal/decode/decode install
make -C stbl/metal/engine test-api CKPT="$CKPT" IDS="$PWD/serial.txt"   # at least 16 token IDs, one a line

# Check 1 is the three commands at the top of this report.

# A capture: the prompt's IDs, then 2,048 tokens of the model's own.
python3 tests/metal/decode/prompt_ids.py --model "$CKPT" --sample chat --out chat.txt
N=$(wc -l < chat.txt)
stbl/build/metal/decode/decode $K --ckpt "$CKPT" --mode time --capacity 5120 --ids chat.txt --forced "$N" --tokens $((N + 2048)) \
    --context 8192 --trace chat.trace --workload chat --sample chat --revision "$(git rev-parse HEAD)" --eos 248044,248046
make -C stbl/metal/cache ../../build/metal/cache/trace_tool
stbl/build/metal/cache/trace_tool stats --trace chat.trace --json chat.stats.json

# Token time: three passes over the check 1 prompt (43 IDs) and 256 tokens.
stbl/build/metal/decode/decode $K --ckpt "$CKPT" --mode time --capacity 5120 --ids serial.txt --forced 43 --tokens 299 --pair gd --passes 3
```

A capture takes 2 to 4 minutes and a timing run of three passes about one. The raw logs, the traces and the `.npz` files stay in the measuring checkout's build directory. The archive records their SHA-256.
