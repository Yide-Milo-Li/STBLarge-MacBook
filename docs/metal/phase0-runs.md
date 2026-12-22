# Running the Phase 0 benchmark

`metal/bench/phase0_bench.mm` measures a machine: memory bandwidth, the Phase 0 scalar GEMV kernels, the drive, and what they cost each other. The [M5 Pro baseline](phase0-m5pro-baseline.md) is one run of its first version. This page covers running it again, on that machine or another one, without losing a result or leaving files behind.

```sh
make -C metal            # build
make -C metal run        # the full run: 8 GiB pread file, about 28 GiB of scratch
make -C metal session    # every configuration three times, with a manifest and a summary
make -C metal test-host  # the file handling and the budget, no Metal needed
make -C metal test-session  # the session tooling against a stand-in benchmark, no Metal needed
make -C metal test-runs  # the benchmark itself in short runs; a Mac, a few minutes, 30 GiB free
```

## Results

Every run writes one new file, `phase0-<device>-<RAM>gb-<UTC time>-p<pid>.json`. `make run` puts it under `metal/runs/`, which is ignored by git and survives `make clean`. A direct call puts it under `--out-dir` (`phase0-runs` by default). The name comes from the device the run found, and the file is created with `O_EXCL`, so two runs never share one.

`--json PATH` names the file instead, and the run refuses a PATH that exists. The first version's `make run` passed the path of [phase0-m5pro-results.json](phase0-m5pro-results.json) and overwrote that file every time. With `--overwrite`, the run writes and syncs a temporary file in the same directory, then renames it over the old result. This requires write access to the directory. The target must be a regular file. The run refuses symlinks and any path that refers to the `--io-file` input.

The file is reserved before the long suites start, so a path that cannot be written fails at once. A run that fails afterwards removes its empty file.

A result has `status`, which is `ok` or `failed`. A failed correctness gate is a result: the run writes it with the failing case, skips the suites after it and exits 1. Other fatal errors (an I/O error, an allocation that fails) end the run with a message and no result.

## Scratch files

The default SSD and contention suites need up to 28 GiB for scratch. They write an 8 GiB pread file (`--io-file-gb`) and one 20 GiB file for MTLIO at a time. They go into a directory the run makes for itself under `--io-dir` (`/tmp`). The run checks the free space first and stops if the files would not fit with 1 GiB to spare.

The run removes its directory when it ends, after a fatal error, and on SIGINT (Ctrl-C), SIGTERM and SIGHUP. It registers files only after `O_EXCL` succeeds. Before removing a path, it checks the device and inode against an open descriptor. Leave the paths in place during a run. A rename between that check and removal can still interfere with cleanup. After SIGKILL or a power loss the directory stays. The next run lists it, and the fixed-name files of the first version (`/tmp/stbl_phase0_*.bin`), and leaves them for you to delete.

`--keep-file` keeps the pread file of a finished run. `--io-file PATH` reads an existing file of at least 1 GiB in place of the pread file; the run opens it read-only and never deletes it. Reads of a file that was written recently may come from the file cache, so the cache counters below are worth a look for such a run.

## What changed in the SSD suite

Scratch data is now new PRNG output in every 16 MiB chunk. The first version repeated one chunk with its first word changed, which a drive or file system that deduplicates or compresses could store in less space than it reads back. `--scratch-data repeat` writes the old file for a comparison. The write speed covers `write()` and `fsync()` in both modes, without the time to generate the data.

The random sweeps are unchanged and keep their keys, so they compare with the baseline. They draw offsets independently, and two reads of one pass can cover the same bytes. `ssd.pread_shuffled` adds a pass that cannot: every 4,374,528-byte block of the file once, in an order fixed by `--shuffle-seed`, at queue depth 16, then the same blocks a second time. It records both speeds, the file-cache counters around each pass, and how many reads of the random sweep's first pass overlapped another. `--shuffle-gib` limits the pass to the start of a large file.

`ssd.mtlio.shuffled` runs the same pass through `MTLIOCommandQueue` on the last 1 GiB of its own file. The other sweeps never read this slice. With a small scratch file, `ssd.mtlio.slices_wrapped` flags reuse of slices in the other sweeps. Those reads may hit the file cache. Both shuffled passes include the last partial batch of complete blocks. Compare the second-pass speeds and the counters of several runs before concluding how MTLIO caches.

## The cache budget

The model suite takes the working set and the largest buffer from the device, subtracts what has to fit beside the cache, and reports two numbers:

| Field in `model.budget` | Meaning |
|---|---|
| `nominal_slots` | slots the remaining memory holds; on a large machine more than the model has experts |
| `usable_slots` | the smallest of `nominal_slots`, `buffer_slots` (one `MTLBuffer` of the device's maximum length) and `total_experts` |
| `limit` | which of the three bounds it: `memory`, `max_buffer_length` or `experts` |
| `min_slots` | 16, the capacity `ExpertCache::create` refuses to go below (`top_k` × `pinned_routes`) |

The reserves are options, in GiB: `--budget-resident-gib` (5), `--budget-kv-state-gib` (2.5), `--budget-staging-gib` (2) and `--budget-headroom-gib` (0), the memory left free so the system does not compress or swap slots. No headroom has been measured yet, which is why it defaults to 0 and why 6,857 slots on the M5 Pro remains a ceiling ([handoff](phase3-handoff.md#memory-it-holds)). If fewer than 16 slots fit, the suite stops with the numbers and the options to lower.

The three budget keys of the baseline now hold the usable values. On the 256 GB M5 Ultra of [Discussion #22](https://github.com/joyzhang14-14/STBLarge/discussions/22) the first version reported 56,576 slots and 552.5%; the same device values now give 56,576 nominal and 10,240 usable slots, 100%.

## What the numbers do and do not qualify

`build` records how the kernels were compiled: the math mode and floating-point functions read back from the compile options, the SHA-256 of `phase0_kernels.metal`, and the host compiler. `--math-mode` is `default`, `safe`, `relaxed` or `fast`. `default` sets nothing, as in the baseline.

The dispatcher compiles its kernels with `MTLMathModeSafe` and qualifies them through its own suite ([numerical-contract.md](numerical-contract.md)). Phase 0 timings come from other kernels under another math mode, so every result carries `qualifies_dispatcher_kernels: false`. `--math-mode safe` compiles the Phase 0 kernels the dispatcher's way, to see what the mode alone costs.

`gemv.correctness` holds the gate's tolerances (no decoded bit differs, BF16 and F11 outputs within 1 ULP, F11 within 1e-3 of an FP64 reference) and each case's measured values. A NaN or infinity in either output fails the case. `nonfinite_rows` counts those rows separately from the error maxima.

The pipelined GEMV medians keep their samples in `bf16_run_us` and `f11_run_us`. Each random pread sweep row keeps `passes_gbps`. The calibration result keeps all five passes in `calib_d_passes_gbps` and reports the mean of the fastest two.

## GEMV order, warm-up and thermal state

Each GEMV case times BF16 first and F11 second, after one warm-up command buffer per kernel. `--gemv-order f11-first` swaps the two. If a kernel's time depends on its place in the case, the two orders disagree.

The warm-up is a fixed number of dispatches, chosen so that a machine reading 200 GB/s works for 50 ms. A faster machine finishes it sooner: it lasts 37 ms in the M5 Pro's lm_head case and would last about 10 ms on an M5 Ultra, computed from that machine's lm_head time. `--gemv-warmup-ms X` repeats that command buffer until the GPU has worked X ms. Without the option the count is the first baseline's.

Every case records what it did: `dispatches_per_timed_run`, and per kernel the warm-up's dispatches and GPU milliseconds. `gemv.order` and `gemv.warmup_ms_requested` hold the two options. The suite and the run record the thermal state macOS reports at their start and end (`nominal`, `fair`, `serious` or `critical`), and the run records whether Low Power Mode was on.

## The GEMV probe

`--only gemv_probe` runs a separate suite that looks for what moves the F11-to-BF16 ratio from run to run. It is not part of a default run. It first runs the correctness gate, then times the two GEMV kernels on the suite's own pools for lm_head, 8x gate_up and dense, and changes one thing at a time:

| Axis | Cells | What varies |
|---|---|---|
| `warmup` | 0, 10, 50 and 250 ms | GPU time before the timed runs, on the suite's kernels |
| `threadgroup` | 32, 64, 128 and 256 threads | the size of a threadgroup, on the kernels of [phase0_probe_kernels.metal](../../metal/bench/phase0_probe_kernels.metal) |
| `density` | 0 to 16% for gate_up; 1.5 and 10% for the others | the share of exception codes in the weights |

A cell is timed differently from a case of the suite. The machine idles for 500 ms first, so every cell starts from the same state. Then BF16 and F11 command buffers take turns for nine rounds, and the kernel that goes first changes every round. Cells other than the warm-up axis warm up for 250 ms.

The probe's kernels are the suite's two GEMV kernels with the threadgroup size as a compile-time parameter. A row is computed by the same eight threads at every size, so each size must return the original's output bit for bit. The probe compares them before timing; a size that differs is reported with `outputs_match: false`, is not timed, and fails the run. A size the device cannot run is listed under `skipped_threadgroup_sizes`.

`direct_group_pct` is the share of SIMD-groups whose exceptions exceed the 1 KiB a group stages in threadgroup memory. Their threads read the exception list directly, which is the slower path of `gemv_f11_k`. `--probe-shapes` limits the probe to some of the three shapes.

Neither kernel file here is the dispatcher's. `stbl/metal/compute/kernels.metal` is untouched, so the probe needs no requalification and qualifies nothing.

## A session

One run says little about a machine: on the M5 Ultra of Discussion #22, three runs of one build put lm_head's F11 at 0.58, 1.27 and 1.33 times BF16. `make -C metal session` produces what a machine contributes to a comparison. It runs six configurations three times each, as separate processes, and writes a new directory `metal/runs/phase0-session-<UTC time>/`:

| File | Content |
|---|---|
| `manifest.json` | revision, OS, power source and energy mode, compiler and flags, hashes of the binary and the kernel files, each configuration's arguments, and every run in the order it ran with its exit status, duration, power source, thermal state and the SHA-256 of its result |
| `raw/` | the result file of every run, untouched |
| `logs/` | what every run printed, with the home directory written as `~` and the checkpoint's path as `<checkpoint>` |
| `summary.json` | per configuration, the median, smallest and largest of every number, with the values behind them |
| `summary.md` | the same for the main numbers and the probe |

| Configuration | Arguments |
|---|---|
| `baseline` | `--io-file-gb 8`, the full run |
| `gemv` | `--only gemv` |
| `gemv-f11-first` | `--only gemv --gemv-order f11-first` |
| `gemv-warm` | `--only gemv --gemv-warmup-ms 250` |
| `gemv-safe` | `--only gemv --math-mode safe` |
| `probe` | `--only gemv_probe` |

A round runs every configuration once. Odd rounds go through them forwards and even rounds backwards, so no configuration always follows the same one. The runner waits 15 s between runs.

A configuration is complete when three runs passed on one device with one build and one set of options. Every run stays in the session, including a slow one and a failed one; a failed run is listed and not counted. If a configuration is incomplete the session's status is `incomplete` and the command exits 1. Ctrl-C stops the run that is going, starts no other, and leaves an `incomplete` session with its manifest.

The manifest holds no host name. Paths under the home directory are written with `~`, in the manifest and in the logs, and the checkpoint's path is in neither.

The runner reads the power source at the start, before every run and at the end. A session that ran on battery power, or was unplugged on the way, carries a warning that names the runs it was on battery power before. A warning does not make a session incomplete.

The [M5 Pro session](phase0-session-m5pro/summary.md) is archived with its manifest and raw results; `--check-session` on that directory checks it. Its hashes are of the files with LF line ends, and the check reads CRLF as LF, so it also passes in a Windows checkout.

The session refuses a checkout with local changes, because the manifest's revision would then not name what ran. It also needs the machine to itself: another benchmark on the same machine changes the numbers. Since `bbb63b2` the Phase 0 benchmark and the dispatcher's benchmark take the [benchmark lock](moe-throughput.md#benchmark-isolation-and-memory-evidence). A run that starts while another participating program of the same user holds it ends at once, and the session lists it as failed. The session cannot detect a program that does not take the lock, such as `stbl/run.py` or the decode test.

Options go through `SESSION_ARGS`:

```sh
make -C metal session SESSION_ARGS='--compare ultra a.json b.json c.json'
make -C metal session SESSION_ARGS='--ckpt /path/to/Qwen4-35B-A3B'
make -C metal session SESSION_ARGS='--configs gemv,probe'
```

`--compare NAME FILE...` puts earlier results beside the session's in the summary. `--ckpt` also runs `make -C stbl/metal/compute bench` three times and summarizes the dispatcher's BF16, scalar (`scalar_s256`) and selected (`dec4w_s0`, `dec4b_s0`) kernels on real expert weights. That is a separate measurement from Phase 0 and qualifies no kernel. The files of `--compare` and the path of `--ckpt` are read before the first run, so a wrong path ends the command at once. `--smoke` accepts fewer than three runs for a trial of the tooling and marks the session as such.

[phase0_report.py](../../tests/metal/bench/phase0_report.py) summarizes result files without running anything, for files from another machine:

```sh
python3 tests/metal/bench/phase0_report.py --group ultra run1.json run2.json run3.json --group pro a.json b.json c.json
```

It reads results of every version of the benchmark. A field holding the string `redacted`, or missing in a run, is left out for that run and reported; it is never read as a number. Runs of two devices, two builds or two versions in one group make the group incomplete.

## Tests

The test runner creates a fresh subdirectory under `--work` and removes only that subdirectory on success. Pass `--keep` to retain it.

`make -C metal test-host` builds [test_phase0_host.cpp](../../tests/metal/bench/test_phase0_host.cpp) from the two host headers. It covers the budget for the Pro, the Ultra, a Pro with 8 GiB of headroom and budgets around the minimum; result names; and what is left after a normal exit, `exit(1)`, each handled signal, and a signal that arrives while another thread creates a file.

`make -C metal test-runs` runs [run_phase0_runs.py](../../tests/metal/bench/run_phase0_runs.py) against the built benchmark: two default runs leave two results and an unchanged baseline, `--json` on the baseline is refused, and runs that finish, fail or are interrupted leave no scratch. It also checks that `--gemv-order` and `--gemv-warmup-ms` change what they say, and runs the probe on gate_up. `--inject-fault after-scratch`, `gate` and `probe` exist for these tests; a result records the fault it ran with.

`make -C metal test-session` runs [test_phase0_session.py](../../tests/metal/bench/test_phase0_session.py). It reads the archived baseline, copies of it with fields redacted, and the archived reports of the dispatcher's variant benchmark. It then runs whole sessions against [fake_phase0_bench.py](../../tests/metal/bench/fake_phase0_bench.py) in a git checkout it creates: a complete session, a failed run, a run without a result, a run and a dispatcher run that never end, a second device, a session interrupted during a run and between two runs, a machine unplugged on the way and a checkout with local changes. `--external DIR` adds result files that are not in the repository.
