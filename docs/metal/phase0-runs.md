# Running the Phase 0 benchmark

`metal/bench/phase0_bench.mm` measures a machine: memory bandwidth, the Phase 0 scalar GEMV kernels, the drive, and what they cost each other. The [M5 Pro baseline](phase0-m5pro-baseline.md) is one run of its first version. This page covers running it again, on that machine or another one, without losing a result or leaving files behind.

```sh
make -C metal            # build
make -C metal run        # the full run: 8 GiB pread file, about 28 GiB of scratch
make -C metal test-host  # the file handling and the budget, no Metal needed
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

## Tests

The test runner creates a fresh subdirectory under `--work` and removes only that subdirectory on success. Pass `--keep` to retain it.

`make -C metal test-host` builds [test_phase0_host.cpp](../../tests/metal/bench/test_phase0_host.cpp) from the two host headers. It covers the budget for the Pro, the Ultra, a Pro with 8 GiB of headroom and budgets around the minimum; result names; and what is left after a normal exit, `exit(1)`, each handled signal, and a signal that arrives while another thread creates a file.

`make -C metal test-runs` runs [run_phase0_runs.py](../../tests/metal/bench/run_phase0_runs.py) against the built benchmark: two default runs leave two results and an unchanged baseline, `--json` on the baseline is refused, and runs that finish, fail or are interrupted leave no scratch. `--inject-fault after-scratch` and `--inject-fault gate` exist for these tests; a result records the fault it ran with.
