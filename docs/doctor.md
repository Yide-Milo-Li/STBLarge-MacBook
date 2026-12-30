# stblarge doctor

`stblarge doctor` checks whether this machine has what the engine needs. Given a model, it also checks that model's files. It prints the command that fixes each problem it finds, for you to run yourself.

```sh
stblarge doctor                                         # the machine
stblarge doctor deepseek-ai/DeepSeek-V4.1-Flash-1214    # the machine and a model (a directory or a repo id)
stblarge doctor --json                                  # the same checks as JSON
```

A repo id is looked for only where it already is on this machine, as `stblarge run` looks before it downloads.

## What it does not do

It changes nothing on the machine. It writes no file, changes no setting, needs no root, and uses no network. To look, it reads files under `/proc` and the state directory, opens and closes one io_uring and one `O_DIRECT` descriptor, loads the engine library that `stblarge run` would use and the driver's `libcuda`, and runs `nvidia-smi` and `systemd-run --user --scope -p MemorySwapMax=0 true`. The read speed comes from the engine's own calibration file. The doctor does not measure the drive.

It checks Linux machines only, because the engine reads weights through io_uring, a Linux interface. On another system it says so and exits with status 2.

## The checks

Each line is `ok`, `note` (a fact to know), `warn` (the engine runs, with the fallback the line names) or `FAIL` (the engine does not run here).

| Check | What it looks at | When it is not met |
|---|---|---|
| io_uring | Whether a ring opens, and `kernel.io_uring_disabled` | FAIL. The engine reads the checkpoint through io_uring. In a container, the fix is our seccomp file (see [docker.md](docker.md)). |
| locked memory | The hard `RLIMIT_MEMLOCK`, against the read buffers io_uring registers: 16 buffers of 2,244,608 bytes, rounded up to whole pages (more with `STBL_URING_DEPTH`, and 32 more for a model with an x64 copy) | warn. Reads go on without registered buffers. |
| page size | The kernel's page size | FAIL only with pages larger than 4 KiB and `STBL_UPLOAD_STAGE=0`. That setting copies the resident weights straight from the file mapping, the copy that hung loads on a 64 KiB-page kernel. |
| GPU | `nvidia-smi`: the GPU, its compute capability, the driver; the CUDA version the driver supports; the toolkit in `CUDA_HOME` | FAIL with no GPU, a compute capability below 9.0, or a toolkit of a newer major CUDA version than the driver's. |
| engine | Which engine library `run` and `serve` use: for each backend in `stbl/backends.py` (CUDA: `stbl/libstbl.so`), whether its library is built and its device is there, and the one picked. `STBL_BACKEND=NAME` picks that one | FAIL when none can be picked. The fix builds the library of the device found (`make -C stbl`). |
| engine library | The picked library loads | FAIL. The fix is `make -C stbl`, on this machine. |
| memory | Available memory and swap from `/proc/meminfo` | FAIL only when less than the engine's own headroom (4 GiB plus 4 KiB per position of context) is available. Otherwise it reports the numbers. |
| swap | `memory.swap.max` of the doctor's cgroup and the ones above it. `run` and `serve` keep the engine's own memory out of swap: where it is not 0 in a login session, they run themselves in a systemd user scope with `MemorySwapMax=0` | note when that cannot be done: in a service unit (add `MemorySwapMax=0` to it), in a container (see [docker.md](docker.md)), with no cgroup v2, or where the scope cannot be made. The engine then runs, and the kernel may swap out part of its memory when it allocates the expert cache. In every case but `STBL_NOSWAP=0`, `run` and `serve` also raise their `oom_score_adj` to 1000, so that if the machine runs out of memory the kernel ends the engine first, not another program. |
| python packages | The packages in `requirements.txt`; the dev extra | FAIL when one in `requirements.txt` is missing. A missing dev package is a note, since only the tests and tools use them. |
| image libraries | The packages of the image extras in `pyproject.toml` (Pillow, and `opencv-python-headless` for NemoChonk) | note when an installed one has reached the version limit set there. Otherwise this row is not shown. |
| model | `config.json`, a model this engine runs, every shard and file its chat format reads, and each shard as long as its header says | FAIL. |
| copies | The copies the model's recipe lists (`model.json` `"convert"`) | warn when they are not made yet (`stblarge convert` makes them). Also warn, with the reason and what lets them read the copies, when `run` and `serve` would start without some of them, more slowly: too little free space or a directory that cannot be written to make them, a copy that does not fit the checkpoint, another `stblarge` making them, or `STBL_CONVERT=0`. |
| direct reads | The checkpoint opens with `O_DIRECT` | warn. Expert reads then go through the page cache. |
| read speed | `calib.json` in the state directory (`STBL_STATE_DIR`, default `~/.cache/stblarge`): the drive speed the engine measured on this host | note when not measured yet. The first load measures it. DeepSeek-V4.1's first load also measures how long a verify forward takes and keeps the times beside it in `verify.json`, then loads once more, so it takes longer; the first load after an engine update does so again. `STBL_CALIB=redo` measures both again, `STBL_CALIB=0` measures neither. |

The thresholds come from the engine's source and the model's files, not from one machine. Where a number cannot be derived, such as the drive's speed or the memory a model needs, the doctor reports it without a verdict.

## Exit status

| Status | Meaning |
|---|---|
| 0 | No warn and no FAIL |
| 1 | At least one warn and no FAIL: the engine runs, with the fallbacks named |
| 2 | At least one FAIL, or not Linux: the engine does not run here |
