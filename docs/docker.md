# Docker

STBLarge in a container on an NVIDIA DGX Spark (arm64, CUDA 13). The host needs Docker and the NVIDIA Container Toolkit (DGX OS ships the toolkit). Run the commands below in the repository's directory.

## Build

```sh
docker build -f docker/Dockerfile -t stblarge .
```

The Docker files are in `docker/`; the build context is the repository's directory. To record the source revision in the copies the container converts, add `--build-arg STBL_REVISION=$(git rev-parse --short=12 HEAD)`.

Two stages: `nvidia/cuda:13.0.3-devel-ubuntu24.04` builds `stbl/libstbl.so`, the converters and the Python package; the image you run is `nvidia/cuda:13.0.3-base-ubuntu24.04` with Python and the built tree. The CUDA runtime is linked into `libstbl.so`; the driver comes from the host. Both NVIDIA images are pinned by digest, and Ubuntu's packages come from the archive's snapshot of December 27, 2026, so a later build gets the same Ubuntu packages. For newer ones, add `--build-arg UBUNTU_SNAPSHOT=YYYYMMDDTHHMMSSZ`.

## Run the server

For a model directory already on the host:

```sh
M=/path/to/DeepSeek-V4.1-Flash-1214
MEM=$(awk '/^MemTotal:/ {print $2 "k"}' /proc/meminfo)
mkdir -p ~/.cache/stblarge
docker run --rm --gpus all --init --hostname stblarge \
  --user "$(id -u):$(id -g)" --ulimit memlock=-1 \
  --memory "$MEM" --memory-swap "$MEM" \
  --security-opt seccomp=docker/seccomp-io_uring.json \
  -p 127.0.0.1:8008:8008 \
  -v "$M:$M:ro" \
  -v ~/.cache/stblarge:/home/stbl/.cache/stblarge \
  -e HF_HUB_OFFLINE=1 \
  stblarge serve "$M" --host 0.0.0.0 --port 8008
```

The server answers on `http://127.0.0.1:8008`. The same with Docker Compose:

```sh
STBL_MODEL="$M" STBL_MEM="$MEM" STBL_UID=$(id -u) STBL_GID=$(id -g) docker compose -f docker/docker-compose.yml up
```

## Why each flag

| Flag | Why |
|---|---|
| `--gpus all` | The GPU, through the NVIDIA Container Toolkit. |
| `--security-opt seccomp=docker/seccomp-io_uring.json` | The engine reads weights through io_uring, which Docker's default seccomp profile blocks. This file is Docker's default profile plus the three io_uring system calls. Without it the load stops with `io_uring_setup failed: Operation not permitted (errno 1)`. |
| `--ulimit memlock=-1` | io_uring registers its read buffers as locked memory. Docker's default limit is 8 MiB, too small for them: the engine then says so and reads without registered buffers. |
| `--memory "$MEM" --memory-swap "$MEM"` | The same value twice: the container may not use swap, so the kernel does not swap out the engine's own memory when it allocates the expert cache. `$MEM` is the machine's whole memory, so it is not a limit (see Memory below). Without them the engine says at each start that the container lets it swap, and runs. |
| `-v "$M:$M:ro"` | The weights, read-only, at the same path as on the host. If the model's files are symbolic links (a Hugging Face cache), also mount the directories they point into, at the same paths. If your files are readable only through a group, add `--group-add GID`. |
| `-e HF_HUB_OFFLINE=1` | Nothing is downloaded from Hugging Face. |
| `-v ~/.cache/stblarge:…` | The read-speed calibration (`calib.json`), the verify times the draft rule uses (`verify.json`, DeepSeek-V4.1 only, measured at its first run, after which it loads once more), the expert list the server warms its cache from, and saved prompt prefixes. Without it all four start over each time. |
| `--hostname stblarge` | The calibration and the verify times are kept per host name, and Docker gives each container a new one. Without this flag, each start measures both again (the read speed in about 1 s; the verify times longer, and the model then loads once more) and adds an entry to each file. |
| `--user "$(id -u):$(id -g)"` | Files written to the mounts belong to you. |
| `--init` | `docker stop` ends the server in about 2 s. |
| `--host 0.0.0.0`, `-p 127.0.0.1:8008:8008` | The server listens on 127.0.0.1 by default, which is the container's own. Publish to 127.0.0.1 on the host; open it wider only with `--api-key`. |

Not needed: `--privileged`, `--ipc=host`, `--shm-size`, extra capabilities.

## Converted copies

A model that needs conversion reads its converted copies from the directories beside `M` (`M` followed by the copy's suffix, such as `M.f11`). With `M` mounted read-only, the server cannot make them. When they are missing, it runs from the model's original weights, more slowly than with them, and says so in a notice at each start, in its `listening on` line, and in the `warning` field of `/health`. To run with them, run `stblarge convert "$M"` once on the host, then also mount each copy at the same path (`-v "$M.f11:$M.f11:ro"`, one for each copy the notice names). With `STBL_CONVERT=0` set (`-e STBL_CONVERT=0`), `run` and `serve` neither make nor read the copies.

## Memory

- A container memory limit (`--memory`) does not limit the engine. On DGX Spark the expert cache is GPU memory, which Docker does not count against the limit: with `--memory 48g` the engine still made a 103.5 GiB expert cache and ran normally.
- The limit does count the engine's host memory (its Python process, saved sessions) and the page cache of what it reads. With `--memory-swap` equal to `--memory` that memory cannot go to swap, so a limit below it stops the engine (the kernel ends it for lack of memory) instead of slowing it down. Give the machine's whole memory, as above, unless you mean to cap the container.
- The engine raises its own `oom_score_adj` to 1000: if the machine runs out of memory, the kernel ends the engine first, not another program.
- The engine sizes its expert cache from the machine's available memory, as on the host. To leave memory to other programs, use `--reserve GIB`, or `--cache-max-gib GIB` (serve).

## Measured

On one DGX Spark (Docker 29.6.2, NVIDIA Container Toolkit 1.20.2), December 10, 2026. Two prompts per model, 512 tokens each, the mean of two runs on each side:

| Model | Host (tokens/s) | Container (tokens/s) |
|---|---|---|
| DeepSeek-V4.1-Flash-1017 | 28.30, 19.20 | 28.30, 19.19 |
| Qwen3.8-Flash-Next, NVFP4 weights | 78.50, 45.51 | 78.29, 45.57 |

The container gave the same tokens as the host, and its decode speed was within 0.3% of the host's.

## A repo id instead of a directory

To give a repo id, also mount the Hugging Face cache (`-v ~/.cache/huggingface:/home/stbl/.cache/huggingface`). A model already in the cache needs no network, and the cache can be mounted read-only (copies not made there are then not made, as above). To download a model, leave out `-e HF_HUB_OFFLINE=1`. To download a model, or to make the copies a model needs, mount the cache writable on a drive with room. The copies are written beside the checkpoint, inside the cache. A stopped download keeps the files that are whole, and the same command again fetches the rest.
