# 5. Launcher, benchmark switches and helper tools

The tools are in `scripts/cluster/`. `cluster.sh` takes every machine-specific value (the head's ssh name, the link
addresses, the model directories) from its environment; its header lists them. It was written on one pair of machines
and made configurable afterwards: the configurable form has not been run yet.

## `scripts/bench_suite.py` (engine tree)

| Switch | Effect |
|---|---|
| `SUITE_CTX=N` | the context the model is opened with, at least what the sample needs. Upstream sizes the context to the sample (256 to about 23,000), which leaves the expert cache more memory than a served setup has. Every figure in these documents uses `SUITE_CTX=262144`. |
| `SUITE_WARM=FILE` | before the timed part, `stbl_cache_warm` with the keys of FILE (a JSON list, most wanted first) until `SUITE_WARM_FREE` slots (default 1,100) are left free for the prefill's pool and prefetches |

At context 262,144 and `STBL_CACHE_RESERVE_GIB=8` the one-machine mean of the 13 samples is 19.65 tok/s, against 20.76 in
the report at its settings.

## `scripts/cluster/cluster.sh`: both machines from one command

`start` runs the file server and the head server on the head and the worker on the other machine, each as a systemd
user unit (`stbl-expertd`, `stbl-serve`, `stbl-worker`), and waits until `/health` answers. `stop` stops the three and
prints both machines' free memory and GPU process counts. `status` shows the same without changing anything. `resplit`
fetches the usage the server recorded (`STBL_USAGE_FILE`, written when it stops), runs `split.py`, and removes the head's
cache manifest so that the next start warms from the new split.

Before starting it compares the two machines' `libstbl.so` checksums and refuses if they differ.

Settings by environment: `CTX` (262144), `PORT` (8008), `SESSION_GIB` (6), `WORKER_HEADROOM` (20 GiB left free on the
worker), `SHARE` (0.45, for `resplit`), `PF_FAST` (0, the exact prefill; 2 for the
[fast prefill](../fast-prefill.md), which is not bit for bit).

## The others

| Tool | Purpose |
|---|---|
| `scripts/cluster/worker.py MODEL_DIR LIB ADDR PORT [PER_LAYER]` | opens the model with no draft head and no prefill buffers, fills the cache (by id, or `WORKER_KEYS=FILE`; from its own drive, or `WORKER_NET=ADDR:PORT,...` over RDMA), then `stbl_cluster_serve`. `WORKER_LOAD_ONLY=1` stops after the load, for timing. |
| `scripts/cluster/expertd.cpp` | the file server of document 3 |
| `scripts/cluster/make_skeleton.py SRC DST` | a worker's skeleton of a DeepSeek-V4.1-Flash checkpoint (document 3) |
| `scripts/cluster/split.py` | document 4 |
| `scripts/cluster/replay.py` | replays `STBL_DUMP_ROUTES` traces against pretend caches (LRU), with first-touch misses and re-reads apart; used to predict the worker's effect before it existed. Its one-machine figure (10.5 to 11.8 blocked reads a token) matched the engine's own counter (9.8 to 10.8). |

## Memory margins used

A machine with every byte given to the expert cache was close to the edge (6 GiB available on the worker). The runs in
these documents leave 12 to 17 GiB available on each machine: `STBL_CACHE_HEADROOM_GIB=16` on the worker, the server's
default reserve on the head. The cost is about 57 experts a GiB.
