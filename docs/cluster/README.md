# Cluster support: what it changes

Work done on two DGX Spark class machines (GB10, 128 GB unified memory each) joined by one 200 Gb/s ConnectX-7 cable,
starting from STBLarge commit `6608257` (2026-12-08). One document per fix or feature:

| # | Document | Kind | State |
|---|---|---|---|
| 2 | [Expert worker: a second machine computes part of each layer's routed experts](02-expert-worker.md) | Feature | Done, measured |
| 3 | [Filling a worker's expert cache over RDMA](03-network-expert-load.md) | Feature | Done, measured |
| 4 | [Usage recording and a usage-based split](04-usage-split.md) | Feature | Done, measured |
| 5 | [Launcher, benchmark switches and helper tools](05-tools.md) | Tooling | Done |
| 6 | [Fast prefill](../fast-prefill.md), for one machine and for two | Feature | Done, measured |
| 7 | [Prefill split between the head and the worker](07-split-prefill.md) | Feature | Done, measured; bitwise equal to one machine in both modes |
| 10 | [A pre-shared key for the two links (`STBL_CLUSTER_KEY`)](10-link-key.md) | Feature | Done, tested; off by default |
| 9 | [What limits prefill speed on two machines](09-prefill-limits.md) | Measurements | 13 samples in four configurations, the I/O and GPU-work limits, what was tried |

The figures in these documents were measured on 2026-12-09 and 2026-12-10 on the setup described in each, with
DeepSeek-V4.1-Flash-1017 at revision `1bae0e1`; a table measured on another setup says which. Splitting a prefill
between the machines (document 7) works with DeepSeek-V4.1-Flash only; where other code is written for DeepSeek's
expert layout only, the document says so. The fast prefill also runs on one machine with Hy4-flash, GLM-5.3-Flash,
Qwen3.8-Flash-Next and the other models ([its page](../fast-prefill.md)). "Fast" in these documents, for one
machine too, is what `--prefill fast` takes with a worker. With DeepSeek-V4.1 on one machine it now does more, so its times
and logits there are not the ones in these documents.

## Trust

The two-machine mode is written for two machines of one owner on a private link. What that means in practice:

- **No authentication by default, and no encryption** on the worker's port, on `expertd`'s ports or between them.
  Without a key, whoever can reach the worker's port can have it compute experts; whoever can reach `expertd` can read the
  checkpoint's shard files (the `*.safetensors` files of the directory it serves, nothing else). Both refuse an address
  that means every interface and say at the start that there is no authentication. Give them addresses of the private link
  only, and check that nothing routes other networks onto that link
  (RoCE v2 is routable UDP: a host with IP forwarding on and no forwarding rule between its LAN and the link exposes
  both ports to the LAN).
- **A pre-shared key, when the link is on a shared network.** With `STBL_CLUSTER_KEY` (or `STBL_CLUSTER_KEY_FILE`) set
  on both machines, each connection must first prove that it holds the key, and the start lines say so
  ([document 10](10-link-key.md)). It keeps other hosts from connecting; it does not encrypt the link or sign its messages.
- **The worker checks what it is sent.** Every count, index and length of a request is validated against bounds the
  worker knows (written so that the checks themselves cannot overflow) before it sizes or indexes anything, so a wrong or
  hostile peer gets an error code, not a crash or a write outside its buffers. A head whose connection fails is closed and
  the worker waits for the next one. The
  bulk buffers a peer may write with RDMA are registered regions of exactly the size announced; nothing else of the
  process is exposed to remote writes.
- **The head trusts its worker for the numbers.** A worker can return wrong expert outputs, and `expertd` can serve
  wrong weights: neither is detected (no checksums). Sizes and counts of their answers are checked.
- **The HTTP server is the engine's own.** `cluster.sh` starts it on `127.0.0.1` unless `API_HOST` says otherwise; with
  `API_HOST=0.0.0.0` set `API_KEY` too, or anyone on the head's networks can use the model.
- Local users of either machine can open the RDMA devices (they are world-accessible by default) and so reach both
  ports.

## Test setup

- **Head:** NVIDIA DGX Spark, 4 TB Samsung MZALC4T0HBL1 (PCIe 5.0 x4), holds the full checkpoint.
- **Worker:** ASUS Ascent GX10 (same GB10 system), 1 TB PCIe 4.0 drive.
- **Both:** Ubuntu 24.04.5, DGX OS 7.6.0, kernel `7.0.0-1027-nvidia-64k` (64 KiB pages), GPU driver 580.196.07,
  CUDA toolkit 13.0 (on the worker only; the head has the driver's `libcuda` and no toolkit).
- **Link:** one 200G DAC cable, two functions a port. Raw RDMA write latency 2.9 us at 4 KiB, 8.7 us at 64 KiB, 26 us at
  256 KiB, 82 us at 1 MiB (`ib_write_lat`); 109 Gb/s on one function, 196 Gb/s with both (`ib_write_bw`).

## Headline result

Thirteen samples of `scripts/bench_suite.py`, context 262,144, `STBL_CACHE_RESERVE_GIB=8`, cold start a sample, draft
head and every prefetching mechanism on. Generation speed in tokens/s:

| | One machine | Two, split by id | Two, split by usage | Two, usage split, head cache warmed |
|---|---|---|---|---|
| Mean of 13 | 19.65 | 26.45 | 27.63 | 28.04 |

The generated tokens are identical in all four columns on all 13 samples (20,496 tokens in all).

Prefill of a 15,834-token prompt (lbv2-66f39aa7), same settings:

| | One machine, exact | One machine, fast | Two machines, exact | Two machines, fast |
|---|---|---|---|---|
| Seconds (tokens/s) | 62.8 (252) | 43.1 (368) | 42.4 (374) | 30.4 to 30.9 (512 to 521) |

Two machines in exact mode give logits bitwise equal to one machine in exact mode, and the same generated tokens on all
13 samples; two machines in fast mode give logits bitwise equal to one machine in fast mode ([fast prefill](../fast-prefill.md), document 7). What
limits the figure, for short prompts the drive and for long ones the total GPU work, is in document 9.
