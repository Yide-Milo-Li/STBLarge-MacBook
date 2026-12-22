# Revisions before the rebase of 2026-12-19

On 2026-12-19 `feat/metal-apple-silicon` was rebased onto a newer `main`. Every commit after `3742380` got a new hash. That commit and the Metal commits before it kept theirs. The rebase brought in changes to the server, the CLI and the contributing guide only. Except for `8e1aeec` (below the table), no file under `docs/metal`, `metal`, `stbl/metal`, `stbl/models/qwen4_moe`, `tests/metal` or `ref` differs between an old commit and its new one.

The archives in this directory record the commits and trees they were measured at, and `check_groundwork.py` and `check_phase27.py` check against those. The tag `metal-before-rebase-2026-12-19` keeps that history reachable. A clone fetches it by default; otherwise `git fetch origin tag metal-before-rebase-2026-12-19`.

| Cited as | On the branch now | Commit |
|---|---|---|
| `941c78d` | `5d9598e` | feat(metal): an archive session for the streaming replay and its checker |
| `98916b9` | `0d616fd` | test(serve): pin the small listen queue control across Python versions |
| `9c7f10e8` | `762803d` | docs(metal): bring the Phase 3 handoff, the probe and the simulator notes in line with the archive |
| `5128ee5` | `d3ffd9d` | feat(metal): run Phase 0 as a session of repeated runs and probe the GEMV ratio |
| `6a628d4` | `74d1455` | test(metal): close three gaps in the Phase 0 session test that mutants showed |
| `c4b9d7a` | `c3eb0fc` | docs(metal): describe Qwen4 groundwork and the capture protocol |
| `6e6f172` | `659a054` | test(metal): isolate decode metadata and staging failures |
| `e892d52` | `54ff70e` | test(metal): count stateful stages in the stage comparison and check them on the small model |
| `1fa5936` | `7b1e54e` | feat(metal): run the gated residual on the device |
| `ca4e306` | `7c32449` | feat(metal): run a GDN layer's attention body on the device |
| `b6ecc4a` | `0e4a681` | test(metal): time a GDN step on a warm device and check the plain row GEMV's bounds |
| `3208a85` | `367c868` | perf(metal): reduce MoE replay synchronization and benchmark grouped expert reuse |
| `8e1aeec` | `163a5a0` | test(metal): name the operation inside the mix and the MoE where the stage comparison first differs |

`8e1aeec` was a review commit, three commits on top of `3208a85`; the tag points at it. On the branch its counterpart `163a5a0` comes after the QSA and n-gram commits, so it also holds their files. The Git trees that [phase4-groundwork.md](phase4-groundwork.md) names (`81f08f0`, `987bb0e`, `b3ecb85`) are trees of the old history and have no counterpart on the branch.

Two review commits were never published: `e188a4d` is `2282ef3` with a device script added, and `bda02f9` is `22f53e8` with a device script added ([moe-replay.md](moe-replay.md)).
