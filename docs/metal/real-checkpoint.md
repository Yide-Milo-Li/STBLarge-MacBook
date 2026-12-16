# Metal checkpoint tests for Qwen4-35B-A3B

Run these checks on a Metal-capable Mac with the pinned BF16 checkpoint and
its converted stores. Set `CKPT` to the checkpoint directory. The Makefile
looks for the stores at `$CKPT.f11` and `$CKPT.f11res`. Use `F11_DIR` and
`F11RES_DIR` to override those paths.

## Smoke test

```sh
make -C stbl/metal/compute test-real-smoke CKPT="$CKPT"
```

The target runs seeds 1, 2 and 42 in order and stops at the first failure.
For a single seed, run `make -C stbl/metal/compute test-real CKPT="$CKPT" MODE=smoke SEED=2`.
The default mode of `test-real` remains `sample`.

### What a smoke pass covers

For each seed, the test checks experts 0 and 255 of main layers 0, 2, 26 and
39 and MTP layer 0. It also verifies that the highest exception rates among
main experts occur at layer 2 expert 19 for gate/up and layer 26 expert 209
for down, then tests both slots. The 12 slots cover all 18 F11 GEMV variants,
bounded and global exception bindings, and the Phase 0 controls.

Each of the four main layers runs two complete MoE sublayers with routes
computed from its own router. The test compares the selected experts and
weights with the host and checks every traced stage against the
[numerical contract](numerical-contract.md). The inputs are synthetic.
This check covers selected slots and sublayers only. It does not establish
token-level parity.

### Reading the smoke reports

Under `stbl/build/metal/compute/`, the three-seed target writes
`phase2-real-smoke-seed<N>.json` for each seed it starts. The single-seed
command writes `phase2-real-smoke.json` by default. Both keep a copy under
`runs/<run_id>/`. Check `repo_revision` and `seed` before using a report,
especially after an early stop.

All three seeds passed on Apple M5 Pro at `0449cf7`. Each seed recorded
2,916 comparisons, 1,296 path checks and eight sublayers, with zero
differences or path mismatches. For a failure, check `error`, `slot_failures`
and each sublayer's `first_difference`.

Each seed loads the whole 935,252,630-byte exception list. The separate
six-dispatch timing run reuses 8,587,264 bytes of device buffers. Across
the three seeds, the host reference averaged 1.27–1.28 ms per slot on the
M5 Pro. This falls below the 5 ms budget for checking every slot in a full
sweep. The projected time covers the projection walk only.

## Full sweep

```sh
caffeinate -i make -C stbl/metal/compute test-real CKPT="$CKPT" MODE=full SEED=1
```

The default `PART=all` runs the projections first and then the sublayers.
For a shorter rerun, append `PART=projections` or `PART=sublayers`. Each
walk prints progress after each layer. The default reports live under
`stbl/build/metal/compute/`, with another copy in `runs/<run_id>/`.

| Part | Report | Checks |
|---|---|---|
| `all` | `phase2-real-full.json` | Both walks |
| `projections` | `phase2-real-full-projections.json` | All main and MTP slots |
| `sublayers` | `phase2-real-full-sublayers.json` | Two inputs for each of 40 main layers |

Check `repo_revision`, `seed`, `part` and `gate_closed` together. A partial
run can pass with exit code zero. Only a successful `all` run sets
`gate_closed` to true. An early stop records the failing stage in `error`.

### Projection coverage

For each slot the loader checks the packed weights against the source BF16
words. Gate/up and down each get a dense input derived from the run seed,
group, layer, expert and projection. The Metal BF16 kernel must match the
host reference on every row. The F11 control (`scalar_s256`) and candidate
(`dec4w_s0` for gate/up, `dec4b_s0` for down) must each match the Metal
BF16 kernel. Every comparison checks both FP32 and BF16 bits and rejects
nonfinite values.

Each path must cover 20,480 main and 512 MTP projections exactly once.
The ledger checks 45,915,045,888 packed bytes and contiguous exception
ranges covering 935,252,630 bytes in store order. Look in `coverage.error`
for a missing or repeated projection or a bad range. In `path_words`,
`groups` counts the path words checked against the row records.
`exception_words` sums the word counts reported by those SIMD-groups.

The walk issues six synchronous dispatches per slot and reuses 8,587,264
bytes of Metal buffers. This excludes the global exception list and its
eight padding bytes, host memory and the separate sublayer allocations.
The M5 Pro smoke timings estimated about four minutes for projections
alone. Use `cost_per_slot_ms` for the measured load, host and device costs.

### Sublayers and failures

Each input depends on the seed, layer and input number. The test recomputes
routes, checks expert IDs and weights, and compares the traced stages
against both the Metal BF16 run and the anchored host reference.
`unique_routed_slots` counts distinct (layer, expert) pairs.
`unique_expert_ids` counts the IDs across layers. Neither count has a
pass threshold. The inputs are synthetic and MTP routing is out of scope.

The report keeps the first 16 comparison failures in `failures` and each
sublayer's first difference per comparison in `sublayers`. Projection
0 is gate/up and 1 is down. For a projection output, `element` is the
zero-based row. For a path word it is the four-row SIMD-group index.
