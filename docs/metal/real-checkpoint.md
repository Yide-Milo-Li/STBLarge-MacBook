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

## Fault injection

Run the suite with the same checkpoint and stores as the smoke test.

```sh
make -C stbl/metal/compute test-real-faults CKPT="$CKPT" SEED=1
```

The suite starts `test_real --mode faults --fault NAME` six times. Each
process opens the stores and loads the global exception list. The slot
cases use main layer 0, expert 0 and the smoke projection inputs. The
sublayer cases use input 0 of the same layer and recompute the routes.
Each probe changes only a private buffer or a copy of the candidate
request. The clean sublayer must still pass all its comparisons.

| NAME | Required observation |
|---|---|
| `none` | Both targets match their references. |
| `output-bit` | Only bit 0 differs at gate/up FP32 row 7 and at BF16 `out` element 7. |
| `swapped-offset` | Exchanging the gate/up descriptors of ranks 0 and 1 preserves their bindings. The first difference is `routed_gate_up_f32` at rank 0. |
| `swapped-offset-unbound` | Exchanging just the offsets fails with `f11_binding`. The probe encodes zero dispatches and leaves every output byte at `0xee`. |
| `altered-exception` | After the control reads the bounded window, one exponent bit changes. The first FP32 difference must be in the owning row. A dispatcher refusal of the window is also recorded and accepted. |
| `rank-permutation` | Swapping IDs and weights for ranks 0/1 and then 0/4 must first differ at `routed_gate_up_f32`, rank 0. The 0/4 exchange must leave `out` unchanged. |

The checker requires exit 0 for `none` and exit 1 for each injected fault.
An unrelated failure, a crash or a missing comparison fails the suite.
For a ranked difference, `expert` identifies the expert originally routed
at that rank. Ranks 0 and 4 share a two-term accumulator, so their exchange
tests whether the trace catches an error that the final output hides.

Each invocation prints its new directory under
`stbl/build/metal/compute/faults/`. It contains one JSON file per case and
an identical copy under `runs/<run_id>/`. The suite checks the existing
smoke and full reports byte for byte, even if a case fails. `test-metal`
also exercises the probes on synthetic weights without a checkpoint.

## Report schema

Reports from `test-real`, `test-real-smoke` and `test-metal` carry
`schema_version`. Version 3 keeps the field names of version 2 but changes
what some of them count, so do not compare these fields across the two
versions. The committed `phase2.5-m5pro-*.json` reports and the smoke runs
at `0449cf7` are version 2.

- `sublayer_smoke.silu_values` in a sample report, and `silu_values` of each
  smoke or full sublayer, count the SiLU values that were measured against
  the host. `silu_values_expected` holds the population. Without a compared
  host reference the exp-stage figures are `null` instead of 0.
- `unique_coverage` in a sample report is the union of the three standalone
  slots and the sublayer's eight routed experts. The standalone part alone
  is under `unique_coverage.standalone`.
- `sublayers_vs_host.comparisons` in the `test-metal` sublayer report counts
  the host comparisons that found no difference. Its distances cover only
  those comparisons.
- `combine.sigmoid_max_ulp_vs_host` in the same report covers the gates
  whose sigmoid is a normal number on the host and on the device.
  `combine.sigmoid_max_ulp_population` gives the counts left out.
- A sublayer comparison that did not run is `"not run: <reason>"` in
  `first_difference`, and `comparisons_ran` says which ran. In a full
  report, the exp-stage maxima cover the sublayers counted in
  `coverage.sublayers_host_matched`: host comparisons that ran and found no
  difference. A comparison that found one may have measured a value no exp
  gives, so its figures are under `coverage.host_differing` instead.
