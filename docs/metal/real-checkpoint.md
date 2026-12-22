# Metal checkpoint tests for Qwen4-35B-A3B

Run these checks on a Metal-capable Mac with the pinned BF16 checkpoint and
its converted stores. Set `CKPT` to the checkpoint directory. The Makefile
looks for the stores at `$CKPT.f11` and `$CKPT.f11res`. Use `F11_DIR` and
`F11RES_DIR` to override those paths.

## Phase 2.6 results and handoff to Phase 2.7

Apple M5 Pro passed the checkpoint gate at `b3bae4d`. The metadata SHA-256
check, host tests, ASan/UBSan, Metal tests and all 24 negative cases passed
before the checkpoint runs. To repeat those checks, run

```sh
make -C stbl/metal/weights verify CKPT="$CKPT" MODE=metadata
make -C stbl/metal/compute test-host test-sanitize test-metal test-real-negative
```

Then run the [smoke test](#smoke-test), [full sweep](#full-sweep) and
[fault suite](#fault-injection) with their default seeds and `PART=all`.

| Evidence | Result |
|---|---|
| [Smoke](phase2.6-m5pro-smoke.json) | Seeds 1, 2 and 42 each passed 2,916 comparisons, 1,296 path checks and eight sublayers. Each seed also ran the full sweep checks on all 12 slots. |
| [Full](phase2.6-m5pro-full.json) | Seed 1 closed the ledger and set `gate_closed` to true. Each path covered 20,480 main and 512 MTP projections exactly once. All 20,992 host comparisons passed. |
| [Faults](phase2.6-m5pro-faults.json) | The clean control exited 0. Each of the five injections and the archive write failure exited 1 for the expected reason. All 20 protected reports were unchanged. |

The full file is the original report. The smoke and fault files group runs
under `runs[]`. Each entry contains the case name, process exit code, SHA-256
of the original report and the report itself. For faults, the suite's
`passed` means that every exit code and diagnostic matched the expectation.
The archive failure is the only case without a second copy.

### Projection paths

Across 10,496 slots, all FP32 and BF16 outputs matched bit for bit.
The sweep found no nonfinite values or path mismatches. Counts are per path.
Control and candidate reported the same group counts, exception word totals
and maxima. The direct-read counts matched the host prediction in all
16,121,856 SIMD-groups across both paths.

| Projection (rows × K) | Control | Candidate | Groups | Exception words | Max words/group | Direct groups (control / candidate) |
|---|---|---|---:|---:|---:|---:|
| Gate/up (1,024 × 2,048) | `scalar_s256` | `dec4w_s0` | 2,686,976 | 164,786,106 | 119 | 0 / 2,686,976 |
| Down (2,048 × 512) | `scalar_s256` | `dec4b_s0` | 5,373,952 | 85,148,907 | 38 | 0 / 5,373,952 |

If Phase 2.7 selects another variant, rerun the full sweep with that variant
before promotion. Only the projection sweep records path words. A sublayer
reports the variants its plan requested.

### Numerical bounds and cost

All 80 inputs across 40 main layers passed the four sublayer comparisons.
The routes reached 618 distinct (layer, expert) pairs and 240 expert IDs.
Against the host, the largest distances were 2 ULP over 368,640 SiLU values
and 1 ULP over 80 sigmoids, both within the 3 ULP limit. No sigmoid rounded
to a different BF16 word. The host reference used the traced BF16 run's
FP32 sigmoid for the downstream comparisons. These synthetic inputs leave
token parity, CUDA parity and MTP routing untested.

The full command took 272.67 seconds. Its projection walk issued 62,976
synchronous dispatches. Use these costs for planning a repeat run.
The device column covers six dispatches per slot across BF16, control and
candidate, so it cannot rank the kernels by speed.

| Milliseconds per slot | Load | Host reference | Device |
|---|---:|---:|---:|
| Mean | 15.459 | 1.314 | 7.578 |
| Maximum | 25.116 | 2.458 | 20.528 |

## Smoke test

```sh
make -C stbl/metal/compute test-real-smoke CKPT="$CKPT"
```

The target runs seeds 1, 2 and 42 in order and stops at the first failure.
Set `SMOKE_SEEDS` to run other seeds; an empty list is refused with exit
status 2. For a single seed, run
`make -C stbl/metal/compute test-real CKPT="$CKPT" MODE=smoke SEED=2`.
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

For a failure, check `error`, `slot_failures`, `sweep_failures` and each
sublayer's `first_difference`.

Each slot also runs through the full sweep's unit on the reused sweep
buffers, with the checks the full sweep makes. `coverage.sweep` totals
them, `coverage.sweep_failure_count` counts their failures, the top-level
`sweep_failures` keeps the first of them, and each slot's `sweep_failures`
counts its own. A slot's `passed` includes the sweep.

Each seed loads the whole 935,252,630-byte exception list. The sweep
reuses 8,587,264 bytes of device buffers. `cost_per_slot_ms.sweep_dispatches`
counts dispatches per slot. Across the three seeds at `b3bae4d`,
the host reference averaged 1.304–1.328 ms per slot on the
M5 Pro. This falls below the 5 ms budget for checking every slot in a full
sweep. `cost_per_slot_ms.host_reference_within_budget` records whether the
measured mean stays under `host_reference_budget_ms`; the full sweep checks
every slot (`full_sweep_host_reference_stride` is 1). The projected time
covers the projection walk only.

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

The suite starts `test_real --mode faults --fault NAME` once for each of
the six names below, then runs `none` a seventh time with a regular file in
place of its runs directory. Each process opens the stores and loads the
global exception list. The slot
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
The seventh run must exit 1 with `error.stage` `report`, field `runs_dir`,
and `report_write` `{"json": true, "runs_copy": false}`: its comparisons
pass, but the report at `--json` must say that the run failed because its
copy could not be written.
An unrelated failure, a crash or a missing comparison fails the suite.
For a ranked difference, `expert` identifies the expert originally routed
at that rank. Ranks 0 and 4 share a two-term accumulator, so their exchange
tests whether the trace catches an error that the final output hides.

Each invocation prints its new directory under
`stbl/build/metal/compute/faults/`. It contains one JSON file per case.
The first six also have an identical copy under `runs/<run_id>/`.
The suite checks the existing smoke and full reports byte for byte, even
if a case fails. `test-metal`
also exercises the probes on synthetic weights without a checkpoint.

## Report schema

Reports from `test-real`, `test-real-smoke`, `test-real-faults`,
`test-metal`, `stage-scan` and `bench` carry `schema_version`. This section
describes version 3. Version 3 keeps the field names of version 2, but
several of them count other things, so do not compare those fields across
the two versions; the older scopes are under "Changes from schema 2".
`check_failure_report.py` refuses a report whose `schema_version` is not the
integer 3. The committed `phase2.3` to `phase2.6` reports in `docs/metal/`
are version 3, made at the revision in their `repo_revision`. In the Phase 2.7
archive the full report is version 3, and the decision and the two replays are
version 4, which `check_selection_report.py` reads. The version 2
reports they replaced are in the git history, and the smoke runs at
`0449cf7` are version 2.

### Checkpoint revision

Production runs check the revision before opening either converted store.
For a local download, every shard must have current Hugging Face download
metadata with the same commit and a matching SHA-256 ETag. A cache snapshot
can supply the commit through its resolved `snapshots/<commit>` path and
each shard's identity through its blob link. Any shard notes present must
agree with the snapshot. These checks use recorded identities and do not
rehash the weight files. Both `make verify` and the standalone `verify`
default to production. For unpinned fixtures use `SPEC=registry` with make
or `--spec registry` with the executable.

After a production catalog open is attempted, reports include the pin
(`expected_revision`), the observed commit (`source_revision`) and its
source (`source_revision_evidence`, either `shard_metadata` or
`snapshot_path`). Unconfirmed values are `unknown`. A missing, conflicting
or different revision fails the run with field `source_revision` and
leaves `gate_closed` false in full mode. Earlier schema 3 compute reports
that give only `expected_revision` require separate provenance evidence.

### Writing a report

Every argument of `test_real` is an option followed by its value. An unknown
option, an option given twice, a missing or empty value, or a value that
starts with `--` ends the run with exit status 2 and `error.stage` `usage`.
`error.field` is the option without its dashes (`runs-dir`,
`phase0-kernels`), or `arguments` for an unknown option or an argument that
is not an option, so `--phase0-kernels ""` is a usage error.
`make test-real-negative` makes 24 such runs, and runs with missing or
unusable files, and requires each exit status and a parseable failed report.

A report an earlier run left at `--json` is removed when the run starts,
and the run never removes `--json` afterwards. The copy under
`--runs-dir`/`<run_id>`/ is written first, then the one at `--json`. Every
report has `report_write: {"json": ..., "runs_copy": ...}`: `true` for a copy
that was written, `false` for one that could not be, `null` for one that was
not asked for. When the run itself passed but a copy could not be written,
the other copy says `passed: false`, with `error.stage` `report` and
`error.field` `runs_dir` or `json`. A run that failed keeps its own `error`.
When `--json` cannot be written, the runs copy is rewritten to say so, or
removed if that fails too. A full report sets `gate_closed` only in a copy
that says the run passed.

`test_metal`, `test_routed`, `test_sublayer`, `stage_scan` and
`phase2_bench` write their reports, failed ones included, the same way
(`persist_run_report` in `tests/metal/compute/report.h`): runs copy first,
the same `report_write`, and the same `report` error when a copy of a
passing run could not be written, so a report never says `passed: true`
when the run exits 1. They do not remove an earlier `--json` themselves;
their `make` targets delete it before the run. Their reports made before
the change that added this paragraph have no `report_write`, among them the
committed `phase2.3-m5pro-bench-run*.json`,
`phase2.3-m5pro-stage-scan.json`, `phase2.4-m5pro-routed.json` and
`phase2.5-m5pro-sublayer.json`. The field was added and no field changed
meaning, so the schema stays at version 3.

A run that stops early keeps the work done so far beside its `error`. A
smoke report keeps its finished slots and sublayers, with
`coverage.slots_planned` and `coverage.sublayers_planned`. A full report
keeps its results so far. A sample report keeps `standalone` (with
`slots_planned`), `expert_trace` and `additional_experts` of the experts that
finished, and `sublayer_smoke: null`. A sample run stops with stage
`sample_parity_coverage` when a standalone projection left out a kernel
variant or an exception binding.

### Sublayers of `test_real`

The `sublayer_smoke` object of a sample report and each entry of
`sublayers` in a smoke or full report describe one sublayer run four times
on the same routes: BF16 with the full trace, F11 on the control kernels
with the trace, F11 on the candidate kernels with the trace, and F11 on the
candidate kernels without trace. `runs` lists them with the kernels each
asked for (`kernels_are` is `requested`), their dispatch counts and their
scratch. The sample's `router_dispatches` and `sublayer_dispatches` are the
first, BF16 run's.

`passed` requires, when the host reference was asked for, a host comparison
that ran with the host's routes equal to the device's and found no
difference. It also requires that both traced F11 runs equal the BF16 run at
every stage, that the untraced run equals it at every BF16 stage and the
output, `dispatches_as_planned`, `slot_layouts_as_planned`,
`routes_same_in_every_run` and no nonfinite output. `slot_layouts_as_planned`
is also false when a run's plan put a route on another slot, layout or
exception binding, or handed the dispatcher other kernels than the run asked
for; `plan_fault` then names the run and the fault.

In the `ms` of a smoke or full entry, `device` adds the time of the four
router submissions with the route selection to that of the four sublayer
submissions (with the probes, in faults mode). `load` covers the eight
routed slots, `host_reference` reading the router and the shared expert from
the checkpoint and computing the reference, and `stage` the staged residents.

The exp-stage fields describe the BF16 run against the host reference.
`silu_values` counts the SiLU values that were measured, and is 0 without a
host comparison. `silu_values_expected` (top_k x inter + shared_inter) and
`exp_max_ulp_allowed` are always set. `silu_max_ulp_vs_host`,
`silu_values_beyond_bound`, `sig_ulp_vs_host` and
`sig_rounds_apart_from_host` are `null` without a host comparison.
`host_comparison_policy` states the rule: the exp stages by ULP distance
within `exp_max_ulp_allowed`, zero and subnormal values on both sides 0 ULP
apart, and `exp_value_rule` checked first, so that a SiLU that is not
finite, or a sigmoid outside +0.0 to 1.0, differs at any distance.

`host_comparison_policy` also names the `underflow_stages`
(`routed_terms_bf16`, `routed_sum_f32`, `routed_sum_bf16`, `gated_bf16`,
`out`) and their `underflow_rule`: for each hidden element, the values of
those stages are either all the host reference's or all those of one of its
executions that flush FP32 subnormals, `ftz` (FTZ alone) or `ftz_daz` (FTZ
with DAZ), as in [numerical-contract.md](numerical-contract.md). Every other
value is compared bit for bit. `underflow_flushes_vs_host` counts what the
comparison took from those executions over every element, also when it
stopped at a difference, and is `null` without a host comparison:
`elements_ftz` and `elements_ftz_daz` count the elements that follow each
execution (an element that both give is counted under `ftz`), and `values`
counts, by stage, the values that differ from the reference's. A device
that keeps subnormals reports zeros. `unanchored_vs_host.classification` is
`underflow_flush` when the sigmoid rounds as the host's and the comparison
held, so that every gated or output word that differs from the host's own
reference is a flush it took; `sigmoid_rounding` and `unexplained` keep
their meaning, and `none` means no word differs. In a full report,
`coverage.underflow_flushed_elements` adds up the flushed elements of the
sublayers in `coverage.sublayers_host_matched`, and
`coverage.host_differing.underflow_flushed_elements` those of the others.

`comparisons_ran` says which of the four comparisons ran: `bf16_vs_host`,
`f11_control_vs_bf16`, the candidate (`f11_dec4_vs_bf16` in a sample report,
`f11_candidate_vs_bf16` in smoke and full) and `untraced_vs_traced`. Each key
of `first_difference` holds, in this order of precedence:

1. a difference that was found: its text in a sample report, an object with
   `stage`, `rank`, `expert`, `element`, `expected_bits`, `actual_bits` and
   `text` in a smoke or full report;
2. `null` when the comparison ran and found no difference;
3. `"not run"`, or `"not run: <reason>"` when the reason is known.

`bf16_vs_host` can hold a difference although `comparisons_ran.bf16_vs_host`
is false: stage `routes` or `route_weight_f32` when the host selects other
routes than the device's logits gave, `host_reference` when the host could
not select routes or compute the reference, and `layout` when the BF16 run's
traced layout cannot hold the reference. `host_reference_error` says which.

In a full report the exp-stage maxima under `coverage` (`silu_max_ulp_vs_host`,
`sig_max_ulp_vs_host`, `sig_rounds_apart`) cover the sublayers counted in
`coverage.sublayers_host_matched`: host comparisons that ran and found no
difference, `null` when there is none. A comparison that found a difference
may have measured a value no exp gives, so its figures are under
`coverage.host_differing` instead.

### Coverage of a sample report

`unique_coverage` is the union of the three standalone slots and the
sublayer's eight routed experts. A routed expert that is also a standalone
target counts once in `unique_slots`, `unique_projections`, `packed_bytes`
and `exception_bytes`. `standalone` and `sublayer_routed` give the two parts
(`sublayer_routed.slots_also_standalone` the overlap).
`f11_variants_per_projection` (`min`, `max`, `projection_runs`) counts the
kernel variants of the standalone and chained projections only, and
`standalone_comparisons` and `standalone_path_checks` cover the same
projections; the sublayer's runs are in `sublayer_smoke`.
`global_exc_bin_bytes` is the size of the whole exception list, not the part
the run read.

### The sublayer report of `test-metal`

`submissions` counts the batches the test committed itself and waited for
successfully, a batch committed against a check included once it completed
(`submissions_counted` says so). Combines through `Dispatcher::run_combine`
are submissions too and are not counted. `cases` lists 13 cases, among them
`sublayer_dispatch_writes`, which runs every dispatch of a sublayer on its
own.

- `combine.sigmoid_max_ulp_vs_host` is the largest distance over the gates
  whose FP32 sigmoid is a normal number on the host and on the device and
  within the bound, `null` if there is none.
  `combine.sigmoid_classes` puts every finite gate in one class:
  `both_normal`, `host_subnormal_device_nonzero` (each with `gates` and
  `max_ulp`), `both_zero`, `host_subnormal_flushed` (+0.0 for a host
  subnormal) and `refused`. `combine.sigmoid_max_ulp_population` gives the
  host's counts (`host_normal`, `host_subnormal`, `host_zero`) and, in
  `host_subnormal_on_device`, what a separate measurement of the subnormal
  gates gave: `zero`, `subnormal`, `normal` within the bound, and `illegal`
  for a value the comparison refuses, each `null` when not measured. That
  measurement must classify each gate as the sweep did.
- `sublayers_vs_host.comparisons_attempted` counts the host comparisons
  asked for, `comparisons_completed` those that ran on a sound, fully traced
  run, and `comparisons` those that found no difference. `silu_max_ulp`,
  `sigmoid_max_ulp` and `sigmoid_rounded_apart` cover the last alone, and are
  `null` when there is none. `unanchored.runs` counts the same runs.
- `sublayers_vs_host.boundary_gate` is the first gate whose normal sigmoid
  rounds to another BF16 word than the host's within the bound, or else the
  first gate at a rounding boundary on the host. `rounds_apart_examples`
  gives the first such gate by cause (`normal`, `flushed`), `null` when there
  is none. `boundary_gate_rounds_apart` is `null` when the comparison did
  not run. `gate_sublayers` says whether the fixture was available, which
  gates the gate sublayers took and whether each completed.
  `boundary_gate_controlled_element.control_held` says whether the element
  had a shared value of 1.0 and a routed sum of +0.0; its `out` and
  `unanchored_reference_out` are `null` otherwise.
- In `qwen4_sublayer`, `router_dispatches`, `sublayer_dispatches`,
  `scratch_bytes`, `routes` and `route_sync_single_unwarmed_us` come from the
  first scenario's untraced BF16 run, and are `null` when it did not
  complete. Each entry of `timing_samples.configurations` comes from that
  configuration's own untraced run: `sampled` says whether it completed,
  `gpu_us` (and the matching `single_unwarmed_gpu_us` key) is its time or
  `null`. `weight_layout` and `exception_binding` are what that run's plan
  resolved every route to, and `requested_gate_up_variant` and
  `requested_down_variant` the kernels its plan handed the dispatcher
  (always `null` for BF16); each is `null` when the run did not complete or
  its plan did not match the configuration, which fails the case.

### Changes from schema 2

Schema 2 changed while it was current, so the form of a version 2 report
follows from its `repo_revision`. The version 2 reports were committed under
the names below until version 3 reports replaced them; the git history keeps
them at these revisions:

| Report | Revision | Form |
|---|---|---|
| `phase2.3-m5pro-bench-run*.json`, `phase2.3-m5pro-stage-scan.json` | `55e0f9d`, `28a3a2e` | Benchmark and scan reports; none of the fields below |
| `phase2.4-m5pro-routed.json` | `7f6fbd6` | Routed report before `submissions_by_kind` and `weighted_sum_subnormal` |
| `phase2.5-m5pro-real-sample.json`, `phase2.5-m5pro-sublayer.json` | `cad5e42` | Three-run real sublayer; sublayer report without `sublayers_vs_host` |
| Smoke reports at `0449cf7` (not committed) | `0449cf7` | Three-run real sublayer with `silu_values` |

What those reports, and later ones where named, count differently:

- Routed report at `7f6fbd6`: `submissions` counted the routed submissions
  only, not the standalone weighted-sum and SwiGLU ones. From `a4a91b0` on,
  still in schema 2, it is the sum of the three kinds in
  `submissions_by_kind`, and `weighted_sum_subnormal` is reported.
- Real sublayer at `cad5e42` and `0449cf7`: three traced runs (BF16, F11 on
  the control and on the candidate kernels), no untraced run. The sample's
  `router_dispatches` and `sublayer_dispatches` were those of the last run,
  the F11 candidate's. `passed` did not include the untraced comparison, the
  dispatch and layout checks or `routes_same_in_every_run`; the plan check
  (`plan_fault`) came at `9af68f0`, in schema 3. `ms.device` covered three
  router and three sublayer submissions, and `ms.host_reference` built the
  reference from the staged residents instead of the checkpoint's tensors.
- `silu_values` at `0449cf7` was the population from the shape (top_k x
  inter + shared_inter), and `null` in a smoke entry without a host
  reference. It now counts measured values, 0 without a host comparison; the
  population is `silu_values_expected`. The `cad5e42` sample report has
  neither field.
- `unique_coverage` at `cad5e42` counted the three standalone slots only
  (`unique_slots` 3, `unique_projections` 6).
- `first_difference` held the forms of its revision; the precedence above
  is that of the current code.
- Full report: until `9af68f0`, `coverage.sig_rounds_apart` and the
  exp-stage maxima covered every sublayer whose host comparison ran, those
  that found a difference included; since then they cover
  `coverage.sublayers_host_matched`, and `coverage.host_differing` holds the
  others.
- `combine.sigmoid_max_ulp_vs_host` at `cad5e42` covered every gate whose
  host and device sigmoids both had a nonzero exponent, at any distance.
  From `e2346a5` to `e82a041`, in schema 2 and 3, it covered every gate
  within the bound: kept subnormals and gates where both values are zero
  included, normal values beyond the bound left out. Since `e82a041` it
  covers gates with both sigmoids normal within the bound, and
  `combine.sigmoid_classes` counts the others.
- The sublayer report at `cad5e42` has no `sublayers_vs_host`. When it was
  added (`d97bbee`, schema 2) its `comparisons` counted every attempt, the
  failed ones included; schema 3 reports count those that found no
  difference, and `comparisons_attempted`, `comparisons_completed` and the
  `null` distances came at `e82a041`.
- `submissions` in the `cad5e42` sublayer report also counted batches whose
  wait failed; it now counts completed batches only.
- `qwen4_sublayer` at `cad5e42` has no `timing_samples`. Before `e82a041`
  a timing that was not measured was written as 0, and `timing_samples`
  took its layouts from a separate planning run and its variants from the
  request.
