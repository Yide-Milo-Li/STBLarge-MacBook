# Wide GDN stage for Qwen4 prefill

The [stage driver](../../tests/metal/decode/test_wide_gdn_schedule.cpp)
extends the [projection experiment](wide-gdn-projection.md) from three
matrices to one attention site. It uses deterministic synthetic BF16
weights and residual streams with the dimensions in the
[decode fixture](../../tests/metal/decode/fixture/config.json).
The driver builds separately from the decoder. It changes no shader,
production scheduler, default, or C entry point.

## What a group does

A group starts with four residual streams per position. It ends with the
attention write-back and the normalized streams ready for the MLP mix.
This matches a site with a standalone entry norm. The driver excludes the
previous MLP write-back, PLE, routing, expert work and vocabulary projection.

The [schedule](../../stbl/models/qwen4_moe/metal/wide_gdn_schedule.cpp)
submits one command batch per group. Tile 0 runs the existing
`encode_gdn_columns` control. It completes entry, attention, fold and
exit for up to eight positions before starting the next bank. The control
uses the device's usual choice of shared or split column projections.

Tiles 16 and 32 force the selected kernel even for a short final group.

1. Normalize and mix each bank of up to eight positions. Retain its mixed
   input and injection weights. Keep the original residuals read-only.
2. Gather the mixed inputs for one wide QKV projection and one wide Z
   projection. Scatter into each bank's normal GDN scratch slots.
3. In increasing position order, run the small A and B projections,
   convolution, normalization, gates, recurrence and gated output. Fold
   exactly the active positions before the next bank reads the history
   and recurrent matrix. Each bank keeps its own gated vectors.
4. Gather those vectors for one wide output projection. Scatter the
   results and run the residual combine and next norm for each bank.

The column kernels and `kForwardWidth` keep their original eight-position
limit. The experiment builds an additional entry into the same column
encoder to skip only QKV, Z and the output projection.

## Storage and failures

Call `plan_wide_gdn_stage` for the active length and trace setting. The
scratch budget covers complete active banks, including the full eight-slot
column layout of a short bank. The untraced control reuses one bank.
The candidate keeps three separate projection workspaces so all three
kernel width words can be checked after completion. Each takes
`2 * positions * (K + rows) + 8` bytes rounded up to a multiple of 16.
Parity mode adds a state snapshot per bank and FP32 projection sums.
The control also stores independent split GEMV outputs in that mode.

Weights, the input, both exit buffers and persistent state are separate
from this budget. All external spans start at 16-byte offsets. Read-only
spans may overlap each other. No writable range may overlap any other
live range. Keep the buffers alive and free of conflicting access until
the synchronous call returns. The dispatcher orders dependent kernels
from their declared slices.

The driver checks context, shape, budget and spans before opening a batch.
A failed encode discards the entire unsubmitted batch. The cursor advances
only after a successful wait with the expected dispatch count. A failed
wait or inconsistent completion leaves the cursor failed. Discard output
and restore the last good state and position together. The batch destructor
drains in-flight work. If completion cannot be established, retain the
buffers and reopen before resuming. Never replay against a partially
updated state.

## Reproduce the checks

From the repository root with a C++17 compiler and Python 3, run

```sh
make -C stbl/metal/engine -j2 test-wide-gdn-stage-host test-wide-gdn-stage-mutations
make -C stbl/metal/engine -j2 test-wide-gdn-stage-host-sanitize
```

The Linux/WSL simulator compiles the wide, convolution, gate and fold
kernels as C++. It uses ordered host reductions and checks the recurrent
matrix and BF16 outputs against the single-step reference. It defers
reads to the wait and runs auxiliary kernels on copies of their declared
ranges. Fault cases cover missing storage, a missing library, late encode
failure, commit refusal, lost completion and an incomplete dispatch count.
Both builds let each writable range reach the last 16 bytes of every
other range and require a refusal. After a lost completion or a wrong
count, the host test restores the state and position, reuses the dirty
scratch and compares the outputs with a clean run.
The mutation test requires the expected diagnostic for each changed source.

Both builds compare the three FP32 projections and their BF16 rounding
against split GEMV. They compare complete bank bytes, including inactive
slots, pending deltas, gated vectors and the state after each fold. The
driver reconstructs the history ring from absolute positions. Single
groups start at position 2051 with nonzero history and matrix data.
Repeated groups start at zero and process 65 positions with different
splits, including a one-position tail. Every run checks both exit buffers
and final state. The host tests establish no Metal arithmetic, barrier
behavior or performance result.

## Native parity and timing

On an Apple Silicon Mac with Metal 3.2, inspect the build and shader paths
with this dry run.

```sh
make -j2 -n -C stbl/metal/engine test-wide-gdn-stage bench-wide-gdn-stage
```

Run each target separately without `-n`, parity first. Use the same quiet
machine on AC power for the projection and stage experiments. Both native
stage targets take the benchmark lock. Record the revision, commands,
complete output and exit status. The driver prints the compiler, device,
math settings, shader hashes, seed and control selection. It checks
lengths 1, 7, 8, 9, 15, 16, 17, 31 and 32 for each width that fits.

The benchmark warms both paths, then records untraced control, candidate,
candidate, control samples for each case. Pair 0 with 1 and 3 with 2.
Compare `elapsed_s` for the synchronous stage, including validation,
batch creation, encoding, gathers, scatters, barriers, folds, exits and
the wait. `encode_s` runs through the last encode. `commit_s` runs from
commit to completion and `gpu_s` is the command buffer's GPU interval.

`setup_s` covers scratch planning and allocation. `with_setup_s` adds it
to the stage interval. `guard_s` reports the test fill, including any
first-touch cost. `total_s` includes all three intervals. Every sample
allocates new scratch, so `elapsed_s` and `commit_s` also contain the
GPU's first use of that buffer. Compare `scratch_bytes` before reading a
small difference as kernel time. Fixture creation, state reset and byte
comparisons are outside these measurements.
Discard runs with any failed check or memory pressure. A production
decision also needs native parity and improvement on an untraced prompt.
