# Qwen4 GPU route selection

This standalone experiment starts with BF16 router logits. The decoder still
uses CPU `select_routes`. No checkpoint, slot table or expert weights enter
the experiment. The separate build file is `tests/metal/qwen4-gpu-routing.mk`.

## Running the checks

From the repository root, run the CPU oracle and readback checks with

```sh
make -f tests/metal/qwen4-gpu-routing.mk -j2 CXX=g++ test-qwen4-routing-host
```

The same makefile has two Apple Silicon targets for `CXX=clang++`.

* `test-qwen4-gpu-routing` builds the dispatcher and loads
  `kernels_qwen4_routing.metal` as an auxiliary library. It takes the
  exclusive benchmark lock. For each width it measures ten submissions of
  the random Qwen4 fixture after one warmup. It checks every submission.
* `test-qwen4-gpu-routing-mutations` runs the test executable with
  `--check-only` under the shared checkpoint lock. It requires a clean
  baseline, then changes one shader expression per run. Each change must
  produce its expected mismatch. A compile or setup failure fails the test.

The timing lines give mean microseconds per window. `encode` covers
`begin_batch` and both dispatches. `commit_wait` covers submission through
completion. `gpu` is the device interval inside that wait. `readback` is
the CPU copy from the shared packet after completion. Buffer allocation,
logit upload and CPU verification are outside these intervals. The test
does not time CPU selection, projection, cache acquisition or decode, so
its numbers alone do not show a speedup.

## Data and ordering

`prepare_routing_exp` fills one read-only buffer per dispatcher. Pass it to
`encode_gpu_routing` alongside the three distinct dispatcher buffers for
logits, scratch and output. All start at offset zero. Keep them alive
through `wait`. Discard a failed batch.
The input holds 1 to 8 contiguous positions with 32 to 1024 experts each
in multiples of 32. K ranges from 1 to 8. Qwen4 uses 256 experts and K = 8.

1. `qw_route_rows` uses one 32-lane group per position. Each lane sums its
   exponentials in increasing expert order, then adds XOR partners at
   distances 16, 8, 4, 2 and 1. Selection compares the rounded probabilities
   and breaks membership ties by lower expert ID. It gathers above-cutoff
   IDs before cutoff ties, then runs the 32-slot bitonic network from
   `core/router.h`. This last step determines equal-score ranks. A padded
   halving tree sums the selected scores before the final division.
2. `qw_route_union` reads the scratch rows in position and rank order.
   A single thread handles at most 64 pairs. It assigns an expert its slot
   on first use, matching `forward_routes`. These slots index the window's
   union. They carry no cache residency information.

For N = positions × K, scratch uses 2N 32-bit words. Readback uses 1 + 3N
words, independent of the number of experts. Word zero gives the unique
count, followed by N expert IDs padded with zeros, then N pairs of union
slot and raw FP32 weight bits. Bit 31 in word zero rejects the whole
window. Its low bits give the first rejected position, starting at zero.
Ignore all other words on rejection and route the window on the CPU.

A position is rejected for a nonfinite logit, or with bit 30 also set when
its smallest logit is more than 80 below its largest. The CPU accepts such
finite rows. The [M5 Pro flushes subnormals](phase4-dense.md) and the CPU
keeps them, which can change a tie at the cutoff and so the selected
experts. Within the limit, every exponential, probability and weight is a
normal FP32 value for up to 1024 experts.

## Matching the host arithmetic

At `8e9dbb4` the M5 Pro selected the same IDs and ranks as the CPU but
the check-only run found 420 different FP32 weight words. The first
disjoint row differed by one ULP. That comparison did not isolate the
contributions of exponentiation and division.

The revised prototype tabulates the host's scalar exponential once, before
it sees any input. For a positive difference with exponent E, one of the
two BF16 operands has magnitude at least 2^(E−1). That operand falls on a
grid spaced 32,768 FP32 ulps apart. The other operand leaves a remainder
whose distance to the nearest grid point has at most eight significant
bits. [The generator](../../stbl/models/qwen4_moe/metal/routing_exp.h)
packs the 2,048 possible remainders for each grid interval. Differences
below 2^−26 give a rounded exponential of one. The GPU looks up the
remaining values and divides positive normal floats with a 24-bit
quotient and a final round to nearest, ties to even.

The prototype allocates 69,337,088 bytes for this table. The executable
reports setup time separately. The production decoder allocates none of
it. Selection, normalization, ordering and the union run on the GPU in
the prototype. The CPU oracle and its exact comparison are unchanged.

## Evidence and acceptance

The harness compares every valid word with a packet built by CPU
`select_routes` and `forward_routes`. A difference in count, first-use ID,
rank slot or any weight bit exits with status 1. A rejected fixture must
report the expected position and reason. Setup and dispatch errors exit with
status 2. The first mismatches show the fixture, shape, field index and
hexadecimal words. Slot and weight indices are flattened as position × K +
rank. A failed run also lists the differing words per fixture. The `equal`
and `signed-zero-and-subnormal` fixtures only take the exponential of zero
or of a negligible difference, so an error there points at selection,
ordering or the union.

On x86-64 Ubuntu 24.04 under WSL, GCC 13.3 ran 160 synthetic cases through
a local CPU dispatcher and a simulator compiling the two shader functions
as C++. The cases include equal logits, signed zeros, cutoff ties, the
widest accepted span, underflow and nonfinite rejections, shared experts
and disjoint windows. All packets matched, both with gradual underflow and
with the shader code running under FTZ and DAZ. Five host packet mutations
and nine shader mutations were detected. One of them moves the exponential
of every odd expert by one ULP. The simulator uses host math for
exponentiation and division. This evidence covers indexing, ordering,
subnormal handling and the parity check only.

A separate 161st case routes three positions to A, B and A at K = 1.
The third position must reuse the first slot. The WSL simulator matched
all 161 cases and caught all ten shader mutations, including a search
that forgets earlier slots.

The revised shader matched all 161 simulated cases and caught 11 mutations,
including truncated division.

At `a7c9d00` on the M5 Pro, both the timed and check-only native runs
matched all 161 cases. Neither run found a difference in the count,
first-use IDs, rank slots or FP32 weights. The host detected all five
packet mutations. The GPU test detected all 11 shader mutations, including
918 changed weight words for the one-ULP exponential mutation and 798 for
truncated division. Preparing the table took 18.7563 ms in this run.

This establishes parity for the standalone fixtures. The production decoder
still selects routes on the CPU. The test does not measure end-to-end decode
with GPU routing.
