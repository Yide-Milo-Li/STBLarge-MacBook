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
does not time projection, cache acquisition or decode.

## Data and ordering

`encode_gpu_routing` takes three distinct dispatcher buffers, all starting
at offset zero. Keep them alive through `wait`. Discard a failed batch.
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
slot and raw FP32 weight bits. A high bit in word zero rejects the whole
window. Its low bits give the first invalid position, starting at zero.
Ignore all other words on rejection.

## Evidence and acceptance

The harness compares every valid word with a packet built by CPU
`select_routes` and `forward_routes`. A difference in count, first-use ID,
rank slot or any weight bit exits with status 1. Nonfinite fixtures must
report the same first rejection. Setup and dispatch errors exit with status 2.
The first mismatches show the fixture, shape, field index and hexadecimal
words. Slot and weight indices are flattened as position × K + rank.

On x86-64 Ubuntu 24.04 under WSL, GCC 13.3 ran 120 synthetic cases through
a local CPU dispatcher and a simulator compiling the two shader functions
as C++. The cases include equal logits, signed zeros, cutoff ties,
underflow, nonfinite inputs, shared experts and disjoint windows. All
packets matched. Five host packet mutations and six shader mutations were
detected. The simulator uses host math for exponentiation and division.
This evidence covers indexing, ordering and the parity check only.

Apple GPU compilation, FP32 parity and performance remain unverified.
Device exponentiation, division or subnormal handling can change a rank
or a weight bit. Keep the CPU result authoritative even when a difference
would disappear at BF16 precision.
