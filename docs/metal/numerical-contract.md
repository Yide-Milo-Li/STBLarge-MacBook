# Metal numerical contract

Metal kernels use the device's native FP32 arithmetic. The host reference keeps
IEEE 754 gradual underflow. The following rules apply to projections, SwiGLU,
the routed weighted sum and the shared expert's gate and final add. They do not
apply to [drafts in 4 bits](README.md#drafts-in-4-bits), which the main model
verifies with the exact weights.

## What must match

| Comparison | Requirement |
| --- | --- |
| F11 or F11res decode vs. source BF16 | Preserve all 16 bits of every word, including subnormals, signed zeros, infinities and NaN payloads. |
| Metal F11 vs. Metal BF16 | On the same device with identical inputs, operation order and math settings, require zero differing FP32 bits and BF16 words at every captured stage of finite computations. This includes subnormal values and the sign of zero. |
| Metal vs. ordered host reference | Keep the prescribed operation order and BF16 round-to-nearest-even points. Require exact results for ordinary arithmetic on normal values and exact zeros. Apply only the stage-specific checks below for underflow and nonlinear functions. |

## Underflow

An FP32 subnormal satisfies `0 < |x| < 2^-126`. Even with `MTLMathModeSafe`
and precise math functions, device arithmetic may treat a subnormal operand as
signed zero (DAZ) or replace a subnormal result with signed zero (FTZ).
See the [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf),
sections 8.1 and 8.5.

The exception applies only where an operation reads or produces a subnormal.
For example, a BF16 input of `2^-127` times `4` gives a normal `2^-125` on
the host and can give `+0` if the device clears the input. A final magnitude
threshold cannot identify this case. Keep the original input bits and trace
the first difference. Do not clamp weights or activations, emulate gradual
underflow in kernels, or apply a global error tolerance.

## Host comparison checks

- **GEMV and routing.** Keep the ordered projection comparisons and the exact
  route membership, rank and rounded weight checks. A mismatch without a
  stage-specific check remains a failure.
- **SwiGLU.** The [gate sweep](../../stbl/metal/tests/compute/test_metal.cpp)
  separates finite cases where the gate, host SiLU or host FP32 product is
  subnormal. In this group a differing BF16 product must be zero with the
  host product's sign. Elsewhere both the FP32 and BF16 products must match
  exactly. The sweep checks one paired up value per gate.
- **Routed weighted sum.** For each [boundary case](../../stbl/metal/tests/compute/test_routed.cpp),
  all BF16 terms, the FP32 sum and the BF16 sum must jointly match one
  reference execution with gradual underflow, FTZ alone or FTZ with DAZ.
  Preserve the four accumulators and their addition order.
- **Weighted sum, gate and final add of a real sublayer.** The
  [real-checkpoint comparison](../../stbl/metal/tests/compute/real_sublayer.h)
  applies the same rule to each hidden element: its BF16 terms, FP32 and
  BF16 routed sums, gated value and output must jointly match the host
  reference with gradual underflow, or its execution with FTZ alone or FTZ
  with DAZ. Those executions start from the reference's own routed values,
  route weights, rounded sigmoid and shared values, so they differ from it
  only where an operation reads or produces a subnormal, and there they give
  the zero of that value's sign, carried through the later arithmetic
  (`+0.0 + -0.0` is `+0.0`). Every other stage keeps its own check.
- **SiLU and sigmoid.** The [sublayer comparison](../../stbl/metal/tests/compute/sublayer_compare.h)
  allows up to [`kExpMaxUlp`](../../stbl/metal/compute/reference.h) (3 FP32 ULP)
  before rounding. For this distance alone, two values that are each zero or
  subnormal have distance zero. Check the device sigmoid against the host's,
  then use the traced device sigmoid to recompute the gated branch and final
  add exactly, or by the underflow rule above. This isolates a possible BF16
  rounding boundary in `exp`.
- **Gated residual.** The [dense test](../../stbl/metal/tests/decode/test_dense.cpp)
  applies these rules to the grouped norm, the low-rank activation, the stream
  mix and the write-back. Projections must be exact. The device's `rsqrt`,
  SiLU and sigmoid are checked by distance, and every value computed from them
  must equal the reference that starts from the traced device value, or its
  execution with FTZ alone or FTZ with DAZ.
- **GDN.** The same test applies the rules to a GDN step and to the layer's
  FP32 state after it. The `exp` and sigmoid values of the gates keep
  `kExpMaxUlp`. The kernel builds `log1p` from a logarithm, a division and a
  multiplication, and the test allows it 6 ULP. Each function is compared
  with the host's function of the device's own argument.
- **QSA.** The same test applies the rules to a QSA step. Every `exp2` of the
  attention and every gate sigmoid keeps `kExpMaxUlp`. From the traced values
  the FP32 softmax sum and the output before its rounding must equal the
  reference's bits. The block list must be the reference's selection from the
  device's scores.
- **N-gram update.** The same test applies the rules to the update of the
  n-gram layer. Its three `rsqrt` values and its sigmoid are checked by
  distance. From the traced values the dot product and the convolution before
  its rounding must equal the reference's bits, and the ring row and the
  streams its words. A row read from the checkpoint has no tolerance.

Run `make -C stbl/metal/compute test-host test-metal` on a Metal-capable Mac.
Its reports separate FTZ differences from unexpected differences. The
unexpected counts must be zero. A device may preserve
subnormals, so the tests require no particular number of flushes.
