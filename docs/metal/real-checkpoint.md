# Metal smoke test for Qwen4-35B-A3B

Run this check on a Metal-capable Mac with the pinned BF16 checkpoint and
its converted stores. Set `CKPT` to the checkpoint directory. The Makefile
looks for the stores at `$CKPT.f11` and `$CKPT.f11res`. Use `F11_DIR` and
`F11RES_DIR` to override those paths.

```sh
make -C stbl/metal/compute test-real-smoke CKPT="$CKPT"
```

The target runs seeds 1, 2 and 42 in order and stops at the first failure.
For a single seed, run `make -C stbl/metal/compute test-real CKPT="$CKPT" MODE=smoke SEED=2`.
The default mode of `test-real` remains `sample`.

## What a pass covers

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

## Reading the reports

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
