# Batched routed SwiGLU for Qwen4 Metal prefill

Leave this experiment disabled for normal use. On a 48 GiB M5 Pro with
Qwen4-35B-A3B at `e340dd0f`, the first 128 decode tokens took longer with
batched SwiGLU than with the original layer pass. Batched SwiGLU plus
pipeline also slowed both decode windows against chunked. These screens
used 4,096 input tokens, an 8,192-token context, MTP off and a 64 MiB budget.

To reproduce the experiment, set both `STBL_METAL_LAYER_PREFILL=1` and `STBL_METAL_PREFILL_BATCH_SWIGLU=1` for
[layer-wise prefill](device-prefill.md). The library reads the switches on each
call. Any other value of the second switch keeps one routed activation per
job. Chunked prefill, verification and single steps use their existing kernels.
The cache contents after prefill can still affect decode time.

Each nonempty expert submission packs its gate/up vectors in job order, runs
one SwiGLU over the active jobs and writes each down result to its original
position and route rank. The weighted sum reads ranks in router order. A
lease can end with a partial submission. The next submission reuses the
workspace only after completion. A lost completion retains the whole span
and requires reopening the model.

The packed layout charges the job table and one workspace against
`STBL_METAL_LAYER_PREFILL_BYTES`, along with the aligned span and scheduler
tables. A tight budget can still force chunked prefill. Check the span count,
capacity and shared buffer bytes in `stbl_metal_prefill_stats` after each call.
The shared buffer count excludes the host tables.

## Reproducing the checks

Run the host planner checks from the repository root.

```sh
make -C stbl/metal/engine -j2 CXX=g++ test-prefill-batch test-prefill-batch-sanitize
```

The [ABI comparison](../../tests/metal/decode/test_layer_prefill.py) accepts
`--batch-swiglu`. Choose a prompt that fits in one span with the default budget.
An optional `--budget` then compares both layouts at a limit that gives the
packed layout a longer span. Use `--draft` for MTP. The
[fault test](../../tests/metal/decode/test_layer_prefill.cpp) exercises the
packed layout when the second switch is set to `1`.

On x86-64 WSL with g++ 13.3, a CPU dispatcher and the converted four-layer
fixture, 25 positions took 1,434,016 shared bytes in the control and 1,225,120
when packed. At 1,250,000 budget bytes, capacity rose from 16 to 24 positions.
With 80 cache slots and drafts off and on, the prediction, final logit bits,
saved state, fixed drafts when enabled and continuation after restore matched
chunked prefill. The mock used `STBL_METAL_F11_COLUMNS=0`. These checks cover
host scheduling and simulated computation only. Native Metal, grouped F11,
device memory pressure and throughput require separate measurements.
