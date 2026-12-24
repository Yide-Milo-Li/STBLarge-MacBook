# Where Qwen4 prefill spends time as context grows

Use a [prefill profile](prefill-profile.md) in `trace` mode to investigate why
the gain over chunked prefill changes between 2,048 and 8,192 tokens. The
`crossover` matrix includes both lengths for the same training mix with MTP
off. Keep the budget and [switches](prefill-combinations.md) fixed across
lengths. Use the ordinary build and paired timing sessions to measure the
gain. The diagnostic build adds host work and writes JSONL during the call.

## Read a capture

From the repository root, set `SESSION` to the trace session directory,
`TRACE` to one complete JSONL call and `OUT` to a separate private directory.
The profile checker replays the recorded schedule of each attributed call.
It also checks the input, build, output and counters. The session reader
runs it before grouping the calls. The single-file reader checks the
schedule without the manifest and accepts calls that start after a prefix.
Use a fresh file for each call. An appended second call, a missing summary
or a mixed call ID fails validation.

```sh
tests=tests/metal/decode
python3 -B "$tests/test_prefill_attribution.py"
python3 -B "$tests/check_prefill_profile.py" "$SESSION" > "$OUT/profile.json"
python3 -B "$tests/prefill_attribution.py" "$SESSION" > "$OUT/attribution.json"
python3 -B "$tests/prefill_attribution.py" "$TRACE" --bucket-size 8 > "$OUT/detail.json"
```

Earlier captures still work with the profile checker. Attribution requires
the versioned `attribution` object on the final line. The existing
[F11 replay](wide-f11-experts.md#replay-a-layer-trace) can consume the
extended layer records unchanged.

## Compare the calls

1. In `by_context`, compare the first 2,048 keys of each run. Then look at
   the later buckets of the 8,192-token call. The bucket size defaults to
   2,048. The configured context limit appears separately in
   `attribution.context`. A query at absolute position *p* sees *p + 1*
   causal positions before selection. These lengths include the prefix.
2. Compare `dense` submissions for GDN and QSA. With an index budget of
   2,048, the first extra complete four-key group arrives at length 2,052.
   `selection` distinguishes tiles before, across and after this threshold.
   `mode` records a whole submission, a split front or back, or parallel
   QSA. A split charges the host block selection to the back record's
   `qsa_select_us`. A scalar selector inside an encoder has no separate timer.
   For parallel QSA, verify `index_budget` against the model configuration.
   The reader uses that value to label tiles, and the submission order
   alone cannot confirm it.
3. Compare routed jobs and submission counts alongside the waits. In
   `by_span`, check whether the last pass is short, how many expert batches
   it needs and how often it submits reductions. Use `by_layer` to locate
   the layers that account for a difference. A larger share of time in QSA
   submissions common to both arms can reduce the relative benefit of
   grouping experts. Check that possibility against the capture.

Each table partitions the same submissions. Read `encode_us`, `commit_us`,
`wait_us` and `gpu_us` separately. GPU work can overlap host time. The
inclusive `mtp_flush_us` already covers its submissions. `call_host` holds
the call-wide row and slot waits, cache lookup, router selection and head
scan. These measurements have no per-tile attribution.

Compare `head_scan_us` only within the same path. For calls of at least
64 tokens, chunked prefill includes the initial `bounded_head()` check
and any deferred tiles' input checks in that timer. Layer-wise prefill
performs those checks outside its head timer. Both paths include the work
in the full prefill call.

Both readers reject MTP submissions that take longer than their flush. The
profile checker also rejects a capture if its host intervals or its GPU
times add up to more than the timed call.

## Submission boundaries

Each completed command buffer has one `seq` within a `call_id`. The
zero-based `span_start` and `span_rows` describe the enclosing layer pass or
chunk. `first` and `rows` give the absolute start and width of the work.
`stage_dispatches` lists its components. A `mixed` record has only one GPU
and wait measurement. Splitting either by dispatch count would assign
unmeasured times to individual kernels.

- A dense tile records its actual zero-based `layer` and `layer_type`.
  Chunked prefill can include the preceding layer's experts and reduction
  in the same buffer. `routed_layer` identifies that layer even in the head.
  A value of `-1` indicates no such additional owner. `fold_rows` identifies
  GDN work retained from the preceding chunk.
- Layer expert submissions name the layer that leased the slots. They
  cover a span, with the exact absolute positions in `job_positions` in
  run order. `retry=1` means the encoder rebuilt a lost binding. Host
  encoding includes both attempts. Only the committed dispatches and
  jobs count. Reductions record the actual contiguous range, including
  partial and coalesced batches.
- MTP uses its own QSA layer zero. Its positions are the anchors, one
  before the true successor. The first token establishes a carry without
  a projection. An incoming pending prefix can add work before the first
  new tile. Chunked prefill leaves the last tile pending.
- A submission touching multiple buckets stays in one `crossing` group.
  `first_bucket` and `last_bucket` bound the covered buckets inclusively.
  `context_min` and `context_max` give the observed extremes. Sparse expert
  jobs can skip positions between them.

## Host checks

The commands above ran on x86-64 WSL with Python 3.12 and a four-layer
Qwen4 CPU dispatcher fixture. Checks covered MTP off and on, combined
switches, a partially retained prefix, a lost binding and a one-row tail.
Separate CPU runs used a synthetic zero-filled prefix and a 2,048-key
index budget to exercise the boundary at lengths 2,051 through 2,053.
Parallel QSA checks used synthetic records and the CPU dispatcher with
the device eligibility check bypassed in a private test build. The mock
GPU values carry no performance information. Device attribution requires
fresh Metal captures.
