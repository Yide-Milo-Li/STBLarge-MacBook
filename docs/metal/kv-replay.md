# Replaying Qwen4 KV selections

Set `STBL_METAL_KV_TRACE` to a new file for one diagnostic decoder run. The sink opens it
exclusively with mode 0600. It records the host or device block list after the command
finishes. It stores no token IDs, activations or paths. Keep tracing off for speed checks.
Close the decoder before replay so the file includes the final record counts.

`STBL_METAL_KV_TRACE_BEGIN` and `STBL_METAL_KV_TRACE_END` select a half-open range of
zero-based tile starts. All columns of a tile and all extensions of an included MTP
anchor stay together. The default covers the full context. The filter keeps all events,
so a bounded trace reports **captured attention reads** and **whole-run writes and expert
bytes**. Use an unfiltered trace for a whole-run traffic total. One query can list 512
groups, so bound the range for a long prompt.

## Host check

This example uses a synthetic two-layer trace, a C++17 compiler and Python 3.12 on
Linux. Run from the repository root. It needs no device or weights.

```sh
work=$(mktemp -d)
tests=stbl/metal/tests/decode
c++ -std=c++17 -O2 -Istbl "$tests/test_kv_trace.cpp" -o "$work/test_kv_trace"
python3 -B "$tests/test_kv_replay.py" "$work/test_kv_trace"
"$work/test_kv_trace" "$work/example.jsonl"
python3 -B "$tests/kv_replay.py" "$work/example.jsonl" --windows 4 8 12 --io-dir "$work" --scratch-mib 1 > "$work/report.json"
```

With four hot positions, the example reads seven groups in five runs. It writes three
groups on restore and evicts three more. With twelve hot positions it only reads experts.
Omit `--windows` to compare 8192, 16384, 24576 and 32768 positions. Other windows must be
positive multiples of four. For a captured run, `--input FILE` and `--build FILE` add
SHA-256 fingerprints of the token file and decoder binary. Keep the checkpoint revision,
options and phase timings alongside the trace.

## Trace records

Each line is a JSON array. The sink writes `["kv2",begin,end]` first, then the decoder
supplies `["shape",kv_bytes_per_token,winning_groups]` and `["layers",main_qsa_count,has_mtp]`.
The row size includes both BF16 planes of one layer. `has_mtp` is 0 or 1.

`["q",phase,layer,position,column,width,words]` describes one query at its absolute
position. Columns run from zero through `width - 1` without interleaved events. Each
five-word entry contains the logical block ID and four 32-bit masks, lowest position
first. Keep the closing block even when its mask is empty. Phases are `prefill`,
`layer_prefill`, `main`, `verify`, `mtp`, `mtp_extend` and `mtp_hint`. MTP uses layer zero
and width one. Each extension preserves the preceding selection and adds its own bit.

| Event | Position | Count |
| --- | --- | --- |
| `commit` | New committed main length | Newly retained rows |
| `rollback` | Retained length, including pending rows | Rows dropped from the last verification |
| `mtp_commit` | New committed MTP length | Rows flushed, including cache-only work |
| `reset` | 0 | 0 |
| `load` | Restored main length | 0 |
| `experts` or `<phase>_experts` | Work start | Delta in expert read bytes |

With MTP, flushes up to `max(0, main_length - 1)` precede every main commit. Layer prefill
folds each layer's tiles before the span commits. A final pending forward can have reads
without writes. Reset and load start new reuse histories.
`["end",query_count,event_count]` counts shape and layers as events. Replay rejects
incomplete tiles, missing layers or flushes, invalid masks, inconsistent prefixes and
missing trailers. A sink that loses a record writes no trailer. A run that recovered from
a forward that failed between its QSA layers is rejected too.

Expert events count the bytes whose reads finished between the start of that work and its
last expert wait. Reads that complete between two measured phases appear as unattributed
`experts` events. This includes hints and intervening cache warm-ups. The trace excludes
reads before the first sample and after the final one. A speculative read can count toward
a later phase.

## Reading the report

Each layer merges the columns of one tile. `column_groups` counts requests before merging.
Each resulting four-token group belongs to its oldest selected row. `hits` and `misses`
partition the committed history. The subset `staged_hits` counts cold rows by group
when MTP extensions reuse the same draft's anchor or consecutive prefill tiles reuse
validated groups in the same layer and span. Replay also accepts `kv1` traces, which
only reuse MTP anchors. If a `kv2` capture starts inside a span, the report sets
`partial_prefill_stage`. In that case the first observed tiles start with an empty
simulated stage and their read counts are estimates. Capture from a span boundary
for exact prefill counts. Decode-only comparisons exclude prefill reads.
Earlier provisional rows are `uncommitted` and rows
projected by this tile are `supplied`. Token counts split mixed groups exactly.
`loaded_tokens` is the subset of committed tokens supplied by the last load.

The oldest `max(0, prefix - window) // 4` groups are cold. Compare `cold_groups`,
`misses` and `write_groups` with the live cold groups, reads and writes from
`stbl_metal_kv_stats`. `read_spans` counts adjacent runs. `peak_tile_bytes` measures
the largest single gather. Reuse distance counts tiles between reads in the same layer,
with one for consecutive tiles. `traffic_bytes` sums KV payload reads, eviction and
restore writes, and expert bytes. It excludes store metadata, integrity checks and the
cold groups that a session save reads back.

`--io-dir DIR` also times a serial replay in a private temporary file. It compares
resident views, memory copies and cacheable file reads of the same runs. Expert deltas
are replayed in order. Offsets wrap within the scratch file. `--scratch-mib` defaults
to 64 for the file and each of two buffers. `--max-io-mib` limits replay traffic to
1024 MiB across windows by default, excluding file initialization. The p95 and p99
times include Python overhead and page-cache effects. They cannot establish physical
SSD traffic, concurrent stalls or decoder speed.

## Checking a decoder

`stbl/metal/tests/decode/kv_probe.py` runs one greedy continuation of a token file in its
own process, with a fixed length. `--trace FILE` captures the selections and stops with an
error if the replayed reads, writes or cold groups differ from `stbl_metal_kv_stats`.
`--trace-decode` leaves out the prompt's selections. `--layer-prefill BYTES` selects
layer-wise prefill and fails if the engine falls back to chunks. `--help` lists the rest.

The report names the arm. `tiered` is false when the window covers the context, `prefill.slots`
is the effective slot count and `switches` holds the decoder's numerical controls.
Dumps, inherited trace settings and `STBL_METAL_PREFETCH_FILL` are off. An older library
runs as the resident arm only.

On macOS the six `process_*` samples span open, prefill, decode and close. Each reports
the current footprint, lifetime peak footprint, resident bytes, page-ins and disk counters
from [Darwin's RUSAGE_INFO_V4](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/resource.h).
Subtract consecutive disk counters to estimate process I/O per phase. The counters include
expert reads, model loading and diagnostic output. They cannot isolate KV traffic.
Use `process_closed.peak_footprint_bytes` for the whole run. The samples are null off macOS.

`prefill_work` and `decode_work` separate main forward times from the expert bytes
read by both models. `expert_wait_s` measures exposed main-model wait, while
`batch_encode_s` includes host encoding and work submitted to the device.
These counters do not partition wall time. `decode_work.disk_read_bytes` is the
macOS process delta for the same phase. `vm_decode_delta` supplements the full
run's VM checks. Compare the initial `verify_prior_s`, rounds and verified positions
when interpreting adaptive draft runs. Identical output IDs can take different work.
`through_token_positions` gives the actual retained and verified counts when a
round crosses the 128- or 256-position time marker. One round can overshoot a marker.
In `generation`, `by_width` and `by_keep` count rounds with one through eight verified
and retained positions, respectively. `schedule_sha256` hashes the ordered pairs of
verification width and retained count, one byte each. Equal digests identify the
same sequence of widths and lengths. Compare expert counters and output IDs separately.

On trace runs, `kv_prefill` and `kv_end` include cumulative `read_ns` and `write_ns`.
These measure successful synchronous KV store calls, including CRC checks and the readback
of each write. They exclude snapshot exports, file creation and the rest of the decoder.
Without tracing both fields are zero. A zero in that mode says nothing about storage latency.
The probe stops if a traced run moved cold groups but the library reported no time for them.
`--trace-decode` does not limit these fields. Subtract `kv_prefill` from `kv_end` for the decode.

`timing_excluded_by` flags traces, synthetic fixtures, runs without native Metal,
and compression, pageouts or swaps between open and close. `vm_flagged` is null
where these counters are unavailable. Even a clean run needs a paired comparison.
Draft counts follow measured times, so a traced run and a timed run can verify
different drafts. Check that their `output_sha256` values match. Read counts can differ.
