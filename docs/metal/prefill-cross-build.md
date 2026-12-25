# Check chunked Qwen4 prefill across two builds

A change to the expert cache can change the generated code even with every
new prefill switch off. Use [prefill_cross_build.py](../../tests/metal/decode/prefill_cross_build.py)
to run the same forced chunked call on two independent ordinary libraries.
A is the baseline and B is the candidate. Run the harness from a single
checkout that contains both the runner and the
[offline checker](../../tests/metal/decode/check_prefill_cross_build.py).
Neither engine checkout needs to contain the harness.

## Choose the comparison

One directory covers one ID file, context and cache selection. The default
`--mtp both` runs off and on separately. Use `--mtp off` or `--mtp on` for
a narrower check. Collect a complete second session in its own directory.
Keep the order A, B, B, A in each session.

For native timing use a quiet Apple Silicon Mac on AC and clean checkouts.
Build and install each ordinary Metal library in its own tree using the
same compiler and flags. Record the full commit and library SHA-256 at
build time, and rebuild after moving a checkout to another commit. The
runner rejects a library whose opt-in prefill variables differ from those
in its own sources. That catches the two example libraries swapped or left
stale. Between commits with the same variables, only the digest recorded at
build time can. Use these arguments with the capture script.

| Arguments | Value |
| --- | --- |
| `--root-a`, `--root-b` | Separate Git checkout roots containing `stbl/libstbl-metal.dylib` and their own shaders |
| `--revision-a`, `--revision-b` | Distinct full Git commits, for example the commits starting at `4a6a92bf` and `7f7b1771` |
| `--library-a`, `--library-b` | Distinct ordinary library SHA-256 digests |
| `--compiler` | Common compiler version and flags without local paths |
| `--ckpt` | Local Qwen4-35B-A3B BF16 checkpoint alongside its F11 and residual stores |
| `--ids`, `--source` | A [training ID file](prefill-profile.md#run-a-session) and its mix, `prose` or `code` |
| `--context` | Positions, including room for 256 retained tokens after the prompt |
| `--out` | New private directory outside the checkouts |

Choose one cache setting per experiment.

- To exercise both defaults, pass `--policy-a` and `--policy-b` with the
  expected policy number of each build. The slot argument to both opens
  is zero. For the example commits above, both numbers are 2.
- To hold the cache constant, omit the two policy arguments and pass
  one positive `--capacity`, for example `--capacity 3840`. Both opens
  must return that capacity. This experiment leaves default selection
  untested.

On the 48 GiB M5 Pro, the policies use the requested context to select
the following capacities. The 5,120-slot default uses parallel CRC.
The other entries use serial CRC.

| Policy | Through 16,384 | Above 16,384 |
| --- | ---: | ---: |
| 1 | 5,120 | 4,096 |
| 2 | 4,608 | 4,096 |
| 3 | 4,608 | 3,840 |

A 32K comparison of policies 2 and 3 gives `ineligible` even if the
predictions agree. Inspect `cache.expected`, `cache.observed` and
`cache.reasons`. The policy numbers in `cache.versions` are the ones you
supplied. For an automatic open, `cache.matching_versions` lists the policies
that match both the observed slot count and CRC mode at this context.
Fixed-capacity runs leave the list empty. Policies 2 and 3 both match through 16,384,
so a short context cannot tell which one a build has. Run the
fixed-capacity comparison separately. The checker withholds timing
comparisons whenever effective slots or CRC differ between builds or
disagree with the requested settings.

## Reproduce the CPU check

In Bash, set `A` and `B` to two simulator source roots with different
ordinary CPU libraries under `tmp-objects`. Set `CKPT` to the
[converted four-layer fixture](prefill-hybrid.md#reproduce-the-fixture-check)
and `OUT` to an empty scratch directory. Run from the harness root.

```bash
tests=tests/metal/decode
python3 -B "$tests/test_prefill_cross_build.py"
head -n 18 "$CKPT/ids.txt" > "$OUT/input.ids"
for session in first repeat; do
    python3 -B "$tests/prefill_cross_build.py" --root-a "$A" --root-b "$B" \
        --lib-a tmp-objects/libstbl.so --lib-b tmp-objects/libstbl.so \
        --source fixture --ids "$OUT/input.ids" --context 22 --mtp both --ckpt "$CKPT" --out "$OUT/$session"
done
python3 -B "$tests/check_prefill_cross_build.py" "$OUT/first" --repeat "$OUT/repeat"
```

This ran on x86-64 WSL2 with Python 3.12. The simulator uses 80 slots
and two retained tokens per window. Its source snapshots have no verified
Git revision. The checker reports `diagnostic`, omits timing comparisons
and rejects the replay with `--require-timing`. The offline tests also ran
on Windows. The native launch tests use stand-ins for the host and workers.
These checks establish no Metal speed, memory fit or production parity.

## What the runner checks

For each MTP mode, two separate parity processes run first, one per build.
Each compares a live continuation with one after save and reload. The
checker compares the next token, final FP32 logit bits, position, seven
fixed proposals and confidence bits when enabled, and two continuation
tokens and logit rows. A serialized MTP image contains a price measured
at open. Its byte comparisons stay within that open.

The four timed processes each open once at position zero with an empty
expert cache. Each measures one synchronous `stbl_prefill` with a last-row
logits buffer and two consecutive greedy decode loops. The first retains
tokens 1 through 128 and the second retains 129 through 256. The first
can pay for pending work from the last prompt tile. Draft verification
and rollback are inside each loop. The checker matches all retained IDs,
next predictions and lookup counts across builds and sessions. Hits
and misses can differ.

The supervisor holds the shared benchmark lock and passes it to each
native worker. Each launch needs the [suite](phase5-suite.md) host checks
and a 60-second quiet VM preflight. Monitoring continues through exit.
The runner rechecks both builds and the checkpoint after each worker.
The worker checks its assigned build before loading it and sets
`STBL_METAL_ROOT` to that checkout's `stbl` directory. A small environment
allowlist excludes inherited engine, loader and tracing controls. Layer
prefill, batch lookup, fast planning and prefetch fill are off. The
eight-reader setting comes from the source default. The ordinary ABI
reports slots and CRC but has no reader-count query.

The harness records the supplied compiler label and hashes of resolved
paths, libraries, shaders, selected sources, configuration, tokenizer and
store manifests. The suite fingerprints payload metadata to avoid warming
the weights. The OS file cache remains uncontrolled. The hashes cannot
prove which compiler produced a binary, authenticate a regenerated archive
or distinguish two physical Macs with identical recorded host facts.

## Read a native pair offline

Use the checker command above with the native directories and add
`--require-timing`. To verify a specific comparison, give the same revision
and library pins, `--input-sha256` for the original file and optionally
`--build-a` and `--build-b` for the complete build digests. The
`harness_host.revision` field identifies the runner. Each engine has a
separate revision under `builds`.

Keep the manifest, ID files, attempts, logs, raw worker JSON and completion
hashes together. Redirect reports outside both directories. A flagged or
failed worker stops capture. Preserve its directory and start a fresh
sequence. The checker rejects incomplete, overlapping and reused sessions.
It also compares the engine timers of every prefill and decode window with
all others in both sessions. Two intervals that share three timers to the
nanosecond count as one measurement, even after changing the wall time,
hits and misses, one or two timers or the cumulative counters. An archive
with every timer rewritten still looks like a new measurement.

Each MTP group reports individual runs and separate comparisons for each
ABBA and the pool. The [noise rule](prefill-qualification.md#read-the-verdict)
pairs adjacent runs, always dividing B by A. Prefill gain is `1 - B/A`.
For each arm, divide its range by its median. The larger ratio is the
repeat noise. A median paired slowdown `B/A - 1` strictly above that
noise vetoes the comparison. Prefill and each decode window have
separate noise estimates. Inspect
`prefill_regressions` and `decode_regressions` separately.

The checker exits 0 for a complete diagnostic or a repeated native
`no_regression_detected` result. A clean native `single` screen,
`regression`, `ineligible`, `failed`, `incomplete` or `contaminated`
exits 1. Usage errors exit 2. A successful capture of one clean session
exits 0 so a script can collect the repeat.

A result covers only the supplied case. Check `coverage.native_cases`
and `coverage.missing_repeated_cases`. A `capacity` of zero there means a
default open. A fixed-capacity run never closes one of those cases, even if
the default has the same slots. Repeat both mixes and both MTP
modes at 4096/8192, 8192/16384 and 8192/32768 input/context separately.
The checker always leaves `default_qualified` false. The unmodified
[project checks](../../CONTRIBUTING.md), full-context capacity, application
latency and automatic path selection need their own evidence.
