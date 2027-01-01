# Tiered KV on Qwen4 Metal

Use this experimental option when active attention history takes too much unified memory.
It keeps a fixed window of recent keys and values and reads older rows from local storage.
Every selected row keeps its BF16 bits. Random reads compete with expert streaming and
can increase both prefill time and the pause between tokens. The default stays resident.

## Run

Build the library from this checkout as in [the Metal instructions](README.md).
The default keeps all KV rows resident. To opt into automatic sizing, run one
of these commands on a Mac.

```sh
stblarge run Qwen/Qwen4-35B-A3B --ctx 65536 --kv-policy auto --reserve 12
stblarge serve Qwen/Qwen4-35B-A3B --ctx 65536 --kv-policy auto --reserve 12
```

| `--kv-policy` | Behavior |
| --- | --- |
| `resident` | Keep all rows in memory. Ignore an inherited hot window. |
| `tiered` | Keep 32,768 recent positions or use a positive `STBL_METAL_KV_HOT` value. |
| `auto` | Use the resident path through a context of 32,768. For larger contexts, plan the window and expert slots together. Ignore an inherited hot window. |

The CLI overrides `STBL_METAL_KV_POLICY`. Leaving both unset preserves the
original controls. For example, these commands select a fixed window.

```sh
STBL_METAL_KV_HOT=32768 stblarge run Qwen/Qwen4-35B-A3B --ctx 65536
STBL_METAL_KV_HOT=32768 stblarge serve Qwen/Qwen4-35B-A3B --ctx 65536
```

## How automatic sizing works

At open, the context limit determines the allocation. For a larger context
the initial target is 32,768 hot positions. If padding and staging would
erase the saving, the engine keeps the full history resident. It prices resident and
windowed layouts using one VM snapshot after staging the weights. It includes
the full cost of future gather buffers, the draft layer if enabled and the
prefill workspace. A slot consumes a whole block in the expert buffer.
The startup line reports the actual slot count and how many would fit with
resident KV under the same limits. This comparison is an estimate, not a
second model load.

With automatic slots, the engine keeps KV resident unless a window buys at
least an eighth more expert slots. Host selection and cold reads slow every
forward, and [6% more slots did not make up for them](results.md#resident-or-windowed-kv-at-64k).
Above 131,072 positions the planner can choose 16,384 hot positions if that
buys one more token's routed experts (eight on Qwen4-35B-A3B).
It also tries the smaller window when the larger one would miss the minimum
slot count. If 24,576 hot positions fit the same expert pool as 16,384,
the planner keeps the larger window. It tries 8,192 only when resident KV
and both the 32K and 16K windows fall short of the minimum. Meeting this
minimum takes priority over both thresholds.
If scratch space is unavailable, auto can fall back to a resident layout
that fits the budget.

A positive `--experts` fixes the slot count. Auto can still save KV memory
with a smaller ring but will not spend those savings on slots. Neither the
slot pool nor the ring changes size during a live sequence. In long-context
auto mode, `serve` uses Metal's own headroom plus the session allowance when
no other limits are set. Use `--headroom 15` to request 15 GiB of headroom.

Actual committed tokens determine when data moves. The engine appends
complete groups of four older positions as they leave the window. Short
prompts in a large context use the resident attention path. Auto allocates
the shared staging buffer before the first call that can spill a full group,
or before using a restored cold prefix. Later turns can reuse it.
Before each prefill and the first staging allocation, auto rechecks available
memory. It estimates future page use from planned allocations and the change in
process footprint since startup. Low headroom triggers a warning even with
fixed slots or layer prefill off. The engine can reduce optional scratch or
fall back to chunked prefill. This cannot guarantee that macOS will avoid
compression or swap.

The 8K, 16K and 24K alternatives and contexts beyond 64K are experimental. The allocation
policy does not extend the model's trained context limit.

## Environment controls

The decoder reads these settings at open.

| Variable | Meaning |
| --- | --- |
| `STBL_METAL_KV_HOT` | Unset, empty or `0` uses resident K/V. A positive multiple of four sets the hot window in tokens. |
| `STBL_METAL_KV_DIR` | Existing writable local scratch directory. Defaults to `TMPDIR` or `/tmp`. Use a filesystem with enough free space for the whole session. |
| `STBL_METAL_KV_TRACE` | Optional path for a new diagnostic [selection trace](kv-replay.md). Use a fresh path per model open and leave this unset for timing. |

Changing the hot window leaves the model's position limit and requested context
unchanged. A short conversation that fits in the window
spills no K/V. Check the `KV window` line at open for the context, K/V allocation
and whether the window covers the whole context. An older Metal library cannot
honor an explicit window or trace request. To disable tiering, unset
`STBL_METAL_KV_HOT` and reopen the model.

Use [`--reserve GIB`](README.md) to size the expert cache at startup. For example,
`STBL_METAL_KV_HOT=32768 stblarge run Qwen/Qwen4-35B-A3B --ctx 65536 --reserve 12`
budgets the hot window, index, shared staging and other decoder buffers before
choosing the number of expert slots. With limits active, the slot count can
change when you change the window. A positive `--experts` overrides these limits.

On the 48 GiB M5 Pro, reducing the default for long contexts
from 3,840 slots to 2,304 frees 6,408 MiB of buffer space. More expert
misses can slow both prefill and decode. Use the same count for both
arms of a KV comparison. Omit `--experts` or use zero for automatic sizing.
The [64K measurements](results.md#optional-tiered-kv) used 1,792 slots
with drafts on. These commands use that budget, a local checkpoint and the Python entry
point in this checkout. Run one at a time. For `serve`, put the checkpoint
before `--ctx` and `--port`.

```sh
STBL_METAL_KV_HOT=32768 python3 -B -m stbl.cli run "$CKPT" --ctx 65536 --experts 1792
STBL_METAL_KV_HOT=32768 python3 -B -m stbl.cli serve "$CKPT" --ctx 65536 --experts 1792
```

## What stays in memory

Qwen4-35B-A3B has ten QSA layers and one extra QSA layer when drafting. Each layer
keeps two KV heads, each with 256 BF16 elements in each plane. Together the planes
cost 2,048 bytes per token per layer. The window has 20 extra rows for incomplete
groups, speculative positions and writes across the end of the ring. The decoder
keeps the full pooled index, one 256-byte entry per four positions per layer.
Index scores and token history also grow with context. GDN and the n-gram ring
stay resident.

At open the decoder budgets one staging buffer, capped by the number of cold
groups a query can reach. With this checkpoint it holds up to 4,096 four-row
groups across eight columns, 32 MiB of BF16 rows plus 514 KiB of address maps. Main and
draft layers reuse it after each command completes. The layer-wise prefill
budget is separate. The host reserves a 32-bit lookup entry per readable cold
group and a 32-bit group ID per staging slot. A fixed K/V window bounds only
part of the process footprint. File-backed
pages, snapshots and temporary buffers still count toward memory pressure.

The x86-64 Linux host check used the Qwen4-35B-A3B layouts with seven drafts
and a context of 65,536. The layout functions reported 704.43 MiB for K/V
and 44.00 MiB for the pooled indices with a 32,768-token window. The host
dispatcher allocated 32.50 MiB for shared staging. Together the changes reduce
the QSA buffer reservation by 671.08 MiB at that context. This comparison
excludes host lookup tables, the rest of the model, expert cache, file caching
and process overhead.

## Storage and exactness

Each QSA layer has its own temporary file. The engine removes the name immediately
after creation and closes the file on reset, replacement or model close. Each
four-row record stores K, V and a CRC32C tied to the generation and position.
The production record is 8,196 bytes. For a committed prefix of length N and
window H, a main layer holds `floor(max(0, N - H) / 4)` records. The draft's
committed prefix is one token shorter. An in-place state load can temporarily
require room for both generations. The space check at open covers one active
spill. Other writers, including the server's idle sessions, can still fill the
volume. Leave room for both or set `STBL_METAL_KV_DIR` on a separate volume.

Nearby queries often read the same groups. On macOS the temporary files
use the filesystem cache with read-ahead disabled. The system can reclaim
cached pages. A smaller Metal allocation can reduce physical footprint
without reducing peak RSS or freeing the same amount of system memory.
Check compression, pageouts and swap activity across the whole run.

The indexer still scores the complete prefix. Equal scores keep the earlier
group. The decoder reads the union of the selected cold groups once per layer
and forward and keeps the original logical masks for each query. Block zero,
the final normalization block, the order of FP32 operations and the BF16 rounding
points stay the same. Draft extensions reuse the anchor's selection and its staged
cold rows. During layer prefill, consecutive tiles within a span reuse validated
cold groups in the same staging buffer. A tile pins every group it uses until
all its columns finish. A new span, a new draft, another layer or a restored
session gathers its own rows.
Only accepted rows can enter the file. A small window can move selection to the host at
positions where the resident path uses a single GPU submission.

After the first eviction, the main decoder on the M5 Pro can reuse the
parallel QSA workspace. It computes logits and value products by block
and reduces them in the original order, even beyond 32,768 positions.
The draft layer, other devices and runs without enough workspace use
the serial kernel for gathered rows.

The portable Metal session image still contains all live rows in logical order.
It is independent of the window and the lifetime of the temporary files. A load
prepares every replacement file before changing a live sequence. The existing
model, layout, history and image checksum checks still apply. A failed active
read or eviction stops the operation. Reset or restore a valid state before
continuing. Reopen the model if a device completion was lost.

The server's `--session-budget-gib` and `--session-disk-gib` govern saved
conversations separately from the active ring. In tiered mode, a snapshot too
large for the remaining memory budget can go directly to a preallocated file.
For example, add `--session-budget-gib 0 --session-disk-gib 8` to `serve`
to allow 8 GiB of file-backed idle states and no RAM budget for them. A
[long session](results.md#restoring-a-saved-session) needed 1.34 GiB
for the state alone. A chat save can also contain a prompt checkpoint with
its own checksum. Import can temporarily require a second copy. Without
disk spill, a tiered restore keeps the full state if it fits by itself.
If only the checkpoint fits, the next turn prefills the last answer again.
With disk spill disabled or out of space, the server can drop an idle session.
Keep the conversation history so it can be sent again. Explicit slot saves need
space in the chosen save directory, including space for the old and new files
during replacement. A filesystem that cannot preallocate the file can refuse
the save. C clients supplying their own `stbl_state_save` buffer must provide
the full size returned by `stbl_state_size`.

## Verify

Run the host checks from the repository root on a POSIX host with a C++17
compiler and Python 3.12 or later. The server checks use the project's
NumPy and tokenizers dependencies.

```sh
make -C stbl/metal/engine test-kv-host test-kv-sanitize
make -C stbl/metal/engine test-server-http
python3 -B stbl/test_tiered_sessions.py
```

On a Metal-capable Mac, `CKPT` is the checkpoint with its converted stores and
`IDS` is a file of valid token IDs. The four-token test window deliberately forces
eviction during a short run. Use absolute paths.

```sh
make -C stbl/metal/engine test-kv-attention
lib="$PWD/stbl/libstbl-metal-qwen4.dylib"
tests=stbl/metal/tests/decode
python3 -B "$tests/test_tiered_kv.py" --lib "$lib" --ckpt "$CKPT" --ids "$IDS" --quick
python3 -B "$tests/test_kv_session_transfer.py" --lib "$lib" --ckpt "$CKPT" --ids "$IDS" --drafts
python3 -B "$tests/test_server_http.py" --lib "$lib" --ckpt "$CKPT" --tiered-kv
```

Use `--extended` in place of `--quick` for the rollback and split-span matrix.
For fault injection, run `make -C stbl/metal/engine test-kv-decoder CKPT="$FIXTURE"`
on a converted `decode --write-fixture` checkpoint.
The separate `decode --write-kv-fixture` variant puts two QSA layers next to
each other. Use that converted checkpoint with the Python matrix and a build
that defines `STBL_DECODE_FIXTURE` and sets `STBL_METAL_ANY_SHAPE=1` to test
workspace reuse across layers.
With the Linux simulator, run the following extra check against the converted
dual-QSA fixture. It compares the predicted token, logits and saved state
with and without rank storage reuse. The 200-position case writes the shared
outputs in two reductions. Two 512-position spans cover a short tail and a
full second span in separate calls.

```bash
make -C stbl/metal/engine test-kv-retention \
    KV_FIXTURE_LIB="$lib" CKPT="$CKPT" IDS="$CKPT/ids.txt"
```

The session transfer check needs at least 27 IDs. The HTTP test runs both
draft modes with a zero memory budget for idle sessions. It interrupts a stream,
restarts the server and compares a restored conversation with a fresh prefill.
The direct attention check uses synthetic inputs and compares the traced
FP32 results, including sparse masks
and an empty closing block. An isolated layer test cannot qualify a full model
at the same context length.

For a fixed-length engine probe use the same training IDs, context, slot count
and draft mode in separate processes with `--hot 0` and the candidate window.
The probe's `--capacity` sets the expert count that the clients call `--experts`.
To test automatic sizing, replace `--capacity 2304` with `--reserve 12`.
For the adaptive policy, replace `--hot "$hot"` with `--kv-policy auto`.
Use a context larger than 32,768 and a prompt that crosses the chosen
window to exercise cold reads. `kv_policy` reports the chosen window,
planned device staging, the two required memory estimates before optional
retention, the resident and selected slot counts, and extra whole slots.
`kv_open`, `kv_prefill` and `kv_end` report actual allocations and traffic.
The probe clears inherited `STBL_CACHE_*` limits so the reserve adds to the
engine's default headroom. On builds with cache counters, `cache_policy`
reports the budget, the retention target, gaps at handoff and protected
decode slots. A requested policy may be inactive. For example, segmented LRU
with drafts starts at the first decode forward that finds the cache full.
The example needs at least 4,096 input IDs and a fresh output path.

```sh
for hot in 0 2048; do
    python3 -B "$tests/kv_probe.py" --lib "$lib" --ckpt "$CKPT" --ids "$IDS" \
        --context 8192 --prompt 4096 --tokens 256 --hot "$hot" --capacity 2304 --drafts 0 \
        --out "kv-$hot.json" || exit 1
done
```

Compare token hashes and effective slots before using the times. Check the
memory counters, power and thermal state. Preserve rejected runs and repeat
in both orders. Use a trace to check group counts and replay selections.
Leave tracing off for performance comparisons. The probe measures the engine
and excludes tokenization and client rendering.

## Repeat the 64K fill

Use the checkpoint, library and test directory above. This generates the
independent input for the [measured runs](results.md#optional-tiered-kv).
Each record is tokenized separately. The sequence tests exact output and
memory use. It does not measure retrieval quality.

```sh
work=$(mktemp -d) || exit 1
python3 -B - "$CKPT" "$work/ids.txt" <<'PY'
import sys
sys.path.insert(0, "stbl")
from run import Tok

tok = Tok(sys.argv[1])
ids = []
for i in range(100000):
    area = ("oak", "pine", "maple", "beech", "elm", "spruce", "cedar")[i % 7]
    text = (f"Survey record {i + 1}. In sector {(59 * i + 47) % 953} at station {area}-{i % 163}, "
            f"the team counted {(13 * i + 89) % 157} seedlings and logged {1 + (293 * i + 13) % 701} "
            f"litres of water. The comparison record is {1 + (37 * i + 5) % max(1, i)}.\n")
    ids.extend(tok.encode(text, add_special_tokens=False))
    if len(ids) >= 65280:
        break
else:
    raise ValueError("not enough input IDs")
with open(sys.argv[2], "x") as out:
    out.writelines(f"{t}\n" for t in ids[:65280])
PY
hot=32768
python3 -B "$tests/kv_probe.py" --lib "$lib" --ckpt "$CKPT" --ids "$work/ids.txt" \
    --context 65536 --prompt 65280 --tokens 256 --hot "$hot" --capacity 1792 --drafts 1 \
    --out "$work/kv-$hot.json"
```

Run the probe again with `hot=0` only when there is room for the resident
control. Both runs can take over an hour. Compare the following SHA-256
values from each report. The output includes the first choice at prefill
and a prediction at every subsequent step.

| Field | Value |
| --- | --- |
| `input_sha256` | `458857b8691f1dc878b10f55fd1e27ab5570505171eee552b3f52da1d497f659` |
| `output_sha256` | `a907872936333c6dc08b5924894c5466171d519e91b27090f753e15596dcf765` |

The probe checks the final position. The capacity measurements also
sampled system memory throughout each process. They required normal
pressure and no swap growth from the start, with a 60-second allowance
only for compression. Timing excludes any compression, pageout or swap
activity, including during that first minute.
