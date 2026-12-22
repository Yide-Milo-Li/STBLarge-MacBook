# Phase 4.0 — Qwen4 single-token decode groundwork

**Phase 4.0 passed on Apple M5 Pro.** The real checkpoint loaded, GD remained selected with an auxiliary library, and the mixed batch and all four sublayer outputs passed their checks. The CPU reference captured eight greedy predictions. Metal token decoding and the CUDA comparison were open at this point. The [decode loop](phase4-decode-loop.md) has run on the device since. No CUDA capture has been received.

The [host reference report](phase4-host-reference.md) covers the ordered host decode that Phase 4.1.1 built on this groundwork and its comparison with the CPU reference.

The [device archive](phase4-m5pro-groundwork.json) contains the measurements, CPU reference checksums and source identities. Both candidates used base `6a628d4` ([before the rebase](revisions.md)). The pilot ran on Git tree `81f08f0`. Only the test harness changed for the warmed run on tree `987bb0e`, preserved in commit `c4b9d7a`. The archive also lists the SHA-256 of each changed source file with LF endings.

## Layer map

The source is the [pinned configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and the [shard index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json). Both HTTP range reads and a scan of the Mac's 33 shard headers matched the index's 1,466 entries. The C++ inventory matched the names, dtypes and dimensions of all 1,102 main text tensors including the head. The Mac also passed sample store verification and staged the real weights.

| Field | Pinned value |
|---|---|
| Main layers, zero based | QSA at 3, 7, 11, 15, 19, 23, 27, 31, 35, 39. The other 30 use GDN. |
| PLE | Layer 1, from one-based `ple_layer_ids = [2]` |
| Hyper connections | Four streams of 2,048, rank 256, RMS epsilon 1e-6 |
| GDN | 16 key heads and 32 value heads of 128, convolution width 4 |
| QSA | 16 query heads and two KV heads of 256, 64 rotary dimensions, theta 10,000,000 |
| Indexer | Four heads of 128, one KV head, budget 2,048, compression ratio 4 |
| N-grams | 128 shards of 1,250,028 × 128 BF16 words, three I64 hash vectors |

`stage_decode_weights` takes an open production store, runs sample verification and publishes its result only after all checks pass. The 890 resident tensors include the head. Packed matrices go through the existing CRC and BF16 word comparison. Raw BF16 tensors read directly from the checkpoint. The 80 expert tensors stay with the cache. The embedding and n-gram tables keep file IDs and absolute byte ranges, so their store must remain open. The hash vectors stay on the host.

## M5 Pro measurements

The 48 GiB machine ran macOS 27.3 with Apple clang 21.0.0 on AC power. No thermal or performance warnings appeared. The host test and ASan/UBSan produced identical inventories. The selection tests and kernel pin passed. One interrupted invocation ended after the header check and contributed no measurements.

The pilot used five warm-up submissions per sublayer run. Some GPU times continued falling for dozens of submissions. The rerun used 512 warm-ups per sublayer and 128 per probe size. The archive keeps both sessions separate. The first table gives the rerun's dispatch medians in microseconds.

| Dependent dispatches per batch | CPU encoding | GPU | Commit to wait |
|---:|---:|---:|---:|
| 1 | 3.980 | 1.792 | 118.125 |
| 16 | 10.500 | 19.000 | 133.333 |
| 64 | 29.979 | 71.333 | 170.459 |

Each row covers 20 batches. From 16 to 64 dispatches, the GPU median rose by 1.09 µs per additional dispatch, including memory traffic and barriers.

| Run | Auxiliary library | GPU median (µs) | Mean (µs) | Maximum (µs) | Above twice the median |
|---:|---|---:|---:|---:|---:|
| 0 | Unloaded | 201.792 | 306.210 | 3,003.50 | 12 |
| 1 | Loaded | 196.104 | 275.348 | 2,035.37 | 12 |
| 2 | Loaded | 200.875 | 279.119 | 2,034.75 | 14 |
| 3 | Unloaded | 198.604 | 292.088 | 2,981.67 | 12 |

The run medians averaged 200.198 µs unloaded and 198.490 µs loaded (0.85% apart). Including all 800 samples, the corresponding means were 299.149 and 277.233 µs. The 50 spikes had a median spacing of 18 submissions within runs.

The median difference reversed between the two adjacent pairs. These runs show no consistent slowdown from loading the library. They cover one sublayer with fixed routes. Use the untrimmed samples when estimating cumulative time. A spacing of 18 submissions describes this sample and does not identify a periodic cause.

Keep write-back and normalization separate for the first decode measurement. The probe estimates the cost of a dispatch, but says nothing about the occupancy or memory traffic of a fused kernel. Adopt fusion only after both variants produce identical words and a paired test measures a repeatable gain on real inputs. Phase 4.1.2 ran that test and adopted the [fused form](phase4-dense.md#fusing-the-write-back-with-the-norm).

The original Phase 3 binding table kept entries in a sorted vector. Phase 4 uses an ordered map keyed by the start of each validated F11 block. Overlap removal checks the predecessor and erases entries starting inside the half-open range. The 6,857-entry test checks that touching blocks survive and replaced tokens expire. Both sides of the auxiliary-library experiment used the map.

### M5 Pro recheck after the review

The [recheck archive](phase4-m5pro-recheck.json) records two runs of tree `b3ecb85` (commit `6e6f172`) on AC power. Both passed the header scan, mixed-batch checks, GD selection and sublayer output comparison. The probe now isolates a forged buffer ID from overlap detection and checks ownership across dispatchers, the thread limit, grid overflow and the 4,096-byte inline argument boundary. Four guard mutations failed their respective tests. Each mutant stopped before encoding an invalid command. The clean controls passed before and after the mutations.

| Run | Staging (s) | Resident bytes | GPU medians in run order (µs) | GPU samples above twice their group median |
|---|---:|---:|---|---:|
| 1 | 7.91576 | 4,633,585,920 | 192.50, 192.00, 193.90, 196.27 | 0 of 800 |
| 2 | 7.46536 | 4,633,585,920 | 195.75, 193.88, 194.38, 196.54 | 3 of 800 |

The long GPU intervals in run 2 lasted 594.208, 1,379.750 and 697.625 µs. The host spent 17.916, 17.041 and 16.541 µs encoding those batches. The first two events were consecutive submissions. The earlier pattern of roughly 18 submissions between spikes did not recur. These data do not establish the cause or isolate the effect of buffering the log output.

On the same Mac, an isolated C++17 host benchmark inserted, replaced and matched 6,857 bindings of shape 16 × 512, checking every match. Over five trials at `-O2`, median time for the full sequence was 51.878 ms with the vector and 1.289 ms with the map. This measures the table operations alone. The cost of a complete cache miss, including I/O, CRC and Metal buffer binding, still needs a replay measurement.

## Reproduce the checks

Run at the repository root. The host test writes the tensor inventory to `stbl/build/metal/decode/inventory.txt`.

```sh
make -C stbl/metal/engine test-host test-sanitize test-stage test-stage-sanitize
make -C stbl/metal/compute test-host test-selection-host test-sanitize
make -C stbl/metal/weights test
python3 tests/metal/decode/check_groundwork.py --inventory stbl/build/metal/decode/inventory.txt
python3 tests/metal/decode/test_groundwork.py
```

The staging targets require NumPy and the in-tree converters. They use a two-layer checkpoint and host memory for allocations. The production entry point must reject that checkpoint. The fixture build passes its smaller geometry to the same verification and staging code, then compares all 54 resident tensors with their source bytes. The failure cases cover a corrupted expert, invalid hash ranges, nonfinite BF16 words and preservation of the previous output.

The archive checker needs the measured commits and their base in Git history. It reads the original blobs and verifies the pilot and warmed samples. It also checks the recheck archive's digest, recomputes all eight sublayer summaries and verifies the GPU event lists. Use `--print-tables` to print the original warmed tables. The optional `--npz` checks the original CPU file against its digest and per-array checksums. Without it the checker only inspects CPU metadata.

On the M5 Pro, use AC power and an idle machine. Record the revision, OS, power and thermal state alongside the raw output. The converted stores must be beside the checkpoint with suffixes `.f11` and `.f11res`.

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-selection-host
make -C stbl/metal/engine test-guards
mkdir -p stbl/build/metal/decode
out=$(mktemp -d stbl/build/metal/decode/device.XXXXXX)
git rev-parse HEAD > "$out/revision"
sw_vers > "$out/os"
pmset -g batt > "$out/power"
pmset -g therm > "$out/thermal"
make -C stbl/metal/engine test-metal CKPT="$CKPT" > "$out/run.log"
grep 'PASS Metal GD' "$out/run.log"
```

The test requires GD before and after loading the probe, checks both source hashes, and feeds an auxiliary result through the pinned SwiGLU and back. A rejected encode poisons the batch. A conflicting commit can retry after the first batch completes. Each kernel argument declares one slice and whether it writes. The caller must match the function signature, size slices for every thread and mark an in-place argument writable.

Each `floor` row gives dispatch count, repetition, CPU encoding time, GPU time and commit-to-wait time in microseconds. The 1, 16 and 64 dispatches operate on 8,192 BF16 words with dependencies between consecutive dispatches. Commit-to-wait includes GPU execution.

In the updated probe, `staged` gives the resident count, n-gram shard count, allocated resident bytes and elapsed seconds including sample verification. Each `sublayer` row gives the loaded flag, run, repetition, GPU time, commit-to-wait time, host encoding time and start time relative to the run, all times in microseconds. The probe buffers these rows until the loop ends. The order is unloaded, loaded, loaded, unloaded. All four runs use layer 0, fixed experts 0–7 and equal weights. The test requires identical outputs.

## Outside reference

The Mac ran offline with Python 3.15.2, torch 2.15.0, safetensors 0.8.0 and an existing unpacked copy of Transformers 5.27.1 on the process's `PYTHONPATH`. The default Transformers 5.23.0 lacked `qwen4_moe`. No packages were installed. Use an existing environment that provides the model. The runner uses eager PyTorch, memory-mapped safetensors and the same prompt encoder as `stbl/run.py`. Its only replacement module gathers n-gram rows by shard. It keeps Transformers' hash, routing, attention and recurrent arithmetic.

```sh
HF_HUB_OFFLINE=1 python3 tests/metal/decode/test_reference.py
for mode in batch serial boundary; do
  HF_HUB_OFFLINE=1 python3 ref/run_ref_qwen4_moe_cpu.py --ckpt "$CKPT" --mode "$mode" --out "$out/$mode.npz"
done
```

On Windows and the Mac, the two-layer synthetic test matched direct Transformers execution for eight greedy IDs, full logits, routes and four residual streams. On the Mac the real capture took 53.55 seconds with peak RSS of 27,569,782,784 bytes and zero swaps. PyTorch used its reference convolution and gated delta rule implementations.

The 43 prompt IDs re-encoded exactly. The eight greedy IDs were `[2, 561, 78812, 314, 7745, 8394, 271, 760]`. The smallest top-two margin was 0.0625 at prediction 5. The NPZ passed CRC, shape, dtype, finiteness and argmax checks. It holds 50 input positions (prompt plus seven generated IDs), `streams[50,40,4,2048]`, `routes[50,40,8]` and `logits[8,248320]`. The streams follow each layer's MoE write-back. All 2,000 route sets had eight distinct expert IDs in range. The NPZ stays in the Mac's build directory. The device archive records its hash and per-array hashes for later comparisons.

### Comparing a decode with Transformers

The original file covers only 50 input positions. Its prompt ran in a single forward pass, so the chunked delta rule can round differently from serial recurrence. The fourth and fifth greedy decisions had top-two margins of 0.125 and 0.0625. The first three predictions had wider margins, but none guarantees agreement across implementations.

The updated runner records pre-softmax `router_logits`, zero-based `positions`, `qsa_layers` and `selected_indices` alongside the original arrays. Use `serial` for a position-by-position comparison. Use `batch` to measure the effect of prompt processing. The `boundary` run repeats the encoded prompt to 2,052 tokens, warms the cache on the first 2,047 and records positions 2,047 through 2,051. The indexer can keep 512 complete groups of four plus an unfinished tail. The last position forces it to drop one complete group. Ignore padding indices of -1.

On the M5 Pro the new batch capture reproduced the five original arrays byte for byte. Batch and serial used identical prompt IDs and agreed on the first three predictions. At prediction 4, after 46 identical inputs, batch selected `314` with a margin of 0.125 and serial selected `579` with a margin of 1.0. The later free-running inputs differ. The first operation responsible for the divergence remains unknown. The host decode later changed the same prediction against the serial capture, and the [host reference report](phase4-host-reference.md#free-running) traced that change to layer 10 at position 12. The batch capture itself was not traced. Both captures passed the finite-value, argmax and router top-eight checks. Across all ten QSA layers the boundary capture retained 2,048, 2,049, 2,050, 2,051 and 2,048 unique causal indices at the five recorded positions.

Align identical input IDs and positions first. Report exact BF16 matches and maximum ULP distance by layer, ordered expert IDs, route membership, the eighth-to-ninth router margin and the two highest vocabulary logits. Stop free-running comparison at the first differing prediction. Replay the same IDs to investigate later positions. A small margin alone does not excuse a mismatch. Identify the first differing operation and show that measured score changes explain each changed decision. Keep the ordered host-to-Metal checks in the [numerical contract](numerical-contract.md) unchanged.

### CUDA capture recipe

On a CUDA host with the same checkpoint revision and the normal STBLarge dependencies, run the following from the repository root. Each run gets a fresh directory because the dump files open for writing.

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
out=$(mktemp -d ./phase4-cuda.XXXXXX)
git rev-parse HEAD > "$out/revision"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/device.csv"
make -C stbl
STBL_PREFILL_LAYERWISE=0 STBL_DSPARK=0 \
STBL_DUMP="$out/streams.bin" STBL_DUMP_MOE="$out/moe.bin" STBL_DUMP_ROUTES="$out/routes.bin" \
python3 stbl/run.py "$out/cuda.npz" --model "$CKPT" --tokens 256 \
  --prompt "Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
for file in cuda.npz streams.bin moe.bin routes.bin; do test -s "$out/$file"; done
(cd "$out" && sha256sum cuda.npz streams.bin moe.bin routes.bin > SHA256SUMS)
```

Retain the four files with the revision, device and checksums. Compare the prompt IDs before aligning positions. The MoE dump records layer, position count and first position as int32, then the ranked IDs and BF16 router inputs. Use those headers to account for grouped prompt forwards. Compare predictions only through the first differing token and record the preceding logit distances and top-two margins. No external capture request has been sent.
