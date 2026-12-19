# Phase 4.0 — Qwen4 single-token decode groundwork

**Phase 4.0 passed on Apple M5 Pro.** The real checkpoint loaded, GD remained selected with an auxiliary library, and the mixed batch and all four sublayer outputs passed their checks. The CPU reference captured eight greedy predictions. Metal token decoding and the CUDA comparison remain open.

The [device archive](phase4-m5pro-groundwork.json) contains the measurements, CPU reference checksums and source identities. Both candidates used base `6a628d4`. The pilot ran on Git tree `81f08f0`. Only the test harness changed for the warmed run on tree `987bb0e`, preserved in commit `c4b9d7a`. The archive also lists the SHA-256 of each changed source file with LF endings.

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

The pilot used five warm-up submissions per sublayer run. Some GPU times continued falling for dozens of submissions. The rerun used 512 warm-ups per sublayer and 128 per probe size. The archive keeps both sessions separate. All values below are medians in microseconds from the rerun.

| Dependent dispatches per batch | CPU encoding | GPU | Commit to wait |
|---:|---:|---:|---:|
| 1 | 3.980 | 1.792 | 118.125 |
| 16 | 10.500 | 19.000 | 133.333 |
| 64 | 29.979 | 71.333 | 170.459 |

Each row covers 20 batches. Between the 16- and 64-dispatch batches, each additional dependent dispatch cost about 1.09 µs on the GPU. This estimate includes the probe's memory traffic and barriers. Commit-to-wait time includes GPU execution.

| Run | Auxiliary library | Sublayer GPU median (µs) | Maximum (µs) |
|---:|---|---:|---:|
| 0 | Unloaded | 201.792 | 3,003.50 |
| 1 | Loaded | 196.104 | 2,035.37 |
| 2 | Loaded | 200.875 | 2,034.75 |
| 3 | Unloaded | 198.604 | 2,981.67 |

The mean of the two run medians was 200.198 µs unloaded and 198.490 µs loaded. The 0.85% difference was smaller than the variation between repeats of either mode. The direction reversed between the two adjacent loaded/unloaded pairs. No consistent slowdown was detected. The archive retains all 800 observations, including 50 above twice their respective run median. These measurements cover one sublayer with fixed routes.

## Reproduce the checks

Run at the repository root. The host test writes the tensor inventory to `stbl/build/metal/decode/inventory.txt`.

```sh
make -C stbl/metal/engine test-host test-sanitize
make -C stbl/metal/compute test-host test-selection-host test-sanitize
make -C stbl/metal/weights test
```

The decode host and sanitizer tests passed under WSL with GCC 13. The compute tests used the local integer-type compatibility header. The WSL store suite used `ldd` for the macOS `otool -L` linkage check. The small store, recovery and 39 corruption cases passed. With the local `.local/metal-host-harness` and NumPy available, `make -C stbl/metal/engine test-mock` runs the probe through the MSL shim and tests staging against converted fixtures. This mock is local to the development checkout.

On the M5 Pro, use AC power and an idle machine. Record the revision, OS, power and thermal state alongside the raw output. The converted stores must be beside the checkpoint with suffixes `.f11` and `.f11res`.

```sh
set -eu
CKPT="$HOME/models/Qwen4-35B-A3B"
make -C stbl/metal/compute test-selection-host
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

Each `floor` row gives dispatch count, repetition, CPU encoding time, GPU time and commit-to-wait time in microseconds. The 1, 16 and 64 dispatches operate on 8,192 BF16 words with dependencies between consecutive dispatches. Each `sublayer` row gives the loaded flag, run, repetition and GPU microseconds. The order is unloaded, loaded, loaded, unloaded. All four runs use layer 0, fixed experts 0–7 and equal weights. Compare the run medians and their spread. The test enforces identical output and reports timings without declaring a speed threshold.

## Outside reference

The Mac ran offline with Python 3.15.2, torch 2.15.0, safetensors 0.8.0 and an existing unpacked copy of Transformers 5.27.1 on the process's `PYTHONPATH`. The default Transformers 5.23.0 lacked `qwen4_moe`. No packages were installed. Use an existing environment that provides the model. The runner uses eager PyTorch, memory-mapped safetensors and the same prompt encoder as `stbl/run.py`. Its only replacement module gathers n-gram rows by shard. It keeps Transformers' hash, routing, attention and recurrent arithmetic.

```sh
HF_HUB_OFFLINE=1 python3 tests/metal/decode/test_reference.py
HF_HUB_OFFLINE=1 python3 ref/run_ref_qwen4_moe_cpu.py --ckpt "$CKPT" --out "$out/cpu.npz"
```

On Windows and the Mac, the two-layer synthetic test matched direct Transformers execution for eight greedy IDs, full logits, routes and four residual streams. On the Mac the real capture took 53.55 seconds with peak RSS of 27,569,782,784 bytes and zero swaps. PyTorch used its reference convolution and gated delta rule implementations.

The 43 prompt IDs re-encoded exactly. The eight greedy IDs were `[2, 561, 78812, 314, 7745, 8394, 271, 760]`. The smallest top-two margin was 0.0625 at prediction 5. The NPZ passed CRC, shape, dtype, finiteness and argmax checks. It holds 50 input positions (prompt plus seven generated IDs), `streams[50,40,4,2048]`, `routes[50,40,8]` and `logits[8,248320]`. The streams follow each layer's MoE write-back. All 2,000 route sets had eight distinct expert IDs in range. The NPZ stays in the Mac's build directory. The device archive records its hash and per-array hashes for later comparisons.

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
