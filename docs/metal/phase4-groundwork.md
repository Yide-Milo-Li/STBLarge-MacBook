# Phase 4.0 — Qwen4 single-token decode groundwork

**Device acceptance is pending.** The host checks below cover metadata, loader behavior and the CPU test harness. There is no M5 Pro timing, full-checkpoint reference output or CUDA capture for this step yet.

## Layer map

The source is the [pinned configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and the [shard index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json). HTTP range reads of all 33 headers matched the index's 1,466 entries. The C++ inventory matched the names, dtypes and dimensions of all 1,102 main text tensors including the head. This check read no weight payloads.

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

Use a separate Python 3.12 environment for the CPU reference because the repository's CUDA development extra pins Transformers below 5. The runner uses eager PyTorch, memory-mapped safetensors and the same prompt encoder as `stbl/run.py`. Its only replacement module gathers n-gram rows by shard. It keeps Transformers' hash, routing, attention and recurrent arithmetic.

```sh
python3 -m venv stbl/build/metal/decode/ref-env
. stbl/build/metal/decode/ref-env/bin/activate
python -m pip install torch==2.16.0 transformers==5.27.1 safetensors==0.8.0 'numpy>=2.5.3' 'sympy>=1.14'
python tests/metal/decode/test_reference.py
python ref/run_ref_qwen4_moe_cpu.py --ckpt "$CKPT" --out "$out/cpu.npz"
```

On Windows, the two-layer synthetic test matched direct Transformers execution for eight greedy IDs, full logits, routes and four residual streams. A separate shape-only load matched the official 40-layer module against all 1,102 header entries. Neither run used the released weight values. The pinned tokenizer gave 43 prompt IDs. For eight predictions, the archive should contain 50 input positions (prompt plus seven generated IDs), `streams[50,40,4,2048]`, `routes[50,40,8]` and `logits[8,248320]`. The streams follow each layer's MoE write-back.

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
