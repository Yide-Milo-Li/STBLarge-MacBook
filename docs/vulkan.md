# Linux Vulkan Backend (`stbl/vk/`)

C++17 / Vulkan 1.3 compute / GLSL / `io_uring` `O_DIRECT` backend for running official `DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) safetensors checkpoints on Linux GPUs without CUDA.

Tested on Apple M4 Max (`125 GiB` unified RAM, 40-core AGX GPU) running Arch Linux ARM (`7.3.0-1-57-ARCH aarch64`, page size `16384`) with Mesa `26.3.0-devel` (`git-ed8956b9e0`, Borealis Vulkan `1.4.363`, derived from Honeykrisp).

## What runs

- **Shared library integration (`stbl/libstbl-vulkan.so`)**: exports the `stbl/stbl.h` C API (`stbl_open`, `stbl_step`, `stbl_step_n`, `stbl_prefill`, `stbl_rollback`, `stbl_rollback_path`, `stbl_reset`, `stbl_close`, `stbl_draft`, `stbl_draft_lazy`, `stbl_draft_auto`, `stbl_draft_alt`, `stbl_draft_stats`, `stbl_state_size` / `stbl_state_save` / `stbl_state_load`, `stbl_cache_keys` / `stbl_cache_warm` / `stbl_cache_free_slots`) and registers as the `"vulkan"` row in `stbl/backends.py` (`stblarge run`, `stblarge serve`, `stblarge doctor`, `stblarge list`, `stbl/run.py`, and `scripts/bench_suite.py` via `--backend vulkan` or `STBL_BACKEND=vulkan`, or automatic selection when `stbl/libstbl-vulkan.so` is built for a `deepseek_v41` checkpoint).
- **CWD-independent runtime lookup**: `libstbl-vulkan.so` locates its compiled SPIR-V shaders (`stbl/vk/build/shaders/*.spv`) and Engram metadata (`stbl/meta/*.engram`) relative to its own library path via `dladdr` + `realpath`.
- **Full 40-layer `DeepSeek-V4.1-Flash-1214` text inference**: `510.31 GB` official safetensors checkpoint, exact published weight bits, no conversion or quantization.
- **26 GLSL Vulkan 1.3 compute shaders**: mHC Sinkhorn / apply, RMSNorm, FP8 E4M3/E8M0 blockwise GEMV, MXFP4 split-layout indexed GEMV (specialized `NCOL` variants), BF16 GEMV, `VK_KHR_cooperative_matrix` BF16 8x8x8 GEMM (`vk_kernel_test` only), plain + YaRN RoPE, DSA ratio=2 compression + indexer + sparse attention with sinks, Engram SSD `pread` + gating, fused clamped SwiGLU + FP8 activation quantization, and `sqrt(softplus)` top-6 routing.
- **Sharded `< 4 GiB` Vulkan expert cache (`VkExpertPool`)**: respects `maxStorageBufferRange`, sized dynamically from live `VK_EXT_memory_budget` headroom (`STBL_CACHE_HEADROOM_GIB`, `STBL_CACHE_RESERVE_GIB`, `STBL_CACHE_MAX_GIB`) after resident non-expert weights and KV cache are allocated, with `VK_EXT_external_memory_host` support when available and `ev_freq` LRU-tail eviction.
- **Persistent priority `io_uring` `O_DIRECT` expert loader (`VkIoCoord`)**: `QD64`, 2 MiB pieces, 96-slot bounce pool, 4 parallel copy threads, demand preemption over lookahead prefetch, and async GPU hit-before-wait overlap.
- **Official 3-block DSpark dynamic speculative decoding**: enabled via `STBL_DSPARK=1` (or `--spec` / `--spec-fixed N` in `stbl/vk/ds_cli`) with exact KV/compressor/Engram rollback on partial accept or EOS boundary, plus `STBLSES2` v3 session state save/load and non-evicting expert cache warm.

## What is not supported

- Models other than `deepseek_v41` (`stbl/backends.py` restricts the `"vulkan"` row to `("deepseek_v41",)`, and `stbl_open` rejects other `model_type` values before allocating GPU memory).
- Vision/image inputs (`stbl_dsv_has_vision` returns `0`; `stbl_dsv_encode` and `stbl_dsv_prefill` with `n_img > 0` return `-1`).
- Head screening (`stbl_head_screen_mode` returns `0`), GPU-side candidate sampling (`stbl_sample_gpu` is omitted so `serve.py` samples from full fp32 logits on the host), runner-up draft leaves (`stbl_draft_leaf` returns `0`), `--parallel` multi-sequence concurrency (`stbl_conc_*`), and cluster mode (`stbl_cluster_*`).
- Non-Linux hosts and Vulkan drivers without Vulkan 1.3 compute, `VK_KHR_shader_float16_int8` / `VK_KHR_8bit_storage` / `VK_KHR_16bit_storage`, or `liburing`.

## Prerequisites

- Linux with `io_uring` support and `liburing` development headers (`-luring`).
- C++17 compiler (`g++`, tested with GCC `16.1.1`).
- Vulkan 1.3 loader/headers (`-lvulkan`), `vulkaninfo` (`vulkan-tools`, recommended for `stblarge doctor` and backend probing), and `glslangValidator` (tested with `11:16.6.0`). Optional `VK_KHR_shader_bfloat16` / `VK_KHR_cooperative_matrix` support in `vk_runtime.cpp` is guarded at compile time (`make -C stbl/vk lib` builds with Vulkan 1.3 headers; `vk_kernel_test` Check 15 uses `GL_EXT_bfloat16` when built with newer `glslangValidator` / Vulkan 1.4 headers).
- Python 3.12+ with STBLarge's dependencies (`requirements.txt`).

## Build

Run from the repository root to build `stbl/libstbl-vulkan.so` and its SPIR-V shaders without touching `stbl/libstbl.so` (CUDA):

```bash
make -C stbl/vk lib
```

To also build the standalone verification binaries (`stbl/vk/build/vk_kernel_test` and `stbl/vk/build/ds_cli`):

```bash
make -C stbl/vk
```

All intermediate object files and SPIR-V shaders are kept under `stbl/vk/build/`, so CUDA (`make -C stbl`) and Vulkan (`make -C stbl/vk lib`) coexist in the same checkout.

## Running through `stblarge`

Check the host and Vulkan backend status:

```bash
stblarge doctor /path/to/DeepSeek-V4.1-Flash-1214
```

Run a prompt or start the HTTP server (`--backend vulkan` or `STBL_BACKEND=vulkan`, or automatic when only `stbl/libstbl-vulkan.so` is built):

```bash
stblarge run /path/to/DeepSeek-V4.1-Flash-1214 --backend vulkan -p "Write a hash table in C."
stblarge serve /path/to/DeepSeek-V4.1-Flash-1214 --backend vulkan
```

Direct standalone runner (`stbl/vk/run_ds.py` + `stbl/vk/build/ds_cli`) is also available for single-turn and multi-turn testing:

```bash
python3 stbl/vk/run_ds.py \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --spec --no-lookahead \
  --max-tokens 256 \
  --prompt "Write a hash table in C."
```

## Verification tests

Kernel, `io_uring` `O_DIRECT`, sharded expert pool, and 2-layer + MTP synthetic GPU-vs-CPU parity gate (no model weights required):

```bash
./stbl/vk/build/vk_kernel_test --spv-dir stbl/vk/build/shaders
```

Synthetic multi-shard end-to-end engine and C API test (verifies bit-identical tokens across 1-token baseline, batched prefill + lookahead, fixed-4 DSpark spec, and dynamic DSpark spec + rollback; the same tokens from sampling with the same seed; 2-turn interactive continuation, including mid-spec EOS rollback, against a fresh replay; and the `stbl/libstbl-vulkan.so` C API, including `dladdr` shader lookup from `/tmp`, non-`deepseek_v41` rejection, cache warm, and `STBLSES2` session save/load round-trip; no model weights required):

```bash
python3 stbl/vk/test_ds_engine_synth.py
```

Real-weight 3-layer NumPy reference parity check against official `DeepSeek-V4.1-Flash-1214` shards (`embed.weight` + `layers.0..2`, including ratio=2 DSA `kv_source`/`index_source`):

```bash
python3 stbl/vk/test_real_layer_parity.py --model /path/to/DeepSeek-V4.1-Flash-1214 --layers 3
```

## Measured results

Measured by hci-kitten on Apple M4 Max (`125 GiB` unified RAM, Arch Linux ARM `7.3.0-1-57-ARCH aarch64`, page size `16384`, Mesa `26.3.0-devel git-ed8956b9e0` Borealis Vulkan `1.4.363`, derived from Honeykrisp) with the official `DeepSeek-V4.1-Flash-1214` checkpoint (`510.31 GB`):

- `vk_kernel_test`: 21/21 checks pass (441.4 GiB/s measured GPU streaming bandwidth on 1 GiB buffer).
- `test_ds_engine_synth.py`: all 6 CLI modes + mid-spec EOS rollback pass: the 4 greedy modes write bit-identical tokens, turn 2 of the 2-turn session matches a fresh replay, and sampling repeats its tokens with the same seed (with DSpark, only the token count is checked). It also exercises the `stbl/libstbl-vulkan.so` C API, `dladdr` shader lookup, cache warm, and `STBLSES2` session save/load round-trip.
- `test_real_layer_parity.py --layers 3`: `maxAbs=0.000e+00` between batch-1 and batch-4 prefill, `h_cos=0.99983–0.99999` against independent float64 NumPy reference across 3 real layers.
- Check 1 greedy comparison against official `model.py` + `ref/kernel.py` (`STBL_BACKEND=vulkan`, `STBL_DSPARK=0`, `32` tokens, exact `prompt_ids`):
  - `bfcl-parallel_0` (`357` prompt tokens): `32/32` tokens match (`worst max|dlogit| 6.8394`, `worst KL 1.01e-03`).
  - `bfcl-simple_python_0` (`365` prompt tokens): `32/32` tokens match (`worst max|dlogit| 4.9471`, `worst KL 1.34e-03`).
- Check 2 `scripts/bench_suite.py run` (`STBL_BACKEND=vulkan`, `STBL_DSPARK=1`, `--tokens 512`, `--ctx 768`, greedy, cold expert cache per run, lookahead prefetch off, 2 runs each):
  - **`c-hashtable`** (`37` prompt tokens, `512` generated tokens): decode **`6.856`** / **`6.842 tok/s`** (`74.5 s` / `74.7 s`, `4.867` / `4.913 tok/pass`, `33.29` / `33.27 misses/tok`), prefill `3.89` / `4.04 tok/s` (`9.5 s` / `9.1 s`).
  - **`en-story`** (`29` prompt tokens, `512` generated tokens): decode **`4.836`** / **`4.924 tok/s`** (`105.7 s` / `103.8 s`, `1.787` / `1.793 tok/pass`, `34.49` / `34.45 misses/tok`), prefill `3.51` / `3.69 tok/s` (`8.3 s` / `7.9 s`).
  - **Determinism:** `c-hashtable.ids.json` and `en-story.ids.json` are bit-for-bit identical across both runs.
- Check 3 `scripts/bench_suite.py run` (`STBL_BACKEND=vulkan`, `STBL_DSPARK=1`, all 13 samples at full length, 1 run each): mean decode **`4.94 tok/s`**, one vote each, from `3.81` (`lbv2-66fcf2f2`) to `6.48 tok/s` (`c-hashtable`).
- `stblarge run` and `stblarge serve` (`--backend vulkan`, `--ctx 768`, `64` generated tokens, greedy, fresh cold cache): verified end-to-end on real weights (`3.61 tok/s` via `stblarge run`, `3.54 tok/s` via `stblarge serve` `/v1/chat/completions`, identical 64-token output).
