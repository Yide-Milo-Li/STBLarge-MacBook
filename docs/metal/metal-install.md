# Qwen4-35B-A3B on Apple Silicon

## Install or upgrade

Use native arm64 Python 3.12 or later, the Xcode command line tools and a Mac
with Metal Shading Language 3.2. Follow the [Python setup](../../README.md#use-it)
through the editable install. For the build step, run this from the repository root.

```sh
make -C stbl/metal/engine install
stblarge doctor
stblarge list
```

The build installs `stbl/libstbl-metal.dylib` and puts the host converters and
verifier in `stbl/build/metal/weights`. Run the same command after updating the
checkout. It replaces the old `libstbl-metal.dylib` symlink and leaves
`stbl/libstbl.so` untouched. On macOS, an older `libstbl.so` can still be
selected when the new name is absent and `otool -L` identifies a Metal dependency.

## First run

Give `stblarge run` or `stblarge serve` the repo ID `Qwen/Qwen4-35B-A3B` to
download the [pinned revision](../../stbl/models/qwen4_moe/model.json), or
set `CKPT` to the local checkpoint directory and choose one command below.
Set `HF_HUB_OFFLINE=1` to prevent downloads.

```sh
stblarge run "$CKPT" --backend metal -p hi -n 1 --ctx 64
STBL_BACKEND=metal stblarge serve "$CKPT" --ctx 64 --no-warm
```

The short context and single output token are for a load check. For regular
use, omit those limits. On macOS the CLI selects Metal automatically.
It accepts the registered Qwen4 model and checks
local copies before fetching missing files. The Metal loader takes the pinned
revision only, so a local copy known to hold another one is passed over, and
`--revision` naming another one stops before the download.

The loader confirms the revision by the name and links of a Hugging Face cache
snapshot, or by the notes `hf download --local-dir` leaves for each shard. The
converter and the loader refuse a directory cloned or copied without the notes,
or with a shard newer than its note. `stblarge list` and `stblarge doctor` say
so and print the `hf download` command that compares its weights with the
pinned revision and writes the notes. Nothing is downloaded until you run it.

Both commands make the expert store `$CKPT.f11` and the resident matrices
`$CKPT.f11res` beside the checkpoint. The first conversion builds any missing
host tools. The [recipe](../../stbl/models/qwen4_moe/model.json) estimates
46.8 GB and 2.7 GB for the stores. The converters keep another 100 GB free.
The server answers HTTP 503 during preparation. Later starts reuse both stores.

If the library is an older build that lacks entry points `run` and `serve` need,
both stop before downloading or converting anything and name them. Install it
again as above.

## Memory limits

On the 48 GiB M5 Pro, the [expert cache](phase5-capacity.md#verify-the-m5-pro-scan-offline) defaults to
4,608 slots through 16,384 positions and 3,840 above that. Both use serial CRC.
Other devices default to 5,120 slots. The 65,536-position server context remains unqualified.
The cache holds at most the number of enabled experts. Its size does not
depend on free memory, so `run` and `serve` stop on `--reserve`, `--mode agent`,
`--headroom`, `--cache-max-gib`, `STBL_CACHE_HEADROOM_GIB`,
`STBL_CACHE_RESERVE_GIB` and `STBL_CACHE_MAX_GIB`. `--reserve 0`,
`--mode turbo` and a maximum of 0 ask for no limit and are accepted.
`stbl/run.py` refuses the same limits and takes `--experts N`, the number of
experts the cache holds.

## If preparation stops

Repeat the command after the other writer exits or after freeing space.
Ctrl+C, SIGTERM and closing the terminal of `run` or `convert` stop the converter
with the command. If the terminal of `serve` closes, or stblarge is killed with
SIGKILL, the converter goes on without it and keeps the checkpoint locked while
it runs.

Conversion resumes at a completed expert layer, under the tag it was started
with, and restarts an unfinished resident file. An interrupted verification
leaves `.stbl_run_meta.json` in the store. The next attempt checks the saved
inputs and verifies the output before loading. Keep the marker in place.

Metal requires both stores. Leave `STBL_F11` and `STBL_F11_RES` unset or set
them to `1`. If a store belongs to another checkpoint or fails verification,
move the affected directory aside and retry. Keep the original weights.
Finished stores are compared with `config.json` and the shard headers at each
start, so even an edit to the whitespace of `config.json` stops the load.
Putting the original file back makes the stores fit again.
`stblarge doctor "$CKPT"` checks the local files without starting a conversion.

## Shader location and host checks

The library looks beside its own file for the shader trees in `metal/compute`
and `models/qwen4_moe/metal`. When relocating it, preserve the relative paths
of every `.metal` file in both trees, or set `STBL_METAL_ROOT` to the absolute
path of the matching `stbl` directory. The installation records the file list
in `stbl/build/metal/decode/shaders.list`. With `--lib` naming the library of
another checkout, that checkout's list is the one checked.

The offline host check uses synthetic checkpoints, real converters and
stand-ins for the Apple build and GPU. It covers fresh installs, old links,
both CLI entry points, reloads and interrupted conversions. It does not
measure Metal performance or validate a device run.

```sh
make -C stbl/metal/engine CXX=g++ test-metal-install
```
