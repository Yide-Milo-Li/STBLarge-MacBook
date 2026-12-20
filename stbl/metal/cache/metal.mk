# The Metal side of the expert cache (Apple silicon): the device test of streamed slots and the
# streaming MoE replay. `make -C stbl/metal/cache test-metal CKPT=...` and `... replay CKPT=...
# TRACE=...` forward here.

STBL_DIR := ../..
BUILD_DIR := ../../build/metal/cache
COMPUTE_DIR := ../compute
WEIGHTS_DIR := ../weights
QWEN4_METAL_DIR := ../../models/qwen4_moe/metal
TEST_COMPUTE_DIR := ../../../tests/metal/compute
TEST_CACHE_DIR := ../../../tests/metal/cache

CXX ?= clang++
ARCH_CRC := $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc)

# The flags of the compute tests: the reference and the planners are built without contraction.
BASE_CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra $(ARCH_CRC) -ffp-contract=off \
	-I$(STBL_DIR) -I$(TEST_COMPUTE_DIR)
OBJCXX_FLAGS := $(BASE_CXXFLAGS) -fobjc-arc

REPO_REV := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)$(if $(shell git --no-optional-locks status --porcelain --untracked-files=no 2>/dev/null | head -n 1),-dirty)
quote = '$(subst ','"'"',$(1))'
CKPT_CLEAN = $(shell printf '%s' $(call quote,$(CKPT)) | sed 's:/*$$::')
F11_DIR ?= $(CKPT_CLEAN).f11
F11RES_DIR ?= $(CKPT_CLEAN).f11res
KERNELS ?= $(COMPUTE_DIR)/kernels.metal
SPEC ?= production
SEED ?= 1
# selected: this device's qualified pair (the run fails if the policy falls back); scalar: the
# rollback pair; gd: the qualified kernels by name, for a device the policy does not qualify.
PAIRS ?= selected,scalar
CHECKS ?= records,full_scan
REPORT ?= $(BUILD_DIR)/phase3-stream.json

STREAM_SRCS := expert_cache.cpp slot_table.cpp eviction.cpp posix_files.cpp fault_source.cpp \
	$(QWEN4_METAL_DIR)/expert_stream.cpp \
	$(QWEN4_METAL_DIR)/routed_plan.cpp \
	$(QWEN4_METAL_DIR)/routed_experts.cpp \
	$(COMPUTE_DIR)/validate.cpp \
	$(COMPUTE_DIR)/reference.cpp \
	$(WEIGHTS_DIR)/store.cpp \
	$(WEIGHTS_DIR)/catalog.cpp \
	$(STBL_DIR)/safetensors.cpp
# Every header a source here may include, so an edit to one rebuilds the test.
STREAM_HDRS := $(wildcard *.h $(COMPUTE_DIR)/*.h $(WEIGHTS_DIR)/*.h $(QWEN4_METAL_DIR)/*.h \
	$(STBL_DIR)/core/*.h $(STBL_DIR)/*.h $(TEST_COMPUTE_DIR)/report.h)

# The replay (docs/metal/moe-replay.md). TRACE is a route trace file; `synth-trace` writes one of
# the store's shape to SYNTH_TRACE. MODE is correct or time; RUN labels a timing run and its report.
# CAPACITY, TOKENS, WARMUP and CHECK_EVERY left empty take the replay's defaults.
MODE ?= correct
PAIR ?= selected
PREFETCH ?= none
READERS ?= 8
BLOCK_CHECK ?= records
CAPACITY ?=
TOKENS ?=
WARMUP ?=
CHECK_EVERY ?=
RUN ?=
REPLAY_ARGS ?=
REPLAY_REPORT ?= $(BUILD_DIR)/phase3-replay-$(MODE)$(if $(RUN),-run$(RUN)).json
SYNTH_TRACE ?= $(BUILD_DIR)/synthetic.rtrc
SYNTH_SHAPE ?= 40,256,8
SYNTH_TOKENS ?= 600
SYNTH_ZIPF ?= 1.0
SYNTH_REUSE ?= 0.5
# Above 0: L + 1 look-ahead scores that rank about this share of the next route on top, for
# PREFETCH=lookahead:N.
SYNTH_LOOKAHEAD ?=

REPLAY_SRCS := $(STREAM_SRCS) cache_sim.cpp route_trace.cpp \
	$(QWEN4_METAL_DIR)/moe_replay.cpp \
	$(QWEN4_METAL_DIR)/moe_sublayer.cpp \
	$(QWEN4_METAL_DIR)/moe_sublayer_plan.cpp \
	$(QWEN4_METAL_DIR)/resident_stage.cpp \
	$(QWEN4_METAL_DIR)/route_select.cpp
REPLAY_HDRS := $(STREAM_HDRS) $(TEST_COMPUTE_DIR)/host_env.h

# The fault suite and the pressure run (docs/metal/moe-replay.md). The read faults act in
# FAULT_LAYER (empty: the middle layer) with caches of FAULT_CAPACITY slots, small so that every
# token reads; the suite writes its own traces of SYNTH_SHAPE. FAULT_CASES runs only the named
# cases. The pressure run replays TRACE with and without PRESSURE_GIB GiB held by another process.
FAULT_LAYER ?=
FAULT_CAPACITY ?= 64
FAULT_CASES ?=
PRESSURE_GIB ?= 8
# The archive (docs/metal/phase3-m5pro.md): correctness runs, two timing runs in opposite orders and
# the fault suite in one session, written under the build directory. ARCHIVE_INSTALL=<dir> copies
# the six archive files there once they have passed check_phase3.py; ARCHIVE_ARGS adds options.
ARCHIVE_INSTALL ?=
ARCHIVE_ARGS ?=
STORE_ARGS = --ckpt $(call quote,$(CKPT_CLEAN)) --f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
	--spec $(call quote,$(SPEC))

.PHONY: all build test-metal check replay check-replay synth-trace test-faults test-pressure archive clean

all: build

$(BUILD_DIR):
	@mkdir -p "$@"

$(BUILD_DIR)/stream_dispatcher.o: $(COMPUTE_DIR)/dispatcher.mm $(STREAM_HDRS) metal.mk | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c "$(COMPUTE_DIR)/dispatcher.mm" -o "$@"

$(BUILD_DIR)/test_stream: $(TEST_CACHE_DIR)/test_stream.cpp $(STREAM_SRCS) $(STREAM_HDRS) $(BUILD_DIR)/stream_dispatcher.o metal.mk | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_CACHE_DIR)/test_stream.cpp" "$(BUILD_DIR)/stream_dispatcher.o" $(STREAM_SRCS) \
		-framework Foundation -framework Metal -o "$@"

$(BUILD_DIR)/replay_host_env.o: $(TEST_COMPUTE_DIR)/host_env.mm $(TEST_COMPUTE_DIR)/host_env.h $(TEST_COMPUTE_DIR)/report.h metal.mk | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c "$(TEST_COMPUTE_DIR)/host_env.mm" -o "$@"

$(BUILD_DIR)/replay: $(TEST_CACHE_DIR)/replay.cpp $(REPLAY_SRCS) $(REPLAY_HDRS) $(BUILD_DIR)/stream_dispatcher.o $(BUILD_DIR)/replay_host_env.o metal.mk | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_CACHE_DIR)/replay.cpp" "$(BUILD_DIR)/stream_dispatcher.o" "$(BUILD_DIR)/replay_host_env.o" $(REPLAY_SRCS) \
		-framework Foundation -framework Metal -o "$@"

GROUPED_SRCS := $(REPLAY_SRCS) $(QWEN4_METAL_DIR)/moe_batch.cpp
$(BUILD_DIR)/bench_grouped: $(TEST_CACHE_DIR)/bench_grouped.cpp $(GROUPED_SRCS) $(REPLAY_HDRS) $(BUILD_DIR)/stream_dispatcher.o $(BUILD_DIR)/replay_host_env.o metal.mk | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_CACHE_DIR)/bench_grouped.cpp" "$(BUILD_DIR)/stream_dispatcher.o" "$(BUILD_DIR)/replay_host_env.o" $(GROUPED_SRCS) \
		-framework Foundation -framework Metal -o "$@"

GROUPED_REPORT ?= $(BUILD_DIR)/phase3-grouped.json
GROUPED_WIDTHS ?= 32 128
GROUPED_LAYERS ?= 40
GROUPED_PASSES ?= 2
GROUPED_KERNELS ?= $(COMPUTE_DIR)/throughput.metal
.PHONY: bench-grouped
bench-grouped: $(BUILD_DIR)/bench_grouped $(GROUPED_KERNELS)
	@test -n $(call quote,$(CKPT)) && test -n $(call quote,$(TRACE)) || { echo "CKPT and TRACE are required" >&2; exit 2; }
	@set -e; tmp=$$(mktemp $(call quote,$(GROUPED_REPORT).XXXXXXXX)); \
	trap 'rm -f "$$tmp"' EXIT; \
	"$(BUILD_DIR)/bench_grouped" $(call quote,$(CKPT_CLEAN)) $(call quote,$(F11_DIR)) $(call quote,$(F11RES_DIR)) \
		$(call quote,$(GROUPED_KERNELS)) $(call quote,$(TRACE)) $(call quote,$(if $(WARMUP),$(WARMUP),0)) \
		$(call quote,$(GROUPED_LAYERS)) $(call quote,$(GROUPED_PASSES)) \
		$(foreach w,$(GROUPED_WIDTHS),$(call quote,$(w))) > "$$tmp"; \
	mv -f "$$tmp" $(call quote,$(GROUPED_REPORT))
	python3 -B "$(TEST_CACHE_DIR)/check_grouped.py" $(call quote,$(GROUPED_REPORT)) $(call quote,$(TRACE)) \
		--kernels $(call quote,$(GROUPED_KERNELS))

$(BUILD_DIR)/mem_hog: $(TEST_CACHE_DIR)/mem_hog.cpp metal.mk | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra "$(TEST_CACHE_DIR)/mem_hog.cpp" -o "$@"

build: $(BUILD_DIR)/test_stream $(BUILD_DIR)/replay $(BUILD_DIR)/mem_hog

# Streams real expert slots through a cache of two route sets and compares every routed result
# with directly loaded slots; then checks the report on its own.
test-metal: $(BUILD_DIR)/test_stream $(KERNELS)
	@test -n $(call quote,$(CKPT)) || { echo "CKPT is required" >&2; exit 2; }
	"$(BUILD_DIR)/test_stream" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --spec $(call quote,$(SPEC)) --seed $(call quote,$(SEED)) \
		--pairs $(call quote,$(PAIRS)) --checks $(call quote,$(CHECKS)) \
		--json $(call quote,$(REPORT))
	python3 -B "$(TEST_CACHE_DIR)/check_stream_report.py" $(call quote,$(REPORT)) \
		--pairs $(call quote,$(PAIRS)) --checks $(call quote,$(CHECKS))

check:
	python3 -B "$(TEST_CACHE_DIR)/check_stream_report.py" $(call quote,$(REPORT)) \
		--pairs $(call quote,$(PAIRS)) --checks $(call quote,$(CHECKS))

# A synthetic trace for the mechanics of the replay. It says nothing about real routes: no hit
# rate and no token time measured on it describes the model.
synth-trace: | $(BUILD_DIR)
	$(MAKE) --no-print-directory "$(BUILD_DIR)/trace_tool"
	"$(BUILD_DIR)/trace_tool" synth --out $(call quote,$(SYNTH_TRACE)) --shape $(call quote,$(SYNTH_SHAPE)) \
		--decode $(call quote,$(SYNTH_TOKENS)) --zipf $(call quote,$(SYNTH_ZIPF)) --reuse $(call quote,$(SYNTH_REUSE)) \
		--seed $(call quote,$(SEED)) $(if $(SYNTH_LOOKAHEAD),--lookahead $(call quote,$(SYNTH_LOOKAHEAD)))

# Replays TRACE through the expert cache; then checks the report on its own.
replay: $(BUILD_DIR)/replay $(KERNELS)
	@test -n $(call quote,$(CKPT)) || { echo "CKPT is required" >&2; exit 2; }
	@test -n $(call quote,$(TRACE)) || { echo "TRACE is required: a route trace file (make synth-trace writes a synthetic one)" >&2; exit 2; }
	"$(BUILD_DIR)/replay" --mode $(call quote,$(MODE)) --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --spec $(call quote,$(SPEC)) --seed $(call quote,$(SEED)) \
		--trace $(call quote,$(TRACE)) --pair $(call quote,$(PAIR)) --prefetch $(call quote,$(PREFETCH)) \
		--readers $(call quote,$(READERS)) --block-check $(call quote,$(BLOCK_CHECK)) \
		$(if $(CAPACITY),--capacity $(call quote,$(CAPACITY))) $(if $(TOKENS),--tokens $(call quote,$(TOKENS))) \
		$(if $(WARMUP),--warmup $(call quote,$(WARMUP))) $(if $(CHECK_EVERY),--check-every $(call quote,$(CHECK_EVERY))) \
		$(if $(RUN),--run-label $(call quote,run$(RUN))) $(REPLAY_ARGS) \
		--json $(call quote,$(REPLAY_REPORT))
	python3 -B "$(TEST_CACHE_DIR)/check_replay_report.py" $(call quote,$(REPLAY_REPORT)) \
		--mode $(call quote,$(MODE)) --pair $(call quote,$(PAIR))

check-replay:
	python3 -B "$(TEST_CACHE_DIR)/check_replay_report.py" $(call quote,$(REPLAY_REPORT)) \
		--mode $(call quote,$(MODE)) --pair $(call quote,$(PAIR))

# One fault per run: a failed, short, damaged or stalled read, a cache with every slot pinned, a
# cancelled prefetch asked for again, and a kernel file that is not the pinned one. Every report is
# checked, and the reports already in the build directory and in docs/metal must not change.
test-faults: $(BUILD_DIR)/replay $(KERNELS)
	@test -n $(call quote,$(CKPT)) || { echo "CKPT is required" >&2; exit 2; }
	$(MAKE) --no-print-directory "$(BUILD_DIR)/trace_tool"
	python3 -B "$(TEST_CACHE_DIR)/run_replay_faults.py" --replay "$(BUILD_DIR)/replay" \
		--trace-tool "$(BUILD_DIR)/trace_tool" --build "$(BUILD_DIR)" --protect ../../../docs/metal \
		--kernels $(call quote,$(KERNELS)) --shape $(call quote,$(SYNTH_SHAPE)) --seed $(call quote,$(SEED)) \
		--pair $(call quote,$(PAIR)) --capacity $(call quote,$(FAULT_CAPACITY)) \
		$(if $(FAULT_LAYER),--layer $(call quote,$(FAULT_LAYER))) \
		$(if $(FAULT_CASES),--cases $(call quote,$(FAULT_CASES))) $(STORE_ARGS)

# The replay of TRACE alone, with PRESSURE_GIB GiB held by mem_hog, and after: the outputs must not
# change, and the token times are recorded. It needs the machine to itself.
test-pressure: $(BUILD_DIR)/replay $(BUILD_DIR)/mem_hog $(KERNELS)
	@test -n $(call quote,$(CKPT)) || { echo "CKPT is required" >&2; exit 2; }
	@test -n $(call quote,$(TRACE)) || { echo "TRACE is required: a route trace file (make synth-trace writes a synthetic one)" >&2; exit 2; }
	python3 -B "$(TEST_CACHE_DIR)/run_replay_pressure.py" --replay "$(BUILD_DIR)/replay" --hog "$(BUILD_DIR)/mem_hog" \
		--build "$(BUILD_DIR)" --kernels $(call quote,$(KERNELS)) --trace $(call quote,$(TRACE)) \
		--gib $(call quote,$(PRESSURE_GIB)) --seed $(call quote,$(SEED)) --pair $(call quote,$(PAIR)) \
		--prefetch $(call quote,$(PREFETCH)) --readers $(call quote,$(READERS)) \
		$(if $(CAPACITY),--capacity $(call quote,$(CAPACITY))) $(if $(TOKENS),--tokens $(call quote,$(TOKENS))) \
		$(if $(WARMUP),--warmup $(call quote,$(WARMUP))) $(if $(CHECK_EVERY),--check-every $(call quote,$(CHECK_EVERY))) \
		$(STORE_ARGS)

# The Phase 3 archive: every cell of check_phase3.py in correctness mode, then twice in timing mode,
# then the fault suite. It needs the machine to itself and a clean checkout, whose revision it records.
archive: $(BUILD_DIR)/replay $(KERNELS)
	@test -n $(call quote,$(CKPT)) || { echo "CKPT is required" >&2; exit 2; }
	$(MAKE) --no-print-directory "$(BUILD_DIR)/trace_tool"
	python3 -B "$(TEST_CACHE_DIR)/run_phase3_archive.py" --replay "$(BUILD_DIR)/replay" \
		--trace-tool "$(BUILD_DIR)/trace_tool" --build "$(BUILD_DIR)" --protect ../../../docs/metal \
		--kernels $(call quote,$(KERNELS)) --shape $(call quote,$(SYNTH_SHAPE)) --seed $(call quote,$(SEED)) \
		--pair $(call quote,$(PAIR)) --readers $(call quote,$(READERS)) \
		$(if $(CAPACITY),--capacity $(call quote,$(CAPACITY))) \
		$(if $(FAULT_LAYER),--fault-args $(call quote,--layer $(FAULT_LAYER))) \
		$(if $(ARCHIVE_INSTALL),--install $(call quote,$(ARCHIVE_INSTALL))) $(ARCHIVE_ARGS) $(STORE_ARGS)

clean:
	rm -f "$(BUILD_DIR)/bench_grouped" "$(BUILD_DIR)/phase3-grouped.json" \
		"$(BUILD_DIR)/stream_dispatcher.o" "$(BUILD_DIR)/test_stream" "$(BUILD_DIR)/phase3-stream.json" \
		"$(BUILD_DIR)/replay_host_env.o" "$(BUILD_DIR)/replay" "$(BUILD_DIR)/mem_hog" "$(BUILD_DIR)"/phase3-replay-*.json
	rm -rf "$(BUILD_DIR)/faults" "$(BUILD_DIR)/pressure" "$(BUILD_DIR)/archive"
