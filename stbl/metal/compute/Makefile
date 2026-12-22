STBL_DIR := ../..
BUILD_DIR := ../../build/metal/compute
WEIGHTS_DIR := ../weights
QWEN4_METAL_DIR := ../../models/qwen4_moe/metal
TEST_DIR := ../../../tests/metal/compute
PHASE0_KERNELS := ../../../metal/bench/phase0_kernels.metal
COMPUTE_KERNELS := kernels.metal

CXX ?= clang++
ARCH_CRC := $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc)

BASE_CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra $(ARCH_CRC) -I$(STBL_DIR)
REF_CXXFLAGS := $(BASE_CXXFLAGS) -ffp-contract=off
SAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -std=c++17 -pthread -Wall -Wextra -ffp-contract=off \
	-fsanitize=address,undefined -fno-sanitize-recover=all $(ARCH_CRC) -I$(STBL_DIR)
OBJCXX_FLAGS := $(BASE_CXXFLAGS) -fobjc-arc

SAN_ENV := ASAN_OPTIONS=halt_on_error=1:strict_string_checks=1 \
	UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

MODE ?= sample
PART ?= all
FULL_SUFFIX :=
ifeq ($(MODE),full)
ifeq ($(PART),projections)
FULL_SUFFIX := -projections
else ifeq ($(PART),sublayers)
FULL_SUFFIX := -sublayers
else ifneq ($(PART),all)
FULL_SUFFIX := -invalid
endif
endif
SEED ?= 1
PAIR ?= all
RUN ?= 1
SLOTS ?= 128
SAMPLES ?= 40
BENCH_SRC := ../../../metal/bench/phase2_bench.mm
BENCH_SELECT_SRC := ../../../metal/bench/phase2_bench_select.mm
BENCH_THROUGHPUT_SRC := ../../../metal/bench/phase2_bench_throughput.mm
RUNS ?= 1 2
FULL_REPORT ?= $(BUILD_DIR)/phase2-real-full.json
ROUTE_ARCHIVE := ../../../docs/metal/phase2.6-m5pro-full.json
CHAIN_ARCHIVE := ../../../docs/metal/moe-chain-m5pro.json
SESSION_MANIFEST ?=
JSON ?=
quote = '$(subst ','"'"',$(1))'
# Every build rule lists this file, so an edit to a flag or a recipe rebuilds what the rule makes.
# Every path here is relative to this directory, so make runs in it: the file is "Makefile" there
# however make was given it. The last word of MAKEFILE_LIST would be the tail of a path with a
# space in it, a prerequisite that does not exist.
THIS_MAKEFILE := Makefile
# The revision the reports name: HEAD, with "-dirty" when tracked files differ from it.
REPO_REV := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)$(if $(shell git --no-optional-locks status --porcelain --untracked-files=no 2>/dev/null | head -n 1),-dirty)
REV_NEEDED := $(if $(MAKECMDGOALS),$(filter-out clean,$(MAKECMDGOALS)),all)
CXX_VERSION := $(if $(REV_NEEDED),$(shell $(CXX) --version 2>/dev/null | head -n 1))
# What a build product was made from, kept beside it as "<product>.stamp": the compiler, its
# flags $(2) and, for the programs whose reports name it, the revision $(1).
BUILD_STAMP = $(1) | $(CXX) | $(CXX_VERSION) | $(2)
HOST_STAMP := $(call BUILD_STAMP,,$(REF_CXXFLAGS))
SAN_STAMP := $(call BUILD_STAMP,,$(SAN_CXXFLAGS))
OBJCXX_STAMP := $(call BUILD_STAMP,,$(OBJCXX_FLAGS))
HOST_ENV_OBJCXX_FLAGS := $(OBJCXX_FLAGS) -I"$(TEST_DIR)"
HOST_ENV_STAMP := $(call BUILD_STAMP,,$(HOST_ENV_OBJCXX_FLAGS))
REV_STAMP := $(call BUILD_STAMP,$(REPO_REV),$(REF_CXXFLAGS))
# The benchmark also includes the test headers, so the directory it takes them from is a flag of its
# build: another TEST_DIR rebuilds it even when that directory's headers are older than the program.
BENCH_CXXFLAGS := $(REF_CXXFLAGS) -I"$(TEST_DIR)"
BENCH_STAMP := $(call BUILD_STAMP,$(REPO_REV),$(BENCH_CXXFLAGS))
# The full gate and timing runner share the same build identity. Hash the exact
# flags for all participating translation units without putting paths in reports.
QUAL_BUILD := $(shell printf '%s\n' $(call quote,$(CXX)) $(call quote,$(CXX_VERSION)) $(call quote,$(REF_CXXFLAGS)) $(call quote,$(OBJCXX_FLAGS)) $(call quote,$(BENCH_CXXFLAGS)) $(call quote,$(HOST_ENV_OBJCXX_FLAGS)) | shasum -a 256 | cut -d' ' -f1)
QUAL_FLAGS := -DSTBL_QUALIFICATION_SHA='"$(QUAL_BUILD)"'
QUAL_STAMP := $(REV_STAMP) | $(QUAL_BUILD)
SELECT_STAMP := $(BENCH_STAMP) | $(QUAL_BUILD)
# Read-only check made while this file is parsed: an existing product $(1) is rebuilt when its
# stamp is not $(2), or when the dependency file written with it is gone.
STAMP_FORCE_IF_STALE = $(if $(REV_NEEDED),$(if $(wildcard $(1)),$(shell [ -f $(call quote,$(1).d) ] && [ "$$(cat $(call quote,$(1).stamp) 2>/dev/null || true)" = $(call quote,$(2)) ] || echo force_rebuild)))
# A build starts by removing the stamp of what it makes and ends by publishing the dependency file
# and the stamp, after the compiler succeeded. A build that fails keeps the program of the last
# build that succeeded, and leaves no stamp beside it: the next make rebuilds it whatever its
# flags, instead of trusting a dependency file that was written for flags that never built.
DROP_STAMP = @rm -f "$@.stamp" "$@.d.tmp"
WRITE_STAMP = @mv -f "$@.d.tmp" "$@.d" && printf '%s\n' $(call quote,$(1)) > "$@.stamp.tmp" && mv -f "$@.stamp.tmp" "$@.stamp"
# Lists the headers that the sources $(2) include under the flags $(1) in "$@.d.tmp", which
# WRITE_STAMP publishes as "$@.d" and the end of this file reads back: a header that no rule names
# still rebuilds the program. One source per compiler run, because a program here is compiled and
# linked by a single command. -MP gives each header an empty rule and the printf does the same for
# the source, so a file that was removed since the last build causes a rebuild instead of "No rule
# to make target".
WRITE_DEPS = @rm -f "$@.stamp" && for src in $(2); do $(CXX) $(1) -MM -MP -MT "$@" "$$src" && printf '%s:\n' "$$src" || exit 1; done > "$@.d.tmp"

CKPT_CLEAN = $(shell printf '%s' $(call quote,$(CKPT)) | sed 's:/*$$::')
F11_DIR ?= $(CKPT_CLEAN).f11
F11RES_DIR ?= $(CKPT_CLEAN).f11res

# The header lists are a floor. The dependency files written at each build (WRITE_DEPS) are what
# follows the includes of every source, transitive ones included.
SUBLAYER_HDRS := $(QWEN4_METAL_DIR)/route_select.h $(QWEN4_METAL_DIR)/moe_sublayer.h $(QWEN4_METAL_DIR)/resident_stage.h $(STBL_DIR)/core/router.h
COMMON_HDRS := types.h validate.h reference.h dispatcher.h $(STBL_DIR)/core/f11_format.h $(WEIGHTS_DIR)/store.h $(WEIGHTS_DIR)/catalog.h $(QWEN4_METAL_DIR)/routed_experts.h $(SUBLAYER_HDRS) $(TEST_DIR)/report.h $(TEST_DIR)/f11_fixtures.h $(TEST_DIR)/routed_fixtures.h $(TEST_DIR)/sublayer_fixtures.h
METAL_HDRS := $(COMMON_HDRS) $(QWEN4_METAL_DIR)/expert_single.h
SWEEP_HDRS := $(TEST_DIR)/real_coverage.h $(TEST_DIR)/real_smoke.h $(TEST_DIR)/real_sublayer.h $(TEST_DIR)/real_full.h $(TEST_DIR)/sublayer_compare.h
SELECTION_HDRS := $(TEST_DIR)/selection_output.h $(TEST_DIR)/json_strict.h $(TEST_DIR)/host_env.h $(TEST_DIR)/selection_contract.h $(TEST_DIR)/selection_eval.h
SCHEDULE_HDRS := $(TEST_DIR)/selection_manifest.h $(TEST_DIR)/selection_schedule.h $(TEST_DIR)/selection_weights.h
POOL_HDRS := $(TEST_DIR)/selection_pool.h $(TEST_DIR)/selection_preflight.h $(TEST_DIR)/selection_timing.h $(TEST_DIR)/selection_measure.h
# validate.cpp checks packed blocks with WeightStore::validate_k_codes, so the host tests link the store.
# routed_plan.cpp and SUBLAYER_HOST_SRCS are the parts of the compositions that need no device.
SUBLAYER_HOST_SRCS := $(QWEN4_METAL_DIR)/route_select.cpp $(QWEN4_METAL_DIR)/moe_sublayer_plan.cpp $(QWEN4_METAL_DIR)/resident_stage.cpp
HOST_SRCS := validate.cpp reference.cpp $(QWEN4_METAL_DIR)/routed_plan.cpp $(SUBLAYER_HOST_SRCS) $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp

# A target that writes a report lists the matching drop-*-report first, which removes the report
# an earlier run left before the programs are built. A run that stops early (a build error, a
# missing CKPT, an earlier program of the same target failing) then leaves no report instead of
# an old one that says "passed".
report_synthetic := $(BUILD_DIR)/phase2-metal-synthetic.json
report_routed := $(BUILD_DIR)/phase2-metal-routed.json
report_sublayer := $(BUILD_DIR)/phase2-metal-sublayer.json
report_real = $(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-real-$(MODE)$(FULL_SUFFIX).json)
report_scan := $(BUILD_DIR)/phase2-stage-scan.json
report_bench = $(BUILD_DIR)/phase2-bench-run$(RUN).json
report_bench-select = $(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-bench-select-run$(RUN).json)
report_bench-throughput = $(if $(JSON),$(JSON),$(BUILD_DIR)/opt-throughput.json)
report_test-selection-pools = $(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-selection-pools.json)
report_test-ready-slots = $(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-ready-slots.json)
report_select-kernels = $(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-kernel-selection.json)
DROP_REPORTS := drop-synthetic-report drop-routed-report drop-sublayer-report drop-real-report drop-scan-report

.PHONY: all test-host test-sanitize test-metal test-routed test-sublayer test-real test-real-smoke test-real-negative test-real-faults stage-scan bench bench-select bench-throughput select-kernels test-selection-host test-selection-negative clean force_rebuild $(DROP_REPORTS) drop-smoke-reports drop-negative-reports drop-selection-negative-reports

.PHONY: test-selection-schedule test-selection-manifest test-selection-pools test-ready-slots

all: $(BUILD_DIR)/test_host $(BUILD_DIR)/test_metal $(BUILD_DIR)/test_routed $(BUILD_DIR)/test_sublayer $(BUILD_DIR)/test_ready_slots $(BUILD_DIR)/test_real $(BUILD_DIR)/stage_scan $(BUILD_DIR)/phase2_bench $(BUILD_DIR)/phase2_bench_select $(BUILD_DIR)/phase2_bench_throughput $(BUILD_DIR)/select_kernels $(BUILD_DIR)/test_selection_host $(BUILD_DIR)/test_selection_schedule

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

$(BUILD_DIR)/san:
	@mkdir -p "$(BUILD_DIR)/san"

$(BUILD_DIR)/runs:
	@mkdir -p "$(BUILD_DIR)/runs"

force_rebuild:

$(DROP_REPORTS): drop-%-report:
	@rm -f "$(report_$*)"

# Pure C++17 host tests (independent of Metal and Foundation).
$(BUILD_DIR)/test_host: $(TEST_DIR)/test_host.cpp $(HOST_SRCS) $(METAL_HDRS) $(SWEEP_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_host,$(HOST_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_host.cpp" $(HOST_SRCS))
	$(CXX) $(REF_CXXFLAGS) "$(TEST_DIR)/test_host.cpp" $(HOST_SRCS) -o "$@"
	$(call WRITE_STAMP,$(HOST_STAMP))

$(BUILD_DIR)/san/test_host: $(TEST_DIR)/test_host.cpp $(HOST_SRCS) $(METAL_HDRS) $(SWEEP_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/san/test_host,$(SAN_STAMP)) | $(BUILD_DIR)/san
	$(call WRITE_DEPS,$(SAN_CXXFLAGS),"$(TEST_DIR)/test_host.cpp" $(HOST_SRCS))
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_host.cpp" $(HOST_SRCS) -o "$@"
	$(call WRITE_STAMP,$(SAN_STAMP))

$(BUILD_DIR)/dispatcher.o: dispatcher.mm dispatcher.h types.h validate.h $(STBL_DIR)/core/f11_format.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/dispatcher.o,$(OBJCXX_STAMP)) | $(BUILD_DIR)
	$(DROP_STAMP)
	$(CXX) $(OBJCXX_FLAGS) -MMD -MP -MF "$@.d.tmp" -c dispatcher.mm -o "$@"
	$(call WRITE_STAMP,$(OBJCXX_STAMP))

$(BUILD_DIR)/test_metal: $(TEST_DIR)/test_metal.cpp $(SWEEP_HDRS) $(TEST_DIR)/real_sweep.h $(BUILD_DIR)/dispatcher.o validate.cpp reference.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp $(METAL_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_metal,$(REV_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_metal.cpp" validate.cpp reference.cpp "$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" "$(STBL_DIR)/safetensors.cpp")
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_metal.cpp" "$(BUILD_DIR)/dispatcher.o" validate.cpp reference.cpp \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" \
		"$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(REV_STAMP))

# The routed composition needs no weight store: its experts are synthetic.
ROUTED_SRCS := validate.cpp reference.cpp $(QWEN4_METAL_DIR)/routed_plan.cpp $(QWEN4_METAL_DIR)/routed_experts.cpp \
	$(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp

$(BUILD_DIR)/test_routed: $(TEST_DIR)/test_routed.cpp $(TEST_DIR)/device_experts.h $(BUILD_DIR)/dispatcher.o $(ROUTED_SRCS) $(METAL_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_routed,$(REV_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_routed.cpp" $(ROUTED_SRCS))
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_routed.cpp" "$(BUILD_DIR)/dispatcher.o" $(ROUTED_SRCS) \
		-framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(REV_STAMP))

# The sublayer adds the router, the shared expert and the combine to the routed composition.
SUBLAYER_SRCS := $(ROUTED_SRCS) $(SUBLAYER_HOST_SRCS) $(QWEN4_METAL_DIR)/moe_sublayer.cpp $(QWEN4_METAL_DIR)/moe_batch.cpp

SUBLAYER_TEST_SRCS := $(SUBLAYER_SRCS) $(QWEN4_METAL_DIR)/moe_chain.cpp
$(BUILD_DIR)/test_sublayer: $(TEST_DIR)/test_sublayer.cpp $(TEST_DIR)/device_experts.h $(TEST_DIR)/sublayer_compare.h $(BUILD_DIR)/dispatcher.o $(SUBLAYER_TEST_SRCS) $(METAL_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_sublayer,$(REV_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_sublayer.cpp" $(SUBLAYER_TEST_SRCS))
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_sublayer.cpp" "$(BUILD_DIR)/dispatcher.o" $(SUBLAYER_TEST_SRCS) \
		-framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(REV_STAMP))

$(BUILD_DIR)/test_real: $(TEST_DIR)/test_real.cpp $(SWEEP_HDRS) $(TEST_DIR)/real_sweep.h $(BUILD_DIR)/dispatcher.o $(SUBLAYER_SRCS) $(QWEN4_METAL_DIR)/expert_single.cpp $(METAL_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_real,$(QUAL_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_real.cpp" $(SUBLAYER_SRCS) "$(QWEN4_METAL_DIR)/expert_single.cpp")
	$(CXX) $(REF_CXXFLAGS) $(QUAL_FLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_real.cpp" "$(BUILD_DIR)/dispatcher.o" $(SUBLAYER_SRCS) \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(QUAL_STAMP))

$(BUILD_DIR)/test_ready_slots: $(TEST_DIR)/test_ready_slots.cpp $(SWEEP_HDRS) $(TEST_DIR)/ready_slots.h $(SELECTION_HDRS) $(SCHEDULE_HDRS) $(POOL_HDRS) $(BUILD_DIR)/dispatcher.o $(SUBLAYER_SRCS) $(QWEN4_METAL_DIR)/expert_single.cpp $(METAL_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_ready_slots,$(QUAL_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_ready_slots.cpp" $(SUBLAYER_SRCS) "$(QWEN4_METAL_DIR)/expert_single.cpp")
	$(CXX) $(REF_CXXFLAGS) $(QUAL_FLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_ready_slots.cpp" "$(BUILD_DIR)/dispatcher.o" $(SUBLAYER_SRCS) \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(QUAL_STAMP))

# Host tool: reads index data and row records only, no Metal.
$(BUILD_DIR)/stage_scan: $(TEST_DIR)/stage_scan.cpp $(HOST_SRCS) $(COMMON_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/stage_scan,$(REV_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/stage_scan.cpp" $(HOST_SRCS))
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' "$(TEST_DIR)/stage_scan.cpp" $(HOST_SRCS) -o "$@"
	$(call WRITE_STAMP,$(REV_STAMP))

# The benchmark is Objective-C++ by name only: all Metal use goes through dispatcher.o.
$(BUILD_DIR)/phase2_bench: $(BENCH_SRC) $(BUILD_DIR)/dispatcher.o validate.cpp reference.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp $(METAL_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/phase2_bench,$(BENCH_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(BENCH_CXXFLAGS),"$(BENCH_SRC)" validate.cpp reference.cpp "$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" "$(STBL_DIR)/safetensors.cpp")
	$(CXX) $(BENCH_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(BENCH_SRC)" "$(BUILD_DIR)/dispatcher.o" validate.cpp reference.cpp \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" \
		"$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(BENCH_STAMP))

$(BUILD_DIR)/host_env.o: $(TEST_DIR)/host_env.mm $(TEST_DIR)/host_env.h $(TEST_DIR)/report.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/host_env.o,$(HOST_ENV_STAMP)) | $(BUILD_DIR)
	$(DROP_STAMP)
	$(CXX) $(HOST_ENV_OBJCXX_FLAGS) -MMD -MP -MF "$@.d.tmp" -c "$(TEST_DIR)/host_env.mm" -o "$@"
	$(call WRITE_STAMP,$(HOST_ENV_STAMP))

$(BUILD_DIR)/phase2_bench_select: $(BENCH_SELECT_SRC) $(BUILD_DIR)/dispatcher.o $(BUILD_DIR)/host_env.o $(SUBLAYER_SRCS) $(QWEN4_METAL_DIR)/expert_single.cpp $(METAL_HDRS) $(SELECTION_HDRS) $(SCHEDULE_HDRS) $(POOL_HDRS) $(TEST_DIR)/real_coverage.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/phase2_bench_select,$(SELECT_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(BENCH_CXXFLAGS),"$(BENCH_SELECT_SRC)" $(SUBLAYER_SRCS) "$(QWEN4_METAL_DIR)/expert_single.cpp")
	$(CXX) $(BENCH_CXXFLAGS) $(QUAL_FLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(BENCH_SELECT_SRC)" "$(BUILD_DIR)/dispatcher.o" "$(BUILD_DIR)/host_env.o" $(SUBLAYER_SRCS) \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(SELECT_STAMP))

REQUEST_SRCS := ../../../metal/bench/bench_moe_requests.cpp $(QWEN4_METAL_DIR)/moe_requests.cpp $(QWEN4_METAL_DIR)/moe_chain_weights.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(SUBLAYER_SRCS)
$(BUILD_DIR)/bench_moe_requests: $(REQUEST_SRCS) $(BUILD_DIR)/dispatcher.o $(BUILD_DIR)/host_env.o $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/bench_moe_requests,$(BENCH_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(BENCH_CXXFLAGS),$(REQUEST_SRCS))
	$(CXX) $(BENCH_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' $(REQUEST_SRCS) \
		"$(BUILD_DIR)/dispatcher.o" "$(BUILD_DIR)/host_env.o" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(BENCH_STAMP))

.PHONY: test-requests bench-requests
REQUEST_LAYERS ?= 0 19 39
test-requests bench-requests: $(BUILD_DIR)/bench_moe_requests throughput.metal
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	@set -e; set -- $(foreach layer,$(REQUEST_LAYERS),$(call quote,$(layer))); test "$$#" -gt 0; \
	for layer do \
		report="$(BUILD_DIR)/requests-L$$layer.json"; \
		"$(BUILD_DIR)/bench_moe_requests" --ckpt $(call quote,$(CKPT_CLEAN)) --f11 $(call quote,$(F11_DIR)) \
			--f11res $(call quote,$(F11RES_DIR)) --layer "$$layer" --kernels throughput.metal \
			--mode $(if $(filter test-requests,$@),verify,benchmark) --json "$$report"; \
		if [ "$@" = bench-requests ]; then \
			python3 -B "$(TEST_DIR)/check_moe_requests.py" --kernels throughput.metal --layer "$$layer" "$$report"; \
		fi; \
	done

CHAIN_SRCS := ../../../metal/bench/bench_moe_chain.cpp $(QWEN4_METAL_DIR)/moe_chain.cpp $(QWEN4_METAL_DIR)/moe_chain_weights.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(SUBLAYER_SRCS)
$(BUILD_DIR)/bench_moe_chain: $(CHAIN_SRCS) $(BUILD_DIR)/dispatcher.o $(BUILD_DIR)/host_env.o $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/bench_moe_chain,$(BENCH_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(BENCH_CXXFLAGS),$(CHAIN_SRCS))
	$(CXX) $(BENCH_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' $(CHAIN_SRCS) \
		"$(BUILD_DIR)/dispatcher.o" "$(BUILD_DIR)/host_env.o" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(BENCH_STAMP))

$(BUILD_DIR)/phase2_bench_throughput: $(BENCH_THROUGHPUT_SRC) $(BUILD_DIR)/dispatcher.o $(BUILD_DIR)/host_env.o $(SUBLAYER_SRCS) $(QWEN4_METAL_DIR)/expert_single.cpp $(METAL_HDRS) $(SELECTION_HDRS) $(SCHEDULE_HDRS) $(POOL_HDRS) $(TEST_DIR)/real_coverage.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/phase2_bench_throughput,$(BENCH_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(BENCH_CXXFLAGS),"$(BENCH_THROUGHPUT_SRC)" $(SUBLAYER_SRCS) "$(QWEN4_METAL_DIR)/expert_single.cpp")
	$(CXX) $(BENCH_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(BENCH_THROUGHPUT_SRC)" "$(BUILD_DIR)/dispatcher.o" "$(BUILD_DIR)/host_env.o" $(SUBLAYER_SRCS) \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" -framework Foundation -framework Metal -o "$@"
	$(call WRITE_STAMP,$(BENCH_STAMP))

$(BUILD_DIR)/select_kernels: $(TEST_DIR)/select_kernels.cpp $(HOST_SRCS) $(COMMON_HDRS) $(SELECTION_HDRS) $(TEST_DIR)/real_coverage.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/select_kernels,$(REV_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/select_kernels.cpp" $(HOST_SRCS))
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' "$(TEST_DIR)/select_kernels.cpp" $(HOST_SRCS) -o "$@"
	$(call WRITE_STAMP,$(REV_STAMP))

$(BUILD_DIR)/test_selection_host: $(TEST_DIR)/test_selection_host.cpp $(HOST_SRCS) $(COMMON_HDRS) $(SELECTION_HDRS) $(TEST_DIR)/real_coverage.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_selection_host,$(HOST_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),"$(TEST_DIR)/test_selection_host.cpp" $(HOST_SRCS))
	$(CXX) $(REF_CXXFLAGS) "$(TEST_DIR)/test_selection_host.cpp" $(HOST_SRCS) -o "$@"
	$(call WRITE_STAMP,$(HOST_STAMP))

$(BUILD_DIR)/san/test_selection_host: $(TEST_DIR)/test_selection_host.cpp $(HOST_SRCS) $(COMMON_HDRS) $(SELECTION_HDRS) $(TEST_DIR)/real_coverage.h $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/san/test_selection_host,$(SAN_STAMP)) | $(BUILD_DIR)/san
	$(call WRITE_DEPS,$(SAN_CXXFLAGS),"$(TEST_DIR)/test_selection_host.cpp" $(HOST_SRCS))
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_selection_host.cpp" $(HOST_SRCS) -o "$@"
	$(call WRITE_STAMP,$(SAN_STAMP))

SCHEDULE_SRCS := $(TEST_DIR)/test_selection_schedule.cpp $(HOST_SRCS)

$(BUILD_DIR)/test_selection_schedule: $(SCHEDULE_SRCS) $(SCHEDULE_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/test_selection_schedule,$(HOST_STAMP)) | $(BUILD_DIR)
	$(call WRITE_DEPS,$(REF_CXXFLAGS),$(SCHEDULE_SRCS))
	$(CXX) $(REF_CXXFLAGS) $(SCHEDULE_SRCS) -o "$@"
	$(call WRITE_STAMP,$(HOST_STAMP))

$(BUILD_DIR)/san/test_selection_schedule: $(SCHEDULE_SRCS) $(SCHEDULE_HDRS) $(THIS_MAKEFILE) $(call STAMP_FORCE_IF_STALE,$(BUILD_DIR)/san/test_selection_schedule,$(SAN_STAMP)) | $(BUILD_DIR)/san
	$(call WRITE_DEPS,$(SAN_CXXFLAGS),$(SCHEDULE_SRCS))
	$(CXX) $(SAN_CXXFLAGS) $(SCHEDULE_SRCS) -o "$@"
	$(call WRITE_STAMP,$(SAN_STAMP))

# Also the two checks of the archived chain runs that docs/metal/moe-chain.md describes.
test-host: $(BUILD_DIR)/test_host
	"$(BUILD_DIR)/test_host"
	python3 -B "$(TEST_DIR)/check_moe_chain.py" "$(CHAIN_ARCHIVE)" > /dev/null
	@python3 -B "$(TEST_DIR)/check_moe_chain.py" --require-10x "$(CHAIN_ARCHIVE)" 2>&1 | grep -q "10x target missed" || \
		{ echo "check_moe_chain.py --require-10x does not reject $(CHAIN_ARCHIVE) for the 10x target" >&2; exit 1; }

test-sanitize: $(BUILD_DIR)/san/test_host $(BUILD_DIR)/san/test_selection_host $(BUILD_DIR)/san/test_selection_schedule
	$(SAN_ENV) "$(BUILD_DIR)/san/test_host"
	$(SAN_ENV) "$(BUILD_DIR)/san/test_selection_host"
	$(SAN_ENV) "$(BUILD_DIR)/san/test_selection_schedule"

test-selection-host: $(BUILD_DIR)/test_selection_host test-selection-schedule
	"$(BUILD_DIR)/test_selection_host"
	python3 "$(TEST_DIR)/check_kernel_pin.py" --kernels "$(COMPUTE_KERNELS)" --policy "$(QWEN4_METAL_DIR)/f11_policy.h"
	python3 -B "$(TEST_DIR)/mutate_p275_device.py" --check-patterns

test-selection-schedule: $(BUILD_DIR)/test_selection_schedule
	"$(BUILD_DIR)/test_selection_schedule"

# A host-only workload manifest is never accepted as a timed selection run.
test-selection-manifest: $(BUILD_DIR)/test_selection_schedule
	"$(BUILD_DIR)/test_selection_schedule" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--route-archive $(call quote,$(ROUTE_ARCHIVE)) --seed $(call quote,$(SEED)) \
		--json "$(BUILD_DIR)/phase2-selection-manifest.json"

test-metal: drop-synthetic-report drop-routed-report drop-sublayer-report $(BUILD_DIR)/test_metal $(BUILD_DIR)/test_routed $(BUILD_DIR)/test_sublayer $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_metal" \
		--kernels "$(COMPUTE_KERNELS)" \
		--phase0-kernels "$(PHASE0_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(report_synthetic)" \
		--runs-dir "$(BUILD_DIR)/runs"
	"$(BUILD_DIR)/test_routed" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(report_routed)" \
		--runs-dir "$(BUILD_DIR)/runs"
	"$(BUILD_DIR)/test_sublayer" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(report_sublayer)" \
		--runs-dir "$(BUILD_DIR)/runs"

# The routed half of test-metal on its own.
test-routed: drop-routed-report $(BUILD_DIR)/test_routed $(COMPUTE_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_routed" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(report_routed)" \
		--runs-dir "$(BUILD_DIR)/runs"

# The sublayer part of test-metal on its own.
test-sublayer: drop-sublayer-report $(BUILD_DIR)/test_sublayer $(COMPUTE_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_sublayer" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(report_sublayer)" \
		--runs-dir "$(BUILD_DIR)/runs"

test-real: drop-real-report $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/test_real" \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--kernels "$(COMPUTE_KERNELS)" \
		--phase0-kernels "$(PHASE0_KERNELS)" \
		--mode "$(MODE)" \
		--part $(call quote,$(PART)) \
		--seed "$(SEED)" \
		--json "$(report_real)" \
		--runs-dir "$(BUILD_DIR)/runs"

# The smoke run of the pinned checkpoint for each seed of the Phase 2.6 plan. Every seed keeps
# its own latest report.
SMOKE_SEEDS ?= 1 2 42
# Every seed's report goes before the first seed runs: a seed that fails stops the loop, and the
# seeds after it would otherwise keep a report of an earlier run. An empty seed list is refused
# first: both loops would run no seed, and the target would pass having run nothing.
drop-smoke-reports:
	@test -n $(call quote,$(strip $(SMOKE_SEEDS))) || { echo "SMOKE_SEEDS is empty: name at least one seed" >&2; exit 2; }
	@for s in $(SMOKE_SEEDS); do rm -f "$(BUILD_DIR)/phase2-real-smoke-seed$$s.json" || exit 1; done

test-real-smoke: drop-smoke-reports $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	@for s in $(SMOKE_SEEDS); do \
		"$(BUILD_DIR)/test_real" \
			--ckpt $(call quote,$(CKPT_CLEAN)) \
			--f11 $(call quote,$(F11_DIR)) \
			--f11res $(call quote,$(F11RES_DIR)) \
			--kernels "$(COMPUTE_KERNELS)" \
			--phase0-kernels "$(PHASE0_KERNELS)" \
			--mode smoke \
			--seed "$$s" \
			--json "$(BUILD_DIR)/phase2-real-smoke-seed$$s.json" \
			--runs-dir "$(BUILD_DIR)/runs" || exit 1; \
	done

# The suite chooses its own report paths, even when JSON or MODE is set for another target.
test-real-faults: $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS)
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	python3 "$(TEST_DIR)/run_real_faults.py" --build "$(BUILD_DIR)" --seed $(call quote,$(SEED)) \
		--ckpt $(call quote,$(CKPT_CLEAN)) --f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(PHASE0_KERNELS)"

# Exception words per SIMD-group over every expert projection of the store, checked against the
# planning scan of the pinned checkpoint (pass --no-expect by hand for another store).
stage-scan: drop-scan-report $(BUILD_DIR)/stage_scan | $(BUILD_DIR)/runs
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/stage_scan" \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--json "$(report_scan)" \
		--runs-dir "$(BUILD_DIR)/runs"

# Every F11 GEMV kernel variant and the BF16 GEMV on real expert weights. RUN names the report,
# so two runs can be kept side by side.
bench: $(BUILD_DIR)/phase2_bench $(COMPUTE_KERNELS) | $(BUILD_DIR)/runs
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/phase2_bench" \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--kernels "$(COMPUTE_KERNELS)" \
		--run "$(RUN)" --slots "$(SLOTS)" --samples "$(SAMPLES)" --seed "$(SEED)" \
		--json "$(report_bench)" \
		--runs-dir "$(BUILD_DIR)/runs"

# Selection tools claim their latest report after checking all input aliases.
# Never pre-delete a user-selected output with the generic drop rule.
test-ready-slots: $(BUILD_DIR)/test_ready_slots | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_ready_slots" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--route-archive $(call quote,$(ROUTE_ARCHIVE)) --kernels $(call quote,$(COMPUTE_KERNELS)) \
		--seed $(call quote,$(SEED)) --pair $(call quote,$(PAIR)) \
		--json $(call quote,$(report_$@)) --runs-dir "$(BUILD_DIR)/runs"
	python3 "$(TEST_DIR)/check_selection_report.py" --kind ready_slot_replay --expect-passed \
		--json $(call quote,$(report_$@)) --runs-dir "$(BUILD_DIR)/runs" --pair $(call quote,$(PAIR))

bench-select test-selection-pools: $(BUILD_DIR)/phase2_bench_select | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/phase2_bench_select" \
		--mode $(if $(filter test-selection-pools,$@),preflight,benchmark) \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--route-archive $(call quote,$(ROUTE_ARCHIVE)) \
		--kernels $(call quote,$(COMPUTE_KERNELS)) \
		--run $(call quote,$(RUN)) --seed $(call quote,$(SEED)) \
		--json $(call quote,$(report_$@)) \
		--runs-dir "$(BUILD_DIR)/runs"
	python3 "$(TEST_DIR)/check_selection_report.py" --kind $(if $(filter test-selection-pools,$@),f11_kernel_selection_preflight,f11_kernel_selection_run) \
		--json $(call quote,$(report_$@)) --runs-dir "$(BUILD_DIR)/runs" --expect-passed

FIRST ?= 0
ORDER ?= forward
CHAIN_SAMPLES ?= 256
CHAIN_REPORT = $(if $(JSON),$(JSON),$(BUILD_DIR)/moe-chain-$(FIRST)-$(ORDER).json)
.PHONY: bench-chain test-chain
test-chain: $(BUILD_DIR)/test_sublayer throughput.metal
	"$(BUILD_DIR)/test_sublayer" --kernels throughput.metal --seed 1
	python3 -B "$(TEST_DIR)/test_chain_replay.py" "$(BUILD_DIR)/test_sublayer" throughput.metal

bench-chain: $(BUILD_DIR)/bench_moe_chain throughput.metal
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/bench_moe_chain" --ckpt $(call quote,$(CKPT_CLEAN)) --f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) --first $(call quote,$(FIRST)) --samples $(call quote,$(CHAIN_SAMPLES)) \
		--order $(call quote,$(ORDER)) --json $(call quote,$(CHAIN_REPORT))
	python3 -B "$(TEST_DIR)/check_moe_chain.py" --kernels throughput.metal $(call quote,$(CHAIN_REPORT))

.PHONY: test-resident test-throughput-metal
test-resident bench-throughput test-throughput-metal: COMPUTE_KERNELS := throughput.metal
test-throughput-metal: throughput.metal
	$(MAKE) test-metal COMPUTE_KERNELS=throughput.metal
test-resident: $(BUILD_DIR)/phase2_bench_throughput throughput.metal
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/phase2_bench_throughput" --mode verify \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--route-archive $(call quote,$(ROUTE_ARCHIVE)) \
		--kernels "$(COMPUTE_KERNELS)"

bench-throughput: $(BUILD_DIR)/phase2_bench_throughput throughput.metal
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/phase2_bench_throughput" \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--route-archive $(call quote,$(ROUTE_ARCHIVE)) \
		--kernels "$(COMPUTE_KERNELS)" \
		--json $(call quote,$(report_bench-throughput))
	python3 "$(TEST_DIR)/check_throughput.py" --require-phases --kernels "$(COMPUTE_KERNELS)" $(call quote,$(report_bench-throughput))

# Host-only kernel selection decision tool over full checkpoint gate and two bench-select runs.
select-kernels: $(BUILD_DIR)/select_kernels | $(BUILD_DIR)/runs
	@# Pass missing or extra runs through the parser so errors replace stale results safely.
	"$(BUILD_DIR)/select_kernels" \
		--full-report $(call quote,$(FULL_REPORT)) \
		--run1 $(call quote,$(if $(word 1,$(RUNS)),$(BUILD_DIR)/phase2-bench-select-run$(word 1,$(RUNS)).json)) \
		--run2 $(call quote,$(if $(word 2,$(RUNS)),$(BUILD_DIR)/phase2-bench-select-run$(word 2,$(RUNS)).json)) \
		$(foreach run,$(wordlist 3,$(words $(RUNS)),$(RUNS)),--run2 $(call quote,$(BUILD_DIR)/phase2-bench-select-run$(run).json)) \
		$(if $(strip $(SESSION_MANIFEST)),--session-manifest $(call quote,$(SESSION_MANIFEST))) \
		--json $(call quote,$(report_select-kernels)) \
		--runs-dir "$(BUILD_DIR)/runs"

# Runs that must fail, and must say so in a report that parses. None of them needs a valid
# checkpoint, so no CKPT is needed: the checkpoint paths they pass do not exist, and one case
# checks that opening them is the failure reported. A case with a --json report plants a "passed"
# report there right before it runs, to show that a failed run replaces it, and removes it again
# when the run left it in place: a case that stops the target leaves no "passed" behind, and the
# cases after it have planted nothing.
NEG_DIR := $(BUILD_DIR)/negative
NEG_BIN = "$(BUILD_DIR)/test_real" --ckpt "$(NEG_DIR)/no-ckpt" --f11 "$(NEG_DIR)/no-ckpt.f11" \
	--f11res "$(NEG_DIR)/no-ckpt.f11res"
NEG_RUN = $(NEG_BIN) --runs-dir "$(NEG_DIR)/runs"
NEG_CHECK = python3 "$(TEST_DIR)/check_failure_report.py" --forbid "$(NEG_DIR)"
NEG_PLANTED := '{"status": "passed", "passed": true}'
# Plants the report of case $(1) at $(NEG_DIR)/$(1).json.
NEG_PLANT = { printf '%s\n' $(NEG_PLANTED) > "$(NEG_DIR)/$(1).json" && \
	[ "$$(cat "$(NEG_DIR)/$(1).json")" = $(NEG_PLANTED) ]; } || { echo "negative: could not plant $(1).json" >&2; exit 1; }
# Goes right after a run: its exit status must be exactly $(1), which is 2 for a request the
# program refuses and 1 for a run that fails. Any other status, such as a crash after the failure
# report was written, fails the target.
NEG_STATUS_IS = st=$$?; [ "$$st" -eq $(1) ] || { echo "negative: exit status $$st, expected $(1)" >&2; exit 1; }
# NEG_STATUS_IS for case $(1), after removing the report planted for it if the run left it.
NEG_EXIT_IS = st=$$?; { [ "$$(cat "$(NEG_DIR)/$(1).json" 2>/dev/null)" != $(NEG_PLANTED) ] || \
	rm -f "$(NEG_DIR)/$(1).json"; }; (exit $$st); $(call NEG_STATUS_IS,$(2))

# Goes before the program is built: a target that stops before its cases run (a build error, a
# missing kernel file) leaves no report of an earlier run.
drop-negative-reports:
	@rm -rf "$(NEG_DIR)"

test-real-negative: drop-negative-reports $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS)
	@mkdir -p "$(NEG_DIR)" && : > "$(NEG_DIR)/empty.metal"
	@echo "negative: missing kernel file"
	@$(call NEG_PLANT,missing-kernels); $(NEG_RUN) --kernels "$(NEG_DIR)/missing.metal" --phase0-kernels "$(PHASE0_KERNELS)" \
		--json "$(NEG_DIR)/missing-kernels.json" 2>/dev/null; $(call NEG_EXIT_IS,missing-kernels,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/missing-kernels.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage dispatcher_create --field kernels_path
	@echo "negative: empty Phase 0 kernel file"
	@$(call NEG_PLANT,empty-phase0); $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(NEG_DIR)/empty.metal" \
		--json "$(NEG_DIR)/empty-phase0.json" 2>/dev/null; $(call NEG_EXIT_IS,empty-phase0,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/empty-phase0.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage dispatcher_create --field phase0_kernels_path
	@echo "negative: missing Phase 0 kernel file"
	@$(call NEG_PLANT,missing-phase0); $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(NEG_DIR)/missing.metal" \
		--json "$(NEG_DIR)/missing-phase0.json" 2>/dev/null; $(call NEG_EXIT_IS,missing-phase0,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/missing-phase0.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage dispatcher_create --field phase0_kernels_path
	@echo "negative: no Phase 0 kernels"
	@$(call NEG_PLANT,no-phase0); $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "" \
		--json "$(NEG_DIR)/no-phase0.json" 2>/dev/null; $(call NEG_EXIT_IS,no-phase0,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/no-phase0.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage usage --field phase0-kernels
	@echo "negative: checkpoint cannot be opened"
	@$(call NEG_PLANT,no-checkpoint); $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(PHASE0_KERNELS)" \
		--json "$(NEG_DIR)/no-checkpoint.json" 2>/dev/null; $(call NEG_EXIT_IS,no-checkpoint,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/no-checkpoint.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage weight_store_open
	@echo "negative: unknown mode"
	@$(call NEG_PLANT,bad-mode); $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(PHASE0_KERNELS)" --mode no-such-mode \
		--json "$(NEG_DIR)/bad-mode.json" 2>/dev/null; $(call NEG_EXIT_IS,bad-mode,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-mode.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage mode --field mode
	@echo "negative: unknown part of a full run"
	@$(call NEG_PLANT,bad-part); $(NEG_RUN) --mode full --part no-such-part --json "$(NEG_DIR)/bad-part.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,bad-part,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-part.json" --runs-dir "$(NEG_DIR)/runs" --stage part --field part --part no-such-part
	@echo "negative: full run without checkpoint"
	@$(call NEG_PLANT,full-no-checkpoint); $(NEG_RUN) --mode full --part projections \
		--json "$(NEG_DIR)/full-no-checkpoint.json" 2>/dev/null; $(call NEG_EXIT_IS,full-no-checkpoint,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/full-no-checkpoint.json" --runs-dir "$(NEG_DIR)/runs" --stage weight_store_open --part projections
	@echo "negative: unknown option"
	@$(call NEG_PLANT,bad-option); $(NEG_RUN) --json "$(NEG_DIR)/bad-option.json" --bogus x 2>/dev/null; \
		$(call NEG_EXIT_IS,bad-option,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-option.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field arguments
	@echo "negative: seed that is not a number"
	@$(call NEG_PLANT,bad-seed); $(NEG_RUN) --seed abc --json "$(NEG_DIR)/bad-seed.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,bad-seed,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-seed.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field seed
	@echo "negative: option without its value"
	@$(call NEG_PLANT,no-mode-value); $(NEG_RUN) --json "$(NEG_DIR)/no-mode-value.json" --mode 2>/dev/null; \
		$(call NEG_EXIT_IS,no-mode-value,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/no-mode-value.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field mode
	@echo "negative: option given twice, the first time with a value that is refused"
	@$(call NEG_PLANT,repeated-seed); $(NEG_RUN) --seed -1 --seed 1 --json "$(NEG_DIR)/repeated-seed.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,repeated-seed,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/repeated-seed.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field seed
	@$(call NEG_PLANT,repeated-mode); $(NEG_RUN) --mode invalid --mode sample --json "$(NEG_DIR)/repeated-mode.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,repeated-mode,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/repeated-mode.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field mode
	@echo "negative: option followed by another option instead of its value"
	@$(call NEG_PLANT,value-is-option); $(NEG_RUN) --seed --json "$(NEG_DIR)/value-is-option.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,value-is-option,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/value-is-option.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field seed
	@# Run in a directory of its own: a --json that took the next option as its value would write a
	@# report named after that option into the working directory.
	@d="$(NEG_DIR)/json-takes-option" && bin="$$(cd "$(BUILD_DIR)" && pwd)/test_real" && mkdir -p "$$d" || exit 1; \
		(cd "$$d" && exec "$$bin" --ckpt no-ckpt --f11 no-ckpt.f11 --f11res no-ckpt.f11res --json --runs-dir runs) 2>/dev/null; \
		st=$$?; [ ! -e "$$d/--runs-dir" ] || { echo "negative: --json took --runs-dir as its file name" >&2; exit 1; }; \
		(exit $$st); $(call NEG_STATUS_IS,2)
	@$(NEG_CHECK) --runs-dir "$(NEG_DIR)/json-takes-option/runs" --stage usage --field json
	@echo "negative: empty values"
	@$(NEG_BIN) --runs-dir "$(NEG_DIR)/empty-json-runs" --json '' 2>/dev/null; $(call NEG_STATUS_IS,2)
	@$(NEG_CHECK) --runs-dir "$(NEG_DIR)/empty-json-runs" --stage usage --field json
	@$(call NEG_PLANT,empty-runs-dir); $(NEG_BIN) --runs-dir '' --json "$(NEG_DIR)/empty-runs-dir.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,empty-runs-dir,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/empty-runs-dir.json" --stage usage --field runs-dir
	@$(call NEG_PLANT,empty-kernels); $(NEG_RUN) --kernels '' --json "$(NEG_DIR)/empty-kernels.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,empty-kernels,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/empty-kernels.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field kernels
	@echo "negative: a copy of the report that cannot be written"
	@: > "$(NEG_DIR)/runs-file" && $(call NEG_PLANT,runs-dir-is-file); $(NEG_BIN) --runs-dir "$(NEG_DIR)/runs-file" \
		--json "$(NEG_DIR)/runs-dir-is-file.json" 2>/dev/null; $(call NEG_EXIT_IS,runs-dir-is-file,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/runs-dir-is-file.json" --stage weight_store_open --write-failed runs_copy
	@# The directory in the way of the temporary file of --json is named after the run's process id,
	@# which sh keeps when it execs the program. The report an earlier run left at --json must be
	@# gone: this run could not replace it.
	@$(call NEG_PLANT,json-unwritable); sh -c 'mkdir "$$0.tmp.$$$$" && exec "$$@"' "$(NEG_DIR)/json-unwritable.json" \
		$(NEG_BIN) --runs-dir "$(NEG_DIR)/json-unwritable-runs" --json "$(NEG_DIR)/json-unwritable.json" 2>/dev/null; \
		st=$$?; [ ! -e "$(NEG_DIR)/json-unwritable.json" ] || { rm -f "$(NEG_DIR)/json-unwritable.json"; \
		echo "negative: the report of an earlier run is still at --json" >&2; exit 1; }; (exit $$st); $(call NEG_STATUS_IS,1)
	@$(NEG_CHECK) --runs-dir "$(NEG_DIR)/json-unwritable-runs" --stage weight_store_open --write-failed json
	@echo "negative: a run that cannot write --json leaves the report of a run that ended meanwhile"
	@# Run A waits on a FIFO in place of its kernel file, after it removed the earlier report at
	@# --json. Run B ends and writes its report there. Then A goes on, fails, and finds its own
	@# --json unwritable: what --json holds is B's report, which A must leave alone. The FIFO is
	@# made in a directory of mktemp's: the build directory may be on a file system without FIFOs.
	@d="$(NEG_DIR)/race" && f="$$(mktemp -d)" && mkdir -p "$$d" && mkfifo "$$f/kernels.metal" && \
		printf '%s\n' $(NEG_PLANTED) > "$$d/report.json" || exit 1; \
		$(NEG_BIN) --runs-dir "$$d/runs-a" --kernels "$$f/kernels.metal" --phase0-kernels "$(PHASE0_KERNELS)" \
			--json "$$d/report.json" 2>/dev/null & a=$$!; \
		n=0; while [ -e "$$d/report.json" ] && [ $$n -lt 100 ]; do sleep 0.1; n=$$((n + 1)); done; \
		$(NEG_BIN) --runs-dir "$$d/runs-b" --mode no-such-mode --json "$$d/report.json" 2>/dev/null; \
		cp "$$d/report.json" "$$d/b.json" && mkdir "$$d/report.json.tmp.$$a" || { kill $$a; exit 1; }; \
		cat "$(COMPUTE_KERNELS)" > "$$f/kernels.metal" & w=$$!; \
		wait $$a; st=$$?; kill $$w 2>/dev/null; rm -f "$$f/kernels.metal"; rmdir "$$f"; \
		{ [ -e "$$d/report.json" ] && cmp -s "$$d/report.json" "$$d/b.json"; } || \
			{ echo "negative: run A removed or changed the report run B wrote" >&2; exit 1; }; \
		(exit $$st); $(call NEG_STATUS_IS,1)
	@$(NEG_CHECK) --json "$(NEG_DIR)/race/report.json" --runs-dir "$(NEG_DIR)/race/runs-b" --stage mode --field mode
	@$(NEG_CHECK) --runs-dir "$(NEG_DIR)/race/runs-a" --stage weight_store_open --write-failed json
	@echo "negative: unknown fault or fault outside the suite"
	@$(call NEG_PLANT,bad-fault); $(NEG_RUN) --mode faults --fault bogus --json "$(NEG_DIR)/bad-fault.json" 2>/dev/null; \
		$(call NEG_EXIT_IS,bad-fault,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-fault.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field fault
	@$(call NEG_PLANT,fault-outside-suite); $(NEG_RUN) --mode full --fault output-bit --json "$(NEG_DIR)/fault-outside-suite.json" \
		2>/dev/null; $(call NEG_EXIT_IS,fault-outside-suite,2)
	@$(NEG_CHECK) --json "$(NEG_DIR)/fault-outside-suite.json" --runs-dir "$(NEG_DIR)/runs" --stage usage --field fault --part all
	@echo "test-real-negative: PASS (24 failing runs, each with the expected exit status and a parseable failed report)"

drop-selection-negative-reports:
	@rm -rf "$(BUILD_DIR)/selection-negative"

test-selection-negative: drop-selection-negative-reports $(BUILD_DIR)/test_ready_slots $(BUILD_DIR)/select_kernels $(BUILD_DIR)/phase2_bench_select $(BUILD_DIR)/test_selection_schedule $(COMPUTE_KERNELS)
	python3 "$(TEST_DIR)/run_selection_negative.py" \
		--build "$(BUILD_DIR)" \
		--kernels "$(COMPUTE_KERNELS)" \
		--full-archive "../../../docs/metal/phase2.6-m5pro-full.json"

clean:
	rm -rf "$(BUILD_DIR)"

# The headers each product was compiled from at its last build, as WRITE_DEPS and -MMD left them.
-include $(wildcard $(BUILD_DIR)/*.d $(BUILD_DIR)/san/*.d)
