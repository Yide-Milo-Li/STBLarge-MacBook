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
RUN ?= 1
SLOTS ?= 128
SAMPLES ?= 40
BENCH_SRC := ../../../metal/bench/phase2_bench.mm
JSON ?=
quote = '$(subst ','"'"',$(1))'
REPO_REV := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)
REV_NEEDED := $(if $(MAKECMDGOALS),$(filter-out clean,$(MAKECMDGOALS)),all)
REV_FORCE_IF_STALE = $(if $(REV_NEEDED),$(if $(wildcard $(1)),$(shell [ "$$(cat $(call quote,$(1).rev) 2>/dev/null || true)" = $(call quote,$(REPO_REV)) ] || echo force_repo_rev)))
WRITE_REPO_REV = @printf '%s\n' $(call quote,$(REPO_REV)) > "$@.rev.tmp" && mv -f "$@.rev.tmp" "$@.rev"

CKPT_CLEAN = $(shell printf '%s' $(call quote,$(CKPT)) | sed 's:/*$$::')
F11_DIR ?= $(CKPT_CLEAN).f11
F11RES_DIR ?= $(CKPT_CLEAN).f11res

SUBLAYER_HDRS := $(QWEN4_METAL_DIR)/route_select.h $(QWEN4_METAL_DIR)/moe_sublayer.h $(QWEN4_METAL_DIR)/resident_stage.h $(STBL_DIR)/core/router.h
COMMON_HDRS := types.h validate.h reference.h dispatcher.h $(STBL_DIR)/core/f11_format.h $(WEIGHTS_DIR)/store.h $(WEIGHTS_DIR)/catalog.h $(QWEN4_METAL_DIR)/routed_experts.h $(SUBLAYER_HDRS) $(TEST_DIR)/report.h $(TEST_DIR)/f11_fixtures.h $(TEST_DIR)/routed_fixtures.h $(TEST_DIR)/sublayer_fixtures.h
METAL_HDRS := $(COMMON_HDRS) $(QWEN4_METAL_DIR)/expert_single.h
SWEEP_HDRS := $(TEST_DIR)/real_coverage.h $(TEST_DIR)/real_smoke.h $(TEST_DIR)/real_sublayer.h $(TEST_DIR)/real_full.h $(TEST_DIR)/sublayer_compare.h
# validate.cpp checks packed blocks with WeightStore::validate_k_codes, so the host tests link the store.
# routed_plan.cpp and SUBLAYER_HOST_SRCS are the parts of the compositions that need no device.
SUBLAYER_HOST_SRCS := $(QWEN4_METAL_DIR)/route_select.cpp $(QWEN4_METAL_DIR)/moe_sublayer_plan.cpp $(QWEN4_METAL_DIR)/resident_stage.cpp
HOST_SRCS := validate.cpp reference.cpp $(QWEN4_METAL_DIR)/routed_plan.cpp $(SUBLAYER_HOST_SRCS) $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp

.PHONY: all test-host test-sanitize test-metal test-routed test-sublayer test-real test-real-smoke test-real-negative stage-scan bench clean force_repo_rev

all: $(BUILD_DIR)/test_host $(BUILD_DIR)/test_metal $(BUILD_DIR)/test_routed $(BUILD_DIR)/test_sublayer $(BUILD_DIR)/test_real $(BUILD_DIR)/stage_scan $(BUILD_DIR)/phase2_bench

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

$(BUILD_DIR)/san:
	@mkdir -p "$(BUILD_DIR)/san"

$(BUILD_DIR)/runs:
	@mkdir -p "$(BUILD_DIR)/runs"

force_repo_rev:

# Pure C++17 host tests (independent of Metal and Foundation).
$(BUILD_DIR)/test_host: $(TEST_DIR)/test_host.cpp $(HOST_SRCS) $(METAL_HDRS) $(SWEEP_HDRS) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) "$(TEST_DIR)/test_host.cpp" $(HOST_SRCS) -o "$@"

$(BUILD_DIR)/san/test_host: $(TEST_DIR)/test_host.cpp $(HOST_SRCS) $(METAL_HDRS) $(SWEEP_HDRS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_host.cpp" $(HOST_SRCS) -o "$@"

$(BUILD_DIR)/dispatcher.o: dispatcher.mm dispatcher.h types.h validate.h $(STBL_DIR)/core/f11_format.h | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c dispatcher.mm -o "$@"

$(BUILD_DIR)/test_metal: $(TEST_DIR)/test_metal.cpp $(SWEEP_HDRS) $(TEST_DIR)/real_sweep.h $(BUILD_DIR)/dispatcher.o validate.cpp reference.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp $(METAL_HDRS) $(call REV_FORCE_IF_STALE,$(BUILD_DIR)/test_metal) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_metal.cpp" "$(BUILD_DIR)/dispatcher.o" validate.cpp reference.cpp \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" \
		"$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"
	$(WRITE_REPO_REV)

# The routed composition needs no weight store: its experts are synthetic.
ROUTED_SRCS := validate.cpp reference.cpp $(QWEN4_METAL_DIR)/routed_plan.cpp $(QWEN4_METAL_DIR)/routed_experts.cpp \
	$(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp

$(BUILD_DIR)/test_routed: $(TEST_DIR)/test_routed.cpp $(TEST_DIR)/device_experts.h $(BUILD_DIR)/dispatcher.o $(ROUTED_SRCS) $(METAL_HDRS) $(call REV_FORCE_IF_STALE,$(BUILD_DIR)/test_routed) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_routed.cpp" "$(BUILD_DIR)/dispatcher.o" $(ROUTED_SRCS) \
		-framework Foundation -framework Metal -o "$@"
	$(WRITE_REPO_REV)

# The sublayer adds the router, the shared expert and the combine to the routed composition.
SUBLAYER_SRCS := $(ROUTED_SRCS) $(SUBLAYER_HOST_SRCS) $(QWEN4_METAL_DIR)/moe_sublayer.cpp

$(BUILD_DIR)/test_sublayer: $(TEST_DIR)/test_sublayer.cpp $(TEST_DIR)/device_experts.h $(TEST_DIR)/sublayer_compare.h $(BUILD_DIR)/dispatcher.o $(SUBLAYER_SRCS) $(METAL_HDRS) $(call REV_FORCE_IF_STALE,$(BUILD_DIR)/test_sublayer) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_sublayer.cpp" "$(BUILD_DIR)/dispatcher.o" $(SUBLAYER_SRCS) \
		-framework Foundation -framework Metal -o "$@"
	$(WRITE_REPO_REV)

$(BUILD_DIR)/test_real: $(TEST_DIR)/test_real.cpp $(SWEEP_HDRS) $(TEST_DIR)/real_sweep.h $(BUILD_DIR)/dispatcher.o $(SUBLAYER_SRCS) $(QWEN4_METAL_DIR)/expert_single.cpp $(METAL_HDRS) $(call REV_FORCE_IF_STALE,$(BUILD_DIR)/test_real) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_real.cpp" "$(BUILD_DIR)/dispatcher.o" $(SUBLAYER_SRCS) \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" -framework Foundation -framework Metal -o "$@"
	$(WRITE_REPO_REV)

# Host tool: reads index data and row records only, no Metal.
$(BUILD_DIR)/stage_scan: $(TEST_DIR)/stage_scan.cpp $(HOST_SRCS) $(COMMON_HDRS) $(call REV_FORCE_IF_STALE,$(BUILD_DIR)/stage_scan) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' "$(TEST_DIR)/stage_scan.cpp" $(HOST_SRCS) -o "$@"
	$(WRITE_REPO_REV)

# The benchmark is Objective-C++ by name only: all Metal use goes through dispatcher.o.
$(BUILD_DIR)/phase2_bench: $(BENCH_SRC) $(BUILD_DIR)/dispatcher.o validate.cpp reference.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp $(METAL_HDRS) $(call REV_FORCE_IF_STALE,$(BUILD_DIR)/phase2_bench) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -I"$(TEST_DIR)" -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(BENCH_SRC)" "$(BUILD_DIR)/dispatcher.o" validate.cpp reference.cpp \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" \
		"$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"
	$(WRITE_REPO_REV)

test-host: $(BUILD_DIR)/test_host
	"$(BUILD_DIR)/test_host"

test-sanitize: $(BUILD_DIR)/san/test_host
	$(SAN_ENV) "$(BUILD_DIR)/san/test_host"

test-metal: $(BUILD_DIR)/test_metal $(BUILD_DIR)/test_routed $(BUILD_DIR)/test_sublayer $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_metal" \
		--kernels "$(COMPUTE_KERNELS)" \
		--phase0-kernels "$(PHASE0_KERNELS)" \
		--json "$(BUILD_DIR)/phase2-metal-synthetic.json" \
		--runs-dir "$(BUILD_DIR)/runs"
	"$(BUILD_DIR)/test_routed" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(BUILD_DIR)/phase2-metal-routed.json" \
		--runs-dir "$(BUILD_DIR)/runs"
	"$(BUILD_DIR)/test_sublayer" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(BUILD_DIR)/phase2-metal-sublayer.json" \
		--runs-dir "$(BUILD_DIR)/runs"

# The routed half of test-metal on its own.
test-routed: $(BUILD_DIR)/test_routed $(COMPUTE_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_routed" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(BUILD_DIR)/phase2-metal-routed.json" \
		--runs-dir "$(BUILD_DIR)/runs"

# The sublayer part of test-metal on its own.
test-sublayer: $(BUILD_DIR)/test_sublayer $(COMPUTE_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_sublayer" \
		--kernels "$(COMPUTE_KERNELS)" \
		--seed "$(SEED)" \
		--json "$(BUILD_DIR)/phase2-metal-sublayer.json" \
		--runs-dir "$(BUILD_DIR)/runs"

test-real: $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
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
		--json "$(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-real-$(MODE)$(FULL_SUFFIX).json)" \
		--runs-dir "$(BUILD_DIR)/runs"

# The smoke run of the pinned checkpoint for each seed of the Phase 2.6 plan. Every seed keeps
# its own latest report.
SMOKE_SEEDS ?= 1 2 42
test-real-smoke: $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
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

# Exception words per SIMD-group over every expert projection of the store, checked against the
# planning scan of the pinned checkpoint (pass --no-expect by hand for another store).
stage-scan: $(BUILD_DIR)/stage_scan | $(BUILD_DIR)/runs
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/stage_scan" \
		--ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) \
		--f11res $(call quote,$(F11RES_DIR)) \
		--json "$(BUILD_DIR)/phase2-stage-scan.json" \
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
		--json "$(BUILD_DIR)/phase2-bench-run$(RUN).json" \
		--runs-dir "$(BUILD_DIR)/runs"

# Runs that must fail, and must say so in a report that parses. None of them gets as far as
# opening a checkpoint, so no CKPT is needed. Each case starts from a planted "passed" report to
# show that a failed run replaces it.
NEG_DIR := $(BUILD_DIR)/negative
NEG_RUN = "$(BUILD_DIR)/test_real" --ckpt "$(NEG_DIR)/no-ckpt" --f11 "$(NEG_DIR)/no-ckpt.f11" \
	--f11res "$(NEG_DIR)/no-ckpt.f11res" --runs-dir "$(NEG_DIR)/runs"
NEG_CHECK = python3 "$(TEST_DIR)/check_failure_report.py" --forbid "$(NEG_DIR)"

test-real-negative: $(BUILD_DIR)/test_real $(COMPUTE_KERNELS) $(PHASE0_KERNELS)
	@rm -rf "$(NEG_DIR)" && mkdir -p "$(NEG_DIR)"
	@: > "$(NEG_DIR)/empty.metal"
	@for c in missing-kernels empty-phase0 no-phase0 no-checkpoint bad-mode bad-part full-no-checkpoint; do \
		printf '{"status": "passed", "passed": true}\n' > "$(NEG_DIR)/$$c.json"; done
	@echo "negative: missing kernel file"
	@! $(NEG_RUN) --kernels "$(NEG_DIR)/missing.metal" --phase0-kernels "$(PHASE0_KERNELS)" \
		--json "$(NEG_DIR)/missing-kernels.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/missing-kernels.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage dispatcher_create --field kernels_path
	@echo "negative: empty Phase 0 kernel file"
	@! $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(NEG_DIR)/empty.metal" \
		--json "$(NEG_DIR)/empty-phase0.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/empty-phase0.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage dispatcher_create --field phase0_kernels_path
	@echo "negative: no Phase 0 kernels"
	@! $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "" \
		--json "$(NEG_DIR)/no-phase0.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/no-phase0.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage phase0_controls --field phase0_kernels_path
	@echo "negative: checkpoint cannot be opened"
	@! $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(PHASE0_KERNELS)" \
		--json "$(NEG_DIR)/no-checkpoint.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/no-checkpoint.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage weight_store_open
	@echo "negative: unknown mode"
	@! $(NEG_RUN) --kernels "$(COMPUTE_KERNELS)" --phase0-kernels "$(PHASE0_KERNELS)" --mode no-such-mode \
		--json "$(NEG_DIR)/bad-mode.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-mode.json" --runs-dir "$(NEG_DIR)/runs" \
		--stage mode --field mode
	@echo "negative: unknown part of a full run"
	@! $(NEG_RUN) --mode full --part no-such-part --json "$(NEG_DIR)/bad-part.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/bad-part.json" --runs-dir "$(NEG_DIR)/runs" --stage part --field part --part no-such-part
	@echo "negative: full run without checkpoint"
	@! $(NEG_RUN) --mode full --part projections --json "$(NEG_DIR)/full-no-checkpoint.json" 2>/dev/null
	@$(NEG_CHECK) --json "$(NEG_DIR)/full-no-checkpoint.json" --runs-dir "$(NEG_DIR)/runs" --stage weight_store_open --part projections
	@echo "test-real-negative: PASS (7 failing runs, each left a parseable failed report)"

clean:
	rm -rf "$(BUILD_DIR)"
