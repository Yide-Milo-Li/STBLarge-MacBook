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
SEED ?= 1
JSON ?=
REPO_REV := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)

quote = '$(subst ','"'"',$(1))'
CKPT_CLEAN = $(shell printf '%s' $(call quote,$(CKPT)) | sed 's:/*$$::')
F11_DIR ?= $(CKPT_CLEAN).f11
F11RES_DIR ?= $(CKPT_CLEAN).f11res

COMMON_HDRS := types.h validate.h reference.h $(STBL_DIR)/core/f11_format.h $(WEIGHTS_DIR)/store.h $(WEIGHTS_DIR)/catalog.h
METAL_HDRS := $(COMMON_HDRS) dispatcher.h $(QWEN4_METAL_DIR)/expert_single.h

.PHONY: all test-host test-sanitize test-metal test-real clean

all: $(BUILD_DIR)/test_host $(BUILD_DIR)/test_metal $(BUILD_DIR)/test_real

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

$(BUILD_DIR)/san:
	@mkdir -p "$(BUILD_DIR)/san"

$(BUILD_DIR)/runs:
	@mkdir -p "$(BUILD_DIR)/runs"

# Pure C++17 host tests (independent of Metal and Foundation).
$(BUILD_DIR)/test_host: $(TEST_DIR)/test_host.cpp validate.cpp reference.cpp $(COMMON_HDRS) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) "$(TEST_DIR)/test_host.cpp" validate.cpp reference.cpp -o "$@"

$(BUILD_DIR)/san/test_host: $(TEST_DIR)/test_host.cpp validate.cpp reference.cpp $(COMMON_HDRS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_host.cpp" validate.cpp reference.cpp -o "$@"

$(BUILD_DIR)/dispatcher.o: dispatcher.mm dispatcher.h types.h validate.h $(STBL_DIR)/core/f11_format.h | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c dispatcher.mm -o "$@"

$(BUILD_DIR)/test_metal: $(TEST_DIR)/test_metal.cpp $(BUILD_DIR)/dispatcher.o validate.cpp reference.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp $(METAL_HDRS) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_metal.cpp" "$(BUILD_DIR)/dispatcher.o" validate.cpp reference.cpp \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" \
		"$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"

$(BUILD_DIR)/test_real: $(TEST_DIR)/test_real.cpp $(BUILD_DIR)/dispatcher.o validate.cpp reference.cpp $(QWEN4_METAL_DIR)/expert_single.cpp $(WEIGHTS_DIR)/store.cpp $(WEIGHTS_DIR)/catalog.cpp $(STBL_DIR)/safetensors.cpp $(METAL_HDRS) | $(BUILD_DIR)
	$(CXX) $(REF_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_DIR)/test_real.cpp" "$(BUILD_DIR)/dispatcher.o" validate.cpp reference.cpp \
		"$(QWEN4_METAL_DIR)/expert_single.cpp" "$(WEIGHTS_DIR)/store.cpp" "$(WEIGHTS_DIR)/catalog.cpp" \
		"$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"

test-host: $(BUILD_DIR)/test_host
	"$(BUILD_DIR)/test_host"

test-sanitize: $(BUILD_DIR)/san/test_host
	$(SAN_ENV) "$(BUILD_DIR)/san/test_host"

test-metal: $(BUILD_DIR)/test_metal $(COMPUTE_KERNELS) $(PHASE0_KERNELS) | $(BUILD_DIR)/runs
	"$(BUILD_DIR)/test_metal" \
		--kernels "$(COMPUTE_KERNELS)" \
		--phase0-kernels "$(PHASE0_KERNELS)" \
		--json "$(BUILD_DIR)/phase2-metal-synthetic.json" \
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
		--seed "$(SEED)" \
		--json "$(if $(JSON),$(JSON),$(BUILD_DIR)/phase2-real-$(MODE).json)" \
		--runs-dir "$(BUILD_DIR)/runs"

clean:
	rm -rf "$(BUILD_DIR)"
