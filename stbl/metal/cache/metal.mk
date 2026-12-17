# The Metal side of the expert cache (Apple silicon): the device test of streamed slots.
# `make -C stbl/metal/cache test-metal CKPT=...` forwards here.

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

STREAM_SRCS := expert_cache.cpp slot_table.cpp eviction.cpp posix_files.cpp \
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

.PHONY: all build test-metal check clean

all: build

$(BUILD_DIR):
	@mkdir -p "$@"

$(BUILD_DIR)/stream_dispatcher.o: $(COMPUTE_DIR)/dispatcher.mm $(STREAM_HDRS) metal.mk | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c "$(COMPUTE_DIR)/dispatcher.mm" -o "$@"

$(BUILD_DIR)/test_stream: $(TEST_CACHE_DIR)/test_stream.cpp $(STREAM_SRCS) $(STREAM_HDRS) $(BUILD_DIR)/stream_dispatcher.o metal.mk | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(TEST_CACHE_DIR)/test_stream.cpp" "$(BUILD_DIR)/stream_dispatcher.o" $(STREAM_SRCS) \
		-framework Foundation -framework Metal -o "$@"

build: $(BUILD_DIR)/test_stream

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

clean:
	rm -f "$(BUILD_DIR)/stream_dispatcher.o" "$(BUILD_DIR)/test_stream" "$(BUILD_DIR)/phase3-stream.json"
