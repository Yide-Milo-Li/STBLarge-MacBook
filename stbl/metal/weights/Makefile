STBL_DIR := ../..
BUILD_DIR := ../../build/metal/weights
TEST_DIR := ../../metal/tests/weights
CONTROL_KERNELS := ../../metal/tests/control_kernels.metal

CXX ?= clang++
ARCH_CRC := $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc)

CONV_CXXFLAGS := -O2 -std=c++17 -pthread $(ARCH_CRC) -I$(STBL_DIR)
CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra $(ARCH_CRC) -I$(STBL_DIR) -I.
SAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -std=c++17 -pthread -Wall -Wextra \
	-fsanitize=address,undefined -fno-sanitize-recover=all $(ARCH_CRC) -I$(STBL_DIR) -I.

SAN_ENV := ASAN_OPTIONS=halt_on_error=1:strict_string_checks=1 \
	UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

MODE ?= sample
UNCACHED ?= 0
SEED ?= 1
SPEC ?= production
TAG ?= unknown
GROUP ?= 32
THREADS ?= $(shell python3 -c 'import os; print(os.cpu_count() or 8)')
MIN_FREE_GB ?= 100
VERIFY_MODE ?= auto
JSON ?=
CONVERTER_REVISION := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)
VERIFY_FLAGS := -DSTBL_CONVERTER_REVISION='"$(CONVERTER_REVISION)"'

quote = '$(subst ','"'"',$(1))'
CKPT_CLEAN = $(shell printf '%s' $(call quote,$(CKPT)) | sed 's:/*$$::')
F11_DIR ?= $(CKPT_CLEAN).f11
F11RES_DIR ?= $(CKPT_CLEAN).f11res
REPORT_ARG = $(if $(JSON),--json $(call quote,$(JSON)))

.PHONY: all host-tools verify-tool test test-qwen-shapes test-sanitize test-metal test-metal-real preflight convert verify clean

all: host-tools verify-tool

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

$(BUILD_DIR)/san:
	@mkdir -p "$(BUILD_DIR)/san"

$(BUILD_DIR)/f12conv: $(STBL_DIR)/f12conv.cpp $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/convert_common.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/f12_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)
	$(CXX) $(CONV_CXXFLAGS) "$(STBL_DIR)/f12conv.cpp" "$(STBL_DIR)/safetensors.cpp" -o "$@"

$(BUILD_DIR)/f12resconv: $(STBL_DIR)/f12resconv.cpp $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/convert_common.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/wv12_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)
	$(CXX) $(CONV_CXXFLAGS) "$(STBL_DIR)/f12resconv.cpp" "$(STBL_DIR)/safetensors.cpp" -o "$@"

host-tools: $(BUILD_DIR)/f12conv $(BUILD_DIR)/f12resconv

$(BUILD_DIR)/verify: catalog.cpp catalog.h store.cpp store.h verify.cpp $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(VERIFY_FLAGS) catalog.cpp store.cpp verify.cpp "$(STBL_DIR)/safetensors.cpp" -o "$@"

verify-tool: $(BUILD_DIR)/verify

$(BUILD_DIR)/test_codec: $(TEST_DIR)/test_codec.cpp $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) "$(TEST_DIR)/test_codec.cpp" -o "$@"

$(BUILD_DIR)/test_unit: $(TEST_DIR)/test_unit.cpp catalog.cpp catalog.h store.cpp store.h $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) "$(TEST_DIR)/test_unit.cpp" catalog.cpp store.cpp "$(STBL_DIR)/safetensors.cpp" -o "$@"

$(BUILD_DIR)/san/test_codec: $(TEST_DIR)/test_codec.cpp $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_codec.cpp" -o "$@"

$(BUILD_DIR)/san/test_unit: $(TEST_DIR)/test_unit.cpp catalog.cpp catalog.h store.cpp store.h $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_unit.cpp" catalog.cpp store.cpp "$(STBL_DIR)/safetensors.cpp" -o "$@"

$(BUILD_DIR)/san/verify: catalog.cpp catalog.h store.cpp store.h verify.cpp $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) $(VERIFY_FLAGS) catalog.cpp store.cpp verify.cpp "$(STBL_DIR)/safetensors.cpp" -o "$@"

test: host-tools verify-tool $(BUILD_DIR)/test_codec $(BUILD_DIR)/test_unit
	"$(BUILD_DIR)/test_codec"
	"$(BUILD_DIR)/test_unit"
	python3 "$(TEST_DIR)/test_store.py" --build-dir "$(BUILD_DIR)" --suite small
	python3 "$(TEST_DIR)/test_recovery.py" --build-dir "$(BUILD_DIR)"
	python3 "$(TEST_DIR)/test_corruption.py" --build-dir "$(BUILD_DIR)"

test-qwen-shapes: host-tools verify-tool
	python3 "$(TEST_DIR)/test_store.py" --build-dir "$(BUILD_DIR)" --suite qwen-shapes

test-sanitize: host-tools $(BUILD_DIR)/san/test_codec $(BUILD_DIR)/san/test_unit $(BUILD_DIR)/san/verify
	$(SAN_ENV) "$(BUILD_DIR)/san/test_codec"
	$(SAN_ENV) "$(BUILD_DIR)/san/test_unit"
	$(SAN_ENV) python3 "$(TEST_DIR)/test_corruption.py" --build-dir "$(BUILD_DIR)" --verify-bin "$(BUILD_DIR)/san/verify"

$(BUILD_DIR)/test_metal: $(TEST_DIR)/test_metal.mm catalog.cpp catalog.h store.cpp store.h $(STBL_DIR)/safetensors.cpp $(STBL_DIR)/safetensors.h $(STBL_DIR)/core/f11_format.h $(STBL_DIR)/core/crc32c.h $(STBL_DIR)/core/content_id.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fobjc-arc "$(TEST_DIR)/test_metal.mm" catalog.cpp store.cpp "$(STBL_DIR)/safetensors.cpp" -framework Foundation -framework Metal -o "$@"

METAL_ARGS = --build-dir "$(BUILD_DIR)" --kernels "$(CONTROL_KERNELS)"
METAL_TEST = python3 -B "$(TEST_DIR)/test_metal.py" $(METAL_ARGS)

# The runner records missing or unreadable runtime kernel sources as failed runs.
test-metal: host-tools $(BUILD_DIR)/test_metal
	$(METAL_TEST)
	python3 -B "$(TEST_DIR)/test_metal_checks.py" $(METAL_ARGS)

test-metal-real: verify-tool $(BUILD_DIR)/test_metal
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	$(METAL_TEST) --ckpt $(call quote,$(CKPT_CLEAN)) --f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR))

preflight: verify-tool
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	"$(BUILD_DIR)/verify" --ckpt $(call quote,$(CKPT)) --no-f11 --no-f11res --mode preflight --spec "$(SPEC)" $(REPORT_ARG)

convert: host-tools verify-tool
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	python3 convert.py --build-dir "$(BUILD_DIR)" --ckpt $(call quote,$(CKPT)) --spec "$(SPEC)" \
		--out-f11 $(call quote,$(F11_DIR)) --out-f11res $(call quote,$(F11RES_DIR)) \
		--tag $(call quote,$(TAG)) --group $(call quote,$(GROUP)) --threads $(call quote,$(THREADS)) \
		--min-free-gb $(call quote,$(MIN_FREE_GB)) --verify-mode $(call quote,$(VERIFY_MODE))

verify: verify-tool
	@test -n $(call quote,$(CKPT)) || (echo "CKPT is required" >&2; exit 2)
	@case $(call quote,$(UNCACHED)) in 0|1) ;; *) echo "UNCACHED must be 0 or 1" >&2; exit 2;; esac
	"$(BUILD_DIR)/verify" --ckpt $(call quote,$(CKPT)) --f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--mode "$(MODE)" --seed "$(SEED)" --spec "$(SPEC)" $(if $(filter 1,$(UNCACHED)),--uncached) $(REPORT_ARG)

clean:
	rm -rf "$(BUILD_DIR)"
