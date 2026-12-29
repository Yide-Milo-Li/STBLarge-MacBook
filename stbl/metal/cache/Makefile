STBL_DIR := ../..
BUILD_DIR := ../../build/metal/cache
TEST_DIR := ../../metal/tests/cache

CXX ?= clang++
ARCH_CRC := $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc)

CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra $(ARCH_CRC) -I$(STBL_DIR)
SAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -std=c++17 -pthread -Wall -Wextra \
	-fsanitize=address,undefined -fno-sanitize-recover=all $(ARCH_CRC) -I$(STBL_DIR)

TSAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -std=c++17 -pthread -Wall -Wextra \
	-fsanitize=thread $(ARCH_CRC) -I$(STBL_DIR)

SAN_ENV := ASAN_OPTIONS=halt_on_error=1:strict_string_checks=1 \
	UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
TSAN_ENV := TSAN_OPTIONS=halt_on_error=1
# GCC's thread sanitizer cannot place its shadow memory under the address randomization of recent
# Linux kernels (it stops with "unexpected memory mapping"), so the run turns randomization off there.
TSAN_RUN := $(if $(filter Linux,$(shell uname -s)),setarch $(shell uname -m) -R)

CACHE_SRCS := expert_cache.cpp slot_table.cpp eviction.cpp posix_files.cpp fault_source.cpp
# Every product lists this file, so a change to a flag or a recipe rebuilds it.
CACHE_DEPS := $(CACHE_SRCS) $(wildcard *.h) $(STBL_DIR)/core/crc32c.h Makefile
CACHE_TEST_SRCS := "$(TEST_DIR)/test_cache.cpp" $(CACHE_SRCS)
RETENTION_SRCS := $(TEST_DIR)/test_prefill_retention.cpp expert_cache.cpp slot_table.cpp eviction.cpp
MODEL := $(STBL_DIR)/models/qwen4_moe/metal
RETENTION_DEPS := $(RETENTION_SRCS) $(CACHE_DEPS) $(MODEL)/reference/prefill.h $(STBL_DIR)/safetensors.h \
	$(wildcard $(MODEL)/*.h ../compute/*.h ../weights/*.h)

.PHONY: all test-host test-sanitize san-run tsan-run test-metal clean

all: $(BUILD_DIR)/test_cache

$(BUILD_DIR) $(BUILD_DIR)/san $(BUILD_DIR)/tsan $(BUILD_DIR)/tmp:
	@mkdir -p "$@"

$(BUILD_DIR)/test_cache: $(TEST_DIR)/test_cache.cpp $(CACHE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CACHE_TEST_SRCS) -o "$@"

$(BUILD_DIR)/san/test_cache: $(TEST_DIR)/test_cache.cpp $(CACHE_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) $(CACHE_TEST_SRCS) -o "$@"

$(BUILD_DIR)/tsan/test_cache: $(TEST_DIR)/test_cache.cpp $(CACHE_DEPS) | $(BUILD_DIR)/tsan
	$(CXX) $(TSAN_CXXFLAGS) $(CACHE_TEST_SRCS) -o "$@"

$(BUILD_DIR)/test_prefill_retention: $(RETENTION_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(RETENTION_SRCS) -o "$@"

$(BUILD_DIR)/san/test_prefill_retention: $(RETENTION_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) $(RETENTION_SRCS) -o "$@"

$(BUILD_DIR)/tsan/test_prefill_retention: $(RETENTION_DEPS) | $(BUILD_DIR)/tsan
	$(CXX) $(TSAN_CXXFLAGS) $(RETENTION_SRCS) -o "$@"

# The expert cache's unit tests, with the directory its real-file test writes to. The second
# argument, if any, is a command to run the test under.
define RUN_CACHE_TESTS
	$(2) "$(1)/test_cache" --tmp "$(BUILD_DIR)/tmp"
	$(2) "$(1)/test_prefill_retention"
endef

test-host: $(BUILD_DIR)/test_cache $(BUILD_DIR)/test_prefill_retention | $(BUILD_DIR)/tmp
	$(call RUN_CACHE_TESTS,$(BUILD_DIR))

# The address and undefined-behavior build, then the thread build.
test-sanitize: $(BUILD_DIR)/san/test_cache $(BUILD_DIR)/tsan/test_cache $(BUILD_DIR)/san/test_prefill_retention \
		$(BUILD_DIR)/tsan/test_prefill_retention | $(BUILD_DIR)/tmp
	$(SAN_ENV) $(MAKE) --no-print-directory san-run
	$(TSAN_ENV) $(MAKE) --no-print-directory tsan-run

san-run:
	$(call RUN_CACHE_TESTS,$(BUILD_DIR)/san)

tsan-run:
	$(call RUN_CACHE_TESTS,$(BUILD_DIR)/tsan,$(TSAN_RUN))

# The device test of streamed slots (Apple silicon, Metal) lives in metal.mk: real experts go
# through a cache of two route sets and every routed result is compared with directly loaded
# slots. SEED, PAIRS, CHECKS and SPEC given on the command line reach it.
test-metal:
	$(MAKE) -f metal.mk test-metal CKPT="$(CKPT)"

clean:
	rm -rf "$(BUILD_DIR)"
