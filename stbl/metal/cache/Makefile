STBL_DIR := ../..
BUILD_DIR := ../../build/metal/cache
TEST_DIR := ../../../tests/metal/cache

CXX ?= clang++
ARCH_CRC := $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc)

CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra $(ARCH_CRC) -I$(STBL_DIR)
SAN_CXXFLAGS := -O1 -g -fno-omit-frame-pointer -std=c++17 -pthread -Wall -Wextra \
	-fsanitize=address,undefined -fno-sanitize-recover=all $(ARCH_CRC) -I$(STBL_DIR)

SAN_ENV := ASAN_OPTIONS=halt_on_error=1:strict_string_checks=1 \
	UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

TRACE_SRCS := route_trace.cpp guess_log.cpp synth_trace.cpp trace_stats.cpp
TRACE_HDRS := route_trace.h guess_log.h synth_trace.h trace_stats.h $(STBL_DIR)/core/crc32c.h
# Every product lists this file, so a change to a flag or a recipe rebuilds it.
DEPS := $(TRACE_SRCS) $(TRACE_HDRS) Makefile

.PHONY: all tools test-host test-sanitize clean

all: tools

$(BUILD_DIR) $(BUILD_DIR)/san $(BUILD_DIR)/tmp:
	@mkdir -p "$@"

$(BUILD_DIR)/trace_tool: trace_tool.cpp $(DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) trace_tool.cpp $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/test_trace: $(TEST_DIR)/test_trace.cpp $(DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) "$(TEST_DIR)/test_trace.cpp" $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/san/trace_tool: trace_tool.cpp $(DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) trace_tool.cpp $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/san/test_trace: $(TEST_DIR)/test_trace.cpp $(DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_trace.cpp" $(TRACE_SRCS) -o "$@"

tools: $(BUILD_DIR)/trace_tool

# The unit tests, then the command line: a synthetic trace made, checked and summarized, and the
# exit status of a refusal (1) and of bad usage (2).
define RUN_TESTS
	"$(1)/test_trace" --tmp "$(BUILD_DIR)/tmp"
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/cli.trace" --shape 4,32,4 --prefill 3 --decode 50 --seed 3
	"$(1)/trace_tool" check --trace "$(BUILD_DIR)/tmp/cli.trace"
	"$(1)/trace_tool" stats --trace "$(BUILD_DIR)/tmp/cli.trace" --json "$(BUILD_DIR)/tmp/cli-stats.json"
	python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); assert r["trace"]["synthetic"] and r["accesses"] == 50 * 4 * 4, r' \
		"$(BUILD_DIR)/tmp/cli-stats.json"
	"$(1)/trace_tool" check --trace "$(BUILD_DIR)/tmp/missing.trace" 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/bad.trace" --reuse 2 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/bad.trace" --shape 1024,65535,65535 --decode 16777216 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/bad.trace" --decode x 2>/dev/null; test $$? -eq 2
	"$(1)/trace_tool" bogus 2>/dev/null; test $$? -eq 2
	@echo "trace tests passed ($(1))"
endef

test-host: $(BUILD_DIR)/test_trace $(BUILD_DIR)/trace_tool | $(BUILD_DIR)/tmp
	$(call RUN_TESTS,$(BUILD_DIR))

test-sanitize: $(BUILD_DIR)/san/test_trace $(BUILD_DIR)/san/trace_tool | $(BUILD_DIR)/tmp
	$(SAN_ENV) $(MAKE) --no-print-directory san-run

.PHONY: san-run
san-run:
	$(call RUN_TESTS,$(BUILD_DIR)/san)

clean:
	rm -rf "$(BUILD_DIR)"
