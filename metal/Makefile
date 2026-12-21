CXX ?= clang++
CXXFLAGS := -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I../stbl
LDFLAGS := -framework Metal -framework Foundation -pthread

TARGET := build/phase0_bench
SRCS := bench/phase0_bench.mm
HDRS := ../stbl/metal/compute/benchmark_lock.h ../stbl/core/f11_format.h bench/phase0_budget.h bench/phase0_run_files.h bench/phase0_gemv_probe.h

# The files and the budget of a run are plain C++, so their test builds without Metal.
HOST_TEST := build/test_phase0_host
HOST_TEST_SRC := ../tests/metal/bench/test_phase0_host.cpp
HOST_CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra -Ibench

# Every run writes a new file here. The directory is outside build/, so `make clean` keeps the runs.
RUNS_DIR ?= runs
# The archived baseline. A run never writes it; test-runs checks that.
TRACKED := ../docs/metal/phase0-m5pro-results.json

.PHONY: all run session test-host test-session test-runs clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS) bench/phase0_kernels.metal bench/phase0_probe_kernels.metal Makefile
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

run: $(TARGET)
	./$(TARGET) --io-file-gb 8 --out-dir "$(RUNS_DIR)"

# What a machine contributes to a comparison between machines: every configuration three times,
# with a manifest and a summary, in a new directory under $(RUNS_DIR). About 15 minutes; needs the
# machine to itself and a checkout without local changes. SESSION_ARGS adds options, for instance
# SESSION_ARGS='--ckpt /path/to/checkpoint' to run the dispatcher's kernels too.
SESSION_ARGS ?=
session: $(TARGET)
	python3 ../tests/metal/bench/run_phase0_session.py --bench ./$(TARGET) --out-dir "$(RUNS_DIR)" \
		--cxx="$(CXX)" --cxxflags="$(CXXFLAGS)" --ldflags="$(LDFLAGS)" $(SESSION_ARGS)

$(HOST_TEST): $(HOST_TEST_SRC) bench/phase0_budget.h bench/phase0_run_files.h Makefile
	@mkdir -p build
	$(CXX) $(HOST_CXXFLAGS) $(HOST_TEST_SRC) -o $@

test-host: $(HOST_TEST)
	@mkdir -p build/tmp
	./$(HOST_TEST) --tmp build/tmp

# The session tooling against a stand-in benchmark. Needs Python and git, no Metal.
test-session:
	python3 ../tests/metal/bench/test_phase0_session.py

# Needs Metal: runs the benchmark itself, twice by default, into a failure and into Ctrl-C.
test-runs: $(TARGET)
	python3 ../tests/metal/bench/run_phase0_runs.py --bench ./$(TARGET) --tracked $(TRACKED)

clean:
	rm -rf build
