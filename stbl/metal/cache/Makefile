STBL_DIR := ../..
BUILD_DIR := ../../build/metal/cache
TEST_DIR := ../../../tests/metal/cache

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

TRACE_SRCS := route_trace.cpp guess_log.cpp synth_trace.cpp trace_stats.cpp
TRACE_HDRS := route_trace.h guess_log.h synth_trace.h trace_stats.h json_string.h $(STBL_DIR)/core/crc32c.h
# Every product lists this file, so a change to a flag or a recipe rebuilds it.
DEPS := $(TRACE_SRCS) $(TRACE_HDRS) Makefile
SIM_SRCS := cache_sim.cpp
SIM_DEPS := $(DEPS) $(SIM_SRCS) cache_sim.h draft_trace.h
# The expert cache. Its test replays traces against the simulator, so it builds on both.
CACHE_SRCS := expert_cache.cpp slot_table.cpp eviction.cpp posix_files.cpp fault_source.cpp
CACHE_DEPS := $(SIM_DEPS) $(CACHE_SRCS) expert_cache.h slot_crc.h slot_table.h eviction.h posix_files.h fault_source.h
CACHE_TEST_SRCS := "$(TEST_DIR)/test_cache.cpp" $(CACHE_SRCS) $(SIM_SRCS) $(TRACE_SRCS)

.PHONY: all tools test-host test-sanitize probe check-probe test-metal bench-grouped replay check-replay synth-trace \
	test-faults test-pressure archive check-phase3 sim-candidates check-sim-candidates clean

all: tools

$(BUILD_DIR) $(BUILD_DIR)/san $(BUILD_DIR)/tsan $(BUILD_DIR)/tmp:
	@mkdir -p "$@"

$(BUILD_DIR)/trace_tool: trace_tool.cpp $(DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) trace_tool.cpp $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/test_trace: $(TEST_DIR)/test_trace.cpp $(DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) "$(TEST_DIR)/test_trace.cpp" $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/san/trace_tool: trace_tool.cpp $(DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) trace_tool.cpp $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/san/test_trace: $(TEST_DIR)/test_trace.cpp $(DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_trace.cpp" $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/cache_sim: cache_sim_tool.cpp $(SIM_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) cache_sim_tool.cpp $(SIM_SRCS) $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/test_sim: $(TEST_DIR)/test_sim.cpp $(SIM_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) "$(TEST_DIR)/test_sim.cpp" $(SIM_SRCS) $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/san/cache_sim: cache_sim_tool.cpp $(SIM_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) cache_sim_tool.cpp $(SIM_SRCS) $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/san/test_sim: $(TEST_DIR)/test_sim.cpp $(SIM_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) "$(TEST_DIR)/test_sim.cpp" $(SIM_SRCS) $(TRACE_SRCS) -o "$@"

$(BUILD_DIR)/test_cache: $(TEST_DIR)/test_cache.cpp $(CACHE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CACHE_TEST_SRCS) -o "$@"

$(BUILD_DIR)/san/test_cache: $(TEST_DIR)/test_cache.cpp $(CACHE_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) $(CACHE_TEST_SRCS) -o "$@"

$(BUILD_DIR)/tsan/test_cache: $(TEST_DIR)/test_cache.cpp $(CACHE_DEPS) | $(BUILD_DIR)/tsan
	$(CXX) $(TSAN_CXXFLAGS) $(CACHE_TEST_SRCS) -o "$@"

tools: $(BUILD_DIR)/trace_tool $(BUILD_DIR)/cache_sim

# Standalone Qwen4 layer-wise replay. The engine and the generic simulator
# have no dependency on the model's prefill scheduler.
REPLAY_MODEL := $(STBL_DIR)/models/qwen4_moe/metal
REPLAY_SRCS := $(REPLAY_MODEL)/reference/cache_replay.cpp route_trace.cpp
REPLAY_DEPS := $(REPLAY_SRCS) $(REPLAY_MODEL)/reference/prefill.h $(wildcard $(REPLAY_MODEL)/*.h \
	*.h ../compute/*.h ../weights/*.h $(STBL_DIR)/core/*.h $(STBL_DIR)/*.h) Makefile

.PHONY: cache-replay test-cache-replay test-cache-replay-sanitize
cache-replay: $(BUILD_DIR)/cache_replay

$(BUILD_DIR)/cache_replay: $(REPLAY_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(REPLAY_SRCS) -o "$@"

$(BUILD_DIR)/san/cache_replay: $(REPLAY_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) $(REPLAY_SRCS) -o "$@"

test-cache-replay: $(BUILD_DIR)/cache_replay $(BUILD_DIR)/trace_tool
	python3 -B "$(TEST_DIR)/test_cache_replay.py" "$<" "$(BUILD_DIR)/trace_tool"

test-cache-replay-sanitize: $(BUILD_DIR)/san/cache_replay $(BUILD_DIR)/trace_tool
	$(SAN_ENV) python3 -B "$(TEST_DIR)/test_cache_replay.py" "$<" "$(BUILD_DIR)/trace_tool"

# The unit tests, then the command line: a synthetic trace made, checked and summarized, and the
# exit status of a refusal (1) and of bad usage (2).
define RUN_TESTS
	"$(1)/test_trace" --tmp "$(BUILD_DIR)/tmp"
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/cli.trace" --shape 4,32,4 --prefill 3 --decode 50 --seed 3
	"$(1)/trace_tool" check --trace "$(BUILD_DIR)/tmp/cli.trace"
	"$(1)/trace_tool" stats --trace "$(BUILD_DIR)/tmp/cli.trace" --json "$(BUILD_DIR)/tmp/cli-stats.json"
	python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); assert r["trace"]["synthetic"] and r["accesses"] == 50 * 4 * 4, r' \
		"$(BUILD_DIR)/tmp/cli-stats.json"
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/cli-look.trace" --shape 4,32,4 --decode 50 --seed 3 --lookahead 0.6
	"$(1)/trace_tool" stats --trace "$(BUILD_DIR)/tmp/cli-look.trace" --json "$(BUILD_DIR)/tmp/cli-look-stats.json"
	python3 -c 'import json, sys; t = json.load(open(sys.argv[1]))["trace"]; assert t["synthetic"] and t["lookahead1"] and not t["lookahead2"], t' \
		"$(BUILD_DIR)/tmp/cli-look-stats.json"
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/cli-bad.trace" --lookahead 2 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" check --trace "$(BUILD_DIR)/tmp/missing.trace" 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/bad.trace" --reuse 2 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/bad.trace" --shape 1024,65535,65535 --decode 16777216 2>/dev/null; test $$? -eq 1
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/bad.trace" --decode x 2>/dev/null; test $$? -eq 2
	"$(1)/trace_tool" bogus 2>/dev/null; test $$? -eq 2
	@echo "trace tests passed ($(1))"
endef

# The simulator's unit tests, then its command line over a synthetic trace: a sweep whose report
# must not depend on the thread count and must add up, a single run that keeps its options, a
# sweep with the default matrix and warm-up over test_sim's look-ahead trace, a sweep that counts
# the prompt's records at another slot size, a run on a cut trace, a refusal (1) and bad usage (2).
# Last, the candidates script (sim_candidates.py) over three synthetic traces.
define RUN_SIM_TESTS
	"$(1)/test_sim" --tmp "$(BUILD_DIR)/tmp"
	printf 'STBLDRAFT1 2 4\nmain 0 1 2\nmtp 0 1\nmain 0 3 1\nmtp 0 1 2\nend 4\n' > "$(BUILD_DIR)/tmp/draft.trace"
	"$(1)/cache_sim" drafts --trace "$(BUILD_DIR)/tmp/draft.trace" --capacity 3 --json "$(BUILD_DIR)/tmp/draft.json"
	python3 -c 'import json; assert json.load(open("$(BUILD_DIR)/tmp/draft.json")) == dict(capacity=3,main_hits=1,main_misses=3,draft_hits=1,draft_misses=2)'
	set -e; for bad in 'mtp 1 0\nend 1\n' 'main 0 1 2\nmain 1 3\n' 'main 0 1 2\nmain 1 3\nend 1\n' 'main 0 1 2\nend 1\nmain 1 3\n' 'end 0\n'; do \
		printf "STBLDRAFT1 2 4\n$$bad" > "$(BUILD_DIR)/tmp/draft-bad.trace"; \
		if "$(1)/cache_sim" drafts --trace "$(BUILD_DIR)/tmp/draft-bad.trace" --capacity 3; then echo "accepted: $$bad" >&2; exit 1; else test $$? -eq 1; fi; \
	done
	"$(1)/trace_tool" synth --out "$(BUILD_DIR)/tmp/sim.trace" --shape 4,32,4 --prefill 3 --decode 120 --seed 5
	"$(1)/cache_sim" forwards --trace "$(BUILD_DIR)/tmp/sim.trace" --capacities 32,64,128 --json "$(BUILD_DIR)/tmp/forwards.json"
	python3 -c 'import json; r=json.load(open("$(BUILD_DIR)/tmp/forwards.json"))["runs"]; assert len(r)==24 and all(x["pairs"] == 1920 and x["misses"] <= x["unique"] <= x["pairs"] for x in r)'
	"$(1)/cache_sim" sweep --trace "$(BUILD_DIR)/tmp/sim.trace" --capacities 12,40,90,200 --warmup 20 --jobs 1 \
		--json "$(BUILD_DIR)/tmp/sweep1.json" >/dev/null
	"$(1)/cache_sim" sweep --trace "$(BUILD_DIR)/tmp/sim.trace" --capacities 12,40,90,200 --warmup 20 --jobs 4 \
		--json "$(BUILD_DIR)/tmp/sweep4.json"
	cmp "$(BUILD_DIR)/tmp/sweep1.json" "$(BUILD_DIR)/tmp/sweep4.json"
	python3 "$(TEST_DIR)/check_sim_report.py" "$(BUILD_DIR)/tmp/sweep1.json" 36
	"$(1)/cache_sim" sweep --trace "$(BUILD_DIR)/tmp/sim.trace" --capacities 12,40 --policies lru,tail --prefetch oracle \
		--warmup 20 --keep-wrong --evict-guesses --json "$(BUILD_DIR)/tmp/sweep-engine.json" >/dev/null
	python3 "$(TEST_DIR)/check_sim_report.py" "$(BUILD_DIR)/tmp/sweep-engine.json" 4
	python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))["runs"]; assert all(not x["demote_wrong"] and not x["hold_guesses"] for x in r), r' \
		"$(BUILD_DIR)/tmp/sweep-engine.json"
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --policy tail --prefetch oracle --warmup 20 \
		--tail 16,8,50,64,16 --keep-wrong --evict-guesses --json "$(BUILD_DIR)/tmp/run.json"
	python3 "$(TEST_DIR)/check_sim_report.py" "$(BUILD_DIR)/tmp/run.json" 1
	python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))["runs"][0]; p = r["tail"]; \
		assert (p["tail"], p["time_constant"], p["long_after"], p["long_tail"], p["long_time_constant"]) == (16, 8, 50, 64, 16) \
		and r["warmup_tokens"] == 20 and not r["demote_wrong"] and not r["hold_guesses"], r' "$(BUILD_DIR)/tmp/run.json"
	"$(1)/cache_sim" sweep --trace "$(BUILD_DIR)/tmp/sim-lookahead.trace" --policies lru,tail \
		--json "$(BUILD_DIR)/tmp/sweep-defaults.json" >/dev/null
	python3 "$(TEST_DIR)/check_sim_report.py" "$(BUILD_DIR)/tmp/sweep-defaults.json" 120 defaults
	"$(1)/cache_sim" sweep --trace "$(BUILD_DIR)/tmp/sim.trace" --capacities 12,40 --policies lru,belady --prefetch none,previous \
		--warmup 0 --prefill count --slot-bytes 6291456 --json "$(BUILD_DIR)/tmp/sweep-count.json" >/dev/null
	python3 "$(TEST_DIR)/check_sim_report.py" "$(BUILD_DIR)/tmp/sweep-count.json" 8
	python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))["runs"]; \
		assert all(x["prefill"] == "count" and x["tokens"] == 123 and x["slot_bytes"] == 6291456 for x in r), r' \
		"$(BUILD_DIR)/tmp/sweep-count.json"
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --warmup 20 --prefill warm --limit 50 \
		--json "$(BUILD_DIR)/tmp/run-warm.json"
	python3 "$(TEST_DIR)/check_sim_report.py" "$(BUILD_DIR)/tmp/run-warm.json" 1
	python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); t, x = r["trace"], r["runs"][0]; \
		assert (t["prefill_records"], t["decode_records"], x["prefill"], x["tokens"]) == (3, 50, "warm", 30), r' \
		"$(BUILD_DIR)/tmp/run-warm.json"
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --warmup 0 --limit 120 >/dev/null
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --warmup 0 --limit 121 2>/dev/null; test $$? -eq 1
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --limit 0 2>/dev/null; test $$? -eq 2
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --prefill all 2>/dev/null; test $$? -eq 2
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --slot-bytes 0 2>/dev/null; test $$? -eq 2
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 3 2>/dev/null; test $$? -eq 1
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --prefetch lookahead:4 2>/dev/null; test $$? -eq 1
	"$(1)/cache_sim" run --trace "$(BUILD_DIR)/tmp/sim.trace" --capacity 40 --prefetch lookahead 2>/dev/null; test $$? -eq 2
	"$(1)/cache_sim" sweep --trace "$(BUILD_DIR)/tmp/sim.trace" --policies fifo 2>/dev/null; test $$? -eq 2
	"$(1)/cache_sim" bogus 2>/dev/null; test $$? -eq 2
	python3 -B "$(TEST_DIR)/test_sim_candidates.py" --sim "$(1)/cache_sim" --trace-tool "$(1)/trace_tool" --tmp "$(BUILD_DIR)/tmp"
	@echo "cache simulator tests passed ($(1))"
endef

# The expert cache's unit tests, with the directory its real-file test writes to. The second
# argument, if any, is a command to run the test under.
define RUN_CACHE_TESTS
	$(2) "$(1)/test_cache" --tmp "$(BUILD_DIR)/tmp"
endef

test-host: $(BUILD_DIR)/test_trace $(BUILD_DIR)/trace_tool $(BUILD_DIR)/test_sim $(BUILD_DIR)/cache_sim \
		$(BUILD_DIR)/test_cache | $(BUILD_DIR)/tmp
	$(call RUN_TESTS,$(BUILD_DIR))
	$(call RUN_SIM_TESTS,$(BUILD_DIR))
	$(call RUN_CACHE_TESTS,$(BUILD_DIR))
	python3 -B "$(TEST_DIR)/test_grouped.py"
	python3 -B "$(TEST_DIR)/test_report_checkers.py"

# The address and undefined-behavior build of everything, then the thread build of the cache.
test-sanitize: $(BUILD_DIR)/san/test_trace $(BUILD_DIR)/san/trace_tool $(BUILD_DIR)/san/test_sim $(BUILD_DIR)/san/cache_sim \
		$(BUILD_DIR)/san/test_cache $(BUILD_DIR)/tsan/test_cache | $(BUILD_DIR)/tmp
	$(SAN_ENV) $(MAKE) --no-print-directory san-run
	$(TSAN_ENV) $(MAKE) --no-print-directory tsan-run

.PHONY: san-run tsan-run
san-run:
	$(call RUN_TESTS,$(BUILD_DIR)/san)
	$(call RUN_SIM_TESTS,$(BUILD_DIR)/san)
	$(call RUN_CACHE_TESTS,$(BUILD_DIR)/san)

tsan-run:
	$(call RUN_CACHE_TESTS,$(BUILD_DIR)/tsan,$(TSAN_RUN))

# The Phase 3.1 device probe (Apple silicon, Metal) lives in probe.mk. `probe` builds and runs it
# against CKPT and rewrites docs/metal/phase3-m5pro-probe.json; `check-probe` checks that report
# with Python alone, on any host.
probe:
	$(MAKE) -f probe.mk probe CKPT="$(CKPT)"

check-probe:
	python3 -B "$(TEST_DIR)/check_phase3_probe.py" ../../../docs/metal/phase3-m5pro-probe.json

# The device test of streamed slots (Apple silicon, Metal) lives in metal.mk: real experts go
# through a cache of two route sets and every routed result is compared with directly loaded
# slots. SEED, PAIRS, CHECKS and SPEC given on the command line reach it.
test-metal:
	$(MAKE) -f metal.mk test-metal CKPT="$(CKPT)"

# Compare expert tile widths on resident, independent trace inputs.
bench-grouped:
	$(MAKE) -f metal.mk bench-grouped

# The streaming MoE replay (Apple silicon, Metal), also in metal.mk: TRACE is replayed token by
# token through the expert cache. MODE=correct compares it with the Phase 2 path bit for bit,
# MODE=time measures it; `synth-trace` writes a synthetic trace of the Qwen4 shape. The variables
# metal.mk lists (PAIR, CAPACITY, PREFETCH, READERS, TOKENS, WARMUP, RUN, ...) reach it from the
# command line.
replay:
	$(MAKE) -f metal.mk replay CKPT="$(CKPT)" TRACE="$(TRACE)"

check-replay synth-trace:
	$(MAKE) -f metal.mk $@

# The replay's fault suite and its run under memory pressure (metal.mk): `test-faults` injects one
# fault per run and checks every report; `test-pressure` replays TRACE while another process holds
# PRESSURE_GIB GiB and records the effect on the token times.
test-faults:
	$(MAKE) -f metal.mk test-faults CKPT="$(CKPT)"

test-pressure:
	$(MAKE) -f metal.mk test-pressure CKPT="$(CKPT)" TRACE="$(TRACE)"

# The Phase 3 archive (metal.mk, docs/metal/phase3-m5pro.md): `archive` measures it on the device in
# one session; `check-phase3` checks the archived files in docs/metal with Python alone, on any host.
archive:
	$(MAKE) -f metal.mk archive CKPT="$(CKPT)"

check-phase3:
	python3 -B "$(TEST_DIR)/check_phase3.py"

# Phase 4.2.1: the simulator over the captured traces of the decode archive, TRACES="chat=FILE
# code=FILE long=FILE", on any host that has them. The summary and the sweep reports land in the
# build directory. `check-sim-candidates` checks the archived summary in docs/metal with Python
# alone, and says so while no summary has been archived.
DECODE_ARCHIVE := ../../../docs/metal/phase4-m5pro-decode.json
SIM_SUMMARY := ../../../docs/metal/phase4-m5pro-cache-candidates.json

sim-candidates: $(BUILD_DIR)/cache_sim
	python3 -B "$(TEST_DIR)/sim_candidates.py" run --sim "$(BUILD_DIR)/cache_sim" --archive "$(DECODE_ARCHIVE)" \
		--work "$(BUILD_DIR)/sim-candidates" --out "$(BUILD_DIR)/sim-candidates/summary.json" $(foreach t,$(TRACES),--trace "$(t)")
	python3 -B "$(TEST_DIR)/sim_candidates.py" check --archive "$(DECODE_ARCHIVE)" --work "$(BUILD_DIR)/sim-candidates" \
		"$(BUILD_DIR)/sim-candidates/summary.json"

check-sim-candidates:
	python3 -B "$(TEST_DIR)/sim_candidates.py" check --archive "$(DECODE_ARCHIVE)" "$(SIM_SUMMARY)"

clean:
	rm -rf "$(BUILD_DIR)"
