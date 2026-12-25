WIDE_F11_SIM := $(TEST)/wide_f11_sim
WIDE_F11_MODEL := $(MODEL)/wide_f11
WIDE_F11_SRC := $(TEST)/test_wide_f11.cpp $(WIDE_F11_MODEL)/wide_f11_projection.cpp $(COMMON) ../compute/reference.cpp
WIDE_F11_ARGS := ../compute/kernels.metal ../compute/kernels_f11_columns.metal $(WIDE_F11_MODEL)/kernels_qwen4_wide_f11.metal
WIDE_F11_DEPS := $(WIDE_F11_SRC) $(WIDE_F11_ARGS) $(WIDE_F11_MODEL)/wide_f11_projection.h \
    $(WIDE_F11_MODEL)/wide_f11_replay.h $(HEADERS) Makefile $(TEST)/wide_f11.mk
WIDE_F11_FLAGS := $(FLAGS) -DSTBL_WIDE_F11_EXPERIMENT

.PHONY: test-wide-f11-host test-wide-f11-host-sanitize test-wide-f11-mutations test-wide-f11 bench-wide-f11
test-wide-f11-host: $(BUILD)/test_wide_f11_host
	"$<" $(WIDE_F11_ARGS)

test-wide-f11-host-sanitize: $(BUILD)/san_wide_f11_host
	"$<" $(WIDE_F11_ARGS)

test-wide-f11-mutations:
	python3 -B $(TEST)/test_wide_f11_mutations.py --cxx "$(CXX)"

$(BUILD)/san_wide_f11_host: WIDE_F11_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_wide_f11_host $(BUILD)/san_wide_f11_host: $(WIDE_F11_DEPS) $(WIDE_F11_SIM)/dispatcher.cpp \
    $(WIDE_F11_SIM)/metal_stdlib | $(BUILD)
	$(CXX) $(WIDE_F11_FLAGS) $(WIDE_F11_SAN) -DSTBL_WIDE_F11_SIM -Wno-attributes -Wno-unknown-pragmas \
	    -I$(WIDE_F11_SIM) $(WIDE_F11_SRC) $(WIDE_F11_SIM)/dispatcher.cpp -o "$@"

$(BUILD)/test_wide_f11: $(WIDE_F11_DEPS) $(WIDE_F11_MODEL)/wide_f11_dispatch.mm ../compute/dispatcher.mm | $(BUILD)
	$(CXX) $(WIDE_F11_FLAGS) -fobjc-arc $(WIDE_F11_SRC) $(WIDE_F11_MODEL)/wide_f11_dispatch.mm \
	    -framework Foundation -framework Metal -o "$@"

test-wide-f11 bench-wide-f11: $(BUILD)/test_wide_f11
	"$<" $(WIDE_F11_ARGS) $(if $(filter bench-wide-f11,$@),--bench)

.PHONY: replay-wide-f11-host bench-wide-f11-replay test-wide-f11-replay
$(BUILD)/test_wide_f11_trace: $(TEST)/test_wide_f11_trace.cpp $(WIDE_F11_DEPS) | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_METAL_PREFILL_TRACE "$<" -o "$@"

test-wide-f11-replay: $(BUILD)/test_wide_f11_trace $(BUILD)/test_wide_f11_host
	python3 -B $(TEST)/test_wide_f11_replay.py "$<" "$(BUILD)/test_wide_f11_host" $(WIDE_F11_ARGS)

replay-wide-f11-host: $(BUILD)/test_wide_f11_host
bench-wide-f11-replay: $(BUILD)/test_wide_f11
replay-wide-f11-host bench-wide-f11-replay:
	python3 -B $(TEST)/wide_f11_replay.py --trace "$(TRACE)" $(if $(COSTS),--costs "$(COSTS)") "$<" $(WIDE_F11_ARGS)

.PHONY: test-wide-f11-calibration test-wide-f11-calibration-sanitize calibrate-wide-f11 check-wide-f11-calibration
test-wide-f11-calibration: $(BUILD)/test_wide_f11_host
test-wide-f11-calibration-sanitize: $(BUILD)/san_wide_f11_host
test-wide-f11-calibration test-wide-f11-calibration-sanitize:
	python3 -B $(TEST)/test_wide_f11_calibration.py "$<" $(WIDE_F11_ARGS)

# Rebuild for each native session. Keep the revision in the executable so a
# different checkout cannot silently reuse it for a new set of measurements.
WIDE_F11_CAL := $(BUILD)/calibrate_wide_f11
WIDE_F11_NATIVE := $(WIDE_F11_FLAGS) -fobjc-arc
calibrate-wide-f11: | $(BUILD)
	test -n "$(CALIBRATION)"
	$(CXX) $(WIDE_F11_NATIVE) -DSTBL_WIDE_F11_CALIBRATION_REVISION=\"$$(git rev-parse --verify HEAD)\" \
	    $(WIDE_F11_SRC) $(WIDE_F11_MODEL)/wide_f11_dispatch.mm -framework Foundation -framework Metal -o "$(WIDE_F11_CAL)"
	python3 -B $(TEST)/wide_f11_calibration.py measure --out "$(CALIBRATION)" --flags="$(WIDE_F11_NATIVE)" \
	    "$(WIDE_F11_CAL)" $(WIDE_F11_ARGS)

check-wide-f11-calibration:
	test -n "$(CALIBRATION)"
	python3 -B $(TEST)/wide_f11_calibration.py check --out "$(CALIBRATION)" --flags="$(WIDE_F11_NATIVE)" \
	    "$(WIDE_F11_CAL)" $(WIDE_F11_ARGS)

WIDE_POOL_SRC := $(TEST)/wide_f11_pool.cpp $(filter-out $(TEST)/test_wide_f11.cpp,$(WIDE_F11_SRC)) ../cache/route_trace.cpp
WIDE_POOL_DEPS := $(WIDE_POOL_SRC) $(WIDE_F11_DEPS) $(MODEL)/reference/prefill.h $(TEST)/wide_f11_workload.h
$(BUILD)/san_wide_f11_pool: WIDE_F11_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_wide_f11_pool_host $(BUILD)/san_wide_f11_pool: $(WIDE_POOL_DEPS) $(WIDE_F11_SIM)/dispatcher.cpp \
    $(WIDE_F11_SIM)/metal_stdlib | $(BUILD)
	$(CXX) $(WIDE_F11_FLAGS) $(WIDE_F11_SAN) -DSTBL_WIDE_F11_SIM -Wno-attributes -Wno-unknown-pragmas \
	    -I$(WIDE_F11_SIM) $(WIDE_POOL_SRC) $(WIDE_F11_SIM)/dispatcher.cpp -o "$@"

# Rebuild for each native session, as for calibration. A shared BUILD can hold
# another checkout's runner that is newer than these sources.
.PHONY: $(BUILD)/test_wide_f11_pool
$(BUILD)/test_wide_f11_pool: $(WIDE_POOL_DEPS) $(WIDE_F11_MODEL)/wide_f11_dispatch.mm ../compute/dispatcher.mm | $(BUILD)
	$(CXX) $(WIDE_F11_NATIVE) -DSTBL_WIDE_F11_POOL_REVISION=\"$$(git rev-parse --verify HEAD)\" \
	    $(WIDE_POOL_SRC) $(WIDE_F11_MODEL)/wide_f11_dispatch.mm \
	    -framework Foundation -framework Metal -o "$@"

.PHONY: replay-wide-f11-pool-host schedule-wide-f11-pool bench-wide-f11-pool test-wide-f11-pool test-wide-f11-pool-sanitize
replay-wide-f11-pool-host schedule-wide-f11-pool: $(BUILD)/test_wide_f11_pool_host
bench-wide-f11-pool: $(BUILD)/test_wide_f11_pool
replay-wide-f11-pool-host schedule-wide-f11-pool bench-wide-f11-pool:
	python3 -B $(TEST)/wide_f11_pool.py --pool "$(POOL)" $(if $(TRACE),--trace "$(TRACE)") \
	    $(if $(ROUTES),--routes "$(ROUTES)") $(if $(COSTS),--costs "$(COSTS)") $(if $(SPAN),--span "$(SPAN)") \
	    $(if $(ORDER),--order "$(ORDER)") $(if $(CAPACITY),--capacity "$(CAPACITY)") \
	    $(if $(LEASE_POOL),--lease-pool "$(LEASE_POOL)") $(if $(PINNED_ROUTES),--pinned-routes "$(PINNED_ROUTES)") \
	    $(if $(PIPELINE),--pipeline "$(PIPELINE)") $(if $(LAYOUT),--layout "$(LAYOUT)") \
	    $(if $(filter schedule-wide-f11-pool,$@),--schedule-only) \
	    $(if $(SEED),--seed "$(SEED)") $(if $(filter bench-wide-f11-pool,$@),--bench "$(POOL_OUT)") "$<" $(WIDE_F11_ARGS)

$(BUILD)/wide_f11_trace_tool: ../cache/trace_tool.cpp ../cache/route_trace.cpp ../cache/guess_log.cpp \
    ../cache/synth_trace.cpp ../cache/trace_stats.cpp $(HEADERS) $(TEST)/wide_f11.mk | $(BUILD)
	$(CXX) $(FLAGS) $(filter %.cpp,$^) -o "$@"

test-wide-f11-pool: $(BUILD)/test_wide_f11_pool_host $(BUILD)/wide_f11_trace_tool
test-wide-f11-pool-sanitize: $(BUILD)/san_wide_f11_pool $(BUILD)/wide_f11_trace_tool
test-wide-f11-pool test-wide-f11-pool-sanitize:
	python3 -B $(TEST)/test_wide_f11_pool.py "$(BUILD)/wide_f11_trace_tool" "$<" $(WIDE_F11_ARGS)
	python3 -B $(TEST)/test_wide_f11_order.py "$(BUILD)/wide_f11_trace_tool" "$<" $(WIDE_F11_ARGS)

.PHONY: test-wide-f11-order
test-wide-f11-order: $(BUILD)/test_wide_f11_pool_host $(BUILD)/wide_f11_trace_tool
	$(MAKE) -C ../cache BUILD_DIR="$(abspath $(BUILD))/wide_f11_cache" cache-replay
	python3 -B $(TEST)/test_wide_f11_order.py "$(BUILD)/wide_f11_trace_tool" "$<" $(WIDE_F11_ARGS) \
	    --stock "$(BUILD)/wide_f11_cache/cache_replay"
