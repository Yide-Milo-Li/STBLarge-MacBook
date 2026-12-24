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
