GDN_STAGE_SRC := $(TEST)/test_wide_gdn_schedule.cpp $(COMMON) ../compute/dense.cpp ../compute/reference.cpp \
    $(addprefix $(MODEL)/,reference/dense_ref.cpp gated_residual.cpp gated_residual_columns.cpp \
    gdn.cpp gdn_columns.cpp wide_gdn_projection.cpp wide_gdn_schedule.cpp)
GDN_STAGE_KERNELS := $(DENSE_KERNELS) $(COLUMN_KERNELS) $(MODEL)/kernels_qwen4_gdn_columns.metal \
    $(MODEL)/kernels_qwen4_wide_gdn.metal
GDN_STAGE_DEPS := $(GDN_STAGE_SRC) $(HEADERS) Makefile $(TEST)/wide_gdn_schedule.mk $(GDN_STAGE_KERNELS)
GDN_STAGE_FLAGS := $(FLAGS) -DSTBL_WIDE_GDN_SCHEDULE
GDN_STAGE_HOST_FLAGS := $(GDN_STAGE_FLAGS) -DSTBL_GDN_STAGE_SIM -I$(TEST)/wide_gdn_sim \
    -Wno-attributes -Wno-unknown-pragmas
GDN_STAGE_ARGS := $(GDN_STAGE_KERNELS) $(TEST)/fixture

.PHONY: test-wide-gdn-stage-host test-wide-gdn-stage-host-sanitize test-wide-gdn-stage bench-wide-gdn-stage

$(BUILD)/san_wide_gdn_stage: GDN_STAGE_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_wide_gdn_stage_host $(BUILD)/san_wide_gdn_stage: $(GDN_STAGE_DEPS) \
    $(TEST)/wide_gdn_schedule_sim.cpp $(TEST)/wide_gdn_sim/metal_stdlib | $(BUILD)
	$(CXX) $(GDN_STAGE_HOST_FLAGS) $(GDN_STAGE_SAN) $(GDN_STAGE_SRC) $(TEST)/wide_gdn_schedule_sim.cpp -o "$@"

test-wide-gdn-stage-host: $(BUILD)/test_wide_gdn_stage_host
	"$<" $(GDN_STAGE_ARGS)

test-wide-gdn-stage-host-sanitize: $(BUILD)/san_wide_gdn_stage
	"$<" $(GDN_STAGE_ARGS)

.PHONY: test-wide-gdn-stage-mutations
test-wide-gdn-stage-mutations:
	python3 -B $(TEST)/test_wide_gdn_schedule_mutations.py --cxx "$(CXX)" --flags "$(GDN_STAGE_HOST_FLAGS)" \
	    --sources $(GDN_STAGE_SRC) $(TEST)/wide_gdn_schedule_sim.cpp --args $(GDN_STAGE_ARGS)

$(BUILD)/test_wide_gdn_stage: $(GDN_STAGE_DEPS) ../compute/dispatcher.mm | $(BUILD)
	$(CXX) $(GDN_STAGE_FLAGS) -fobjc-arc $(GDN_STAGE_SRC) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-wide-gdn-stage bench-wide-gdn-stage: $(BUILD)/test_wide_gdn_stage
	"$<" $(GDN_STAGE_ARGS) $(if $(filter bench-wide-gdn-stage,$@),--bench)
