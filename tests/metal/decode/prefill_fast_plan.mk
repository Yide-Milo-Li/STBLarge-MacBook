# Include from stbl/metal/engine/Makefile or load after it with a second -f.
ifndef FAST_PLAN_DEPS
FAST_PLAN_DEPS := $(HEADERS) Makefile $(TEST)/prefill_fast_plan.mk

.PHONY: test-prefill-fast-plan test-prefill-fast-plan-sanitize bench-prefill-fast-plan
test-prefill-fast-plan: $(BUILD)/test_prefill_fast_plan
	"$<"

test-prefill-fast-plan-sanitize: $(BUILD)/san_prefill_fast_plan
	"$<"

bench-prefill-fast-plan: $(BUILD)/bench_prefill_fast_plan
	"$<"

$(BUILD)/san_prefill_fast_plan: FAST_PLAN_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_prefill_fast_plan $(BUILD)/san_prefill_fast_plan: $(TEST)/test_prefill_fast_plan.cpp $(FAST_PLAN_DEPS) | $(BUILD)
	$(CXX) $(FLAGS) $(FAST_PLAN_FLAGS) $< -o "$@"

$(BUILD)/bench_prefill_fast_plan: $(TEST)/bench_prefill_fast_plan.cpp $(FAST_PLAN_DEPS) | $(BUILD)
	$(CXX) $(FLAGS) $< -o "$@"
endif
