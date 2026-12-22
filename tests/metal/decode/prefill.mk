# Include from stbl/metal/engine/Makefile or load after it with make -f.
ifndef STBL_PREFILL_TESTS
STBL_PREFILL_TESTS := $(TEST)/test_prefill.cpp $(REFERENCE)

.PHONY: test-prefill test-prefill-sanitize
test-prefill: $(BUILD)/test_prefill
	"$<"

test-prefill-sanitize: $(BUILD)/san_prefill
	"$<"

$(BUILD)/san_prefill: PREFILL_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_prefill $(BUILD)/san_prefill: $(STBL_PREFILL_TESTS) $(HEADERS) Makefile $(TEST)/prefill.mk | $(BUILD)
	$(CXX) $(FLAGS) $(PREFILL_FLAGS) $(STBL_PREFILL_TESTS) -o "$@"
endif
