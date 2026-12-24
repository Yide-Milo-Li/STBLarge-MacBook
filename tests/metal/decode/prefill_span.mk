PREFILL_SPAN := $(TEST)/test_prefill_span.cpp $(MODEL)/routed_plan.cpp $(COMMON)
.PHONY: test-prefill-span test-prefill-span-sanitize
test-prefill-span: $(BUILD)/test_prefill_span
	"$<"

test-prefill-span-sanitize: $(BUILD)/san_prefill_span
	"$<"

$(BUILD)/san_prefill_span: SPAN_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_prefill_span $(BUILD)/san_prefill_span: $(PREFILL_SPAN) $(HEADERS) Makefile $(TEST)/prefill_span.mk | $(BUILD)
	$(CXX) $(FLAGS) $(SPAN_FLAGS) $(PREFILL_SPAN) -o "$@"

.PHONY: test-prefill-span-faults
test-prefill-span-faults: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(TEST)/test_prefill_span_faults.cpp $(DECODER) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_prefill_span_faults"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/test_prefill_span_faults" $(DENSE_KERNELS) "$(CKPT)"
