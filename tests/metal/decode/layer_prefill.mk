.PHONY: test-layer-prefill test-prefill-pipeline test-prefill-direct-span
test-prefill-direct-span: FLAGS += -DSTBL_METAL_PREFILL_TRACE
test-layer-prefill test-prefill-pipeline test-prefill-direct-span: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(TEST)/$(subst -,_,$@).cpp $(DECODER) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/$(subst -,_,$@)"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/$(subst -,_,$@)" $(DENSE_KERNELS) "$(CKPT)"

PREFILL_BATCH := $(TEST)/test_prefill_batch.cpp $(MODEL)/routed_plan.cpp $(COMMON)
.PHONY: test-prefill-batch test-prefill-batch-sanitize test-prefill-batch-device
test-prefill-batch: $(BUILD)/test_prefill_batch
	"$<"

test-prefill-batch-sanitize: $(BUILD)/san_prefill_batch
	"$<"

$(BUILD)/san_prefill_batch: BATCH_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_prefill_batch $(BUILD)/san_prefill_batch: $(PREFILL_BATCH) $(HEADERS) Makefile $(TEST)/layer_prefill.mk | $(BUILD)
	$(CXX) $(FLAGS) $(BATCH_FLAGS) $(PREFILL_BATCH) -o "$@"

test-prefill-batch-device: ../compute/kernels.metal | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_PREFILL_BATCH_DEVICE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(PREFILL_BATCH) ../compute/reference.cpp \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_prefill_batch_device"
	"$(BUILD)/test_prefill_batch_device" "$<"
