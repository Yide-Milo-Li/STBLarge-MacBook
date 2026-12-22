.PHONY: test-layer-prefill
test-layer-prefill: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(TEST)/test_layer_prefill.cpp $(DECODER) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_layer_prefill"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/test_layer_prefill" $(DENSE_KERNELS) "$(CKPT)"
