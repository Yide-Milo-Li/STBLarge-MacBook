# A private diagnostic build. No install rule or ordinary trace target.
ifndef API
include Makefile
endif

HYBRID := -DSTBL_EXPERIMENTAL_HYBRID_SINGLE
.PHONY: prefill-hybrid-single test-prefill-hybrid-single test-prefill-hybrid-single-faults
prefill-hybrid-single: $(BUILD)/libstbl-prefill-hybrid-single.dylib
$(BUILD)/libstbl-prefill-hybrid-single.dylib: $(API) ../compute/dispatcher.mm $(HEADERS) $(SHADERS) Makefile $(TEST)/prefill_hybrid_single.mk | $(BUILD) check-metal-host
	$(CXX) $(FLAGS) $(HYBRID) -fobjc-arc -fPIC -dynamiclib $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-prefill-hybrid-single:
	python3 -B $(TEST)/test_prefill_hybrid_single.py --ckpt "$(CKPT)" --lib "$(LIB)"

# The fixture executable includes the ABI implementation to reach decoder
# fault hooks. Link the same CPU decoder objects, excluding stbl_api.o.
test-prefill-hybrid-single-faults: | $(BUILD)
	test -n "$(CKPT)" && test -n "$(MOCK_OBJECTS)"
	$(CXX) $(FLAGS) $(HYBRID) -DSTBL_DECODE_FIXTURE $(TEST)/test_prefill_hybrid_single_faults.cpp \
	    $(MOCK_OBJECTS) -o "$(BUILD)/test_prefill_hybrid_single_faults"
	STBL_METAL_ROOT="$(abspath $(STBL))" MOCK_KERNEL_SHA=1 "$(BUILD)/test_prefill_hybrid_single_faults" "$(CKPT)"
