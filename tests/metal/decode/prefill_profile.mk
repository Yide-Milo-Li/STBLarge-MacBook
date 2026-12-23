# Build the tracing library separately, without replacing the installed engine.
include Makefile
.PHONY: prefill-trace
prefill-trace: $(BUILD)/libstbl-prefill-trace.dylib
$(BUILD)/libstbl-prefill-trace.dylib: $(API) ../compute/dispatcher.mm $(HEADERS) $(SHADERS) Makefile $(TEST)/prefill_profile.mk | $(BUILD) check-metal-host
	$(CXX) $(FLAGS) -DSTBL_METAL_PREFILL_TRACE -fobjc-arc -fPIC -dynamiclib $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"
