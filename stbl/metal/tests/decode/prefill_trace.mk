# Build the tracing library separately, without replacing the installed engine.
.PHONY: prefill-trace
prefill-trace: $(BUILD)/libstbl-prefill-trace.dylib
$(BUILD)/libstbl-prefill-trace.dylib: $(API) ../compute/dispatcher.mm $(HEADERS) $(SHADERS) Makefile $(TEST)/prefill_trace.mk | $(BUILD) check-metal-host
	$(CXX) $(FLAGS) -DSTBL_METAL_PREFILL_TRACE -fobjc-arc -fPIC -dynamiclib $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# Needs only a host compiler.
.PHONY: test-prefill-trace
test-prefill-trace: $(TEST)/test_prefill_trace.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_METAL_PREFILL_TRACE $< -o "$(BUILD)/test_prefill_trace"
	"$(BUILD)/test_prefill_trace" "$(BUILD)/prefill_trace.jsonl"
