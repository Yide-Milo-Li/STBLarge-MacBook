# The compact attention of qsa_compact.h against the serial kernel, bit for bit. Needs no checkpoint.
# bench-compact-qsa checks first, then times today's kernels and the compact ones at 4K, 32K and 64K.
COMPACT_SHADER := $(MODEL)/kernels_qwen4_compact.metal
.PHONY: test-compact-qsa bench-compact-qsa
test-compact-qsa: $(DENSE_KERNELS) ../compute/kernels_columns.metal $(COMPACT_SHADER) | $(BUILD)
	$(CXX) $(FLAGS) $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(TEST)/test_compact_qsa.cpp \
	    $(DENSE) $(MODEL)/qsa_columns.cpp $(MODEL)/qsa_compact.cpp $(MODEL)/kv_attention.cpp $(KV_CACHE) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_compact_qsa"
	"$(BUILD)/test_compact_qsa" $(DENSE_KERNELS) ../compute/kernels_columns.metal $(COMPACT_SHADER) $(if $(MOCK_DISPATCHER),--reference)

bench-compact-qsa: test-compact-qsa
	"$(BUILD)/test_compact_qsa" $(DENSE_KERNELS) ../compute/kernels_columns.metal $(COMPACT_SHADER) --bench $(ROUNDS)
