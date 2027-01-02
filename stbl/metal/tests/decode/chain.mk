# What a decode would save if the GPU went on to the next layers without waiting for the CPU, and with cheaper changes of the same
# round trip (bench_chain.mm). Takes the measurement lock, needs no checkpoint, writes CHAIN_JSON. About a minute.
CHAIN_JSON ?= $(BUILD)/chain.json
CHAIN_KERNELS := ../compute/kernels.metal $(TEST)/bench_chain.metal $(TEST)/kernels_qwen4_routing.metal
.PHONY: bench-chain
$(BUILD)/bench_chain: $(TEST)/bench_chain.mm $(HEADERS) Makefile $(TEST)/chain.mk | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< -framework Foundation -framework Metal -o "$@"

bench-chain: $(BUILD)/bench_chain
	"$<" $(CHAIN_KERNELS) --json "$(CHAIN_JSON)" $(ARGS)
