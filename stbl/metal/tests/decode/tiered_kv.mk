KV_STORE := $(MODEL)/kv_store.cpp
KV_CACHE := $(MODEL)/kv_cache.cpp $(KV_STORE)
KV_HEADERS := $(MODEL)/kv_store.h $(MODEL)/kv_cache.h session_state.h ../../core/crc32c.h

.PHONY: test-kv-host test-kv-sanitize test-kv-attention test-kv-decoder test-kv-retention test-tiered-kv
test-kv-host: $(BUILD)/test_kv_store $(BUILD)/test_kv_cache $(BUILD)/test_kv_trace $(BUILD)/test_kv_selection
	$(BUILD)/test_kv_store
	$(BUILD)/test_kv_cache
	$(BUILD)/test_kv_selection
	python3 -B $(TEST)/test_kv_replay.py "$(BUILD)/test_kv_trace"
	python3 -B $(TEST)/test_kv_probe.py

# Linux simulator and a converted --write-kv-fixture checkpoint.
test-kv-retention:
	test -n "$(KV_FIXTURE_LIB)" && test -n "$(CKPT)" && test -n "$(IDS)"
	STBL_METAL_ROOT="$(abspath $(STBL))" python3 -B $(TEST)/test_kv_probe.py --retention-boundary \
	    --lib "$(KV_FIXTURE_LIB)" --ckpt "$(CKPT)" --ids "$(IDS)"

test-kv-sanitize: $(BUILD)/san_kv_store $(BUILD)/san_kv_cache $(BUILD)/san_kv_selection
	$(BUILD)/san_kv_store
	$(BUILD)/san_kv_cache
	$(BUILD)/san_kv_selection

$(BUILD)/test_kv_store $(BUILD)/san_kv_store: $(TEST)/test_kv_store.cpp $(TEST)/fail_allocation.h $(KV_STORE) $(KV_HEADERS)
$(BUILD)/test_kv_cache $(BUILD)/san_kv_cache: $(TEST)/test_kv_cache.cpp $(KV_CACHE) $(KV_HEADERS)
$(BUILD)/test_kv_trace: $(TEST)/test_kv_trace.cpp $(MODEL)/kv_trace.h
$(BUILD)/test_kv_selection $(BUILD)/san_kv_selection: $(TEST)/test_kv_selection.cpp $(MODEL)/kv_selection.h
$(BUILD)/san_kv_cache $(BUILD)/san_kv_store $(BUILD)/san_kv_selection: KV_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_kv_store $(BUILD)/san_kv_store $(BUILD)/test_kv_cache $(BUILD)/san_kv_cache $(BUILD)/test_kv_trace \
$(BUILD)/test_kv_selection $(BUILD)/san_kv_selection: Makefile $(TEST)/tiered_kv.mk | $(BUILD)
	$(CXX) $(FLAGS) $(KV_FLAGS) $(filter %.cpp,$^) -o "$@"

KV_SHADER := $(MODEL)/kernels_qwen4_tiered.metal
test-kv-attention: $(DENSE_KERNELS) ../compute/kernels_columns.metal $(KV_SHADER) | $(BUILD)
	$(CXX) $(FLAGS) $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(TEST)/test_kv_attention.cpp \
	    $(DENSE) $(MODEL)/qsa_columns.cpp $(MODEL)/kv_attention.cpp $(KV_CACHE) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_kv_attention"
	"$(BUILD)/test_kv_attention" $(DENSE_KERNELS) ../compute/kernels_columns.metal $(KV_SHADER)

# A converted decode --write-fixture checkpoint, independent of the production store.
test-kv-decoder: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(TEST)/test_tiered_decoder.cpp $(API) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_tiered_decoder"
	"$(BUILD)/test_tiered_decoder" "$(abspath $(STBL))" "$(CKPT)"

test-tiered-kv: $(BUILD)/libstbl-metal-qwen4.dylib
	test -n "$(CKPT)" && test -n "$(IDS)"
	STBL_METAL_ROOT="$(abspath $(STBL))" python3 -B $(TEST)/test_tiered_kv.py --lib "$<" --ckpt "$(CKPT)" --ids "$(IDS)" --quick
