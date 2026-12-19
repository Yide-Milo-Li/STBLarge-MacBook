STBL := ../..
BUILD := ../../build/metal/decode
TEST := ../../../tests/metal/decode
MODEL := ../../models/qwen4_moe/metal
HARNESS ?= ../../../.local/metal-host-harness
FLAGS := -std=c++17 -O2 -Wall -Wextra -pthread -ffp-contract=off -I$(STBL) -I$(TEST)/../compute
COMMON := $(MODEL)/model_shape.cpp ../compute/validate.cpp ../weights/catalog.cpp ../weights/store.cpp ../../safetensors.cpp
DECODE := $(COMMON) ../compute/reference.cpp $(addprefix $(MODEL)/,resident_stage.cpp decode_weights.cpp \
    moe_sublayer.cpp moe_sublayer_plan.cpp routed_experts.cpp routed_plan.cpp route_select.cpp expert_stream.cpp) \
    $(addprefix ../cache/,expert_cache.cpp slot_table.cpp eviction.cpp posix_files.cpp fault_source.cpp)
HEADERS := $(wildcard $(MODEL)/*.h ../compute/*.h ../weights/*.h ../cache/*.h ../../core/*.h ../../*.h)
KERNELS := ../compute/kernels.metal $(TEST)/probe.metal

.PHONY: test-host test-metal test-mock test-sanitize
$(BUILD):
	mkdir -p "$@"

$(BUILD)/test_shape: $(TEST)/test_shape.cpp $(COMMON) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(COMMON) -o "$@"

test-host: $(BUILD)/test_shape
	"$<" $(TEST)/fixture > $(BUILD)/inventory.txt

test-sanitize: | $(BUILD)
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    $(TEST)/test_shape.cpp $(COMMON) -o $(BUILD)/san_shape
	$(BUILD)/san_shape $(TEST)/fixture > $(BUILD)/san_inventory.txt

$(BUILD)/test_metal: $(TEST)/test_metal.cpp $(DECODE) ../compute/dispatcher.mm $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DECODE) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-metal: $(BUILD)/test_metal test-host
	test -n "$(CKPT)"
	python3 $(TEST)/check_headers.py "$(CKPT)" $(BUILD)/inventory.txt
	"$<" $(KERNELS) "$(CKPT)"

test-mock: | $(BUILD)
	$(CXX) $(FLAGS) -DP40_PROBE -Wno-attributes -include $(HARNESS)/mock/shim.h -I$(HARNESS)/mslshim -I$(TEST) \
	    $(TEST)/test_metal.cpp $(DECODE) $(HARNESS)/mock/mock_dispatcher.cpp -o $(BUILD)/test_mock
	MOCK_KERNEL_SHA=1 $(BUILD)/test_mock $(KERNELS) --mock
	$(MAKE) -C ../weights host-tools
	python3 $(TEST)/test_stage.py $(BUILD)/test_mock $(KERNELS) $(BUILD)/../weights
