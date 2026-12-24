PREFILL_REDUCE_SHADER := $(MODEL)/kernels_qwen4_prefill_reduce.metal
PREFILL_REDUCE_SRC := $(TEST)/test_prefill_reduce.cpp ../compute/reference.cpp $(COMMON)
PREFILL_REDUCE_DEPS := $(PREFILL_REDUCE_SRC) $(PREFILL_REDUCE_SHADER) $(HEADERS) Makefile $(TEST)/prefill_reduce.mk
PREFILL_REDUCE_SIM := $(TEST)/prefill_reduce_sim

.PHONY: test-prefill-reduce test-prefill-reduce-sanitize test-prefill-reduce-device test-prefill-reduce-fixture
test-prefill-reduce: $(BUILD)/test_prefill_reduce
	"$<"

test-prefill-reduce-sanitize: $(BUILD)/san_prefill_reduce
	"$<"

$(BUILD)/san_prefill_reduce: REDUCE_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_prefill_reduce $(BUILD)/san_prefill_reduce: $(PREFILL_REDUCE_DEPS) $(PREFILL_REDUCE_SIM)/metal_stdlib | $(BUILD)
	$(CXX) $(FLAGS) $(REDUCE_SAN) -I$(PREFILL_REDUCE_SIM) -Wno-attributes $(PREFILL_REDUCE_SRC) -o "$@"

test-prefill-reduce-device: ../compute/kernels.metal $(PREFILL_REDUCE_DEPS) | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_PREFILL_REDUCE_DEVICE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(PREFILL_REDUCE_SRC) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_prefill_reduce_device"
	"$(BUILD)/test_prefill_reduce_device" "$<" $(PREFILL_REDUCE_SHADER)

test-prefill-reduce-fixture: $(DENSE_KERNELS) $(FORWARD_KERNELS) $(PREFILL_REDUCE_SHADER) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(TEST)/test_prefill_reduce_fixture.cpp $(DECODER) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_prefill_reduce_fixture"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/test_prefill_reduce_fixture" $(DENSE_KERNELS) "$(CKPT)"
