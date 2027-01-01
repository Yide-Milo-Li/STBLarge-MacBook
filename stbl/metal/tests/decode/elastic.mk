# What macOS does with the memory of Metal buffers that come and go. Takes the measurement lock,
# needs no checkpoint, about 7 GiB of free memory and less than a minute.
.PHONY: probe-slot-memory
probe-slot-memory: | $(BUILD)
	$(CXX) $(FLAGS) $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(TEST)/probe_slot_memory.cpp $(COMMON) \
	    $(if $(MOCK_DISPATCHER),../compute/reference.cpp "$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/probe_slot_memory"
	"$(BUILD)/probe_slot_memory" ../compute/kernels.metal $(TEST)/slot_memory.metal $(ARGS)

# When an elastic expert cache takes slots and gives them back, on made-up memory traces. Host only.
.PHONY: test-elastic-policy
$(BUILD)/test_elastic_policy: $(TEST)/test_elastic_policy.cpp elastic_policy.h memory_sample.h Makefile $(TEST)/elastic.mk | $(BUILD)
	$(CXX) $(FLAGS) $< -o "$@"
test-elastic-policy: $(BUILD)/test_elastic_policy
	"$<"

# The segments and the helper thread under the real readers. CKPT is a converted decode --write-fixture checkpoint.
# SANITIZE=thread or address,undefined builds everything with that sanitizer.
ELASTIC := $(TEST)/test_elastic_slots.cpp elastic_slots.cpp $(DECODE)
.PHONY: test-elastic-slots test-elastic-output
test-elastic-slots: $(HEADERS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) $(if $(SANITIZE),-O1 -g -fsanitize=$(SANITIZE)) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(ELASTIC) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_elastic_slots"
	$(if $(findstring thread,$(SANITIZE)),$(if $(filter Linux,$(shell uname -s)),setarch $(shell uname -m) -R)) \
	    "$(BUILD)/test_elastic_slots" ../compute/kernels.metal "$(CKPT)" $(ROUNDS)

# Failures of a decoder whose slots come and go, with the same kind of checkpoint.
.PHONY: test-elastic-decoder
test-elastic-decoder: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(TEST)/test_elastic_decoder.cpp elastic_slots.cpp $(DECODER) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_elastic_decoder"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/test_elastic_decoder" $(DENSE_KERNELS) "$(CKPT)"

# The output with slots that come and go against the output with fixed ones, through the C API and bit for bit. CKPT as
# above, IDS its ids.txt. A Mac builds a library that reads such a checkpoint, a simulator names its own as ELASTIC_LIB.
ifeq ($(shell uname -s),Darwin)
ELASTIC_LIB ?= $(BUILD)/libstbl_fixture.dylib
$(BUILD)/libstbl_fixture.dylib: $(API) ../compute/dispatcher.mm $(HEADERS) $(SHADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE -fobjc-arc -fPIC -dynamiclib $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"
endif
test-elastic-output: $(ELASTIC_LIB)
	test -n "$(ELASTIC_LIB)" && test -n "$(CKPT)" && test -n "$(IDS)"
	STBL_METAL_ANY_SHAPE=1 STBL_METAL_ROOT="$(abspath $(STBL))" python3 -B $(TEST)/test_elastic_slots.py \
	    --lib "$(ELASTIC_LIB)" --ckpt "$(CKPT)" --ids "$(IDS)" $(ARGS)
