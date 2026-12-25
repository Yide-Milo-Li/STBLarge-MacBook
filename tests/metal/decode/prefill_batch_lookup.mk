# Also accept an explicit second -f after the engine Makefile.
ifndef LOOKUP_DEPS
LOOKUP_SRCS := $(TEST)/test_prefill_batch_lookup.cpp $(addprefix ../cache/,expert_cache.cpp slot_table.cpp eviction.cpp)
LOOKUP_DEPS := $(LOOKUP_SRCS) $(HEADERS) Makefile $(TEST)/prefill_batch_lookup.mk

.PHONY: test-prefill-batch-lookup test-prefill-batch-lookup-sanitize test-prefill-batch-lookup-tsan bench-prefill-batch-lookup
test-prefill-batch-lookup: $(BUILD)/test_prefill_batch_lookup
	"$<"

test-prefill-batch-lookup-sanitize: $(BUILD)/san_prefill_batch_lookup
	ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$<"

# Match the cache tests' workaround for GCC's TSan shadow mapping on Linux.
test-prefill-batch-lookup-tsan: $(BUILD)/tsan_prefill_batch_lookup
	TSAN_OPTIONS=halt_on_error=1 $(if $(filter Linux,$(shell uname -s)),setarch $(shell uname -m) -R) "$<"

bench-prefill-batch-lookup: $(BUILD)/test_prefill_batch_lookup
	"$<" --bench

$(BUILD)/san_prefill_batch_lookup: LOOKUP_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/tsan_prefill_batch_lookup: LOOKUP_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=thread
$(BUILD)/test_prefill_batch_lookup $(BUILD)/san_prefill_batch_lookup $(BUILD)/tsan_prefill_batch_lookup: $(LOOKUP_DEPS) | $(BUILD)
	$(CXX) $(FLAGS) $(LOOKUP_FLAGS) $(LOOKUP_SRCS) -o "$@"

.PHONY: test-prefill-batch-lookup-fixture
test-prefill-batch-lookup-fixture: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) \
	    $(TEST)/test_prefill_batch_lookup_fixture.cpp $(DECODER) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/test_prefill_batch_lookup_fixture"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/test_prefill_batch_lookup_fixture" $(DENSE_KERNELS) "$(CKPT)"
endif
