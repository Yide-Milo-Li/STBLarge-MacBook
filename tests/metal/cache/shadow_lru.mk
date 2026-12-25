# Run from stbl/metal/cache with -f ../../../tests/metal/cache/shadow_lru.mk.
include Makefile

SHADOW_SRCS := $(TEST_DIR)/shadow_lru.cpp route_trace.cpp expert_cache.cpp slot_table.cpp eviction.cpp
SHADOW_DEPS := $(SHADOW_SRCS) $(TEST_DIR)/shadow_lru.h $(TEST_DIR)/shadow_lru.mk $(REPLAY_DEPS)

$(BUILD_DIR)/shadow_lru: $(SHADOW_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SHADOW_SRCS) -o "$@"

$(BUILD_DIR)/san/shadow_lru: $(SHADOW_DEPS) | $(BUILD_DIR)/san
	$(CXX) $(SAN_CXXFLAGS) $(SHADOW_SRCS) -o "$@"

.PHONY: test-shadow-lru test-shadow-lru-sanitize
test-shadow-lru: $(BUILD_DIR)/shadow_lru $(BUILD_DIR)/cache_replay $(BUILD_DIR)/trace_tool
	python3 -B "$(TEST_DIR)/test_shadow_lru.py" $^

test-shadow-lru-sanitize: $(BUILD_DIR)/san/shadow_lru $(BUILD_DIR)/cache_replay $(BUILD_DIR)/trace_tool
	$(SAN_ENV) python3 -B "$(TEST_DIR)/test_shadow_lru.py" $^ --small
