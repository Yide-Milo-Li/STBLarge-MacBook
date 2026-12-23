# test_dense_host.cpp defines a CPU stand-in of the dispatcher, so this needs no Apple framework.
DENSE_HOST_TEST := $(TEST)/test_dense_host.cpp $(COMMON) ../compute/dense.cpp ../compute/reference.cpp

.PHONY: test-dense-host test-dense-host-sanitize
test-dense-host: $(BUILD)/test_dense_host
	"$<"

test-dense-host-sanitize: $(BUILD)/san_dense_host
	"$<"

$(BUILD)/san_dense_host: DENSE_HOST_FLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_dense_host $(BUILD)/san_dense_host: $(DENSE_HOST_TEST) $(HEADERS) Makefile $(TEST)/dense_host.mk | $(BUILD)
	$(CXX) $(FLAGS) $(DENSE_HOST_FLAGS) $(DENSE_HOST_TEST) -o "$@"

test-phase5-host: test-dense-host
