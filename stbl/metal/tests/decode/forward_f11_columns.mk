F11_COLUMNS_KERNEL := ../compute/kernels_f11_columns.metal
F11_COLUMNS_DEPS := ../compute/dispatcher.mm $(HEADERS) Makefile $(TEST)/forward_f11_columns.mk $(F11_COLUMNS_KERNEL)

F11_VIEWS := $(COMMON) $(MODEL)/packed_head.cpp ../compute/reference.cpp
$(BUILD)/test_f11_column_views: $(TEST)/test_f11_column_views.cpp $(F11_VIEWS) $(F11_COLUMNS_DEPS) ../compute/kernels.metal | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(F11_VIEWS) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

$(BUILD)/test_forward_f11_columns: $(TEST)/test_forward_f11_columns.cpp $(DECODER) $(F11_COLUMNS_DEPS) $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE -fobjc-arc $< $(DECODER) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

.PHONY: test-f11-column-views test-forward-f11-columns bench-forward-f11-columns
test-f11-column-views: $(BUILD)/test_f11_column_views
	"$<" ../compute/kernels.metal $(F11_COLUMNS_KERNEL)

test-forward-f11-columns: $(BUILD)/test_forward_f11_columns test-f11-column-views
bench-forward-f11-columns: $(BUILD)/test_forward_f11_columns
# At most eight experts for each of eight positions in 40 layers, so no measured
# forward has to read one again.
bench-forward-f11-columns: F11_SLOTS := $(or $(F11_SLOTS),2560)
test-forward-f11-columns bench-forward-f11-columns:
	test -n "$(CKPT)" && test -n "$(IDS)"
	"$<" $(DENSE_KERNELS) "$(CKPT)" "$(IDS)" $(or $(F11_SLOTS),128) \
	    $(if $(filter bench-forward-f11-columns,$@),$(or $(F11_WIDTH),8),0) $(if $(filter 1,$(F11_FIXTURE)),--fixture)
