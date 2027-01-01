# What macOS does with the memory of Metal buffers that come and go. Takes the measurement lock,
# needs no checkpoint, about 7 GiB of free memory and less than a minute.
.PHONY: probe-slot-memory
probe-slot-memory: | $(BUILD)
	$(CXX) $(FLAGS) $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(TEST)/probe_slot_memory.cpp $(COMMON) \
	    $(if $(MOCK_DISPATCHER),../compute/reference.cpp "$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/probe_slot_memory"
	"$(BUILD)/probe_slot_memory" ../compute/kernels.metal $(TEST)/slot_memory.metal $(ARGS)
