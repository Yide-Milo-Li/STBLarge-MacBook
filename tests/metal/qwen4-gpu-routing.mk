# Run from the repository root. The prototype has no production build target.
ROUTE_BUILD := stbl/build/metal/qwen4-gpu-routing
ROUTE_MODEL := stbl/models/qwen4_moe/metal
ROUTE_COMPUTE := stbl/metal/compute
ROUTE_FLAGS := -std=c++17 -O2 -pthread -Wall -Wextra -ffp-contract=off -Istbl
ROUTE_HOST := tests/metal/compute/test_qwen4_gpu_routing.cpp $(ROUTE_MODEL)/route_select.cpp \
              $(ROUTE_COMPUTE)/reference.cpp
ROUTE_DEVICE := $(ROUTE_MODEL)/gpu_routing.cpp $(ROUTE_COMPUTE)/validate.cpp \
                stbl/metal/weights/store.cpp stbl/metal/weights/catalog.cpp stbl/safetensors.cpp
ROUTE_KERNELS := $(ROUTE_COMPUTE)/kernels.metal $(ROUTE_MODEL)/kernels_qwen4_routing.metal

# A combined invocation must finish measuring before the mutation checks take the shared lock.
.NOTPARALLEL:
.PHONY: test-qwen4-routing-host test-qwen4-gpu-routing build-qwen4-gpu-routing test-qwen4-gpu-routing-mutations
test-qwen4-routing-host:
	mkdir -p "$(ROUTE_BUILD)"
	$(CXX) $(ROUTE_FLAGS) $(ROUTE_HOST) -o "$(ROUTE_BUILD)/test_host"
	"$(ROUTE_BUILD)/test_host"

build-qwen4-gpu-routing:
	mkdir -p "$(ROUTE_BUILD)"
	$(CXX) $(ROUTE_FLAGS) -fobjc-arc -c $(ROUTE_COMPUTE)/dispatcher.mm -o "$(ROUTE_BUILD)/dispatcher.o"
	$(CXX) $(ROUTE_FLAGS) -DQWEN4_ROUTING_DEVICE $(ROUTE_HOST) $(ROUTE_DEVICE) \
	    "$(ROUTE_BUILD)/dispatcher.o" -framework Foundation -framework Metal -o "$(ROUTE_BUILD)/test_metal"

test-qwen4-gpu-routing: build-qwen4-gpu-routing
	"$(ROUTE_BUILD)/test_metal" $(ROUTE_KERNELS)

test-qwen4-gpu-routing-mutations: build-qwen4-gpu-routing
	python3 -B tests/metal/compute/test_qwen4_gpu_routing_mutations.py "$(ROUTE_BUILD)/test_metal" --check-only
