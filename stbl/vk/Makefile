CXX := g++
CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -I. -I..
LDFLAGS := -lvulkan -luring -lpthread -ldl
GLSLANG := glslangValidator

SHADERS := $(wildcard shaders/*.comp)
SPVS := $(patsubst shaders/%.comp,build/shaders/%.spv,$(SHADERS))
TEST_ONLY_SHADERS := shaders/gemm_bf16_coopmat.comp shaders/verify_slot.comp
ENGINE_SHADERS := $(filter-out $(TEST_ONLY_SHADERS),$(SHADERS))
ENGINE_SPVS := $(patsubst shaders/%.comp,build/shaders/%.spv,$(ENGINE_SHADERS))

LIB_OUT := ../libstbl-vulkan.so

CORE_OBJS := \
	build/obj/safetensors.o \
	build/obj/vk_runtime.o \
	build/obj/vk_io_uring.o \
	build/obj/vk_io_coord.o \
	build/obj/vk_expert_pool.o \
	build/obj/ds_engine.o

LIB_OBJS := $(CORE_OBJS) build/obj/stbl_vk_capi.o

all: lib $(SPVS) build/vk_kernel_test build/ds_cli

lib: $(ENGINE_SPVS) $(LIB_OUT)

build/shaders/%.spv: shaders/%.comp
	@mkdir -p build/shaders
	$(GLSLANG) -V --target-env vulkan1.3 $< -o $@

build/obj/safetensors.o: ../safetensors.cpp ../safetensors.h ../ckpt_native.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/vk_runtime.o: vk_runtime.cpp vk_runtime.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/vk_io_uring.o: vk_io_uring.cpp vk_io_uring.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/vk_io_coord.o: vk_io_coord.cpp vk_io_coord.h vk_io_uring.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/vk_expert_pool.o: vk_expert_pool.cpp vk_expert_pool.h vk_runtime.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/ds_engine.o: ds_engine.cpp ds_engine.h vk_runtime.h vk_io_coord.h vk_expert_pool.h ../safetensors.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/stbl_vk_capi.o: stbl_vk_capi.cpp ds_engine.h ../stbl.h ../safetensors.h
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_OUT): $(LIB_OBJS)
	$(CXX) -shared -Wl,-soname,libstbl-vulkan.so $(LIB_OBJS) -o $@ $(LDFLAGS)

build/vk_kernel_test: vk_kernel_test.cpp build/obj/vk_runtime.o build/obj/vk_io_uring.o build/obj/vk_expert_pool.o vk_runtime.h vk_io_uring.h vk_expert_pool.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) vk_kernel_test.cpp build/obj/vk_runtime.o build/obj/vk_io_uring.o build/obj/vk_expert_pool.o -o $@ $(LDFLAGS)

build/ds_cli: ds_cli.cpp $(CORE_OBJS) ds_engine.h vk_runtime.h vk_io_uring.h vk_io_coord.h vk_expert_pool.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) ds_cli.cpp $(CORE_OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf build $(LIB_OUT)

.PHONY: all lib clean
