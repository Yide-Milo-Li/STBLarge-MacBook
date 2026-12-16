CXX ?= clang++
CXXFLAGS := -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I../stbl
LDFLAGS := -framework Metal -framework Foundation -pthread

TARGET := build/phase0_bench
SRCS := bench/phase0_bench.mm
HDRS := ../stbl/core/f11_format.h

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS) bench/phase0_kernels.metal
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

run: $(TARGET)
	./$(TARGET) --io-file-gb 8 --json ../docs/metal/phase0-m5pro-results.json

clean:
	rm -rf build
