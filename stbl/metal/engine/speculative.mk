# Opt-in two-position verifier. Stage the device decoder missing from the
# Phase 2 checkout in the build tree. Never update the user's branch.
.DEFAULT_GOAL := speculative
include Makefile

BASE := 5fd75a05c4690fee6a98439e8b0acc18a08f31f5
SPEC := $(BUILD)/speculative
REVISION := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
SPEC_FLAGS := -DSTBL_SPEC_REVISION='"$(REVISION)"' -DSTBL_DECODER_REVISION='"$(BASE)"'
OVERLAY := $(SPEC)/$(BASE)
Q := models/qwen4_moe/metal
PORT := $(OVERLAY)/stbl/$(Q)
BACKEND := $(addprefix $(PORT)/,decoder.cpp token_rows.cpp qsa.cpp ple.cpp) $(OVERLAY)/stbl/metal/engine/row_reader.cpp
SOURCES := $(DECODE) $(MODEL)/gated_residual.cpp $(MODEL)/gdn.cpp ../compute/dense.cpp \
    $(MODEL)/reference/host_decode.cpp $(MODEL)/reference/dense_ref.cpp $(MODEL)/speculative.cpp $(MODEL)/mtp.cpp ../../../metal/bench/bench_speculative.cpp \
    ../compute/dispatcher.mm $(TEST)/../compute/host_env.mm
STAGED := $(addprefix stbl/$(Q)/,decoder.cpp decoder.h token_rows.cpp token_rows.h qsa.cpp qsa.h ple.cpp ple.h kernels_qwen4.metal) \
    stbl/metal/engine/row_reader.h stbl/metal/engine/row_reader.cpp
SHADERS := ../compute/kernels.metal ../compute/kernels_dense.metal $(PORT)/kernels_qwen4.metal $(MODEL)/speculative.metal

$(OVERLAY)/ready: speculative.mk speculative-access.patch
	mkdir -p "$(@D)"
	git -C "$$(git rev-parse --show-toplevel)" archive $(BASE) $(STAGED) > "$(@D)/decoder.tar"
	tar -xf "$(@D)/decoder.tar" -C "$(@D)"
	patch -s "$(PORT)/decoder.h" < speculative-access.patch
	touch "$@"

$(SPEC)/bench: $(SOURCES) $(HEADERS) $(TEST)/../compute/host_env.h $(MODEL)/speculative.metal $(OVERLAY)/ready Makefile
	$(CXX) -I$(OVERLAY)/stbl $(FLAGS) $(SPEC_FLAGS) -fobjc-arc $(SOURCES) $(BACKEND) -framework Foundation -framework Metal -o "$@"

$(SPEC)/san: $(SOURCES) $(HEADERS) $(TEST)/../compute/host_env.h $(MODEL)/speculative.metal $(OVERLAY)/ready Makefile
	$(CXX) -I$(OVERLAY)/stbl $(FLAGS) $(SPEC_FLAGS) -fobjc-arc -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    $(SOURCES) $(BACKEND) -framework Foundation -framework Metal -o "$@"

.PHONY: speculative test-speculative test-speculative-sanitize bench-speculative bench-speculative-sweep
speculative: $(SPEC)/bench
test-speculative: $(SPEC)/bench
test-speculative-sanitize: $(SPEC)/san
test-speculative test-speculative-sanitize:
	test -n "$(CKPT)"
	"$<" $(SHADERS) "$(CKPT)" test
CASE ?= story
ORDER ?= ab
REPORT ?= $(SPEC)/$(ORDER)-$(CASE).json
bench-speculative: $(SPEC)/bench
	test -n "$(CKPT)"
	"$<" $(SHADERS) "$(CKPT)" "$(ORDER)" "$(CASE)" "$(REPORT)"
	python3 -B $(TEST)/check_speculative.py "$(REPORT)" --shaders $(SHADERS)

SWEEP ?= $(SPEC)/sweep
bench-speculative-sweep: $(SPEC)/bench
	test -n "$(CKPT)"
	"$<" $(SHADERS) "$(CKPT)" sweep "$(SWEEP)"
	python3 -B $(TEST)/check_speculative.py "$(SWEEP)"/*.json --shaders $(SHADERS)
