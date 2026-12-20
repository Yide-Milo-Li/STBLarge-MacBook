STBL := ../..
BUILD := ../../build/metal/decode
TEST := ../../../tests/metal/decode
MODEL := ../../models/qwen4_moe/metal
FLAGS := -std=c++17 -O2 -Wall -Wextra -pthread -ffp-contract=off -I$(STBL) -I$(TEST)/../compute
COMMON := $(MODEL)/model_shape.cpp ../compute/validate.cpp ../weights/catalog.cpp ../weights/store.cpp ../../safetensors.cpp
STAGE := $(COMMON) ../compute/reference.cpp $(addprefix $(MODEL)/,resident_stage.cpp decode_weights.cpp moe_sublayer_plan.cpp routed_plan.cpp route_select.cpp)
DECODE := $(COMMON) ../compute/reference.cpp $(addprefix $(MODEL)/,resident_stage.cpp decode_weights.cpp \
    moe_sublayer.cpp moe_sublayer_plan.cpp routed_experts.cpp routed_plan.cpp route_select.cpp expert_stream.cpp) \
    $(addprefix ../cache/,expert_cache.cpp slot_table.cpp eviction.cpp posix_files.cpp fault_source.cpp)
REFERENCE := $(addprefix $(MODEL)/reference/,dense_ref.cpp host_decode.cpp) ../compute/reference.cpp \
    $(MODEL)/route_select.cpp $(MODEL)/model_shape.cpp ../../safetensors.cpp
HEADERS := $(wildcard *.h $(MODEL)/*.h $(MODEL)/reference/*.h ../compute/*.h ../weights/*.h ../cache/*.h ../../core/*.h ../../*.h \
    ../../models/qwen4_exp/ngram_hash.h ../../models/qwen4_exp/kq_qsa_*.cuh)
KERNELS := ../compute/kernels.metal $(TEST)/probe.metal
DENSE := $(COMMON) $(addprefix $(MODEL)/,gated_residual.cpp gdn.cpp qsa.cpp ple.cpp route_select.cpp reference/dense_ref.cpp reference/host_decode.cpp) \
    ../compute/dense.cpp ../compute/reference.cpp
ROWS := row_reader.cpp $(MODEL)/token_rows.cpp ../cache/posix_files.cpp ../cache/fault_source.cpp $(REFERENCE)
DENSE_KERNELS := ../compute/kernels.metal ../compute/kernels_dense.metal $(MODEL)/kernels_qwen4.metal
DECODER := $(DECODE) $(addprefix $(MODEL)/,decoder.cpp gated_residual.cpp gdn.cpp qsa.cpp ple.cpp token_rows.cpp \
    reference/dense_ref.cpp reference/host_decode.cpp) ../compute/dense.cpp row_reader.cpp ../cache/route_trace.cpp

.PHONY: test-host test-metal test-guards test-sanitize test-stage test-stage-sanitize converters test-reference \
    test-reference-sanitize test-reference-compare test-dense test-rows test-rows-sanitize decode test-faults faults-run \
    test-api install test-session
$(BUILD):
	mkdir -p "$@"

$(BUILD)/test_shape: $(TEST)/test_shape.cpp $(COMMON) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(COMMON) -o "$@"

test-host: $(BUILD)/test_shape
	"$<" $(TEST)/fixture > $(BUILD)/inventory.txt

converters:
	$(MAKE) -C ../weights host-tools

$(BUILD)/test_stage: $(TEST)/test_stage_host.cpp $(STAGE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $< $(STAGE) -o "$@"

test-stage: $(BUILD)/test_stage converters
	python3 $(TEST)/test_stage_host.py "$<" $(BUILD)/../weights

test-stage-sanitize: converters | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    $(TEST)/test_stage_host.cpp $(STAGE) -o $(BUILD)/san_stage
	python3 $(TEST)/test_stage_host.py $(BUILD)/san_stage $(BUILD)/../weights

test-sanitize: | $(BUILD)
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    $(TEST)/test_shape.cpp $(COMMON) -o $(BUILD)/san_shape
	$(BUILD)/san_shape $(TEST)/fixture > $(BUILD)/san_inventory.txt

$(BUILD)/test_dense_ref $(BUILD)/test_host_decode: $(BUILD)/%: $(TEST)/%.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(REFERENCE) -o "$@"

$(BUILD)/san_dense_ref $(BUILD)/san_host_decode: $(BUILD)/san_%: $(TEST)/test_%.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< $(REFERENCE) -o "$@"

$(BUILD)/host_decode: $(TEST)/host_decode.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(REFERENCE) -o "$@"

# The ordered host reference of the dense operations and the whole-token host decode.
test-reference: $(BUILD)/test_dense_ref $(BUILD)/test_host_decode $(BUILD)/host_decode
	$(BUILD)/test_dense_ref
	$(BUILD)/test_host_decode $(BUILD)/host_decode

test-reference-sanitize: $(BUILD)/san_dense_ref $(BUILD)/san_host_decode $(BUILD)/host_decode
	$(BUILD)/san_dense_ref
	$(BUILD)/san_host_decode $(BUILD)/host_decode

# The host decode against Transformers on a small synthetic model, stream by stream and stage by
# stage. Needs torch and a Transformers release with qwen4_moe on PYTHONPATH.
test-reference-compare: $(BUILD)/host_decode
	python3 $(TEST)/test_reference_compare.py $(BUILD)/host_decode

$(BUILD)/test_metal: $(TEST)/test_metal.cpp $(DECODE) ../compute/dispatcher.mm $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DECODE) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-metal: $(BUILD)/test_metal test-host
	test -n "$(CKPT)"
	python3 $(TEST)/check_headers.py "$(CKPT)" $(BUILD)/inventory.txt
	"$<" $(KERNELS) "$(CKPT)"

test-guards: $(BUILD)/test_metal
	"$<" $(KERNELS) --guards

$(BUILD)/test_dense: $(TEST)/test_dense.cpp $(DENSE) ../compute/dispatcher.mm $(HEADERS) $(DENSE_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DENSE) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# The gated residual on the device. With CKPT and IDS (token IDs, one a line) also every site of
# the checkpoint on the host decode's vectors.
test-dense: $(BUILD)/test_dense
	"$<" $(DENSE_KERNELS) $(if $(CKPT),--ckpt "$(CKPT)" --ids "$(IDS)" $(if $(POSITIONS),--positions $(POSITIONS)))

$(BUILD)/test_rows: $(TEST)/test_rows.cpp $(ROWS) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(ROWS) -o "$@"

$(BUILD)/san_rows: $(TEST)/test_rows.cpp $(ROWS) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< $(ROWS) -o "$@"

# The row reader and a position's token rows. With CKPT and IDS also the checkpoint's rows against
# its mapped bytes and the host decode.
ROWARGS = $(if $(CKPT),--ckpt "$(CKPT)" --ids "$(IDS)" $(if $(POSITIONS),--positions $(POSITIONS)) $(if $(ANY_SHAPE),--any-shape))
test-rows: $(BUILD)/test_rows
	"$<" $(ROWARGS)

test-rows-sanitize: $(BUILD)/san_rows
	"$<" $(ROWARGS)

$(BUILD)/decode: $(TEST)/decode.cpp $(DECODER) ../compute/dispatcher.mm $(HEADERS) $(TEST)/dense_checks.h $(DENSE_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DECODER) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# Whole tokens on the device from the token IDs in IDS (one a line). MODE=correct checks every
# operation of every CHECK_EVERY'th position against the host reference; MODE=time times the
# tokens. ARGS passes further options of tests/metal/decode/decode.cpp.
decode: $(BUILD)/decode
	test -n "$(CKPT)" && test -n "$(IDS)"
	"$<" $(DENSE_KERNELS) --ckpt "$(CKPT)" --ids "$(IDS)" --mode $(or $(MODE),correct) \
	    $(if $(TOKENS),--tokens $(TOKENS)) $(if $(CHECK_EVERY),--check-every $(CHECK_EVERY)) $(ARGS)

# The decoder's faults, one a run, over the first tokens of IDS: a slot load that fails, ends
# short, returns other bytes or stalls (at position 0, where no expert is cached), a row read
# that fails, ends short or stalls, an early release and a completion that is not reported.
# A fault the run survives must leave the bits of the clean run.
FAULT_BIN ?= "$(BUILD)/decode"
FAULT_LAYER ?= 17
FAULT_DIR := $(BUILD)/faults
FAULT_RUN = $(FAULT_BIN) $(DENSE_KERNELS) --ckpt "$(CKPT)" --ids "$(IDS)" --tokens 6 --no-host --check-every 6 $(ARGS)
test-faults: $(BUILD)/decode faults-run
faults-run:
	test -n "$(CKPT)" && test -n "$(IDS)"
	mkdir -p "$(FAULT_DIR)"
	$(FAULT_RUN) --routes "$(FAULT_DIR)/routes" --digest "$(FAULT_DIR)/clean"
	set -e; for f in read_error:0:$(FAULT_LAYER) short_read:0:$(FAULT_LAYER) flip:0:$(FAULT_LAYER) \
	    "stall:0:$(FAULT_LAYER):1500 --slot-wait 300" row_error:1:1 row_short:1:0 "row_stall:1:1:1500 --row-wait 300" \
	    wait:1:$(FAULT_LAYER) wait:1:0; do \
	    $(FAULT_RUN) --fault-routes "$(FAULT_DIR)/routes" --fault $$f; done
	set -e; for f in stall:0:$(FAULT_LAYER):400 row_stall:1:0:400 early_release:1:$(FAULT_LAYER); do \
	    $(FAULT_RUN) --fault-routes "$(FAULT_DIR)/routes" --fault $$f --digest "$(FAULT_DIR)/faulted"; \
	    cmp "$(FAULT_DIR)/clean" "$(FAULT_DIR)/faulted"; done

# The session runner of Phase 4.2.2 (tests/metal/decode/run_decode_session.py) against a stand-in
# for the decode tool: Python only, on any host.
test-session: | $(BUILD)
	python3 -B $(TEST)/test_decode_session.py --tmp $(BUILD)/session-test

API := stbl_api.cpp $(DECODER)
$(BUILD)/test_api: $(TEST)/test_api.cpp $(API) ../compute/dispatcher.mm $(HEADERS) $(DENSE_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# The C entry points stbl/run.py binds, over the first 16 token IDs of IDS.
test-api: $(BUILD)/test_api
	test -n "$(CKPT)" && test -n "$(IDS)"
	STBL_METAL_ROOT="$(abspath $(STBL))" "$<" "$(CKPT)" "$(IDS)"

$(BUILD)/libstbl_metal.so: $(API) ../compute/dispatcher.mm $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc -fPIC -shared $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# The engine library where stbl/run.py loads it. On Apple Silicon only: elsewhere stbl/libstbl.so
# is the CUDA engine's, which the top-level Makefile builds.
install: $(BUILD)/libstbl_metal.so
	test "$$(uname -s)" = Darwin
	cp "$<" $(STBL)/libstbl.so
