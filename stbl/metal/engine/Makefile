STBL := ../..
# The session tests deliberately detect sibling measurements, including the
# stand-ins used by other goals. Keep the busy-machine check enabled.
ifneq ($(filter test-phase5-host test-session test-suite-session test-suite-check3 test-faults check1 check2 check3,$(MAKECMDGOALS)),)
.NOTPARALLEL:
endif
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
    ../../models/qwen4_exp/ngram_hash.h ../../models/qwen4_exp/kq_qsa_*.cuh $(TEST)/*.h $(TEST)/../compute/*.h)
KERNELS := ../compute/kernels.metal $(TEST)/probe.metal
DENSE := $(COMMON) $(addprefix $(MODEL)/,gated_residual.cpp gated_residual_columns.cpp gdn.cpp qsa.cpp ple.cpp \
    route_select.cpp reference/dense_ref.cpp reference/host_decode.cpp) \
    ../compute/dense.cpp ../compute/reference.cpp
ROWS := row_reader.cpp $(MODEL)/token_rows.cpp ../cache/posix_files.cpp ../cache/fault_source.cpp $(REFERENCE)
DENSE_KERNELS := ../compute/kernels.metal ../compute/kernels_dense.metal $(MODEL)/kernels_qwen4.metal
COLUMN_KERNELS := ../compute/kernels_columns.metal $(MODEL)/kernels_qwen4_columns.metal
FORWARD_KERNELS := $(COLUMN_KERNELS) $(MODEL)/kernels_qwen4_gdn_columns.metal $(MODEL)/kernels_qwen4_mtp.metal
COLUMN_ARGS = $(if $(filter command line,$(origin COLUMNS)),--columns "$(COLUMNS)" \
    --column-library $(firstword $(COLUMN_KERNELS)) --qwen4-columns $(lastword $(COLUMN_KERNELS)))
DECODER := $(DECODE) $(addprefix $(MODEL)/,decoder.cpp forward.cpp gated_residual.cpp gdn.cpp qsa.cpp ple.cpp token_rows.cpp \
    gated_residual_columns.cpp gdn_columns.cpp qsa_columns.cpp ple_columns.cpp mtp_decoder.cpp \
    reference/dense_ref.cpp reference/host_decode.cpp) ../compute/dense.cpp row_reader.cpp ../cache/route_trace.cpp
DECODER += $(MODEL)/layer_prefill.cpp

.PHONY: test-host test-metal test-guards test-sanitize test-stage test-stage-sanitize converters test-reference \
    test-reference-sanitize test-reference-compare test-dense test-rows test-rows-sanitize decode test-faults faults-run \
    test-api install test-session resident-session test-capacity-script test-resident \
    test-suite-entry test-suite-session test-suite-check3 check1 check2 check3
$(BUILD):
	mkdir -p "$@"

$(BUILD)/test_shape: $(TEST)/test_shape.cpp $(COMMON) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(COMMON) -o "$@"

test-host: $(BUILD)/test_shape
	"$<" $(TEST)/fixture > $(BUILD)/inventory.txt
	"$<" $(TEST)/fixture --mtp > $(BUILD)/mtp.txt
	python3 -B $(TEST)/test_forward_cost.py $(BUILD)/mtp.txt
	python3 -B $(TEST)/test_forward_profile.py
	python3 -B $(TEST)/test_draft_experiment.py

.PHONY: test-mtp-headers
test-mtp-headers: test-host
	test -n "$(CKPT)"
	python3 -B $(TEST)/check_headers.py "$(CKPT)" $(BUILD)/inventory.txt --mtp $(BUILD)/mtp.txt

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
	$(BUILD)/san_shape $(TEST)/fixture --mtp > $(BUILD)/san_mtp.txt

$(BUILD)/test_dense_ref $(BUILD)/test_host_decode: $(BUILD)/%: $(TEST)/%.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(REFERENCE) -o "$@"

$(BUILD)/san_dense_ref $(BUILD)/san_host_decode: $(BUILD)/san_%: $(TEST)/test_%.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< $(REFERENCE) -o "$@"

$(BUILD)/host_decode: $(TEST)/host_decode.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< $(REFERENCE) -o "$@"

# Test-only CPU adapter. Never install it as the device library.
$(BUILD)/host_draft.so: $(TEST)/host_draft_api.cpp $(REFERENCE) $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fPIC -shared $< $(REFERENCE) -o "$@"

.PHONY: test-draft-entry
test-draft-entry: $(BUILD)/host_draft.so $(BUILD)/test_host_decode $(BUILD)/host_decode
	$(MAKE) -C ../cache ../../build/metal/cache/cache_sim
	python3 -B $(TEST)/test_draft_entry.py $(BUILD) ../../build/metal/cache/cache_sim

.PHONY: test-draft-experiment
test-draft-experiment: $(BUILD)/host_draft.so $(BUILD)/test_host_decode
	mkdir -p "$(BUILD)/draft-experiment"
	$(BUILD)/test_host_decode --draft "$(BUILD)/draft-experiment"
	python3 -B $(TEST)/test_draft_experiment.py --lib "$(BUILD)/host_draft.so" --ckpt "$(BUILD)/draft-experiment"

# What a rollback teaches the draft rule, and the refused candidate dump. test_device_draft.py runs the same check on the device library.
.PHONY: test-draft-outcome
test-draft-outcome: $(BUILD)/host_draft.so $(BUILD)/test_host_decode
	mkdir -p "$(BUILD)/draft-outcome"
	$(BUILD)/test_host_decode --draft "$(BUILD)/draft-outcome"
	python3 -B $(TEST)/test_draft_outcome.py --lib "$(BUILD)/host_draft.so" --ckpt "$(BUILD)/draft-outcome"

# The ordered host reference of the dense operations and the whole-token host decode.
test-reference: $(BUILD)/test_dense_ref $(BUILD)/test_host_decode $(BUILD)/host_decode
	$(BUILD)/test_dense_ref
	$(BUILD)/test_host_decode $(BUILD)/host_decode
	$(BUILD)/test_host_decode --draft
	python3 -B $(TEST)/test_selection_gap.py

test-reference-sanitize: $(BUILD)/san_dense_ref $(BUILD)/san_host_decode $(BUILD)/host_decode
	$(BUILD)/san_dense_ref
	$(BUILD)/san_host_decode $(BUILD)/host_decode
	$(BUILD)/san_host_decode --draft

# The host decode against Transformers on a small synthetic model, stream by stream and stage by
# stage. Needs torch and a Transformers release with qwen4_moe on PYTHONPATH.
test-reference-compare: $(BUILD)/host_decode
	python3 $(TEST)/test_reference_compare.py $(BUILD)/host_decode

# The draft head against Transformers' MtpModel on such a model, with the same needs. A capture
# made where torch is installed can be checked elsewhere: see the test's own text.
.PHONY: test-draft-reference
test-draft-reference: $(BUILD)/host_decode
	python3 $(TEST)/test_draft_reference.py $(BUILD)/host_decode

$(BUILD)/test_metal: $(TEST)/test_metal.cpp $(DECODE) ../compute/dispatcher.mm $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DECODE) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-metal: $(BUILD)/test_metal test-host
	test -n "$(CKPT)"
	python3 $(TEST)/check_headers.py "$(CKPT)" $(BUILD)/inventory.txt
	"$<" $(KERNELS) "$(CKPT)"

test-guards: $(BUILD)/test_metal
	"$<" $(KERNELS) --guards

$(BUILD)/test_dense: $(TEST)/test_dense.cpp $(DENSE) ../compute/dispatcher.mm $(HEADERS) $(DENSE_KERNELS) $(COLUMN_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DENSE) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# COLUMNS checks widths 1 through N with distinct inputs per position. CKPT adds every
# matrix and site. With IDS (token IDs, one a line) also check the host decode's vectors.
test-dense: $(BUILD)/test_dense
	"$<" $(DENSE_KERNELS) $(if $(CKPT),--ckpt "$(CKPT)" --ids "$(IDS)" $(if $(POSITIONS),--positions $(POSITIONS))) \
	    $(COLUMN_ARGS)

# Candidate BF16 projections that read each weight once for all columns, against single projections.
# bench-bf16-tiles takes the measurement lock, needs no checkpoint and writes TILES_JSON.
TILE_KERNELS := $(DENSE_KERNELS) ../compute/kernels_columns.metal ../compute/kernels_bf16_tiles.metal
TILES_JSON ?= $(BUILD)/bf16-tiles.json
.PHONY: test-bf16-tiles bench-bf16-tiles
$(BUILD)/test_bf16_tiles: $(TEST)/test_bf16_tiles.cpp ../compute/bf16_tiles.cpp $(DENSE) ../compute/dispatcher.mm $(HEADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< ../compute/bf16_tiles.cpp $(DENSE) ../compute/dispatcher.mm \
	    -framework Foundation -framework Metal -o "$@"

test-bf16-tiles: $(BUILD)/test_bf16_tiles
	"$<" $(TILE_KERNELS) $(if $(CKPT),--ckpt "$(CKPT)")

bench-bf16-tiles: $(BUILD)/test_bf16_tiles
	"$<" $(TILE_KERNELS) --time --json "$(TILES_JSON)" $(ARGS)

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

$(BUILD)/decode: $(TEST)/decode.cpp $(DECODER) ../compute/dispatcher.mm $(HEADERS) $(DENSE_KERNELS) $(FORWARD_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(DECODER) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# Whole tokens on the device from the token IDs in IDS (one a line). MODE=correct checks every
# operation of every CHECK_EVERY'th position against the host reference; MODE=time times the
# tokens. ARGS passes further options of tests/metal/decode/decode.cpp.
ifneq ($(strip $(FORWARD)$(ROLLBACK)$(DRAFT)),)
# Exercise the installed ABI as well as the decoder's standalone --forward mode.
decode: $(BUILD)/libstbl_metal.so
	test -n "$(CKPT)" && test -n "$(IDS)" && test "$(or $(MODE),correct)" = correct
	STBL_METAL_ROOT="$(abspath $(STBL))" python3 -B $(TEST)/check_forward.py --lib "$<" --ckpt "$(CKPT)" --ids "$(IDS)" \
	    --forward "$(or $(FORWARD),8)" --rollback "$(or $(ROLLBACK),none)" --draft "$(or $(DRAFT),0)" \
	    $(if $(TOKENS),--tokens $(TOKENS)) $(ARGS)
else
decode: $(BUILD)/decode
	test -n "$(CKPT)" && test -n "$(IDS)"
	"$<" $(DENSE_KERNELS) --ckpt "$(CKPT)" --ids "$(IDS)" --mode $(or $(MODE),correct) \
	    $(if $(TOKENS),--tokens $(TOKENS)) $(if $(CHECK_EVERY),--check-every $(CHECK_EVERY)) $(ARGS)
endif

# The decoder's faults, one a run, over the first tokens of IDS: a slot load that fails, ends
# short, returns other bytes or stalls (at position 0, where no expert is cached), a row read
# that fails, ends short or stalls, an early release, a completion that is not reported, and a
# binding replaced between encode and commit. A fault the run survives must leave the bits of the
# clean run. After one that fails a token the decoder starts over and must give them as well,
# unless a completion was not reported.
FAULT_BIN ?= "$(BUILD)/decode"
FAULT_LAYER ?= 17
FAULT_DIR := $(BUILD)/faults
FAULT_NEXT = $(or $(FORWARD),1)
FAULT_RUN = $(FAULT_BIN) $(DENSE_KERNELS) --ckpt "$(CKPT)" --ids "$(IDS)" --no-host --check-every 6 \
    $(if $(FORWARD),--tokens 16 --forward $(FORWARD),--tokens 6) $(ARGS)
test-faults: $(BUILD)/decode faults-run
faults-run:
	test -n "$(CKPT)" && test -n "$(IDS)"
	mkdir -p "$(FAULT_DIR)"
	$(FAULT_RUN) --routes "$(FAULT_DIR)/routes" --digest "$(FAULT_DIR)/clean"
	set -e; for f in read_error:0:$(FAULT_LAYER) short_read:0:$(FAULT_LAYER) flip:0:$(FAULT_LAYER) \
	    "stall:0:$(FAULT_LAYER):1500 --slot-wait 300" row_error:$(FAULT_NEXT):1 row_short:$(FAULT_NEXT):0 \
	    "row_stall:$(FAULT_NEXT):$(if $(FORWARD),0,1):1500 --row-wait 300" nonfinite:0:0; do \
	    $(FAULT_RUN) --fault-routes "$(FAULT_DIR)/routes" --fault $$f --digest "$(FAULT_DIR)/again"; \
	    cmp "$(FAULT_DIR)/clean" "$(FAULT_DIR)/again"; done
	set -e; for f in wait:$(FAULT_NEXT):$(FAULT_LAYER) wait:$(FAULT_NEXT):0; do $(FAULT_RUN) --fault $$f; done
	set -e; for f in read_error:0:0 short_read:0:0 flip:0:0 "stall:0:0:1500 --slot-wait 300" wait:0:1; do \
	    $(FAULT_RUN) --oracle "$(FAULT_DIR)/routes" --fault-routes "$(FAULT_DIR)/routes" --fault $$f; \
	    $(FAULT_RUN) --prefetch-fill --fault-routes "$(FAULT_DIR)/routes" --fault $$f; done
	set -e; for f in stall:0:$(FAULT_LAYER):400 row_stall:$(FAULT_NEXT):0:400 early_release:$(FAULT_NEXT):$(FAULT_LAYER); do \
	    $(FAULT_RUN) --fault-routes "$(FAULT_DIR)/routes" --fault $$f --digest "$(FAULT_DIR)/faulted"; \
	    cmp "$(FAULT_DIR)/clean" "$(FAULT_DIR)/faulted"; done
	set -e; for count in 1 2; do \
	    $(FAULT_RUN) --stale-binding $(FAULT_NEXT):$(FAULT_LAYER):$$count --digest "$(FAULT_DIR)/rebuilt"; \
	    cmp "$(FAULT_DIR)/clean" "$(FAULT_DIR)/rebuilt"; done
ifneq ($(strip $(FORWARD)),)
	$(FAULT_RUN) --fault row_stall:$(FAULT_NEXT):1:6000 --row-wait 300
endif

# The session runner of Phase 4.2.2 (tests/metal/decode/run_decode_session.py) against a stand-in
# for the decode tool: Python only, on any host.
test-session: | $(BUILD)
	python3 -B $(TEST)/test_decode_session.py --tmp $(BUILD)/session-test

# Phase 4.2.4: the same tokens with every main expert resident and with 67%, 40% and 20% of them
# cached, for a machine whose memory holds them all. At 100% the experts are loaded before the
# first token and a demand read fails the run. MOST_SLOTS skips the capacities above it, which is
# how the command is tried on a machine that holds fewer.
EXPERTS ?= 10240
resident-session: $(BUILD)/decode
	test -n "$(CKPT)" && test -n "$(IDS)"
	python3 -B $(TEST)/run_decode_capacity.py --decode "$<" --kernels $(DENSE_KERNELS) --ckpt "$(CKPT)" --ids "$(IDS)" \
	    --tokens $(or $(TOKENS),2108) --forced $(or $(FORCED),60) --experts $(EXPERTS) --fractions 1 0.67 0.4 0.2 \
	    $(if $(MOST_SLOTS),--most-slots $(MOST_SLOTS)) --warm-positions $(or $(WARM),260) --json $(BUILD)/resident-session.json $(ARGS)

# The same on a machine that cannot hold the model's experts: a small model (4 layers of 32
# experts) that the decode tool writes and the converters turn into a store, decoded on the device
# with every expert loaded first. Every operation is checked against the host reference and a
# demand read fails the run; a load that fails, ends short or returns other bytes fails the
# preload; then the session above runs at every share of its 128 experts.
FIXTURE := $(BUILD)/fixture/ckpt
FIXTURE_RUN = "$(BUILD)/decode_fixture" $(DENSE_KERNELS) --any-shape --ckpt "$(FIXTURE)" --ids "$(FIXTURE)/ids.txt" --context 64 --capacity 128
$(BUILD)/decode_fixture: $(TEST)/decode.cpp $(DECODER) ../compute/dispatcher.mm $(HEADERS) $(DENSE_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE -fobjc-arc $< $(DECODER) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-resident: $(BUILD)/decode_fixture converters
	rm -rf "$(BUILD)/fixture" && mkdir -p "$(FIXTURE)"
	"$<" $(DENSE_KERNELS) --ckpt "$(FIXTURE)" --write-fixture
	python3 -B $(TEST)/convert_fixture.py $(BUILD)/../weights "$(FIXTURE)"
	$(FIXTURE_RUN) --preload
	$(FIXTURE_RUN) --tokens 3 --no-host --check-every 3 --routes "$(BUILD)/fixture/routes"
	set -e; for f in read_error short_read flip; do \
	    $(FIXTURE_RUN) --tokens 3 --no-host --preload --fault $$f:0:2 --fault-routes "$(BUILD)/fixture/routes"; done
	python3 -B $(TEST)/run_decode_capacity.py --decode "$<" --kernels $(DENSE_KERNELS) --ckpt "$(FIXTURE)" --ids "$(FIXTURE)/ids.txt" \
	    --tokens 40 --context 64 --experts 128 --fractions 1 0.67 0.4 0.2 --warm-positions 8 --warm-seconds 0 --args="--any-shape" \
	    --json "$(BUILD)/fixture/resident-session.json"

# The capacity script's own options against a stand-in for the decode tool: Python only.
test-capacity-script: | $(BUILD)
	python3 -B $(TEST)/test_decode_capacity.py --tmp $(BUILD)/capacity-test

API := stbl_api.cpp $(DECODER)
.PHONY: test-attention-columns test-gdn-columns
test-attention-columns: COLUMN_SOURCES := $(MODEL)/qsa_columns.cpp $(MODEL)/ple_columns.cpp
test-gdn-columns: COLUMN_SOURCES := $(MODEL)/gdn_columns.cpp
test-gdn-columns: $(MODEL)/kernels_qwen4_gdn_columns.metal
test-attention-columns test-gdn-columns: $(DENSE_KERNELS) ../compute/kernels_columns.metal | $(BUILD)
	$(CXX) $(FLAGS) $(if $(MOCK_DISPATCHER),$(MOCK_FLAGS),-fobjc-arc) $(TEST)/$(subst -,_,$@).cpp \
	    $(DENSE) $(COLUMN_SOURCES) \
	    $(if $(MOCK_DISPATCHER),"$(MOCK_DISPATCHER)",../compute/dispatcher.mm -framework Foundation -framework Metal) \
	    -o "$(BUILD)/$(subst -,_,$@)"
	$(if $(MOCK_DISPATCHER),MOCK_KERNEL_SHA=1) "$(BUILD)/$(subst -,_,$@)" $(DENSE_KERNELS) ../compute/kernels_columns.metal \
	    $(if $(filter test-gdn-columns,$@),$(MODEL)/kernels_qwen4_gdn_columns.metal)

# Use the converted wide fixture for the restricted head and 128-key boundary.
# A local CPU dispatcher can run the same check without the Apple frameworks.
.PHONY: test-mtp-decoder
test-mtp-decoder: $(DENSE_KERNELS) $(FORWARD_KERNELS) | $(BUILD)
	test -n "$(CKPT)"
ifneq ($(strip $(MOCK_DISPATCHER)),)
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE $(MOCK_FLAGS) $(TEST)/test_mtp_decoder.cpp $(DECODER) \
	    "$(MOCK_DISPATCHER)" -o "$(BUILD)/test_mtp_decoder"
	MOCK_KERNEL_SHA=1 "$(BUILD)/test_mtp_decoder" $(DENSE_KERNELS) "$(CKPT)"
else
	$(CXX) $(FLAGS) -DSTBL_DECODE_FIXTURE -fobjc-arc $(TEST)/test_mtp_decoder.cpp $(DECODER) \
	    ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$(BUILD)/test_mtp_decoder"
	"$(BUILD)/test_mtp_decoder" $(DENSE_KERNELS) "$(CKPT)"
endif

$(BUILD)/test_api: $(TEST)/test_api.cpp $(API) ../compute/dispatcher.mm $(HEADERS) $(DENSE_KERNELS) $(FORWARD_KERNELS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $< $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# The C entry points stbl/run.py binds, over the first 16 token IDs of IDS.
test-api: $(BUILD)/test_api
	test -n "$(CKPT)" && test -n "$(IDS)"
	STBL_METAL_ROOT="$(abspath $(STBL))" "$<" "$(CKPT)" "$(IDS)"

.PHONY: test-state test-server-entry test-mtp-store
test-mtp-store: $(BUILD)/test_api
	test -n "$(CKPT)"
	STBL_METAL_ROOT="$(abspath $(STBL))" "$<" "$(CKPT)" "$(CKPT)/ids.txt" --mtp-store

# test-api, then a session saved and continued on each side of the position where the indexer
# starts to select. IDS is cycled to reach it: 2,052 positions for the production shape.
test-state: $(BUILD)/test_api
	test -n "$(CKPT)" && test -n "$(IDS)"
	STBL_METAL_ROOT="$(abspath $(STBL))" "$<" "$(CKPT)" "$(IDS)" --state-boundary

test-server-entry: | $(BUILD)
	python3 -B $(TEST)/test_server_entry.py

.PHONY: test-server-http
test-server-http:
	python3 -B $(TEST)/test_server_http.py --mock

# The editable install keeps both shader trees beside the library. The old build
# target is also used directly by the device checks.
SHADERS := $(wildcard ../compute/*.metal $(MODEL)/*.metal)
$(BUILD)/libstbl-metal.dylib $(BUILD)/libstbl_metal.so: $(API) ../compute/dispatcher.mm $(HEADERS) $(SHADERS) Makefile | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc -fPIC -dynamiclib $(API) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

# A previous install may have left the destination pointing at CUDA's filename.
# Replace the directory entry itself, only once the library and tools are ready.
.PHONY: check-metal-host
check-metal-host:
	test "$$(uname -s)" = Darwin && test "$$(uname -m)" = arm64

$(BUILD)/libstbl-metal.dylib: | check-metal-host
install: $(BUILD)/libstbl-metal.dylib
	$(MAKE) -C ../weights host-tools verify-tool
	printf '%s\n' $(patsubst ../compute/%,metal/compute/%,$(patsubst ../../%,%,$(SHADERS))) > "$(BUILD)/shaders.list"
	set -e; tmp=$$(mktemp "$(STBL)/.libstbl-metal.XXXXXXXX"); trap 'rm -f "$$tmp"' EXIT; \
	    cp -p "$<" "$$tmp"; \
	    python3 -c 'import os, sys; os.replace(*sys.argv[1:])' "$$tmp" "$(STBL)/libstbl-metal.dylib"

.PHONY: test-metal-install
test-metal-install: converters
	$(MAKE) -C ../weights verify-tool
	python3 -B $(TEST)/test_metal_install.py

# Phase 4.3. scripts/bench_suite.py run whole over a stand-in that has the entry points
# stbl_api.cpp defines and no others: a library that lacks one the suite binds fails here, not on
# the device. Python and NumPy only.
test-suite-entry: | $(BUILD)
	python3 -B $(TEST)/test_suite_entry.py --tmp $(BUILD)/suite-entry-test

# The session script of checks 1 and 2 (tests/metal/decode/run_suite_session.py) against
# stand-ins for the suite, run.py and compare.py. NumPy enables the logit checks.
test-suite-session: | $(BUILD)
	python3 -B $(TEST)/test_suite_session.py --tmp $(BUILD)/suite-session-test

# The same script over the real bench_suite.py and a stand-in engine: Check 3, its recovery, and
# what must not pass as a clean session. Python, NumPy and git.
test-suite-check3:
	python3 -B $(TEST)/test_suite_check3.py
	python3 -B $(TEST)/test_suite_guards.py

# Checks 1 and 2 of CONTRIBUTING.md on the installed library (make install), recorded in SESSION:
# the revision, the machine, the settings, and for check 2 two rounds of both samples in
# alternating order. ARGS=--compare-drafts pairs both modes. CKPT and BENCH are absolute paths. BENCH is the sample
# directory of `scripts/bench_suite.py fetch` and `build` for this model. A new session needs a
# new SESSION directory.
SESSION ?= $(abspath $(BUILD))/suite-session
check1:
	test -n "$(CKPT)"
	python3 -B $(TEST)/run_suite_session.py check1 --out "$(SESSION)" --model "$(CKPT)" $(ARGS)

check2:
	test -n "$(CKPT)" && test -n "$(BENCH)"
	python3 -B $(TEST)/run_suite_session.py run --out "$(SESSION)" --bench "$(BENCH)" --model "$(CKPT)" $(ARGS)
	python3 -B $(TEST)/run_suite_session.py check "$(SESSION)"

# The full suite owns its output directory and always pairs drafts off and on.
FULL_SESSION ?= $(abspath $(BUILD))/suite-full
check3:
	test -n "$(CKPT)" && test -n "$(BENCH)"
	python3 -B $(TEST)/run_suite_session.py check3 --out "$(FULL_SESSION)" --bench "$(BENCH)" --model "$(CKPT)" $(ARGS)
	python3 -B $(TEST)/run_suite_session.py check "$(FULL_SESSION)" --require-valid-timing

include $(TEST)/layer_prefill.mk
include $(TEST)/prefill_batch_lookup.mk
include $(TEST)/prefill_fast_plan.mk
include $(TEST)/prefill_span.mk
include $(TEST)/prefill_reduce.mk
include $(TEST)/prefill.mk
include $(TEST)/forward_f11_columns.mk
include $(TEST)/dense_host.mk
include $(TEST)/wide_gdn.mk
include $(TEST)/wide_f11.mk
include $(TEST)/wide_gdn_schedule.mk

.PHONY: test-phase5-host
test-phase5-host: test-host test-reference test-prefill test-draft-entry test-draft-experiment test-draft-outcome \
    test-server-entry test-server-http test-capacity-script test-suite-entry test-suite-session test-suite-check3
