WIDE_GDN_LIB := $(MODEL)/kernels_qwen4_wide_gdn.metal
WIDE_GDN_SRC := $(TEST)/test_wide_gdn.cpp $(MODEL)/wide_gdn_projection.cpp $(COMMON) \
    ../compute/dense.cpp ../compute/reference.cpp
WIDE_GDN_SIM := $(TEST)/wide_gdn_sim
WIDE_GDN_DEPS := $(WIDE_GDN_SRC) $(HEADERS) Makefile $(TEST)/wide_gdn.mk $(WIDE_GDN_LIB) ../compute/kernels.metal
WIDE_GDN_ARGS := ../compute/kernels.metal $(WIDE_GDN_LIB) $(TEST)/fixture

.PHONY: test-wide-gdn-host test-wide-gdn-host-sanitize test-wide-gdn-mutations test-wide-gdn bench-wide-gdn
test-wide-gdn-host: $(BUILD)/test_wide_gdn_host
	"$<" $(WIDE_GDN_ARGS)

test-wide-gdn-host-sanitize: $(BUILD)/san_wide_gdn_host
	"$<" $(WIDE_GDN_ARGS)

# Changed copies of the shader and encoder, each of which the host test must catch.
test-wide-gdn-mutations:
	python3 -B $(TEST)/test_wide_gdn_mutations.py --cxx "$(CXX)"

$(BUILD)/san_wide_gdn_host: WIDE_GDN_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
$(BUILD)/test_wide_gdn_host $(BUILD)/san_wide_gdn_host: $(WIDE_GDN_DEPS) $(WIDE_GDN_SIM)/dispatcher.cpp \
    $(WIDE_GDN_SIM)/metal_stdlib | $(BUILD)
	$(CXX) $(FLAGS) $(WIDE_GDN_SAN) -DSTBL_WIDE_GDN_SIM -Wno-attributes -Wno-unknown-pragmas \
	    -I$(WIDE_GDN_SIM) $(WIDE_GDN_SRC) $(WIDE_GDN_SIM)/dispatcher.cpp -o "$@"

$(BUILD)/test_wide_gdn: $(WIDE_GDN_DEPS) ../compute/dispatcher.mm | $(BUILD)
	$(CXX) $(FLAGS) -fobjc-arc $(WIDE_GDN_SRC) ../compute/dispatcher.mm -framework Foundation -framework Metal -o "$@"

test-wide-gdn bench-wide-gdn: $(BUILD)/test_wide_gdn
	"$<" $(WIDE_GDN_ARGS) $(if $(filter bench-wide-gdn,$@),--bench)
