# A second -f fragment for a Linux CPU fixture build. Link a distinct library
# from the same PIC objects as the fixture, without changing their compile flags.
ifndef O
$(error Set O to the directory containing the CPU fixture objects)
endif
MTP_CACHE_OBJS ?= $(addprefix $(O)/,$(notdir $(API:.cpp=.o))) $(O)/mock_dispatcher.o
MTP_CACHE_DIR := $(O)/mtp-cache
-include $(MTP_CACHE_DIR)/probe.d

# The fixture build owns the object recipes. Its .d files tell make when an object
# is older than this checkout, so the probe cannot certify code that was replaced.
# A copied object's .d still names the old directory and would hide its headers.
$(foreach o,$(MTP_CACHE_OBJS),$(if $(filter $(o):,$(file <$(o:.o=.d))),,\
    $(error $(o) needs the .d file of a build in this directory. Rebuild the fixture objects)))
include $(MTP_CACHE_OBJS:.o=.d)
$(MTP_CACHE_OBJS):
	@echo "$@ is missing or older than its sources. Rebuild the fixture objects" >&2; false

.PHONY: mtp-cache-probe
mtp-cache-probe: $(MTP_CACHE_DIR)/probe.so

# Get the C++ labels from the fixture objects so the wrappers use the build's
# libstdc++ ABI. Missing or ambiguous methods must fail the build.
$(MTP_CACHE_DIR)/mtp_cache_symbols.h: $(MTP_CACHE_OBJS) $(TEST)/mtp_cache.mk
	@mkdir -p $(@D)
	nm -g --defined-only $(MTP_CACHE_OBJS) | awk '\
	    $$2 == "T" && match($$3, /(ExpertCache[0-9]+(acquire|wait|release)|MtpDecoder[0-9]+(flush|draft)|Qwen4Decoder[0-9]+(step|forward|rollback)|metal[0-9]+select_routes)E/) { \
	        method = substr($$3, RSTART, RLENGTH - 1); sub(/^.*[0-9]/, "", method); \
	        print "#define TARGET_" method " \"" $$3 "\""; \
	    }' > $@

$(MTP_CACHE_DIR)/probe.o: $(TEST)/mtp_cache_probe.cpp $(MTP_CACHE_DIR)/mtp_cache_symbols.h
	$(CXX) $(FLAGS) -Werror -MMD -MP -fPIC -DSTBL_DECODE_FIXTURE -I$(@D) -c $< -o $@

$(MTP_CACHE_DIR)/probe.so: $(MTP_CACHE_DIR)/probe.o $(MTP_CACHE_OBJS)
	$(CXX) -shared -pthread -Wl,-z,defs $^ -o $@ \
	    $$(nm -u $< | awk '$$2 ~ /^__real_/ { print "-Wl,--wrap=" substr($$2, 8) }')
