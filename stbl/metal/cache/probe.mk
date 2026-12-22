STBL_DIR := ../..
BUILD_DIR := ../../build/metal/cache
COMPUTE_DIR := ../compute
WEIGHTS_DIR := ../weights
QWEN4_METAL_DIR := ../../models/qwen4_moe/metal
TEST_COMPUTE_DIR := ../../../tests/metal/compute
TEST_CACHE_DIR := ../../../tests/metal/cache
BENCH_DIR := ../../../metal/bench
DOCS_DIR := ../../../docs/metal

CXX ?= clang++
ARCH_CRC := $(if $(filter aarch64 arm64,$(shell uname -m)),-march=armv8-a+crc)

BASE_CXXFLAGS := -O2 -std=c++17 -pthread -Wall -Wextra $(ARCH_CRC) -ffp-contract=off \
	-I$(STBL_DIR) -I$(TEST_COMPUTE_DIR)
OBJCXX_FLAGS := $(BASE_CXXFLAGS) -fobjc-arc

REPO_REV := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)$(if $(shell git --no-optional-locks status --porcelain --untracked-files=no 2>/dev/null | head -n 1),-dirty)
quote = '$(subst ','"'"',$(1))'
CKPT_CLEAN = $(shell printf '%s' $(call quote,$(CKPT)) | sed 's:/*$$::')
F11_DIR ?= $(CKPT_CLEAN).f11
F11RES_DIR ?= $(CKPT_CLEAN).f11res
KERNELS ?= $(COMPUTE_DIR)/kernels.metal
M6_SECONDS ?= 600
REPORT_JSON := $(DOCS_DIR)/phase3-m5pro-probe.json

# Every header a source here may include, so an edit to one rebuilds the probe.
PROBE_HDRS := $(wildcard $(BENCH_DIR)/phase3_probe_*.h $(COMPUTE_DIR)/*.h $(WEIGHTS_DIR)/*.h $(QWEN4_METAL_DIR)/*.h \
	$(STBL_DIR)/core/*.h $(STBL_DIR)/*.h $(TEST_COMPUTE_DIR)/report.h $(TEST_COMPUTE_DIR)/host_env.h)

PROBE_SRCS := $(COMPUTE_DIR)/reference.cpp $(COMPUTE_DIR)/validate.cpp \
	$(QWEN4_METAL_DIR)/routed_plan.cpp \
	$(QWEN4_METAL_DIR)/routed_experts.cpp \
	$(QWEN4_METAL_DIR)/route_select.cpp \
	$(QWEN4_METAL_DIR)/moe_sublayer_plan.cpp \
	$(QWEN4_METAL_DIR)/resident_stage.cpp \
	$(QWEN4_METAL_DIR)/moe_sublayer.cpp \
	$(WEIGHTS_DIR)/store.cpp \
	$(WEIGHTS_DIR)/catalog.cpp \
	$(STBL_DIR)/safetensors.cpp

.PHONY: all build probe check clean

all: build

$(BUILD_DIR):
	@mkdir -p "$@"

$(BUILD_DIR)/probe_dispatcher.o: $(COMPUTE_DIR)/dispatcher.mm $(PROBE_HDRS) probe.mk | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c "$(COMPUTE_DIR)/dispatcher.mm" -o "$@"

$(BUILD_DIR)/probe_host_env.o: $(TEST_COMPUTE_DIR)/host_env.mm $(TEST_COMPUTE_DIR)/host_env.h $(TEST_COMPUTE_DIR)/report.h probe.mk | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -c "$(TEST_COMPUTE_DIR)/host_env.mm" -o "$@"

$(BUILD_DIR)/phase3_bench: $(BENCH_DIR)/phase3_bench.mm $(PROBE_HDRS) $(PROBE_SRCS) $(BUILD_DIR)/probe_dispatcher.o $(BUILD_DIR)/probe_host_env.o probe.mk | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) -DSTBL_REPO_REVISION='"$(REPO_REV)"' \
		"$(BENCH_DIR)/phase3_bench.mm" \
		"$(BUILD_DIR)/probe_dispatcher.o" \
		"$(BUILD_DIR)/probe_host_env.o" \
		$(PROBE_SRCS) \
		-framework Foundation -framework Metal -o "$@"

build: $(BUILD_DIR)/phase3_bench

define ASSEMBLE_PY
import json, pathlib, sys

bdir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])

m5p = json.loads((bdir / "probe-m5.json").read_text(encoding="utf-8"))
m1p = json.loads((bdir / "probe-m1.json").read_text(encoding="utf-8"))
fwdp = json.loads((bdir / "probe-fwd.json").read_text(encoding="utf-8"))
revp = json.loads((bdir / "probe-rev.json").read_text(encoding="utf-8"))
m6p = json.loads((bdir / "probe-m6.json").read_text(encoding="utf-8"))

m1 = m1p["m1"]
m2_fwd, m2_rev = fwdp["m2"], revp["m2"]
m3_fwd, m3_rev = fwdp["m3"], revp["m3"]
m4_fwd, m4_rev = fwdp["m4"], revp["m4"]
m5 = m5p["m5"]
m6 = m6p["m6"]

cont_bind = [c for c in m1["cells"] if c["gpu_contended"] and c["method"] == "bind_f11_k_block"]
cont_crc = [c for c in m1["cells"] if c["gpu_contended"] and c["method"] == "crc32c"]
best_bind = max(cont_bind, key=lambda c: c["slots_per_s"])
best_crc = max(cont_crc, key=lambda c: c["slots_per_s"])
keeps_pace = any(c["slots_per_s"] >= 3177.0 and c["gpu_retention"] >= 0.95 for c in cont_bind)
dec_a = {
    "decision": "full_scan_keeps_pace" if keeps_pace else "crc_check_needed",
    "drive_reference_slots_per_s": 3177.0,
    "drive_reference_gbps": 13.9,
    "min_required_gpu_retention": 0.95,
    "bind_best_contended_slots_per_s": best_bind["slots_per_s"],
    "bind_best_contended_gbps": best_bind["packed_gbps"],
    "bind_best_threads": best_bind["threads"],
    "bind_best_gpu_retention": best_bind["gpu_retention"],
    "crc_best_contended_slots_per_s": best_crc["slots_per_s"],
    "crc_best_contended_gbps": best_crc["packed_gbps"],
    "crc_best_threads": best_crc["threads"],
    "crc_best_gpu_retention": best_crc["gpu_retention"],
    "rationale": (
        f"Contended bind_f11_k_block peaks at {best_bind['slots_per_s']:.1f} slots/s "
        f"({best_bind['packed_gbps']:.2f} GB/s, {best_bind['threads']}T, "
        f"GPU retention {best_bind['gpu_retention']*100:.1f}%) vs drive 3177 slots/s (13.9 GB/s); "
        f"contended CRC32C reaches {best_crc['slots_per_s']:.1f} slots/s "
        f"({best_crc['packed_gbps']:.2f} GB/s, {best_crc['threads']}T, "
        f"GPU retention {best_crc['gpu_retention']*100:.1f}%)."
    ),
}

m5_map = {c["qd"]: c for c in m5["cells"]}
cand_qds = [8, 12, 16]
best_qd = max(cand_qds, key=lambda q: (m5_map[q]["already_touched"]["throughput_gbps"], -q))
best_tp = m5_map[best_qd]["already_touched"]["throughput_gbps"]
chosen_qd = best_qd
for q in (8, 12, 16):
    if m5_map[q]["already_touched"]["throughput_gbps"] >= 0.98 * best_tp:
        chosen_qd = q
        break
dec_b = {
    "chosen_qd": chosen_qd,
    "candidate_qds": cand_qds,
    "touched_gbps_by_qd": {str(q): m5_map[q]["already_touched"]["throughput_gbps"] for q in cand_qds},
    "first_touch_gbps_by_qd": {str(q): m5_map[q]["first_touch"]["throughput_gbps"] for q in cand_qds},
    "touched_p50_ms_by_qd": {str(q): m5_map[q]["already_touched"]["latency_ms"]["p50"] for q in cand_qds},
    "touched_p95_ms_by_qd": {str(q): m5_map[q]["already_touched"]["latency_ms"]["p95"] for q in cand_qds},
    "touched_p99_ms_by_qd": {str(q): m5_map[q]["already_touched"]["latency_ms"]["p99"] for q in cand_qds},
    "rationale": (
        f"Among QD 8..16, QD={chosen_qd} achieves {m5_map[chosen_qd]['already_touched']['throughput_gbps']:.2f} GB/s "
        f"already-touched throughput (peak {best_tp:.2f} GB/s at QD={best_qd}) with "
        f"p50/p95/p99 latency {m5_map[chosen_qd]['already_touched']['latency_ms']['p50']:.3f} / "
        f"{m5_map[chosen_qd]['already_touched']['latency_ms']['p95']:.3f} / "
        f"{m5_map[chosen_qd]['already_touched']['latency_ms']['p99']:.3f} ms."
    ),
}

def m3_lookup(run_obj, mech, cond):
    for c in run_obj["cells"]:
        if c["mechanism"] == mech and c["condition"] == cond:
            return c
    raise KeyError((mech, cond))

spin_mismatches = sum(
    m3_lookup(r, "cpu_spin_poll", cond)["poll_mismatch_count"]
    for r in (m3_fwd, m3_rev) for cond in ("idle", "queued")
)
safe_mechs = [
    m for m in ("wait_until_completed", "completion_handler_semaphore", "shared_event_listener", "shared_event_sync", "cpu_spin_poll")
    if m3_lookup(m3_fwd, m, "idle")["available"] and (m != "cpu_spin_poll" or spin_mismatches == 0)
]
def best_for(cond):
    return min(
        safe_mechs,
        key=lambda m: 0.5 * (m3_lookup(m3_fwd, m, cond)["round_trip_us"]["p50"] + m3_lookup(m3_rev, m, cond)["round_trip_us"]["p50"])
    )
idle_best = best_for("idle")
queued_best = best_for("queued")
idle_wait_f = m3_lookup(m3_fwd, "wait_until_completed", "idle")["round_trip_us"]["p50"]
idle_wait_r = m3_lookup(m3_rev, "wait_until_completed", "idle")["round_trip_us"]["p50"]
queued_wait_f = m3_lookup(m3_fwd, "wait_until_completed", "queued")["round_trip_us"]["p50"]
queued_wait_r = m3_lookup(m3_rev, "wait_until_completed", "queued")["round_trip_us"]["p50"]
idle_best_f = m3_lookup(m3_fwd, idle_best, "idle")["round_trip_us"]["p50"]
idle_best_r = m3_lookup(m3_rev, idle_best, "idle")["round_trip_us"]["p50"]
queued_best_f = m3_lookup(m3_fwd, queued_best, "queued")["round_trip_us"]["p50"]
queued_best_r = m3_lookup(m3_rev, queued_best, "queued")["round_trip_us"]["p50"]
best_overall = queued_best
both_beat_15pct = (
    best_overall != "wait_until_completed"
    and m3_lookup(m3_fwd, best_overall, "idle")["round_trip_us"]["p50"] < 0.85 * idle_wait_f
    and m3_lookup(m3_rev, best_overall, "idle")["round_trip_us"]["p50"] < 0.85 * idle_wait_r
    and m3_lookup(m3_fwd, best_overall, "queued")["round_trip_us"]["p50"] < 0.85 * queued_wait_f
    and m3_lookup(m3_rev, best_overall, "queued")["round_trip_us"]["p50"] < 0.85 * queued_wait_r
)
rec_mech = best_overall if both_beat_15pct else "wait_until_completed"
dec_c = {
    "dispatcher_change_justified": both_beat_15pct,
    "recommended_mechanism": rec_mech,
    "idle_wait_until_completed_p50_us": {"forward": idle_wait_f, "reverse": idle_wait_r},
    "idle_best_mechanism": idle_best,
    "idle_best_p50_us": {"forward": idle_best_f, "reverse": idle_best_r},
    "idle_speedup_p50": {"forward": round(idle_wait_f / idle_best_f, 4), "reverse": round(idle_wait_r / idle_best_r, 4)},
    "queued_wait_until_completed_p50_us": {"forward": queued_wait_f, "reverse": queued_wait_r},
    "queued_best_mechanism": queued_best,
    "queued_best_p50_us": {"forward": queued_best_f, "reverse": queued_best_r},
    "queued_speedup_p50": {"forward": round(queued_wait_f / queued_best_f, 4), "reverse": round(queued_wait_r / queued_best_r, 4)},
    "spin_poll_mismatch_total": spin_mismatches,
    "rationale": (
        f"waitUntilCompleted idle p50 is {idle_wait_f:.2f}/{idle_wait_r:.2f} us (queued {queued_wait_f:.2f}/{queued_wait_r:.2f} us); "
        f"best safe mechanism is {best_overall} (idle {m3_lookup(m3_fwd, best_overall, 'idle')['round_trip_us']['p50']:.2f}/"
        f"{m3_lookup(m3_rev, best_overall, 'idle')['round_trip_us']['p50']:.2f} us, "
        f"queued {m3_lookup(m3_fwd, best_overall, 'queued')['round_trip_us']['p50']:.2f}/"
        f"{m3_lookup(m3_rev, best_overall, 'queued')['round_trip_us']['p50']:.2f} us); "
        f"cpu_spin_poll mismatch_total={spin_mismatches}; dispatcher_change_justified={both_beat_15pct}."
    ),
}

def m2_cell(run_obj, name):
    for c in run_obj["cells"]:
        if c["name"] == name:
            return c
    raise KeyError(name)

one_f, one_r = m2_cell(m2_fwd, "one_batch_per_layer"), m2_cell(m2_rev, "one_batch_per_layer")
two_f, two_r = m2_cell(m2_fwd, "two_batch"), m2_cell(m2_rev, "two_batch")
dec_d = {
    "one_batch_token_wall_p50_us": {"forward": one_f["token_wall_us"]["p50"], "reverse": one_r["token_wall_us"]["p50"]},
    "one_batch_token_wall_p95_us": {"forward": one_f["token_wall_us"]["p95"], "reverse": one_r["token_wall_us"]["p95"]},
    "one_batch_token_gpu_p50_us": {"forward": one_f["token_gpu_us"]["p50"], "reverse": one_r["token_gpu_us"]["p50"]},
    "one_batch_token_gpu_p95_us": {"forward": one_f["token_gpu_us"]["p95"], "reverse": one_r["token_gpu_us"]["p95"]},
    "two_batch_token_wall_p50_us": {"forward": two_f["token_wall_us"]["p50"], "reverse": two_r["token_wall_us"]["p50"]},
    "two_batch_token_wall_p95_us": {"forward": two_f["token_wall_us"]["p95"], "reverse": two_r["token_wall_us"]["p95"]},
    "two_batch_token_gpu_p50_us": {"forward": two_f["token_gpu_us"]["p50"], "reverse": two_r["token_gpu_us"]["p50"]},
    "two_batch_token_gpu_p95_us": {"forward": two_f["token_gpu_us"]["p95"], "reverse": two_r["token_gpu_us"]["p95"]},
    "wall_p50_ratio_one_over_two": {
        "forward": round(one_f["token_wall_us"]["p50"] / two_f["token_wall_us"]["p50"], 4),
        "reverse": round(one_r["token_wall_us"]["p50"] / two_r["token_wall_us"]["p50"], 4),
    },
    "wall_p50_saved_us_per_token": {
        "forward": round(two_f["token_wall_us"]["p50"] - one_f["token_wall_us"]["p50"], 2),
        "reverse": round(two_r["token_wall_us"]["p50"] - one_r["token_wall_us"]["p50"], 2),
    },
    "p27_two_batch_ref_wall_p50_per_token_us": [25156.0, 26032.0],
    "p27_two_batch_ref_gpu_p50_per_token_us": [11656.0, 11624.0],
    "rationale": (
        f"One-batch-per-layer (41 waits) MoE wall p50 is {one_f['token_wall_us']['p50']:.1f} / "
        f"{one_r['token_wall_us']['p50']:.1f} us/tok (GPU {one_f['token_gpu_us']['p50']:.1f} / "
        f"{one_r['token_gpu_us']['p50']:.1f} us/tok) vs two-batch (80 waits) "
        f"{two_f['token_wall_us']['p50']:.1f} / {two_r['token_wall_us']['p50']:.1f} us/tok "
        f"(saving {two_f['token_wall_us']['p50'] - one_f['token_wall_us']['p50']:.1f} / "
        f"{two_r['token_wall_us']['p50'] - one_r['token_wall_us']['p50']:.1f} us/tok)."
    ),
}

report = {
    "schema_version": 1,
    "kind": "phase3_m5pro_probe",
    "repo_revision": fwdp["repo_revision"],
    "checkpoint_revision": fwdp["checkpoint_revision"],
    "effective_pair": fwdp["effective_pair"],
    "gate_up_variant": fwdp["gate_up_variant"],
    "down_variant": fwdp["down_variant"],
    "kernel_sha256": fwdp["kernel_sha256"],
    "device": fwdp["device"],
    "compiler_settings": fwdp["compiler_settings"],
    "environments": {
        "m5": m5p["environment"],
        "m1": m1p["environment"],
        "m2_m3_m4_forward": fwdp["environment"],
        "m2_m3_m4_reverse": revp["environment"],
        "m6": m6p["environment"],
    },
    "measurements": {
        "m1_bind_cost": m1,
        "m2_one_batch_per_layer": {"forward": m2_fwd, "reverse": m2_rev},
        "m3_host_round_trip": {"forward": m3_fwd, "reverse": m3_rev},
        "m4_order_check": {"forward": m4_fwd, "reverse": m4_rev},
        "m5_real_slot_reads": m5,
        "m6_residency": m6,
    },
    "decisions": {
        "a_load_validation": dec_a,
        "b_read_queue_depth": dec_b,
        "c_round_trip_mechanism": dec_c,
        "d_moe_time_per_token": dec_d,
    },
}

out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"Assembled {out_path}")
endef
export ASSEMBLE_PY

probe: $(BUILD_DIR)/phase3_bench $(KERNELS)
	@test -n $(call quote,$(CKPT)) || { echo "CKPT is required" >&2; exit 2; }
	@mkdir -p "$(DOCS_DIR)"
	caffeinate -i "$(BUILD_DIR)/phase3_bench" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --only m5 \
		--json "$(BUILD_DIR)/probe-m5.json"
	caffeinate -i "$(BUILD_DIR)/phase3_bench" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --only m1 \
		--json "$(BUILD_DIR)/probe-m1.json"
	caffeinate -i "$(BUILD_DIR)/phase3_bench" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --only m2,m3,m4 --order forward \
		--json "$(BUILD_DIR)/probe-fwd.json"
	caffeinate -i "$(BUILD_DIR)/phase3_bench" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --only m2,m3,m4 --order reverse \
		--json "$(BUILD_DIR)/probe-rev.json"
	caffeinate -i "$(BUILD_DIR)/phase3_bench" --ckpt $(call quote,$(CKPT_CLEAN)) \
		--f11 $(call quote,$(F11_DIR)) --f11res $(call quote,$(F11RES_DIR)) \
		--kernels $(call quote,$(KERNELS)) --only m6 --m6-seconds "$(M6_SECONDS)" \
		--json "$(BUILD_DIR)/probe-m6.json"
	python3 -B -c "$$ASSEMBLE_PY" "$(BUILD_DIR)" "$(REPORT_JSON)"
	python3 -B "$(TEST_CACHE_DIR)/check_phase3_probe.py" "$(REPORT_JSON)"

check:
	python3 -B "$(TEST_CACHE_DIR)/check_phase3_probe.py" "$(REPORT_JSON)"

clean:
	rm -f "$(BUILD_DIR)/probe_"*.o "$(BUILD_DIR)/phase3_bench" "$(BUILD_DIR)/probe-"*.json
