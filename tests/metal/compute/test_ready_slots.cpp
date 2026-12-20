#pragma STDC FP_CONTRACT OFF

#include <map>

#include "metal/compute/benchmark_lock.h"
#include "ready_slots.h"
#include "selection_output.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::replay;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

struct Trial {
    std::string placement;
    PairCode pair;
    std::string map;
    std::vector<std::string> checks;
    std::map<std::string, std::string> outputs;

    explicit Trial(const Placement &p, PairCode code) : placement(p.name), pair(code) {
        std::ostringstream js;
        js << "[";
        for (unsigned i = 0; i < kRanks; ++i) {
            const auto &s = p.slots[i];
            js << (i ? "," : "") << "{\"slot_index\":" << i << ",\"rank\":" << p.rank_at[i]
               << ",\"expert_id\":" << s.expert_id << ",\"physical_slot\":" << s.physical_slot
               << ",\"generation\":" << p.keys[i].generation << ",\"buffer\":" << p.buffer_at[i]
               << ",\"buffer_bytes\":" << s.gate_up.weights_slice.buffer_bytes;
            for (unsigned j = 0; j < 2; ++j) {
                const auto &a = j ? s.down : s.gate_up;
                const auto b = Placement::binding(a, j);
                js << ",\"" << projection_name(j) << "\":{\"offset\":" << b.offset_bytes
                   << ",\"bytes\":" << a.weights_slice.length_bytes << ",\"rows\":" << b.rows << ",\"k\":" << b.k
                   << ",\"exception_base\":" << a.exception_base << ",\"exception_length\":" << a.exception_length
                   << "}";
            }
            js << "}";
        }
        map = js.str() + "]";
    }

    void passed(const char *name) { checks.emplace_back(name); }
    void rejected(const char *name, bool accepted, const ComputeError &err, const char *field) {
        require(!accepted && err.field == field,
                std::string(name) + " expected rejection at " + field + " " + err.format());
        passed(name);
    }

    void write(std::ostream &js) const {
        js << "{\"placement\":" << json_escape(placement) << ",\"pair\":" << json_escape(pair_name(pair))
           << ",\"gate_up_variant\":" << json_escape(f11_gemv_variant_name(pair_gate_up_variant(pair)))
           << ",\"down_variant\":" << json_escape(f11_gemv_variant_name(pair_down_variant(pair)))
           << ",\"slots\":" << map << ",\"checks\":[";
        for (size_t i = 0; i < checks.size(); ++i)
            js << (i ? "," : "") << json_escape(checks[i]);
        js << "],\"output_sha256\":{";
        bool comma = false;
        for (const auto &[key, value] : outputs) {
            js << (comma ? "," : "") << json_escape(key) << ":" << json_escape(value);
            comma = true;
        }
        js << "}}";
    }
};

void refusals(Frame &frame, const Dispatcher &other, Trial &trial) {
    auto &p = frame.place;
    const auto &disp = p.disp;
    const auto &good = frame.req;
    ComputeError err;
    MoeSublayerPlan plan;
    const auto before = sha256_hex(data(frame.scratch), frame.scratch.bytes());
    const auto unchanged = [&] {
        frame.canaries();
        require(untouched(data(frame.out), frame.out.bytes()) &&
                    before == sha256_hex(data(frame.scratch), frame.scratch.bytes()),
                "refused submission modified scratch or output");
    };
    Keys stale = frame.expected;
    ++stale.back().layer;
    require(!p.pin(stale) && p.pins == 0, "accepted stale layer");
    trial.passed("stale_layer");
    stale = frame.expected;
    ++stale.back().expert;
    require(!p.pin(stale) && p.pins == 0, "accepted wrong logical ID");
    trial.passed("wrong_expert");

    {
        PinnedBatch cmd(p, frame.expected);
        const auto refuse = [&](const char *name, const MoeSublayerRequest &bad, const char *field) {
            trial.rejected(name, encode_moe_sublayer(disp, cmd.batch, bad, plan, err), err, field);
            require(cmd.batch.dispatches() == 0 && !cmd.batch.in_flight(), "invalid request encoded work");
            unchanged();
        };
        auto bad = good;
        --bad.slot_count;
        refuse("missing_slot", bad, "slots");
        bad = good;
        bad.expert_ids[7] = bad.expert_ids[0];
        refuse("duplicate_id", bad, "expert_ids");
        bad = good;
        auto duplicate = p.slots;
        duplicate.push_back(duplicate.front());
        bad.slots = duplicate.data();
        bad.slot_count = duplicate.size();
        refuse("duplicate_slot", bad, "slots");
        bad = good;
        bad.weights[3] = f32_from_bits(0x7fc00000u);
        refuse("nonfinite_weight", bad, "weights");
        // A later weighted-sum check would also reject NaN. Require rejection before slot lookup.
        bad.slot_count = 0;
        require(!plan_moe_sublayer(bad, plan, err) && err.field == "weights",
                "late rejection of nonfinite_weight");
        bad = good;
        --bad.scratch_slice.length_bytes;
        refuse("short_scratch", bad, "scratch");
        bad = good;
        bad.output = good.scratch;
        bad.output_slice = good.scratch->slice(good.scratch_slice.offset_bytes, kVectorBytes);
        refuse("overlap", bad, "overlap");
        // Make sure the outer range check runs before route planning or combine validation.
        bad.weights[3] = f32_from_bits(0x7fc00000u);
        require(!plan_moe_sublayer(bad, plan, err) && err.field == "overlap",
                "late rejection of overlap");
        bad = good;
        bad.scratch = &p.source.pool.residents;
        bad.scratch_slice = bad.scratch->slice(0, good.scratch_slice.length_bytes);
        refuse("resident_overlap", bad, "overlap");
        // The router writes only logits, but its entire scratch allocation must be disjoint.
        auto shifted = *good.router;
        shifted.weights.weights_slice.offset_bytes += 4096;
        RouterRequest router{good.shape, &shifted, good.input, good.input_slice,
                             bad.scratch, bad.scratch_slice, good.trace_flags};
        RouterPlan router_plan;
        require(!plan_router(router, router_plan, err) && err.field == "overlap",
                "router accepted scratch overlapping resident weights outside the logits");
        trial.rejected("wrong_encode", encode_moe_sublayer(other, cmd.batch, good, plan, err), err, "batch");
        require(cmd.batch.dispatches() == 0, "foreign encoder changed batch");
        frame.encode(cmd);
        trial.rejected("wrong_commit", other.commit(cmd.batch, err), err, "batch");
        require(!cmd.batch.in_flight() && !p.reload(0), "encoded batch lost its pin");
        // Safe cancellation by destruction, with no commit.
    }
    unchanged();
    require(p.pins == 0, "cancellation leaked a pin");
    trial.passed("cancel");

    {
        PinnedBatch cmd(p, frame.expected);
        auto missing = p.slots;
        missing.back().down.weights_slice.offset_bytes -= 16;
        auto bad = good;
        bad.slots = missing.data();
        trial.rejected("unbound_offset", encode_moe_sublayer(disp, cmd.batch, bad, plan, err), err, "f11_binding");
        require(cmd.batch.dispatches() >= kRanks + 1, "expected partial encoding before unbound down");
        trial.rejected("partial_commit", disp.commit(cmd.batch, err), err, "batch");
        require(!cmd.batch.in_flight(), "partial batch submitted");
    }
    unchanged();
    {
        PinnedBatch cmd(p, frame.expected);
        frame.encode(cmd);
        // Deliberately bypass the caller's pin check without modifying any bytes.
        const auto &a = p.slots[0].down;
        checked(disp.bind_f11_k_block(p.buffers[p.buffer_at[0]], Placement::binding(a, true), err), err);
        trial.rejected("rebind_before_commit", disp.commit(cmd.batch, err), err, "f11_binding");
        trial.rejected("invalidated_commit", disp.commit(cmd.batch, err), err, "batch");
        require(!cmd.batch.in_flight(), "stale binding submitted");
    }
    unchanged();
    require(p.pins == 0, "failed batch leaked a pin");
    trial.passed("unchanged_canaries");
}

void concurrent(Frame &a, Frame &b, const Dispatcher &other, Trial &trial) {
    auto &p = a.place;
    const auto &disp = p.disp;
    ComputeError err;
    a.reset_writes();
    b.reset_writes();
    {
        PinnedBatch second(p, b.expected);
        {
            PinnedBatch first(p, a.expected);
            a.encode(first);
            b.encode(second);
            first.commit();
            for (bool scratch : {true, false}) {
                auto bad = b.req;
                if (scratch) {
                    bad.scratch = a.req.scratch;
                    bad.scratch_slice = a.req.scratch_slice;
                } else {
                    bad.output = a.req.output;
                    bad.output_slice = a.req.output_slice;
                }
                MoeSublayerPlan plan;
                PinnedBatch conflict(p, b.expected);
                checked(encode_moe_sublayer(disp, conflict.batch, bad, plan, err), err);
                trial.rejected(scratch ? "scratch_conflict" : "output_conflict", disp.commit(conflict.batch, err), err,
                               "in_flight");
                require(!conflict.batch.in_flight(), "conflicting batch submitted");
            }
            require(untouched(data(b.out), b.out.bytes()), "write before second commit");
            second.commit();
            require(first.batch.in_flight() && second.batch.in_flight() && p.pins == 2 && !p.reload(0),
                    "missing concurrent pins");
            trial.passed("two_in_flight");
            GemvTiming timing;
            trial.rejected("wrong_wait", other.wait(first.batch, timing, err), err, "batch");
            require(first.batch.in_flight(), "foreign wait released a batch");
            trial.rejected(
                "in_flight_rebind",
                disp.bind_f11_k_block(p.buffers[p.buffer_at[0]], Placement::binding(p.slots[0].gate_up, false), err),
                err, "in_flight");
            first.wait(23);
        }
        require(p.pins == 1 && !p.reload(0), "first completion released a shared slot");
        trial.rejected("last_reader",
                       disp.bind_f11_k_block(p.buffers[p.buffer_at[0]], Placement::binding(p.slots[0].down, true), err),
                       err, "in_flight");
        second.wait(23);
    }
    a.verify();
    b.verify();
    require(a.digest() == trial.outputs.at("serial") && b.digest() == trial.outputs.at("peer_serial"),
            "concurrent and serial outputs differ");
    trial.outputs["concurrent"] = a.digest();
    trial.outputs["peer_concurrent"] = b.digest();

    p.verify_bytes();
    require(!p.reload(0, true) && !p.pin(a.expected) && !p.pins, "published a partially bound slot");
    {
        // The old descriptor still names both blocks and the first one is bound again. A caller
        // that skipped the pin must not get the block whose replacement failed.
        CommandBatch stale;
        MoeSublayerPlan plan;
        checked(disp.begin_batch(stale, err), err);
        require(!encode_moe_sublayer(disp, stale, a.req, plan, err) && err.field == "f11_binding",
                "a failed replacement left its old block usable: " + err.format());
    }
    trial.passed("partial_binding");
    require(!p.pins && p.reload(0) && p.keys[0].generation == a.expected[0].generation + 1, "slot reuse failed");
    require(!p.pin(a.expected) && !p.pins, "accepted stale generation after reload");
    trial.passed("stale_generation");
    a.expected = p.keys;
    a.reset_writes();
    trial.outputs["reuse"] = a.serial();
    trial.passed("rebound_both");
}

void run_trial(Placement &p, const Dispatcher &other, Trial &trial) {
    Frame a(p, trial.pair, 0), b(p, trial.pair, 1);
    refusals(a, other, trial);
    trial.outputs["routed"] = Frame(p, trial.pair, 0).serial(true);
    trial.outputs["routed_trace"] = Frame(p, trial.pair, 0, true).serial(true);
    trial.outputs["sublayer_trace"] = Frame(p, trial.pair, 0, true).serial();
    trial.outputs["serial"] = a.serial();
    trial.outputs["peer_serial"] = b.serial();
    concurrent(a, b, other, trial);
    // A committed batch dropped without an explicit wait drains in its
    // destructor. The missing completion status must still prevent reuse.
    a.reset_writes();
    {
        PinnedBatch abandoned(p, a.expected);
        a.encode(abandoned);
        abandoned.commit();
    }
    require(p.quarantined && !p.pins && !p.pin(a.expected) && !p.reload(0),
            "a lost completion status allowed slot reuse");
    a.verify();
    trial.passed("quarantine");
    p.verify_bytes();
    trial.passed("guard_bytes");
}

std::string control_json(const Controls &c) {
    std::ostringstream js;
    const auto &g = c.groups[0];
    js << "{\"group\":\"main\",\"layer\":" << g.layer << ",\"input\":" << g.input << ",\"input_seed\":\""
       << hex_word(g.input_seed, 16) << "\",\"routed_scratch_bytes\":" << c.layouts[0].routed_layout.total_bytes
       << ",\"sublayer_scratch_bytes\":" << c.layouts[0].total_bytes << ",\"output_bytes\":" << kVectorBytes
       << ",\"guard_bytes\":" << kGuard << ",\"exception_buffer_bytes\":" << c.pool.exceptions.bytes()
       << ",\"exception_crc32c\":" << c.exception_crc << ",\"resident_crc32c\":" << c.resident_crc << ",\"inputs\":[";
    for (unsigned i = 0; i < 2; ++i) {
        const auto &group = c.groups[i];
        const auto &image = c.pool.ready[i].control;
        js << (i ? "," : "") << "{\"scale\":" << (i ? 0.5 : 1.0) << ",\"input_crc32c\":" << input_crc(group.x)
           << ",\"bf16_output_sha256\":\""
           << sha256_hex(reinterpret_cast<const uint8_t *>(image.out.data()), kVectorBytes)
           << "\",\"bf16_routed_sha256\":\""
           << sha256_hex(image.scratch.data() + image.layout.routed_sum_bf16, kVectorBytes) << "\",\"expert_ids\":[";
        for (unsigned r = 0; r < kRanks; ++r)
            js << (r ? "," : "") << group.routes.expert_ids[r];
        js << "],\"weight_f32_bits\":[";
        for (unsigned r = 0; r < kRanks; ++r)
            js << (r ? "," : "") << json_escape(hex_word(f32_bits(group.routes.weights[r]), 8));
        js << "]}";
    }
    return js.str() + "]}";
}

} // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire(stbl::metal::BenchmarkLock::Use::Checkpoint)) return 75;
    std::string ckpt, f11, f11res, kernels = "kernels.metal", json, runs, pair = "all", seed = "1";
    std::string archive = "../../../docs/metal/phase2.6-m5pro-full.json";
    const auto args = StrictArgParser::parse(argc, argv,
                                             {{"--ckpt", &ckpt},
                                              {"--f11", &f11},
                                              {"--f11res", &f11res},
                                              {"--kernels", &kernels},
                                              {"--pair", &pair},
                                              {"--seed", &seed},
                                              {"--json", &json},
                                              {"--runs-dir", &runs},
                                              {"--route-archive", &archive}});
    auto header = make_ready_slot_replay_header(0, STBL_REPO_REVISION);
    const std::vector<std::string> inputs = {ckpt, f11, f11res, kernels, archive};
    PathRedactor redact;
    for (const auto &path : inputs)
        redact.add(path, "<input>");
    redact.add_cwd_and_home();
    LatestReport latest(json, header.run_id);
    bool conflict = false;
    const bool claimed = latest.prepare(inputs, args, runs, conflict);
    QualificationIdentity identity;
    std::string device, shader, controls = "null", requested = "null";
    std::vector<Trial> trials;
    const auto finish = [&](int status, const std::string &stage, const std::string &field, const std::string &reason) {
        header.finished_utc = utc_now_iso();
        const std::string detail = redact.apply(reason);
        std::string message = detail;
        if (message.empty() || message.find_first_of("/\\") != std::string::npos ||
            !json_strict::detail::valid_utf8(message))
            message = stage + " failed";
        // A slash may be the rest of a path, so the report drops any reason that has one. That
        // takes every plan fault naming "gate/up" with it. The terminal still gets the reason.
        if (status) fprintf(stderr, "FAIL [%s] %s\n", stage.c_str(), detail.empty() ? message.c_str() : detail.c_str());
        const auto render = [&](bool passed, const std::string &error, const std::string &write) {
            std::ostringstream js;
            js << header_json(header, passed) << "  \"error\":" << error << ",\n  \"report_write\":" << write
               << ",\n  \"qualification_identity\":" << identity.json()
               << ",\n  \"device\":" << nullable_string_json(device)
               << ",\n  \"kernel_sha256\":" << nullable_string_json(shader) << ",\n  \"requested_pair\":" << requested
               << ",\n  \"controls\":" << controls << ",\n  \"replays\":[";
            for (size_t i = 0; i < trials.size(); ++i) {
                js << (i ? ",\n" : "\n");
                trials[i].write(js);
            }
            return js.str() + "]\n}\n";
        };
        ReportWriteStatus ws;
        const auto error = status ? error_json(stage, safe_identifier(field) ? field : "", message) : "null";
        const bool saved =
            persist_two_copy_report(latest, runs, header.run_id, "phase2-ready-slots.json", !status, error, render, ws);
        return status ? status : saved ? 0 : 1;
    };

    if (!args.ok) return finish(2, "usage", args.error_field, args.error_message);
    if (conflict) return finish(2, "usage", "json", "output conflicts with input or archive");
    if (!claimed) return finish(1, "report", "json", "could not claim latest report");
    if (ckpt.empty() || f11.empty() || f11res.empty() || json.empty() || runs.empty())
        return finish(2, "usage", "arguments", "provide both stores, checkpoint, latest and archive destinations");
    if (!parse_u64_strict(seed, header.seed) || header.seed != 1)
        return finish(2, "usage", "seed", "the replay requires seed 1");
    PairCode choice = PairCode::kSS;
    // The oracle stays independent of the policy. A silent fallback cannot pass selected qualification.
    if (pair == "selected") {
        choice = PairCode::kGD;
    } else if (pair != "scalar" && pair != "all" && !parse_pair_code(pair, choice)) {
        return finish(2, "usage", "pair", "use selected, scalar, all, SS, GS, SD or GD");
    }
    requested = json_escape(pair);
    std::string stage = "weight_store_open";
    try {
        std::unique_ptr<WeightStore> store;
        Error we;
        if (!WeightStore::open(ckpt, StorePaths{f11, f11res}, qwen4_moe_production_spec(), store, we,
                               &header.checkpoint))
            return finish(1, stage, we.field, we.format());
        std::string error;
        if (!validate_pinned_checkpoint_revision(header.checkpoint, error))
            return finish(1, stage, "source_revision", error);
        const auto &cat = store->catalog();
        require(cat.has_expert_store && cat.has_resident_store && capture_qualification_identity(cat, identity),
                "missing stores or build identity");
        checked(fixtures::coverage_difference(fixtures::qwen4_pinned_coverage(),
                                              fixtures::coverage_of_catalog(cat.expert_store)));
        stage = "dispatcher_create";
        ComputeError err;
        std::unique_ptr<Dispatcher> disp, other;
        checked(Dispatcher::create(kernels, "", disp, err) && Dispatcher::create(kernels, "", other, err), err);
        device = disp->device_caps().name;
        if (!validate_required_metal_settings(disp->compiler_settings(), error))
            return finish(1, stage, "compiler", error);
        require(sha256_file_hex(kernels, shader, error) && shader == disp->compiler_settings().kernel_sha256,
                "wrong shader digest");
        std::optional<F11Policy> policy;
        if (pair == "selected") policy = F11Policy::selected(*disp);
        if (pair == "scalar") policy = F11Policy::scalar();
        // Refuse an unqualified profile before recording trials under the expected pair.
        // Every actual submission still checks the variants carried through its plan.
        if (policy) {
            MoeSublayerRequest probe;
            policy->bind(probe);
            const auto gate = f11_gemv_variant_name(probe.gate_up_variant);
            const auto down = f11_gemv_variant_name(probe.down_variant);
            if (gate != f11_gemv_variant_name(pair_gate_up_variant(choice)) ||
                down != f11_gemv_variant_name(pair_down_variant(choice))) {
                return finish(1, "policy", "pair", "expected " + std::string(pair_name(choice)) +
                                                     " but bound gate_up=" + gate + " down=" + down);
            }
        }
        stage = "controls";
        std::string bytes;
        if (!read_file_bytes(archive, bytes, error)) return finish(1, stage, "route_archive", error);
        Controls c;
        c.load(*disp, *store, bytes);
        controls = control_json(c);
        stage = "replay";
        for (unsigned kind = 0; kind < 3; ++kind) {
            for (auto code : {PairCode::kSS, PairCode::kGS, PairCode::kSD, PairCode::kGD}) {
                if (pair != "all" && code != choice) continue;
                Placement p(kind, *disp, c, policy);
                auto &trial = trials.emplace_back(p, code);
                run_trial(p, *other, trial);
                fprintf(stderr, "PASS %s %s (%zu checks)\n", p.name, pair_name(code), trial.checks.size());
            }
        }
        c.check_read_only();
    } catch (const std::exception &e) {
        return finish(1, stage, "ready_slots", e.what());
    }
    return finish(0, "", "", "");
}
