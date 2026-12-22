"""Device mutants for the ready-slot replay (Phase 2.7.5). Run at the root of a scratch clone on
the Mac: python3 tests/metal/compute/mutate_p275_device.py "$CKPT". Each mutant removes one guard of the dispatcher
or of the Qwen4 planner. The replay must fail on every one of them. One line per mutant.
With --check-patterns it only checks, on any host, that every mutant still applies."""
import subprocess
import sys
import time
from pathlib import Path

ckpt = sys.argv[1]
only = set(sys.argv[2:])
D = "stbl/metal/compute/dispatcher.mm"
V = "stbl/metal/compute/validate.cpp"
R = "stbl/models/qwen4_moe/metal/routed_plan.cpp"
S = "stbl/models/qwen4_moe/metal/moe_sublayer_plan.cpp"

# (name, file, old, new). Each old text must occur exactly once.
MUTANTS = [
    ("commit_ignores_rebind", D,
     "        if (!verify_f11_bindings_locked(b->f11_bindings, err)) {\n            binding_failed = true;",
     "        if (false) {\n            binding_failed = true;"),
    ("commit_ignores_in_flight", D,
     "        } else if (!b->dispatcher_state->ledger.admit(b->submission, b->uses, err)) {",
     "        } else if (false) {"),
    ("bind_ignores_in_flight", D,
     "        if (!impl_->state->ledger.admit(sub, {SliceUse{range, true}}, err)) {",
     "        if (false) {"),
    ("foreign_encode_and_commit", D,
     "    if (b->dispatcher_state != state) {\n        set_err(err, \"batch\", \"batch belongs to another Dispatcher\");",
     "    if (false) {\n        set_err(err, \"batch\", \"batch belongs to another Dispatcher\");"),
    ("foreign_wait", D,
     "    if (b->dispatcher_state != impl_->state) {\n        return set_err(err, \"batch\", \"batch belongs to another Dispatcher\");",
     "    if (false) {\n        return set_err(err, \"batch\", \"batch belongs to another Dispatcher\");"),
    ("failed_bind_keeps_old_block", D,
     "        bindings->erase_overlapping(binding);\n    }",
     "    }"),
    ("failed_encode_stays_open", D,
     "    if (!impl_->check_gemv(view, bufs, f11_variant, nullptr, err, &f11_token)) {\n        b->fail_encoding();\n        return false;\n    }",
     "    if (!impl_->check_gemv(view, bufs, f11_variant, nullptr, err, &f11_token)) {\n        return false;\n    }"),
    ("stale_commit_stays_open", D,
     "    if (binding_failed) {\n        b->fail_encoding();\n        return false;",
     "    if (binding_failed) {\n        return false;"),
    ("token_ignored", V,
     "    if (it == bindings_.end() || it->second.token != token) {",
     "    if (it == bindings_.end()) {"),
    ("exception_base_off_by_one", D,
     "            exception_base_sub(view.exception_mode, view.exception_base),\n            stats ? stats->slice.offset_bytes : 0ull,",
     "            exception_base_sub(view.exception_mode, view.exception_base) + 1ull,\n            stats ? stats->slice.offset_bytes : 0ull,"),
    ("duplicate_id_allowed", R,
     "            if (req.expert_ids[u] == req.expert_ids[t]) {",
     "            if (false) {"),
    ("duplicate_slot_allowed", R,
     "            if (found != req.slot_count) {",
     "            if (false) {"),
    ("nonfinite_weight_allowed", R,
     "        if ((bits & 0x7f800000u) == 0x7f800000u) {",
     "        if (false) {"),
    ("missing_slot_allowed", R,
     "        if (found == req.slot_count) {",
     "        if (false) {"),
    ("slot_taken_by_rank", R,
     "        plan.slot_index[t] = found;",
     "        plan.slot_index[t] = t;"),
    ("weights_reversed", R,
     "    for (uint32_t t = 0; t < top_k; ++t) sum.weights[t] = req.weights[t];",
     "    for (uint32_t t = 0; t < top_k; ++t) sum.weights[t] = req.weights[top_k - 1 - t];"),
    ("short_scratch_allowed", S,
     "        !validate_buffer_slice(scratch, lay.total_bytes, 16ull, \"scratch\", err)) {",
     "        !validate_buffer_slice(scratch, 16ull, 16ull, \"scratch\", err)) {"),
    ("output_over_scratch_allowed", S,
     "        if (slices_overlap(req.output_slice, req.input_slice) || slices_overlap(req.output_slice, req.scratch_slice)) {\n            return set_err(err, \"overlap\", \"output overlaps the input or the scratch\");",
     "        if (slices_overlap(req.output_slice, req.input_slice)) {\n            return set_err(err, \"overlap\", \"output overlaps the input or the scratch\");"),
    ("sublayer_scratch_over_router_allowed", S,
     "    if (req.router && !keep_clear(req.router->weights.weights_slice, \"router\", \"the router's weights\")) {",
     "    if (false) {"),
    ("scratch_over_router_allowed", S,
     "    if (slices_overlap(req.scratch_slice, req.router->weights.weights_slice)) {\n        return set_err(err, \"overlap\", \"scratch overlaps the router's weights\");",
     "    if (false) {\n        return set_err(err, \"overlap\", \"scratch overlaps the router's weights\");"),
]

if ckpt == "--check-patterns":
    root = Path(__file__).resolve().parents[3]
    counts = [(name, path, (root / path).read_text(encoding="utf-8").count(old)) for name, path, old, _ in MUTANTS]
    if stale := [f"{name}: {n} matches in {path}" for name, path, n in counts if n != 1]:
        sys.exit("mutant patterns: FAIL\n  " + "\n  ".join(stale))
    print(f"mutant patterns: PASS ({len(MUTANTS)} patterns, each found once)")
    sys.exit()

if only - {m[0] for m in MUTANTS}:
    sys.exit("unknown mutant name")

BINARY = Path("stbl/build/metal/compute/test_ready_slots")


def replay(pair):
    # This make compares whole seconds, so a source written in the second its binary was linked
    # would not be rebuilt and the run would test the mutant before it.
    BINARY.unlink(missing_ok=True)
    cmd = ["make", "-C", "stbl/metal/compute", "test-ready-slots", f"CKPT={ckpt}", "SEED=1", f"PAIR={pair}"]
    start = time.time()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return None, "", time.time() - start
    return res.returncode, res.stdout + res.stderr, time.time() - start


def summary(text):
    passed = [line.split("(")[0].replace("PASS ", "").strip() for line in text.splitlines() if line.startswith("PASS ")]
    fails = [line.strip() for line in text.splitlines() if line.startswith("FAIL")]
    return passed, fails


code, text, seconds = replay("SS")
print(f"baseline SS: rc={code} {seconds:.0f}s passed={summary(text)[0]}", flush=True)
if code != 0:
    print(text[-3000:])
    sys.exit("the unmutated replay does not pass here")

survived = bad = 0
for name, path, old, new in MUTANTS:
    if only and name not in only:
        continue
    source = Path(path).read_text()
    if source.count(old) != 1:
        bad += 1
        print(f"{name}: BAD PATTERN ({source.count(old)} matches)", flush=True)
        continue
    try:
        Path(path).write_text(source.replace(old, new))
        code, text, seconds = replay("SS")
    finally:
        Path(path).write_text(source)
    passed, fails = summary(text)
    if code is None:
        bad += 1
        print(f"{name}: TIMEOUT after {seconds:.0f}s", flush=True)
    elif code == 0:
        survived += 1
        print(f"{name}: SURVIVED ({seconds:.0f}s)", flush=True)
    elif not fails:
        bad += 1
        print(f"{name}: NO FAIL LINE rc={code} ({seconds:.0f}s) tail={text[-400:]!r}", flush=True)
    else:
        print(f"{name}: killed ({seconds:.0f}s) after {passed or 'no placement'}: {fails[0][:260]}", flush=True)

code, text, seconds = replay("SS")
print(f"restored SS: rc={code} {seconds:.0f}s", flush=True)
print(f"{survived} survived, {bad} invalid, of {sum(not only or m[0] in only for m in MUTANTS)}")
sys.exit(int(bool(code != 0 or survived or bad)))
