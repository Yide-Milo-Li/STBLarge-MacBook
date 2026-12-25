"""Change the schedule in isolation and require a specific failure from the shared stage driver."""

import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile


CASES = (
    ("budget", "if (scratch_bytes > v.budget)", "if (false)", "!run_wide_gdn_stage(d, s, bad"),
    ("unchecked weight", '{"a_log", w.a_log, s.value_heads * 2}, ', "", "missed overlap of a_log and state"),
    ("read-only state", '{"state", v.state, state_bytes, true}', '{"state", v.state, state_bytes}',
     "missed overlap of residual and state"),
    ("any SIMD width", "d.device_caps().thread_execution_width != 32 || ", "", "err.field == field"),
    ("fast math", " || d.compiler_settings().fast_math_enabled", "", "!run_wide_gdn_stage(d, s, bad"),
    ("resume after lost wait", "if (!d.wait(batch, timing, err)) return false;",
     "if (!d.wait(batch, timing, err)) { cursor.failed = false; return false; }", "cursor.failed && cursor.position"),
    ("one-row fold", "encode_gdn_fold(d, batch, s, view, count(b), err)",
     "encode_gdn_fold(d, batch, s, view, tile ? 1 : count(b), err)", "history mismatch"),
    ("stale ring origin", "position + first(b)", "position + (tile ? 0 : first(b))", "history mismatch"),
    ("wrong gated tail", "w.input[b] = bank(b, input);",
     "w.input[b] = bank(tile && index == 2 ? 0 : b, input);", "FP32 projection mismatch"),
    ("stale residual", "streams(v.residual, b), bank(b, p.out)",
     "streams(v.residual, tile ? 0 : b), bank(b, p.out)", "bank mismatch"),
    ("corrupt matrix", "cursor.position += n;",
     "if (tile && trace) static_cast<uint8_t *>(v.state.buffer->contents())[v.state.offset_bytes + state.recurrent] ^= 1;"
     "\n    cursor.position += n;", "last fold mismatch"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--flags", required=True)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--args", nargs="+", required=True)
    options = parser.parse_args()
    command = [*shlex.split(options.cxx), *shlex.split(options.flags)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        objects = []
        for path in options.sources:
            if path.name == "wide_gdn_schedule.cpp":
                continue
            obj = root / f"{len(objects)}.o"
            subprocess.run([*command, "-c", path, "-o", obj], check=True)
            objects.append(obj)
        source, = (p.read_text() for p in options.sources if p.name == "wide_gdn_schedule.cpp")
        changed = root / "changed.cpp"
        runner = root / "test"
        for name, old, new, diagnostic in CASES:
            if source.count(old) != 1:
                raise RuntimeError(f"{name} needs exactly one mutation site")
            changed.write_text(source.replace(old, new))
            subprocess.run([*command, changed, *objects, "-o", runner], check=True)
            result = subprocess.run([runner, *options.args], text=True, capture_output=True, timeout=600)
            if result.returncode != 1 or f"FAIL wide GDN stage: {diagnostic}" not in result.stderr:
                raise RuntimeError(f"{name} expected {diagnostic!r}, exit {result.returncode}: {result.stderr[-800:]}")
            print(f"caught {name}: {diagnostic}", flush=True)


if __name__ == "__main__":
    main()
