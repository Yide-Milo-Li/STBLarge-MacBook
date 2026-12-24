#pragma once

// Test-only failure points. A lost wait runs all queued writes but reports
// no completion, so retrying on the same cursor would apply the prompt twice.
namespace stage_sim {
enum class Fault { None, Allocation, EncodeExit, Commit, Wait, ShortCount };
inline Fault fault = Fault::None;
inline unsigned starts = 0, submissions = 0;
}  // namespace stage_sim
