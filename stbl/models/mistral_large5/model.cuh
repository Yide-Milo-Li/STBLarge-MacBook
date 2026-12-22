// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano-95B-A7B-Preview's entry header (core/parts.h): the mistral_large5 recipe's files at the parts of the engine's
// compile unit. Its checkpoint has params.json in place of config.json: ckpt_native.h names this model_type for it.
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "kernels.h"
#include "vision.h"  // the vision tower and the sequence's images (the image set: models/qwen4_exp/vision_mm.cpp)
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "experts.cu"
#include "recipe.cu"
#include "load.cu"
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill_fast.cu"
#include "prefill.cu"
#include "mtp.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"mistral_large5", "MistralLarge5ForCausalLM", mistral_large5_recipe},
#endif
