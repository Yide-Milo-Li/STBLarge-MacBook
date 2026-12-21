// Hy4-flash's entry header (core/parts.h): its files at the parts of the engine's compile unit.
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "engram_hash.h"
#include "kernels.h"
#include "res_io.h"  // STBL_F12_RES's reading and checks (res_io.cpp, its own compile unit)
#include "vision.h"  // the vision tower's need at the load (vision_tower.cpp); the sequence's images (../qwen4_exp/vision_mm.cpp)
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "../../core/wv12_format.h"
#include "experts.cu"
#include "images.cu"  // the sequence's images: their features, 3-D positions and Engram mask
#include "attn_mla.cu"
#include "engram.cu"
#include "recipe.cu"
#include "load.cu"
#include "dfly.cu"
#include "res_copy.cu"  // STBL_F12_RES: HyResRecipe
#include "res2_copy.cu"  // STBL_F12_RES, the first batch of the rest: HyRes2Recipe
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"hy_v4_flash", "HYV4FlashForConditionalGeneration", hy_v4_flash_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill.cu"
#include "prefill_run.cu"  // the steps of an attention front for a run of positions (both fronts below)
#include "res_copy_pf.cu"  // STBL_F12_RES: HyResRecipe::pf_front
#include "res2_copy_pf.cu"  // STBL_F12_RES, the first batch of the rest: HyRes2Recipe's layer-wise prefill
#include "prefill_tc.cu"  // STBL_PF_FAST=4: the layer-wise prefill front on the tensor cores (both recipes' pf_front)
#elif STBL_MODEL_PART == STBL_PART_CONC
#include "conc.cu"  // --parallel: the sequence slots and the batched forward's per-sequence steps
#elif STBL_MODEL_PART == STBL_PART_CONC_TABLE
{"hy_v4_flash", &kHyConcOps},
#endif
