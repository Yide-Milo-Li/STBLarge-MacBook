// Qwen3.8-Flash-Next's entry header (core/parts.h): its files at the parts of the engine's compile unit. Its own kernels
// (kernels_*.cu, *.cpp) are compile units of their own, linked after the rest of the library (stbl/Makefile QW_LAST).
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "kq_dense.h"
#include "kq_nvfp4.h"
#include "kq_bf16.h"
#include "ngram_hash.h"
#include "res_io.h"  // STBL_F12_RES's reading and checks (res_io.cpp, its own compile unit)
#include "vision.h"  // the sequence's images: their RoPE rows and features (vision_mm.cpp, kernels_vision.cu: units of their own)
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "qw_api.h"
#include "qround.h"
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "../../core/wv12_format.h"
#include "../../core/f11_format.h"
#include "recipe.cu"
#include "load.cu"
#include "layer.cu"
#include "ngram.cu"
#include "experts_nvfp4.cu"
#include "experts_bf16.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"qwen4_exp", "Qwen4ExpForConditionalGeneration", qwen4_exp_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill_fast.cu"  // STBL_PF_FAST: the prefill's copies of the forward's steps
#include "prefill_tc.cu"  // STBL_PF_FAST=4: the routed experts and QSA on the tensor cores
#include "prefill.cu"
#include "experts_nvfp4_pf.cu"
#include "experts_bf16_pf.cu"
#include "mtp.cu"
#elif STBL_MODEL_PART == STBL_PART_CONC
#include "conc.cu"
#elif STBL_MODEL_PART == STBL_PART_CONC_TABLE
{"qwen4_exp", &kQwConcOps},
#endif
