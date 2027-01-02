#pragma once

#include "models/qwen4_moe/metal/gated_residual.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kQwen4ColumnsLibrary[] = "qwen4_columns";

// Load after load_decode_libraries. The mix also uses the single site's elementwise activation.
bool load_column_libraries(stbl::metal::compute::Dispatcher &dispatcher, const std::string &columns_path,
                           const std::string &qwen4_columns_path, stbl::metal::compute::ComputeError &err);

// Each vector and trace in a view has a leading dimension of 1..kWideWidth positions.
// Weights are shared. Each scratch field holds its positions contiguously, with
// padding only between fields. Discard the batch if an encoder returns false.
bool hc_mix_columns_layout(const ModelShape &shape, uint32_t columns, HcMixLayout &out,
                           stbl::metal::compute::ComputeError &err);

bool encode_hc_norm_columns(const stbl::metal::compute::Dispatcher &dispatcher,
                            stbl::metal::compute::CommandBatch &batch, const ModelShape &shape,
                            const HcNormView &view, uint32_t columns, stbl::metal::compute::ComputeError &err);
bool encode_hc_mix_columns(const stbl::metal::compute::Dispatcher &dispatcher,
                           stbl::metal::compute::CommandBatch &batch, const ModelShape &shape,
                           const HcMixView &view, uint32_t columns, stbl::metal::compute::ComputeError &err);
bool encode_hc_combine_columns(const stbl::metal::compute::Dispatcher &dispatcher,
                               stbl::metal::compute::CommandBatch &batch, const ModelShape &shape,
                               const HcCombineView &view, uint32_t columns, stbl::metal::compute::ComputeError &err);
bool encode_hc_combine_norm_columns(const stbl::metal::compute::Dispatcher &dispatcher,
                                    stbl::metal::compute::CommandBatch &batch, const ModelShape &shape,
                                    const HcCombineNormView &view, uint32_t columns,
                                    stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
