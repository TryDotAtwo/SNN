#pragma once

#include "shd_full_graph.hpp"

#include <cuda_fp16.h>

namespace full_shd {

enum class ThresholdMode : int { Fixed = 0, Shared = 1, PerModule = 2 };

inline constexpr int thresholds_per_warp = shd::full::tiles_per_warp + shd::full::cuda_groups;
inline constexpr int threshold_modules = shd::full::warps * thresholds_per_warp;
inline constexpr float min_threshold = 0.25f;
inline constexpr float max_threshold = 4.0f;
static_assert(thresholds_per_warp == 24 && threshold_modules == 13248);

struct Thresholds {
    ThresholdMode mode = ThresholdMode::Fixed;
    const float* master = nullptr;  // Device FP32, in logical warp order.
};

__host__ __device__ constexpr int threshold_count(ThresholdMode mode) {
    return mode == ThresholdMode::Shared ? 1 : mode == ThresholdMode::PerModule ? threshold_modules : 0;
}

__host__ __device__ constexpr int threshold_module(int logical_cell) {
    using namespace shd::full;
    const int warp = logical_cell / cells_per_warp;
    const int slot = logical_cell % cells_per_warp;
    const int module = slot < tensor_cells ? slot / tile_cells : tiles_per_warp + (slot - tensor_cells) / lanes;
    return warp * thresholds_per_warp + module;
}

__device__ inline half threshold_half(Thresholds thresholds, int module) {
    const float value = thresholds.mode == ThresholdMode::Fixed ? shd::full::threshold
        : thresholds.master[thresholds.mode == ThresholdMode::Shared ? 0 : module];
    return __float2half_rn(value);
}

__device__ inline float threshold_float(Thresholds thresholds, int module) {
    return __half2float(threshold_half(thresholds, module));
}

// The derivative of x / (1 + 5*abs(x)), used in the backward pass for a hard spike.
__host__ __device__ inline float surrogate_slope(float margin) {
    const float distance = 1.0f + 5.0f * (margin < 0.0f ? -margin : margin);
    return 1.0f / (distance * distance);
}

}  // namespace full_shd
