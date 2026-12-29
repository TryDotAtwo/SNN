#pragma once

#include "full_threshold.cuh"

namespace full_shd {

enum class LeakMode : int { Fixed = 0, Shared = 1, PerModule = 2 };

inline constexpr float min_leak = 0.0f;
// Keep the rounded forward coefficient strictly below one.
inline constexpr float max_leak = 0.99951171875f;

struct Leaks {
    LeakMode mode = LeakMode::Fixed;
    const float* master = nullptr;  // FP32, in the same order as the firing thresholds.
};

__host__ __device__ constexpr int leak_count(LeakMode mode) {
    return mode == LeakMode::Shared ? 1 : mode == LeakMode::PerModule ? threshold_modules : 0;
}

__device__ inline half leak_half(Leaks leaks, int module) {
    const float value = leaks.mode == LeakMode::Fixed ? shd::full::leak
        : leaks.master[leaks.mode == LeakMode::Shared ? 0 : module];
    return __float2half_rn(value);
}

__device__ inline float leak_float(Leaks leaks, int module) {
    return __half2float(leak_half(leaks, module));
}

}  // namespace full_shd
