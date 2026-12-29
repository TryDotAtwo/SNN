#pragma once

#include "shd_full_graph.hpp"

#include <cuda_fp16.h>
#include <cstring>
#include <cstdint>

namespace full_shd {

// Device FP32 vectors in logical region order. An empty set selects the
// original hard-reset kernel with unit incoming gain and no adaptation.
struct RegionDynamics {
    const float* reset_mix = nullptr;
    const float* adapt_strength = nullptr;
    const float* adapt_decay = nullptr;
    const float* incoming_gain = nullptr;

    __host__ __device__ bool enabled() const { return reset_mix != nullptr; }
    __host__ __device__ bool valid() const {
        return enabled() == bool(adapt_strength) && enabled() == bool(adapt_decay)
            && enabled() == bool(incoming_gain);
    }
};

struct DynamicsTape {
    // Tick-major [ticks][regions]. Each tick stores the state used to form
    // that tick's drive, the summed incoming current before regional gain,
    // and the preceding tick's local portal count (zero at first tick).
    half* adaptation = nullptr;
    half* incoming = nullptr;
    std::uint8_t* portal_count = nullptr;

    __host__ __device__ bool enabled() const { return adaptation != nullptr; }
    __host__ __device__ bool valid() const {
        return enabled() == bool(incoming) && enabled() == bool(portal_count);
    }
};

struct alignas(8) PackedRegionDynamics {
    half reset_mix;
    half adapt_strength;
    half adapt_decay;
    half incoming_gain;
};

inline constexpr int regional_dynamics_fields = 4;
inline constexpr int regional_dynamics_halves = regional_dynamics_fields * shd::full::regions_count;
static_assert(sizeof(PackedRegionDynamics) == regional_dynamics_fields * sizeof(half));

__device__ __forceinline__ PackedRegionDynamics pack_region_dynamics(RegionDynamics params, unsigned roi) {
    return {__float2half_rn(params.reset_mix[roi]), __float2half_rn(params.adapt_strength[roi]),
            __float2half_rn(params.adapt_decay[roi]), __float2half_rn(params.incoming_gain[roi])};
}

__device__ __forceinline__ half portal_rate(unsigned count) {
    return __float2half_rn(float(count) * (1.f / shd::full::portal_lanes));
}

__device__ __forceinline__ half update_adaptation(half prior, half decay, unsigned count) {
    const half complement = __hsub(__float2half_rn(1.f), decay);
    return __hfma(decay, prior, __hmul(complement, portal_rate(count)));
}

__device__ __forceinline__ half apply_regional_drive(PackedRegionDynamics params, half incoming,
                                                     half external, half activity) {
    return __hfma(__hneg(params.adapt_strength), activity, __hfma(params.incoming_gain, incoming, external));
}

// Interpolate between hard reset (mix=0) and subtracting the threshold
// (mix=1) on spikes. A separate overload reconstructs exactly the same state
// from the taped pre-reset voltage for backward.
__device__ __forceinline__ half reset_voltage(half voltage, half cutoff, half mix) {
    return __hge(voltage, cutoff) ? __hmul(mix, __hsub(voltage, cutoff)) : voltage;
}

__device__ __forceinline__ half2 reset_voltage(half2 voltage, half2 cutoff, half mix, unsigned fired) {
#if defined(SHD_INFERENCE_HARD_RESET_ABLATION) && SHD_INFERENCE_HARD_RESET_ABLATION
    // Timing-only diagnostic. This changes the checkpoint's spike dynamics.
    const half2 after = __float2half2_rn(0.f);
#else
    const half2 after = __hmul2(__half2half2(mix), __hsub2(voltage, cutoff));
#endif
    unsigned before_bits, after_bits;
    memcpy(&before_bits, &voltage, sizeof(before_bits));
    memcpy(&after_bits, &after, sizeof(after_bits));
#if defined(SHD_LIF_LOP)
    unsigned selected;
    asm("lop3.b32 %0,%1,%2,%3,0xca;":"=r"(selected):"r"(fired),"r"(after_bits),"r"(before_bits));
#else
    const unsigned selected = (before_bits & ~fired) | (after_bits & fired);
#endif
    half2 output;
    memcpy(&output, &selected, sizeof(output));
    return output;
}

}  // namespace full_shd
