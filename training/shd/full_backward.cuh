#pragma once

#include "shd_full_graph.hpp"
#include "full_threshold.cuh"
#include "full_leak.cuh"
#include "full_dynamics.cuh"
#ifdef SHD_FLOW
#include "full_transport.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace full_shd {

struct TensorTargets {
    int tensor;
    int cuda[2][2];  // [source fragment][tap], -1 for no recipient
};

// Device pointers. All cell and parameter offsets use the native logical warp order.
struct BackwardLayout {
    const shd::full::TensorTile* tensors;
    const shd::full::CudaPair* pairs;
    const std::uint16_t* neuron_roi;
    const TensorTargets* targets;
};

using TensorTargetList = std::array<TensorTargets, shd::full::warps * shd::full::tiles_per_warp>;
inline constexpr int threshold_partial_warps = shd::full::tile_cells / shd::full::lanes;
inline constexpr int threshold_partials_count = threshold_modules * threshold_partial_warps;

TensorTargetList backward_targets(const shd::full::Graph& graph);

// `voltage` and caller-owned `delta` have shape [ticks][neurons]. Voltage is the
// native FP16 value before hard reset. `regional_error` is dL/dspike for each
// cell in an ROI, presented as [ticks][regions_count]. The asynchronous portal
// inputs are treated as externally provided currents during the backward pass.
// Accumulate unscaled gradients into the caller's FP32 native weight slab.
// Each non-null partial buffer accumulates into four FP32 entries per physical
// module. Zero before its first sample. Null freezes a parameter's gradient
// while still using its learned value in dynamics.
cudaError_t backward(const BackwardLayout& layout, const half* voltage,
                     const float* regional_error, const float* weights, half* delta,
                     float* accumulated_gradient, int ticks, float loss_scale,
                     cudaStream_t stream = nullptr, Thresholds thresholds = {},
                     float* threshold_partials = nullptr, Leaks leaks = {},
                     float* leak_partials = nullptr);

struct DetachedBoundary {
    // Constant inputs to the first step, in logical neuron/region order.
    // Voltage is the actual post-reset value and spikes were fired with the
    // preceding window's thresholds, which may differ after an update.
    const float* voltage = nullptr;
    const std::uint32_t* spikes = nullptr;
    const half* activity = nullptr;
};

struct RegionalAdjoints {
    const shd::full::Region* regions;
    RegionDynamics dynamics;
    DynamicsTape tape;
    float* current;        // [tick][region], scaled like the local FP16 adjoints
    float* activity;       // [tick][region], scratch for the reverse recurrence
    const float* remote;   // Optional unscaled gradient per published portal spike
    float* gradient;       // Optional [reset, strength, decay, incoming gain][region], unscaled
    DetachedBoundary initial{};
#ifdef SHD_FLOW
    const TransportRegion* routes = nullptr;
    const TransportEdge* edges = nullptr;
    const uint32_t* plan = nullptr;
    FullTransport trace{};
    int* pending = nullptr;
    int* cursor = nullptr;
    int* active = nullptr;
    int* remaining = nullptr;
    float* credit = nullptr;
#endif
};

// Pass null parameter gradient buffers to obtain only temporal adjoints. The
// second pass accepts the portal adjoints recovered from actual deliveries.
cudaError_t backward_regional(const BackwardLayout& layout, const half* voltage,
                              const float* regional_error, const float* weights, half* delta,
                              float* accumulated_gradient, int ticks, float loss_scale,
                              Thresholds thresholds, float* threshold_partials,
                              Leaks leaks, float* leak_partials, RegionalAdjoints regional,
                              cudaStream_t stream = nullptr);

cudaError_t reduce_threshold_gradients(float* partials, float* gradient, ThresholdMode mode,
                                      cudaStream_t stream = nullptr);
cudaError_t reduce_leak_gradients(float* partials, float* gradient, LeakMode mode,
                                 cudaStream_t stream = nullptr);

}  // namespace full_shd
