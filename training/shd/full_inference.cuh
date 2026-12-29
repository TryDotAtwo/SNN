#pragma once

#include "shd_full_graph.hpp"
#include "full_threshold.cuh"
#include "full_leak.cuh"
#include "full_dynamics.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace full_shd {

#ifdef SHD_STREAM_FINE
inline constexpr int inference_bin_ticks = 2;
#else
inline constexpr int inference_bin_ticks = 10;
#endif
enum class ThresholdAccess { Fixed, Uniform, Constant, Registers };
enum class LeakAccess { Fixed, Uniform, Constant, Registers };

// Optional caller-owned events. Both are recorded on the launch stream,
// immediately before and after the recurrent kernel.
struct InferenceEvents {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
};

// device_packed contains one binary16 threshold per [logical warp][Tensor
// tile, then scalar CUDA group]. Shared master values are broadcast on pack.
cudaError_t prepare_inference_thresholds(const float* device_master, ThresholdMode mode,
                                        half* device_packed, cudaStream_t stream = nullptr);
// Upload once per model revision, after previous users of the device's
// constant bank finish. Launch consumers after this copy on the same stream
// or use an event when sharing the bank across streams.
cudaError_t upload_inference_constant_thresholds(const half* device_packed,
                                                cudaStream_t stream = nullptr);

// LEAK has the same [logical warp][Tensor tile, then CUDA group] order.
cudaError_t prepare_inference_leaks(const float* device_master, LeakMode mode, half* device_packed,
                                   cudaStream_t stream = nullptr);
cudaError_t upload_inference_constant_leaks(const half* device_packed, cudaStream_t stream = nullptr);

// Omit banks that the selected inference path does not read. Regional
// inference may use a joint layout of the same two binary16 tables.
cudaError_t upload_inference_constant_parameters(const half* thresholds, const half* leaks,
                                                bool regional, cudaStream_t stream = nullptr);

cudaError_t prepare_inference_dynamics(RegionDynamics device_master, half* device_packed,
                                      cudaStream_t stream = nullptr);
cudaError_t upload_inference_constant_dynamics(const half* device_packed, cudaStream_t stream = nullptr);

cudaError_t configure_native_inference();
cudaError_t configure_native_inference(ThresholdAccess access, LeakAccess leak, bool regional = false);
cudaError_t configure_native_inference(ThresholdAccess access);

// Counts are bin-major [ticks / inference_bin_ticks][998]. Each compute warp
// counts its own emitted spikes, then writes one exact integer per ROI and bin.
cudaError_t native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                             unsigned ticks, const half* external, uint32_t* counts,
                             cudaStream_t stream = nullptr);
cudaError_t native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                             unsigned ticks, const half* external, uint32_t* counts,
                             ThresholdAccess access, const half* device_packed,
                             cudaStream_t stream = nullptr);

cudaError_t native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                             unsigned ticks, const half* external, uint32_t* counts,
                             ThresholdAccess access, const half* device_packed,
                             LeakAccess leak, const half* device_packed_leaks,
                             cudaStream_t stream = nullptr, bool regional = false,
                             InferenceEvents events = {});

cudaError_t normalize_inference_counts(const uint32_t* counts, const shd::full::Region* regions,
                                       unsigned ticks, float readout_gain, float* features,
                                       cudaStream_t stream = nullptr);

// Optional packed-signed build: each word holds [high-half count][low-half count].
cudaError_t native_inference_signed(const float* weights, const uint32_t* plan, uint32_t* boxes,
                                    unsigned ticks, const half* external, uint32_t* counts,
                                    ThresholdAccess access, const half* device_packed,
                                    LeakAccess leak, const half* device_packed_leaks,
                                    cudaStream_t stream = nullptr, bool regional = false);
cudaError_t normalize_signed_inference_counts(const uint32_t* counts, const shd::full::Region* regions,
                                              unsigned ticks, float readout_gain, float* features,
                                              cudaStream_t stream = nullptr);

}  // namespace full_shd

