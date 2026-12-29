#pragma once

#include "full_threshold.cuh"
#include "full_leak.cuh"
#include "full_dynamics.cuh"
#include "full_transport.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace full_shd {

// Storage keeps its 25-frame stride for every checkpoint. Only the specialized
// inference path can truncate the second count window without retraining.
#if defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER && defined(SHD_CUBE_PREFIX)
inline constexpr unsigned cube_prefix = SHD_CUBE_PREFIX;
static_assert(cube_prefix > 10 && cube_prefix <= 25);
#else
inline constexpr unsigned cube_prefix = 25;
#endif

std::size_t native_plan_words();
std::size_t native_mailbox_words();
int native_plan(uint32_t* plan, std::size_t words);
void native_initial_weights(float* weights, uint32_t seed);
std::size_t native_forward_relay_words();

#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS && \
    defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER && defined(SHD_CUBE_PACKED_CARRY) && \
    SHD_CUBE_PACKED_CARRY && !defined(SHD_CUBE_TRAIN)
#define SHD_CUBE_INDEXED_CARRY 1
struct ForwardCarryState {
#else
#define SHD_CUBE_INDEXED_CARRY 0
struct ForwardCarry {
#endif
    // The previous native outputs use per-neuron FP32 post-reset voltages
    // and binary spikes. Leaving both null starts an independent stream.
    const float* previous_voltage = nullptr;
    const uint32_t* previous_spikes = nullptr;
    half* activity = nullptr;  // [998] recurrent regional states
    uint32_t* relay = nullptr;  // [native_forward_relay_words()] local boxes and mirrors
    uint32_t* cube_totals = nullptr; // Training counts [copies][cube_partial ? 5 : 2][998].
    unsigned copies = 1; // Independent trajectories in grid.y, shared weights.
    bool queue_ctas = false; // Counts only, overcommit permits asynchronous block starts.
    bool cube_partial = false; // Training only. Snapshot the running count at 5, 15 and 20.
#ifdef SHD_CUBE_EVENT_TRAIN
    const float* event_training = nullptr; // Current move, from the recurrent rollout, no labels.
#endif
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS
    // Previous-layer slots may repeat. Only the large neuronal inputs are
    // indirect. Mutable boxes, activity and relay are pre-gathered per child.
    unsigned char parents[8]{};
    bool save_path = false;
    unsigned event_ticks = 25; // FAST_INFER only. External storage still spans 25 frames.
#if SHD_CUBE_INDEXED_CARRY
    // Dense [copy][warp][60 packed words], also supplied in reset mode.
    // Use the current layer's spike output, never the parent layer.
    uint32_t* event_spikes = nullptr;
    const uint32_t* event_input = nullptr; // [copy][9], temporary tick-0 pulses only
#endif
    __host__ __device__ bool saving_path() const { return save_path; }
#else
    __host__ __device__ constexpr bool saving_path() const { return false; }
#endif

    __host__ __device__ bool enabled() const { return relay != nullptr; }
    __host__ __device__ bool resuming() const { return previous_voltage != nullptr; }
    __host__ __device__ bool valid() const {
#if SHD_CUBE_INDEXED_CARRY
#if defined(SHD_CUBE_EVENT_CELLS) && SHD_CUBE_EVENT_CELLS
        if (bool(event_spikes) != bool(event_input) || (event_spikes && (event_ticks != 25 || !enabled()))) return false;
#else
        if (event_spikes) return false;
#endif
#endif
        return enabled() == bool(activity) && resuming() == bool(previous_spikes)
            && (enabled() || !resuming());
    }
};

#if SHD_CUBE_INDEXED_CARRY
// The grid reads this table in parameter space once per CTA. Only the small
// state above gets mutable pointers for the selected source and destination.
struct ForwardCarry : ForwardCarryState {
    uint64_t indexed = 0;
    uint8_t block_map[8][46]{};
    unsigned grid_width = 46;
    // Slots 0..15 address full packed images. For each physical block, the
    // caller assigns unique destinations disjoint from all active readers.
    uint8_t src_slot[8][46]{};
    uint8_t dst_slot[8][46]{};
};
#else
using ForwardCarryState = ForwardCarry;
#endif

cudaError_t configure_native_forward(ThresholdMode mode = ThresholdMode::Fixed,
                                    LeakMode leak_mode = LeakMode::Fixed, bool regional = false,
                                    bool continuous = false);
cudaError_t native_forward(const float* weights, const uint32_t* plan, uint32_t* boxes,
                           float* final_v, uint32_t* final_spikes, unsigned ticks,
                           const half* external, half* pre_reset, cudaStream_t stream = nullptr,
                           Thresholds thresholds = {}, Leaks leaks = {}, RegionDynamics dynamics = {},
                           DynamicsTape dynamics_tape = {}, FullTransport transport = {},
                           ForwardCarry carry = {});

cudaError_t configure_native_forward_fp32(ThresholdMode mode, LeakMode leak_mode, bool regional,
                                          bool continuous);
cudaError_t native_forward_fp32(const float* weights, const uint32_t* plan, uint32_t* boxes,
                                float* final_v, uint32_t* final_spikes, unsigned ticks,
                                const half* external, half* pre_reset, cudaStream_t stream,
                                Thresholds thresholds, Leaks leaks, RegionDynamics dynamics,
                                DynamicsTape dynamics_tape, FullTransport transport, ForwardCarry carry);

}  // namespace full_shd
