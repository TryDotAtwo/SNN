#include "full_forward.cuh"
#ifdef SHD_LOCKSTEP
#include <cuda/atomic>
#endif
#include <type_traits>
#include "region_training_device.cuh"

#include <algorithm>

extern "C" int region_build_plan(uint32_t* out, size_t words);

namespace full_shd {
namespace native = region_snn_training;

static_assert(native::warps * native::cells == shd::full::neurons);
static_assert(native::warps * native::weight_stride == shd::full::parameters);
static_assert(native::blocks == shd::full::blocks && native::block_warps == shd::full::warps_per_block);

std::size_t native_plan_words() {
    return native::compute_plan_words + std::size_t(native::relay_plan_stride) * native::blocks;
}

std::size_t native_mailbox_words() {
#ifdef SHD_LOCKSTEP
    return 2*region_graph::roi_count+native::blocks;
#else
    return native::mailbox_word_offset<true>(region_graph::roi_count);
#endif
}

std::size_t native_forward_relay_words() {
    return std::size_t(native::blocks) * native::relay_carry_words;
}

int native_plan(uint32_t* plan, std::size_t words) { return region_build_plan(plan, words); }

void native_initial_weights(float* weights, uint32_t seed) {
    auto source = hybrid_add_weights(native::tiles, native::groups, native::inputs, native::warps, seed);
    for (int warp = 0; warp < native::warps; ++warp)
        for (int tile = 0; tile < native::tiles; ++tile)
            for (int row = 0; row < 16; ++row)
                for (int col = 0; col < 16; ++col)
                    if ((col - row + 16) % 16 >= native::tensor_fanin)
                        source[std::size_t(warp) * native::weight_stride + tile * 256 + row * 16 + col] = 0;
    std::copy(source.begin(), source.end(), weights);
}

namespace {

std::size_t forward_shared_bytes(ThresholdMode mode, LeakMode leak_mode) {
    const int banks = int(mode != ThresholdMode::Fixed) + int(leak_mode != LeakMode::Fixed);
    return native::relay_shared_bytes + banks * native::block_warps * thresholds_per_warp * sizeof(half);
}

const void* forward_kernel(ThresholdMode mode, LeakMode leak_mode, bool regional, bool continuous,
                           bool fp32_weights) {
    if (fp32_weights) {
        return regional && continuous && mode == ThresholdMode::PerModule && leak_mode == LeakMode::PerModule
            ? reinterpret_cast<const void*>(native::kernel<false, true, true, true, true, true, true>)
            : nullptr;
    }
    if (regional) {
        if (mode != ThresholdMode::PerModule || leak_mode != LeakMode::PerModule) return nullptr;
        return continuous ? reinterpret_cast<const void*>(native::kernel<false, true, true, true, true, true>)
                          : reinterpret_cast<const void*>(native::kernel<false, true, true, true, true>);
    }
    if (continuous) return nullptr;
    if (mode != ThresholdMode::Fixed && threshold_count(mode) == 0) return nullptr;
    if (leak_mode != LeakMode::Fixed && leak_count(leak_mode) == 0) return nullptr;
    if (mode == ThresholdMode::Fixed) {
        return leak_mode == LeakMode::Fixed
            ? reinterpret_cast<const void*>(native::kernel<false, true, false, false>)
            : reinterpret_cast<const void*>(native::kernel<false, true, false, true>);
    }
    return leak_mode == LeakMode::Fixed
        ? reinterpret_cast<const void*>(native::kernel<false, true, true, false>)
        : reinterpret_cast<const void*>(native::kernel<false, true, true, true>);
}

cudaError_t configure_forward(ThresholdMode mode, LeakMode leak_mode, bool regional,
                              bool continuous, bool fp32_weights) {
    const auto kernel = forward_kernel(mode, leak_mode, regional, continuous, fp32_weights);
    if (!kernel) return cudaErrorInvalidValue;
    const auto shared = forward_shared_bytes(mode, leak_mode);
    cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              shared);
    if (status != cudaSuccess) return status;
    int blocks_per_sm = 0, sms = 0, device = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel,
                32 * (native::block_warps + 1), shared);
    if (status != cudaSuccess) return status;
    if ((status = cudaGetDevice(&device)) != cudaSuccess) return status;
    if ((status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
        return status;
    return blocks_per_sm * sms >= native::blocks ? cudaSuccess : cudaErrorCooperativeLaunchTooLarge;
}

cudaError_t launch_forward(const float* weights, const uint32_t* plan, uint32_t* boxes,
                           float* final_v, uint32_t* final_spikes, unsigned ticks, const half* external,
                           half* pre_reset, cudaStream_t stream, Thresholds thresholds, Leaks leaks,
                           RegionDynamics dynamics, DynamicsTape dynamics_tape, FullTransport transport,
                           ForwardCarry carry, bool fp32_weights) {
    if (thresholds.mode != ThresholdMode::Fixed && !thresholds.master) return cudaErrorInvalidValue;
    if (leaks.mode != LeakMode::Fixed && !leaks.master) return cudaErrorInvalidValue;
    if (!dynamics.valid() || !dynamics_tape.valid() || !transport_valid(transport) || !carry.valid()
        || (transport_tracing(transport) && !transport_ticks_valid(ticks, transport.tick_origin))
        || (!dynamics.enabled() && (dynamics_tape.enabled() || transport_tracing(transport))))
        return cudaErrorInvalidValue;
    const auto kernel = forward_kernel(thresholds.mode, leaks.mode, dynamics.enabled(), carry.enabled(),
                                       fp32_weights);
    if (!kernel) return cudaErrorInvalidValue;
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS
#if SHD_CUBE_INDEXED_CARRY
    const bool indexed = carry.indexed;
    if (indexed && (!carry.enabled() || !dynamics.enabled() || fp32_weights)) return cudaErrorInvalidValue;
#else
    constexpr bool indexed = false;
#endif
#if defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER
#if defined(SHD_CUBE_LOCK25) && SHD_CUBE_LOCK25
    // Both event projection kernels repeat the opening current at ticks 10 and 20.
    if (carry.saving_path() != (SHD_CUBE_LOCK25 == 1) || !carry.event_spikes || carry.event_ticks != 25)
        return cudaErrorInvalidValue;
#endif
    if (carry.event_ticks != 5 && carry.event_ticks != 10 &&
        carry.event_ticks != 15 && carry.event_ticks != 20 && carry.event_ticks != 25) return cudaErrorInvalidValue;
    if (carry.enabled() && dynamics.enabled() && !fp32_weights &&
        (ticks != 25 || !external || !pre_reset || (carry.resuming() && !carry.saving_path()) ||
         dynamics_tape.enabled() || transport_tracing(transport))) return cudaErrorInvalidValue;
#endif
    if (carry.saving_path()) {
        if (!carry.enabled() || !dynamics.enabled() || fp32_weights || ticks != 25 ||
            !external || !pre_reset || !final_v || !final_spikes || carry.cube_totals ||
            dynamics_tape.enabled() || transport_tracing(transport) ||
            !carry.copies || carry.copies > 8) return cudaErrorInvalidValue;
        if (carry.resuming() && !indexed) {
            // Siblings can read the same source concurrently. All stores must
            // target the other layer; a grid has no global read-before-write.
            if (carry.previous_voltage == final_v || carry.previous_spikes == final_spikes)
                return cudaErrorInvalidValue;
            for (unsigned i=0; i<carry.copies; ++i)
                if (carry.parents[i] >= 8) return cudaErrorInvalidValue;
        }
    }
#endif
    if (carry.copies != 1) {
#if defined(SHD_CUBE_COUNTS) || defined(SHD_CUBE_TRAIN)
        if (!carry.copies || carry.copies > 8 || (carry.resuming() && !carry.saving_path()) || !carry.enabled() ||
            !dynamics.enabled() || ticks != 25 || fp32_weights) return cudaErrorInvalidValue;
#ifdef SHD_CUBE_TRAIN
        if (!carry.cube_totals || !dynamics_tape.enabled() || !transport_tracing(transport))
            return cudaErrorInvalidValue;
#endif
#else
        return cudaErrorInvalidValue;
#endif
    }
#ifdef SHD_LOCKSTEP
    const auto cleared=cudaMemsetAsync(boxes+2*region_graph::roi_count,0,native::blocks*sizeof(uint32_t),stream);
    if(cleared!=cudaSuccess)return cleared;
#endif
    if (!carry.resuming()) {
        const auto status = cudaMemsetAsync(boxes, 0, carry.copies * native_mailbox_words() * sizeof(uint32_t), stream);
        if (status != cudaSuccess) return status;
    }
    int poll = 1;
    uint32_t* disabled = nullptr;
    void* args[] = {&weights, &plan, &boxes, &final_v, &final_spikes, &ticks, &poll,
                    &disabled, &disabled, &external, &pre_reset, &thresholds, &leaks,
                    &dynamics, &dynamics_tape, &transport, &carry};
#ifdef SHD_CUBE_COUNTS
    // The relay waits only on its own CTA. An oversubscribed grid lets the
    // scheduler fill freed SMs, but a late source can miss its receiver.
    unsigned width=native::blocks;
#if SHD_CUBE_INDEXED_CARRY
    if (carry.indexed) {
        width=carry.grid_width;
        if (!carry.queue_ctas || !width || width>native::blocks) return cudaErrorInvalidValue;
    }
#endif
    if (carry.queue_ctas)
        return cudaLaunchKernel(kernel,dim3(width,carry.copies),32*(native::block_warps+1),
                               args,forward_shared_bytes(thresholds.mode,leaks.mode),stream);
#endif
    return cudaLaunchCooperativeKernel(kernel, dim3(native::blocks,carry.copies), 32 * (native::block_warps + 1),
              args, forward_shared_bytes(thresholds.mode, leaks.mode), stream);
}

}  // namespace

cudaError_t configure_native_forward(ThresholdMode mode, LeakMode leak_mode, bool regional,
                                     bool continuous) {
    return configure_forward(mode, leak_mode, regional, continuous, false);
}

cudaError_t configure_native_forward_fp32(ThresholdMode mode, LeakMode leak_mode, bool regional,
                                          bool continuous) {
    return configure_forward(mode, leak_mode, regional, continuous, true);
}

cudaError_t native_forward(const float* weights, const uint32_t* plan, uint32_t* boxes,
                           float* final_v, uint32_t* final_spikes, unsigned ticks,
                           const half* external, half* pre_reset, cudaStream_t stream,
                           Thresholds thresholds, Leaks leaks, RegionDynamics dynamics,
                           DynamicsTape dynamics_tape, FullTransport transport, ForwardCarry carry) {
    return launch_forward(weights, plan, boxes, final_v, final_spikes, ticks, external, pre_reset, stream,
                          thresholds, leaks, dynamics, dynamics_tape, transport, carry, false);
}

cudaError_t native_forward_fp32(const float* weights, const uint32_t* plan, uint32_t* boxes,
                                float* final_v, uint32_t* final_spikes, unsigned ticks,
                                const half* external, half* pre_reset, cudaStream_t stream,
                                Thresholds thresholds, Leaks leaks, RegionDynamics dynamics,
                                DynamicsTape dynamics_tape, FullTransport transport, ForwardCarry carry) {
    return launch_forward(weights, plan, boxes, final_v, final_spikes, ticks, external, pre_reset, stream,
                          thresholds, leaks, dynamics, dynamics_tape, transport, carry, true);
}

}  // namespace full_shd
