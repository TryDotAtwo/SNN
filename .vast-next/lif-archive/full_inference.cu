#include "full_inference.cuh"
#include <cuda_runtime.h>
#include <type_traits>

#ifndef SHD_INFERENCE_JOINT_PARAMETERS
#define SHD_INFERENCE_JOINT_PARAMETERS 0
#endif
#ifndef SHD_INFERENCE_PARAMETER_ABLATION
#define SHD_INFERENCE_PARAMETER_ABLATION 0
#endif

static_assert(SHD_INFERENCE_PARAMETER_ABLATION >= 0 && SHD_INFERENCE_PARAMETER_ABLATION <= 3);
static_assert(SHD_INFERENCE_PARAMETER_ABLATION == 0 || SHD_INFERENCE_JOINT_PARAMETERS == 0);

namespace full_shd {
namespace shape = shd::full;
constexpr int module_count = shape::tiles_per_warp + shape::cuda_groups;
constexpr int bank_count = shape::warps * module_count;
static_assert((2 * bank_count + regional_dynamics_halves) * sizeof(half) <= 64 * 1024 && module_count % 2 == 0);
static_assert(SHD_INFERENCE_JOINT_PARAMETERS >= 0 && SHD_INFERENCE_JOINT_PARAMETERS <= 3);
#if SHD_INFERENCE_JOINT_PARAMETERS == 1
__constant__ __align__(8) unsigned short combined_bank[2 * bank_count];
__device__ unsigned packed_module_staging[bank_count];
#else
__constant__ __align__(4) unsigned short threshold_bank[bank_count];
__constant__ __align__(4) unsigned short leak_bank[bank_count];
#endif
__constant__ uint2 regional_dynamics_bank[shape::regions_count];

template<bool IsLeak>
__device__ __forceinline__ const unsigned short* module_values() {
#if SHD_INFERENCE_JOINT_PARAMETERS == 1
    return combined_bank + (IsLeak ? bank_count : 0);
#else
    if constexpr (IsLeak) return leak_bank;
    return threshold_bank;
#endif
}

__device__ __forceinline__ PackedRegionDynamics inference_region_dynamics(unsigned roi) {
    const uint2 words = regional_dynamics_bank[roi];
    return {__ushort_as_half(words.x), __ushort_as_half(words.x >> 16),
            __ushort_as_half(words.y), __ushort_as_half(words.y >> 16)};
}

// Volatile PTX preserves a demand read at each module update. All lanes of a
// compute warp share the logical warp ID and unrolled module index.
__device__ __forceinline__ __half2 bank_tensor(unsigned base, unsigned module) {
#if defined(SHD_LIF_PAIR)
    // Adjacent modules share one aligned read. The bank is immutable during a launch.
    unsigned pair;
    unsigned address=base+2*(module&~1u);
    asm("ld.const.u32 %0,[%1];":"=r"(pair):"r"(address));
    half2 both;
    memcpy(&both,&pair,sizeof(pair));
    return (module&1)?__high2half2(both):__low2half2(both);
#else
    unsigned short bits;
    asm volatile("{ .reg .u32 address; mad.lo.u32 address, %2, 2, %1;"
                 " ld.const.u16 %0, [address]; }" : "=h"(bits)
                 : "r"(base), "r"(module) : "memory");
    return __half2half2(__ushort_as_half(bits));
#endif
}

__device__ __forceinline__ __half2 bank_pair(unsigned base, unsigned module) {
    unsigned bits;
    asm volatile("{ .reg .u32 address; mad.lo.u32 address, %2, 2, %1;"
                 " ld.const.u32 %0, [address]; }" : "=r"(bits)
                 : "r"(base), "r"(module) : "memory");
    return __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
}

template<auto Access>
struct InferenceValues {
    using Policy = decltype(Access);
    static constexpr bool is_leak = std::is_same_v<Policy, LeakAccess>;
    static constexpr float fixed_value = is_leak ? shape::leak : shape::threshold;
    // Timing-only bitmask selects the learned banks to replace with fixed values.
    static constexpr bool fixed_access = Access == Policy::Fixed ||
        (SHD_INFERENCE_PARAMETER_ABLATION & (is_leak ? 2 : 1)) != 0;
    unsigned word;
    __device__ __forceinline__ InferenceValues(const half* packed, unsigned warp) {
        const unsigned first = warp * module_count;
        if constexpr (Access == Policy::Constant) {
            word = static_cast<unsigned>(__cvta_generic_to_constant(module_values<is_leak>() + first));
        } else if constexpr (Access == Policy::Uniform) {
            word = __half_as_ushort(packed[0]);
        } else if constexpr (Access == Policy::Registers) {
            // 24 halfs fit in 12 words. A warp-striped load assigns one word
            // to each of lanes 0..11; the other lanes also participate in shfl.
            static_assert(module_count % 2 == 0 && module_count / 2 <= 32);
            unsigned lane = threadIdx.x & 31;
            word = 0;
            if (lane < module_count / 2) {
                auto ptr = packed + first + 2 * lane;
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(word) : "l"(ptr) : "memory");
            }
        }
    }
    __device__ __forceinline__ __half2 tensor(int t) const {
        if constexpr (fixed_access) return __float2half2_rn(fixed_value);
        if constexpr (Access == Policy::Uniform) return __half2half2(__ushort_as_half(word));
        if constexpr (Access == Policy::Registers) {
            unsigned both = __shfl_sync(0xffffffffu, word, t / 2);
            return __half2half2(__ushort_as_half((t & 1) ? both >> 16 : both));
        }
        return bank_tensor(word, t);
    }
    __device__ __forceinline__ __half2 cuda_pair(int g) const {
        if constexpr (fixed_access) return __float2half2_rn(fixed_value);
        if constexpr (Access == Policy::Uniform) return __half2half2(__ushort_as_half(word));
        if constexpr (Access == Policy::Registers) {
            static_assert(shape::tiles_per_warp % 2 == 0);
            unsigned bits = __shfl_sync(0xffffffffu, word, shape::tiles_per_warp / 2 + g);
            return __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
        }
        return bank_pair(word, shape::tiles_per_warp + 2 * g);
    }
};
struct ModuleValues {
    __half2 threshold, leak;
};

__device__ __forceinline__ unsigned combine_bits(unsigned short lo, unsigned short hi) {
    return unsigned(lo) | (unsigned(hi) << 16);
}

__device__ __forceinline__ __half2 split_bits(unsigned bits) {
    return __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
}

template<bool Regional>
struct JointModuleParameters {
    static constexpr bool active = Regional && SHD_INFERENCE_JOINT_PARAMETERS != 0;
    unsigned word0, word1;
    unsigned cached[SHD_INFERENCE_JOINT_PARAMETERS == 3 && active ? module_count : 1];
    __device__ __forceinline__ explicit JointModuleParameters(unsigned warp) {
        static_assert(shape::tiles_per_warp % 2 == 0 && shape::tiles_per_warp + shape::cuda_groups / 2 <= 32);
        if constexpr (active && SHD_INFERENCE_JOINT_PARAMETERS == 1) {
            word0 = static_cast<unsigned>(__cvta_generic_to_constant(module_values<false>() + 2 * warp * module_count));
        } else if constexpr (active && SHD_INFERENCE_JOINT_PARAMETERS == 2) {
            const unsigned lane = threadIdx.x & 31;
            const unsigned first = warp * module_count;
            auto cutoff = module_values<false>() + first;
            auto leak = module_values<true>() + first;
            word0 = word1 = 0;
            if (lane < shape::tiles_per_warp) {
                word0 = combine_bits(cutoff[lane], leak[lane]);
            } else if (lane < shape::tiles_per_warp + shape::cuda_groups / 2) {
                const unsigned module = 2 * lane - shape::tiles_per_warp;
                word0 = combine_bits(cutoff[module], cutoff[module + 1]);
                word1 = combine_bits(leak[module], leak[module + 1]);
            }
        } else if constexpr (active && SHD_INFERENCE_JOINT_PARAMETERS == 3) {
            auto cutoff = module_values<false>() + warp * module_count;
            auto leak = module_values<true>() + warp * module_count;
            #pragma unroll
            for (int t = 0; t < shape::tiles_per_warp; ++t)
                cached[t] = combine_bits(cutoff[t], leak[t]);
            #pragma unroll
            for (int module = shape::tiles_per_warp; module < module_count; module += 2) {
                cached[module] = combine_bits(cutoff[module], cutoff[module + 1]);
                cached[module + 1] = combine_bits(leak[module], leak[module + 1]);
            }
        }
    }
    __device__ __forceinline__ ModuleValues tensor(int t) const {
        if constexpr (!active) {
            return {};
        } else {
            unsigned bits;
            if constexpr (SHD_INFERENCE_JOINT_PARAMETERS == 1) {
#if defined(SHD_LIF_DUAL)
                unsigned a,b;
                asm("ld.const.v2.u32 {%0,%1},[%2];":"=r"(a),"=r"(b):"r"(word0+4*(t&~1)));
                bits=(t&1)?b:a;
#else
                asm volatile("{ .reg .u32 address; mad.lo.u32 address, %2, 4, %1;"
                             " ld.const.u32 %0, [address]; }" : "=r"(bits) : "r"(word0), "r"(t) : "memory");
#endif
            } else if constexpr (SHD_INFERENCE_JOINT_PARAMETERS == 2) {
                bits = __shfl_sync(0xffffffffu, word0, t);
            } else {
                bits = cached[t];
            }
            return {__half2half2(__ushort_as_half(bits)), __half2half2(__ushort_as_half(bits >> 16))};
        }
    }
    __device__ __forceinline__ ModuleValues cuda_pair(int g) const {
        if constexpr (!active) {
            return {};
        } else {
            unsigned cutoff, leak;
            if constexpr (SHD_INFERENCE_JOINT_PARAMETERS == 1) {
                const int module = shape::tiles_per_warp + 2 * g;
                asm volatile("{ .reg .u32 address; .reg .u64 pair; mad.lo.u32 address, %3, 4, %2;"
                             " ld.const.u64 pair, [address]; mov.b64 {%0,%1}, pair; }"
                             : "=r"(cutoff), "=r"(leak) : "r"(word0), "r"(module) : "memory");
            } else if constexpr (SHD_INFERENCE_JOINT_PARAMETERS == 2) {
                const int lane = shape::tiles_per_warp + g;
                cutoff = __shfl_sync(0xffffffffu, word0, lane);
                leak = __shfl_sync(0xffffffffu, word1, lane);
            } else {
                const int module = shape::tiles_per_warp + 2 * g;
                cutoff = cached[module];
                leak = cached[module + 1];
            }
            return {split_bits(cutoff), split_bits(leak)};
        }
    }
};
}  // namespace full_shd

#include "region_inference_device.cuh"

namespace full_shd {
namespace native = region_snn_inference;
#ifdef SHD_SERVICE_BUILD
constexpr int launch_warps=native::block_warps+1+native::svc_sum+int(native::svc_io);
#ifdef SHD_SERVICE_STATS
extern "C" int service_counters(uint2* out){
    return cudaMemcpyFromSymbol(out,native::arrivals,sizeof(native::arrivals));
}
#endif
#else
constexpr int launch_warps=native::block_warps+1;
#endif

static_assert(native::warps * native::cells == shape::neurons);
static_assert(native::warps * native::weight_stride == shape::parameters);
static_assert(native::blocks == shape::blocks && native::block_warps == shape::warps_per_block);

namespace {

template<class Mode>
__global__ void pack_values(const float* master, Mode mode, float fixed_value, half* packed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < bank_count) {
        packed[i] = __float2half_rn(mode == Mode::Fixed ? fixed_value :
                                    master[mode == Mode::Shared ? 0 : i]);
    }
}

#if SHD_INFERENCE_JOINT_PARAMETERS == 1
__global__ void pack_joint_values(const half* threshold, const half* leak) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bank_count) return;
    const unsigned module = i % module_count;
    if (module < shape::tiles_per_warp) {
        packed_module_staging[i] = combine_bits(__half_as_ushort(threshold[i]), __half_as_ushort(leak[i]));
    } else {
        const half* values = (module & 1) ? leak : threshold;
        const unsigned first = i & ~1u;
        packed_module_staging[i] = combine_bits(__half_as_ushort(values[first]),
                                                __half_as_ushort(values[first + 1]));
    }
}
#endif

__global__ void pack_dynamics(RegionDynamics master, half* packed) {
    const unsigned roi = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi >= shape::regions_count) return;
    const auto row = pack_region_dynamics(master, roi);
    half* dst = packed + roi * regional_dynamics_fields;
    dst[0] = row.reset_mix;
    dst[1] = row.adapt_strength;
    dst[2] = row.adapt_decay;
    dst[3] = row.incoming_gain;
}

const void* inference_kernel(ThresholdAccess access, LeakAccess leak, bool regional) {
    if (regional) {
        if (access != ThresholdAccess::Constant || leak != LeakAccess::Constant) return nullptr;
        return reinterpret_cast<const void*>(
            native::kernel<false, true, ThresholdAccess::Constant, LeakAccess::Constant, true>);
    }
    if (leak != LeakAccess::Fixed) {
        // This experiment always holds the per-module trained thresholds in constant memory.
        if (access != ThresholdAccess::Constant) return nullptr;
        switch (leak) {
            case LeakAccess::Uniform: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Constant, LeakAccess::Uniform>);
            case LeakAccess::Constant: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Constant, LeakAccess::Constant>);
            case LeakAccess::Registers: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Constant, LeakAccess::Registers>);
            default: return nullptr;
        }
    }
    switch (access) {
        case ThresholdAccess::Fixed: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Fixed>);
        case ThresholdAccess::Uniform: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Uniform>);
        case ThresholdAccess::Constant: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Constant>);
        case ThresholdAccess::Registers: return reinterpret_cast<const void*>(native::kernel<false, true, ThresholdAccess::Registers>);
    }
    return nullptr;
}

template<bool Signed = false>
__global__ void normalize(const uint32_t* counts, const shape::Region* regions,
                          int features, float readout_gain, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= features) return;
    const int roi = i % shape::regions_count;
    const float cells = float(regions[roi].cells * inference_bin_ticks);
    const uint32_t count = counts[i];
    if constexpr (Signed) {
        const int low = int(count & 0xffffu);
        const int high = int(count >> 16);
        output[i] = readout_gain * float(low + high) / cells;
        output[i + features] = readout_gain * float(low - high) / cells;
    } else {
        output[i] = readout_gain * float(count) / cells;
    }
}

}  // namespace

cudaError_t configure_native_inference() {
    return configure_native_inference(ThresholdAccess::Fixed);
}

cudaError_t configure_native_inference(ThresholdAccess access) {
    return configure_native_inference(access, LeakAccess::Fixed);
}

cudaError_t configure_native_inference(ThresholdAccess access, LeakAccess leak, bool regional) {
    const auto kernel = inference_kernel(access, leak, regional);
    if (!kernel) return cudaErrorInvalidValue;
    cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              native::relay_shared_bytes);
    if (status != cudaSuccess) return status;
    int blocks_per_sm = 0, sms = 0, device = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel,
                32 * launch_warps, native::relay_shared_bytes);
    if (status != cudaSuccess) return status;
    if ((status = cudaGetDevice(&device)) != cudaSuccess) return status;
    if ((status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
        return status;
    return blocks_per_sm * sms >= native::blocks ? cudaSuccess : cudaErrorCooperativeLaunchTooLarge;
}

cudaError_t native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                             unsigned ticks, const half* external, uint32_t* counts,
                             cudaStream_t stream) {
    return native_inference(weights, plan, boxes, ticks, external, counts, ThresholdAccess::Fixed, nullptr, stream);
}

cudaError_t prepare_inference_thresholds(const float* master, ThresholdMode mode, half* packed,
                                        cudaStream_t stream) {
    if (!packed || (mode != ThresholdMode::Fixed && !master)
        || (mode != ThresholdMode::Fixed && mode != ThresholdMode::Shared && mode != ThresholdMode::PerModule))
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    pack_values<<<(bank_count + threads - 1) / threads, threads, 0, stream>>>(master, mode, shape::threshold, packed);
    return cudaGetLastError();
}

cudaError_t prepare_inference_leaks(const float* master, LeakMode mode, half* packed,
                                   cudaStream_t stream) {
    if (!packed || (mode != LeakMode::Fixed && !master)
        || (mode != LeakMode::Fixed && mode != LeakMode::Shared && mode != LeakMode::PerModule))
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    pack_values<<<(bank_count + threads - 1) / threads, threads, 0, stream>>>(master, mode, shape::leak, packed);
    return cudaGetLastError();
}

cudaError_t upload_inference_constant_leaks(const half* packed, cudaStream_t stream) {
    if (!packed) return cudaErrorInvalidValue;
#if SHD_INFERENCE_JOINT_PARAMETERS == 1
    return cudaMemcpyToSymbolAsync(combined_bank, packed, bank_count * sizeof(half),
                                   bank_count * sizeof(half), cudaMemcpyDeviceToDevice, stream);
#else
    return cudaMemcpyToSymbolAsync(leak_bank, packed, sizeof(leak_bank), 0, cudaMemcpyDeviceToDevice, stream);
#endif
}

cudaError_t upload_inference_constant_thresholds(const half* packed, cudaStream_t stream) {
    if (!packed) return cudaErrorInvalidValue;
#if SHD_INFERENCE_JOINT_PARAMETERS == 1
    return cudaMemcpyToSymbolAsync(combined_bank, packed, bank_count * sizeof(half), 0,
                                   cudaMemcpyDeviceToDevice, stream);
#else
    return cudaMemcpyToSymbolAsync(threshold_bank, packed, sizeof(threshold_bank), 0, cudaMemcpyDeviceToDevice, stream);
#endif
}

cudaError_t upload_inference_constant_parameters(const half* thresholds, const half* leaks,
                                                bool regional, cudaStream_t stream) {
#if SHD_INFERENCE_JOINT_PARAMETERS == 1
    if (regional) {
        if (!thresholds || !leaks) return cudaErrorInvalidValue;
        void* packed = nullptr;
        auto status = cudaGetSymbolAddress(&packed, packed_module_staging);
        if (status != cudaSuccess) return status;
        constexpr int threads = 128;
        pack_joint_values<<<(bank_count + threads - 1) / threads, threads, 0, stream>>>(thresholds, leaks);
        if ((status = cudaGetLastError()) != cudaSuccess) return status;
        return cudaMemcpyToSymbolAsync(combined_bank, packed, sizeof(combined_bank), 0,
                                       cudaMemcpyDeviceToDevice, stream);
    }
#else
    (void)regional;
#endif
    if (thresholds) {
        const auto status = upload_inference_constant_thresholds(thresholds, stream);
        if (status != cudaSuccess) return status;
    }
    return leaks ? upload_inference_constant_leaks(leaks, stream) : cudaSuccess;
}

cudaError_t prepare_inference_dynamics(RegionDynamics master, half* packed, cudaStream_t stream) {
    if (!master.enabled() || !master.valid() || !packed) return cudaErrorInvalidValue;
    constexpr int threads = 128;
    pack_dynamics<<<(shape::regions_count + threads - 1) / threads, threads, 0, stream>>>(master, packed);
    return cudaGetLastError();
}

cudaError_t upload_inference_constant_dynamics(const half* packed, cudaStream_t stream) {
    if (!packed) return cudaErrorInvalidValue;
    return cudaMemcpyToSymbolAsync(regional_dynamics_bank, packed, sizeof(regional_dynamics_bank), 0,
                                    cudaMemcpyDeviceToDevice, stream);
}

cudaError_t native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                             unsigned ticks, const half* external, uint32_t* counts,
                             ThresholdAccess access, const half* packed, cudaStream_t stream) {
    return native_inference(weights, plan, boxes, ticks, external, counts, access, packed, LeakAccess::Fixed, nullptr, stream);
}

static cudaError_t launch_native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                                          unsigned ticks, const half* external, uint32_t* counts,
                                          ThresholdAccess access, const half* packed, LeakAccess leak,
                                          const half* packed_leaks, cudaStream_t stream, bool regional,
                                          InferenceEvents events, bool signed_counts) {
#ifndef SHD_NATIVE_SIGNED_SPIKE_COUNTS
    if (signed_counts) return cudaErrorNotSupported;
#endif
    const auto kernel = inference_kernel(access, leak, regional);
    if (!kernel || ((leak == LeakAccess::Registers || leak == LeakAccess::Uniform) && !packed_leaks)
        || ((access == ThresholdAccess::Registers || access == ThresholdAccess::Uniform) && !packed))
        return cudaErrorInvalidValue;
    if (!ticks || ticks % inference_bin_ticks != 0 || !counts || bool(events.begin) != bool(events.end))
        return cudaErrorInvalidValue;
    constexpr size_t mailbox_words = native::mailbox_word_offset<true>(shape::regions_count);
#ifdef SHD_ARCH_STREAM
    if (!regional || !external || ticks%32) return cudaErrorInvalidValue;
#endif
#if defined(SHD_EPISODES) && !defined(SHD_ARCH_STREAM)
    if (ticks%32 || !regional) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(boxes, 0, (ticks/32)*(mailbox_words+native::blocks) * sizeof(uint32_t), stream);
#else
    auto status = cudaMemsetAsync(boxes, 0, mailbox_words * sizeof(uint32_t), stream);
#endif
    if (status != cudaSuccess) return status;
    int poll = 1;
    uint32_t* disabled = nullptr;
    void* args[] = {&weights, &plan, &boxes, &external, &counts, &ticks,
#ifdef SHD_NATIVE_SIGNED_SPIKE_COUNTS
                    &signed_counts,
#endif
                    &poll, &disabled, &disabled, &packed, &packed_leaks};
    if (events.begin) {
        status = cudaEventRecord(events.begin, stream);
        if (status != cudaSuccess) return status;
    }
    status = cudaLaunchCooperativeKernel(kernel, native::blocks, 32 * launch_warps,
                                         args, native::relay_shared_bytes, stream);
    if (status != cudaSuccess || !events.end) return status;
    return cudaEventRecord(events.end, stream);
}

cudaError_t native_inference(const float* weights, const uint32_t* plan, uint32_t* boxes,
                             unsigned ticks, const half* external, uint32_t* counts,
                             ThresholdAccess access, const half* packed, LeakAccess leak,
                             const half* packed_leaks, cudaStream_t stream, bool regional,
                             InferenceEvents events) {
    return launch_native_inference(weights, plan, boxes, ticks, external, counts, access, packed, leak,
                                   packed_leaks, stream, regional, events, false);
}

cudaError_t native_inference_signed(const float* weights, const uint32_t* plan, uint32_t* boxes,
                                    unsigned ticks, const half* external, uint32_t* counts,
                                    ThresholdAccess access, const half* packed, LeakAccess leak,
                                    const half* packed_leaks, cudaStream_t stream, bool regional) {
    return launch_native_inference(weights, plan, boxes, ticks, external, counts, access, packed, leak,
                                   packed_leaks, stream, regional, {}, true);
}

cudaError_t normalize_inference_counts(const uint32_t* counts, const shape::Region* regions,
                                       unsigned ticks, float readout_gain, float* features,
                                       cudaStream_t stream) {
    if (!ticks || ticks % inference_bin_ticks != 0 || !counts || !regions || !features)
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const int size = int(ticks / inference_bin_ticks) * shape::regions_count;
    normalize<false><<<(size + threads - 1) / threads, threads, 0, stream>>>(counts, regions, size, readout_gain, features);
    return cudaGetLastError();
}

cudaError_t normalize_signed_inference_counts(const uint32_t* counts, const shape::Region* regions,
                                              unsigned ticks, float readout_gain, float* features,
                                              cudaStream_t stream) {
    if (!ticks || ticks % inference_bin_ticks != 0 || !counts || !regions || !features)
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const int size = int(ticks / inference_bin_ticks) * shape::regions_count;
    normalize<true><<<(size + threads - 1) / threads, threads, 0, stream>>>(counts, regions, size, readout_gain, features);
    return cudaGetLastError();
}

}  // namespace full_shd


