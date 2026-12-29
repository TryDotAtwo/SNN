#pragma once

#include "hybrid_ring_config.cuh"
#include "region_matched.hpp"
#include "region_relay_device.cuh"

#ifndef HYBRID_REGION_SHARED_EDGE_WORDS
#define HYBRID_REGION_SHARED_EDGE_WORDS 0
#endif
#ifndef HYBRID_REGION_SHARED_TENSOR_WORDS
#define HYBRID_REGION_SHARED_TENSOR_WORDS 2
#endif
#ifndef HYBRID_REGION_MMA_BEFORE_RECEIVE
#define HYBRID_REGION_MMA_BEFORE_RECEIVE 2
#endif
#ifndef HYBRID_REGION_SHARED_TENSOR_BIAS
#define HYBRID_REGION_SHARED_TENSOR_BIAS 0
#endif
#ifndef HYBRID_REGION_GAIN_LOG2
#define HYBRID_REGION_GAIN_LOG2 11
#endif
#ifndef HYBRID_REGION_TICK_UNROLL
#define HYBRID_REGION_TICK_UNROLL 1
#endif
#ifndef HYBRID_REGION_SCHEDULER_LAYOUT
#define HYBRID_REGION_SCHEDULER_LAYOUT 0
#endif
#ifndef HYBRID_REGION_COUNT_MAILBOXES
#define HYBRID_REGION_COUNT_MAILBOXES 0
#endif
#ifndef HYBRID_REGION_LDMATRIX_WEIGHTS
#define HYBRID_REGION_LDMATRIX_WEIGHTS 0
#endif
#ifndef HYBRID_REGION_PACK_CURRENT
#define HYBRID_REGION_PACK_CURRENT 0
#endif
#ifndef HYBRID_REGION_TILE_ROTATION
#define HYBRID_REGION_TILE_ROTATION 0
#endif
#ifndef HYBRID_REGION_CUDA_EPILOGUE
#define HYBRID_REGION_CUDA_EPILOGUE 0
#endif
#ifndef HYBRID_REGION_LATTICE_RETURN_PAIRS
#define HYBRID_REGION_LATTICE_RETURN_PAIRS 0
#endif
#define HYBRID_REGION_PRAGMA_IMPL(args) _Pragma(#args)
#define HYBRID_REGION_PRAGMA(args) HYBRID_REGION_PRAGMA_IMPL(args)

namespace region_snn_training {
namespace relay_detail = region_snn::relay_detail;
using region_snn::mailbox_word_offset;
using region_snn::publish_global;
using region_snn::relay;
constexpr int tiles = region_graph::tensor_tiles_per_warp;
#ifndef HYBRID_REGION_PACK_CUDA_SPIKES
#define HYBRID_REGION_PACK_CUDA_SPIKES 0
#endif
#ifndef HYBRID_REGION_FUSE_CUDA_PAIRS
#define HYBRID_REGION_FUSE_CUDA_PAIRS 0
#endif
#ifndef HYBRID_REGION_CUDA_WEIGHT_VECTOR
#define HYBRID_REGION_CUDA_WEIGHT_VECTOR 0
#endif
constexpr bool fuse_cuda_pairs = HYBRID_REGION_FUSE_CUDA_PAIRS != 0;
constexpr int cuda_weight_vector = HYBRID_REGION_CUDA_WEIGHT_VECTOR;
static_assert(cuda_weight_vector >= 0 && cuda_weight_vector <= 2);
constexpr bool pack_cuda_spikes = HYBRID_REGION_PACK_CUDA_SPIKES != 0;
constexpr int groups = region_graph::cuda_groups_per_warp;
constexpr int pairs = groups / 2;
constexpr int lattice_return_pairs = HYBRID_REGION_LATTICE_RETURN_PAIRS;
static_assert(lattice_return_pairs >= 0 && lattice_return_pairs <= pairs);
static_assert(!lattice_return_pairs || (fuse_cuda_pairs && !pack_cuda_spikes));
constexpr int inputs = region_graph::matched_cuda_inputs;
constexpr int warps = region_graph::compute_warp_count;
constexpr int blocks = region_graph::compute_block_count;
constexpr int block_warps = region_graph::compute_warps_per_block;
constexpr int scheduler_layout = HYBRID_REGION_SCHEDULER_LAYOUT;
constexpr bool count_mailboxes = HYBRID_REGION_COUNT_MAILBOXES != 0;
constexpr bool ldmatrix_weights = HYBRID_REGION_LDMATRIX_WEIGHTS != 0;
constexpr int pack_current = HYBRID_REGION_PACK_CURRENT;
constexpr int tile_rotation = HYBRID_REGION_TILE_ROTATION;
constexpr int cuda_epilogue = HYBRID_REGION_CUDA_EPILOGUE;
constexpr int block_threads = 32 * block_warps;
constexpr int tensor_cells = tiles * 128;
constexpr int cells = tensor_cells + groups * 32;
constexpr int weight_stride = tiles * 256 + tensor_cells + groups * (inputs + 2) * 32;
constexpr int plan_stride = 68;
constexpr int shared_only = -2;
constexpr int publish_only = -3;
constexpr unsigned current_bits = 10;
constexpr unsigned current_limit = (1u << current_bits) - 1;
constexpr unsigned route_slot_shift = 2 * current_bits + 1;
constexpr unsigned route_slot_limit = (1u << (31 - route_slot_shift)) - 1;
constexpr unsigned route_multiplier_mask = (1u << route_slot_shift) - 1;
static_assert(region_graph::roi_count - 1 <= route_slot_limit);
constexpr unsigned remote_flag = 0x80000000u;
constexpr unsigned max_regions_per_block = region_graph::max_regions_per_block;
constexpr size_t compute_plan_words = size_t(plan_stride) * warps;
constexpr unsigned relay_plan_stride = 1 + relay_detail::source_capacity;
constexpr unsigned relay_mailbox_words = max_regions_per_block + region_graph::roi_count + block_warps;
constexpr int portal_lanes = region_graph::matched_portal_lanes;
constexpr bool clique = region_graph::matched_local_portal_clique;
static_assert(!count_mailboxes || !clique);
static_assert(!scheduler_layout || block_warps == 12);
constexpr int tensor_fanin = region_graph::matched_tensor_fanin;
constexpr int shared_edges = HYBRID_REGION_SHARED_EDGE_WORDS;
constexpr int shared_tensor = HYBRID_REGION_SHARED_TENSOR_WORDS;
constexpr bool shared_tensor_bias = HYBRID_REGION_SHARED_TENSOR_BIAS != 0;
constexpr int shared_tile_words = shared_tensor + (shared_tensor_bias ? 2 : 0);
constexpr int early_tiles = HYBRID_REGION_MMA_BEFORE_RECEIVE;
constexpr unsigned shared_parameter_words = block_threads * (shared_edges + tiles * shared_tile_words);
constexpr size_t shared_bytes = sizeof(unsigned) * (shared_parameter_words + max_regions_per_block);
constexpr unsigned relay_carry_words = max_regions_per_block + region_graph::roi_count;
constexpr size_t relay_shared_bytes = sizeof(unsigned) * (shared_parameter_words + relay_mailbox_words);
constexpr int gain_log2 = HYBRID_REGION_GAIN_LOG2;
static_assert(gain_log2 >= 7 && gain_log2 <= 14);
constexpr float scale = 1.f / (1u << gain_log2);
static_assert(portal_lanes >= 1 && portal_lanes <= 32);
static_assert(tensor_fanin >= 1 && tensor_fanin <= 16);
static_assert(shared_edges >= 0 && shared_edges <= pairs * inputs);
static_assert(shared_tensor >= 0 && shared_tensor <= 4);
static_assert(!shared_tensor_bias || shared_tensor == 0 || shared_tensor == 2);
static_assert(!ldmatrix_weights || (shared_tensor == 4 && !shared_tensor_bias));
static_assert(pack_current >= 0 && pack_current <= 2);
static_assert(tile_rotation >= 0 && tile_rotation <= 3);
static_assert(cuda_epilogue >= 0 && cuda_epilogue <= 2);
static_assert(early_tiles >= 0 && early_tiles <= tiles);
static_assert(!lattice_return_pairs || !shared_tensor_bias);

__device__ __forceinline__ bool exact_lattice_weight(unsigned bits, int max_units) {
    const __half2 h = fast_warp::unpack_half2(bits);
    const float2 f = __half22float2(h);
    const float a = f.x * 64.0f, b = f.y * 64.0f;
    return fabsf(a) <= max_units && fabsf(b) <= max_units &&
           a == truncf(a) && b == truncf(b);
}

__device__ __forceinline__ unsigned select_bias(unsigned mask, unsigned spiked, unsigned resting) {
    unsigned result;
    asm("lop3.b32 %0,%1,%2,%3,0xca;" : "=r"(result) : "r"(mask), "r"(spiked), "r"(resting));
    return result;
}

template<int Regions>
__host__ __device__ constexpr int pair_region(int pair) {
    return (pair < (Regions - 1) * (pairs / Regions)) ? pair / (pairs / Regions) : Regions - 1;
}

template<int Regions>
__host__ __device__ constexpr int tensor_slot(int pair) {
    const int region = pair_region<Regions>(pair);
    return 2 * (tiles / Regions) * region + pair - (pairs / Regions) * region;
}

template<int Regions>
__device__ __forceinline__ int edge_bundle_first(int pair) {
    return pair > 0 && tensor_slot<Regions>(pair - 1) / 2 == tensor_slot<Regions>(pair) / 2
        ? pair - 1 : pair;
}

template<int Regions>
__device__ __forceinline__ int edge_bundle_count(int first) {
    return first + 1 < pairs && tensor_slot<Regions>(first) / 2 == tensor_slot<Regions>(first + 1) / 2
        ? 2 : 1;
}

template<int Regions>
__host__ __device__ constexpr int next_tile(int tile) {
    return (tile + 1) % (tiles / Regions) == 0 ? tile + 1 - tiles / Regions : tile + 1;
}

template<int Regions, int Rotation>
__host__ __device__ constexpr int traversal_tile(int step) {
    if constexpr (Rotation == 0) {
        return step;
    } else {
        constexpr int span = tiles / Regions;
        const int region = step / span;
        const int region_pairs = region == Regions - 1 ? pairs - (Regions - 1) * (pairs / Regions)
                                                       : pairs / Regions;
        // Option 2 begins after the last tile with an attached CUDA pair.
        const int first = Rotation == 1 ? 1 : Rotation == 2 ? (region_pairs + 1) / 2 : span - 1;
        return region * span + (step % span + first) % span;
    }
}

__device__ __forceinline__ unsigned read_packet(unsigned route, bool poll,
                                                const unsigned* local, const uint32_t* global) {
    const bool remote = (route & remote_flag) != 0;
    const unsigned slot = (route >> route_slot_shift) & route_slot_limit;
    const auto local_addr = reinterpret_cast<std::uintptr_t>(local) + sizeof(uint32_t) * slot;
    const auto global_addr = reinterpret_cast<std::uintptr_t>(global) + sizeof(uint32_t) * mailbox_word_offset<false>(slot);
    const auto addr = remote ? global_addr : local_addr;
    const int active = route != 0 && (!remote || poll);
    unsigned value = 0;
    // A generic address selects the shared or global mailbox in one instruction.
    asm volatile("{ .reg .pred p; setp.ne.u32 p,%1,0;"
                 "@p ld.relaxed.gpu.u32 %0,[%2]; }"
                 : "+r"(value) : "r"(active), "l"(addr) : "memory");
    return value;
}

__device__ __forceinline__ unsigned mirror_address(unsigned route, const unsigned* local) {
    const unsigned slot = (route >> route_slot_shift) & route_slot_limit;
    const unsigned offset = (route & remote_flag) ? max_regions_per_block : 0;
    return static_cast<unsigned>(__cvta_generic_to_shared(local + offset + slot));
}

__device__ __forceinline__ unsigned read_mirror(unsigned address) {
    unsigned value;
    asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];"
                 : "=r"(value) : "r"(address) : "memory");
    return value;
}

struct FloatDrive { float2 pair[2]; };

// Each lane owns two output columns in each of two rows. A B fragment keeps
// the source in FP16 only because every spike is exactly 0 or 1.
__device__ __noinline__ FloatDrive recurrence_float(const float* weights, const float* bias,
                                                    fast_warp::SpikeTile source, unsigned lane) {
    FloatDrive sum{{make_float2(bias[lane], bias[lane + 32]),
                    make_float2(bias[lane + 64], bias[lane + 96])}};
    const unsigned row = lane >> 2;
    const unsigned column = 2 * (lane & 3);
    #pragma unroll 1
    for (unsigned k = 0; k < 16; ++k) {
        const unsigned fragment = source.b[k >> 3];
        const unsigned source_lane = 4 * column + ((k & 7) >> 1);
        const unsigned shift = 16 * (k & 1);
        const bool spike0 = (__shfl_sync(0xffffffffu, fragment, source_lane) >> shift) & 0x3c00;
        const bool spike1 = (__shfl_sync(0xffffffffu, fragment, source_lane + 4) >> shift) & 0x3c00;
        const float a0 = weights[16 * row + k];
        const float a1 = weights[16 * (row + 8) + k];
        sum.pair[0].x += spike0 ? a0 : 0.f;
        sum.pair[0].y += spike1 ? a0 : 0.f;
        sum.pair[1].x += spike0 ? a1 : 0.f;
        sum.pair[1].y += spike1 ? a1 : 0.f;
    }
    return sum;
}

__device__ __forceinline__ float2 add_float_synapse(float2 sum, float low, float high, __half2 spike) {
    return make_float2(fmaf(low, __half2float(__low2half(spike)), sum.x),
                       fmaf(high, __half2float(__high2half(spike)), sum.y));
}

__device__ __forceinline__ __half2 integrate_float(__half2 leak, __half2 previous, float2 input) {
    return __floats2half2_rn(fmaf(__half2float(__low2half(leak)), __half2float(__low2half(previous)), input.x),
                            fmaf(__half2float(__high2half(leak)), __half2float(__high2half(previous)), input.y));
}

// Each warp is a self-contained LIF loop. Its regions share the warp's lanes,
// while each region's Tensor ring stays inside it.
template<int Regions, bool Trace, bool SecondRow, bool Relay, bool AdaptiveThreshold, bool AdaptiveLeak, bool RegionalDynamics, bool Continuous, bool Fp32Weights>
__device__ __forceinline__ void update(const float* weights, const uint32_t* plan,
                                      uint32_t* global_boxes, float* out_v, uint32_t* out_spikes,
                                      unsigned ticks, int period, uint32_t* final_current,
                                      unsigned* shared, const __half* external, __half* tape, full_shd::Thresholds thresholds, full_shd::Leaks leaks,
        full_shd::RegionDynamics dynamics, full_shd::DynamicsTape dynamics_tape, full_shd::FullTransport transport,
        full_shd::ForwardCarryState carry, unsigned physical_block) {
    using namespace fast_warp;
#if defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS && !defined(SHD_CUBE_TRAIN)
    constexpr bool cube_fast = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool cube_fast = false;
#endif
#if defined(SHD_CUBE_PACKED_CARRY) && SHD_CUBE_PACKED_CARRY && defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    constexpr bool cube_packed_carry = cube_fast;
#else
    constexpr bool cube_packed_carry = false;
#endif
    const bool keep_state = Continuous && (!cube_fast || carry.saving_path());
    constexpr int vector = Relay && !Fp32Weights ? cuda_weight_vector : 0;
    constexpr int warmed_tiles = Fp32Weights ? 0 : early_tiles;
    static_assert(!Fp32Weights || (!clique && !lattice_return_pairs && groups == 2 * pairs));
    using Drive = std::conditional_t<Fp32Weights, FloatDrive, SpikeTile>;
    constexpr int rotate = Relay ? tile_rotation : 0;
    constexpr int epilogue = Relay ? cuda_epilogue : 0;
    static_assert(vector == 0 || (inputs == 2 && shared_edges % inputs == 0));
    static_assert(vector != 2 || (fuse_cuda_pairs && shared_edges == pairs * inputs));
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = scheduler_layout ? physical_block * block_warps + (plan[3] >> 8)
        : (Relay ? physical_block * block_warps + threadIdx.x / 32 : (physical_block * blockDim.x + threadIdx.x) / 32);
    const float* slab = weights + size_t(warp) * weight_stride;
    const float* tensor_bias = slab + tiles * 256;
    const float* cuda_weights = tensor_bias + tensor_cells;
    const float* cuda_bias = cuda_weights + groups * inputs * 32;
    const float* return_weights = cuda_bias + groups * 32;
    const unsigned first_roi = plan[1];
    const unsigned first_slot = first_roi - plan[2];
    const unsigned route_a = plan[4 + lane];
    const unsigned route_b = SecondRow ? plan[36 + lane] : 0;
#if SHD_ROUTE_SCALE == 64
    constexpr bool fine_current = RegionalDynamics;
#else
    constexpr bool fine_current = false;
#endif
    constexpr bool wide_current = fine_current || (Relay && pack_current == 2 && Regions <= 2);
    constexpr unsigned current_stride = wide_current ? 16 : current_bits;
    const auto route_multiplier = [](unsigned route) {
        const unsigned weights = route & route_multiplier_mask;
        if constexpr (wide_current)
            return (weights & current_limit) |
                   ((weights << (16 - current_bits)) & (current_limit << 16));
        return weights;
    };
    const unsigned multiplier_a = route_multiplier(route_a);
    const unsigned multiplier_b = route_multiplier(route_b);
    const unsigned publish_routes = plan[0] >> 8;
    const unsigned* const inboxes = shared + shared_parameter_words;
    auto* const mailboxes = shared + shared_parameter_words;
    const unsigned mirror_a = Relay ? mirror_address(route_a, inboxes) : 0;
    const unsigned mirror_b = Relay && SecondRow ? mirror_address(route_b, inboxes) : 0;
    volatile unsigned* const cache = shared + threadIdx.x;
    auto* const edge_cache = shared + tiles * shared_tile_words * block_threads;
    // ROI count can differ between warps in the same CTA. A bundled cache
    // therefore uses a private contiguous slab for each owning warp.
    auto* const warp_edge_cache = edge_cache +
        (vector == 2 ? (threadIdx.x / 32) * 32 * pairs * inputs : 0);
    RowWeights rows[tiles];
    [[maybe_unused]] SpikeTile bias[tiles];
    SpikeTile spikes[tiles] = {};
    __half2 voltage[tiles][2] = {};
    __half2 extra_w[pairs][inputs], extra_bias[pairs], extra_return[pairs];
    __half2 extra_v[pairs] = {}, extra_spikes[pack_cuda_spikes ? 1 : pairs] = {};
    // Two 16-bit flag banks, one per half of a half2 pair. Values stay exactly
    // 0 or 1; 0x3c00 is the binary16 representation of one.
    static_assert(pairs <= 16);
    unsigned packed_extra = 0;

    if constexpr (!Fp32Weights) {
    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        rows[m] = load_rows(slab + m * 256, lane);
        if constexpr (Relay && lattice_return_pairs) {
            #pragma unroll
            for (int word = 0; word < 4; ++word)
                if (!exact_lattice_weight(rows[m].a[word], 8)) asm volatile("trap;");
        }
        if constexpr (shared_tensor_bias) {
            auto* const tile_cache = shared + (m * block_threads + threadIdx.x) * shared_tile_words;
            #pragma unroll
            for (int word = 0; word < shared_tensor; ++word)
                tile_cache[word] = rows[m].a[word];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = (4 * m + 2 * p) * 32 + lane;
                tile_cache[shared_tensor + p] = pack_half2(__floats2half2_rn(tensor_bias[i], tensor_bias[i + 32]));
            }
        } else if constexpr (Relay && ldmatrix_weights) {
            auto* const fragments = shared + 4 * (m * block_threads + (threadIdx.x & ~31u));
            #pragma unroll
            for (int word = 0; word < 4; ++word)
                fragments[32 * word + lane] = rows[m].a[word];
        } else if constexpr (Relay && shared_tensor == 4) {
            const unsigned address = static_cast<unsigned>(
                __cvta_generic_to_shared(shared + 4 * (m * block_threads + threadIdx.x)));
            asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};" :: "r"(address),
                         "r"(rows[m].a[0]), "r"(rows[m].a[1]), "r"(rows[m].a[2]), "r"(rows[m].a[3]) : "memory");
        } else {
            #pragma unroll
            for (int word = 0; word < shared_tensor; ++word)
                cache[(m * shared_tensor + word) * block_threads] = rows[m].a[word];
        }
        if constexpr (!shared_tensor_bias) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = (4 * m + 2 * p) * 32 + lane;
                bias[m].b[p] = pack_half2(__floats2half2_rn(tensor_bias[i], tensor_bias[i + 32]));
                if constexpr (Relay && lattice_return_pairs)
                    if (!exact_lattice_weight(bias[m].b[p], 72)) asm volatile("trap;");
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < pairs; ++g) {
        #pragma unroll
        for (int e = 0; e < inputs; ++e) {
            const __half2 weight = extra_weights<groups>(
                cuda_weights + (2 * g * inputs + e) * 32 + lane, 2 * g, inputs * 32);
            if (g * inputs + e < shared_edges) {
                if constexpr (vector == 2) {
                    const int start = edge_bundle_first<Regions>(g);
                    const int count = edge_bundle_count<Regions>(start);
                    warp_edge_cache[(start * 32 + count * lane + g - start) * inputs + e]
                        = pack_half2(weight);
                } else if constexpr (vector == 1) {
                    edge_cache[(g * block_threads + threadIdx.x) * inputs + e]
                        = pack_half2(weight);
                } else {
                    cache[(tiles * shared_tile_words + g * inputs + e) * block_threads] = pack_half2(weight);
                }
            } else {
                extra_w[g][e] = weight;
            }
        }
        extra_bias[g] = extra_weights<groups>(cuda_bias + 64 * g + lane, 2 * g, 32);
        extra_return[g] = extra_weights<groups>(return_weights + 64 * g + lane, 2 * g, 32);
        if (Relay && g < lattice_return_pairs) {
            if (!exact_lattice_weight(pack_half2(extra_return[g]), 8)) asm volatile("trap;");
            const int slot = tensor_slot<Regions>(g);
            // The bounded 1/64 lattice makes this addition, and all subsequent
            // MMA partials, exact. Keep the spiked bias in the return register.
            extra_return[g] = __hadd2(extra_return[g], unpack_half2(bias[slot / 2].b[slot % 2]));
        }
    }

    }

    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);
    const __half2 one = __float2half2_rn(1.f);
    constexpr unsigned consumer_words = Relay ? relay_mailbox_words : max_regions_per_block;
    __half* const parameter_bank = reinterpret_cast<__half*>(shared + shared_parameter_words + consumer_words);
    __half* const firing_cutoff = parameter_bank
        + (threadIdx.x / 32) * full_shd::thresholds_per_warp;
    __half* const local_leak = firing_cutoff
        + (AdaptiveThreshold ? block_warps * full_shd::thresholds_per_warp : 0);
    if constexpr (AdaptiveThreshold || AdaptiveLeak) {
        if (lane < full_shd::thresholds_per_warp) {
            const int module = int(warp) * full_shd::thresholds_per_warp + int(lane);
            if constexpr (AdaptiveThreshold) firing_cutoff[lane] = full_shd::threshold_half(thresholds, module);
            if constexpr (AdaptiveLeak) local_leak[lane] = full_shd::leak_half(leaks, module);
        }
        __syncwarp();
    }
    const bool send_global = Relay || period > 0 || period == publish_only;
    const bool read_global = period > 0;
    full_shd::PackedRegionDynamics region_parameters[Regions];
    half activity[Regions] = {};
    half cube_pulse[Regions] = {};
#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT
    __half2 cube_later[Regions] = {};
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    half cube_later[Regions] = {};
#endif
    if constexpr (cube_fast) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            cube_pulse[region] = external ? external[first_roi + region] : __float2half_rn(0.f);
#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT
            if (external) {
                const int r = first_roi + region;
                cube_later[region] = __halves2half2(
                    external[10 * region_graph::roi_count + r],
                    external[20 * region_graph::roi_count + r]);
            }
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
            if (external) cube_later[region] = external[10 * region_graph::roi_count + first_roi + region];
#endif
        }
    }
    const bool trace_transport = !cube_fast && RegionalDynamics && full_shd::transport_tracing(transport);
#if defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS
    constexpr bool cube_counts = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool cube_counts = false;
#endif
    // Inference-only ABI: tape contains two arrays of ROI counts, no trajectory.
    unsigned cube_pairs[Regions] = {};
#ifdef SHD_CUBE_TRAIN
    constexpr bool track_counts = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool track_counts = cube_counts;
#endif
    if constexpr (cube_counts) {
        static_assert(15 * cells < 65536 && region_graph::roi_count == 998);
        if (ticks != 25 || (carry.resuming() && !carry.saving_path()) || dynamics_tape.enabled() || full_shd::transport_tracing(transport))
            asm volatile("trap;");
    }
    if constexpr (RegionalDynamics) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region)
            region_parameters[region] = full_shd::pack_region_dynamics(dynamics, first_roi + region);
    }
    if constexpr (Continuous) {
        static_assert(Relay && RegionalDynamics);
        if (keep_state && carry.resuming()) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region)
                activity[region] = carry.activity[first_roi + region];
            if constexpr (cube_packed_carry) {
                const auto load_pair = [&](unsigned pair, __half2& v) {
                    const size_t slot = size_t(warp) * (cells / 64) + pair;
                    v = unpack_half2(reinterpret_cast<const uint32_t*>(carry.previous_voltage)[32 * slot + lane]);
                    const uint32_t lo = carry.previous_spikes[2 * slot];
                    const uint32_t hi = carry.previous_spikes[2 * slot + 1];
                    return ((lo >> lane) & 1u) | (((hi >> lane) & 1u) << 16);
                };
                #pragma unroll
                for (int m = 0; m < tiles; ++m) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p)
                        spikes[m].b[p] = load_pair(2 * m + p, voltage[m][p]) * 0x3c00u;
                }
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const unsigned fired = load_pair(2 * tiles + g, extra_v[g]);
                    if constexpr (pack_cuda_spikes)
                        packed_extra |= fired << g;
                    else
                        extra_spikes[g] = unpack_half2(fired * (g < lattice_return_pairs ? 0xffffu : 0x3c00u));
                }
            } else {
            #pragma unroll
            for (int m = 0; m < tiles; ++m) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const size_t index = size_t(warp) * cells + 128 * m + 64 * p + lane;
                    voltage[m][p] = __floats2half2_rn(carry.previous_voltage[index], carry.previous_voltage[index + 32]);
                    spikes[m].b[p] = (carry.previous_spikes[index]
                        | (carry.previous_spikes[index + 32] << 16)) * 0x3c00u;
                }
            }
            #pragma unroll
            for (int g = 0; g < pairs; ++g) {
                const size_t index = size_t(warp) * cells + tensor_cells + 64 * g + lane;
                extra_v[g] = __floats2half2_rn(carry.previous_voltage[index], carry.previous_voltage[index + 32]);
                const unsigned fired = carry.previous_spikes[index] | (carry.previous_spikes[index + 32] << 16);
                if constexpr (pack_cuda_spikes)
                    packed_extra |= fired << g;
                else
                    extra_spikes[g] = unpack_half2(fired * (g < lattice_return_pairs ? 0xffffu : 0x3c00u));
            }
            }
        }
    }
    if constexpr (cube_fast) {
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS
        ticks = carry.event_ticks;
#else
        ticks = full_shd::cube_prefix;
#endif
    }
    // Keep one mailbox sample and one spike update per logical tick.
    constexpr int loop_unroll = Fp32Weights ? 1 : HYBRID_REGION_TICK_UNROLL;
    #pragma unroll loop_unroll
    for (unsigned tick = 0; tick < ticks; ++tick) {
        unsigned my_mask[Regions] = {};
        if (Relay || period != 0 || clique) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const int pair = (pairs / Regions) * region;
                const bool fired = lane < portal_lanes &&
                    (pack_cuda_spikes ? ((packed_extra >> pair) & 1u) != 0 : (pack_half2(extra_spikes[pair]) & 0xffffu) != 0);
                if constexpr (Relay && count_mailboxes) {
                    if (trace_transport) my_mask[region] = __ballot_sync(0xffffffffu, fired);
                    else my_mask[region] = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(fired));
                } else my_mask[region] = __ballot_sync(0xffffffffu, fired);
                if ((Relay || period != 0) && lane == 0) {
                    const unsigned addr = static_cast<unsigned>(
                        __cvta_generic_to_shared(mailboxes + first_slot + region));
                    const unsigned publication = trace_transport
                        ? full_shd::transport_publish(transport, tick, first_roi + region, my_mask[region])
                        : my_mask[region];
                    ring_store(addr, publication);
                    if ((!Relay || !relay_detail::forward_output) && send_global && ((publish_routes >> region) & 1u))
                        publish_global<Relay>(global_boxes, first_roi + region, publication);
                }
            }
        }
        unsigned raw_a = 0, raw_b = 0;
        if constexpr (Relay) {
            raw_a = read_mirror(mirror_a);
            if constexpr (SecondRow) raw_b = read_mirror(mirror_b);
        } else if (period != 0) {
            const bool poll = read_global && (tick & (period - 1u)) == 0;
            raw_a = read_packet(route_a, poll, inboxes, global_boxes);
            if constexpr (SecondRow) raw_b = read_packet(route_b, poll, inboxes, global_boxes);
        }
        const auto recurrence = [&](int tile, SpikeTile source) -> Drive {
            if constexpr (Fp32Weights) {
                return recurrence_float(slab + tile * 256, tensor_bias + tile * 128, source, lane);
            } else {
            RowWeights w;
            SpikeTile drive;
            if constexpr (shared_tensor_bias) {
                w = rows[tile];
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                    shared + (tile * block_threads + threadIdx.x) * shared_tile_words));
                if constexpr (shared_tensor == 0) {
                    asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                 : "=r"(drive.b[0]), "=r"(drive.b[1]) : "r"(address) : "memory");
                } else {
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                                 : "=r"(w.a[0]), "=r"(w.a[1]), "=r"(drive.b[0]), "=r"(drive.b[1])
                                 : "r"(address) : "memory");
                }
            } else if constexpr (Relay && ldmatrix_weights) {
                // Each group of eight lanes supplies the eight row addresses of one 8x8 fragment.
                const unsigned index = 4 * (tile * block_threads + (threadIdx.x & ~31u)) +
                                       (lane >> 3) * 32 + (lane & 7u) * 4;
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared + index));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(w.a[0]), "=r"(w.a[1]), "=r"(w.a[2]), "=r"(w.a[3])
                             : "r"(address) : "memory");
            } else if constexpr (Relay && shared_tensor == 4) {
                const unsigned address = static_cast<unsigned>(
                    __cvta_generic_to_shared(shared + 4 * (tile * block_threads + threadIdx.x)));
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                             : "=r"(w.a[0]), "=r"(w.a[1]), "=r"(w.a[2]), "=r"(w.a[3])
                             : "r"(address) : "memory");
            } else {
                w = rows[tile];
                #pragma unroll
                for (int word = 0; word < shared_tensor; ++word)
                    w.a[word] = cache[(tile * shared_tensor + word) * block_threads];
            }
            if constexpr (!shared_tensor_bias) drive = bias[tile];
            if constexpr (Relay && lattice_return_pairs) {
                #pragma unroll
                for (int g = 0; g < lattice_return_pairs; ++g) {
                    const int slot = tensor_slot<Regions>(g);
                    if (slot / 2 == tile)
                        drive.b[slot % 2] = select_bias(pack_half2(extra_spikes[g]),
                                                       pack_half2(extra_return[g]), drive.b[slot % 2]);
                }
            }
            add_half_synapses(drive, w, source);
            return drive;
            }
        };
        // Execute independent MMA before consuming the mailbox loads.
        Drive warmed[warmed_tiles ? warmed_tiles : 1];
        #pragma unroll
        for (int m = 0; m < warmed_tiles; ++m) {
            const int tile = traversal_tile<Regions, rotate>(m);
            warmed[m] = recurrence(tile, spikes[next_tile<Regions>(tile)]);
        }
        // Each target fits in 10 bits even if all neighboring portals fire.
        const unsigned spikes_a = trace_transport
            ? full_shd::transport_observe(transport, tick, warp, lane, raw_a)
            : (Relay && count_mailboxes ? raw_a : __popc(raw_a));
        const unsigned spikes_b = SecondRow && trace_transport
            ? full_shd::transport_observe(transport, tick, warp, lane + 32, raw_b)
            : (Relay && count_mailboxes ? raw_b : __popc(raw_b));
        const unsigned packed_current = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,
            multiplier_a * spikes_a + multiplier_b * spikes_b);
        __half2 current[Regions];
        if constexpr (fine_current) {
            // 34 * 64 * 30 = 65280. No carry into the neighboring half.
            static_assert(Regions <= 3 && portal_lanes <= 30);
            #pragma unroll
            for (int region = 0; region < (Regions < 2 ? 1 : 2); ++region) {
                const unsigned count = (packed_current >> (16 * region)) & 65535u;
                current[region] = __float2half2_rn(float(count) * (scale / 64.f));
                if constexpr (Trace)
                    if (lane == 0 && tick + 1 == ticks) final_current[first_roi + region] = count;
            }
            if constexpr (Regions == 3) {
                // A third target has a one-bit weight and retains its unit gain.
                const unsigned count = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,
                    ((route_a >> 20) & 1u) * spikes_a + ((route_b >> 20) & 1u) * spikes_b);
                current[2] = __float2half2_rn(float(count) * scale);
                if constexpr (Trace)
                    if (lane == 0 && tick + 1 == ticks) final_current[first_roi + 2] = count;
            }
        } else {
        if constexpr (Relay && pack_current) {
            #pragma unroll
            for (int region = 0; region < Regions; region += 2) {
                constexpr unsigned anchor = (25u - gain_log2) << 10;
                unsigned counts = packed_current >> (region * current_stride);
                if constexpr (!wide_current) {
                    const unsigned lower = counts & current_limit;
                    const unsigned upper = region + 1 < Regions
                        ? (counts << (16 - current_bits)) & (current_limit << 16) : 0;
                    counts = lower | upper;
                }
                const __half2 pair = __hsub2(unpack_half2(counts | (anchor * 0x00010001u)),
                                            unpack_half2(anchor * 0x00010001u));
                current[region] = __low2half2(pair);
                if (region + 1 < Regions) current[region + 1] = __high2half2(pair);
            }
        }
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            const unsigned count = (packed_current >> (region * current_stride)) & current_limit;
            if constexpr (!Relay || !pack_current) current[region] = __float2half2_rn(float(count) * scale);
            if constexpr (Trace)
                if (lane == 0 && tick + 1 == ticks) final_current[first_roi + region] = count;
        }
        }
        if constexpr (RegionalDynamics) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const size_t offset = size_t(tick) * region_graph::roi_count + first_roi + region;
                const unsigned count = Relay && count_mailboxes && !trace_transport
                    ? my_mask[region] : __popc(my_mask[region]);
                const auto params = region_parameters[region];
                activity[region] = full_shd::update_adaptation(activity[region], params.adapt_decay, count);
                const half incoming = __low2half(current[region]);
                const half drive = cube_fast
#if defined(SHD_CUBE_SHIFT) && SHD_CUBE_SHIFT
                    ? (tick == 0 ? cube_pulse[region]
                        : tick == 10 ? __low2half(cube_later[region])
                        : tick == 20 ? __high2half(cube_later[region]) : __float2half_rn(0.f))
#elif defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
                    ? (tick == 0 ? cube_pulse[region]
                        : (tick == 10 || tick == 20) ? cube_later[region] : __float2half_rn(0.f))
#else
                    ? ((tick == 0 || tick == 10 || tick == 20) ? cube_pulse[region] : __float2half_rn(0.f))
#endif
                    : (external ? external[offset] : __float2half_rn(0.f));
                current[region] = __half2half2(full_shd::apply_regional_drive(params, incoming, drive, activity[region]));
                if (!cube_fast && lane == 0 && dynamics_tape.enabled()) {
                    dynamics_tape.adaptation[offset] = activity[region];
                    dynamics_tape.incoming[offset] = incoming;
                    dynamics_tape.portal_count[offset] = static_cast<std::uint8_t>(count);
                }
            }
        } else if (external != nullptr) {
#pragma unroll
for (int region = 0; region < Regions; ++region) {
const __half drive = external[size_t(tick) * region_graph::roi_count + first_roi + region];
current[region] = __hadd2(current[region], __halves2half2(drive, drive));
}
}
__half* frame = cube_counts ? nullptr : tape + (size_t(tick) * warps + warp) * cells;
__half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];
        const unsigned previous_extra = packed_extra;
        if constexpr (pack_cuda_spikes) packed_extra = 0;
        const auto update_cuda_pair = [&](int g, SpikeTile source0, SpikeTile source1,
                                          unsigned loaded0 = 0, unsigned loaded1 = 0) {
            const int region = pair_region<Regions>(g);
            const int slot = tensor_slot<Regions>(g);
            const __half2 a = AdaptiveLeak ? reinterpret_cast<const __half2*>(local_leak + tiles)[g] : leak;
            const __half2 v = [&] {
                if constexpr (Fp32Weights) {
                    const int index = 64 * g + lane;
                    const float regional_input = __half2float(__low2half(current[region]));
                    float2 sum = make_float2(cuda_bias[index] + regional_input, cuda_bias[index + 32] + regional_input);
                    #pragma unroll
                    for (int e = 0; e < inputs; ++e) {
                        const SpikeTile source = e == 0 ? source0 : source1;
                        const float* w = cuda_weights + (2 * g * inputs + e) * 32 + lane;
                        sum = add_float_synapse(sum, w[0], w[inputs * 32], unpack_half2(source.b[slot % 2]));
                    }
                    return integrate_float(a, extra_v[g], sum);
                } else {
            __half2 sum = __hadd2(extra_bias[g], current[region]);
            if constexpr (clique) {
                if (g == (pairs / Regions) * region && lane < portal_lanes) {
                    const unsigned count = __popc(my_mask[region]) - ((my_mask[region] >> lane) & 1u);
                    sum = __halves2half2(__hadd(__low2half(sum), __float2half_rn(float(count) * scale)),
                                        __high2half(sum));
                }
            }
            if constexpr (vector == 1) {
                if (g * inputs < shared_edges) {
                    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                        edge_cache + (g * block_threads + threadIdx.x) * inputs));
                    asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                 : "=r"(loaded0), "=r"(loaded1) : "r"(address) : "memory");
                }
            }
            #pragma unroll
            for (int e = 0; e < inputs; ++e) {
                const SpikeTile source = e == 0 ? source0 : source1;
                __half2 weight;
                if (g * inputs + e < shared_edges) {
                    if constexpr (vector != 0)
                        weight = unpack_half2(e == 0 ? loaded0 : loaded1);
                    else
                        weight = unpack_half2(cache[(tiles * shared_tile_words + g * inputs + e) * block_threads]);
                } else {
                    weight = extra_w[g][e];
                }
                sum = __hfma2(weight, unpack_half2(source.b[slot % 2]), sum);
            }

                    return __hfma2(a, extra_v[g], sum);
                }
            }();
            const __half2 theta = AdaptiveThreshold
                ? reinterpret_cast<const __half2*>(firing_cutoff + tiles)[g] : one;
            const unsigned fired = __hge2_mask(v, theta);
            if constexpr (track_counts) {
                cube_pairs[region] += fired & 0x00010001u;
            }
            if constexpr (!cube_counts) {
                frame[tensor_cells + 64 * g + lane] = __low2half(v);
                frame[tensor_cells + 64 * g + lane + 32] = __high2half(v);
            }
            if constexpr (RegionalDynamics)
                extra_v[g] = full_shd::reset_voltage(v, theta, region_parameters[region].reset_mix, fired);
            else extra_v[g] = unpack_half2(pack_half2(v) & ~fired);
            if constexpr (pack_cuda_spikes) packed_extra |= (fired & 0x00010001u) << g;
            else extra_spikes[g] = unpack_half2(Relay && g < lattice_return_pairs
                                               ? fired : (pack_half2(one) & fired));
        };
        if constexpr (!fuse_cuda_pairs) {
            #pragma unroll
            for (int g = 0; g < pairs; ++g) {
                const int tile = tensor_slot<Regions>(g) / 2;
                if constexpr (!pack_cuda_spikes) old_extra[g] = extra_spikes[g];
                update_cuda_pair(g, spikes[tile], spikes[next_tile<Regions>(tile)]);
            }
        }
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            constexpr int span = tiles / Regions;
            // Only the last tile needs a copy of its source from before this tick.
            const SpikeTile first = spikes[traversal_tile<Regions, rotate>(region * span)];
            #pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const int step = region * span + offset;
                const int tile = traversal_tile<Regions, rotate>(step);
                const SpikeTile next = offset + 1 == span ? first : spikes[next_tile<Regions>(tile)];
                const SpikeTile old = spikes[tile];
                Drive drive = step < warmed_tiles ? warmed[step] : recurrence(tile, next);
                [[maybe_unused]] unsigned bundle[4];
                const auto advance_cuda_pair = [&](int g) {
                    if constexpr (vector == 2) {
                        const int start = edge_bundle_first<Regions>(g);
                        const int count = edge_bundle_count<Regions>(start);
                        if (g == start) {
                            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                                warp_edge_cache + (start * 32 + count * lane) * inputs));
                            if (count == 2) {
                                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                                             : "=r"(bundle[0]), "=r"(bundle[1]), "=r"(bundle[2]), "=r"(bundle[3])
                                             : "r"(address) : "memory");
                            } else {
                                asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                             : "=r"(bundle[0]), "=r"(bundle[1]) : "r"(address) : "memory");
                            }
                        }
                        const int word = (g - start) * inputs;
                        update_cuda_pair(g, old, next, bundle[word], bundle[word + 1]);
                    } else {
                        update_cuda_pair(g, old, next);
                    }
                };
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const int slot = tensor_slot<Regions>(g);
                    if (slot / 2 == tile) {
                        const __half2 previous = pack_cuda_spikes ?
                            unpack_half2(((previous_extra >> g) & 0x00010001u) * 0x3c00u) :
                            (fuse_cuda_pairs ? extra_spikes[g] : old_extra[g]);
                        if constexpr (fuse_cuda_pairs && epilogue == 0) advance_cuda_pair(g);
                        if constexpr (Fp32Weights) {
                            const int index = 64 * g + lane;
                            auto& sum = drive.pair[slot % 2];
                            sum = add_float_synapse(sum, return_weights[index], return_weights[index + 32], previous);
                        } else if (!Relay || g >= lattice_return_pairs) {
                            const __half2 dst = unpack_half2(drive.b[slot % 2]);
                            drive.b[slot % 2] = pack_half2(__hfma2(extra_return[g], previous, dst));
                        }
                        if constexpr (fuse_cuda_pairs && epilogue == 1) advance_cuda_pair(g);
                    }
                }
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const __half2 a = AdaptiveLeak ? __half2half2(local_leak[tile]) : leak;
                    const __half2 v = [&] {
                        if constexpr (Fp32Weights) {
                            const float incoming = __half2float(__low2half(current[region]));
                            const float2 sum = drive.pair[p];
                            return integrate_float(a, voltage[tile][p], make_float2(sum.x + incoming, sum.y + incoming));
                        } else {
                            const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);
                            return __hfma2(a, voltage[tile][p], input);
                        }
                    }();
                    const __half theta = AdaptiveThreshold ? firing_cutoff[tile] : __low2half(one);
                    const __half2 cutoff = __half2half2(theta);
                    const unsigned mask = RegionalDynamics ? __hge2_mask(v, cutoff) : 0;
                    const __half2 fired = RegionalDynamics ? unpack_half2(mask & pack_half2(one)) : __hge2(v, cutoff);
                    if constexpr (track_counts) {
                        cube_pairs[region] += mask & 0x00010001u;
                    }
                    if constexpr (!cube_counts) {
                        frame[128 * tile + 64 * p + lane] = __low2half(v);
                        frame[128 * tile + 64 * p + lane + 32] = __high2half(v);
                    }
                    if constexpr (RegionalDynamics)
                        voltage[tile][p] = full_shd::reset_voltage(v, cutoff, region_parameters[region].reset_mix, mask);
                    else voltage[tile][p] = __hfma2(__hneg2(v), fired, v);
                    spikes[tile].b[p] = pack_half2(fired);
                }
                if constexpr (fuse_cuda_pairs && epilogue == 2) {
                    #pragma unroll
                    for (int g = 0; g < pairs; ++g)
                        if (tensor_slot<Regions>(g) / 2 == tile) advance_cuda_pair(g);
                }
            }
        }
        if constexpr (track_counts) {
            if constexpr (!cube_counts) {
                // The running counters reset only at the original boundaries.
                // Extra copies are prefixes of one of the two trained windows.
                if (carry.cube_partial && carry.cube_totals && (tick == 4 || tick == 14 || tick == 19)) {
                    const unsigned slot = tick == 4 ? 2u : tick == 14 ? 3u : 4u;
                    const unsigned base = slot * region_graph::roi_count + first_roi;
                    #pragma unroll
                    for (int region = 0; region < Regions; ++region) {
                        const unsigned both = __reduce_add_sync(0xffffffffu, cube_pairs[region]);
                        if (lane == 0) carry.cube_totals[base + region] = (both & 0xffffu) + (both >> 16);
                    }
                }
            }
            if ((cube_counts || carry.cube_totals) && (tick == 9 || tick + 1 == (cube_fast ? ticks : 25u))) {
                // One warp owns each ROI. Even a fully firing warp cannot carry
                // between the low and high half2 counters during either window.
                const unsigned base = (tick < 10 ? 0u : region_graph::roi_count) + first_roi;
                #pragma unroll
                for (int region = 0; region < Regions; ++region) {
                    const unsigned both = __reduce_add_sync(0xffffffffu, cube_pairs[region]);
                    auto* result = cube_counts ? reinterpret_cast<unsigned*>(tape) : carry.cube_totals;
                    if (lane == 0) result[base + region] = (both & 0xffffu) + (both >> 16);
                    cube_pairs[region] = 0;
                }
            }
        }
    }
    // Return to the caller so it still publishes the relay completion flag.
    if constexpr (cube_counts) if (!carry.saving_path()) return;
    if constexpr (track_counts) if (carry.cube_totals) return;
    if constexpr (Continuous) {
        if (lane == 0) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region)
                carry.activity[first_roi + region] = activity[region];
        }
    }
    if constexpr (cube_packed_carry) {
        static_assert(cells % 64 == 0 && 2 * tiles + pairs == cells / 64);
        const auto store_pair = [&](unsigned pair, __half2 v, unsigned bits) {
            const size_t slot = size_t(warp) * (cells / 64) + pair;
            reinterpret_cast<uint32_t*>(out_v)[32 * slot + lane] = pack_half2(v);
            const uint32_t lo = __ballot_sync(0xffffffffu, bits & 0xffffu);
            const uint32_t hi = __ballot_sync(0xffffffffu, bits >> 16);
            if (lane < 2) out_spikes[2 * slot + lane] = lane ? hi : lo;
        };
        #pragma unroll
        for (int m = 0; m < tiles; ++m) {
            #pragma unroll
            for (int p = 0; p < 2; ++p)
                store_pair(2 * m + p, voltage[m][p], spikes[m].b[p]);
        }
        #pragma unroll
        for (int g = 0; g < pairs; ++g) {
            const unsigned bits = pack_cuda_spikes ? (packed_extra >> g) & 0x00010001u
                                                    : pack_half2(extra_spikes[g]);
            store_pair(2 * tiles + g, extra_v[g], bits);
        }
        return; // The calling kernel still signals completion and drains the relay.
    }
    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const size_t index = size_t(warp) * cells + 128 * m + 64 * p + lane;
            const __half2 spike = unpack_half2(spikes[m].b[p]);
            out_v[index] = __half2float(__low2half(voltage[m][p]));
            out_v[index + 32] = __half2float(__high2half(voltage[m][p]));
            out_spikes[index] = __half2float(__low2half(spike)) != 0;
            out_spikes[index + 32] = __half2float(__high2half(spike)) != 0;
        }
    }
    #pragma unroll
    for (int g = 0; g < pairs; ++g) {
        const size_t index = size_t(warp) * cells + tensor_cells + 64 * g + lane;
        out_v[index] = __half2float(__low2half(extra_v[g]));
        out_v[index + 32] = __half2float(__high2half(extra_v[g]));
        if constexpr (pack_cuda_spikes) {
            out_spikes[index] = (packed_extra >> g) & 1u;
            out_spikes[index + 32] = (packed_extra >> (16 + g)) & 1u;
        } else {
            if (Relay && g < lattice_return_pairs) {
                const unsigned mask = pack_half2(extra_spikes[g]);
                out_spikes[index] = (mask & 0xffffu) != 0;
                out_spikes[index + 32] = (mask >> 16) != 0;
            } else {
                out_spikes[index] = __half2float(__low2half(extra_spikes[g])) != 0;
                out_spikes[index + 32] = __half2float(__high2half(extra_spikes[g])) != 0;
            }
        }
    }
}

template<bool Trace, bool Relay = false, bool AdaptiveThreshold = false, bool AdaptiveLeak = false, bool RegionalDynamics = false, bool Continuous = false, bool Fp32Weights = false>
__global__ void kernel(const float* weights, const uint32_t* plans, uint32_t* boxes,
                       float* voltage, uint32_t* spikes, unsigned ticks, int poll,
                       uint32_t* counts, uint32_t* sweeps, const __half* external, __half* tape, full_shd::Thresholds thresholds, full_shd::Leaks leaks,
        full_shd::RegionDynamics dynamics, full_shd::DynamicsTape dynamics_tape, full_shd::FullTransport transport,
#if SHD_CUBE_INDEXED_CARRY
        const __grid_constant__ full_shd::ForwardCarry slots) {
    const unsigned physical_block = slots.indexed ? slots.block_map[blockIdx.y][blockIdx.x] : blockIdx.x;
    if (physical_block >= blocks) return;
    full_shd::ForwardCarryState carry = slots;
#else
        full_shd::ForwardCarry carry) {
    const unsigned physical_block = blockIdx.x;
#endif
    extern __shared__ __align__(16) unsigned region_shared[];
#if defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER && defined(SHD_CUBE_COUNTS) && SHD_CUBE_COUNTS && !defined(SHD_CUBE_TRAIN)
    constexpr bool cube_fast = RegionalDynamics && Continuous && !Fp32Weights;
#else
    constexpr bool cube_fast = false;
#endif
#if defined(SHD_CUBE_PACKED_CARRY) && SHD_CUBE_PACKED_CARRY && defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    constexpr bool cube_packed_carry = cube_fast;
#else
    constexpr bool cube_packed_carry = false;
#endif
    const bool keep_state = Continuous && (!cube_fast || carry.saving_path());
    const unsigned warp = Relay ? physical_block * block_warps + threadIdx.x / 32
                                : (physical_block * blockDim.x + threadIdx.x) / 32;
    const uint32_t* plan = plans + size_t(warp) * plan_stride;
    auto* const mailboxes = region_shared + shared_parameter_words;
    auto* const mirrors = mailboxes + max_regions_per_block;
    auto* const done = mirrors + region_graph::roi_count;
    // Grid y selects the parent. Only parameters and the immutable routing plan are shared.
#if defined(SHD_CUBE_TRAIN) || defined(SHD_CUBE_COUNTS)
    if constexpr (RegionalDynamics && Continuous && !Fp32Weights) {
        const unsigned i = blockIdx.y;
        const size_t offset = size_t(i) * region_graph::roi_count * 25;
        boxes += i * mailbox_word_offset<true>(region_graph::roi_count);
        external += offset;
        if (keep_state) carry.relay += size_t(i) * blocks * relay_carry_words;
#ifdef SHD_CUBE_COUNTS
        tape += i * 4 * region_graph::roi_count;
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && SHD_CUBE_COUNTS
        if (carry.saving_path()) {
            constexpr size_t stride = size_t(warps) * cells;
            constexpr size_t v_words = cube_packed_carry ? stride / 2 : stride;
            constexpr size_t s_words = cube_packed_carry ? stride / 32 : stride;
            size_t dst = i;
#if SHD_CUBE_INDEXED_CARRY
            if (slots.indexed) dst = slots.dst_slot[i][physical_block];
#endif
            voltage += dst * v_words;
            spikes += dst * s_words;
            carry.activity += size_t(i) * region_graph::roi_count;
            if (carry.resuming()) {
#if SHD_CUBE_INDEXED_CARRY
                const size_t src = slots.indexed ? slots.src_slot[i][physical_block] : slots.parents[i];
#else
                const size_t src = carry.parents[i];
#endif
                carry.previous_voltage += src * v_words;
                carry.previous_spikes += src * s_words;
            }
        }
#endif
#else
        if (carry.cube_totals) {
            carry.cube_totals += i * (carry.cube_partial ? 5 : 2) * region_graph::roi_count;
            tape += size_t(i) * 25 * warps * cells;
            dynamics_tape.adaptation += offset;
            dynamics_tape.incoming += offset;
            dynamics_tape.portal_count += offset;
            transport.published_masks += offset;
            transport.observed += size_t(i) * 25 * warps * full_shd::transport_slots;
        }
#endif
    }
#endif
    uint32_t* saved_relay = nullptr;
    if (keep_state) saved_relay = carry.relay + size_t(physical_block) * relay_carry_words;
    if constexpr (Relay) {
        for (unsigned slot = threadIdx.x; slot < relay_mailbox_words; slot += blockDim.x)
            mailboxes[slot] = keep_state && carry.resuming() && slot < relay_carry_words
                ? saved_relay[slot] : 0;
    } else if (threadIdx.x < max_regions_per_block) {
        mailboxes[threadIdx.x] = 0;
    }
    __syncthreads();
    const unsigned local_warp = threadIdx.x / 32;
    if constexpr (Relay) {
        if (local_warp == block_warps) {
            auto* const block_sweeps = sweeps ? sweeps + physical_block : nullptr;
            if (poll == 1) {
                const uint32_t* sources = plans + compute_plan_words + size_t(physical_block) * relay_plan_stride;
                unsigned first = 0, count = 0;
                if constexpr (relay_detail::forward_output) {
                    first = plans[physical_block * block_warps * plan_stride + 2];
                    const unsigned end = physical_block + 1 == blocks ? region_graph::roi_count
                        : plans[(physical_block + 1) * block_warps * plan_stride + 2];
                    count = end - first;
                }
                relay(sources + 1, sources[0], boxes, mirrors, done, block_sweeps, mailboxes, first, count);
            } else if (block_sweeps && (threadIdx.x & 31u) == 0) {
                *block_sweeps = 0;
            }
            if (!keep_state) return;
        }
    }
    if (!Continuous || local_warp < block_warps) {
    // A warp chooses its route count once, before entering the local tick loop.
    const bool second_row = (plan[3] & 0xffu) == 2;
    const unsigned regions = plan[0] & 0xffu;
    if (region_graph::desktop_layout && regions == 1) {
        update<1,Trace,false,Relay,AdaptiveThreshold,AdaptiveLeak,RegionalDynamics,Continuous,Fp32Weights>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,external,tape,thresholds,leaks,dynamics,dynamics_tape,transport,carry,physical_block);
    } else if (regions == 3) {
        if (second_row)
            update<3,Trace,true,Relay,AdaptiveThreshold,AdaptiveLeak,RegionalDynamics,Continuous,Fp32Weights>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,external,tape,thresholds,leaks,dynamics,dynamics_tape,transport,carry,physical_block);
        else
            update<3,Trace,false,Relay,AdaptiveThreshold,AdaptiveLeak,RegionalDynamics,Continuous,Fp32Weights>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,external,tape,thresholds,leaks,dynamics,dynamics_tape,transport,carry,physical_block);
    } else if (second_row) {
        update<2,Trace,true,Relay,AdaptiveThreshold,AdaptiveLeak,RegionalDynamics,Continuous,Fp32Weights>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,external,tape,thresholds,leaks,dynamics,dynamics_tape,transport,carry,physical_block);
    } else {
        update<2,Trace,false,Relay,AdaptiveThreshold,AdaptiveLeak,RegionalDynamics,Continuous,Fp32Weights>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,external,tape,thresholds,leaks,dynamics,dynamics_tape,transport,carry,physical_block);
    }
    if constexpr (Relay) {
        if ((threadIdx.x & 31u) == 0) {
            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(done + local_warp));
            fast_warp::ring_store(address, 1);
        }
    }
    }
    if (keep_state) {
        // A chunk ends after all compute and relay writers finish. Preserve
        // their exact last values, even if a mirror lags its global slot.
        __syncthreads();
        for (unsigned slot = threadIdx.x; slot < relay_carry_words; slot += blockDim.x)
            saved_relay[slot] = mailboxes[slot];
    }
}
} // namespace region_snn_training


