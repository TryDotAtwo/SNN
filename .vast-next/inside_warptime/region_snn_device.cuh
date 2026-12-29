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
#ifndef HYBRID_REGION_TENSOR_REGISTER_TILES
#define HYBRID_REGION_TENSOR_REGISTER_TILES 0
#endif
#ifndef HYBRID_REGION_CUDA_COEFF_SHARED_PAIRS
#define HYBRID_REGION_CUDA_COEFF_SHARED_PAIRS 0
#endif
#ifndef HYBRID_REGION_CUDA_COEFF_FIRST_PAIR
#define HYBRID_REGION_CUDA_COEFF_FIRST_PAIR 0
#endif
#define HYBRID_REGION_PRAGMA_IMPL(args) _Pragma(#args)
#define HYBRID_REGION_PRAGMA(args) HYBRID_REGION_PRAGMA_IMPL(args)

namespace region_snn {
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
constexpr int inputs = region_graph::matched_cuda_inputs;
constexpr int warps = region_graph::compute_warp_count;
constexpr int blocks = region_graph::compute_block_count;
constexpr int block_warps = region_graph::compute_warps_per_block;
constexpr int scheduler_layout = HYBRID_REGION_SCHEDULER_LAYOUT;
constexpr bool count_mailboxes = HYBRID_REGION_COUNT_MAILBOXES != 0;
constexpr bool ldmatrix_weights = HYBRID_REGION_LDMATRIX_WEIGHTS != 0;
constexpr int pack_current = HYBRID_REGION_PACK_CURRENT;
constexpr int block_threads = 32 * block_warps;
constexpr int tensor_cells = tiles * 128;
constexpr int cells = tensor_cells + groups * 32;
constexpr int weight_stride = tiles * 256 + tensor_cells + groups * (inputs + 2) * 32;
constexpr int plan_stride = 68;
// Keep the first "blocks" words in the sweep buffer intact. Both clock64
// samples are naturally aligned even if a future device uses an odd CTA count.
constexpr size_t clock_base_words = (blocks + 1u) & ~size_t{1};
constexpr size_t sweep_clock_words = clock_base_words + size_t(warps) * 4;
__device__ __forceinline__ void record_clock(uint32_t* sweeps, unsigned warp, unsigned phase) {
    auto* slot = sweeps + clock_base_words + size_t(warp) * 4 + phase * 2;
    asm volatile("{ .reg .u64 stamp; mov.u64 stamp, %%clock64; st.volatile.global.u64 [%0], stamp; }"
                 :: "l"(slot) : "memory");
}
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
constexpr int tensor_register_tiles = HYBRID_REGION_TENSOR_REGISTER_TILES;
constexpr int shared_cache_tiles = tiles - tensor_register_tiles;
constexpr int cuda_coeff_pairs = HYBRID_REGION_CUDA_COEFF_SHARED_PAIRS;
constexpr int cuda_coeff_first = HYBRID_REGION_CUDA_COEFF_FIRST_PAIR;
constexpr int cuda_coeff_end = cuda_coeff_first + cuda_coeff_pairs;
static_assert(tensor_register_tiles >= 0 && tensor_register_tiles <= tiles);
static_assert(!tensor_register_tiles || (shared_tensor == 4 && !shared_tensor_bias));
static_assert(cuda_coeff_first >= 0 && cuda_coeff_pairs >= 0 && cuda_coeff_end <= pairs);
static_assert(!cuda_coeff_pairs || (cuda_weight_vector == 1 && fuse_cuda_pairs && inputs == 2 &&
                                   shared_edges == pairs * inputs));
constexpr int early_tiles = HYBRID_REGION_MMA_BEFORE_RECEIVE;
constexpr unsigned shared_parameter_words = block_threads *
    (shared_edges + shared_cache_tiles * shared_tile_words + 2 * cuda_coeff_pairs);
constexpr size_t shared_bytes = sizeof(unsigned) * (shared_parameter_words + max_regions_per_block);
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
static_assert(early_tiles >= 0 && early_tiles <= tiles);

__device__ __forceinline__ unsigned* cuda_pair_cache(unsigned* cache, int pair) {
    const int preceding = pair <= cuda_coeff_first ? 0 :
                         (pair < cuda_coeff_end ? pair - cuda_coeff_first : cuda_coeff_pairs);
    const int stride = pair >= cuda_coeff_first && pair < cuda_coeff_end ? inputs + 2 : inputs;
    return cache + (pair * inputs + 2 * preceding) * block_threads + stride * threadIdx.x;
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

// Each warp is a self-contained LIF loop. Its regions share the warp's lanes,
// while each region's Tensor ring stays inside it.
template<int Regions, bool Trace, bool SecondRow, bool Relay, bool Time>
__device__ __forceinline__ void update(const float* weights, const uint32_t* plan,
                                      uint32_t* global_boxes, float* out_v, uint32_t* out_spikes,
                                      unsigned ticks, int period, uint32_t* final_current,
                                      unsigned* shared, uint32_t* sweeps) {
    using namespace fast_warp;
    constexpr int vector = Relay ? cuda_weight_vector : 0;
    static_assert(vector == 0 || (inputs == 2 && shared_edges % inputs == 0));
    static_assert(vector != 2 || (fuse_cuda_pairs && shared_edges == pairs * inputs));
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = scheduler_layout ? blockIdx.x * block_warps + (plan[3] >> 8)
        : (Relay ? blockIdx.x * block_warps + threadIdx.x / 32 : (blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const float* slab = weights + size_t(warp) * weight_stride;
    const float* tensor_bias = slab + tiles * 256;
    const float* cuda_weights = tensor_bias + tensor_cells;
    const float* cuda_bias = cuda_weights + groups * inputs * 32;
    const float* return_weights = cuda_bias + groups * 32;
    const unsigned first_roi = plan[1];
    const unsigned first_slot = first_roi - plan[2];
    const unsigned route_a = plan[4 + lane];
    const unsigned route_b = SecondRow ? plan[36 + lane] : 0;
    constexpr bool wide_current = Relay && pack_current == 2 && Regions <= 2;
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
    auto* const edge_cache = shared + shared_cache_tiles * shared_tile_words * block_threads;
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

    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        rows[m] = load_rows(slab + m * 256, lane);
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
        } else if (m < shared_cache_tiles) {
            if constexpr (Relay && ldmatrix_weights) {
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
        }
        if constexpr (!shared_tensor_bias) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = (4 * m + 2 * p) * 32 + lane;
                bias[m].b[p] = pack_half2(__floats2half2_rn(tensor_bias[i], tensor_bias[i + 32]));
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
                    cuda_pair_cache(edge_cache, g)[e] = pack_half2(weight);
                } else {
                    cache[(shared_cache_tiles * shared_tile_words + g * inputs + e) * block_threads] = pack_half2(weight);
                }
            } else {
                extra_w[g][e] = weight;
            }
        }
        const __half2 pair_bias = extra_weights<groups>(cuda_bias + 64 * g + lane, 2 * g, 32);
        const __half2 pair_return = extra_weights<groups>(return_weights + 64 * g + lane, 2 * g, 32);
        if (Relay && g >= cuda_coeff_first && g < cuda_coeff_end) {
            auto* const pair = cuda_pair_cache(edge_cache, g);
            pair[inputs] = pack_half2(pair_bias);
            pair[inputs + 1] = pack_half2(pair_return);
        } else {
            extra_bias[g] = pair_bias;
            extra_return[g] = pair_return;
        }
    }

    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);
    const __half2 one = __float2half2_rn(1.f);
    const bool send_global = Relay || period > 0 || period == publish_only;
    const bool read_global = period > 0;
    if constexpr (Time) {
        if (lane == 0) record_clock(sweeps, warp, 0);
    }
    // Keep one mailbox sample and one spike update per logical tick.
#if HYBRID_REGION_TICK_UNROLL > 1
    HYBRID_REGION_PRAGMA(unroll HYBRID_REGION_TICK_UNROLL)
#endif
    for (unsigned tick = 0; tick < ticks; ++tick) {
        unsigned my_mask[Regions] = {};
        if (Relay || period != 0 || clique) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const int pair = (pairs / Regions) * region;
                const bool fired = lane < portal_lanes &&
                    (pack_cuda_spikes ? ((packed_extra >> pair) & 1u) != 0 : (pack_half2(extra_spikes[pair]) & 0xffffu) != 0);
                if constexpr (Relay && count_mailboxes)
                    my_mask[region] = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(fired));
                else
                    my_mask[region] = __ballot_sync(0xffffffffu, fired);
                if ((Relay || period != 0) && lane == 0) {
                    const unsigned addr = static_cast<unsigned>(
                        __cvta_generic_to_shared(mailboxes + first_slot + region));
                    ring_store(addr, my_mask[region]);
                    if ((!Relay || !relay_detail::forward_output) && send_global && ((publish_routes >> region) & 1u))
                        publish_global<Relay>(global_boxes, first_roi + region, my_mask[region]);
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
        const auto recurrence = [&](int tile, SpikeTile source) {
            RowWeights w;
            SpikeTile drive;
            if (tile >= shared_cache_tiles) {
                w = rows[tile];
            } else if constexpr (shared_tensor_bias) {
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
            add_half_synapses(drive, w, source);
            return drive;
        };
        // Execute independent MMA before consuming the mailbox loads.
        SpikeTile warmed[early_tiles ? early_tiles : 1];
        #pragma unroll
        for (int m = 0; m < early_tiles; ++m)
            warmed[m] = recurrence(m, spikes[next_tile<Regions>(m)]);
        // Each target fits in 10 bits even if all neighboring portals fire.
        const unsigned spikes_a = Relay && count_mailboxes ? raw_a : __popc(raw_a);
        const unsigned spikes_b = Relay && count_mailboxes ? raw_b : __popc(raw_b);
        const unsigned packed_current = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,
            multiplier_a * spikes_a + multiplier_b * spikes_b);
        __half2 current[Regions];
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
        __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];
        const unsigned previous_extra = packed_extra;
        if constexpr (pack_cuda_spikes) packed_extra = 0;
        const auto update_cuda_pair = [&](int g, SpikeTile source0, SpikeTile source1,
                                          unsigned loaded0 = 0, unsigned loaded1 = 0,
                                          unsigned loaded_bias = 0) {
            const int region = pair_region<Regions>(g);
            const int slot = tensor_slot<Regions>(g);
            const bool coalesced_coeff = Relay && g >= cuda_coeff_first && g < cuda_coeff_end;
            const __half2 pair_bias = coalesced_coeff ? unpack_half2(loaded_bias) : extra_bias[g];
            __half2 sum = __hadd2(pair_bias, current[region]);
            if constexpr (clique) {
                if (g == (pairs / Regions) * region && lane < portal_lanes) {
                    const unsigned count = __popc(my_mask[region]) - ((my_mask[region] >> lane) & 1u);
                    sum = __halves2half2(__hadd(__low2half(sum), __float2half_rn(float(count) * scale)),
                                        __high2half(sum));
                }
            }
            if constexpr (vector == 1) {
                if (!coalesced_coeff && g * inputs < shared_edges) {
                    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                        cuda_pair_cache(edge_cache, g)));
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
                        weight = unpack_half2(cache[(shared_cache_tiles * shared_tile_words + g * inputs + e) * block_threads]);
                } else {
                    weight = extra_w[g][e];
                }
                sum = __hfma2(weight, unpack_half2(source.b[slot % 2]), sum);
            }

            const __half2 v = __hfma2(leak, extra_v[g], sum);
            const unsigned fired = __hge2_mask(v, one);
            extra_v[g] = unpack_half2(pack_half2(v) & ~fired);
            if constexpr (pack_cuda_spikes) packed_extra |= (fired & 0x00010001u) << g;
            else extra_spikes[g] = unpack_half2(pack_half2(one) & fired);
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
            const SpikeTile first = spikes[region * span];
            #pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const int tile = region * span + offset;
                SpikeTile drive = tile < early_tiles ? warmed[tile] :
                    recurrence(tile, offset + 1 == span ? first : spikes[tile + 1]);
                [[maybe_unused]] unsigned bundle[4];
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const int slot = tensor_slot<Regions>(g);
                    if (slot / 2 == tile) {
                        const __half2 dst = unpack_half2(drive.b[slot % 2]);
                        const __half2 previous = pack_cuda_spikes ?
                            unpack_half2(((previous_extra >> g) & 0x00010001u) * 0x3c00u) :
                            (fuse_cuda_pairs ? extra_spikes[g] : old_extra[g]);
                        // Consume both old Tensor sources while they are available here.
                        // In the final tile, the first tile was already overwritten.
                        __half2 pair_return;
                        if constexpr (fuse_cuda_pairs) {
                            const auto next = offset + 1 == span ? first : spikes[tile + 1];
                            if (Relay && g >= cuda_coeff_first && g < cuda_coeff_end) {
                                unsigned w0, w1, b, r;
                                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                                    cuda_pair_cache(edge_cache, g)));
                                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                                             : "=r"(w0), "=r"(w1), "=r"(b), "=r"(r)
                                             : "r"(address) : "memory");
                                update_cuda_pair(g, spikes[tile], next, w0, w1, b);
                                pair_return = unpack_half2(r);
                            } else if constexpr (vector == 2) {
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
                                update_cuda_pair(g, spikes[tile], next, bundle[word], bundle[word + 1]);
                                pair_return = extra_return[g];
                            } else {
                                update_cuda_pair(g, spikes[tile], next);
                                pair_return = extra_return[g];
                            }
                        } else {
                            pair_return = extra_return[g];
                        }
                        drive.b[slot % 2] = pack_half2(__hfma2(pair_return, previous, dst));
                    }
                }
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);
                    const __half2 v = __hfma2(leak, voltage[tile][p], input);
                    const __half2 fired = __hge2(v, one);
                    voltage[tile][p] = __hfma2(__hneg2(v), fired, v);
                    spikes[tile].b[p] = pack_half2(fired);
                }
            }
        }
    }
    if constexpr (Time) {
        if (lane == 0) record_clock(sweeps, warp, 1);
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
            out_spikes[index] = __half2float(__low2half(extra_spikes[g])) != 0;
            out_spikes[index + 32] = __half2float(__high2half(extra_spikes[g])) != 0;
        }
    }
}

template<bool Trace, bool Relay = false, bool Time = false>
__global__ void kernel(const float* weights, const uint32_t* plans, uint32_t* boxes,
                       float* voltage, uint32_t* spikes, unsigned ticks, int poll,
                       uint32_t* counts, uint32_t* sweeps) {
    extern __shared__ __align__(16) unsigned region_shared[];
    const unsigned warp = Relay ? blockIdx.x * block_warps + threadIdx.x / 32
                                : (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const uint32_t* plan = plans + size_t(warp) * plan_stride;
    auto* const mailboxes = region_shared + shared_parameter_words;
    auto* const mirrors = mailboxes + max_regions_per_block;
    auto* const done = mirrors + region_graph::roi_count;
    if constexpr (Relay) {
        for (unsigned slot = threadIdx.x; slot < relay_mailbox_words; slot += blockDim.x) mailboxes[slot] = 0;
    } else if (threadIdx.x < max_regions_per_block) {
        mailboxes[threadIdx.x] = 0;
    }
    __syncthreads();
    const unsigned local_warp = threadIdx.x / 32;
    if constexpr (Relay) {
        if (local_warp == block_warps) {
            auto* const block_sweeps = sweeps ? sweeps + blockIdx.x : nullptr;
            if (poll == 1) {
                const uint32_t* sources = plans + compute_plan_words + size_t(blockIdx.x) * relay_plan_stride;
                unsigned first = 0, count = 0;
                if constexpr (relay_detail::forward_output) {
                    first = plans[blockIdx.x * block_warps * plan_stride + 2];
                    const unsigned end = blockIdx.x + 1 == blocks ? region_graph::roi_count
                        : plans[(blockIdx.x + 1) * block_warps * plan_stride + 2];
                    count = end - first;
                }
                relay(sources + 1, sources[0], boxes, mirrors, done, block_sweeps, mailboxes, first, count);
            } else if (block_sweeps && (threadIdx.x & 31u) == 0) {
                *block_sweeps = 0;
            }
            return;
        }
    }
    // A warp chooses its route count once, before entering the local tick loop.
    const bool second_row = (plan[3] & 0xffu) == 2;
    const unsigned regions = plan[0] & 0xffu;
    if (region_graph::desktop_layout && regions == 1) {
        update<1,Trace,false,Relay,Time>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,sweeps);
    } else if (regions == 3) {
        if (second_row)
            update<3,Trace,true,Relay,Time>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,sweeps);
        else
            update<3,Trace,false,Relay,Time>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,sweeps);
    } else if (second_row) {
        update<2,Trace,true,Relay,Time>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,sweeps);
    } else {
        update<2,Trace,false,Relay,Time>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,sweeps);
    }
    if constexpr (Relay) {
        if ((threadIdx.x & 31u) == 0) {
            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(done + local_warp));
            fast_warp::ring_store(address, 1);
        }
    }
}
} // namespace region_snn



