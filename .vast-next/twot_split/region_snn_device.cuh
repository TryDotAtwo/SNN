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
constexpr bool fuse_cuda_pairs = HYBRID_REGION_FUSE_CUDA_PAIRS != 0;
constexpr bool pack_cuda_spikes = HYBRID_REGION_PACK_CUDA_SPIKES != 0;
constexpr int groups = region_graph::cuda_groups_per_warp;
constexpr int pairs = groups / 2;
constexpr int inputs = region_graph::matched_cuda_inputs;
constexpr int warps = region_graph::compute_warp_count;
constexpr int blocks = region_graph::compute_block_count;
constexpr int block_warps = region_graph::compute_warps_per_block;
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
constexpr unsigned relay_mailbox_words = max_regions_per_block + region_graph::roi_count + relay_detail::physical_compute_warps;
constexpr int portal_lanes = region_graph::matched_portal_lanes;
constexpr bool clique = region_graph::matched_local_portal_clique;
constexpr int tensor_fanin = region_graph::matched_tensor_fanin;
constexpr int shared_edges = HYBRID_REGION_SHARED_EDGE_WORDS;
constexpr int shared_tensor = HYBRID_REGION_SHARED_TENSOR_WORDS;
constexpr bool shared_tensor_bias = HYBRID_REGION_SHARED_TENSOR_BIAS != 0;
constexpr int shared_tile_words = shared_tensor + (shared_tensor_bias ? 2 : 0);
constexpr int early_tiles = HYBRID_REGION_MMA_BEFORE_RECEIVE;
constexpr unsigned shared_parameter_words = block_threads * (shared_edges + tiles * shared_tile_words);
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
static_assert(early_tiles >= 0 && early_tiles <= tiles);

template<int Regions, int PairCount = pairs>
__host__ __device__ constexpr int pair_region(int pair) {
    return (pair < (Regions - 1) * (PairCount / Regions)) ? pair / (PairCount / Regions) : Regions - 1;
}

template<int Regions, int TileCount = tiles, int PairCount = pairs>
__host__ __device__ constexpr int tensor_slot(int pair) {
    const int region = pair_region<Regions, PairCount>(pair);
    return 2 * (TileCount / Regions) * region + pair - (PairCount / Regions) * region;
}

template<int Regions, int TileCount = tiles>
__host__ __device__ constexpr int next_tile(int tile) {
    return (tile + 1) % (TileCount / Regions) == 0 ? tile + 1 - TileCount / Regions : tile + 1;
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
template<int Regions, bool Trace, bool SecondRow, bool Relay, bool Half = false>
__device__ __forceinline__ void update(const float* weights, const uint32_t* plan,
                                      uint32_t* global_boxes, float* out_v, uint32_t* out_spikes,
                                      unsigned ticks, int period, uint32_t* final_current,
                                      unsigned* shared, unsigned split_warp = 0, unsigned part = 0) {
    using namespace fast_warp;
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = Half ? split_warp : Relay ? blockIdx.x * block_warps + threadIdx.x / 32
                                : (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    constexpr int tiles = Half ? region_snn::tiles / 2 : region_snn::tiles;
    constexpr int groups = Half ? region_snn::groups / 2 : region_snn::groups;
    constexpr int pairs = groups / 2;
    constexpr int shared_tensor = Half ? 0 : region_snn::shared_tensor;
    constexpr int shared_edges = Half ? 0 : region_snn::shared_edges;
    constexpr bool shared_tensor_bias = !Half && region_snn::shared_tensor_bias;
    static_assert(!Half || (Regions == 1 && Relay && region_snn::groups % 4 == 0));
    const unsigned first_tile = Half ? part * tiles : 0;
    const unsigned first_group = Half ? part * groups : 0;
    const float* slab = weights + size_t(warp) * weight_stride;
    const float* tensor_bias = slab + region_snn::tiles * 256;
    const float* cuda_weights = tensor_bias + tensor_cells;
    const float* cuda_bias = cuda_weights + region_snn::groups * inputs * 32;
    const float* return_weights = cuda_bias + region_snn::groups * 32;
    slab += first_tile * 256;
    tensor_bias += first_tile * 128;
    cuda_weights += first_group * inputs * 32;
    cuda_bias += first_group * 32;
    return_weights += first_group * 32;
    const unsigned first_roi = plan[1] + (Half ? part : 0u);
    const unsigned first_slot = first_roi - plan[2];
    const unsigned route_a = plan[4 + lane];
    const unsigned route_b = SecondRow ? plan[36 + lane] : 0;
    const unsigned multiplier_a = Half ? (route_a >> (part * current_bits)) & current_limit : route_a & route_multiplier_mask;
    const unsigned multiplier_b = Half ? (route_b >> (part * current_bits)) & current_limit : route_b & route_multiplier_mask;
    const unsigned publish_routes = plan[0] >> (8 + (Half ? part : 0u));
    const unsigned* const inboxes = shared + shared_parameter_words;
    auto* const mailboxes = shared + shared_parameter_words;
    const unsigned mirror_a = Relay ? mirror_address(route_a, inboxes) : 0;
    const unsigned mirror_b = Relay && SecondRow ? mirror_address(route_b, inboxes) : 0;
    volatile unsigned* const cache = shared + threadIdx.x;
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
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < pairs; ++g) {
        #pragma unroll
        for (int e = 0; e < inputs; ++e) {
            const __half2 weight = extra_weights<groups>(
                cuda_weights + (2 * g * inputs + e) * 32 + lane, 2 * g, inputs * 32);
            if (g * inputs + e < shared_edges)
                cache[(tiles * shared_tile_words + g * inputs + e) * block_threads] = pack_half2(weight);
            else
                extra_w[g][e] = weight;
        }
        extra_bias[g] = extra_weights<groups>(cuda_bias + 64 * g + lane, 2 * g, 32);
        extra_return[g] = extra_weights<groups>(return_weights + 64 * g + lane, 2 * g, 32);
    }

    const __half2 leak = __float2half2_rn(FAST_LIF_LEAK);
    const __half2 one = __float2half2_rn(1.f);
    const bool send_global = Relay || period > 0 || period == publish_only;
    const bool read_global = period > 0;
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
                my_mask[region] = __ballot_sync(0xffffffffu,
                    lane < portal_lanes && (pack_cuda_spikes ? ((packed_extra >> pair) & 1u) != 0 : (pack_half2(extra_spikes[pair]) & 0xffffu) != 0));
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
            warmed[m] = recurrence(m, spikes[next_tile<Regions,tiles>(m)]);
        // Each target fits in 10 bits even if all neighboring portals fire.
        const unsigned packed_current = !Relay && period == 0 ? 0 : __reduce_add_sync(0xffffffffu,
            multiplier_a * __popc(raw_a) + multiplier_b * __popc(raw_b));
        __half2 current[Regions];
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            const unsigned count = (packed_current >> (region * current_bits)) & current_limit;
            current[region] = __float2half2_rn(float(count) * scale);
            if constexpr (Trace)
                if (lane == 0 && tick + 1 == ticks) final_current[first_roi + region] = count;
        }
        __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];
        const unsigned previous_extra = packed_extra;
        if constexpr (pack_cuda_spikes) packed_extra = 0;
        const auto update_cuda_pair = [&](int g, SpikeTile source0, SpikeTile source1) {
            const int region = pair_region<Regions,pairs>(g);
            const int slot = tensor_slot<Regions,tiles,pairs>(g);
            __half2 sum = __hadd2(extra_bias[g], current[region]);
            if constexpr (clique) {
                if (g == (pairs / Regions) * region && lane < portal_lanes) {
                    const unsigned count = __popc(my_mask[region]) - ((my_mask[region] >> lane) & 1u);
                    sum = __halves2half2(__hadd(__low2half(sum), __float2half_rn(float(count) * scale)),
                                        __high2half(sum));
                }
            }
            #pragma unroll
            for (int e = 0; e < inputs; ++e) {
                const SpikeTile source = e == 0 ? source0 : source1;
                const __half2 weight = g * inputs + e < shared_edges ?
                    unpack_half2(cache[(tiles * shared_tile_words + g * inputs + e) * block_threads]) :
                    extra_w[g][e];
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
                const int tile = tensor_slot<Regions,tiles,pairs>(g) / 2;
                if constexpr (!pack_cuda_spikes) old_extra[g] = extra_spikes[g];
                update_cuda_pair(g, spikes[tile], spikes[next_tile<Regions,tiles>(tile)]);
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
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const int slot = tensor_slot<Regions,tiles,pairs>(g);
                    if (slot / 2 == tile) {
                        const __half2 dst = unpack_half2(drive.b[slot % 2]);
                        const __half2 previous = pack_cuda_spikes ?
                            unpack_half2(((previous_extra >> g) & 0x00010001u) * 0x3c00u) :
                            (fuse_cuda_pairs ? extra_spikes[g] : old_extra[g]);
                        // Consume both old Tensor sources while they are available here.
                        // In the final tile, the first tile was already overwritten.
                        if constexpr (fuse_cuda_pairs)
                            update_cuda_pair(g, spikes[tile], offset + 1 == span ? first : spikes[tile + 1]);
                        drive.b[slot % 2] = pack_half2(__hfma2(extra_return[g], previous, dst));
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
    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const size_t index = size_t(warp) * cells + 128 * (first_tile + m) + 64 * p + lane;
            const __half2 spike = unpack_half2(spikes[m].b[p]);
            out_v[index] = __half2float(__low2half(voltage[m][p]));
            out_v[index + 32] = __half2float(__high2half(voltage[m][p]));
            out_spikes[index] = __half2float(__low2half(spike)) != 0;
            out_spikes[index + 32] = __half2float(__high2half(spike)) != 0;
        }
    }
    #pragma unroll
    for (int g = 0; g < pairs; ++g) {
        const size_t index = size_t(warp) * cells + tensor_cells + 32 * first_group + 64 * g + lane;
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

template<bool Trace, bool Relay = false>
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
        if (local_warp == relay_detail::physical_compute_warps) {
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
        const unsigned block_first_warp = blockIdx.x * block_warps;
        // Split the first three dual-ROI logical warps. Each half keeps the
        // original weight/output indices and receives only its own 10-bit route
        // field. No neural edge traverses the former register boundary.
        unsigned selected = 0;
        int owner = -1;
        for (unsigned candidate = 0; candidate < block_warps && selected < relay_detail::split_helpers; ++candidate) {
            const uint32_t* candidate_plan = plans + size_t(block_first_warp + candidate) * plan_stride;
            if ((candidate_plan[0] & 255u) != 2) continue;
            if (local_warp == candidate || local_warp == block_warps + selected) {
                owner = int(block_first_warp + candidate);
                break;
            }
            ++selected;
        }
        if (owner >= 0) {
            plan = plans + size_t(owner) * plan_stride;
            const unsigned part = local_warp >= block_warps;
            if (plan[3] == 2)
                update<1,Trace,true,true,true>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,owner,part);
            else
                update<1,Trace,false,true,true>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared,owner,part);
        }
        if (owner >= 0 || local_warp >= block_warps) {
            if ((threadIdx.x & 31u) == 0)
                fast_warp::ring_store(unsigned(__cvta_generic_to_shared(done + local_warp)), 1);
            return;
        }
    }
    // A warp chooses its route count once, before entering the local tick loop.
    const bool second_row = plan[3] == 2;
    const unsigned regions = plan[0] & 0xffu;
    if (region_graph::desktop_layout && regions == 1) {
        update<1,Trace,false,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
    } else if (regions == 3) {
        if (second_row)
            update<3,Trace,true,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
        else
            update<3,Trace,false,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
    } else if (second_row) {
        update<2,Trace,true,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
    } else {
        update<2,Trace,false,Relay>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,region_shared);
    }
    if constexpr (Relay) {
        if ((threadIdx.x & 31u) == 0) {
            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(done + local_warp));
            fast_warp::ring_store(address, 1);
        }
    }
}
} // namespace region_snn


